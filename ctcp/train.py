"""Train CTCP on one dataset/window; all requested seeds run in lock-step on one GPU."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .data import BATCH, CONFIGS, build
from .model import CTCP, D, SLOTS, LazyAdam


def compute_metrics(y_true: np.ndarray, pred_log2: np.ndarray) -> dict:
    """Same definitions as the other baselines; predictions are clamped at zero growth."""
    lt, lp = np.log2(np.asarray(y_true, np.float64) + 1), np.maximum(np.asarray(pred_log2, np.float64), 0)
    t, q = np.asarray(y_true, np.float64), 2 ** lp - 1
    err, ab = lp - lt, np.abs(q - t)
    msle = float(np.mean(err ** 2))
    pos = lt > 1e-6
    return {
        "MSLE_log2": msle, "MSLE_ln": msle * math.log(2) ** 2, "RMSLE_log2": math.sqrt(msle),
        "MAE_count": float(ab.mean()), "RMSE_count": float(np.sqrt(np.mean((q - t) ** 2))),
        "MedAE_count": float(np.median(ab)), "MAE_log2": float(np.abs(err).mean()),
        "R2_log2": float(1 - np.sum(err ** 2) / np.sum((lt - lt.mean()) ** 2)),
        "PCC_log2": float(np.corrcoef(lt, lp)[0, 1]) if lp.std() > 0 else 0.0,
        "MAPE_log2": float(np.mean(np.abs(err[pos]) / lt[pos])),
    }


class Stream:
    """The interaction stream plus, per batch, everything needed to decode its target cascades."""

    def __init__(self, path: Path, device):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.z = {k: z[k] for k in z.files if k not in ("meta", "s_src", "s_dst", "s_cas", "s_abs", "s_pub")}
        self.device = device
        g = lambda a, t: torch.from_numpy(a).to(device, t)
        nb = self.meta["batches"]
        self.read = g(self.z.pop("read").reshape(nb, -1), torch.int32)
        self.uniq = g(self.z.pop("uniq").reshape(nb, -1), torch.int32)
        self.slot = g(self.z["slot"].reshape(nb, -1), torch.int32)
        self.weight = g(self.z.pop("weight").reshape(nb, -1), torch.float32)
        self.gap = g(self.z.pop("gap"), torch.float32)

    def batch(self, b):
        return self.read[b], self.uniq[b].long(), self.slot[b], self.weight[b], self.gap[b]

    def pack(self, splits) -> "Targets":
        return Targets(self, splits)


class Targets:
    """Flat index buffers on the GPU with per-batch offsets on the CPU, for one group of splits."""

    INT = ("state_idx", "static_idx", "seq_slot", "edge_slot", "edge_src", "edge_dst",
           "node_graph", "last", "arange", "newest", "global_slot", "users")
    FLT = ("node_w", "y")

    def __init__(self, st: Stream, splits):
        z, meta = st.z, st.meta
        zero, tmax = meta["zero_row"], meta["observe"]
        keep = np.isin(z["split"][z["tgt_cas"]], splits)
        pos, cas = z["tgt_pos"][keep], z["tgt_cas"][keep]
        slot_all = z["slot"]
        to_slot = lambda t, m: (t / np.float32(m) * (SLOTS - 1)).astype(np.int64)
        bufs = {k: [] for k in self.INT + self.FLT}
        fill = {k: 0 for k in bufs}
        self.by_batch, order = {}, []
        off, noff, eoff = z["off"], z["noff"], z["eoff"]
        seq_user, seq_time, node_user = z["seq_user"], z["seq_time"], z["node_user"]
        eu, ev, et, depth = z["eu"], z["ev"], z["et"], z["depth"]
        src_row, dst_row = z["src_row"], z["dst_row"]
        bounds = np.flatnonzero(np.diff(pos // BATCH, prepend=-1, append=-1))
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            b, cs, ps = int(pos[lo] // BATCH), cas[lo:hi], pos[lo:hi] % BATCH
            nT = hi - lo
            lens = off[cs + 1] - off[cs]
            L = int(lens.max())
            hist = np.full((nT, L), -1, np.int64)
            tm = np.zeros((nT, L), np.float32)
            nn = noff[cs + 1] - noff[cs]
            N, E = int(nn.sum()), int((eoff[cs + 1] - eoff[cs]).sum())
            nodes, us, vs, ts = [], [], [], []
            base = 0
            for i, c in enumerate(cs):
                hist[i, :lens[i]] = seq_user[off[c]:off[c + 1]]
                tm[i, :lens[i]] = seq_time[off[c]:off[c + 1]]
                nodes.append(node_user[noff[c]:noff[c + 1]])
                e = slice(eoff[c], eoff[c + 1])
                us.append(eu[e] + base); vs.append(ev[e] + base); ts.append(et[e])
                base += nn[i]
            nodes, us, vs, ts = map(np.concatenate, (nodes, us, vs, ts))
            gid = np.repeat(np.arange(nT), nn)
            leaf = np.bincount(us, minlength=N) == 0   # no outgoing diffusion edge
            root = np.bincount(vs, minlength=N) == 0   # no incoming diffusion edge
            w = [m / np.bincount(gid, m, nT)[gid] for m in (root.astype(np.float64), leaf.astype(np.float64))]
            flat = np.where(hist < 0, hist[:, :1], hist).ravel()  # padding is ignored by the LSTM readout
            users, inv = np.unique(np.concatenate([flat, nodes]), return_inverse=True)
            h_i, n_i = inv[:nT * L], inv[nT * L:]
            rec = {
                "state_idx": np.concatenate([src_row[flat], dst_row[nodes], src_row[nodes]]),
                "static_idx": np.concatenate([h_i, n_i, n_i]), "users": users,
                "seq_slot": to_slot(tm, tmax).ravel(), "edge_slot": to_slot(ts, tmax),
                "edge_src": np.concatenate([vs, us + N]), "edge_dst": np.concatenate([us, vs + N]),
                "node_graph": np.concatenate([gid, gid + nT]), "node_w": np.concatenate(w),
                "last": lens - 1, "arange": np.arange(nT), "newest": slot_all[b][:, ps].ravel(),
                "global_slot": to_slot(z["first_abs"][cs], meta["max_global_time"]),
                "y": np.log2(z["label"][cs] + 1),
            }
            span = {}
            for k, a in rec.items():
                bufs[k].append(a.astype(np.int32 if k in self.INT else np.float32))
                span[k] = (fill[k], len(a))
                fill[k] += len(a)
            self.by_batch[b] = (dict(nT=int(nT), L=L, N=N, E=E, depth=int(depth[cs].max())), span)
            order.append(cs)
        self.flat = {k: torch.from_numpy(np.concatenate(v)).to(st.device) for k, v in bufs.items()}
        self.cas = np.concatenate(order)
        self.last_batch = max(self.by_batch)

    def get(self, b):
        hit = self.by_batch.get(b)
        if hit is None:
            return None
        t = dict(hit[0])
        for k, (o, n) in hit[1].items():
            t[k] = self.flat[k].narrow(0, o, n)
        t["users"] = t["users"].long()
        return t


def train_epoch(model: CTCP, stream: Stream, tr: Targets, static: LazyAdam, opt, limit=0):
    model.reset()
    model.training = True
    params = list(model.p.values())
    lstm = (model.p["lstm_wi"], model.p["lstm_wh"])
    total, count = torch.zeros(model.S, device=model.device), 0
    last = min(tr.last_batch, limit - 1) if limit else tr.last_batch
    for b in range(last + 1):  # later batches hold no training target and state is reset anyway
        read, uniq, slot, weight, gap = stream.batch(b)
        t = tr.get(b)
        if t is None:
            with torch.no_grad():
                model.commit(uniq, model.encode(read, uniq, slot, weight, gap))
            continue
        rows = static.fetch(t["users"])
        new = model.encode(read, uniq, slot, weight, gap)
        se = (model.decode(new, t, rows) - t["y"]) ** 2
        for q in params:
            q.grad = None
        se.mean(1).sum().backward()
        for q in lstm:
            q.grad.mul_(model.lstm_mask)
        opt.step()
        static.step()
        model.commit(uniq, new)
        total += se.detach().sum(1)
        count += t["nT"]
    static.flush()
    return (total / count).tolist()


@torch.inference_mode()
def predict(model: CTCP, stream: Stream, ev: Targets, table):
    model.reset()
    model.training = False
    out = []
    for b in range(ev.last_batch + 1):
        read, uniq, slot, weight, gap = stream.batch(b)
        new = model.encode(read, uniq, slot, weight, gap)
        t = ev.get(b)
        if t is not None:
            out.append(model.decode(new, t, table.index_select(1, t["users"])))
        model.commit(uniq, new)
    return torch.cat(out, 1).cpu().numpy()


def _save(path: Path, obj):
    if shutil.disk_usage(path.parent).free < 3 * 2 ** 30:
        print(f"[warn] under 3 GB free on {path.parent.drive or path.parent}, checkpoint not written", flush=True)
        return
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run(a):
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(__file__).resolve().parent
    name = f"{a.dataset}_{a.window}"
    cache = Path(a.cache) if a.cache else root / "cache"
    out = root / f"runs_{a.dataset}" / name
    if all((out / f"seed_{s}" / "ctcp_evaluation_report.json").exists() for s in a.seeds) and not a.force:
        print(f"[skip] {name}", flush=True)
        return
    stream = Stream(build(a.dataset, a.window, Path(a.root), cache), device)
    meta = stream.meta
    if tuple(meta["split"]) != tuple(meta["expected"]):
        print(f"[warn] split {meta['split']} differs from specification {meta['expected']}", flush=True)
    tr, ev = stream.pack([1]), stream.pack([2, 3])
    label, split = stream.z["label"][ev.cas], stream.z["split"][ev.cas]
    va, te = split == 2, split == 3

    model = CTCP(a.seeds, meta, device)
    table = model.static_init(meta["users"])
    steps = len(tr.by_batch) * a.epochs
    static = LazyAdam(table, meta["train_users"], steps, a.lr)
    opt = torch.optim.Adam(list(model.p.values()), lr=a.lr, weight_decay=0.0, fused=True)
    S = model.S
    best = [dict(epoch=0, val=math.inf) for _ in range(S)]
    done, seconds = [0] * S, [0.0] * S
    history = [[] for _ in range(S)]
    start = 1
    ck = cache / f"{name}_resume.pt"
    if ck.exists() and not a.force:
        c = torch.load(ck, map_location=device, weights_only=False)
        if c["seeds"] == a.seeds and c["epochs"] == a.epochs:
            for k, v in c["p"].items():
                model.p[k].data.copy_(v)
            opt.load_state_dict(c["opt"])
            table.copy_(c["table"]); static.m.copy_(c["m"]); static.v.copy_(c["v"])
            static.t = c["t"]; static.tau.fill_(c["t"])
            for g, s in zip(model.drop.gens, c["rng"]):
                g.set_state(s.cpu())
            best, done, seconds, history, start = c["best"], c["done"], c["seconds"], c["history"], c["epoch"] + 1
            print(f"[resume] {name} at epoch {start}", flush=True)
        del c
    print(f"CTCP {name} seeds={a.seeds} batches={meta['batches']} users={meta['users']} "
          f"params/seed={model.n_params():,} vram={torch.cuda.memory_allocated() / 2**30:.2f}GB", flush=True)

    for epoch in range(start, a.epochs + 1):
        if all(done):
            break
        t0 = time.time()
        loss = train_epoch(model, stream, tr, static, opt)
        t1 = time.time()
        pred = predict(model, stream, ev, table)
        t2 = time.time()
        line = []
        for i in range(S):
            if done[i]:
                continue
            m = compute_metrics(label[va], pred[i][va])
            seconds[i] += t2 - t0
            history[i].append(dict(epoch=epoch, train_loss=loss[i], val_MSLE_log2=m["MSLE_log2"],
                                   train_s=round(t1 - t0, 1), eval_s=round(t2 - t1, 1)))
            star = ""
            if m["MSLE_log2"] < best[i]["val"]:
                best[i] = dict(epoch=epoch, val=m["MSLE_log2"], pred=pred[i].copy())
                star = "*"
            elif epoch - best[i]["epoch"] >= a.patience:
                done[i] = epoch
                star = " stop"
            line.append(f"s{a.seeds[i]} tr={loss[i]:.4f} val={m['MSLE_log2']:.4f}{star}")
        print(f"[{name}] ep {epoch:02d} train {t1 - t0:.0f}s eval {t2 - t1:.0f}s | " + " | ".join(line), flush=True)
        if not np.isfinite(loss).all():
            raise RuntimeError("non-finite training loss")
        _save(ck, dict(seeds=a.seeds, epochs=a.epochs, epoch=epoch, p={k: v.detach() for k, v in model.p.items()},
                       opt=opt.state_dict(), table=table, m=static.m, v=static.v, t=static.t,
                       rng=[g.get_state() for g in model.drop.gens], best=best, done=done, seconds=seconds, history=history))

    vram = torch.cuda.max_memory_allocated() / 2 ** 30
    for i, s in enumerate(a.seeds):
        d = out / f"seed_{s}"
        d.mkdir(parents=True, exist_ok=True)
        q = best[i]["pred"]
        np.savez_compressed(d / "predictions.npz", cascade_id=stream.z["cascade_id"][ev.cas][te],
                            y_true=label[te], y_pred=np.exp2(np.maximum(q[te], 0)) - 1)
        rep = {
            "model": "CTCP", "dataset": a.dataset, "window": a.window, "seed": s, "device": torch.cuda.get_device_name(0),
            "trainable_params": model.n_params(), "best_epoch": best[i]["epoch"], "epochs_run": len(history[i]),
            "stopped_early": bool(done[i]), "lockstep_seeds": a.seeds,
            "lockstep_wall_seconds": round(seconds[i], 1), "peak_vram_gb": round(vram, 2), "meta": meta,
            "val_metrics": {k: round(v, 6) for k, v in compute_metrics(label[va], q[va]).items()},
            "test_metrics": {k: round(v, 6) for k, v in compute_metrics(label[te], q[te]).items()},
            "hyperparams": dict(epochs=a.epochs, patience=a.patience, batch_size=BATCH, lr=a.lr, weight_decay=0,
                                optimizer="Adam", node_dim=D, time_dim=16, n_t=20, global_time_num=20, dropout=0.6,
                                tree_dropout=0.1, lam=0.1, max_seq=100),
            "history": history[i],
        }
        (d / "ctcp_evaluation_report.json").write_text(json.dumps(rep, indent=2))
        print(f"[done] {name} seed {s}: test MSLE_log2={rep['test_metrics']['MSLE_log2']:.4f} best_ep={best[i]['epoch']}", flush=True)
    ck.unlink(missing_ok=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(CONFIGS))
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--root", default="cascades")
    p.add_argument("--cache", help="folder for index tables and resume checkpoints (default ctcp/cache)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--force", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
