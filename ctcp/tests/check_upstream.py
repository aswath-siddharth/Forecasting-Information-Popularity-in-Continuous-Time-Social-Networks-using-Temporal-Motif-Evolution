"""Numerical equivalence of the port with the authors' code (github.com/lxd99/CTCP).

    python -m ctcp.tests.check_upstream --upstream <clone> --npz ctcp/cache/twitter_86400.npz

Copies one seed's weights into the unmodified upstream model, disables dropout in both,
then trains both side by side on the real stream with torch's dense Adam upstream and the
fused/lazy Adam here. Only the DGL primitives upstream calls are stubbed (no DGL wheel
exists for this Python/Windows combination).
"""
import argparse
import sys
import types
from pathlib import Path

import numpy as np
import torch

from ctcp import model as M
from ctcp.train import Stream


# ---- minimal DGL stand-in ---------------------------------------------------------------
class Graph:
    def __init__(self, uv, n=None):
        self.u, self.v = (torch.as_tensor(x, dtype=torch.long) for x in uv)
        self.n = n or int(max(self.u.max(), self.v.max())) + 1
        self.ndata, self.edata, self.sizes = {}, {}, [self.n]

    def num_nodes(self): return self.n
    def out_degrees(self): return torch.bincount(self.u, minlength=self.n)
    def to(self, d): return self


def _remove_loops(g):
    k = g.u != g.v
    r = Graph((g.u[k], g.v[k]), g.n)
    r.ndata, r.edata = dict(g.ndata), {a: b[k] for a, b in g.edata.items()}
    return r


def _reverse(g, **_):
    r = Graph((g.v, g.u), g.n)
    r.ndata, r.edata = dict(g.ndata), dict(g.edata)
    return r


def _batch(gs):
    base = np.cumsum([0] + [g.n for g in gs])
    r = Graph((torch.cat([g.u + int(b) for g, b in zip(gs, base)]), torch.cat([g.v + int(b) for g, b in zip(gs, base)])), int(base[-1]))
    r.ndata = {k: torch.cat([g.ndata[k] for g in gs]) for k in gs[0].ndata}
    r.edata = {k: torch.cat([g.edata[k] for g in gs]) for k in gs[0].edata}
    r.sizes = [g.n for g in gs]
    return r


def _prop_topo(g, message, reduce, apply_node_func):
    """One node at a time in topological order, with DGL's mailbox semantics."""
    indeg = torch.bincount(g.v, minlength=g.n).tolist()
    ready = [i for i in range(g.n) if indeg[i] == 0]
    rows = {k: list(g.ndata[k].unbind(0)) for k in ("h", "c", "h_tild")}
    while ready:
        i = ready.pop()
        e = (g.v == i).nonzero().flatten().tolist()
        if e:
            src = g.u[e].tolist()
            box = message(types.SimpleNamespace(src={k: torch.stack([rows[k][s] for s in src]) for k in ("h", "c")},
                                                data={"time": g.edata["time"][e]}))
            out = reduce(types.SimpleNamespace(mailbox={k: x.unsqueeze(0) for k, x in box.items()}, data={"x": g.ndata["x"][i:i + 1]}))
            for k, x in out.items():
                rows[k][i] = x[0]
        out = apply_node_func(types.SimpleNamespace(data={"x": g.ndata["x"][i:i + 1], **{k: rows[k][i].unsqueeze(0) for k in rows}}))
        for k, x in out.items():
            rows[k][i] = x[0]
        for d in g.v[g.u == i].tolist():
            indeg[d] -= 1
            if indeg[d] == 0:
                ready.append(d)
    for k in rows:
        g.ndata[k] = torch.stack(rows[k])


def _readout(g, feat, weight=None):
    x = g.ndata[feat] * (g.ndata[weight] if weight else 1)
    return torch.stack([p.sum(0) for p in x.split(g.sizes)])


def stub_dgl():
    d, u = types.ModuleType("dgl"), types.ModuleType("dgl.udf")
    d.graph, d.RemoveSelfLoop, d.reverse, d.batch = Graph, lambda: _remove_loops, _reverse, _batch
    d.prop_nodes_topo, d.readout_nodes, d.DGLHeteroGraph = _prop_topo, _readout, Graph
    u.EdgeBatch = u.NodeBatch = object
    sys.modules["dgl"], sys.modules["dgl.udf"] = d, u


# ---- weight transfer --------------------------------------------------------------------
@torch.no_grad()
def copy_weights(me, up, table, i=0):
    p = {k: v.detach().cpu() for k, v in me.p.items()}
    def lin(m, w, b=None):
        m.weight.copy_(w.T)
        if b is not None:
            m.bias.copy_(b.flatten())
    e, mg, su = up.embedding_module, up.message_generator, up.state_updater
    for r, (enc, fn, cell) in enumerate([(None, mg.message_function["user"]["src"], su.updaters["user"]["src"]),
                                         (None, mg.message_function["user"]["dst"], su.updaters["user"]["dst"]),
                                         (None, mg.message_function["cas"], su.updaters["cas"])]):
        lin(fn.mlp[0], p["msg_w1"][i, r], p["msg_b1"][i, r]); lin(fn.mlp[2], p["msg_w2"][i, r], p["msg_b2"][i, r])
        cell.weight_ih.copy_(p["gru_wi"][i, r].T); cell.weight_hh.copy_(p["gru_wh"][i, r].T)
        cell.bias_ih.copy_(p["gru_bi"][i, r].flatten()); cell.bias_hh.copy_(p["gru_bh"][i, r].flatten())
    e.time_position_encoder.emb.weight.copy_(p["slot"][i]); e.position_embedding.weight.copy_(p["pos"][i])
    e.concat_emb.time_embedding.emb.weight.copy_(p["global"][i]); e.static_state.weight.copy_(table[i].cpu())
    H = 2 * me.S * M.D
    for k, rnn in enumerate((e.static_rnn, e.temporal_aggregator)):
        q = slice((2 * i + k) * M.D, (2 * i + k + 1) * M.D)
        for a, b in (("lstm_wi", rnn.weight_ih_l0), ("lstm_wh", rnn.weight_hh_l0)):
            b.copy_(p[a].view(4, H, H)[:, q, q].reshape(4 * M.D, M.D))
        for a, b in (("lstm_bi", rnn.bias_ih_l0), ("lstm_bh", rnn.bias_hh_l0)):
            b.copy_(p[a].view(4, H)[:, q].flatten())
    for k, agg in enumerate((e.static_root_gnn, e.static_leaf_gnn, e.structural_agg_root, e.structural_agg_leaf)):
        c = agg.cell
        lin(c.W_iou, p["tree_wiou"][i, k]); lin(c.U_iou, p["tree_uiou"][i, k]); c.b_iou.copy_(p["tree_biou"][i, k])
        lin(c.W_f, p["tree_wf"][i, k]); lin(c.U_f, p["tree_uf"][i, k]); c.b_f.copy_(p["tree_bf"][i, k])
    lin(e.static_trans[0], p["strans_w"][i, 0], p["strans_b"][i, 0]); lin(e.trans[0], p["dtrans_w"][i, 0], p["dtrans_b"][i, 0])
    for k, f in enumerate((up.predictor.static_fn, up.predictor.dynamic_fn)):
        lin(f.lins[0], p["pred_w1"][i, k], p["pred_b1"][i, k]); lin(f.lins[2], p["pred_w2"][i, k], p["pred_b2"][i, k])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--upstream", required=True)
    a.add_argument("--npz", type=Path, required=True)
    a.add_argument("--steps", type=int, default=60, help="optimizer steps to compare")
    a.add_argument("--lr", type=float, default=1e-3, help="larger than the benchmark lr so divergence would show")
    a = a.parse_args()
    stub_dgl()
    sys.path.insert(0, a.upstream)
    from model.CTCP import CTCP as Upstream

    dev = torch.device("cuda")
    st = Stream(a.npz, dev)
    z, meta = np.load(a.npz), st.meta
    tr = st.pack([1])
    M.FEAT_DROP = M.TREE_DROP = 0.0
    me = M.CTCP([42, 43], meta, dev)
    table = me.static_init(meta["users"])
    i = 1  # compare the second lock-step seed, which also exercises the seed axis
    up = Upstream(torch.device("cpu"), 64, "aggregate", "gru", "merge", 16, False, {"user", "cas"}, 0.0,
                  {"user": meta["users"], "cas": meta["cascades"]}, {"user": 1, "cas": meta["observe"]}, True, 0.1,
                  meta["max_global_time"], True, True, True)
    for m in up.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    copy_weights(me, up, table, i)
    lazy = M.LazyAdam(table, meta["train_users"], 10_000, a.lr)
    opt = torch.optim.Adam(list(me.p.values()), lr=a.lr, fused=True)
    uopt = torch.optim.Adam(up.parameters(), lr=a.lr)
    src, dst, cas, tab, pub = (z[k] for k in ("s_src", "s_dst", "s_cas", "s_abs", "s_pub"))
    is_t = np.zeros(len(src), bool)
    ok = z["split"][z["tgt_cas"]] == 1
    is_t[z["tgt_pos"][ok]] = True
    me.training = True
    up.train(); up.reset_state()
    steps, b, worst, depth, multi = 0, 0, 0.0, 0, 0
    while steps < a.steps:
        s = slice(b * 50, b * 50 + 50)
        want = is_t[s]
        pu = up(src[s].astype(np.int64), dst[s].astype(np.int64), cas[s].astype(np.int64),
                torch.from_numpy(tab[s]), torch.from_numpy(pub[s]), want)
        read, uniq, slot, weight, gap = st.batch(b)
        t = tr.get(b)
        assert (t is not None) == want.any()
        if t is not None:
            y = torch.log2(torch.from_numpy(z["label"][cas[s][want]]) + 1)
            uopt.zero_grad(set_to_none=False)
            torch.nn.functional.mse_loss(pu[want], y).backward()
            new = me.encode(read, uniq, slot, weight, gap)
            mine = me.decode(new, t, lazy.fetch(t["users"]))
            assert torch.allclose(t["y"].cpu(), y)
            gap_ = (mine[i].detach().cpu() - pu[want].detach()).abs().max().item()
            worst, depth, multi = max(worst, gap_), max(depth, t["depth"]), max(multi, t["nT"])
            for q in me.p.values():
                q.grad = None
            ((mine - t["y"]) ** 2).mean(1).sum().backward()
            for k in ("lstm_wi", "lstm_wh"):
                me.p[k].grad.mul_(me.lstm_mask)
            opt.step(); lazy.step()
            uopt.step()
            steps += 1
        else:
            with torch.no_grad():
                new = me.encode(read, uniq, slot, weight, gap)
        me.commit(uniq, new)
        up.update_state(); up.detach_state()
        b += 1
    lazy.flush()
    s_mine, s_up = me.state[i].cpu(), up.dynamic_state["cas"].state["src"]
    first = meta["zero_row"] - meta["cascades"]
    d_state = (s_mine[first:first + meta["cascades"]] - s_up).abs().max().item()
    n = meta["train_users"]
    diff = (table[i, :n].cpu() - up.embedding_module.static_state.weight[:n]).detach().abs()
    d_tab = diff.max().item()
    root_v = uopt.state[up.embedding_module.static_state.weight]["exp_avg_sq"][:n].sqrt()
    moved = root_v > 0
    big = diff > 1e-4
    print(f"static entries updated {int(moved.sum())}, differing >1e-4: {int(big.sum())}; "
          f"median sqrt(v): all {root_v[moved].median():.1e}, differing {root_v[big].median() if big.any() else 0:.1e}, "
          f"largest among differing {root_v[big].max() if big.any() else 0:.1e}; mean diff {diff[moved].mean():.1e}")
    print(f"{a.npz.stem}: {b} batches, {steps} steps, max targets/batch {multi}, max tree depth {depth}")
    print(f"max |prediction diff| {worst:.2e}  cascade state {d_state:.2e}  static table {d_tab:.2e}")
    # Table entries whose gradient is ~1e-8 can flip direction with float32 rounding; signal-bearing ones may not.
    d_sig = diff[root_v > 1e-6].quantile(0.999).item() if moved.sum() < 1e7 else 0
    print(f"static table 99.9th pct diff where sqrt(v)>1e-6: {d_sig:.1e}")
    assert worst < 1e-3 and d_state < 1e-3 and d_sig < 1e-3 and diff[moved].mean() < 1e-4, "port diverges from upstream"
    print("PASS")


if __name__ == "__main__":
    main()
