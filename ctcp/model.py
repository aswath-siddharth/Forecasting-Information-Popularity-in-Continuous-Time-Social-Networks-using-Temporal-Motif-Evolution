"""CTCP forward pass for S independent seeds evaluated in lock-step.

Every parameter carries a leading seed axis, so one GPU kernel serves all seeds; there
is no interaction between seeds (losses are summed, Adam is elementwise). Architecture
and defaults follow github.com/lxd99/CTCP: MLP messages with mean aggregation, separate
GRUs for user-source / user-target / cascade states, LSTM + root/leaf Tree-LSTM readouts
over both dynamic states and static embeddings, and the fixed 0.1/0.9 merge predictor.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

D, TD, SLOTS, POS = 64, 16, 20, 100
FEAT_DROP, TREE_DROP, LAMBDA = 0.6, 0.1, 0.1


def _init_one(seed: int) -> dict[str, torch.Tensor]:
    """PyTorch-default initial values of upstream's modules for one seed (CPU generator)."""
    g = torch.Generator().manual_seed(seed)
    uni = lambda b, *s: (torch.rand(*s, generator=g) * 2 - 1) * b
    lin = lambda n, i, o: uni(1 / math.sqrt(i), n, i, o)          # nn.Linear weight, transposed
    bias = lambda n, i, o: uni(1 / math.sqrt(i), n, 1, o)
    r = 1 / math.sqrt(D)
    raw = 3 * D + TD
    return {
        # encoder, role order: src user, dst user, cascade
        "time_w": torch.from_numpy(1 / 10 ** np.linspace(0, 9, TD)).float().repeat(2, 1),
        "time_b": torch.zeros(2, TD),
        "msg_w1": lin(3, raw, raw // 2), "msg_b1": bias(3, raw, raw // 2),
        "msg_w2": lin(3, raw // 2, D), "msg_b2": bias(3, raw // 2, D),
        "gru_wi": uni(r, 3, D, 3 * D), "gru_bi": uni(r, 3, 1, 3 * D),
        "gru_wh": uni(r, 3, D, 3 * D), "gru_bh": uni(r, 3, 1, 3 * D),
        # shared embeddings
        "slot": torch.randn(SLOTS, D, generator=g), "pos": torch.randn(POS, D, generator=g),
        "global": torch.randn(SLOTS, D, generator=g),
        # decoder, kind order: static, dynamic; direction order: root graph, leaf graph
        "lstm_wi": uni(r, 2, 4 * D, D), "lstm_wh": uni(r, 2, 4 * D, D),
        "lstm_bi": uni(r, 2, 4 * D), "lstm_bh": uni(r, 2, 4 * D),
        "tree_wiou": lin(4, D, 3 * D), "tree_uiou": lin(4, D, 3 * D), "tree_biou": torch.zeros(4, 1, 3 * D),
        "tree_wf": lin(4, D, D), "tree_uf": lin(4, D, D), "tree_bf": torch.zeros(4, 1, D),
        "strans_w": lin(1, 3 * D, D), "strans_b": bias(1, 3 * D, D),
        "dtrans_w": lin(1, 6 * D, D), "dtrans_b": bias(1, 6 * D, D),
        "pred_w1": lin(2, D, D // 2), "pred_b1": bias(2, D, D // 2),
        "pred_w2": lin(2, D // 2, 1), "pred_b2": bias(2, D // 2, 1),
    }


class SeedDropout:
    """Dropout masks from one generator per seed, so a seed's run does not depend on its companions."""

    def __init__(self, seeds, device, pool=2_000_000):
        self.gens = [torch.Generator(device).manual_seed(s) for s in seeds]
        self.buf = torch.empty(len(seeds), pool, device=device)
        self.at = pool

    def __call__(self, shape, p):
        n = math.prod(shape)
        if self.at + n > self.buf.shape[1]:
            for row, g in zip(self.buf, self.gens):
                row.uniform_(generator=g)
            self.at = 0
        u = self.buf[:, self.at:self.at + n]
        self.at += n
        return (u >= p).view(len(self.gens), *shape) * (1.0 / (1.0 - p))


class CTCP:
    def __init__(self, seeds, meta, device):
        self.seeds, self.S, self.meta, self.device = list(seeds), len(seeds), meta, device
        S = self.S
        init = [_init_one(s) for s in self.seeds]
        self.p = {k: torch.stack([i[k] for i in init]).to(device) for k in init[0]}
        # 2S LSTMs as one block-diagonal LSTM: a single cuDNN call, zero cross-talk.
        H = 2 * S * D
        n = 2 * S
        def block(x):  # [S,2,4D,D] -> [4H,H]
            x = x.reshape(n, 4, D, D)
            big = torch.zeros(4, H, H, device=device)
            for i in range(n):
                big[:, i * D:(i + 1) * D, i * D:(i + 1) * D] = x[i]
            return big.reshape(4 * H, H)
        self.block = block
        mask = block(torch.ones(S, 2, 4 * D, D, device=device))
        self.lstm_mask = mask
        for k in ("lstm_wi", "lstm_wh"):
            self.p[k] = block(self.p[k])
        for k in ("lstm_bi", "lstm_bh"):
            self.p[k] = self.p[k].reshape(n, 4, D).permute(1, 0, 2).reshape(4 * H)
        # nn.LSTM only provides the contiguous weight buffer cuDNN wants; its tensors are the parameters
        self.rnn = torch.nn.LSTM(H, H, device=device)
        with torch.no_grad():
            for k, q in zip(("lstm_wi", "lstm_wh", "lstm_bi", "lstm_bh"), self.rnn._flat_weights):
                q.copy_(self.p[k])
                self.p[k] = q
        for v in self.p.values():
            v.requires_grad_(True)
        self.role = torch.tensor([0, 0, 1], device=device)
        self.drop = SeedDropout(self.seeds, device)
        self.state = torch.zeros(S, meta["state_rows"], D, device=device)
        self.training = True

    def static_init(self, n_users):
        t = torch.empty(self.S, n_users, D, device=self.device)
        for row, s in zip(t, self.seeds):
            row.uniform_(0, 1, generator=torch.Generator(self.device).manual_seed(s + 10_000))
        return t

    def n_params(self):
        """Trainable parameters of a single seed's model, including its static user table."""
        dense = sum(v.numel() for k, v in self.p.items() if k not in ("lstm_wi", "lstm_wh")) // self.S
        return dense + 2 * 2 * 4 * D * D + self.meta["users"] * D

    def reset(self):
        self.state.zero_()

    # ---- evolution module -------------------------------------------------------------
    def encode(self, read, uniq, slot, weight, gap):
        """One interaction batch -> updated states [S, 3*B, D] for the rows in ``uniq``."""
        p, S, B = self.p, self.S, gap.shape[1]
        st = self.state.index_select(1, torch.cat([read.long(), uniq]))
        raw = st[:, :3 * B].view(S, 3, B, D).transpose(1, 2).reshape(S, 1, B, 3 * D).expand(S, 3, B, 3 * D)
        w, b = p["time_w"][:, self.role], p["time_b"][:, self.role]
        te = torch.cos(gap[None, :, :, None] * w[:, :, None] + b[:, :, None])
        x = torch.cat([raw, te], -1).view(3 * S, B, 3 * D + TD)
        x = torch.baddbmm(p["msg_b1"].flatten(0, 1), x, p["msg_w1"].flatten(0, 1)).relu()
        x = torch.baddbmm(p["msg_b2"].flatten(0, 1), x, p["msg_w2"].flatten(0, 1)).relu()
        x = x.view(S, 3 * B, D) * weight[None, :, None]
        m = torch.zeros_like(x).index_add(1, slot, x).view(3 * S, B, D)
        h = st[:, 3 * B:].reshape(3 * S, B, D)
        gi = torch.baddbmm(p["gru_bi"].flatten(0, 1), m, p["gru_wi"].flatten(0, 1))
        gh = torch.baddbmm(p["gru_bh"].flatten(0, 1), h, p["gru_wh"].flatten(0, 1))
        ri, zi, ni = gi.chunk(3, -1)
        rh, zh, nh = gh.chunk(3, -1)
        z = torch.sigmoid(zi + zh)
        cand = torch.tanh(ni + torch.sigmoid(ri + rh) * nh)
        return torch.lerp(cand, h, z).view(S, 3 * B, D)

    def commit(self, uniq, new):
        self.state.index_copy_(1, uniq, new.detach())

    # ---- cascade embedding + prediction -----------------------------------------------
    def decode(self, new, t, static_rows):
        """Predict log2(increment+1) for the ``t`` target cascades finishing in this batch."""
        p, S = self.p, self.S
        nT, L, N, E = t["nT"], t["L"], t["N"], t["E"]
        slot = p["slot"]
        # users along the diffusion sequence, then graph nodes for the root and leaf graphs
        dyn = self.state.index_select(1, t["state_idx"])
        sta = static_rows.index_select(1, t["static_idx"])
        if self.training:
            sta = sta * self.drop((nT * L + 2 * N, D), FEAT_DROP)
        x = torch.stack([sta, dyn], 1)  # [S, kind, nT*L + 2N, D]

        # temporal: 2S LSTMs over (user + time-slot + position)
        seq = x[:, :, :nT * L].view(S, 2, nT, L, D)
        seq = seq + slot.index_select(1, t["seq_slot"]).view(S, 1, nT, L, D) + p["pos"][:, None, None, :L]
        seq = seq.permute(3, 2, 0, 1, 4).reshape(L, nT, 2 * S * D)
        out = self.rnn(seq)[0]
        temporal = out[t["last"], t["arange"]].view(nT, S, 2, D).permute(1, 2, 0, 3)  # [S,2,nT,D]

        # structural: Tree-LSTM on the root graph (leaves->root) and leaf graph (root->leaves).
        # Synchronous sweeps repeated `depth` times equal a topological traversal.
        nodes = x[:, :, nT * L:].reshape(4 * S, N, D)
        wx = torch.baddbmm(p["tree_biou"].flatten(0, 1), nodes, p["tree_wiou"].flatten(0, 1))
        h, c = self._tree_gate(wx, None, S, N)
        if t["depth"]:
            te = slot.index_select(1, t["edge_slot"]).repeat(1, 2, 1)[:, None].expand(S, 2, 2 * E, D).reshape(2 * S, 2 * E, D)
            wf = torch.baddbmm(p["tree_bf"].flatten(0, 1), nodes, p["tree_wf"].flatten(0, 1))
            wf = wf.view(2 * S, 2 * N, D).index_select(1, t["edge_dst"])
            uf, uiou = p["tree_uf"].flatten(0, 1), p["tree_uiou"].flatten(0, 1)
            zero = nodes.new_zeros(2 * S, 2 * N, D)
            for _ in range(t["depth"]):
                he = h.index_select(1, t["edge_src"]) + te
                f = torch.sigmoid(torch.bmm(he.view(4 * S, E, D), uf).view(2 * S, 2 * E, D) + wf)
                cs = zero.index_add(1, t["edge_dst"], f * c.index_select(1, t["edge_src"]))
                hs = zero.index_add(1, t["edge_dst"], he)
                h, c = self._tree_gate(torch.baddbmm(wx, hs.view(4 * S, N, D), uiou), cs, S, N)
        ro = nodes.new_zeros(2 * S, 2 * nT, D).index_add(1, t["node_graph"], h * t["node_w"][None, :, None])
        ro = ro.view(S, 2, 2, nT, D)
        if self.training:
            ro = ro * self.drop((2, 2, nT, D), TREE_DROP)

        newest = new.index_select(1, t["newest"]).view(S, 3, nT, D)
        cas = newest[:, 2] + p["global"].index_select(1, t["global_slot"])
        s = torch.cat([temporal[:, 0], ro[:, 0, 0], ro[:, 0, 1]], -1)
        d = torch.cat([newest[:, 0], newest[:, 1], cas, temporal[:, 1], ro[:, 1, 0], ro[:, 1, 1]], -1)
        s = torch.baddbmm(p["strans_b"][:, 0], s, p["strans_w"][:, 0]).relu()
        d = torch.baddbmm(p["dtrans_b"][:, 0], d, p["dtrans_w"][:, 0]).relu()
        y = torch.stack([s, d], 1).view(2 * S, nT, D)
        y = torch.baddbmm(p["pred_b1"].flatten(0, 1), y, p["pred_w1"].flatten(0, 1)).relu()
        y = torch.baddbmm(p["pred_b2"].flatten(0, 1), y, p["pred_w2"].flatten(0, 1)).view(S, 2, nT)
        return LAMBDA * y[:, 0] + (1 - LAMBDA) * y[:, 1]

    @staticmethod
    def _tree_gate(iou, c_in, S, N):
        i, o, u = iou.chunk(3, -1)
        c = (torch.sigmoid(i) * torch.tanh(u)).view(2 * S, 2 * N, D)
        if c_in is not None:
            c = c + c_in
        return torch.sigmoid(o).reshape(2 * S, 2 * N, D) * torch.tanh(c), c


class LazyAdam:
    """Adam for the static user table that touches only the rows used in a step.

    Dense Adam keeps moving a row after its gradient becomes zero (momentum decay). Those
    skipped updates form a geometric series with the bias corrections as weights, so they
    are applied in closed form when the row is next needed (``ctcp.tests.check_upstream``
    compares the result with torch's dense Adam).
    """

    def __init__(self, table, n_trainable, max_steps, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.x, self.n, self.lr, self.b1, self.b2, self.eps = table, n_trainable, lr, b1, b2, eps
        S, _, d = table.shape
        dev = table.device
        self.m = torch.zeros(S, n_trainable, d, device=dev)
        self.v = torch.zeros(S, n_trainable, d, device=dev)
        self.tau = torch.zeros(n_trainable, dtype=torch.long, device=dev)
        self.t = 0
        self.r = b1 / math.sqrt(b2)
        s = np.arange(1, max_steps + 402, dtype=np.float64)
        c = np.sqrt(1 - b2 ** s) / (1 - b1 ** s)
        tail = np.zeros(max_steps + 402)
        for i in range(max_steps + 400, -1, -1):  # tail[t] = sum_{j>=1} r^j c(t+j)
            tail[i] = self.r * (c[i] + tail[i + 1])
        self.tail = torch.from_numpy(tail).float().to(dev)

    def _caught_up(self, idx):
        x, m, v = self.x.index_select(1, idx), self.m.index_select(1, idx), self.v.index_select(1, idx)
        tau = self.tau.index_select(0, idx)
        k = (self.t - tau).float()[None, :, None]
        w = self.tail.index_select(0, tau)[None, :, None] - self.r ** k * self.tail[self.t]
        # Epsilon is the one term outside the geometric series; take its bias correction at the
        # momentum-weighted mean skipped step (1/(1-b1), or half the gap if shorter).
        at = tau.float() + (0.5 * (k.flatten() + 1)).clamp(1, 1 / (1 - self.b1))
        eps = self.eps * (1 - self.b2 ** at).sqrt()[None, :, None]
        x = x - self.lr * w * m / (v.sqrt() + eps)
        return x, m * self.b1 ** k, v * self.b2 ** k

    def fetch(self, idx):
        self.idx = idx
        self.row, self.rm, self.rv = self._caught_up(idx)
        self.row.requires_grad_(True)
        return self.row

    @torch.no_grad()
    def step(self):
        self.t += 1
        g = self.row.grad
        m = self.rm.mul_(self.b1).add_(g, alpha=1 - self.b1)
        v = self.rv.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
        denom = (v.sqrt() / math.sqrt(1 - self.b2 ** self.t)).add_(self.eps)
        x = self.row.detach().addcdiv(m, denom, value=-self.lr / (1 - self.b1 ** self.t))
        self.x.index_copy_(1, self.idx, x)
        self.m.index_copy_(1, self.idx, m)
        self.v.index_copy_(1, self.idx, v)
        self.tau.index_fill_(0, self.idx, self.t)

    @torch.no_grad()
    def flush(self, chunk=20_000):
        """Bring every trainable row up to the current step (before evaluation)."""
        for lo in range(0, self.n, chunk):
            idx = torch.arange(lo, min(lo + chunk, self.n), device=self.x.device)
            x, m, v = self._caught_up(idx)
            self.x[:, idx], self.m[:, idx], self.v[:, idx] = x, m, v
        self.tau.fill_(self.t)
