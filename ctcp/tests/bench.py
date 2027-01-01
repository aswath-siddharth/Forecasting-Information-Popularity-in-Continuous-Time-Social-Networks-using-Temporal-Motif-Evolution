"""Milliseconds per batch (train with target / forward only) -> projected epoch time."""
import sys, time
from pathlib import Path
import torch
from ctcp.model import CTCP, LazyAdam
from ctcp.train import Stream

dev = torch.device("cuda")
st = Stream(Path(sys.argv[1]), dev); tr = st.pack([1]); ev = st.pack([2, 3])
seeds = [int(x) for x in sys.argv[2:]] or [42, 43, 44]
m = CTCP(seeds, st.meta, dev); tab = m.static_init(st.meta["users"])
lz = LazyAdam(tab, st.meta["train_users"], 100000, 1e-4)
opt = torch.optim.Adam(list(m.p.values()), lr=1e-4, fused=True)
def run(b, train, pack):
    r, u, s, w, g = st.batch(b); t = pack.get(b) if pack else None
    if t is None or not train:
        with torch.no_grad():
            n = m.encode(r, u, s, w, g)
            if t is not None: m.decode(n, t, tab.index_select(1, t["users"]))
            m.commit(u, n)
        return
    rows = lz.fetch(t["users"]); n = m.encode(r, u, s, w, g)
    l = ((m.decode(n, t, rows) - t["y"]) ** 2).mean(1).sum()
    for q in m.p.values(): q.grad = None
    l.backward()
    for k in ("lstm_wi", "lstm_wh"): m.p[k].grad.mul_(m.lstm_mask)
    opt.step(); lz.step(); m.commit(u, n)
def clock(bs, train, pack):
    for b in bs[:40]: run(b, train, pack)
    torch.cuda.synchronize(); t = time.time()
    for b in bs[40:]: run(b, train, pack)
    torch.cuda.synchronize(); return (time.time() - t) / len(bs[40:]) * 1e3
tb, eb = sorted(tr.by_batch), sorted(ev.by_batch)
a, f, d = clock(tb[2000:2540], 1, tr), clock(range(540), 0, None), clock(eb[:340], 0, ev)
nb = st.meta["batches"]
ep = (len(tb) * a + (tr.last_batch - len(tb)) * f + len(eb) * d + (nb - len(eb)) * f) / 1e3
print(f"{sys.argv[1]} seeds {seeds}: train {a:.1f} ms, encode {f:.1f} ms, encode+decode {d:.1f} ms; train-target batches {len(tb)}/{nb}; "
      f"epoch ~{ep:.0f}s; vram peak {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
