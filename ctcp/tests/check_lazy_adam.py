"""LazyAdam vs torch's dense Adam on identical sparse gradients spanning 1e-10..1e-1 in scale."""
import torch

from ctcp.model import LazyAdam


def main(rows=400, steps=3000, lr=1e-3):
    g = torch.Generator().manual_seed(0)
    x0 = torch.rand(1, rows, 8, generator=g)
    dense = torch.nn.Parameter(x0.double().clone())
    opt = torch.optim.Adam([dense], lr=lr)
    lazy = LazyAdam(x0.clone(), rows, steps, lr)
    scale = 10 ** (torch.rand(1, rows, 1, generator=g) * 9 - 10)
    worst_read = 0.0
    for _ in range(steps):
        idx = torch.randperm(rows, generator=g)[:6]
        grad = torch.randn(1, 6, 8, generator=g) * scale[:, idx]
        row = lazy.fetch(idx)
        worst_read = max(worst_read, (row.detach() - dense.detach()[:, idx]).abs().max().item())
        row.grad = grad
        lazy.step()
        dense.grad = torch.zeros_like(dense).index_copy(1, idx, grad.double())
        opt.step()
    lazy.flush()
    err = (lazy.x - dense.detach()).abs().amax((0, 2))
    moved = (dense.detach() - x0).abs().amax((0, 2))
    sc = scale.flatten()
    for lo, hi in ((1e-10, 1e-8), (1e-8, 1e-6), (1e-6, 1e-4), (1e-4, 1e-1)):
        k = (sc >= lo) & (sc < hi)
        print(f"gradient scale {lo:.0e}..{hi:.0e}: max error {err[k].max():.1e}, max movement {moved[k].max():.2f}")
    # Only epsilon (1e-8) is approximated: gradients far above it must match closely, and the
    # rest must stay below a single learning-rate step after thousands of steps.
    assert err[sc >= 1e-4].max() < 0.02 * lr and err.max() < lr
    print("PASS")


if __name__ == "__main__":
    main()
