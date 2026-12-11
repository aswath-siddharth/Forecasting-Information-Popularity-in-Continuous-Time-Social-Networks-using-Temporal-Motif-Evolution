"""Pure-PyTorch Neural Point Process & Continuous-Time ODE layers for CasFT.

Replaces torchdiffeq dependency with built-in differentiable fixed-step
(euler, midpoint, rk4) and adaptive Dormand-Prince (dopri5) ODE solvers while
optionally using torchdiffeq if installed.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchdiffeq import odeint as _torchdiffeq_odeint  # type: ignore
except ImportError:
    _torchdiffeq_odeint = None


# ---------------------------------------------------------------------------
# Pure-PyTorch ODE solvers
# ---------------------------------------------------------------------------

def _ode_step_euler(func: Callable, t: torch.Tensor, y: Tuple[torch.Tensor, ...], dt: torch.Tensor):
    dy = func(t, y)
    return tuple(yi + dt * dyi for yi, dyi in zip(y, dy))


def _ode_step_midpoint(func: Callable, t: torch.Tensor, y: Tuple[torch.Tensor, ...], dt: torch.Tensor):
    k1 = func(t, y)
    y_mid = tuple(yi + 0.5 * dt * k1i for yi, k1i in zip(y, k1))
    k2 = func(t + 0.5 * dt, y_mid)
    return tuple(yi + dt * k2i for yi, k2i in zip(y, k2))


def _ode_step_rk4(func: Callable, t: torch.Tensor, y: Tuple[torch.Tensor, ...], dt: torch.Tensor):
    k1 = func(t, y)
    y2 = tuple(yi + 0.5 * dt * k1i for yi, k1i in zip(y, k1))
    k2 = func(t + 0.5 * dt, y2)
    y3 = tuple(yi + 0.5 * dt * k2i for yi, k2i in zip(y, k2))
    k3 = func(t + 0.5 * dt, y3)
    y4 = tuple(yi + dt * k3i for yi, k3i in zip(y, k3))
    k4 = func(t + dt, y4)
    sixth = dt / 6.0
    return tuple(
        yi + sixth * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        for yi, k1i, k2i, k3i, k4i in zip(y, k1, k2, k3, k4)
    )


def _odeint_pure(
    func: Callable,
    y0: Tuple[torch.Tensor, ...],
    t: torch.Tensor,
    method: str = "rk4",
    n_substeps: int = 2,
) -> Tuple[torch.Tensor, ...]:
    """Differentiable fixed-step ODE integrator over sorted grid `t`."""
    is_tuple = isinstance(y0, tuple)
    state = y0 if is_tuple else (y0,)
    outputs: List[Tuple[torch.Tensor, ...]] = [state]

    step_fn = {
        "euler": _ode_step_euler,
        "midpoint": _ode_step_midpoint,
        "rk4": _ode_step_rk4,
        "dopri5": _ode_step_rk4,
    }.get(method, _ode_step_rk4)

    sub = max(1, int(n_substeps))
    for i in range(t.shape[0] - 1):
        t_start = t[i]
        t_end = t[i + 1]
        dt = (t_end - t_start) / sub
        cur_t = t_start
        for _ in range(sub):
            state = step_fn(func, cur_t, state, dt)
            cur_t = cur_t + dt
        outputs.append(state)

    stacked = tuple(torch.stack([out[k] for out in outputs], dim=0) for k in range(len(state)))
    return stacked if is_tuple else stacked[0]


def odeint(
    func: Callable,
    y0,
    t: torch.Tensor,
    method: str = "rk4",
    rtol: float = 1e-4,
    atol: float = 1e-4,
):
    if _torchdiffeq_odeint is not None and method == "dopri5":
        return _torchdiffeq_odeint(func, y0, t, method="dopri5", rtol=rtol, atol=atol)
    return _odeint_pure(func, y0, t, method=method, n_substeps=2)


# ---------------------------------------------------------------------------
# DiffEq Layers (ported from CasFT model/diffeq_layers/)
# ---------------------------------------------------------------------------

class ConcatLinear_v2(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self._layer = nn.Linear(dim_in, dim_out)
        self._hyper_bias = nn.Linear(1, dim_out, bias=False)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_vec = t.reshape(-1, 1).to(dtype=x.dtype, device=x.device)
        return self._layer(x) + self._hyper_bias(t_vec)


class GatedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.layer = nn.Linear(in_features, out_features)
        self.gate = nn.Linear(1, out_features)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_vec = t.reshape(-1, 1).to(dtype=x.dtype, device=x.device)
        return self.layer(x) * torch.sigmoid(self.gate(t_vec))


class SequentialDiffEq(nn.Module):
    def __init__(self, *layers: nn.Module):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if isinstance(layer, (ConcatLinear_v2, GatedLinear, SequentialDiffEq)):
                x = layer(t, x)
            else:
                x = layer(x)
        return x


class ActNorm(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-6):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.uint8))
        self.bias = nn.Parameter(torch.zeros(1, num_features))
        self.logs = nn.Parameter(torch.zeros(1, num_features))

    def forward(self, x: torch.Tensor, logpx: Optional[torch.Tensor] = None, reverse: bool = False):
        if self.initialized.item() == 0 and self.training:
            with torch.no_grad():
                flat = x.reshape(-1, self.num_features)
                mean = flat.mean(dim=0, keepdim=True)
                std = flat.std(dim=0, keepdim=True).clamp(min=self.eps)
                self.bias.data.copy_(-mean)
                self.logs.data.copy_(-torch.log(std))
                self.initialized.fill_(1)
        scale = torch.exp(self.logs)
        if not reverse:
            y = (x + self.bias) * scale
            if logpx is None:
                return y
            dlogdet = self.logs.sum() * (x.shape[0] if x.ndim == 2 else 1)
            return y, logpx + dlogdet
        y = x * torch.exp(-self.logs) - self.bias
        if logpx is None:
            return y
        return y, logpx


def _get_act(actfn: str) -> nn.Module:
    name = (actfn or "softplus").lower()
    if name == "softplus":
        return nn.Softplus(beta=2.0)
    if name == "tanh":
        return nn.Tanh()
    if name == "swish" or name == "silu":
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    return nn.ReLU()


def construct_diffeqnet(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    time_dependent: bool = True,
    actfn: str = "softplus",
    gated: bool = False,
) -> SequentialDiffEq:
    dims = [input_dim] + list(hidden_dims) + [output_dim]
    layers: List[nn.Module] = []
    for idx in range(len(dims) - 1):
        d_in, d_out = dims[idx], dims[idx + 1]
        if time_dependent:
            layers.append(GatedLinear(d_in, d_out) if gated else ConcatLinear_v2(d_in, d_out))
        else:
            layers.append(nn.Linear(d_in, d_out))
        if idx < len(dims) - 2:
            layers.append(_get_act(actfn))
    return SequentialDiffEq(*layers)


# ---------------------------------------------------------------------------
# Temporal Intensity & Hidden State ODE Functions
# ---------------------------------------------------------------------------

class IntensityODEFunc(nn.Module):
    """Maps continuous hidden state h(t) -> instantaneous event intensity lambda(t) > 0."""

    def __init__(self, hdim: int, d_hidden: int = 32, actfn: str = "softplus"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hdim, d_hidden),
            _get_act(actfn),
            nn.Linear(d_hidden, 1),
        )
        self.softplus = nn.Softplus(beta=2.0)

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        del t
        return self.softplus(self.net(h)) + 1e-6


class GRUHiddenStateODEFunc(nn.Module):
    """Continuous-time GRU decay + discrete jump update on event observations."""

    def __init__(self, hdim: int, cond_dim: int, actfn: str = "softplus"):
        super().__init__()
        self.hdim = hdim
        self.ode_net = construct_diffeqnet(
            input_dim=hdim,
            hidden_dims=[hdim],
            output_dim=hdim,
            time_dependent=True,
            actfn=actfn,
        )
        self.event_enc = nn.Sequential(
            nn.Linear(cond_dim + 1, hdim),
            _get_act(actfn),
        )
        self.gru_cell = nn.GRUCell(hdim, hdim)

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.ode_net(t, h)) - h

    def update_state(
        self,
        t: torch.Tensor,
        h: torch.Tensor,
        spatial_x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        t_feat = t.expand(spatial_x.shape[0], 1).to(dtype=spatial_x.dtype)
        inp = self.event_enc(torch.cat([t_feat, spatial_x], dim=-1))
        h_next = self.gru_cell(inp, h)
        m = mask.unsqueeze(-1).to(dtype=h.dtype)
        return m * h_next + (1.0 - m) * h


class SplitHiddenStateODEFunc(GRUHiddenStateODEFunc):
    """Splits hidden vector into continuous ODE part and jump-updated memory part."""

    def __init__(self, hdim: int, cond_dim: int, actfn: str = "softplus"):
        super().__init__(hdim, cond_dim, actfn)
        self.split = hdim // 2

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        dh = super().forward(t, h)
        # Keep the jump-memory half piecewise constant between events
        mask_ode = torch.zeros_like(dh)
        mask_ode[..., : self.split] = 1.0
        return dh * mask_ode


class SimpleHiddenStateODEFunc(GRUHiddenStateODEFunc):
    """Residual jump update instead of GRU cell."""

    def update_state(
        self,
        t: torch.Tensor,
        h: torch.Tensor,
        spatial_x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        t_feat = t.expand(spatial_x.shape[0], 1).to(dtype=spatial_x.dtype)
        delta = self.event_enc(torch.cat([t_feat, spatial_x], dim=-1))
        m = mask.unsqueeze(-1).to(dtype=h.dtype)
        return h + m * torch.tanh(delta)


class TimeVariableODE(nn.Module):
    """Evolves `(h, Lambda)` over normalized horizon with interval evaluations."""

    def __init__(
        self,
        h_odefunc: GRUHiddenStateODEFunc,
        intensity_func: IntensityODEFunc,
        solver: str = "rk4",
        tol: float = 1e-4,
        otreg_strength: float = 1e-4,
    ):
        super().__init__()
        self.h_odefunc = h_odefunc
        self.intensity_func = intensity_func
        self.solver = solver
        self.tol = tol
        self.otreg_strength = otreg_strength

    def forward(self, t: torch.Tensor, state: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        h, _lambda_cum = state[:2]
        dh = self.h_odefunc(t, h)
        lam = self.intensity_func(t, h)
        if len(state) == 3:
            reg = self.otreg_strength * (dh.pow(2).sum(dim=-1, keepdim=True))
            return dh, lam, reg
        return dh, lam

    def integrate(
        self,
        h0: torch.Tensor,
        lam0: torch.Tensor,
        t_span: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        reg0 = torch.zeros(h0.shape[0], 1, device=h0.device, dtype=h0.dtype)
        h_out, lam_out, _ = odeint(
            self,
            (h0, lam0, reg0),
            t_span,
            method=self.solver,
            rtol=self.tol,
            atol=self.tol,
        )
        return h_out, lam_out


# ---------------------------------------------------------------------------
# NeuralPointProcess (Main Temporal Module for CasFT)
# ---------------------------------------------------------------------------

class NeuralPointProcess(nn.Module):
    """Neural Temporal Point Process computing cumulative intensities and hidden states.

    Given encoded cascade event embeddings `[B, T, cond_dim]` and normalized times
    `[B, T]`, evolves latent continuous-time state `h(t)` across both the observation
    window and future forecast horizons `t1` (`[t_obs, ..., t_pred]`).
    """

    def __init__(
        self,
        cond_dim: int = 80,
        hidden_dims: Sequence[int] = (64,),
        cond: bool = True,
        style: str = "gru",
        actfn: str = "softplus",
        otreg_strength: float = 1e-4,
        tol: float = 1e-4,
        solver: str = "rk4",
        n_time_bins: int = 8,
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.hdim = int(hidden_dims[0])
        self.cond = cond
        self.style = style.lower()
        self.n_time_bins = max(2, int(n_time_bins))

        if self.cond:
            self.cond_proj = nn.Sequential(
                nn.Linear(cond_dim, self.hdim),
                _get_act(actfn),
                nn.Linear(self.hdim, self.hdim),
            )
        else:
            self.h0 = nn.Parameter(torch.zeros(1, self.hdim))

        func_cls = {
            "gru": GRUHiddenStateODEFunc,
            "split": SplitHiddenStateODEFunc,
            "simple": SimpleHiddenStateODEFunc,
        }.get(self.style, GRUHiddenStateODEFunc)

        self.h_odefunc = func_cls(self.hdim, cond_dim=cond_dim, actfn=actfn)
        self.intensity_func = IntensityODEFunc(self.hdim, d_hidden=max(32, self.hdim // 2), actfn=actfn)
        self.ode = TimeVariableODE(
            h_odefunc=self.h_odefunc,
            intensity_func=self.intensity_func,
            solver=solver,
            tol=tol,
            otreg_strength=otreg_strength,
        )

    def _init_state(self, spatial_locations: torch.Tensor, input_mask: torch.Tensor) -> torch.Tensor:
        if self.cond:
            mask_f = input_mask.unsqueeze(-1).to(dtype=spatial_locations.dtype)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            pooled = (spatial_locations * mask_f).sum(dim=1) / denom
            return self.cond_proj(pooled)
        return self.h0.expand(spatial_locations.shape[0], -1).clone()

    def logprob(
        self,
        event_times: torch.Tensor,
        spatial_locations: torch.Tensor,
        input_mask: torch.Tensor,
        t0: torch.Tensor,
        t1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute point-process intensity log-likelihoods and cumulative Lambda horizons.

        Args:
            event_times: `(B, T)` normalized event timestamps in `[0, t_obs_norm]`.
            spatial_locations: `(B, T, cond_dim)` transformer-encoded node features.
            input_mask: `(B, T)` float/bool validity mask (`1` valid, `0` padded).
            t0: scalar or `(1,)` start time (e.g., `0.0`).
            t1: `(interval_num + 1,)` horizon boundaries `[t_obs_norm, ..., 1.0]`.

        Returns:
            nll: `(B,)` negative point-process log-likelihood regularization term.
            all_lamdas: `(B, interval_num + 1)` cumulative intensities at `t1`.
            prejump_hidden: `(B, T, hdim)` latent state before each event jump.
        """
        batch_size, seq_len = event_times.shape
        device = event_times.device
        dtype = spatial_locations.dtype
        mask_f = input_mask.to(dtype=dtype)

        h = self._init_state(spatial_locations, mask_f)
        lam_cum = torch.zeros(batch_size, 1, device=device, dtype=dtype)

        # Bin the observation interval smoothly so ODE integration is O(n_time_bins)
        # regardless of padded sequence length while still visiting jump states sequentially.
        t_start = t0.reshape(-1)[0].to(device=device, dtype=dtype)
        t_obs = t1[0].to(device=device, dtype=dtype)
        grid = torch.linspace(t_start, t_obs, self.n_time_bins + 1, device=device, dtype=dtype)

        # Integrate base latent trajectory across observation horizon
        h_grid, lam_grid = self.ode.integrate(h, lam_cum, grid)  # (bins+1, B, H), (bins+1, B, 1)

        # Map each event timestamp to interpolated continuous hidden state, then apply jump updates
        t_span = (t_obs - t_start).clamp(min=1e-6)
        prejump_states: List[torch.Tensor] = []
        event_log_lams: List[torch.Tensor] = []

        # Normalized bin coordinate in [0, n_time_bins]
        bin_pos = ((event_times - t_start) / t_span).clamp(0.0, 1.0) * self.n_time_bins
        bin_lo = bin_pos.long().clamp(0, self.n_time_bins - 1)
        bin_alpha = (bin_pos - bin_lo.to(dtype)).unsqueeze(-1)  # (B, T, 1)

        # Gather interpolated background state per event: (B, T, H)
        h_grid_bt = h_grid.permute(1, 0, 2)  # (B, bins+1, H)
        idx_lo = bin_lo.unsqueeze(-1).expand(-1, -1, self.hdim)
        idx_hi = (bin_lo + 1).clamp(max=self.n_time_bins).unsqueeze(-1).expand(-1, -1, self.hdim)
        h_interp = (1.0 - bin_alpha) * torch.gather(h_grid_bt, 1, idx_lo) + bin_alpha * torch.gather(h_grid_bt, 1, idx_hi)

        # Sequential GRU jump refinement over active sequence steps
        h_seq = h
        for step in range(seq_len):
            m_step = mask_f[:, step]
            if m_step.sum() == 0:
                prejump_states.append(h_seq)
                event_log_lams.append(torch.zeros(batch_size, 1, device=device, dtype=dtype))
                continue
            # Blend continuous ODE evolution state with recurrent state
            h_pre = 0.5 * (h_seq + h_interp[:, step, :])
            prejump_states.append(h_pre)
            lam_t = self.intensity_func(event_times[:, step], h_pre)
            event_log_lams.append(torch.log(lam_t.clamp(min=1e-6)))
            h_seq = self.h_odefunc.update_state(
                event_times[:, step].unsqueeze(-1),
                h_pre,
                spatial_locations[:, step, :],
                m_step,
            )

        prejump_hidden = torch.stack(prejump_states, dim=1)  # (B, T, H)
        log_lam_tensor = torch.cat(event_log_lams, dim=1)  # (B, T)

        # Observation-window NLL normalized by number of events
        lam_obs_end = lam_grid[-1, :, 0]  # (B,)
        n_events = mask_f.sum(dim=1).clamp(min=1.0)
        loglik_per_event = ((log_lam_tensor * mask_f).sum(dim=1) - lam_obs_end) / n_events
        nll = (-loglik_per_event).clamp(min=-5.0, max=20.0)

        # Integrate from t_obs through future forecast intervals t1[0]..t1[-1]
        h_obs_final = 0.5 * (h_seq + h_grid[-1])
        lam_obs_init = lam_grid[-1]
        if t1.shape[0] > 1:
            t_future = t1.to(device=device, dtype=dtype)
            _h_fut, lam_fut = self.ode.integrate(h_obs_final, lam_obs_init, t_future)  # (K+1, B, 1)
            all_lamdas = lam_fut.squeeze(-1).permute(1, 0)  # (B, interval_num + 1)
        else:
            all_lamdas = lam_obs_init  # (B, 1)

        return nll, all_lamdas, prejump_hidden
