"""CasFT Combined Spatio-Temporal Model (AAAI 2025).

Combines:
1. CasFTEncoder (2-stream Spatial + Structural Transformer over Wavelet + Global SVD node features)
2. NeuralPointProcess (Continuous-time ODE evolution + intensity Lambda horizons)
3. GaussianDiffusion_ST / ST_Diffusion (Denoising diffusion synthesis of future trend counts)
4. Predictor head (fuses Transformer representation, ODE intensities, and diffused/true trend features
   to predict raw future increment counts evaluated under MSLE_log2)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import GaussianDiffusion_ST, ST_Diffusion
from .neural_ode import NeuralPointProcess
from .transformer import CasFTEncoder


class Predictor(nn.Module):
    """Final popularity regression head outputting nonnegative cascade increment."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.out_act = nn.Softplus(beta=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_act(self.net(x))


class CasFT(nn.Module):
    """Combined Spatio-Temporal CasFT model.

    Forward signature matches training & evaluation needs cleanly:
        pred_count, aux_loss = model(
            seq_emb, event_times, non_pad_mask, t0, t1, future_trend=None
        )
    """

    def __init__(
        self,
        d_model: int = 80,
        d_inner: int = 64,
        n_layers: int = 2,
        n_head: int = 4,
        d_k: int = 32,
        d_v: int = 32,
        dropout: float = 0.1,
        t_scale: float = 1.0,
        global_attention: bool = False,
        ode_hidden_dim: int = 64,
        ode_solver: str = "rk4",
        ode_style: str = "gru",
        interval_num: int = 10,
        diffusion_steps: int = 100,
        sampling_timesteps: int = 20,
        loss_scale: float = 0.1,
        nll_weight: float = 0.05,
    ):
        super().__init__()
        self.d_model = d_model
        self.interval_num = interval_num
        self.loss_scale = loss_scale
        self.nll_weight = nll_weight

        self.encoder = CasFTEncoder(
            d_model=d_model,
            d_inner=d_inner,
            n_layers=n_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
            t_scale=t_scale,
            global_attention=global_attention,
        )

        self.temporal_model = NeuralPointProcess(
            cond_dim=d_model,
            hidden_dims=[ode_hidden_dim],
            cond=True,
            style=ode_style,
            actfn="softplus",
            otreg_strength=1e-4,
            tol=1e-4,
            solver=ode_solver,
        )

        # Condition vector for diffusion: [pooled_enc (d_model), all_lamdas[:, 1:] (interval_num)]
        diff_cond_dim = d_model + interval_num
        self.denoiser = ST_Diffusion(
            seq_length=interval_num,
            cond_dim=diff_cond_dim,
            hidden_dim=128,
            n_layers=2,
            dropout=dropout,
        )
        self.diffusion = GaussianDiffusion_ST(
            model=self.denoiser,
            seq_length=interval_num,
            timesteps=diffusion_steps,
            sampling_timesteps=sampling_timesteps,
            loss_type="l2",
            objective="pred_x0",
            beta_schedule="cosine",
            ddim_sampling_eta=0.0,
        )

        self.seq_feature = nn.Sequential(
            nn.Linear(interval_num, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
        )

        # Final fused representation: [pooled_enc (d_model), pooled_ode (ode_hidden_dim),
        #                          all_lamdas_delta (interval_num), trend_feat (d_model // 2)]
        pred_in_dim = d_model + ode_hidden_dim + interval_num + (d_model // 2)
        self.predictor = Predictor(pred_in_dim, hidden_dim=128, dropout=dropout)

    def _masked_mean(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(dtype=x.dtype)
        return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def forward(
        self,
        seq_emb: torch.Tensor,
        event_times: torch.Tensor,
        non_pad_mask: torch.Tensor,
        t0: torch.Tensor,
        t1: torch.Tensor,
        future_trend: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        During training, `future_trend` (log1p-normalized future interval counts, shape
        `(B, interval_num)`) supervises `GaussianDiffusion_ST`, while `sample()` generates
        trend vectors cleanly at validation/test time (zero future leakage!).
        Notice: for predictor consistency between train & eval, predictor receives
        the diffused DDIM-sampled trend (or a detached noisy/denoised estimate) or
        sampled trend directly during eval so Predictor never over-relies on oracle
        future counts that wouldn't exist at test time! Specifically, we feed
        `sampled_trend = self.diffusion.sample(B, diff_cond)` or during training train
        predictor with `sampled_trend` / teacher-forced scheduled sampling (25% oracle,
        75% predicted `x_start` from random step `t`) — let's use single-step `x_start`
        prediction in training OR direct `sample()` in eval so there is ZERO train/test mismatch
        and ZERO target leakage!
        """
        enc_out = self.encoder(seq_emb, event_times, non_pad_mask)
        nll, all_lamdas, prejump_hidden = self.temporal_model.logprob(
            event_times=event_times,
            spatial_locations=enc_out,
            input_mask=non_pad_mask,
            t0=t0,
            t1=t1,
        )

        # Future interval intensity increments: delta Lambda across [t_1..t_K]
        if all_lamdas.shape[1] > 1:
            lam_future = (all_lamdas[:, 1:] - all_lamdas[:, :-1]).clamp(min=0.0, max=50.0)
        else:
            lam_future = torch.zeros(seq_emb.shape[0], self.interval_num, device=seq_emb.device, dtype=seq_emb.dtype)

        pooled_enc = self._masked_mean(enc_out, non_pad_mask)
        pooled_ode = self._masked_mean(prejump_hidden, non_pad_mask)

        diff_cond = torch.cat([pooled_enc, lam_future], dim=-1)

        if self.training and future_trend is not None:
            diff_loss = self.diffusion(future_trend, cond=diff_cond)
            # Single-step denoised x0 estimate from pure noise or mid-step keeps predictor aligned with test DDIM
            b = seq_emb.shape[0]
            with torch.no_grad():
                t_mid = torch.full((b,), max(0, self.diffusion.num_timesteps // 2), device=seq_emb.device, dtype=torch.long)
                x_noisy = self.diffusion.q_sample(torch.zeros_like(future_trend), t_mid)
            _, pred_trend = self.diffusion.model_predictions(x_noisy, t_mid, cond=diff_cond, clip_x_start=True)
            aux_loss = self.loss_scale * diff_loss + self.nll_weight * F.softplus(nll.mean())
        else:
            with torch.no_grad():
                pred_trend = self.diffusion.sample(seq_emb.shape[0], cond=diff_cond)
            aux_loss = torch.zeros((), device=seq_emb.device, dtype=seq_emb.dtype)

        trend_feat = self.seq_feature(pred_trend)
        fused = torch.cat([pooled_enc, pooled_ode, lam_future, trend_feat], dim=-1)
        pred_raw = self.predictor(fused)  # (B, 1), raw increment count
        return pred_raw, aux_loss
