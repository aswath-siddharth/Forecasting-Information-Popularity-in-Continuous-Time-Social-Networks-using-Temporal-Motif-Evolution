"""Pure-PyTorch Spatio-Temporal Diffusion Model (GaussianDiffusion_ST & ST_Diffusion) for CasFT.

Replaces einops dependency with pure PyTorch tensor operations and supports both
DDPM training loss and fast DDIM sampling for future trend interval synthesis.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
    """Extract coefficients at indices `t` and reshape to broadcast over `x_shape`."""
    b = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    scale = 1000.0 / max(1, timesteps)
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine beta schedule (Nichol & Dhariwal, 2021)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000.0) / max(1, half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb)
        emb = x.float().unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ST_Diffusion(nn.Module):
    """Conditional denoising network over future trend interval vectors `(B, interval_num)`.

    Takes noisy trend `x_t` `(B, K)`, diffusion step `t` `(B,)`, and spatio-temporal
    condition `cond` `(B, cond_dim)` to predict denoised `x_0` or noise `eps`.
    """

    def __init__(
        self,
        seq_length: int,
        cond_dim: int = 80,
        hidden_dim: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.x_proj = nn.Linear(seq_length, hidden_dim)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)

        blocks = []
        for _ in range(max(1, n_layers)):
            blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, seq_length),
        )

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.x_proj(x) + self.time_mlp(time)
        if cond is not None:
            h = h + self.cond_proj(cond)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_proj(h)


class GaussianDiffusion_ST(nn.Module):
    """1-D conditional Gaussian diffusion wrapper with DDPM loss & DDIM sampling."""

    def __init__(
        self,
        model: nn.Module,
        seq_length: int,
        timesteps: int = 100,
        sampling_timesteps: int = 20,
        loss_type: str = "l2",
        objective: str = "pred_x0",
        beta_schedule: str = "cosine",
        ddim_sampling_eta: float = 0.0,
    ):
        super().__init__()
        self.model = model
        self.seq_length = seq_length
        self.num_timesteps = int(timesteps)
        self.sampling_timesteps = min(int(sampling_timesteps), self.num_timesteps)
        self.loss_type = loss_type
        self.objective = objective
        self.ddim_sampling_eta = ddim_sampling_eta

        if beta_schedule == "linear":
            betas = linear_beta_schedule(self.num_timesteps)
        else:
            betas = cosine_beta_schedule(self.num_timesteps)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        def _reg(name: str, val: torch.Tensor) -> None:
            self.register_buffer(name, val.to(torch.float32))

        _reg("betas", betas)
        _reg("alphas_cumprod", alphas_cumprod)
        _reg("alphas_cumprod_prev", alphas_cumprod_prev)
        _reg("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        _reg("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        _reg("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        _reg("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))

        # Loss weighting: SNR^(gamma) or uniform
        snr = alphas_cumprod / (1.0 - alphas_cumprod)
        if objective == "pred_noise":
            loss_weight = torch.ones_like(snr)
        elif objective == "pred_x0":
            loss_weight = snr.clamp(max=5.0)
        else:
            loss_weight = snr / (snr + 1.0)
        _reg("loss_weight", loss_weight / loss_weight.mean().clamp(min=1e-6))

    def predict_start_from_noise(self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t: torch.Tensor, t: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0
        ) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape).clamp(min=1e-6)

    def model_predictions(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        clip_x_start: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        model_out = self.model(x, t, cond=cond)
        if self.objective == "pred_noise":
            pred_noise = model_out
            x_start = self.predict_start_from_noise(x, t, pred_noise)
        elif self.objective == "pred_x0":
            x_start = model_out
            if clip_x_start:
                x_start = x_start.clamp(-1.0, 20.0)
            pred_noise = self.predict_noise_from_start(x, t, x_start)
        else:
            raise ValueError(f"Unsupported objective: {self.objective}")
        return pred_noise, x_start

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def p_losses(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_out = self.model(x_t, t, cond=cond)

        target = noise if self.objective == "pred_noise" else x_start
        if self.loss_type == "l1":
            loss = F.l1_loss(model_out, target, reduction="none")
        elif self.loss_type == "smooth_l1":
            loss = F.smooth_l1_loss(model_out, target, reduction="none")
        else:
            loss = F.mse_loss(model_out, target, reduction="none")

        loss_per_sample = loss.flatten(1).mean(dim=1)
        weighted = loss_per_sample * extract(self.loss_weight, t, loss_per_sample.shape)
        return weighted.mean()

    @torch.no_grad()
    def ddim_sample(
        self,
        batch_size: int,
        device: torch.device,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        total_timesteps = self.num_timesteps
        sampling_timesteps = self.sampling_timesteps
        eta = self.ddim_sampling_eta

        times = torch.linspace(-1, total_timesteps - 1, steps=sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        img = torch.randn((batch_size, self.seq_length), device=device)

        for time, time_next in time_pairs:
            time_cond = torch.full((batch_size,), time, device=device, dtype=torch.long)
            pred_noise, x_start = self.model_predictions(img, time_cond, cond=cond, clip_x_start=True)

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = eta * torch.sqrt(((1.0 - alpha / alpha_next) * (1.0 - alpha_next) / (1.0 - alpha)).clamp(min=0.0))
            c = torch.sqrt((1.0 - alpha_next - sigma ** 2).clamp(min=0.0))
            noise = torch.randn_like(img) if eta > 0 else 0.0
            img = x_start * torch.sqrt(alpha_next) + c * pred_noise + sigma * noise

        return img

    def sample(self, batch_size: int, cond: torch.Tensor) -> torch.Tensor:
        """Sample reconstructed future trend vector matching `cond`'s device."""
        return self.ddim_sample(batch_size=batch_size, device=cond.device, cond=cond)

    def forward(
        self,
        x_start: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = x_start.shape[0]
        t = torch.randint(0, self.num_timesteps, (b,), device=x_start.device, dtype=torch.long)
        return self.p_losses(x_start=x_start, t=t, cond=cond)
