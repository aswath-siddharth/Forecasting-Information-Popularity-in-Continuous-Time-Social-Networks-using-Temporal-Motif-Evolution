"""Standard CasMotif Model Architecture for APS Cascade Popularity Forecasting.
BiGRU + LearnedAttentionPooling + BottleneckHead (49,824 parameters).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from pipeline_c.model import BottleneckHead, LearnedAttentionPooling


class CascadeAttentionGRURegressor(nn.Module):
    """Standard CasMotif: LayerNorm(15) -> BiGRU(64) -> LearnedAttentionPooling -> BottleneckHead."""

    def __init__(
        self,
        input_dim: int = 15,
        hidden_size: int = 64,
        num_layers: int = 1,
        attention_dim: int = 64,
        dropout: float = 0.3,
        bidirectional: bool = True,
        pooling_mode: str = "attention",
        use_prior_gate: bool = True,
    ) -> None:
        super().__init__()
        if pooling_mode not in {"attention", "mean", "max", "last"}:
            raise ValueError(f"Unsupported pooling_mode: {pooling_mode}")
        self.bidirectional = bidirectional
        self.pooling_mode = pooling_mode
        self.use_prior_gate = use_prior_gate

        self.input_norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        encoded_dim = hidden_size * (2 if bidirectional else 1)
        self.pooling = (
            LearnedAttentionPooling(encoded_dim, attention_dim)
            if pooling_mode == "attention"
            else None
        )
        self.head = BottleneckHead(encoded_dim, dropout)
        if use_prior_gate:
            self.prior_mlp = nn.Sequential(
                nn.Linear(3, 16),
                nn.GELU(),
                nn.Dropout(0.5),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.prior_mlp[-1].weight)
            nn.init.zeros_(self.prior_mlp[-1].bias)
            self.prior_gate = nn.Parameter(torch.tensor(-4.0))
        else:
            self.prior_mlp = None
            self.prior_gate = None

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        z_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # valid_mask: [B, T] bool (True for valid tokens from data_casmotif.py)
        padding_mask = ~valid_mask
        x = self.input_norm(x)
        lengths = valid_mask.sum(dim=1).clamp_min(1).detach().cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_out, hn = self.gru(packed)
        if self.pooling_mode == "attention":
            hidden, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
            context, _ = self.pooling(hidden, padding_mask)
        elif self.pooling_mode == "mean":
            hidden, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
            vm = valid_mask.unsqueeze(-1)
            context = (hidden * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1)
        elif self.pooling_mode == "max":
            hidden, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
            vm = valid_mask.unsqueeze(-1)
            context = torch.nan_to_num(hidden.masked_fill(~vm, -torch.inf).amax(dim=1), neginf=0.0)
        else:
            context = torch.cat((hn[-2], hn[-1]), dim=-1) if self.bidirectional else hn[-1]
        out = self.head(context)
        if self.use_prior_gate and z_prior is not None and self.prior_mlp is not None and self.prior_gate is not None:
            out = out + torch.sigmoid(self.prior_gate) * self.prior_mlp(z_prior)
        return out

    def init_target_bias(self, target_mean: float) -> None:
        final_linear = self.head.layers[-1]
        if isinstance(final_linear, nn.Linear) and final_linear.bias is not None:
            nn.init.constant_(final_linear.bias, float(target_mean))


class PoolingRegressor(nn.Module):
    """Sequence-free pooling baseline directly over LayerNorm(input_dim) features."""

    def __init__(self, mode: str, input_dim: int = 15, dropout: float = 0.3) -> None:
        super().__init__()
        if mode not in {"mean", "max"}:
            raise ValueError("mode must be 'mean' or 'max'")
        self.mode = mode
        self.input_norm = nn.LayerNorm(input_dim)
        self.head = BottleneckHead(input_dim, dropout)

    def init_target_bias(self, target_mean: float) -> None:
        final_linear = self.head.layers[-1]
        if isinstance(final_linear, nn.Linear) and final_linear.bias is not None:
            nn.init.constant_(final_linear.bias, float(target_mean))

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        z_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del z_prior
        x = self.input_norm(x)
        vm = valid_mask.unsqueeze(-1)
        if self.mode == "mean":
            pooled = (x * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1)
        else:
            pooled = torch.nan_to_num(x.masked_fill(~vm, -torch.inf).amax(dim=1), neginf=0.0)
        return self.head(pooled)


def build_casmotif_model(
    arch: str = "attention_gru",
    input_dim: int = 15,
    hidden_size: int = 64,
    attention_dim: int = 64,
    dropout: float = 0.3,
    use_prior_gate: bool = True,
) -> nn.Module:
    if arch == "attention_gru":
        return CascadeAttentionGRURegressor(
            input_dim=input_dim,
            hidden_size=hidden_size,
            attention_dim=attention_dim,
            dropout=dropout,
            bidirectional=True,
            pooling_mode="attention",
            use_prior_gate=use_prior_gate,
        )
    if arch == "bigru_mean":
        return CascadeAttentionGRURegressor(
            input_dim=input_dim,
            hidden_size=hidden_size,
            attention_dim=attention_dim,
            dropout=dropout,
            bidirectional=True,
            pooling_mode="mean",
            use_prior_gate=use_prior_gate,
        )
    if arch == "bigru_max":
        return CascadeAttentionGRURegressor(
            input_dim=input_dim,
            hidden_size=hidden_size,
            attention_dim=attention_dim,
            dropout=dropout,
            bidirectional=True,
            pooling_mode="max",
            use_prior_gate=use_prior_gate,
        )
    if arch == "uni_gru_attn":
        return CascadeAttentionGRURegressor(
            input_dim=input_dim,
            hidden_size=hidden_size,
            attention_dim=attention_dim,
            dropout=dropout,
            bidirectional=False,
            pooling_mode="attention",
            use_prior_gate=use_prior_gate,
        )
    if arch == "uni_gru_last":
        return CascadeAttentionGRURegressor(
            input_dim=input_dim,
            hidden_size=hidden_size,
            attention_dim=attention_dim,
            dropout=dropout,
            bidirectional=False,
            pooling_mode="last",
            use_prior_gate=use_prior_gate,
        )
    if arch == "mean_pool":
        return PoolingRegressor("mean", input_dim=input_dim, dropout=dropout)
    if arch == "max_pool":
        return PoolingRegressor("max", input_dim=input_dim, dropout=dropout)
    raise ValueError(f"Unknown arch: {arch}")
