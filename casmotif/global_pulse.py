"""Strictly causal platform-level GlobalPulse context features & softly gated head (+98 params).

Every feature for cascade ``i`` (published at ``pub[i]``, observed over ``[pub[i], pub[i] + T_obs]``)
is computed exclusively from cascades ``j`` with ``pub[j] <= pub[i]``. At prediction time
``t_now = pub[i] + T_obs``, every included cascade ``j`` has already completed its observation
window (``pub[j] + T_obs <= t_now``), guaranteeing zero future-event or future-label leakage.

Standardization statistics (mean, std) are fitted exclusively on the training split.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import torch
from torch import nn

GLOBAL_FEATURE_NAMES = (
    "log1p_recent_cascades",
    "log1p_recent_events",
    "log1p_recent_mean_obs",
    "log_rate_ratio",
)
GLOBAL_FEATURE_DIM = len(GLOBAL_FEATURE_NAMES)


def parse_pub_numeric(pub_arr: np.ndarray, is_aps: bool = False) -> np.ndarray:
    """Convert publish timestamps to float64 (Unix seconds, or days since 1970-01-01 for APS)."""
    if is_aps:
        epoch = dt.date(1970, 1, 1).toordinal()
        out = np.empty(len(pub_arr), dtype=np.float64)
        for i, v in enumerate(pub_arr):
            if isinstance(v, (bytes, np.bytes_)):
                v = v.decode("utf-8")
            s = str(v)[:10]
            out[i] = float(dt.date.fromisoformat(s).toordinal() - epoch) if "-" in s else float(s)
        return out
    return np.asarray(pub_arr, dtype=np.float64)


def _raw_causal_features(pub_all: np.ndarray, obs_all: np.ndarray, recent_win: float) -> np.ndarray:
    n = len(pub_all)
    order = np.argsort(pub_all, kind="stable")
    p = pub_all[order]
    o = np.asarray(obs_all[order], dtype=np.float64)

    feats = np.zeros((n, GLOBAL_FEATURE_DIM), dtype=np.float32)
    cs_obs = np.concatenate([[0.0], np.cumsum(o)])
    t0 = p[0]
    lo = 0
    for idx in range(n):
        t = p[idx]
        while lo < idx and p[lo] < t - recent_win:
            lo += 1
        cnt_rec = float(idx - lo + 1)
        ev_rec = float(cs_obs[idx + 1] - cs_obs[lo])
        mean_rec = ev_rec / cnt_rec

        span_exp = max(t - t0, recent_win)
        rate_rec = ev_rec / recent_win
        rate_exp = float(cs_obs[idx + 1]) / span_exp

        feats[order[idx], 0] = math.log1p(cnt_rec)
        feats[order[idx], 1] = math.log1p(ev_rec)
        feats[order[idx], 2] = math.log1p(mean_rec)
        feats[order[idx], 3] = math.log((rate_rec + 1.0) / (rate_exp + 1.0))
    return feats


def build_causal_global_features(
    pub_train: np.ndarray,
    obs_train: np.ndarray,
    pub_val: np.ndarray,
    obs_val: np.ndarray,
    pub_test: np.ndarray,
    obs_test: np.ndarray,
    recent_win: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Compute strictly causal GlobalPulse features and standardize using Train split ONLY."""
    pub_all = np.concatenate([pub_train, pub_val, pub_test]).astype(np.float64)
    obs_all = np.concatenate([obs_train, obs_val, obs_test]).astype(np.float64)
    raw = _raw_causal_features(pub_all, obs_all, recent_win=float(recent_win))

    n1 = len(pub_train)
    n2 = n1 + len(pub_val)
    raw_tr, raw_va, raw_te = raw[:n1], raw[n1:n2], raw[n2:]

    mean = raw_tr.astype(np.float64).mean(axis=0).astype(np.float32)
    scale = np.sqrt(np.maximum(raw_tr.astype(np.float64).var(axis=0), 1e-4)).astype(np.float32)

    g_tr = ((raw_tr - mean) / scale).astype(np.float32)
    g_va = ((raw_va - mean) / scale).astype(np.float32)
    g_te = ((raw_te - mean) / scale).astype(np.float32)

    stats = {
        "feature_names": list(GLOBAL_FEATURE_NAMES),
        "recent_window": float(recent_win),
        "train_mean": mean.tolist(),
        "train_scale": scale.tolist(),
    }
    return g_tr, g_va, g_te, stats


class GlobalPulseGate(nn.Module):
    """Softly gated residual MLP over the 4-D causal GlobalPulse vector (+98 trainable params)."""

    def __init__(
        self,
        in_dim: int = GLOBAL_FEATURE_DIM,
        hidden_dim: int = 16,
        dropout: float = 0.2,
        gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, z_global: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate) * self.mlp(z_global)
