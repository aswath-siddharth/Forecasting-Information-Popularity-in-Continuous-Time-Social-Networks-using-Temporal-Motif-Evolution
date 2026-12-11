"""PyTorch Dataset and dynamic padding collate_fn for CasFT."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


class CasFTDataset(Dataset):
    """Memory-efficient Dataset indexing into packed CSR splits + global SVD table."""

    def __init__(self, split_dict: Dict[str, torch.Tensor], global_table: torch.Tensor):
        self.offsets = split_dict["offsets"]
        self.node_ids = split_dict["node_ids"]
        self.event_times = split_dict["event_times"]
        self.local_emb = split_dict["local_emb"]
        self.labels = split_dict["labels"]
        self.trends = split_dict["trends"]
        self.global_table = global_table
        self.n = int(self.labels.shape[0])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        loc = self.local_emb[s:e].to(torch.float32)
        nids = self.node_ids[s:e].long()
        glob = self.global_table[nids]
        seq_emb = torch.cat([loc, glob], dim=-1)  # (L, 80)
        times = self.event_times[s:e]             # (L,)
        label = self.labels[idx]                  # scalar raw increment
        trend = self.trends[idx]                  # (interval_num,)
        return seq_emb, times, label, trend


def casft_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences dynamically to batch max length."""
    bsz = len(batch)
    max_len = max(item[0].shape[0] for item in batch)
    d_model = batch[0][0].shape[1]
    k_trend = batch[0][3].shape[0]

    seq_emb = torch.zeros(bsz, max_len, d_model, dtype=torch.float32)
    times = torch.zeros(bsz, max_len, dtype=torch.float32)
    mask = torch.zeros(bsz, max_len, dtype=torch.float32)
    labels = torch.empty(bsz, dtype=torch.float32)
    trends = torch.empty(bsz, k_trend, dtype=torch.float32)

    for i, (emb, tm, lbl, tr) in enumerate(batch):
        L = emb.shape[0]
        seq_emb[i, :L] = emb
        times[i, :L] = tm
        mask[i, :L] = 1.0
        labels[i] = lbl
        trends[i] = tr

    return seq_emb, times, mask, labels, trends


def get_t0_t1(interval_num: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalized ODE horizon endpoints `[t_obs=1.0, ..., t_pred=2.0]`."""
    t0 = torch.tensor([0.0], device=device, dtype=torch.float32)
    t1 = torch.linspace(1.0, 2.0, interval_num + 1, device=device, dtype=torch.float32)
    return t0, t1


def load_casft_dataloaders(
    cache_path: Path | str,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """Load cached CasFT splits and build train/val/test DataLoaders."""
    payload = torch.load(str(cache_path), map_location="cpu", weights_only=True)
    global_table = payload["global_table"]

    train_ds = CasFTDataset(payload["train"], global_table)
    val_ds = CasFTDataset(payload["val"], global_table)
    test_ds = CasFTDataset(payload["test"], global_table)

    use_pin = pin_memory and torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=casft_collate_fn,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=casft_collate_fn,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=casft_collate_fn,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    info = {
        "dataset": payload["dataset"],
        "observation": payload["observation"],
        "interval_num": payload["interval_num"],
        "d_model": payload["d_model"],
        "meta": payload["meta"],
    }
    return train_loader, val_loader, test_loader, info
