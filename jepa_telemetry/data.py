"""Synthetic multivariate infrastructure telemetry dataset and masking utilities."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

CHANNEL_NAMES = (
    "cpu_util",
    "mem_util",
    "disk_iops",
    "net_rx_mbps",
    "p99_latency_ms",
    "error_rate",
)


def _generate_normal_window(rng: np.random.Generator, seq_len: int) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, seq_len, dtype=np.float32)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    base_load = rng.uniform(0.25, 0.55)
    amp = rng.uniform(0.08, 0.20)

    traffic = np.clip(
        base_load + amp * np.sin(t + phase) + rng.normal(0.0, 0.02, seq_len), 0.05, 0.95
    )
    cpu = np.clip(0.15 + 0.75 * traffic + rng.normal(0.0, 0.02, seq_len), 0.02, 0.98)
    mem = np.clip(
        0.35 + 0.15 * traffic + 0.04 * ((np.arange(seq_len) % 32) / 32.0) + rng.normal(0.0, 0.01, seq_len),
        0.1,
        0.9,
    )
    disk_iops = np.clip(0.10 + 0.50 * traffic + rng.normal(0.0, 0.025, seq_len), 0.01, 0.95)
    net_rx = np.clip(0.12 + 0.70 * traffic + rng.normal(0.0, 0.02, seq_len), 0.01, 0.98)
    p99_lat = np.clip(
        0.08 + 0.22 * (cpu ** 2) + 0.15 * disk_iops + rng.normal(0.0, 0.015, seq_len), 0.01, 0.95
    )
    err_rate = np.clip(0.01 + 0.03 * (p99_lat ** 2) + rng.normal(0.0, 0.004, seq_len), 0.0, 0.15)

    return np.stack([cpu, mem, disk_iops, net_rx, p99_lat, err_rate], axis=-1).astype(np.float32)


def _inject_anomaly(window: np.ndarray, rng: np.random.Generator, horizon_steps: int) -> np.ndarray:
    out = window.copy()
    start = out.shape[0] - horizon_steps
    kind = int(rng.integers(0, 4))

    if kind == 0:
        # CPU saturation + latency blowup while network stays flat
        out[start:, 0] = np.clip(out[start:, 0] + rng.uniform(0.45, 0.65), 0.0, 1.5)
        out[start:, 4] = np.clip(out[start:, 4] + rng.uniform(0.50, 0.80), 0.0, 1.5)
    elif kind == 1:
        # Memory leak ramp decoupled from traffic
        ramp = np.linspace(0.05, rng.uniform(0.45, 0.70), horizon_steps, dtype=np.float32)
        out[start:, 1] = np.clip(out[start:, 1] + ramp, 0.0, 1.5)
    elif kind == 2:
        # Packet drop / error burst
        out[start:, 3] = np.clip(out[start:, 3] * rng.uniform(0.15, 0.35), 0.0, 1.0)
        out[start:, 5] = np.clip(out[start:, 5] + rng.uniform(0.35, 0.65), 0.0, 1.0)
    else:
        # Disk I/O stall + tail latency spike
        out[start:, 2] = np.clip(out[start:, 2] + rng.uniform(0.50, 0.75), 0.0, 1.5)
        out[start:, 4] = np.clip(out[start:, 4] + rng.uniform(0.40, 0.70), 0.0, 1.5)

    return out


class TelemetryDataset(Dataset):
    """Generates normal or mixed normal/anomalous telemetry windows."""

    def __init__(
        self,
        num_samples: int,
        seq_len: int = 128,
        horizon_steps: int = 32,
        anomaly_ratio: float = 0.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        windows = []
        labels = []
        for _ in range(num_samples):
            w = _generate_normal_window(rng, seq_len)
            is_anom = float(rng.random() < anomaly_ratio)
            if is_anom:
                w = _inject_anomaly(w, rng, horizon_steps=horizon_steps)
            windows.append(w)
            labels.append(is_anom)

        self.x = torch.from_numpy(np.stack(windows, axis=0))
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class RealTelemetryDataset(Dataset):
    """Loads real telemetry windows from .jsonl or .csv files.

    Supported .jsonl formats:
      1. Pre-windowed: {"window": [[c0..c5], ...]} or {"values": [flat...]}
      2. Tick-level: {"cpu_util": ..., "mem_util": ..., ...} (sliced into sliding windows)
    """

    def __init__(
        self,
        path: str,
        seq_len: int = 128,
        num_channels: int = 6,
        stride: int = 16,
    ) -> None:
        super().__init__()
        import csv
        import json
        from pathlib import Path

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Telemetry file not found: {path}")

        windows: list[np.ndarray] = []
        labels: list[float] = []
        ticks: list[list[float]] = []
        tick_labels: list[float] = []

        if p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    vec = [float(row.get(ch, 0.0)) for ch in CHANNEL_NAMES[:num_channels]]
                    ticks.append(vec)
                    tick_labels.append(float(row.get("anomaly", 0.0)))
        else:
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                label = float(obj.get("anomaly", 0.0))
                if "window" in obj:
                    arr = np.asarray(obj["window"], dtype=np.float32)
                    if arr.shape == (seq_len, num_channels):
                        windows.append(arr)
                        labels.append(label)
                elif "values" in obj:
                    arr = np.asarray(obj["values"], dtype=np.float32)
                    if arr.size == seq_len * num_channels:
                        windows.append(arr.reshape(seq_len, num_channels))
                        labels.append(label)
                else:
                    vec = [float(obj.get(ch, 0.0)) for ch in CHANNEL_NAMES[:num_channels]]
                    ticks.append(vec)
                    tick_labels.append(label)

        if ticks:
            tick_arr = np.asarray(ticks, dtype=np.float32)
            # Pad if fewer than seq_len ticks were recorded
            if len(tick_arr) < seq_len:
                pad = np.repeat(tick_arr[-1:], seq_len - len(tick_arr), axis=0)
                tick_arr = np.concatenate([tick_arr, pad], axis=0)
                tick_labels.extend([tick_labels[-1]] * (seq_len - len(tick_labels)))
            for start in range(0, len(tick_arr) - seq_len + 1, max(stride, 1)):
                windows.append(tick_arr[start : start + seq_len])
                labels.append(float(max(tick_labels[start : start + seq_len])))

        if not windows:
            raise ValueError(f"No valid {seq_len}x{num_channels} telemetry windows found in {path}")

        self.x = torch.from_numpy(np.stack(windows, axis=0))
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def sample_jepa_masks(
    batch_size: int,
    num_patches: int,
    num_targets: int = 4,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample contiguous target patch blocks (half future horizon, half interior blocks)."""
    ctx_list = []
    tgt_list = []
    for i in range(batch_size):
        if i % 2 == 0:
            start = num_patches - num_targets
        else:
            start = int(torch.randint(1, num_patches - num_targets + 1, (1,)).item())
        tgt = torch.arange(start, start + num_targets, device=device)
        mask = torch.ones(num_patches, dtype=torch.bool, device=device)
        mask[tgt] = False
        ctx = torch.arange(num_patches, device=device)[mask]
        ctx_list.append(ctx)
        tgt_list.append(tgt)
    return torch.stack(ctx_list, dim=0), torch.stack(tgt_list, dim=0)
