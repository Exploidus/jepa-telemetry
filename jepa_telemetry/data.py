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

    An optional ``anomaly`` field (0/1) provides labels. Malformed JSON, missing channels,
    non-finite values and too-short tick files raise ``ValueError`` instead of being
    silently zero-filled, padded or skipped.

    Attributes:
        has_labels: True if any record carried an ``anomaly`` field.
        gap: number of windows that overlap in time with their neighbour; use it as the
            purge gap when splitting chronologically (see ``chronological_split``).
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
        import warnings
        from pathlib import Path

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Telemetry file not found: {path}")
        channels = CHANNEL_NAMES[:num_channels]
        if len(channels) != num_channels:
            raise ValueError(f"num_channels must be in [1, {len(CHANNEL_NAMES)}], got {num_channels}")

        windows: list[np.ndarray] = []
        labels: list[float] = []
        ticks: list[list[float]] = []
        tick_labels: list[float] = []
        skipped = 0
        has_labels = False

        if p.suffix.lower() == ".csv":
            with p.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames or []
                missing = [ch for ch in channels if ch not in fields]
                if missing:
                    raise ValueError(f"{path}: CSV is missing channel columns {missing}")
                has_labels = "anomaly" in fields
                for lineno, row in enumerate(reader, start=2):
                    try:
                        vec = [float(row[ch]) for ch in channels]
                        label = float(row.get("anomaly") or 0.0)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"{path}:{lineno}: non-numeric value") from exc
                    ticks.append(vec)
                    tick_labels.append(label)
        else:
            with p.open("r", encoding="utf-8") as f:
                for lineno, raw_line in enumerate(f, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
                    if not isinstance(obj, dict):
                        raise ValueError(f"{path}:{lineno}: expected a JSON object")
                    has_labels = has_labels or "anomaly" in obj
                    try:
                        label = float(obj.get("anomaly", 0.0))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"{path}:{lineno}: non-numeric anomaly label") from exc
                    if "window" in obj or "values" in obj:
                        try:
                            arr = np.asarray(obj.get("window", obj.get("values")), dtype=np.float32)
                            if arr.size != seq_len * num_channels:
                                raise ValueError("wrong size")
                            windows.append(arr.reshape(seq_len, num_channels))
                            labels.append(label)
                        except (TypeError, ValueError):
                            skipped += 1
                    else:
                        missing = [ch for ch in channels if ch not in obj]
                        if missing:
                            raise ValueError(f"{path}:{lineno}: missing channels {missing}")
                        try:
                            ticks.append([float(obj[ch]) for ch in channels])
                        except (TypeError, ValueError) as exc:
                            raise ValueError(f"{path}:{lineno}: non-numeric channel value") from exc
                        tick_labels.append(label)

        if skipped:
            warnings.warn(f"{path}: skipped {skipped} windows that are not {seq_len}x{num_channels}")

        gap = 0
        if ticks:
            tick_arr = np.asarray(ticks, dtype=np.float32)
            if len(tick_arr) < seq_len:
                raise ValueError(f"{path}: need at least {seq_len} ticks, found {len(tick_arr)}")
            step = max(stride, 1)
            for start in range(0, len(tick_arr) - seq_len + 1, step):
                windows.append(tick_arr[start : start + seq_len])
                labels.append(float(max(tick_labels[start : start + seq_len])))
            gap = -(-seq_len // step)  # ceil: windows closer than this share ticks

        if not windows:
            raise ValueError(f"No valid {seq_len}x{num_channels} telemetry windows found in {path}")

        x = np.stack(windows, axis=0)
        if not np.isfinite(x).all():
            raise ValueError(f"{path}: telemetry contains NaN or infinite values")
        self.x = torch.from_numpy(x)
        self.y = torch.tensor(labels, dtype=torch.float32)
        self.has_labels = has_labels
        self.gap = gap

    def __len__(self) -> int:
        return self.x.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def chronological_split(
    n: int,
    fractions: Tuple[float, float, float] = (0.6, 0.2, 0.2),
    gap: int = 0,
) -> Tuple[range, range, range]:
    """Split ``n`` time-ordered windows into contiguous train/calibration/test blocks.

    ``gap`` windows are dropped between blocks so that overlapping windows never straddle a
    boundary (use ``RealTelemetryDataset.gap``).
    """
    if abs(sum(fractions) - 1.0) > 1e-6 or any(f <= 0 for f in fractions):
        raise ValueError("fractions must be positive and sum to 1")
    c1 = int(n * fractions[0])
    c2 = int(n * (fractions[0] + fractions[1]))
    blocks = (range(0, c1), range(c1 + gap, c2), range(c2 + gap, n))
    if any(len(b) == 0 for b in blocks):
        raise ValueError(
            f"not enough windows ({n}) for a train/calibration/test split with gap={gap}; collect more data"
        )
    return blocks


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
