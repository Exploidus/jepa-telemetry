"""Public benchmark on the Server Machine Dataset (SMD, 38-channel telemetry).

Evaluates TelemetryJEPA against per-channel z-score and VAR(1) residual baselines
without point-adjustment inflation:
  - Train split: first 80% for model/baseline fitting, last 20% (after purge gap)
    for normal-only threshold calibration.
  - Test split: sliding windows scored on the trailing ``horizon`` (32) steps;
    a window is positive iff any step in its trailing ``horizon`` is labelled anomalous.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from jepa_telemetry.baselines import fit_baselines
from jepa_telemetry.data import sample_jepa_masks
from jepa_telemetry.model import (
    JEPAConfig,
    TelemetryJEPA,
    fit_latent_mahalanobis,
    jepa_loss,
)
from jepa_telemetry.train import (
    compute_average_precision,
    compute_roc_auc,
    seed_everything,
)

SMD_BASE_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
DEFAULT_MACHINES = ("machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1")


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest


def load_smd_machine(
    machine: str, cache_dir: str | Path = "artifacts/smd"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (train, test, test_label) arrays for one SMD machine."""
    root = Path(cache_dir)
    tr_p = _download_if_missing(f"{SMD_BASE_URL}/train/{machine}.txt", root / "train" / f"{machine}.txt")
    te_p = _download_if_missing(f"{SMD_BASE_URL}/test/{machine}.txt", root / "test" / f"{machine}.txt")
    lb_p = _download_if_missing(
        f"{SMD_BASE_URL}/test_label/{machine}.txt", root / "test_label" / f"{machine}.txt"
    )
    train = np.loadtxt(tr_p, delimiter=",", dtype=np.float32)
    test = np.loadtxt(te_p, delimiter=",", dtype=np.float32)
    labels = np.loadtxt(lb_p, dtype=np.float32).reshape(-1)
    if train.ndim != 2 or test.ndim != 2 or len(test) != len(labels):
        raise ValueError(f"Malformed SMD arrays for {machine}")
    return train, test, labels


def make_smd_windows(
    series: np.ndarray,
    labels: np.ndarray | None = None,
    seq_len: int = 128,
    stride: int = 16,
    horizon: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a (T, C) array into (N, seq_len, C) windows and trailing-horizon labels."""
    windows: List[np.ndarray] = []
    win_labels: List[float] = []
    for start in range(0, len(series) - seq_len + 1, max(stride, 1)):
        windows.append(series[start : start + seq_len])
        if labels is None:
            win_labels.append(0.0)
        else:
            win_labels.append(float(labels[start + seq_len - horizon : start + seq_len].max() > 0.5))
    return np.stack(windows, axis=0).astype(np.float32), np.asarray(win_labels, dtype=np.float32)


def benchmark_smd_machine(
    machine: str,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 0,
    device_str: str = "auto",
    cache_dir: str | Path = "artifacts/smd",
) -> Dict[str, float]:
    seed_everything(seed)
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else
        ("cpu" if device_str == "auto" else device_str)
    )
    train_raw, test_raw, test_labels_raw = load_smd_machine(machine, cache_dir=cache_dir)

    seq_len, patch_size, horizon = 128, 8, 32
    split = int(len(train_raw) * 0.8)
    purge = seq_len
    tr_series = train_raw[:split]
    cal_series = train_raw[split + purge :]

    x_tr, _ = make_smd_windows(tr_series, None, seq_len=seq_len, stride=16, horizon=horizon)
    x_cal, _ = make_smd_windows(cal_series, None, seq_len=seq_len, stride=16, horizon=horizon)
    x_te, y_te = make_smd_windows(test_raw, test_labels_raw, seq_len=seq_len, stride=16, horizon=horizon)

    cfg = JEPAConfig(seq_len=seq_len, patch_size=patch_size, num_channels=train_raw.shape[1])
    model = TelemetryJEPA(cfg).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loader = DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        model.train()
        for (xb,) in loader:
            xb = xb.to(device)
            ctx_idx, tgt_idx = sample_jepa_masks(xb.size(0), cfg.num_patches, num_targets=4, device=device)
            pred, tgt, ctx_lat = model(xb, ctx_idx, tgt_idx)
            loss, _ = jepa_loss(pred, tgt, ctx_lat)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_ema()
        sched.step()

    model.eval()
    with torch.no_grad():
        tr_latents = torch.cat([
            model.encode_target_latents(xb.to(device))
            for (xb,) in DataLoader(TensorDataset(torch.from_numpy(x_tr)), batch_size=batch_size)
        ])
        maha = fit_latent_mahalanobis(tr_latents)
        cal_scores = model.score_anomaly(torch.from_numpy(x_cal).to(device)).cpu().numpy()
        jepa_scores = torch.cat([
            model.score_anomaly(xb.to(device)).cpu()
            for (xb,) in DataLoader(TensorDataset(torch.from_numpy(x_te)), batch_size=batch_size)
        ]).numpy()
        maha_scores = torch.cat([
            maha.score(model.encode_target_latents(xb.to(device)), reduce="max").cpu()
            for (xb,) in DataLoader(TensorDataset(torch.from_numpy(x_te)), batch_size=batch_size)
        ]).numpy()

    thr = float(np.quantile(cal_scores, 0.95))
    preds = jepa_scores > thr
    tp = float(np.sum(preds & (y_te == 1)))
    fp = float(np.sum(preds & (y_te == 0)))
    fn = float(np.sum((~preds) & (y_te == 1)))
    prec = tp / max(tp + fp, 1.0)
    rec = tp / max(tp + fn, 1.0)

    out: Dict[str, float] = {
        "jepa_roc_auc": compute_roc_auc(jepa_scores, y_te),
        "jepa_pr_auc": compute_average_precision(jepa_scores, y_te),
        "jepa_maha_roc_auc": compute_roc_auc(maha_scores, y_te),
        "jepa_maha_pr_auc": compute_average_precision(maha_scores, y_te),
        "jepa_f1": 2 * prec * rec / max(prec + rec, 1e-8),
        "pos_rate": float(y_te.mean()),
    }
    baselines = fit_baselines(x_tr, horizon=horizon)
    for name, scorer in baselines.items():
        b_scores = scorer(x_te)
        out[f"{name}_roc_auc"] = compute_roc_auc(b_scores, y_te)
        out[f"{name}_pr_auc"] = compute_average_precision(b_scores, y_te)
    return out


def run_smd_suite(
    machines: Sequence[str] = DEFAULT_MACHINES,
    epochs: int = 12,
    seed: int = 0,
    device_str: str = "auto",
) -> List[Dict[str, float]]:
    rows = []
    for m in machines:
        res = benchmark_smd_machine(m, epochs=epochs, seed=seed, device_str=device_str)
        rows.append(res)
        print(
            f"{m:12s} | pos={res['pos_rate']:.3f} | "
            f"JEPA-pred ROC={res['jepa_roc_auc']:.4f} PR={res['jepa_pr_auc']:.4f} | "
            f"JEPA-maha ROC={res['jepa_maha_roc_auc']:.4f} PR={res['jepa_maha_pr_auc']:.4f} | "
            f"zscore ROC={res['zscore_roc_auc']:.4f} PR={res['zscore_pr_auc']:.4f} | "
            f"VAR1 ROC={res['var1_residual_roc_auc']:.4f} PR={res['var1_residual_pr_auc']:.4f}"
        )
    if len(rows) > 1:
        print(
            "MEAN         |           | "
            f"JEPA-pred ROC={np.mean([r['jepa_roc_auc'] for r in rows]):.4f} "
            f"PR={np.mean([r['jepa_pr_auc'] for r in rows]):.4f} | "
            f"JEPA-maha ROC={np.mean([r['jepa_maha_roc_auc'] for r in rows]):.4f} "
            f"PR={np.mean([r['jepa_maha_pr_auc'] for r in rows]):.4f} | "
            f"zscore ROC={np.mean([r['zscore_roc_auc'] for r in rows]):.4f} "
            f"PR={np.mean([r['zscore_pr_auc'] for r in rows]):.4f} | "
            f"VAR1 ROC={np.mean([r['var1_residual_roc_auc'] for r in rows]):.4f} "
            f"PR={np.mean([r['var1_residual_pr_auc'] for r in rows]):.4f}"
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark TelemetryJEPA vs baselines on SMD.")
    p.add_argument("--machines", nargs="+", default=list(DEFAULT_MACHINES))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    run_smd_suite(machines=args.machines, epochs=args.epochs, seed=args.seed, device_str=args.device)


if __name__ == "__main__":
    main()
