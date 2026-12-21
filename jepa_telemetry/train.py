"""Training and anomaly-detection evaluation for TelemetryJEPA.

Evaluation protocol (all splits are disjoint):

* synthetic mode: train on normal windows, calibrate the alert threshold on a separate
  normal-only set, report metrics on a third set with injected anomalies.
* ``--data`` mode: chronological train / calibration / test blocks (with a purge gap so
  overlapping windows never straddle a boundary). Windows labelled anomalous are excluded
  from training and calibration. Without ``anomaly`` labels, only score statistics and the
  false-alarm rate on the test block are reported (ROC-AUC/F1 are NaN).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from jepa_telemetry.baselines import fit_baselines
from jepa_telemetry.data import (
    RealTelemetryDataset,
    TelemetryDataset,
    chronological_split,
    sample_jepa_masks,
)
from jepa_telemetry.export import export_jepa_binary
from jepa_telemetry.model import JEPAConfig, TelemetryJEPA, fit_latent_mahalanobis, jepa_loss

NAN = float("nan")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC via the rank-sum (Mann-Whitney U) statistic; NaN if only one class is present."""
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.asarray(labels) == 1
    n_pos = int(pos.sum())
    n_neg = int(len(pos) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return NAN
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0  # average rank for ties
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve); NaN without positives."""
    labels = np.asarray(labels) == 1
    n_pos = int(labels.sum())
    if n_pos == 0:
        return NAN
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    hits = labels[order]
    precision_at_k = np.cumsum(hits) / (np.arange(len(hits)) + 1.0)
    return float(precision_at_k[hits].sum() / n_pos)


@torch.no_grad()
def score_loader(
    model: TelemetryJEPA, loader: DataLoader, device: torch.device, horizon_patches: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_scores, all_labels = [], []
    for x, y in loader:
        s = model.score_anomaly(x.to(device), horizon_patches=horizon_patches)
        all_scores.append(s.cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_scores), np.concatenate(all_labels)


def _windows(ds) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for x, y in DataLoader(ds, batch_size=256):
        xs.append(x.numpy())
        ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys)


def baseline_auc(train_ds, eval_ds) -> Dict[str, float]:
    """ROC-AUC of simple non-neural detectors on the same train/eval split."""
    x_train, _ = _windows(train_ds)
    x_eval, y_eval = _windows(eval_ds)
    return {
        f"baseline_{name}_auc": compute_roc_auc(scorer(x_eval), y_eval)
        for name, scorer in fit_baselines(x_train).items()
    }


def calibrate_threshold(normal_scores: np.ndarray, quantile: float = 0.95) -> float:
    if len(normal_scores) == 0:
        raise ValueError("cannot calibrate a threshold without normal windows")
    return float(np.quantile(normal_scores, quantile))


def evaluate_detector(
    model: TelemetryJEPA,
    loader: DataLoader,
    device: torch.device,
    horizon_patches: int = 4,
    threshold: float | None = None,
) -> Dict[str, float]:
    """Score ``loader`` and report detection metrics at ``threshold``.

    If ``threshold`` is None it is derived from the 95th percentile of normal scores *of this
    same loader* (legacy behaviour, optimistic); pass a threshold calibrated on held-out normal
    data for an honest estimate.
    """
    scores, labels = score_loader(model, loader, device, horizon_patches)
    normal = scores[labels == 0]
    anom = scores[labels == 1]
    source = "given"
    if threshold is None:
        threshold = calibrate_threshold(normal) if len(normal) else float(np.median(scores))
        source = "eval_normals"
    preds = scores > threshold

    tp = float(np.sum(preds & (labels == 1)))
    fp = float(np.sum(preds & (labels == 0)))
    fn = float(np.sum(~preds & (labels == 1)))
    tn = float(np.sum(~preds & (labels == 0)))
    has_pos = (tp + fn) > 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else (0.0 if has_pos else NAN)
    recall = tp / (tp + fn) if has_pos else NAN
    if has_pos:
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    else:
        f1 = NAN

    return {
        "roc_auc": compute_roc_auc(scores, labels),
        "pr_auc": compute_average_precision(scores, labels),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "fpr": fp / (fp + tn) if (fp + tn) > 0 else NAN,
        "threshold": float(threshold),
        "threshold_source": source,
        "normal_mean": float(normal.mean()) if len(normal) else NAN,
        "anom_mean": float(anom.mean()) if len(anom) else NAN,
        "n_windows": float(len(scores)),
        "n_anomalous": float(len(anom)),
    }


def _fit(
    model: TelemetryJEPA,
    train_ds,
    device: torch.device,
    cfg: JEPAConfig,
    epochs: int,
    batch_size: int,
    lr: float,
) -> None:
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    for epoch in range(1, epochs + 1):
        model.train()  # keeps the EMA target branch in eval mode
        total_loss = 0.0
        steps = 0
        for x, _ in train_loader:
            x = x.to(device)
            ctx_idx, tgt_idx = sample_jepa_masks(x.size(0), cfg.num_patches, num_targets=4, device=device)
            pred, tgt, ctx_lat = model(x, ctx_idx, tgt_idx)
            loss, _ = jepa_loss(pred, tgt, ctx_lat)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.update_ema()

            total_loss += float(loss.detach())
            steps += 1
        scheduler.step()
        if epoch == 1 or epoch == epochs or epoch % 4 == 0:
            print(f"epoch {epoch:02d}/{epochs:02d} | train_loss={total_loss / max(steps, 1):.5f}")


def _normal_indices(ds, block: range) -> list[int]:
    return [i for i in block if float(ds.y[i]) == 0.0]


def train_jepa(
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    device_str: str = "auto",
    data_path: str | None = None,
    export_path: str | Path | None = "artifacts/telemetry.jepa",
    seed: int = 0,
    threshold_quantile: float = 0.95,
    num_train: int = 4096,
    num_calib: int = 1024,
    num_eval: int = 1024,
    scoring: str = "pred",
) -> Tuple[TelemetryJEPA, Dict[str, float]]:
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else
        ("cpu" if device_str == "auto" else device_str)
    )
    seed_everything(seed)
    cfg = JEPAConfig()
    model = TelemetryJEPA(cfg).to(device)

    if data_path:
        ds = RealTelemetryDataset(data_path, seq_len=cfg.seq_len, num_channels=cfg.num_channels)
        tr, ca, te = chronological_split(len(ds), gap=ds.gap)
        train_ds = Subset(ds, _normal_indices(ds, tr))
        calib_ds = Subset(ds, _normal_indices(ds, ca))
        eval_ds = Subset(ds, list(te))
        if len(train_ds) == 0 or len(calib_ds) == 0:
            raise ValueError("no normal (anomaly=0) windows left for training/calibration")
        if not ds.has_labels:
            print("note: no 'anomaly' labels found; ROC-AUC/F1 will be NaN (false-alarm rate only)")
    else:
        train_ds = TelemetryDataset(num_samples=num_train, seq_len=cfg.seq_len, anomaly_ratio=0.0, seed=101 + seed)
        calib_ds = TelemetryDataset(num_samples=num_calib, seq_len=cfg.seq_len, anomaly_ratio=0.0, seed=303 + seed)
        eval_ds = TelemetryDataset(num_samples=num_eval, seq_len=cfg.seq_len, anomaly_ratio=0.25, seed=202 + seed)

    _fit(model, train_ds, device, cfg, epochs, batch_size, lr)

    maha = None
    if scoring == "maha":
        model.eval()
        with torch.no_grad():
            tr_lat = torch.cat([
                model.encode_target_latents(x.to(device))
                for x, _ in DataLoader(train_ds, batch_size=batch_size)
            ])
        maha = fit_latent_mahalanobis(tr_lat)
        with torch.no_grad():
            calib_scores = torch.cat([
                maha.score(model.encode_target_latents(x.to(device)), reduce="max").cpu()
                for x, _ in DataLoader(calib_ds, batch_size=batch_size)
            ]).numpy()
        threshold = calibrate_threshold(calib_scores, threshold_quantile)
        metrics = evaluate_detector(
            model, DataLoader(eval_ds, batch_size=batch_size), device, threshold=threshold
        )
        # Re-score eval_ds with maha for accurate threshold & metrics
        eval_scores_list, eval_labels_list = [], []
        with torch.no_grad():
            for x, y in DataLoader(eval_ds, batch_size=batch_size):
                eval_scores_list.append(
                    maha.score(model.encode_target_latents(x.to(device)), reduce="max").cpu()
                )
                eval_labels_list.append(y)
        eval_s = torch.cat(eval_scores_list).numpy()
        eval_y = torch.cat(eval_labels_list).numpy()
        preds = eval_s > threshold
        tp = float(np.sum(preds & (eval_y == 1)))
        fp = float(np.sum(preds & (eval_y == 0)))
        fn = float(np.sum((~preds) & (eval_y == 1)))
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        norm = eval_s[eval_y == 0]
        anom = eval_s[eval_y == 1]
        metrics.update({
            "roc_auc": compute_roc_auc(eval_s, eval_y),
            "pr_auc": compute_average_precision(eval_s, eval_y),
            "f1": 2 * prec * rec / max(prec + rec, 1e-8),
            "fpr": float(np.mean(preds[eval_y == 0])) if len(norm) else float("nan"),
            "normal_mean": float(norm.mean()) if len(norm) else float("nan"),
            "anom_mean": float(anom.mean()) if len(anom) else float("nan"),
            "threshold": threshold,
        })
    elif scoring == "pred":
        calib_scores, _ = score_loader(model, DataLoader(calib_ds, batch_size=batch_size), device)
        threshold = calibrate_threshold(calib_scores, threshold_quantile)
        metrics = evaluate_detector(
            model, DataLoader(eval_ds, batch_size=batch_size), device, threshold=threshold
        )
    else:
        raise ValueError(f"Unsupported scoring={scoring!r}; expected 'pred' or 'maha'")
    metrics.update(baseline_auc(train_ds, eval_ds))
    print(
        "baselines (roc_auc) | "
        + " ".join(f"{k.removeprefix('baseline_').removesuffix('_auc')}={v:.4f}" for k, v in metrics.items() if k.startswith("baseline_"))
    )
    print(
        f"eval | roc_auc={metrics['roc_auc']:.4f} pr_auc={metrics['pr_auc']:.4f} f1={metrics['f1']:.4f} "
        f"fpr={metrics['fpr']:.4f} normal={metrics['normal_mean']:.5f} anom={metrics['anom_mean']:.5f} "
        f"threshold={metrics['threshold']:.5f} (q{threshold_quantile:g} of held-out normal windows)"
    )

    if export_path is not None:
        out = export_jepa_binary(
            model, export_path, threshold=metrics["threshold"], mahalanobis=maha
        )
        print(f"exported binary weights -> {out} ({out.stat().st_size} bytes)")

    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TelemetryJEPA and export binary weights.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--data", type=str, default=None, help="Optional real .jsonl or .csv telemetry file")
    parser.add_argument("--export", type=str, default="artifacts/telemetry.jepa")
    parser.add_argument("--scoring", choices=["pred", "maha"], default="pred")
    args = parser.parse_args()
    train_jepa(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
        data_path=args.data,
        export_path=args.export,
        seed=args.seed,
        threshold_quantile=args.threshold_quantile,
        scoring=args.scoring,
    )


if __name__ == "__main__":
    main()
