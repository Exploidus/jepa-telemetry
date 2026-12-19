"""Training and anomaly-detection evaluation for TelemetryJEPA."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from jepa_telemetry.data import RealTelemetryDataset, TelemetryDataset, sample_jepa_masks
from jepa_telemetry.export import export_jepa_binary
from jepa_telemetry.model import JEPAConfig, TelemetryJEPA, jepa_loss


def compute_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute ROC-AUC without external sklearn dependency."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U statistic
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg)))


def evaluate_detector(
    model: TelemetryJEPA,
    loader: DataLoader,
    device: torch.device,
    horizon_patches: int = 4,
) -> Dict[str, float]:
    model.eval()
    all_scores = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            s = model.score_anomaly(x, horizon_patches=horizon_patches)
            all_scores.append(s.cpu().numpy())
            all_labels.append(y.numpy())

    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    normal_scores = scores[labels == 0]
    anom_scores = scores[labels == 1]
    threshold = float(np.percentile(normal_scores, 95)) if len(normal_scores) else float(np.median(scores))
    preds = (scores > threshold).astype(np.float32)

    tp = float(np.sum((preds == 1) & (labels == 1)))
    fp = float(np.sum((preds == 1) & (labels == 0)))
    fn = float(np.sum((preds == 0) & (labels == 1)))
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "roc_auc": compute_roc_auc(scores, labels),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "threshold": threshold,
        "normal_mean": float(normal_scores.mean()) if len(normal_scores) else 0.0,
        "anom_mean": float(anom_scores.mean()) if len(anom_scores) else 0.0,
    }


def train_jepa(
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    device_str: str = "auto",
    data_path: str | None = None,
    export_path: str | Path | None = "artifacts/telemetry.jepa",
) -> Tuple[TelemetryJEPA, Dict[str, float]]:
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else
        ("cpu" if device_str == "auto" else device_str)
    )
    cfg = JEPAConfig()
    model = TelemetryJEPA(cfg).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    if data_path:
        train_ds = RealTelemetryDataset(data_path, seq_len=cfg.seq_len, num_channels=cfg.num_channels)
        eval_ds = train_ds
    else:
        train_ds = TelemetryDataset(num_samples=4096, seq_len=cfg.seq_len, anomaly_ratio=0.0, seed=101)
        eval_ds = TelemetryDataset(num_samples=1024, seq_len=cfg.seq_len, anomaly_ratio=0.25, seed=202)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)

    for epoch in range(1, epochs + 1):
        model.train()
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

    metrics = evaluate_detector(model, eval_loader, device=device)
    print(
        f"eval | roc_auc={metrics['roc_auc']:.4f} f1={metrics['f1']:.4f} "
        f"normal={metrics['normal_mean']:.5f} anom={metrics['anom_mean']:.5f} "
        f"threshold={metrics['threshold']:.5f}"
    )

    if export_path is not None:
        out = export_jepa_binary(model, export_path, threshold=metrics["threshold"])
        print(f"exported binary weights -> {out} ({out.stat().st_size} bytes)")

    return model, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TelemetryJEPA and export binary weights.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data", type=str, default=None, help="Optional real .jsonl or .csv telemetry file")
    parser.add_argument("--export", type=str, default="artifacts/telemetry.jepa")
    args = parser.parse_args()
    train_jepa(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
        data_path=args.data,
        export_path=args.export,
    )


if __name__ == "__main__":
    main()
