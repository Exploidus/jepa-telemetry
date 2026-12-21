"""Core JEPA architecture for multivariate infrastructure telemetry."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class JEPAConfig:
    seq_len: int = 128
    patch_size: int = 8
    num_channels: int = 6
    d_model: int = 128
    n_heads: int = 4
    encoder_layers: int = 3
    predictor_layers: int = 2
    predictor_dim: int = 64
    dropout: float = 0.05
    ema_momentum: float = 0.996

    @property
    def num_patches(self) -> int:
        if self.seq_len % self.patch_size != 0:
            raise ValueError(
                f"seq_len ({self.seq_len}) must be divisible by patch_size ({self.patch_size})"
            )
        return self.seq_len // self.patch_size


class TransformerEncoder(nn.Module):
    """Lightweight pre-norm Transformer encoder."""

    def __init__(self, d_model: int, n_heads: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.layers(x))


class PatchTokenizer(nn.Module):
    """Splits (B, T, C) telemetry windows into (B, N, d_model) patch embeddings."""

    def __init__(self, patch_size: int, num_channels: int, d_model: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(patch_size * num_channels, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, channels = x.shape
        num_patches = seq_len // self.patch_size
        patches = x.reshape(bsz, num_patches, self.patch_size * channels)
        return self.norm(self.proj(patches))


class TelemetryJEPA(nn.Module):
    """Joint-Embedding Predictive Architecture for multivariate telemetry."""

    def __init__(self, cfg: JEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        num_patches = cfg.num_patches

        self.tokenizer = PatchTokenizer(cfg.patch_size, cfg.num_channels, cfg.d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, cfg.d_model) * 0.02)
        self.context_encoder = TransformerEncoder(
            cfg.d_model, cfg.n_heads, cfg.encoder_layers, cfg.dropout
        )

        # Target branch is a momentum-updated EMA copy with stop-gradient.
        self.target_tokenizer = copy.deepcopy(self.tokenizer)
        self.target_pos_embed = copy.deepcopy(self.pos_embed)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self._target_parameters():
            p.requires_grad_(False)

        # Narrow latent predictor conditioned on target positional embeddings.
        self.pred_in = nn.Linear(cfg.d_model, cfg.predictor_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.predictor_dim) * 0.02)
        self.pred_pos_embed = nn.Parameter(torch.randn(1, num_patches, cfg.predictor_dim) * 0.02)
        self.predictor = TransformerEncoder(
            cfg.predictor_dim, cfg.n_heads, cfg.predictor_layers, cfg.dropout
        )
        self.pred_out = nn.Linear(cfg.predictor_dim, cfg.d_model)

        self._freeze_target_mode()

    def _freeze_target_mode(self) -> None:
        # The EMA target branch is a teacher: dropout there only adds noise to the targets.
        self.target_tokenizer.eval()
        self.target_encoder.eval()

    def train(self, mode: bool = True) -> "TelemetryJEPA":
        super().train(mode)
        self._freeze_target_mode()
        return self

    def _context_parameters(self):
        yield from self.tokenizer.parameters()
        yield self.pos_embed
        yield from self.context_encoder.parameters()

    def _target_parameters(self):
        yield from self.target_tokenizer.parameters()
        yield self.target_pos_embed
        yield from self.target_encoder.parameters()

    @torch.no_grad()
    def update_ema(self, momentum: float | None = None) -> None:
        m = self.cfg.ema_momentum if momentum is None else momentum
        for p_ctx, p_tgt in zip(self._context_parameters(), self._target_parameters()):
            p_tgt.data.mul_(m).add_(p_ctx.data, alpha=1.0 - m)

    def _gather_tokens(self, tokens: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        gather_idx = idx.unsqueeze(-1).expand(-1, -1, tokens.size(-1))
        return torch.gather(tokens, dim=1, index=gather_idx)

    def forward(
        self,
        x: torch.Tensor,
        context_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict target patch representations from visible context patches.

        Args:
            x: Telemetry batch of shape (B, T, C).
            context_idx: Patch indices for context of shape (B, N_ctx).
            target_idx: Patch indices for targets of shape (B, N_tgt).
        """
        ctx_tokens = self.tokenizer(x) + self.pos_embed
        ctx_vis = self._gather_tokens(ctx_tokens, context_idx)
        ctx_latents = self.context_encoder(ctx_vis)

        with torch.no_grad():
            tgt_all = self.target_encoder(self.target_tokenizer(x) + self.target_pos_embed)
            tgt_latents = self._gather_tokens(tgt_all, target_idx)
            tgt_latents = F.layer_norm(tgt_latents, (tgt_latents.size(-1),))

        # Project context latents + append mask tokens at target positions.
        pred_ctx_pos = self._gather_tokens(
            self.pred_pos_embed.expand(x.size(0), -1, -1), context_idx
        )
        pred_ctx = self.pred_in(ctx_latents) + pred_ctx_pos

        pred_tgt_pos = self._gather_tokens(
            self.pred_pos_embed.expand(x.size(0), -1, -1), target_idx
        )
        mask_tokens = self.mask_token.expand(x.size(0), target_idx.size(1), -1) + pred_tgt_pos

        pred_seq = torch.cat([pred_ctx, mask_tokens], dim=1)
        pred_out_seq = self.predictor(pred_seq)
        pred_targets = self.pred_out(pred_out_seq[:, -target_idx.size(1) :, :])
        pred_targets = F.layer_norm(pred_targets, (pred_targets.size(-1),))

        return pred_targets, tgt_latents, ctx_latents

    @torch.no_grad()
    def score_anomaly(self, x: torch.Tensor, horizon_patches: int = 4) -> torch.Tensor:
        """Compute deterministic latent prediction error on the trailing horizon patches."""
        bsz = x.size(0)
        num_patches = self.cfg.num_patches
        if not 1 <= horizon_patches < num_patches:
            raise ValueError("horizon_patches must be in [1, num_patches - 1]")

        split = num_patches - horizon_patches
        context_idx = torch.arange(0, split, device=x.device).unsqueeze(0).expand(bsz, -1)
        target_idx = torch.arange(split, num_patches, device=x.device).unsqueeze(0).expand(bsz, -1)
        pred, tgt, _ = self.forward(x, context_idx, target_idx)
        return F.smooth_l1_loss(pred, tgt, reduction="none").mean(dim=(1, 2))

    @torch.no_grad()
    def encode_target_latents(self, x: torch.Tensor, horizon_patches: int = 4) -> torch.Tensor:
        """Return target-encoder latents (B, horizon_patches, d_model) on trailing patches."""
        if not 1 <= horizon_patches <= self.cfg.num_patches:
            raise ValueError("horizon_patches must be in [1, num_patches]")
        tgt_all = self.target_encoder(self.target_tokenizer(x) + self.target_pos_embed)
        return tgt_all[:, -horizon_patches:, :]


def _variance_loss(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(gamma - std))


def _covariance_loss(z: torch.Tensor) -> torch.Tensor:
    n, d = z.shape
    if n <= 1:
        return z.new_zeros(())
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / (n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag.pow(2).sum()) / d


def jepa_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    context_latents: torch.Tensor,
    sim_weight: float = 1.0,
    var_weight: float = 0.1,
    cov_weight: float = 0.04,
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Latent Smooth-L1 prediction loss with VICReg-style anti-collapse regularization."""
    pred_loss = F.smooth_l1_loss(pred, target)
    flat_ctx = context_latents.reshape(-1, context_latents.size(-1))
    var_loss = _variance_loss(flat_ctx)
    cov_loss = _covariance_loss(flat_ctx)
    total = sim_weight * pred_loss + var_weight * var_loss + cov_weight * cov_loss
    metrics = {
        "total": float(total.detach()),
        "pred": float(pred_loss.detach()),
        "var": float(var_loss.detach()),
        "cov": float(cov_loss.detach()),
    }
    return total, metrics


@dataclass
class LatentMahalanobis:
    """Ridge-regularized Mahalanobis scorer over target-encoder patch latents."""

    mean: torch.Tensor
    inv_cov: torch.Tensor

    @torch.no_grad()
    def score(self, latents: torch.Tensor, reduce: str = "max") -> torch.Tensor:
        """Score (B, H, D) latents by max or mean Mahalanobis distance across patches."""
        diff = latents.to(dtype=torch.float64, device=self.mean.device) - self.mean
        dist = torch.einsum("btd,de,bte->bt", diff, self.inv_cov, diff)
        if reduce == "max":
            return dist.max(dim=1).values.to(torch.float32)
        if reduce == "mean":
            return dist.mean(dim=1).to(torch.float32)
        raise ValueError(f"Unsupported reduce={reduce!r}; expected 'max' or 'mean'")


@torch.no_grad()
def fit_latent_mahalanobis(
    latents: torch.Tensor, ridge: float = 1e-2
) -> LatentMahalanobis:
    """Fit mean and regularized inverse covariance on normal training latents (N, H, D)."""
    flat = latents.reshape(-1, latents.size(-1)).to(torch.float64)
    if flat.size(0) < 2:
        raise ValueError("Need at least 2 latent vectors to fit Mahalanobis covariance")
    mean = flat.mean(dim=0)
    centered = flat - mean
    cov = (centered.T @ centered) / (flat.size(0) - 1)
    cov = cov + ridge * torch.eye(cov.size(0), dtype=torch.float64, device=cov.device)
    inv_cov = torch.linalg.inv(cov)
    return LatentMahalanobis(mean=mean, inv_cov=inv_cov)
