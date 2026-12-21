"""Export trained TelemetryJEPA weights to a flat binary format for C11/Tessera runtimes."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
import torch.nn as nn

from jepa_telemetry.model import LatentMahalanobis, TelemetryJEPA, TransformerEncoder

MAGIC = b"JEPA0001"
MAGIC_V2 = b"JEPA0002"
# The C runtime scores the trailing 4 patches and needs at least one context patch.
RUNTIME_HORIZON_PATCHES = 4


def _write_f32(f: BinaryIO, tensor: torch.Tensor) -> None:
    arr = np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype=np.float32)
    f.write(arr.tobytes())


def _write_linear(f: BinaryIO, layer: nn.Linear) -> None:
    # Store weight as (in_features, out_features) or standard (out_features, in_features).
    # Standard PyTorch layout: weight (out, in), bias (out,).
    _write_f32(f, layer.weight)
    _write_f32(f, layer.bias)


def _write_layernorm(f: BinaryIO, ln: nn.LayerNorm) -> None:
    _write_f32(f, ln.weight)
    _write_f32(f, ln.bias)


def _write_encoder(f: BinaryIO, enc: TransformerEncoder) -> None:
    for layer in enc.layers.layers:
        _write_layernorm(f, layer.norm1)
        # Split combined in_proj_weight (3*D, D) and in_proj_bias (3*D,)
        _write_f32(f, layer.self_attn.in_proj_weight)
        _write_f32(f, layer.self_attn.in_proj_bias)
        _write_linear(f, layer.self_attn.out_proj)
        _write_layernorm(f, layer.norm2)
        _write_linear(f, layer.linear1)
        _write_linear(f, layer.linear2)
    _write_layernorm(f, enc.norm)


def export_jepa_binary(
    model: TelemetryJEPA,
    out_path: str | Path,
    threshold: float = 0.05,
    mahalanobis: LatentMahalanobis | None = None,
) -> Path:
    """Write model hyperparameters, threshold, and float32 weights into a .jepa file."""
    path = Path(out_path)
    cfg = model.cfg
    if cfg.num_patches <= RUNTIME_HORIZON_PATCHES:
        raise ValueError(
            f"the C runtime needs num_patches > {RUNTIME_HORIZON_PATCHES}, got {cfg.num_patches}"
        )
    if cfg.d_model % cfg.n_heads or cfg.predictor_dim % cfg.n_heads:
        raise ValueError("d_model and predictor_dim must be divisible by n_heads")
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"refusing to export non-finite weights ({name})")
    if mahalanobis is not None:
        if mahalanobis.mean.shape != (cfg.d_model,) or mahalanobis.inv_cov.shape != (
            cfg.d_model,
            cfg.d_model,
        ):
            raise ValueError("mahalanobis mean/inv_cov shape mismatch with d_model")
        if not (
            bool(torch.isfinite(mahalanobis.mean).all())
            and bool(torch.isfinite(mahalanobis.inv_cov).all())
        ):
            raise ValueError("refusing to export non-finite mahalanobis parameters")
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"threshold must be a finite, non-negative number, got {threshold!r}")
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("wb") as f:
        f.write(MAGIC_V2 if mahalanobis is not None else MAGIC)
        f.write(
            struct.pack(
                "<8If",
                cfg.seq_len,
                cfg.patch_size,
                cfg.num_channels,
                cfg.d_model,
                cfg.n_heads,
                cfg.encoder_layers,
                cfg.predictor_layers,
                cfg.predictor_dim,
                float(threshold),
            )
        )

        # Context branch
        _write_linear(f, model.tokenizer.proj)
        _write_layernorm(f, model.tokenizer.norm)
        _write_f32(f, model.pos_embed.squeeze(0))
        _write_encoder(f, model.context_encoder)

        # Target EMA branch
        _write_linear(f, model.target_tokenizer.proj)
        _write_layernorm(f, model.target_tokenizer.norm)
        _write_f32(f, model.target_pos_embed.squeeze(0))
        _write_encoder(f, model.target_encoder)

        # Predictor branch
        _write_linear(f, model.pred_in)
        _write_f32(f, model.mask_token.squeeze(0).squeeze(0))
        _write_f32(f, model.pred_pos_embed.squeeze(0))
        _write_encoder(f, model.predictor)
        _write_linear(f, model.pred_out)

        if mahalanobis is not None:
            _write_f32(f, mahalanobis.mean)
            _write_f32(f, mahalanobis.inv_cov)

    return path
