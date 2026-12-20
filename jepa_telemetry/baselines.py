"""Simple non-neural reference detectors, so JEPA scores can be compared against something.

Both score only the trailing ``horizon`` time steps of a window (default 32 = 4 patches of 8),
matching what ``TelemetryJEPA.score_anomaly`` looks at.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

Scorer = Callable[[np.ndarray], np.ndarray]


def fit_baselines(train: np.ndarray, horizon: int = 32) -> Dict[str, Scorer]:
    """Fit baselines on normal training windows of shape (N, T, C); returns name -> scorer."""
    n, t, c = train.shape
    flat = train.reshape(-1, c).astype(np.float64)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0) + 1e-6

    def zscore(x: np.ndarray) -> np.ndarray:
        z = np.abs((x[:, -horizon:, :].astype(np.float64) - mean) / std)
        return z.mean(axis=(1, 2))

    # VAR(1): x_t ~ A x_{t-1} + b, fitted by least squares on normal data.
    prev = train[:, :-1, :].reshape(-1, c).astype(np.float64)
    nxt = train[:, 1:, :].reshape(-1, c).astype(np.float64)
    design = np.hstack([prev, np.ones((len(prev), 1))])
    coef, *_ = np.linalg.lstsq(design, nxt, rcond=None)

    def var1(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float64)
        p = x[:, -horizon - 1 : -1, :]
        pred = np.concatenate([p, np.ones(p.shape[:2] + (1,))], axis=-1) @ coef
        resid = x[:, -horizon:, :] - pred
        return (resid**2).mean(axis=(1, 2))

    return {"zscore": zscore, "var1_residual": var1}
