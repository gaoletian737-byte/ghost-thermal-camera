"""Metasurface optics: random transmission mask and the snapshot forward model.

Forward model (exact, see .kiro/steering/physics-and-honesty.md):
    Y[h, w] = sum over c of X[h, w, c] * Phi[h, w, c]
"""
from __future__ import annotations

import numpy as np
import torch


def make_mask(h: int, w: int, c: int, seed: int) -> np.ndarray:
    """Random metasurface transmission, uniform in [0, 1), shape (h, w, c), float32."""
    if h <= 0 or w <= 0 or c <= 0:
        raise ValueError(f"mask shape must be positive, got {(h, w, c)}")
    rng = np.random.default_rng(seed)
    return rng.random((h, w, c), dtype=np.float32)


def forward(X: np.ndarray, Phi: np.ndarray) -> np.ndarray:
    """Snapshot Y = sum_c X * Phi. X and Phi are (H, W, C); returns (H, W) float32."""
    if X.ndim != 3 or X.shape != Phi.shape:
        raise ValueError(f"X and Phi must both be (H, W, C); got {X.shape} and {Phi.shape}")
    return np.sum(X * Phi, axis=2).astype(np.float32)


def forward_t(X_t: torch.Tensor, Phi_t: torch.Tensor) -> torch.Tensor:
    """Torch twin of `forward`. Tensors are (1, C, H, W); returns (1, 1, H, W)."""
    return torch.sum(X_t * Phi_t, dim=1, keepdim=True)


def add_noise(Y: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Optional additive Gaussian sensor noise. Off unless the user asks (sigma > 0)."""
    if sigma <= 0:
        return Y
    rng = np.random.default_rng(seed)
    return (Y + rng.normal(0.0, sigma, Y.shape)).astype(np.float32)
