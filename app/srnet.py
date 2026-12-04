"""SRNet reconstruction (Bian et al., Nature 2024, github.com/bianlab/HyperspecI).

Only what the original code models:
    Y = sum_c X * Phi, optional Gaussian noise on Y / max(Y), clipped to [0, 1].
    SRNet(Y / max(Y), Phi) -> X / max(Y) * 10, so X_hat = out * max(Y) / 10.
Phi is a window of one seeded uniform random 1024 x 1024 x 12 mask, divided by its max.
Weights come from scripts/train_srnet.py on public MASTER chunks (chunk_01 held out).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .optics import make_mask
from .srnet_arch import SRNet

MODELS = Path(__file__).resolve().parent.parent / "models"
WEIGHTS = MODELS / "srnet_master12.pth"
MASK_SIDE = 1024
MASK_SEED = 2024
INIT_DIV_RAT = 10.0
C = 12


def build() -> SRNet:
    """The original V1 configuration, with 12 output bands instead of 61."""
    return SRNet(in_channels=1, out_channels=C, dim=32, deep_stage=3,
                 num_blocks=[1, 1, 1, 1], num_heads=[1, 2, 4, 8])


def available() -> bool:
    return WEIGHTS.is_file()


@lru_cache(maxsize=1)
def full_mask() -> np.ndarray:
    return make_mask(MASK_SIDE, MASK_SIDE, C, seed=MASK_SEED)


def mask_patch(h: int, w: int, seed: int) -> np.ndarray:
    """(h, w, 12) window of the big mask at a seed-chosen place, divided by its max."""
    if h > MASK_SIDE or w > MASK_SIDE:
        raise ValueError(f"the SRNet mask is {MASK_SIDE} x {MASK_SIDE}; crop {h} x {w} is too big")
    rng = np.random.default_rng(seed)
    top = int(rng.integers(0, MASK_SIDE - h + 1))
    left = int(rng.integers(0, MASK_SIDE - w + 1))
    m = full_mask()[top:top + h, left:left + w].copy()
    return m / m.max()


def measure(X: np.ndarray, Phi: np.ndarray, sigma: float = 0.0, seed: int = 0) -> np.ndarray:
    """Snapshot Y (H, W). sigma is relative to max(Y), as in the original (e.g. 1/255)."""
    Y = np.sum(X * Phi, axis=2).astype(np.float32)
    if sigma > 0:
        y_max = float(Y.max())
        rng = np.random.default_rng(seed)
        Y = np.clip(Y / y_max + rng.normal(0, sigma, Y.shape), 0, 1).astype(np.float32) * y_max
    return Y


@lru_cache(maxsize=2)
def _model(device: str) -> SRNet:
    m = build().to(device)
    m.load_state_dict(torch.load(WEIGHTS, map_location=device, weights_only=True))
    return m.eval()


@dataclass
class SRResult:
    Xhat: np.ndarray
    seconds: float
    device: str


def reconstruct(Y: np.ndarray, Phi: np.ndarray, device: torch.device | None = None,
                model: SRNet | None = None) -> SRResult:
    if model is not None:
        device = next(model.parameters()).device
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = model if model is not None else _model(str(device))
    t0 = time.perf_counter()
    h, w = Y.shape
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16  # SRNet needs sides divisible by 16
    y_max = float(Y.max()) or 1.0
    Y_t = torch.from_numpy(Y / y_max).float()[None, None].to(device)
    P_t = torch.from_numpy(Phi).float().permute(2, 0, 1)[None].to(device)
    if ph or pw:
        Y_t = F.pad(Y_t, (0, pw, 0, ph))
        P_t = F.pad(P_t, (0, pw, 0, ph))
    was_training = m.training
    m.eval()
    with torch.no_grad():
        out = m(Y_t, P_t)[..., :h, :w].clamp(min=0) * y_max / INIT_DIV_RAT
    m.train(was_training)
    Xhat = out.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
    return SRResult(Xhat, time.perf_counter() - t0, str(device))
