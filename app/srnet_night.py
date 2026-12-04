"""SRNet for the night scenes: same network as app/srnet.py (HyperspecI V1, 12 bands), new input/output.

Why the change: a night scene spans 1e5 in brightness (a 1200 K fire next to a 270 K sky). The original
scaling (Y / max(Y), output X / max(Y) * 10) leaves the sky at 1e-5 of the output range, so its colour
is lost. Here:
  input   ln Y, standardised with the training set's mean and spread (mu, sd)
  output  12 logits -> log-softmax = ln of the colour s (s sums to 1 over the bands)
  cube    X = s * Y / sum_c(Phi_c s_c)   (brightness from each pixel's own measurement)
Training target: ln s of the true cube, L1 loss; every pixel counts the same, fire or sky.
Mask: the same seeded 1024 x 1024 x 12 mask as app/srnet.py, a window divided by its max.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import srnet

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "srnet_night12.pth"


def build():
    return srnet.build()


def log_colour(model, Y_t, P_t, mu, sd):
    """Y_t (B, 1, H, W) > 0, P_t (B, 12, H, W) -> ln s (B, 12, H, W)."""
    yin = (torch.log(Y_t.clamp_min(1e-12)) - mu) / sd
    return torch.log_softmax(model(yin, P_t), dim=1)


def to_cube(log_s, Y_t, P_t):
    s = log_s.exp()
    return s * Y_t / (P_t * s).sum(1, keepdim=True).clamp_min(1e-12)


def load(path=WEIGHTS, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build().to(device)
    m.load_state_dict(ck["state"])
    return m.eval(), float(ck["mu"]), float(ck["sd"])


def reconstruct(Y, Phi, model, mu, sd, device=None):
    """Y (H, W), Phi (H, W, 12) numpy -> X_hat (H, W, 12) numpy."""
    device = device or next(model.parameters()).device
    h, w = Y.shape
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
    Y_t = torch.from_numpy(np.asarray(Y, np.float32))[None, None].to(device)
    P_t = torch.from_numpy(np.asarray(Phi, np.float32)).permute(2, 0, 1)[None].to(device)
    if ph or pw:
        Y_t = F.pad(Y_t, (0, pw, 0, ph), mode="replicate")
        P_t = F.pad(P_t, (0, pw, 0, ph), mode="replicate")
    with torch.no_grad():
        X = to_cube(log_colour(model, Y_t, P_t, mu, sd), Y_t, P_t)[..., :h, :w]
    return X[0].permute(1, 2, 0).double().cpu().numpy()
