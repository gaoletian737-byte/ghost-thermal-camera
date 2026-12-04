"""SRNet for night scenes, v2: SRNet corrects a training-free colour estimate.

改动说明（相对 app/srnet_night.py；v1 文件不动）
  * Same SRNet body (HyperspecI V1, 12 bands). Only the first layer of the mask branch changes:
    it takes 24 channels instead of 12: the mask Phi and the local least-squares colour
    ln s_LS from app/mathrecon.py (standardised), so the network sees where the estimate stands.
  * Output: ln s = log_softmax(ln s_LS + SRNet(...)). The last layer starts at zero, so an untrained
    network returns the least-squares colour; training only learns the corrections (edges, fires).
  * Brightness, as in v1: X = s * Y / sum_c(Phi_c s_c).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import mathrecon, srnet

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "srnet_night12_v2.pth"
LS_MU, LS_SD = -2.5, 0.6   # rough standardisation of ln s (s ~ 1/12 = e^-2.5)


def build():
    m = srnet.build()
    m.embedding2 = nn.Conv2d(24, m.dim, kernel_size=3, padding=1, bias=False)
    nn.init.zeros_(m.mapping.weight)
    return m


def ls_colour(Y, Phi):
    """Training-free ln colour (12, H, W) float32 from app/mathrecon.local_ls."""
    V, _ = mathrecon.local_ls(np.asarray(Y, np.float64), np.asarray(Phi, np.float64), win=12, stride=4)
    b0 = np.maximum(V.sum(2, keepdims=True), 1e-300)
    s = np.maximum(V / b0, 1e-4)
    s = s / s.sum(2, keepdims=True)
    return np.log(s).transpose(2, 0, 1).astype(np.float32)


def log_colour(model, Y_t, P_t, LS_t, mu, sd):
    """Y_t (B,1,H,W), P_t (B,12,H,W), LS_t (B,12,H,W) ln s_LS -> ln s (B,12,H,W)."""
    yin = (torch.log(Y_t.clamp_min(1e-12)) - mu) / sd
    side = torch.cat([P_t, (LS_t - LS_MU) / LS_SD], 1)
    return torch.log_softmax(LS_t + model(yin, side), dim=1)


def to_cube(log_s, Y_t, P_t):
    s = log_s.exp()
    return s * Y_t / (P_t * s).sum(1, keepdim=True).clamp_min(1e-12)


def load(path=WEIGHTS, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build().to(device)
    m.load_state_dict(ck["state"])
    return m.eval(), float(ck["mu"]), float(ck["sd"])


def reconstruct(Y, Phi, model, mu, sd, ln_s_ls=None, device=None):
    """Y (H, W), Phi (H, W, 12) numpy -> X_hat (H, W, 12) numpy. ln_s_ls: cached ls_colour(Y, Phi)."""
    device = device or next(model.parameters()).device
    h, w = Y.shape
    LS = ls_colour(Y, Phi) if ln_s_ls is None else np.asarray(ln_s_ls, np.float32)
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
    Y_t = torch.from_numpy(np.asarray(Y, np.float32))[None, None].to(device)
    P_t = torch.from_numpy(np.asarray(Phi, np.float32)).permute(2, 0, 1)[None].to(device)
    L_t = torch.from_numpy(LS)[None].to(device)
    if ph or pw:
        Y_t, P_t, L_t = (F.pad(t, (0, pw, 0, ph), mode="replicate") for t in (Y_t, P_t, L_t))
    with torch.no_grad():
        X = to_cube(log_colour(model, Y_t, P_t, L_t, mu, sd), Y_t, P_t)[..., :h, :w]
    return X[0].permute(1, 2, 0).double().cpu().numpy()
