"""SRNet for night scenes, v4 = v3, but SRNet only changes the colour where the least-squares fit is poor.

改动说明（相对 app/srnet_night_v3.py；v3 文件不动）
  * v3 let SRNet change every pixel. On the night sky the least-squares colour is already good to about
    0.1%, and SRNet's changes there (about 1%) hid the ghost fire (its signal is 5% in one band).
  * v4: ln s = log_softmax(ln s_LS + G * SRNet(...)), with the gate G = sigmoid(2 ln(q / (5 median q)))
    from the local fit's own misfit q (data only, no truth): G ~ 0 where the fit explains the snapshot
    (sky, smooth ground), G ~ 1 at edges and fires. Same network, inputs and brightness as v3.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import mathrecon
from .srnet_night_v2 import LS_MU, LS_SD, build, load, to_cube  # noqa: F401

Q_FACTOR = 5.0


def ls_and_q(Y, Phi):
    """Floored least-squares ln colour (12, H, W) float32 and the misfit map q (H, W) float32."""
    V, q = mathrecon.local_ls(np.asarray(Y, np.float64), np.asarray(Phi, np.float64), win=12, stride=4)
    s = np.maximum(V, 1e-4 * np.abs(V).max(axis=2, keepdims=True) + 1e-300)
    s = s / s.sum(2, keepdims=True)
    return np.log(s).transpose(2, 0, 1).astype(np.float32), q.astype(np.float32)


def gate(q):
    """q (H, W) numpy -> G (H, W) float32 in [0, 1]."""
    q = np.asarray(q, np.float64)
    z = 2.0 * (np.log(np.maximum(q, 1e-12)) - np.log(Q_FACTOR * np.median(q)))
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def log_colour(model, Y_t, P_t, LS_t, G_t, mu, sd):
    """Y_t (B,1,H,W), P_t (B,12,H,W), LS_t (B,12,H,W), G_t (B,1,H,W) -> ln s (B,12,H,W)."""
    yin = (torch.log(Y_t.clamp_min(1e-12)) - mu) / sd
    side = torch.cat([P_t, (LS_t - LS_MU) / LS_SD], 1)
    return torch.log_softmax(LS_t + G_t * model(yin, side), dim=1)


def reconstruct(Y, Phi, model, mu, sd, ln_s_ls=None, q=None, device=None):
    """Y (H, W), Phi (H, W, 12) numpy -> X_hat (H, W, 12) numpy. ln_s_ls, q: cached ls_and_q(Y, Phi)."""
    device = device or next(model.parameters()).device
    h, w = Y.shape
    if ln_s_ls is None or q is None:
        ln_s_ls, q = ls_and_q(Y, Phi)
    G = gate(q)
    ph, pw = (16 - h % 16) % 16, (16 - w % 16) % 16
    Y_t = torch.from_numpy(np.asarray(Y, np.float32))[None, None].to(device)
    P_t = torch.from_numpy(np.asarray(Phi, np.float32)).permute(2, 0, 1)[None].to(device)
    L_t = torch.from_numpy(np.asarray(ln_s_ls, np.float32))[None].to(device)
    G_t = torch.from_numpy(G)[None, None].to(device)
    if ph or pw:
        Y_t, P_t, L_t, G_t = (F.pad(t, (0, pw, 0, ph), mode="replicate") for t in (Y_t, P_t, L_t, G_t))
    with torch.no_grad():
        X = to_cube(log_colour(model, Y_t, P_t, L_t, G_t, mu, sd), Y_t, P_t)[..., :h, :w]
    return X[0].permute(1, 2, 0).double().cpu().numpy()
