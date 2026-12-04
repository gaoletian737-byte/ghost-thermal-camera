"""SRNet for night scenes, v3 = v2 with a safe least-squares colour.

改动说明（相对 app/srnet_night_v2.py；v2 文件不动）
  * ls_colour: v2 divided by the band sum, which is <= 0 in about 0.2% of the pixels (fire edges, where the
    local fit fails). Those pixels got ln s ~ -707, the cube became 0 there and the loss was swamped.
    v3 floors each band at 1e-4 x the pixel's largest |value| and then divides by the sum, so
    ln s >= about -12 everywhere. Everything else is v2.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import mathrecon
from .srnet_night_v2 import LS_MU, LS_SD, build, load, log_colour, to_cube  # noqa: F401


def ls_colour(Y, Phi):
    """Training-free ln colour (12, H, W) float32 from app/mathrecon.local_ls, floored."""
    V, _ = mathrecon.local_ls(np.asarray(Y, np.float64), np.asarray(Phi, np.float64), win=12, stride=4)
    s = np.maximum(V, 1e-4 * np.abs(V).max(axis=2, keepdims=True) + 1e-300)
    s = s / s.sum(2, keepdims=True)
    return np.log(s).transpose(2, 0, 1).astype(np.float32)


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
