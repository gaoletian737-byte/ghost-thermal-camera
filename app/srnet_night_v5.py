"""SRNet for night scenes, v5 = v4 with a finer least-squares colour and a sharper gate.

改动说明（相对 app/srnet_night_v4.py；v4 文件不动）
  * Least squares: 8 x 8 windows, stride 2 (v4: 12 x 12, stride 4). Colour error inside the ghost fire
    halves (band 1: 0.49% -> 0.25% on the fixed scene).
  * Gate: G = sigmoid(4 ln(q / (10 median q))) (v4: sigmoid(2 ln(q / (5 median q)))). On pixels the
    ghost-fire test counts as reliable (q < 5 median q) G <= 0.06, so SRNet hardly touches the sky;
    at fires and edges (q >> 10 median q) G ~ 1.
Same network, inputs, brightness and checkpoints format as v4.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import mathrecon
from .srnet_night_v4 import LS_MU, LS_SD, build, load, log_colour, to_cube  # noqa: F401

WIN, STRIDE = 8, 2
Q_FACTOR, SHARP = 10.0, 4.0


def ls_and_q(Y, Phi):
    """Floored least-squares ln colour (12, H, W) float32 and the misfit map q (H, W) float32."""
    V, q = mathrecon.local_ls(np.asarray(Y, np.float64), np.asarray(Phi, np.float64), win=WIN, stride=STRIDE)
    s = np.maximum(V, 1e-4 * np.abs(V).max(axis=2, keepdims=True) + 1e-300)
    s = s / s.sum(2, keepdims=True)
    return np.log(s).transpose(2, 0, 1).astype(np.float32), q.astype(np.float32)


def gate(q):
    q = np.asarray(q, np.float64)
    z = SHARP * (np.log(np.maximum(q, 1e-12)) - np.log(Q_FACTOR * np.median(q)))
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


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
