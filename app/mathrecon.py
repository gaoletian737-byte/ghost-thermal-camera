"""Training-free reconstruction for the ghost camera: pure math, no training set, no network.

Forward model (same as app/optics.py):  y = sum_c Phi_c * X_c, one snapshot, 12 bands.

Two estimates of the 12-band cube, then merged:
  1. PnP-GAP with a TV prior: generalized alternating projection with a plug-in denoiser,
     Yuan, Liu, Suo, Dai, "Plug-and-Play Algorithms for Large-scale Snapshot Compressive Imaging",
     CVPR 2020 (github.com/liuyang12/PnP-SCI). Good on the fires, poor on the dim night sky.
  2. Local weighted least squares. In a small window the colour (spectral shape) changes slowly,
     so  y_p = Phi_p . v(p),  v(p) = v0 + dy * v_y + dx * v_x  (36 unknowns per window,
     144 equations for a 12 x 12 window). Weights 1 / y_p, so a pixel of night sky counts as much
     as a pixel of fire. Each window's misfit says how far to trust it; windows are blended with
     a tent weight / misfit^2. Brightness then comes from each pixel's own measurement.
Merge: hot pixels (4.06 um brightness temperature > 400 K in estimate 1, grown by 3 px) from 1,
the rest from 2. Reliable pixels: local misfit < 5 x the median misfit (data only, no truth).

Indices (same formulas as scripts/demo_ghost_camera_scene.py):
  flame index   ln(L lambda^5) at 4.18 um minus the line through 4.06 and 4.67 um
  colour T      from 3.90 and 4.97 um (Wien), no emissivity needed
  ghost score   matched filter for "3.28 and 3.44 um up, the rest unchanged", on reliable pixels
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.restoration import denoise_tv_chambolle

from .haunted import bt, wavelengths

C2 = 14387.77  # um K
CH4 = np.array([1.0, 0.48] + [0.0] * 10)  # swamp-gas signature in ln radiance (bands 1 : 2)


# ---------------------------------------------------------------- 1. PnP-GAP, TV prior
def gap_tv(Y, Phi, iters=60, weight=0.05, tv_iters=15):
    C = Phi.shape[2]
    Psum = (Phi**2).sum(2)
    x = Phi * (Y / Psum)[..., None]
    y1 = np.zeros_like(Y)
    for _ in range(iters):
        yb = (x * Phi).sum(2)
        y1 = y1 + (Y - yb)
        x = x + Phi * ((y1 - yb) / Psum)[..., None]
        lo = x.reshape(-1, C).min(0); hi = x.reshape(-1, C).max(0)
        zn = (x - lo) / np.maximum(hi - lo, 1e-12)
        zn = np.stack([denoise_tv_chambolle(zn[..., c], weight=weight, max_num_iter=tv_iters)
                       for c in range(C)], -1)
        x = zn * (hi - lo) + lo
    return x


# ---------------------------------------------------------------- 2. local weighted least squares
def local_ls(Y, Phi, win=12, stride=4, ridge=1e-8):
    """Returns (V, q): the blended local estimate (H, W, C) and the local misfit map (H, W)."""
    H, W, C = Phi.shape
    half = win // 2
    yy, xx = np.mgrid[-half:half, -half:half] / half
    Bm = np.stack([np.ones_like(yy).ravel(), yy.ravel(), xx.ravel()], -1)
    K = Bm.shape[1]
    tent = (1 - np.abs(yy)) * (1 - np.abs(xx))
    out = np.zeros((H, W, C)); wsum = np.zeros((H, W)); qsum = np.zeros((H, W)); tsum = np.zeros((H, W))
    cys = list(range(half, H - half + 1, stride)); cxs = list(range(half, W - half + 1, stride))
    if cys[-1] != H - half:
        cys.append(H - half)
    if cxs[-1] != W - half:
        cxs.append(W - half)
    for y0 in cys:
        for x0 in cxs:
            sl = (slice(y0 - half, y0 + half), slice(x0 - half, x0 + half))
            A = (Bm[:, :, None] * Phi[sl].reshape(-1, C)[:, None, :]).reshape(-1, K * C)
            yv = Y[sl].ravel()
            w = 1.0 / np.maximum(yv, 1e-12)
            Aw = A * w[:, None]; yw = yv * w
            G = Aw.T @ Aw
            th = np.linalg.solve(G + ridge * np.trace(G) / (K * C) * np.eye(K * C), Aw.T @ yw)
            rms = float(np.sqrt(np.mean((Aw @ th - yw) ** 2)))
            v = (Bm @ th.reshape(K, C)).reshape(win, win, C)
            wt = tent / (rms + 1e-5) ** 2
            out[sl] += wt[..., None] * v
            wsum[sl] += wt
            qsum[sl] += tent * rms
            tsum[sl] += tent
    return out / np.maximum(wsum, 1e-300)[..., None], qsum / np.maximum(tsum, 1e-12)


def from_local(V, Y, Phi):
    """Colour from the local fit (kept positive), brightness from each pixel's own measurement."""
    b0 = np.maximum(V.sum(2, keepdims=True), 1e-300)
    s = np.maximum(V / b0, 1e-4)
    s = s / s.sum(2, keepdims=True)
    b = Y / (Phi * s).sum(2)
    return s * b[..., None]


def hot_mask(A, T_K=400.0):
    return np.nan_to_num(bt(np.maximum(A[..., 5], 1e-9), 5)) > T_K


def reconstruct(Y, Phi, win=12, stride=4, gap_iters=60, q_factor=5.0):
    """Returns dict: X (merged cube), X_gap, X_local, misfit q, reliable mask."""
    Y = np.asarray(Y, dtype=np.float64); Phi = np.asarray(Phi, dtype=np.float64)
    Xg = gap_tv(Y, Phi, iters=gap_iters)
    V, q = local_ls(Y, Phi, win=win, stride=stride)
    Xl = from_local(V, Y, Phi)
    use_gap = ndimage.binary_dilation(hot_mask(Xg), iterations=3)
    X = np.where(use_gap[..., None], Xg, Xl)
    reliable = (q < q_factor * np.median(q)) & ~use_gap
    return {"X": X, "X_gap": Xg, "X_local": Xl, "q": q, "reliable": reliable, "from_gap": use_gap}


# ---------------------------------------------------------------- indices
def indices(A, reliable=None, ghost_thr=5.0, min_px=30):
    """flame index, colour temperature, hot mask, ghost score and ghost detections."""
    A = np.asarray(A, dtype=np.float64)
    WL = wavelengths()
    y = np.log(np.maximum(A, 1e-9) * WL**5); xw = 1 / WL
    flame = y[..., 6] - (y[..., 5] + (y[..., 8] - y[..., 5]) * (xw[6] - xw[5]) / (xw[8] - xw[5]))
    T_col = C2 * (xw[4] - xw[10]) / np.maximum(y[..., 10] - y[..., 4], 1e-6)
    hot = hot_mask(A)
    ok = ~hot if reliable is None else (~hot & reliable)
    ly = np.log(np.maximum(A, 1e-9))
    if reliable is None:
        hp = ly - np.stack([ndimage.gaussian_filter(ly[..., k], 25) for k in range(12)], -1)
    else:  # local mean from reliable pixels only
        den = np.maximum(ndimage.gaussian_filter(ok.astype(float), 25), 1e-6)
        hp = ly - np.stack([ndimage.gaussian_filter(np.where(ok, ly[..., k], 0.0), 25) / den
                            for k in range(12)], -1)
    R = hp[ok]; mu = R.mean(0); Ci = np.linalg.inv(np.cov((R - mu).T) + 1e-8 * np.eye(12))
    g = np.where(ok, ((hp - mu) @ Ci @ CH4) / np.sqrt(CH4 @ Ci @ CH4), 0.0)
    det = g > ghost_thr
    comp, n = ndimage.label(det)
    sz = ndimage.sum(det, comp, range(1, n + 1))
    det = np.isin(comp, 1 + np.nonzero(sz >= min_px)[0])
    return {"flame": flame, "T_colour": T_col, "hot": hot, "is_flame": hot & (flame > 0.08),
            "ghost": g, "is_ghostfire": det}
