"""The pass test for night scenes, the same one the truth and app/mathrecon.py were held to.

analyse(): flame index, colour temperature, hot mask, ghost score and detections
  (plain version: global matched filter on high-passed ln radiance, no reliability mask).
pass_test(): on a reconstruction, against the scene's labels and its own truth:
  ghost fire  every wisp (connected part of label 3) has >= 20% of its pixels detected;
              detections farther than 8 px from any wisp <= 50 px
  fires       flame index: flaming >= 0.15, embers <= 0.05; embers read as flame <= 10%;
              colour temperature within 10% of the truth's (same formula on the true cube)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .haunted import bt, wavelengths

C2 = 14387.77
CH4 = np.zeros(12)
CH4[0], CH4[1] = 1.0, 0.48
FLAME, EMBER, GAS = 1, 2, 3


def analyse(A):
    A = np.asarray(A, dtype=np.float64)
    WL = wavelengths()
    y = np.log(np.maximum(A, 1e-9) * WL**5); xw = 1 / WL
    fi = y[..., 6] - (y[..., 5] + (y[..., 8] - y[..., 5]) * (xw[6] - xw[5]) / (xw[8] - xw[5]))
    tc = C2 * (xw[4] - xw[10]) / np.maximum(y[..., 10] - y[..., 4], 1e-6)
    hot = np.nan_to_num(bt(np.maximum(A[..., 5], 1e-9), 5)) > 400
    ly = np.log(np.maximum(A, 1e-9))
    hp = ly - np.stack([ndimage.gaussian_filter(ly[..., k], 25) for k in range(12)], -1)
    R = hp[~hot]; mu = R.mean(0); Ci = np.linalg.inv(np.cov((R - mu).T) + 1e-8 * np.eye(12))
    g = np.where(hot, 0, ((hp - mu) @ Ci @ CH4) / np.sqrt(CH4 @ Ci @ CH4))
    det = g > 5
    comp, n = ndimage.label(det)
    sz = ndimage.sum(det, comp, range(1, n + 1))
    det = np.isin(comp, 1 + np.nonzero(sz >= 30)[0])
    return {"flame": fi, "T_colour": tc, "hot": hot, "ghost": g, "is_ghostfire": det,
            "is_flame": hot & (fi > 0.08)}


def fire_cores(lab):
    return (ndimage.binary_erosion(lab == FLAME, iterations=2),
            ndimage.binary_erosion(lab == EMBER, iterations=2))


def truth_T(X, lab):
    ind = analyse(X)
    c1, c2 = fire_cores(lab)
    return [float(np.median(ind["T_colour"][c1])), float(np.median(ind["T_colour"][c2]))]


def pass_test(Xh, lab, T_ref, inst=None):
    """inst (optional): instance map; a wisp is then all its labelled pixels, even if split in parts.
    Without inst a wisp is a connected part of label 3 (the same thing for the fixed scene)."""
    ind = analyse(Xh)
    gas = lab == GAS
    if inst is None:
        wisps, nw = ndimage.label(gas)
        parts = [wisps == i for i in range(1, nw + 1)]
    else:
        parts = [gas & (inst == i) for i in np.unique(inst[gas])]
        nw = len(parts)
    near = ndimage.binary_dilation(gas, iterations=8)
    c1, c2 = fire_cores(lab)
    hits = [float((ind["is_ghostfire"] & m).sum() / m.sum()) for m in parts]
    r = {"wisp_hit": [round(h, 2) for h in hits],
         "false_far": int((ind["is_ghostfire"] & ~near).sum()),
         "flame_idx": [round(float(np.median(ind["flame"][c1])), 3), round(float(np.median(ind["flame"][c2])), 3)],
         "embers_as_flame": round(float((ind["is_flame"] & (lab == EMBER)).sum() / max((lab == EMBER).sum(), 1)), 3),
         "T": [round(float(np.median(ind["T_colour"][c1]))), round(float(np.median(ind["T_colour"][c2])))],
         "T_ref": [round(T_ref[0]), round(T_ref[1])]}
    r["PASS"] = bool(nw > 0 and min(hits) >= 0.20 and r["false_far"] <= 50 and r["flame_idx"][0] >= 0.15
                     and r["flame_idx"][1] <= 0.05 and r["embers_as_flame"] <= 0.10
                     and abs(r["T"][0] / T_ref[0] - 1) <= 0.10 and abs(r["T"][1] / T_ref[1] - 1) <= 0.10)
    return r


# ---------------------------------------------------------------- added 2026-12-04
def reliable_mask(q, hot, q_factor=5.0, grow=3):
    """Pixels whose local least-squares misfit q is < q_factor x its median, away from hot pixels.
    The same rule app/mathrecon.reconstruct uses (data only, no truth)."""
    return (q < q_factor * np.median(q)) & ~ndimage.binary_dilation(hot, iterations=grow)


def pass_test_reliable(Xh, lab, T_ref, inst, reliable):
    """pass_test, except the ghost-fire score is computed on reliable pixels only
    (app/mathrecon.indices with a reliability mask), as for the training-free method."""
    from . import mathrecon  # local import: mathrecon imports scikit-image
    r = pass_test(Xh, lab, T_ref, inst)
    ind = mathrecon.indices(Xh, reliable)
    gas = lab == GAS
    parts = [gas & (inst == i) for i in np.unique(inst[gas])]
    near = ndimage.binary_dilation(gas, iterations=8)
    hits = [float((ind["is_ghostfire"] & m).sum() / m.sum()) for m in parts]
    r["wisp_hit"] = [round(h, 2) for h in hits]
    r["false_far"] = int((ind["is_ghostfire"] & ~near).sum())
    r["reliable_share"] = round(float(reliable.mean()), 3)
    r["PASS"] = bool(len(hits) > 0 and min(hits) >= 0.20 and r["false_far"] <= 50 and r["flame_idx"][0] >= 0.15
                     and r["flame_idx"][1] <= 0.05 and r["embers_as_flame"] <= 0.10
                     and abs(r["T"][0] / T_ref[0] - 1) <= 0.10 and abs(r["T"][1] / T_ref[1] - 1) <= 0.10)
    return r
