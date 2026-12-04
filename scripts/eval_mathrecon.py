"""Run the training-free reconstruction (app/mathrecon.py) on the fixed demo scene and test it.

Pass test (written before the run, same numbers as the truth is held to):
  ghost fire  each of the 3 wisps has >= 20% of its pixels detected; detections farther than
              8 px from any wisp <= 50 px
  fires       flame index: flaming >= 0.15, embers <= 0.05; embers read as flame <= 10%;
              colour temperature within 10% of the truth (1190 K, 906 K)
Noise-free snapshot. Mask: app.optics.make_mask(512, 512, 12, seed).

Run:  python scripts/eval_mathrecon.py --seeds 100 101 102
"""
# %% 0. Settings
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import mathrecon, metrics  # noqa: E402
from app.optics import make_mask  # noqa: E402

SCENE = ROOT / "data" / "demo_ghost_camera" / "ghost_camera_scene.h5"
OUT = ROOT / "data" / "demo_ghost_camera"
CUBE_SHA16 = "0b26160002f655d3"  # the fixed scene; must not change

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[100])
ap.add_argument("--win", type=int, default=12)
ap.add_argument("--noise_rel", type=float, default=0.0, help="Gaussian noise, sigma = this x each pixel's y")
ap.add_argument("--noise_bits", type=int, default=0, help="Gaussian noise, sigma = max(y) / 2^bits")
ap.add_argument("--tag", default="")
a = ap.parse_args()

with h5py.File(SCENE, "r") as h:
    X = h["gt_cube"][()]
    lab = h["labels"][()]
assert hashlib.sha256(X.tobytes()).hexdigest()[:16] == CUBE_SHA16, "the demo scene changed"
X = X.astype(np.float64)
wisps, nw = ndimage.label(lab == 3)


# %% 1. The pass test
def test(Xh, reliable):
    ind = mathrecon.indices(Xh, reliable)
    gas = lab == 3
    near = ndimage.binary_dilation(gas, iterations=8)
    c1 = ndimage.binary_erosion(lab == 1, iterations=2)
    c2 = ndimage.binary_erosion(lab == 2, iterations=2)
    hits = [float((ind["is_ghostfire"] & (wisps == i)).sum() / (wisps == i).sum()) for i in range(1, nw + 1)]
    r = {"wisp_hit": [round(x, 2) for x in hits],
         "ghost_false_far_px": int((ind["is_ghostfire"] & ~near).sum()),
         "flame_idx": [round(float(np.median(ind["flame"][c1])), 3), round(float(np.median(ind["flame"][c2])), 3)],
         "embers_as_flame": round(float((ind["is_flame"] & (lab == 2)).sum() / (lab == 2).sum()), 3),
         "T_colour": [round(float(np.median(ind["T_colour"][c1]))), round(float(np.median(ind["T_colour"][c2])))]}
    r["PASS"] = bool(min(hits) >= 0.20 and r["ghost_false_far_px"] <= 50 and r["flame_idx"][0] >= 0.15
                     and r["flame_idx"][1] <= 0.05 and r["embers_as_flame"] <= 0.10
                     and abs(r["T_colour"][0] / 1190 - 1) <= 0.10 and abs(r["T_colour"][1] / 906 - 1) <= 0.10)
    return r, ind


print("truth", json.dumps(test(X, None)[0]))

# %% 2. Reconstruct from the snapshot only, for each mask
results = {}
for seed in a.seeds:
    Phi = make_mask(512, 512, 12, seed=seed).astype(np.float64)
    Y = (X * Phi).sum(2)
    rng = np.random.default_rng(seed + 7)
    if a.noise_rel > 0:
        Y = Y * (1 + a.noise_rel * rng.normal(size=Y.shape))
    if a.noise_bits > 0:
        Y = Y + Y.max() / 2**a.noise_bits * rng.normal(size=Y.shape)
    Y = np.maximum(Y, 1e-9)
    t0 = time.time()
    rec = mathrecon.reconstruct(Y, Phi, win=a.win)
    dt = time.time() - t0
    r, _ = test(rec["X"], rec["reliable"])
    r["seconds"] = round(dt, 1)
    r["psnr_db"] = round(metrics.psnr(X, rec["X"]), 2)
    r["reliable_share"] = round(float(rec["reliable"].mean()), 3)
    results[seed] = r
    print("seed", seed, json.dumps(r), flush=True)
    np.savez_compressed(OUT / f"mathrecon{a.tag}_seed{seed}.npz", X=rec["X"].astype(np.float32),
                        reliable=rec["reliable"], q=rec["q"].astype(np.float32), Y=Y.astype(np.float32))
(OUT / f"mathrecon{a.tag}_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
