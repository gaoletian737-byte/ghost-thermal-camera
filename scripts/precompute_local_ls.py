"""Local least-squares colour (app/mathrecon.py, no training) for night-scene / mask pairs, cached.

Used only if SRNet is trained to correct this estimate (scripts/train_srnet_night.py --init_ls).
Masks: windows of the SRNet mask, srnet.mask_patch(512, 512, seed).
  train scenes: seeds 1000 ... 1000 + K - 1     val: 100     test: 100, 101, 102
Output: data/<data>/ls_cache/<scene>_m<seed>.npy  (12, 512, 512) float16, ln colour

Run:  python scripts/precompute_local_ls.py --k 12
"""
# %% 0. Settings
import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import mathrecon, srnet  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="night25_v3")
ap.add_argument("--k", type=int, default=12)
a = ap.parse_args()
D = ROOT / "data" / a.data
C = D / "ls_cache"
C.mkdir(exist_ok=True)


def ln_colour(Y, Phi):
    V, _ = mathrecon.local_ls(Y, Phi, win=12, stride=4)
    b0 = np.maximum(V.sum(2, keepdims=True), 1e-300)
    s = np.maximum(V / b0, 1e-4)
    s = s / s.sum(2, keepdims=True)
    return np.log(s).transpose(2, 0, 1).astype(np.float16)


jobs = [(f, list(range(1000, 1000 + a.k))) for f in sorted((D / "train").glob("*.h5"))]
jobs += [(f, [100]) for f in sorted((D / "val").glob("*.h5"))]
jobs += [(f, [100, 101, 102]) for f in sorted((D / "test").glob("*.h5"))]
t0, n = time.time(), 0
for f, seeds in jobs:
    with h5py.File(f, "r") as h:
        X = h["gt_cube"][()].astype(np.float64)
    for seed in seeds:
        out = C / f"{f.stem}_m{seed}.npy"
        if out.exists():
            continue
        Phi = srnet.mask_patch(512, 512, seed).astype(np.float64)
        np.save(out, ln_colour((X * Phi).sum(2), Phi))
        n += 1
    print(f"{f.parent.name}/{f.stem}: {len(seeds)} masks  {time.time() - t0:.0f}s", flush=True)
print("DONE", n, "new files", flush=True)
