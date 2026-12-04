"""Cache the local least-squares misfit q (how well the local fit explains the snapshot) per scene / mask.

Used by app/srnet_night_v4.py to decide where SRNet may change the least-squares colour.
Same windows and masks as scripts/precompute_local_ls_v2.py; q is data only (no truth).
Output: data/<data>/ls_cache_v2/<scene>_m<seed>_q.npy  (512, 512) float32

Run:  python scripts/precompute_local_ls_q.py --k 12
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
C = D / "ls_cache_v2"

jobs = [(f, list(range(1000, 1000 + a.k))) for f in sorted((D / "train").glob("*.h5"))]
jobs += [(f, [100]) for f in sorted((D / "val").glob("*.h5"))]
jobs += [(f, [100, 101, 102]) for f in sorted((D / "test").glob("*.h5"))]
t0, n = time.time(), 0
for f, seeds in jobs:
    with h5py.File(f, "r") as h:
        X = h["gt_cube"][()].astype(np.float64)
    for seed in seeds:
        out = C / f"{f.stem}_m{seed}_q.npy"
        if out.exists():
            continue
        Phi = srnet.mask_patch(512, 512, seed).astype(np.float64)
        _, q = mathrecon.local_ls((X * Phi).sum(2), Phi, win=12, stride=4)
        np.save(out, q.astype(np.float32))
        n += 1
    print(f"{f.parent.name}/{f.stem}: {len(seeds)} masks  {time.time() - t0:.0f}s", flush=True)
print("DONE", n, "new files", flush=True)
