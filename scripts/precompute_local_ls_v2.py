"""Cache the floored least-squares colour of app/srnet_night_v3.py for night-scene / mask pairs.

改动说明（相对 scripts/precompute_local_ls.py；旧脚本和旧缓存 ls_cache/ 都不动）
  * Uses srnet_night_v3.ls_colour (ln s >= about -12; the old cache had -707 at fire edges).
  * Writes data/<data>/ls_cache_v2/<scene>_m<seed>.npy, (12, 512, 512) float16.
Masks: train seeds 1000 ... 1000 + K - 1, val 100, test 100, 101, 102 (srnet.mask_patch).

Run:  python scripts/precompute_local_ls_v2.py --k 12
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
from app import srnet  # noqa: E402
from app import srnet_night_v3 as SN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="night25_v3")
ap.add_argument("--k", type=int, default=12)
a = ap.parse_args()
D = ROOT / "data" / a.data
C = D / "ls_cache_v2"
C.mkdir(exist_ok=True)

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
        L = SN.ls_colour((X * Phi).sum(2), Phi)
        assert np.isfinite(L).all() and L.min() > -15, (f.stem, seed, float(L.min()))
        np.save(out, L.astype(np.float16))
        n += 1
    print(f"{f.parent.name}/{f.stem}: {len(seeds)} masks  {time.time() - t0:.0f}s", flush=True)
print("DONE", n, "new files", flush=True)
