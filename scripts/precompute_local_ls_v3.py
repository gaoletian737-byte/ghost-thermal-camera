"""Cache the local least-squares colour and misfit with a smaller window (8 x 8, stride 2).

改动说明（相对 scripts/precompute_local_ls_v2.py 和 precompute_local_ls_q.py；旧脚本和旧缓存都不动）
  * Window 8 x 8, stride 2 instead of 12 x 12, stride 4. On the fixed scene this halves the colour error
    in the ghost fire (band 1: 0.49% -> 0.25%) and lifts the weakest wisp from 29% to 38% detected
    (least squares alone, mask seed 100).
  * Writes data/<data>/ls_cache_v3/<scene>_m<seed>.npy (ln colour, fp16) and <scene>_m<seed>_q.npy (fp32).
  * Runs scenes in parallel (--workers). Workers do not import torch (each torch import reserves
    over 1 GB on Windows); the mask window is rebuilt with numpy and checked against srnet.mask_patch.
Masks: train seeds 1000 ... 1000 + K - 1, val 100, test 100, 101, 102.

Run:  python scripts/precompute_local_ls_v3.py --k 12 --workers 6
"""
# %% 0. Settings
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import mathrecon  # noqa: E402  (numpy / scipy / scikit-image only)

WIN, STRIDE = 8, 2
MASK_SIDE, MASK_SEED = 1024, 2024  # as app/srnet.py
_FULL = None


def mask_patch(h, w, seed):
    """numpy copy of app.srnet.mask_patch (same seeds, same window, divided by its max)."""
    global _FULL
    if _FULL is None:
        _FULL = np.random.default_rng(MASK_SEED).random((MASK_SIDE, MASK_SIDE, 12), dtype=np.float32)
    rng = np.random.default_rng(seed)
    top = int(rng.integers(0, MASK_SIDE - h + 1))
    left = int(rng.integers(0, MASK_SIDE - w + 1))
    m = _FULL[top:top + h, left:left + w].copy()
    return m / m.max()


def ls_and_q(Y, Phi):
    V, q = mathrecon.local_ls(Y, Phi, win=WIN, stride=STRIDE)
    s = np.maximum(V, 1e-4 * np.abs(V).max(axis=2, keepdims=True) + 1e-300)
    s = s / s.sum(2, keepdims=True)
    return np.log(s).transpose(2, 0, 1), q


def job(args):
    f, seeds, C = args
    with h5py.File(f, "r") as h:
        X = h["gt_cube"][()].astype(np.float64)
    for seed in seeds:
        out = C / f"{f.stem}_m{seed}.npy"
        if out.exists() and (C / f"{f.stem}_m{seed}_q.npy").exists():
            continue
        Phi = mask_patch(512, 512, seed).astype(np.float64)
        L, q = ls_and_q((X * Phi).sum(2), Phi)
        assert np.isfinite(L).all() and L.min() > -15
        np.save(out, L.astype(np.float16))
        np.save(C / f"{f.stem}_m{seed}_q.npy", q.astype(np.float32))
    return f.stem


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="night25_v3")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from app import srnet  # check the numpy copy once, in the main process only
    for s in (100, 1000):
        assert np.array_equal(mask_patch(512, 512, s), srnet.mask_patch(512, 512, s)), "mask copy differs"
    D = ROOT / "data" / a.data
    C = D / "ls_cache_v3"
    C.mkdir(exist_ok=True)
    jobs = [(f, list(range(1000, 1000 + a.k)), C) for f in sorted((D / "train").glob("*.h5"))]
    jobs += [(f, [100], C) for f in sorted((D / "val").glob("*.h5"))]
    jobs += [(f, [100, 101, 102], C) for f in sorted((D / "test").glob("*.h5"))]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for name in pool.imap_unordered(job, jobs):
            print(f"{name}  {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)
