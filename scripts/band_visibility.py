"""Which targets stand out in which band, measured on the 0-255 grey images.

Grey image: the author's stretch (per band, 2%-98% of pixels > 0 -> 0-255), as in
scripts/save_band_pngs.py. For each target instance (connected pixels of one label):
  dG  = mean grey of the target - mean grey of a background ring 2-5 px around it
  CNR = |dG| / std(grey of the ring)
An instance counts as "obvious" in a band when |dG| >= 25 grey levels and CNR >= 2.
Output: data/haunted/band_visibility.json

Run:  python scripts/band_visibility.py
"""
# %% 0. Settings
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.haunted import LABELS  # noqa: E402

DATA = ROOT / "data" / "haunted"
DG_MIN, CNR_MIN = 25.0, 2.0


def stretch_cube(X):
    """Author's 2%-98% stretch, band by band, to float grey 0-255 (same arithmetic)."""
    G = np.zeros(X.shape, np.float32)
    for i in range(X.shape[2]):
        b = X[:, :, i]
        v = b[b > 0]
        if v.size:
            p2, p98 = np.percentile(v, (2, 98))
            if p98 > p2:
                G[:, :, i] = np.clip((b - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)
    return G


# %% 1. Measure every target instance in the training scenes
rows = {name: [] for name in LABELS[1:]}
files = sorted((DATA / "train").glob("scene_*.h5"))
for f in files:
    with h5py.File(f, "r") as h:
        X = h["gt_cube"][()]
        lab = h["labels"][()]
    G = stretch_cube(X)
    bg = lab == 0
    for k, name in enumerate(LABELS[1:], start=1):
        comp, n = ndimage.label(lab == k)
        for j, sl in enumerate(ndimage.find_objects(comp), start=1):
            sl = tuple(slice(max(s.start - 6, 0), s.stop + 6) for s in sl)
            m = comp[sl] == j
            ring = ndimage.binary_dilation(m, iterations=5) & ~ndimage.binary_dilation(m, iterations=1)
            ring &= bg[sl]
            if ring.sum() < 8:
                continue
            g = G[sl]
            t, r = g[m].mean(0), g[ring]
            dG = t - r.mean(0)
            cnr = np.abs(dG) / np.maximum(r.std(0), 1.0)
            rows[name].append((dG, cnr))

# %% 2. Summarise: share of instances obvious per band, and median dG (+ brighter, - darker)
summary = {}
print(f"{len(files)} scenes; obvious = |dG| >= {DG_MIN} grey levels and CNR >= {CNR_MIN}")
print("target       n    " + "  ".join(f"B{b + 1:02d}" for b in range(12)))
for name, r in rows.items():
    if not r:
        continue
    dG = np.array([x[0] for x in r]); cnr = np.array([x[1] for x in r])
    ok = (np.abs(dG) >= DG_MIN) & (cnr >= CNR_MIN)
    share = ok.mean(0)
    med = np.median(dG, 0)
    summary[name] = {"n": len(r), "obvious_share": share.round(3).tolist(),
                     "median_dG": med.round(1).tolist()}
    print(f"{name:10s} {len(r):5d}  " + "  ".join(f"{s * 100:3.0f}" for s in share))
    print(f"{'  median dG':16s} " + "  ".join(f"{m:+4.0f}"[-4:] for m in med))
(DATA / "band_visibility.json").write_text(json.dumps(summary, indent=1))
print("saved", DATA / "band_visibility.json")
