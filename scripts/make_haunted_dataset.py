"""Write the haunted 12-band dataset and check it against MASTER band statistics.

Each scene is 512 x 512 contiguous pixels (no skip-sampling), radiance W m^-2 sr^-1 um^-1.
Per scene, one HDF5 file:
  gt_cube   (512, 512, 12) float32     same name and layout as the MASTER chunks
  wavelengths (12,)        float32
  labels    (512, 512) uint8           0 background 1 fire 2 pumpkin 3 ghost 4 tombstone
                                       5 house 6 window 7 bat
  fire_rule (512, 512) uint8           T(4.06) > 360 K and T(4.06) - T(5.12) > 15 K
  landcover (512, 512) uint8           MASTER spectral class of the background
  attrs: seed, objects (JSON)

Run:  python scripts/make_haunted_dataset.py --train 160 --val 20 --test 20
"""
# %% 0. Settings
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import haunted  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", type=int, default=160)
ap.add_argument("--val", type=int, default=20)
ap.add_argument("--test", type=int, default=20)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default=str(ROOT / "data" / "haunted"))
ap.add_argument("--previews", type=int, default=12)
a = ap.parse_args()
OUT = Path(a.out)
splits = {"train": a.train, "val": a.val, "test": a.test}
WL = haunted.wavelengths().astype(np.float32)

# %% 1. Generate and write
s1 = np.zeros(12); s2 = np.zeros(12); n_px = 0          # all pixels
b1 = np.zeros(12); b2 = np.zeros(12); n_bg = 0          # background pixels only
label_px = np.zeros(len(haunted.LABELS), np.int64)
per_scene, index = [], []
t0 = time.time()
k = 0
for split, count in splits.items():
    (OUT / split).mkdir(parents=True, exist_ok=True)
    for i in range(count):
        seed = a.seed + k
        k += 1
        sc = haunted.make_scene(seed)
        fr = haunted.fire_rule(sc.X)
        f = OUT / split / f"scene_{seed}.h5"
        with h5py.File(f, "w") as h:
            h.create_dataset("gt_cube", data=sc.X, compression="gzip", compression_opts=4,
                             shuffle=True, chunks=(128, 128, 12))
            h.create_dataset("wavelengths", data=WL)
            h.create_dataset("labels", data=sc.labels, compression="gzip")
            h.create_dataset("fire_rule", data=fr.astype(np.uint8), compression="gzip")
            h.create_dataset("landcover", data=sc.landcover, compression="gzip")
            h.attrs["seed"] = seed
            h.attrs["objects"] = json.dumps(sc.objects)
        x = sc.X.reshape(-1, 12).astype(np.float64)
        s1 += x.sum(0); s2 += (x**2).sum(0); n_px += len(x)
        bg = x[sc.labels.ravel() == 0]
        b1 += bg.sum(0); b2 += (bg**2).sum(0); n_bg += len(bg)
        label_px += np.bincount(sc.labels.ravel(), minlength=len(haunted.LABELS))
        T4 = haunted.bt(sc.X[..., 5], 5)
        kinds = [o["type"] for o in sc.objects]
        per_scene.append({"fires": kinds.count("fire"), "fire_rule_px": int(fr.sum()),
                          "T4_max": float(np.nanmax(T4)), "max": float(sc.X.max())})
        index.append({"split": split, "file": f"{split}/{f.name}", "seed": seed,
                      **{t: kinds.count(t) for t in ("fire", "pumpkin", "ghost", "house",
                                                     "bat", "graveyard")},
                      "fire_rule_px": int(fr.sum())})
        if k % 20 == 0:
            print(f"{k} scenes  {time.time() - t0:.0f}s", flush=True)
print(f"wrote {k} scenes to {OUT} in {time.time() - t0:.0f}s")

# %% 2. Compare band levels with MASTER
st = haunted.stats()
m_all = s1 / n_px; sd_all = np.sqrt(s2 / n_px - m_all**2)
m_bg = b1 / n_bg; sd_bg = np.sqrt(b2 / n_bg - m_bg**2)
rows = []
print("\nband  wl    MASTER mean/std   haunted bg mean/std   haunted all mean/std")
for b in range(12):
    rows.append({"band": b, "wl_um": float(WL[b]),
                 "master_mean": st["band_mean"][b], "master_std": st["band_std"][b],
                 "bg_mean": float(m_bg[b]), "bg_std": float(sd_bg[b]),
                 "all_mean": float(m_all[b]), "all_std": float(sd_all[b])})
    print(f"{b:4d} {WL[b]:.3f}   {st['band_mean'][b]:6.3f} / {st['band_std'][b]:6.3f}"
          f"     {m_bg[b]:6.3f} / {sd_bg[b]:6.3f}       {m_all[b]:7.3f} / {sd_all[b]:7.3f}")
fires = np.array([p["fires"] for p in per_scene])
fr_px = np.array([p["fire_rule_px"] for p in per_scene])
T4m = np.array([p["T4_max"] for p in per_scene])
summary = {
    "scenes": k, "splits": splits, "seed0": a.seed, "side": haunted.SIDE,
    "band_compare": rows,
    "label_share": {n: float(c / label_px.sum()) for n, c in zip(haunted.LABELS, label_px)},
    "scenes_with_fire": int((fires > 0).sum()),
    "fire_rule_px_per_fire_scene": float(fr_px[fires > 0].mean()) if (fires > 0).any() else 0,
    "T4_max_K_in_fire_scenes": [float(T4m[fires > 0].min()), float(T4m[fires > 0].max())]
    if (fires > 0).any() else None,
    "real_fire": {"pixels": st["fire"]["n_pixels"], "T4_max_K": st["fire"]["T4_max_K"]},
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
(OUT / "index.json").write_text(json.dumps(index, indent=1))
print("\nlabel share:", {n: round(v, 4) for n, v in summary["label_share"].items()})
print(f"scenes with fire {summary['scenes_with_fire']}/{k}; fire-rule pixels per fire scene "
      f"{summary['fire_rule_px_per_fire_scene']:.1f}; T4 max {summary['T4_max_K_in_fire_scenes']}"
      f" (real fire: {st['fire']['n_pixels']} px, {st['fire']['T4_max_K']:.0f} K)")

# %% 3. Previews: false colour (5.12 / 4.52 / 3.74 um) and 4.06 um brightness temperature
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.render import false_colour  # noqa: E402

files = sorted((OUT / "train").glob("scene_*.h5"))[: a.previews]
cols = 4
rws = int(np.ceil(len(files) / cols))
fig, ax = plt.subplots(2 * rws, cols, figsize=(4 * cols, 8 * rws))
ax = np.atleast_2d(ax)
for i, f in enumerate(files):
    with h5py.File(f, "r") as h:
        X = h["gt_cube"][()]
    r, c = 2 * (i // cols), i % cols
    ax[r, c].imshow(false_colour(X, (11, 7, 3)))
    ax[r, c].set_title(f"{f.stem}  false colour", fontsize=9)
    T4 = haunted.bt(X[..., 5], 5)
    im = ax[r + 1, c].imshow(T4, cmap="inferno", vmin=np.nanpercentile(T4, 1),
                             vmax=min(np.nanmax(T4), np.nanpercentile(T4, 99.5) + 40))
    ax[r + 1, c].set_title("BT 4.06 um (K)", fontsize=9)
    plt.colorbar(im, ax=ax[r + 1, c], fraction=0.045)
for x in ax.ravel():
    x.axis("off")
plt.tight_layout()
plt.savefig(OUT / "previews.png", dpi=90)
print("saved", OUT / "previews.png")
