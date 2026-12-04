"""Figure: the fixed demo scene, one snapshot -> SRNet v5 (trained on the 20 night scenes) -> what it finds.

Change note (v2, new file; scripts/demo_srnet_night_figure.py and its figure are not touched)
  * Every label, title and footnote is in English (the hackathon asks for English materials).
  * Output goes to a new file: data/demo_ghost_camera/srnet_night_result_en.png
  * Everything else (scene, mask, model, indices, layout, font) is the same as v1.

Same layout as scripts/demo_mathrecon_figure.py. Mask: srnet.mask_patch(512, 512, 100), noise-free.
Ghost-fire score on reliable pixels (local least-squares misfit < 5 x median, away from hot pixels).

Run:  python scripts/demo_srnet_night_figure_v2.py --ckpt models/srnet_night12_v5_bestpass.pth
"""
# %% 0. Settings
import argparse
import hashlib
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import mathrecon, night_check as NC, srnet  # noqa: E402
from app import srnet_night_v5 as SN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="models/srnet_night12_v5_bestpass.pth")
ap.add_argument("--seed", type=int, default=100)
a = ap.parse_args()
D = ROOT / "data" / "demo_ghost_camera"
SCENE = D / "ghost_camera_scene.h5"
OUT = D / "srnet_night_result_en.png"
FILE_SHA = "48808A5F2170A5BC397BE91B05B101F78D4B1838B89D444F83F7AC725493B174"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest().upper() == FILE_SHA, "the demo scene changed"
with h5py.File(SCENE, "r") as h:
    X = h["gt_cube"][()].astype(np.float64)
    lab = h["labels"][()]

# %% 1. Reconstruct from the snapshot only
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, mu, sd = SN.load(ROOT / a.ckpt, device=dev)
Phi = srnet.mask_patch(512, 512, a.seed)
Ysnap = (X * Phi).sum(2)
t0 = time.time()
ls, q = SN.ls_and_q(Ysnap, Phi)
t_ls = time.time() - t0
t0 = time.time()
Xh = SN.reconstruct(Ysnap, Phi, model, mu, sd, ln_s_ls=ls, q=q)
t_net = time.time() - t0
ind = mathrecon.indices(Xh, NC.reliable_mask(q, NC.analyse(Xh)["hot"]))
hot, is_flame, det = ind["hot"], ind["is_flame"], ind["is_ghostfire"]
is_hot = hot & ~is_flame
print(f"least squares {t_ls:.1f} s, SRNet {t_net:.2f} s ({dev})")


def stretch(img):
    v = img[img > 0]
    p2, p98 = np.percentile(v, (2, 98))
    return np.clip((img - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8)


def med(arr, m):
    return int(round(float(np.median(arr[m]))))


c1 = ndimage.binary_erosion(lab == 1, iterations=2)
c2 = ndimage.binary_erosion(lab == 2, iterations=2)
T1, T2 = med(ind["T_colour"], c1), med(ind["T_colour"], c2)
chim = (lab == 8) & hot
Tch = med(ind["T_colour"], chim) if chim.any() else None
print(f"flame {T1} K, embers {T2} K, chimney {Tch} K, ghost-fire pixels {int(det.sum())}")

# %% 2. Figure
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
G = stretch(X.sum(2))
fig, ax = plt.subplots(2, 3, figsize=(16, 11.2))


def base(axx, img, title, dim=1.0):
    axx.imshow(img * dim, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axx.set_title(title, fontsize=13)
    axx.set_xticks([]); axx.set_yticks([])


def top_center(mask):
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.min()


def tag(axx, x, y, text, color):
    axx.text(x, y, text, color=color, fontsize=11, ha="center", va="bottom", weight="bold",
             bbox=dict(fc="black", ec=color, alpha=0.75, pad=2))


base(ax[0, 0], stretch(Ysnap), "What the camera records: one coded snapshot")
base(ax[0, 1], G, "Ordinary thermal camera (broadband)")
x1, y1 = top_center(lab == 1); x2, y2 = top_center(lab == 2)
tag(ax[0, 1], x1, y1 - 6, "hot spot?", "#ffffff"); tag(ax[0, 1], x2, y2 - 6, "hot spot?", "#ffffff")
xg, yg = top_center(lab == 3)
ax[0, 1].text(xg, yg + 40, "(a ghost fire is here, invisible)", color="#bbbbbb", fontsize=10, ha="center")
base(ax[0, 2], G, "Snapshot → SRNet decodes 12 bands → what it finds", dim=0.75)
ov = np.zeros(G.shape + (4,))
ov[is_flame] = (1, .15, .15, .95); ov[is_hot] = (.2, .6, 1, .95); ov[det] = (.2, 1, .3, .75)
ax[0, 2].imshow(ov, interpolation="nearest")
tag(ax[0, 2], x1, y1 - 6, f"flame\n{T1} K", "#ff4040")
tag(ax[0, 2], x2, y2 - 6, f"embers\n{T2} K", "#40a0ff")
if det.any():
    xd, yd = top_center(det)
    tag(ax[0, 2], xd, yd - 6, "ghost fire (CH4)", "#40ff60")
if Tch:
    hx, hy = top_center(chim)
    tag(ax[0, 2], hx, hy - 6, f"chimney {Tch} K, not a fire", "#40a0ff")
for axx, val, mask, lo, hi, cmap, title, unit in (
        (ax[1, 0], ind["flame"], hot, -0.1, 0.3, "coolwarm", "Flame index: the 4.18 µm bump (decoded)", "ln ratio"),
        (ax[1, 1], ind["T_colour"], hot, 400, 1400, "inferno", "Colour temperature: 3.90 / 4.97 µm (decoded)", "K"),
        (ax[1, 2], np.clip(ind["ghost"], 0, None), ind["ghost"] != 0, 0, 10, "viridis",
         "Ghost-fire score: only 3.28 and 3.44 µm brighten (decoded)", "× background fluctuation")):
    base(axx, G, title, dim=0.45)
    im = axx.imshow(np.ma.masked_where(~mask, val), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    plt.colorbar(im, ax=axx, fraction=0.046, pad=0.02).set_label(unit)
fig.text(0.5, 0.01, "SRNet was trained on 20 similar night scenes (not on this one) and only corrects pixels the "
         "local least-squares fit explains poorly. Ghost fire is judged on reliable pixels only. No noise added.",
         ha="center", fontsize=10, color="#555555")
plt.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT, dpi=75)
print("saved", OUT)
assert hashlib.sha256(SCENE.read_bytes()).hexdigest().upper() == FILE_SHA, "the demo scene changed"
print("scene sha256 unchanged")
