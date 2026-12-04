"""Figure: the ghost camera on the fixed demo scene, reconstructed with app/mathrecon.py (no training).

Input: data/demo_ghost_camera/mathrecon_seed100.npz from scripts/eval_mathrecon.py.
Output: data/demo_ghost_camera/mathrecon_result.png

Run:  python scripts/demo_mathrecon_figure.py
"""
# %% 0. Settings
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import mathrecon  # noqa: E402

D = ROOT / "data" / "demo_ghost_camera"
with h5py.File(D / "ghost_camera_scene.h5", "r") as h:
    X = h["gt_cube"][()].astype(np.float64)
    lab = h["labels"][()]
z = np.load(D / "mathrecon_seed100.npz")
Xh, reliable, Ysnap = z["X"].astype(np.float64), z["reliable"], z["Y"]
ind = mathrecon.indices(Xh, reliable)
hot, is_flame = ind["hot"], ind["is_flame"]
is_hot = hot & ~is_flame
det = ind["is_ghostfire"]


def stretch(img):
    v = img[img > 0]
    p2, p98 = np.percentile(v, (2, 98))
    return np.clip((img - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8)


def med(a, m):
    return int(round(float(np.median(a[m]))))


c1 = ndimage.binary_erosion(lab == 1, iterations=2)
c2 = ndimage.binary_erosion(lab == 2, iterations=2)
T1, T2 = med(ind["T_colour"], c1), med(ind["T_colour"], c2)
chim = (lab == 8) & hot
Tch = med(ind["T_colour"], chim) if chim.any() else None

# %% 1. Figure
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
G = stretch(X.sum(2))
fig, ax = plt.subplots(2, 3, figsize=(16, 11.2))


def base(a, img, title, dim=1.0):
    a.imshow(img * dim, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    a.set_title(title, fontsize=13)
    a.set_xticks([]); a.set_yticks([])


def top_center(mask):
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.min()


def tag(a, x, y, text, color):
    a.text(x, y, text, color=color, fontsize=11, ha="center", va="bottom", weight="bold",
           bbox=dict(fc="black", ec=color, alpha=0.75, pad=2))


base(ax[0, 0], stretch(Ysnap), "相机拍到的一张压缩图（鬼影图）")
base(ax[0, 1], G, "普通热像仪（宽波段）")
x1, y1 = top_center(lab == 1); x2, y2 = top_center(lab == 2)
tag(ax[0, 1], x1, y1 - 6, "热点 ?", "#ffffff"); tag(ax[0, 1], x2, y2 - 6, "热点 ?", "#ffffff")
xg, yg = top_center(lab == 3)
ax[0, 1].text(xg, yg + 40, "（这里有鬼火，看不见）", color="#bbbbbb", fontsize=10, ha="center")

base(ax[0, 2], G, "压缩图 → 纯数学还原 12 个波段 → 认出的", dim=0.75)
ov = np.zeros(G.shape + (4,))
ov[is_flame] = (1, .15, .15, .95); ov[is_hot] = (.2, .6, 1, .95); ov[det] = (.2, 1, .3, .75)
ax[0, 2].imshow(ov, interpolation="nearest")
tag(ax[0, 2], x1, y1 - 6, f"明火 {T1} K", "#ff4040")
tag(ax[0, 2], x2, y2 - 6, f"炭火 {T2} K", "#40a0ff")
xd, yd = top_center(det)
tag(ax[0, 2], xd, yd - 6, "鬼火（沼气）", "#40ff60")
if Tch:
    hx, hy = top_center(chim)
    tag(ax[0, 2], hx, hy - 6, f"烟囱 {Tch} K，不是火", "#40a0ff")

for a, val, mask, lo, hi, cmap, title, unit in (
        (ax[1, 0], ind["flame"], hot, -0.1, 0.3, "coolwarm", "明火指数：4.18 µm 鼓起多少（还原后）", "ln 比值"),
        (ax[1, 1], ind["T_colour"], hot, 400, 1400, "inferno", "颜色温度：3.90 / 4.97 µm（还原后）", "K"),
        (ax[1, 2], np.clip(ind["ghost"], 0, None), ~hot & reliable, 0, 10, "viridis",
         "鬼火指数：只有 3.28、3.44 µm 变亮（还原后）", "倍（背景起伏）")):
    base(a, G, title, dim=0.45)
    im = a.imshow(np.ma.masked_where(~mask, val), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    plt.colorbar(im, ax=a, fraction=0.046, pad=0.02).set_label(unit)
fig.text(0.5, 0.01, "还原不用训练集：PnP-GAP（TV）管热的地方，局部加权最小二乘管其余地方。"
         "鬼火只在还原可信的像素上判。没加噪声。", ha="center", fontsize=10, color="#555555")
plt.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(D / "mathrecon_result.png", dpi=75)
print("saved", D / "mathrecon_result.png")
