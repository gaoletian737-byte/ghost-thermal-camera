"""宽波段 vs 12 个波段（0-255 拉伸），用固定演示场景，版式照用户 PPT 第 4 页 (a)(b)(c)。

改动说明（新文件；旧脚本、旧图都不动）
  * 场景：data/demo_ghost_camera/ghost_camera_scene.h5，只读，不改。开头和结尾各核一次 SHA256。
  * ① 明火  ② 炭火（逐像素配温度，宽波段和 ① 一样亮）  ③ 鬼火（沼气 CH4）
  * "③ 有 / 没有"要同一场景去掉沼气：在内存里调用 scripts/demo_ghost_camera_scene.py 的 build(False)，
    不写盘；先核对 build(True) 和文件里的立方体一致。
  * 拉伸 = 用户笔记本里的 save_bands_as_png：每个波段取 >0 像素的 2%-98%，拉到 0-255。
    整张图拉伸时火只占约 1% 像素，①② 都是 255，所以另给两块放大图，各自只在那一块上拉伸。
  * 放大图判定：①② 平均灰度差 >= 25 才算分得开；③ 有沼气和没沼气两张图（同一拉伸）灰度差 >= 25 才算看得出。
输出：data/demo_ghost_camera/broadband_vs_12bands.png，bands_zoom/（26 张 0-255 灰度图），broadband_vs_12bands.json

Run:  python scripts/demo_broadband_vs_12bands_scene.py
"""
# %% 0. Settings, and the fixed scene (read only)
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "demo_ghost_camera"
SCENE = D / "ghost_camera_scene.h5"
FILE_SHA = "48808A5F2170A5BC397BE91B05B101F78D4B1838B89D444F83F7AC725493B174"
CUBE_SHA16 = "0b26160002f655d3"
ZOOM = D / "bands_zoom"


def file_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


assert file_sha(SCENE) == FILE_SHA, "the demo scene file changed"
with h5py.File(SCENE, "r") as h:
    X = h["gt_cube"][()]
    lab = h["labels"][()]
assert hashlib.sha256(X.tobytes()).hexdigest()[:16] == CUBE_SHA16
X = X.astype(np.float64)

# %% 1. Same scene without the swamp gas, in memory only
src = (ROOT / "scripts" / "demo_ghost_camera_scene.py").read_text(encoding="utf-8")
head = src.split("X, lab, inst, objs, extra = build(True)")[0]  # constants + build(), writes nothing
ns = {"__name__": "scene_builder", "__file__": str(ROOT / "scripts" / "demo_ghost_camera_scene.py")}
exec(compile(head, "demo_ghost_camera_scene.py", "exec"), ns)
X1, lab1, _, _, extra = ns["build"](True)
same = bool(np.array_equal(X1, X.astype(np.float32)) and np.array_equal(lab1, lab))
assert np.allclose(X1, X, rtol=1e-6, atol=0) and np.array_equal(lab1, lab), "rebuild differs from the file"
X0 = ns["build"](False)[0].astype(np.float64)
K, WL = ns["K"], ns["WL"]
print("rebuild identical to file:", same)

core1 = ndimage.binary_erosion(lab == K["明火"], iterations=2)
core2 = ndimage.binary_erosion(lab == K["炭火"], iterations=2)
gcore = np.zeros(lab.shape, bool)
for _, sl, r in extra["wisps"]:
    gcore[sl] |= r > 0.5


# %% 2. The author's stretch, and the zoom checks
def lims(img):
    v = img[img > 0]
    return np.percentile(v, (2, 98))


def stretch(img, lm=None):
    p2, p98 = lims(img) if lm is None else lm
    return np.clip((img - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)


def panel(A, p):
    return A.sum(2) if p == 0 else A[..., p - 1]


def bbox(mask, pad):
    ys, xs = np.nonzero(mask)
    return (slice(max(ys.min() - pad, 0), min(ys.max() + pad + 1, 512)),
            slice(max(xs.min() - pad, 0), min(xs.max() + pad + 1, 512)))


CF = bbox((lab == K["明火"]) | (lab == K["炭火"]), 10)
CG = bbox(lab == K["鬼火"], 14)
NAMES = ["宽波段"] + [f"{i + 1:02d}  {WL[i]:.2f} µm" for i in range(12)]
fires, ghost, full_sat = [], [], []
ZOOM.mkdir(exist_ok=True)
for p in range(13):
    tag = "broadband" if p == 0 else f"Band_{p:02d}"
    Gf = stretch(panel(X, p)[CF])
    d12 = float(Gf[core1[CF]].mean()) - float(Gf[core2[CF]].mean())
    fires.append(round(d12, 1))
    Image.fromarray(Gf).save(ZOOM / f"fires_{tag}.png")
    lm = lims(panel(X, p)[CG])
    Gg, Gg0 = stretch(panel(X, p)[CG], lm), stretch(panel(X0, p)[CG], lm)
    ghost.append(round(float((Gg.astype(float) - Gg0)[gcore[CG]].mean()), 1))
    Image.fromarray(Gg).save(ZOOM / f"ghostfire_{tag}.png")
    Gfull = stretch(panel(X, p))
    full_sat.append(round(float((Gfull[core1 | core2] == 255).mean()), 3))
s1, s2 = X[core1].mean(0), X[core2].mean(0)
ratio3 = (X[gcore] / X0[gcore]).mean(0)
nums = {"①/② 宽波段": round(float(s1.sum() / s2.sum()), 4),
        "①/② 各波段": np.round(s1 / s2, 3).tolist(),
        "③ 宽波段变化 %": round(float((BB := X.sum(2))[gcore].mean() / X0.sum(2)[gcore].mean() - 1) * 100, 3),
        "③/背景 各波段": np.round(ratio3, 4).tolist(),
        "放大①② 灰度差（①-②），宽波段+12 波段": fires,
        "放大③ 灰度变化（有-没有沼气），宽波段+12 波段": ghost,
        "整张图拉伸 ①② 像素为 255 的比例": full_sat,
        "火像素占整张图": round(float(((lab == K["明火"]) | (lab == K["炭火"])).mean()), 4)}
print(json.dumps(nums, ensure_ascii=False))
(D / "broadband_vs_12bands.json").write_text(json.dumps(nums, ensure_ascii=False, indent=1), encoding="utf-8")


def fire_verdict(d):
    return ("①亮", "#d62728") if d >= 25 else (("②亮", "#1f6fd1") if d <= -25 else ("分不开", "#777777"))


def ghost_verdict(d):
    return ("看得出", "#1a9e1a") if d >= 25 else ("看不出", "#777777")


# %% 3. One figure
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig = plt.figure(figsize=(18, 23))
sf = fig.subfigures(4, 1, height_ratios=[1.15, 0.95, 0.6, 0.85], hspace=0.03)


def show(ax, img, title, color="black", size=10):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(title, fontsize=size, color=color)
    ax.set_xticks([]); ax.set_yticks([])


def top_center(mask):
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.min()


# (a) and (c)
ax = sf[0].subplots(1, 3, gridspec_kw={"width_ratios": [1.4, 1, 1], "wspace": 0.28})
show(ax[0], stretch(BB), "(a) 宽波段（12 个波段相加），0-255 拉伸", size=13)
for txt, m, dy in (("①", lab == K["明火"], -14), ("②", lab == K["炭火"], -14), ("③", gcore, -10)):
    x, y = top_center(m)
    ax[0].text(x, y + dy, txt, color="#ffd400", fontsize=20, ha="center", va="bottom", weight="bold")
ax[0].text(256, 506, f"①② 一样亮（{nums['①/② 宽波段']:.3f}）；③ 只变 {nums['③ 宽波段变化 %']:+.2f}%",
           color="white", fontsize=11, ha="center", va="bottom", bbox=dict(fc="black", alpha=0.6, ec="none"))
ax[1].plot(WL, s1, "o-", color="#d62728", label="① 明火")
ax[1].plot(WL, s2, "s-", color="#1f6fd1", label="② 炭火")
ax[1].axvspan(4.12, 4.24, color="#d62728", alpha=0.12)
ax[1].text(4.18, ax[1].get_ylim()[1], "热 CO2", color="#d62728", ha="center", va="top", fontsize=10)
ax[1].set_xlabel("波长 (µm)"); ax[1].set_ylabel("辐亮度 W/(m²·sr·µm)")
ax[1].set_title("(c) ① ②：积分相同，包络不同", fontsize=13)
ax[1].legend(); ax[1].grid(alpha=0.3)
ax[2].axhline(1, color="gray", lw=0.8)
ax[2].plot(WL, ratio3, "o-", color="#1a9e1a", label="③ 鬼火 / 背景")
ax[2].axvspan(3.2, 3.5, color="#1a9e1a", alpha=0.12)
ax[2].text(3.35, ax[2].get_ylim()[1], "CH4", color="#1a9e1a", ha="center", va="top", fontsize=10)
ax[2].set_xlabel("波长 (µm)"); ax[2].set_ylabel("亮度比")
ax[2].set_title("(c) ③：只有 3.28、3.44 µm 变亮", fontsize=13)
ax[2].legend(loc="center right"); ax[2].grid(alpha=0.3)

# (b) the 12 bands, whole scene
ax = sf[1].subplots(2, 6, gridspec_kw={"wspace": 0.05, "hspace": 0.18})
for i in range(12):
    show(ax.flat[i], stretch(X[..., i]), NAMES[i + 1])
sf[1].suptitle("(b) 12 个波段，整张图 0-255 拉伸（火只占 "
               f"{nums['火像素占整张图'] * 100:.1f}% 像素，①② 在 12 个波段里都是 255）", fontsize=13)

# zooms
for sub, crop, vals, verdict, title in (
        (sf[2], CF, fires, fire_verdict, "放大 ① ②：只在这一块上做 2%-98% 拉伸（灰度差 ≥25 才算分得开）"),
        (sf[3], CG, ghost, ghost_verdict, "放大 ③：只在这一块上做 2%-98% 拉伸（有沼气比没沼气亮 ≥25 才算看得出）")):
    ax = sub.subplots(2, 7, gridspec_kw={"wspace": 0.05, "hspace": 0.6 if crop is CF else 0.35,
                                         "top": 0.78 if crop is CF else 0.86, "bottom": 0.02})
    for p in range(13):
        img = stretch(panel(X, p)[crop])
        v, c = verdict(vals[p])
        show(ax.flat[p], img, f"{NAMES[p]}\n{v}（{vals[p]:+.0f}）", color=c, size=9)
    ax.flat[13].axis("off")
    if crop is CF:
        x1 = top_center(core1[CF])[0]; x2 = top_center(core2[CF])[0]
        ax.flat[0].text(x1, 2, "①", color="#ffd400", fontsize=12, ha="center", va="top", weight="bold")
        ax.flat[0].text(x2, 2, "②", color="#ffd400", fontsize=12, ha="center", va="top", weight="bold")
    else:
        xg, yg = top_center(gcore[CG])
        ax.flat[0].text(xg, yg, "③", color="#ffd400", fontsize=12, ha="center", va="bottom", weight="bold")
    sub.suptitle(title, fontsize=13)
fig.savefig(D / "broadband_vs_12bands.png", dpi=72, bbox_inches="tight")
print("saved", D / "broadband_vs_12bands.png")

# %% 4. The scene file is untouched
assert file_sha(SCENE) == FILE_SHA, "the demo scene file changed"
print("scene sha256 unchanged")
