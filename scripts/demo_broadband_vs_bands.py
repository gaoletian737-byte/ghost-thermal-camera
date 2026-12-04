"""演示图：同一个万圣节夜景，宽波段长什么样，12 个波段各长什么样（0-255 拉伸）。

参考：用户 PPT 第 4 页「宽波段成像的瓶颈与光谱成像需求」的两版（CO2 版、CH4 版）。
  ① 真目标  明火：炭堆上盖着一层火焰（碳烟 + 热 CO2 / H2O）
  ② 诱饵    闷烧炭堆：灰体，没有明火；逐像素配温度，让宽波段和 ① 一样亮
  ③ 气体    鬼火：墓地上飘的沼气（CH4），只在 3.28、3.44 um 有吸收和发射
宽波段 = 12 个波段相加。拉伸 = 用户笔记本里的 save_bands_as_png（每个波段取 >0 像素的 2%-98%）。
假设值（不是测的）：天空发射率、空气吸收律、火焰发射率、CH4 吸收 A1=0.25 A2=0.12、所有温度。
没算：火光照到地面的反射光、鬼火本身的冷火光。
输出：data/demo_broadband/（总图、13 张 0-255 灰度图、数据立方体 h5、数字 json）

Run:  python scripts/demo_broadband_vs_bands.py
"""
# %% 0. Settings
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.haunted import _down, _fft_gauss, _tomb, planck, wavelengths  # noqa: E402

OUT = ROOT / "data" / "demo_broadband"
N = 512
SS = 4             # supersampling for edges
IFOV = 2.0e-3      # rad per pixel
H_CAM = 0.8        # camera height, m
H0 = 200           # horizon row
T_AIR = 284.0
T_ATM = T_AIR - 6.0
T_GAS = T_AIR      # swamp gas at air temperature
WL = wavelengths()
EPS_SKY_Z = np.array([0.30, 0.22, 0.14, 0.10, 0.10, 0.14, 0.60, 0.45, 0.28, 0.28, 0.32, 0.45])
D_EQ = np.array([2000.0] * 6 + [8000.0, 8000.0] + [2000.0] * 4)
A_CH4 = np.zeros(12); A_CH4[0], A_CH4[1] = 0.25, 0.12
GAS_FLAME = {6: 0.25, 7: 0.14, 11: 0.04}  # hot CO2 / H2O in the flame, bands 7, 8, 12
rng = np.random.default_rng(31)


# %% 1. Physics helpers
def tau(d):
    d = np.asarray(d, dtype=np.float64)[..., None]
    return 1.0 - np.clip(EPS_SKY_Z * np.sqrt(np.clip(d, 0, None) / D_EQ), 0, 0.98)


def sky_eps(elev):
    m = 1.0 / np.sin(np.clip(np.asarray(elev, dtype=np.float64), 0.02, np.pi / 2))[..., None]
    return 1.0 - (1.0 - EPS_SKY_Z) ** m


B_AIR = planck(T_AIR)
L_DOWN = sky_eps(0.6) * planck(T_ATM)
L_ENV = 0.5 * L_DOWN + 0.5 * planck(T_AIR - 2)


def cam(Ls, d):
    t = tau(d)
    return t * Ls + (1 - t) * B_AIR


def noise(shape, sigma):
    z = _fft_gauss(rng.normal(size=shape), sigma)
    return (z - z.mean()) / (z.std() + 1e-9)


def window(cy, cx, R):
    y0, y1 = max(int(cy - R), 0), min(int(cy + R) + 2, N)
    x0, x1 = max(int(cx - R), 0), min(int(cx + R) + 2, N)
    ys = y0 + (np.arange((y1 - y0) * SS) + 0.5) / SS
    xs = x0 + (np.arange((x1 - x0) * SS) + 0.5) / SS
    PY, PX = np.meshgrid(ys, xs, indexing="ij")
    return (slice(y0, y1), slice(x0, x1)), (y1 - y0, x1 - x0), PX - cx, PY - cy


def base_row(d):
    return H0 + np.arctan(H_CAM / d) / IFOV


# %% 2. Background: night sky and ground
rows = np.arange(N) + 0.5
X = np.zeros((N, N, 12))
lab = np.zeros((N, N), np.uint8)  # 0 背景 1 明火 2 闷烧炭堆 3 鬼火 4 墓碑
X[:H0] = (sky_eps((H0 - rows[:H0]) * IFOV) * planck(T_ATM))[:, None, :]

D = np.repeat(np.minimum(H_CAM / np.tan((rows[H0:] - H0) * IFOV), 3000.0)[:, None], N, 1)
Xm = (np.arange(N) + 0.5 - N / 2)[None, :] * IFOV * D


def ground_fields(k):
    """Texture on the ground plane (metres): patches shrink toward the horizon."""
    out = np.zeros((k,) + D.shape)
    for i in range(k):
        lam = np.exp(rng.uniform(np.log(0.3), np.log(30.0), 48))
        ang = rng.uniform(0, np.pi, 48)
        ph = rng.uniform(0, 2 * np.pi, 48)
        amp = lam ** 0.6
        for j in range(48):
            px = np.maximum(IFOV * D, D**2 * IFOV / H_CAM * abs(np.sin(ang[j])))
            fade = np.clip(lam[j] / (2.5 * px) - 1, 0, 1)
            out[i] += amp[j] * fade * np.cos(
                2 * np.pi / lam[j] * (np.cos(ang[j]) * Xm + np.sin(ang[j]) * D) + ph[j])
        out[i] /= np.sqrt(0.5 * (amp**2).sum())
    return out


z = ground_fields(2)
soil = z[0] > 0.9
Tg = np.where(soil, T_AIR - 1.0, T_AIR - 3.5) + 0.6 * z[1]
Eg = np.where(soil, 0.94, 0.97)
X[H0:] = cam(Eg[..., None] * planck(Tg) + (1 - Eg[..., None]) * L_DOWN, D)


def opaque(sl, a, T, eps, d, label):
    Ls = eps * planck(T) + (1 - eps) * L_ENV
    X[sl] += a[..., None] * (cam(Ls, d) - X[sl])
    lab[sl][a > 0.5] = label


# %% 3. Graves (far to near)
for d, c, w, h, cross in [(9.0, 32, 0.5, 0.75, False), (8.0, 150, 0.45, 0.7, True),
                          (7.5, 215, 0.4, 0.65, False), (7.0, 82, 0.5, 0.8, False)]:
    s = IFOV * d
    wp, hp = w / s, h / s
    sl, hw, u, v = window(base_row(d) - hp / 2, c, 0.75 * max(wp, hp) + 1)
    opaque(sl, _down(_tomb(u, v, wp, hp, cross)["tomb"], hw), T_AIR + rng.uniform(1, 3), 0.91, d, 4)

# %% 4. ① 明火 and ② 闷烧炭堆: same heap shape, same broadband in every pixel
D_HEAP, W_HEAP, H_HEAP = 5.0, 0.7, 0.3
s = IFOV * D_HEAP
Wp, Hp, rb = W_HEAP / s, H_HEAP / s, base_row(D_HEAP)
heap = {}
for name, cx in (("flame", 290.0), ("smolder", 420.0)):
    sl, hw, u, v = window(rb - Hp / 2, cx, max(Wp / 2, Hp / 2) + 2)
    uu = 2 * u / Wp
    top = Hp * np.sqrt(np.clip(1 - uu**2, 0, 1)) * (1 + 0.1 * np.cos(3 * np.pi * uu))
    heap[name] = (sl, hw, _down((np.abs(uu) < 1) & (v < Hp / 2) & (v > Hp / 2 - top), hw))
assert heap["flame"][1] == heap["smolder"][1]

# ① coal bed (glowing coal + ash) under a flame layer of soot + hot gas
sl1, hw, a1 = heap["flame"]
f = np.clip(0.4 + 0.08 * noise(hw, 1.5), 0, 1)[..., None]
L_bed = 0.9 * (f * planck(850.0) + (1 - f) * planck(480.0)) + 0.1 * L_ENV
soot = 1 - np.exp(4.0 * np.log(1 - 0.35) / WL)  # eps 0.35 at 4 um, falls with wavelength
gas = np.zeros(12)
for k, g in GAS_FLAME.items():
    gas[k] = g
eps_f = 1 - (1 - soot) * (1 - gas)
rho = np.clip(0.8 + 0.06 * noise(hw, 1.2), 0.3, 1.0)[..., None]
e = 1 - (1 - eps_f) ** rho
T_f = 1150.0 + 10 * noise(hw, 1.5)
L1 = cam((1 - e) * L_bed + e * planck(T_f), D_HEAP)
X[sl1] += a1[..., None] * (L1 - X[sl1])
lab[sl1][a1 > 0.5] = 1

# ② graybody (eps 0.9): solve each pixel's temperature so its broadband equals ①'s
target = L1.sum(-1)
lo, hi = np.full(hw, 300.0), np.full(hw, 2000.0)
for _ in range(50):
    mid = (lo + hi) / 2
    bb = cam(0.9 * planck(mid) + 0.1 * L_ENV, D_HEAP).sum(-1)
    lo, hi = np.where(bb < target, mid, lo), np.where(bb < target, hi, mid)
T2 = (lo + hi) / 2
L2 = cam(0.9 * planck(T2) + 0.1 * L_ENV, D_HEAP)
sl2, _, a2 = heap["smolder"]
X[sl2] += a2[..., None] * (L2 - X[sl2])
lab[sl2][a2 > 0.5] = 2

# %% 5. ③ 鬼火: swamp gas drifting over the graves (semi-transparent, bands 1-2 only)
X_nogas = X.copy()
rho_map = np.zeros((N, N))
for d, c, y_m, wm, hm in [(7.0, 88, 1.05, 0.55, 0.95), (8.0, 158, 0.85, 0.45, 0.75),
                          (7.5, 222, 1.2, 0.4, 0.8)]:
    s = IFOV * d
    cy = H0 + (H_CAM - y_m) / s
    sx, sy = wm / 2 / s, hm / 2 / s
    sl, hw, _, _ = window(cy, c, 1.6 * max(sx, sy))
    yy, xx = np.mgrid[sl[0], sl[1]] + 0.5
    du, dv = xx - c, yy - cy
    du = du + 0.25 * sx * np.sin(dv / sy * 2.2 + rng.uniform(0, 6.3))  # wavy
    r = np.exp(-0.5 * ((du / (0.55 * sx)) ** 2 + (dv / (0.55 * sy)) ** 2))
    r *= np.clip(1 + 0.35 * noise(hw, 3.0), 0.3, 1.7)
    rho_map[sl] = np.maximum(rho_map[sl], np.clip(r / r.max(), 0, 1))
A = rho_map[..., None] * A_CH4
X = (1 - A) * X + A * planck(T_GAS)
lab[rho_map > 0.3] = 3
X = X.astype(np.float32)

# %% 6. The author's stretch (from save_bands_as_png, same arithmetic)
def stretch(band):
    v = band[band > 0]
    if v.size:
        p2, p98 = np.percentile(v, (2, 98))
        if p98 > p2:
            return np.clip((band - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)
    return np.zeros(band.shape, np.uint8)


BB = X.sum(2)
CROP = (slice(236, 300), slice(238, 472))   # ① and ② only
CROP3 = (slice(140, 236), slice(0, 262))    # ③ and the graves
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "bands").mkdir(exist_ok=True)
Image.fromarray(stretch(BB)).save(OUT / "bands" / "broadband.png")
for i in range(12):
    Image.fromarray(stretch(X[..., i])).save(OUT / "bands" / f"demo_Band_{i + 1:02d}.png")
with h5py.File(OUT / "demo_scene.h5", "w") as h:
    h.create_dataset("gt_cube", data=X, compression="gzip")
    h.create_dataset("wavelengths", data=WL.astype(np.float32))
    h.create_dataset("labels", data=lab, compression="gzip")
    h.attrs["labels"] = json.dumps(["背景", "明火", "闷烧炭堆", "鬼火", "墓碑"], ensure_ascii=False)

# %% 7. Numbers
core1 = (lab == 1) & (np.pad(a1, ((sl1[0].start, N - sl1[0].stop), (sl1[1].start, N - sl1[1].stop))) > 0.99)
core2 = (lab == 2) & (np.pad(a2, ((sl2[0].start, N - sl2[0].stop), (sl2[1].start, N - sl2[1].stop))) > 0.99)
m1, m2 = X[core1].mean(0), X[core2].mean(0)
gas_core = rho_map > 0.5
sky_behind = gas_core & (np.arange(N)[:, None] < H0)
gnd_behind = gas_core & ~sky_behind
ratio_sky = (X[sky_behind] / X_nogas[sky_behind]).mean(0)
ratio_gnd = (X[gnd_behind] / X_nogas[gnd_behind]).mean(0)
bb_gas = X.sum(2)[gas_core] / X_nogas.sum(2)[gas_core]
full_sat = [float((stretch(X[..., i])[core1 | core2] == 255).mean()) for i in range(12)]
nums = {
    "broadband_1_over_2": float(m1.sum() / m2.sum()),
    "band_1_over_2": (m1 / m2).round(3).tolist(),
    "smolder_T_K": [float(np.percentile(T2[a2 > 0.99], q)) for q in (5, 50, 95)],
    "ratio_3.90_over_4.97": [float(m1[4] / m1[10]), float(m2[4] / m2[10])],
    "ghostfire_broadband_change_pct": float((bb_gas.mean() - 1) * 100),
    "ghostfire_band1_change_pct_sky": float((ratio_sky[0] - 1) * 100),
    "ghostfire_band1_change_pct_ground": float((ratio_gnd[0] - 1) * 100),
    "full_stretch_share_of_heap_px_at_255": [round(x, 3) for x in full_sat],
    "heap_px_share_of_image": float((core1 | core2).mean()),
}
(OUT / "numbers.json").write_text(json.dumps(nums, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(nums, indent=1, ensure_ascii=False))

# %% 8. Figure: full scene (broadband + 12 bands), zoom on ①②, spectra
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig = plt.figure(figsize=(17, 17))
gs = fig.add_gridspec(8, 7, height_ratios=[1, 1, 1, 0.42, 0.42, 0.55, 0.55, 1.15],
                      hspace=0.38, wspace=0.08)


def show(ax, img, title, size=10):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(title, fontsize=size)
    ax.set_xticks([]); ax.set_yticks([])


ax = fig.add_subplot(gs[0:3, 0:3])
show(ax, stretch(BB), "宽波段（12 个波段相加），0-255 拉伸", 13)
for txt, (yy, xx) in {"①": (245, 290), "②": (245, 420), "③": (125, 155)}.items():
    ax.text(xx, yy, txt, color="#ffd400", fontsize=18, ha="center", va="center", weight="bold")
for i in range(12):
    show(fig.add_subplot(gs[i // 4, 3 + i % 4]), stretch(X[..., i]), f"波段 {i + 1:02d}  {WL[i]:.2f} µm")

for row0, crop, tag, marks in ((3, CROP, "放大①②", {"①": (32, 52), "②": (32, 182)}),
                               (5, CROP3, "放大③", {"③": (14, 155)})):
    imgs = [(f"{tag}  宽波段", stretch(BB[crop]))] + [
        (f"{i + 1:02d}  {WL[i]:.2f} µm", stretch(X[crop][..., i])) for i in range(12)]
    for j, (t, img) in enumerate(imgs):
        a = fig.add_subplot(gs[row0 + j // 7, j % 7])
        show(a, img, t, 9)
        if j == 0:
            for txt, (yy, xx) in marks.items():
                a.text(xx, yy, txt, color="#ffd400", fontsize=12, ha="center", va="center",
                       weight="bold")

ax = fig.add_subplot(gs[7, 0:3])
ax.plot(WL, m1, "o-", color="#d62728", label="① 明火")
ax.plot(WL, m2, "s-", color="#1f77b4", label="② 闷烧炭堆")
ax.set_xlabel("波长 (µm)"); ax.set_ylabel("辐亮度 W/(m²·sr·µm)")
ax.set_title(f"① ② 光谱：宽波段相同（①/② = {m1.sum() / m2.sum():.3f}），形状不同", fontsize=11)
ax.legend(); ax.grid(alpha=0.3)
ax = fig.add_subplot(gs[7, 4:7])
ax.axhline(1, color="gray", lw=0.8)
ax.plot(WL, ratio_sky, "o-", color="#9467bd", label="③ 鬼火 / 背景（前面是夜空）")
ax.plot(WL, ratio_gnd, "s-", color="#2ca02c", label="③ 鬼火 / 背景（前面是地面、墓碑）")
ax.set_xlabel("波长 (µm)"); ax.set_ylabel("亮度比")
ax.set_title(f"③ 鬼火：宽波段只变 {(bb_gas.mean() - 1) * 100:+.2f}%", fontsize=11)
ax.legend(); ax.grid(alpha=0.3)
fig.savefig(OUT / "demo_broadband_vs_12bands.png", dpi=85, bbox_inches="tight")
print("saved", OUT / "demo_broadband_vs_12bands.png")
