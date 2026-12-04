"""万圣节夜景演示图（贴近主题）：宽波段 vs 12 个波段，0-255 拉伸，出不标记、标记两版。

改动说明（相对 scripts/demo_broadband_vs_bands.py，旧脚本和旧图都不动）
  1. 场景换成万圣节夜里：远处鬼屋（亮窗、热烟囱）和树林，左边墓地，墓上飘鬼火（沼气 CH4），
     中间站一个披床单的"幽灵"（人），小路边三个南瓜灯（里面点蜡烛），天上蝙蝠，
     右边两堆篝火：① 还在烧的明火；② 只剩炭火，逐像素配温度，让宽波段和 ① 一样亮。
  2. 新增标记版。"看得出"的判据（每张 0-255 图上单独判）：
       形状目标  目标和周围 2-6 px 背景的灰度差 >= 25，且 >= 2 倍背景起伏（同 band_visibility.py）
       鬼火      有气体和没气体两张图（同一拉伸）灰度差 >= 25，且 >= 2 倍背景纹理起伏
       ① 和 ②  两堆的平均灰度差 >= 25 才算分得开；分不开就标"热点?"
假设值（不是测的）：天空发射率、空气吸收律、火焰发射率、CH4 吸收 A1=0.25 A2=0.12、所有温度。
没算：火光照到地面和物体的反射光、鬼火本身的冷火光。
输出：data/demo_haunted_night/（不标记图、标记图、13 张 0-255 灰度图、数据立方体 h5、判定 json）

Run:  python scripts/demo_haunted_night.py
"""
# %% 0. Settings
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.haunted import _BAT, _down, _fft_gauss, _poly, _pumpkin, _tomb, planck, wavelengths  # noqa: E402

OUT = ROOT / "data" / "demo_haunted_night"
N, SS = 512, 4
IFOV = 2.0e-3      # rad per pixel
H_CAM = 0.9        # camera height, m (low tripod, so the ghost fire floats against the sky)
H0 = 210           # horizon row
T_AIR = 284.0
T_ATM = T_AIR - 6.0
T_GAS = T_AIR
WL = wavelengths()
EPS_SKY_Z = np.array([0.30, 0.22, 0.14, 0.10, 0.10, 0.14, 0.60, 0.45, 0.28, 0.28, 0.32, 0.45])
D_EQ = np.array([2000.0] * 6 + [8000.0, 8000.0] + [2000.0] * 4)
A_CH4 = np.zeros(12); A_CH4[0], A_CH4[1] = 0.25, 0.12
GAS_FLAME = {6: 0.25, 7: 0.14, 11: 0.04}  # hot CO2 / H2O in flames, bands 7, 8, 12
KINDS = ["背景", "明火", "炭火", "鬼火", "墓碑", "幽灵", "南瓜灯", "蝙蝠", "鬼屋"]
K = {n: i for i, n in enumerate(KINDS)}
SEED = 1031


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


def flame_eps(eps4, gas_scale=1.0):
    """Soot (eps4 at 4 um, falls with wavelength) plus hot CO2 / H2O lines."""
    soot = 1 - np.exp(4.0 * np.log(1 - eps4) / WL)
    gas = np.zeros(12)
    for k, g in GAS_FLAME.items():
        gas[k] = g * gas_scale
    return 1 - (1 - soot) * (1 - gas)


def window(cy, cx, R):
    y0, y1 = max(int(cy - R), 0), min(int(cy + R) + 2, N)
    x0, x1 = max(int(cx - R), 0), min(int(cx + R) + 2, N)
    ys = y0 + (np.arange((y1 - y0) * SS) + 0.5) / SS
    xs = x0 + (np.arange((x1 - x0) * SS) + 0.5) / SS
    PY, PX = np.meshgrid(ys, xs, indexing="ij")
    return (slice(y0, y1), slice(x0, x1)), (y1 - y0, x1 - x0), PX - cx, PY - cy


def base_row(d):
    return H0 + np.arctan(H_CAM / d) / IFOV


# %% 2. Scene
def build(with_gas: bool):
    """Same seed, same scene. with_gas=False leaves the swamp gas out (for the gas check)."""
    rng = np.random.default_rng(SEED)
    X = np.zeros((N, N, 12))
    lab = np.zeros((N, N), np.uint8)
    inst = np.zeros((N, N), np.int16)
    objs = [{"kind": "背景"}]
    extra = {}

    def noise(shape, sigma):
        z = _fft_gauss(rng.normal(size=shape), sigma)
        return (z - z.mean()) / (z.std() + 1e-9)

    def new(kind, **kw):
        objs.append({"kind": kind, **kw})
        return len(objs) - 1

    def opaque(sl, a, T, eps, d, kind=None, iid=0):
        if not (a > 0).any():
            return
        Ls = eps * planck(np.asarray(T, dtype=np.float64)) + (1 - eps) * L_ENV
        Ls = np.broadcast_to(Ls, a.shape + (12,))
        X[sl] += a[..., None] * (cam(Ls, d) - X[sl])
        if kind:
            m = a > 0.5
            lab[sl][m] = K[kind]
            inst[sl][m] = iid

    def transparent(sl, ae, T, d, kind, iid, mask):
        """ae (h, w, 12): coverage x emissivity of a see-through emitter at temperature T."""
        X[sl] = (1 - ae) * X[sl] + ae * cam(planck(np.asarray(T, dtype=np.float64)), d)
        lab[sl][mask] = K[kind]
        inst[sl][mask] = iid

    # -- sky
    rows = np.arange(N) + 0.5
    X[:H0] = (sky_eps((H0 - rows[:H0]) * IFOV) * planck(T_ATM))[:, None, :]

    # -- ground: grass, soil patches, a stone path to the house
    D = np.repeat(np.minimum(H_CAM / np.tan((rows[H0:] - H0) * IFOV), 3000.0)[:, None], N, 1)
    Xm = (np.arange(N) + 0.5 - N / 2)[None, :] * IFOV * D
    z = np.zeros((2,) + D.shape)
    for i in range(2):  # texture on the ground plane, in metres
        lam = np.exp(rng.uniform(np.log(0.3), np.log(30.0), 48))
        ang = rng.uniform(0, np.pi, 48)
        ph = rng.uniform(0, 2 * np.pi, 48)
        amp = lam ** 0.6
        for j in range(48):
            px = np.maximum(IFOV * D, D**2 * IFOV / H_CAM * abs(np.sin(ang[j])))
            fade = np.clip(lam[j] / (2.5 * px) - 1, 0, 1)
            z[i] += amp[j] * fade * np.cos(
                2 * np.pi / lam[j] * (np.cos(ang[j]) * Xm + np.sin(ang[j]) * D) + ph[j])
        z[i] /= np.sqrt(0.5 * (amp**2).sum())
    D_HOUSE, C_HOUSE = 45.0, 380.0
    x_door = (C_HOUSE - N / 2) * IFOV * D_HOUSE
    b = (x_door + 1.5) / (D_HOUSE - 1.75)
    path = (np.abs(Xm - (-1.5 + b * (D - 1.75))) < 0.6) & (D < D_HOUSE)
    soil = z[0] > 0.9
    Tg = np.where(path, T_AIR + 1.0, np.where(soil, T_AIR - 1.0, T_AIR - 3.5)) + 0.6 * z[1]
    Eg = np.select([path, soil], [0.90, 0.94], 0.97)
    X[H0:] = cam(Eg[..., None] * planck(Tg) + (1 - Eg[..., None]) * L_DOWN, D)

    # -- woods behind the house (right half only, so the graves keep open sky behind them)
    d_t = 120.0
    s = IFOV * d_t
    cols = np.arange(N) + 0.5
    x_m = (cols - N / 2) * s
    prof = np.zeros(N)
    for lam_t, amp_t in ((rng.uniform(15, 40), 0.30), (rng.uniform(5, 12), 0.18), (rng.uniform(1, 3), 0.06)):
        for _ in range(3):
            prof += amp_t / 3 * np.cos(2 * np.pi * x_m / (lam_t * rng.uniform(0.7, 1.4)) + rng.uniform(0, 6.3))
    Ht = rng.uniform(8, 14) * np.clip(1 + prof, 0.3, None) * np.clip((cols - 250) / 40, 0, 1)
    top = base_row(d_t) - Ht / s
    a_t = np.clip(rows[:, None] - top[None, :] + 0.5, 0, 1) * (rows[:, None] < base_row(d_t))
    opaque((slice(0, N), slice(0, N)), a_t, T_AIR - 0.5 + 0.4 * noise((N, N), 1.5), 0.97, d_t)

    # -- haunted house: walls, roof, lit windows, door, chimney with a hot flue
    iid = new("鬼屋")
    d = D_HOUSE
    s = IFOV * d
    W, Hw, Hr = 9.0, 5.0, 3.0
    Wp, Hwp, Hrp = W / s, Hw / s, Hr / s
    rb = base_row(d)
    Htot = Hwp + Hrp + 2.0 / s
    cy = rb - Htot / 2
    sl, hw, u, v = window(cy, C_HOUSE, max(0.6 * Wp, Htot / 2) + 2)
    vb = rb - cy
    ve = vb - Hwp
    ov = 0.06 * Wp
    opaque(sl, _down((np.abs(u) < Wp / 2) & (v < vb) & (v >= ve), hw), T_AIR + 4, 0.9, d, "鬼屋", iid)
    uc = 0.28 * Wp
    v_roof = ve - Hrp * (1 - abs(uc) / (Wp / 2 + ov))
    top_s = v_roof - 1.2 / s
    opaque(sl, _down((np.abs(u - uc) < 0.35 / s) & (v > top_s) & (v < v_roof + 0.3 / s), hw),
           T_AIR + 10, 0.92, d, "鬼屋", iid)
    opaque(sl, _down(_poly(u, v, [(-Wp / 2 - ov, ve), (Wp / 2 + ov, ve), (0, ve - Hrp)]), hw),
           T_AIR - 1.5, 0.9, d, "鬼屋", iid)
    opaque(sl, _down((np.abs(u - uc) < 0.12 / s) & (v > top_s - 0.5 / s) & (v <= top_s), hw),
           420.0, 0.85, d, "鬼屋", iid)
    fh = Hwp / 2
    lit = [[True, False, True], [True, True, False]]
    for i in range(2):
        for j in range(3):
            uj = (j - 1) * Wp / 3.5
            if i == 0 and j == 1:  # door
                m = (np.abs(u - uj) < 0.5 / s) & (v > vb - 2.1 / s) & (v < vb)
                opaque(sl, _down(m, hw), T_AIR + 3, 0.9, d, "鬼屋", iid)
                continue
            vj = vb - fh * (i + 0.55)
            m = (np.abs(u - uj) < 0.5 / s) & (np.abs(v - vj) < 0.6 / s)
            opaque(sl, _down(m, hw), T_AIR + (12 if lit[i][j] else 2), 0.85, d, "鬼屋", iid)

    # -- graveyard (far to near)
    for d, c, w, h, cross in sorted([(12.0, 30, 0.6, 0.9, False), (11.5, 100, 0.5, 0.8, True),
                                     (11.0, 170, 0.55, 1.0, False), (12.5, 228, 0.5, 0.8, False),
                                     (9.5, 62, 0.5, 0.75, False), (9.0, 136, 0.45, 0.8, True),
                                     (9.5, 205, 0.55, 0.7, False)], key=lambda t: -t[0]):
        iid = new("墓碑")
        s = IFOV * d
        wp, hp = w / s, h / s
        sl, hw, u, v = window(base_row(d) - hp / 2, c, 0.75 * max(wp, hp) + 1)
        opaque(sl, _down(_tomb(u, v, wp, hp, cross)["tomb"], hw), T_AIR + rng.uniform(1, 3),
               0.91, d, "墓碑", iid)

    # -- ③ ghost fire: swamp gas drifting in front of the graves
    wisps = []
    for d, c, y_m, wm, hm in [(8.5, 68, 1.35, 0.5, 0.9), (8.5, 140, 1.6, 0.45, 0.8),
                              (8.5, 206, 1.25, 0.45, 0.75)]:
        iid = new("鬼火")
        s = IFOV * d
        cyw = H0 + (H_CAM - y_m) / s
        sx, sy = wm / 2 / s, hm / 2 / s
        sl, hw, _, _ = window(cyw, c, 1.6 * max(sx, sy))
        yy, xx = np.mgrid[sl[0], sl[1]] + 0.5
        du, dv = xx - c, yy - cyw
        du = du + 0.25 * sx * np.sin(dv / sy * 2.2 + rng.uniform(0, 6.3))
        r = np.exp(-0.5 * ((du / (0.55 * sx)) ** 2 + (dv / (0.55 * sy)) ** 2))
        r *= np.clip(1 + 0.35 * noise(hw, 3.0), 0.3, 1.7)
        r = np.clip(r / r.max(), 0, 1)
        wisps.append((iid, sl, r))
        if with_gas:
            transparent(sl, r[..., None] * A_CH4, T_GAS, d, "鬼火", iid, r > 0.3)
        else:
            lab[sl][r > 0.3] = K["鬼火"]
            inst[sl][r > 0.3] = iid
    extra["wisps"] = wisps

    # -- ghost: a person under a white sheet
    iid = new("幽灵")
    d, cx = 6.0, 290.0
    s = IFOV * d
    S = 1.7 / 0.88 / s
    cyg = base_row(d) - 0.43 * S
    sl, hw, u, v = window(cyg, cx, 0.6 * S + 1)
    head = u**2 + (v + 0.15 * S) ** 2 < (0.3 * S) ** 2
    body = (np.abs(u) < 0.3 * S) & (v > -0.15 * S) & (
        v < 0.36 * S + 0.07 * S * np.cos(u / (0.3 * S) * 2.5 * np.pi))
    eyes = ((u - 0.11 * S) ** 2 + (v + 0.2 * S) ** 2 < (0.055 * S) ** 2) | (
        (u + 0.11 * S) ** 2 + (v + 0.2 * S) ** 2 < (0.055 * S) ** 2)
    mouth = u**2 + (v + 0.02 * S) ** 2 < (0.065 * S) ** 2
    full = head | body
    holes = full & (eyes | mouth)
    opaque(sl, _down(full & ~holes, hw), T_AIR + 17, 0.9, d, "幽灵", iid)
    opaque(sl, _down(holes, hw), 306.0, 0.98, d, "幽灵", iid)

    # -- ① flaming fire and ② embers: same heap shape, same broadband in every pixel
    d = 5.0
    s = IFOV * d
    Wp, Hp, rb = 0.6 / s, 0.25 / s, base_row(d)
    heaps = {}
    for name, cx in (("明火", 370.0), ("炭火", 460.0)):
        sl, hw, u, v = window(rb - Hp / 2, cx, max(Wp / 2, Hp / 2) + 2)
        uu = 2 * u / Wp
        topm = Hp * np.sqrt(np.clip(1 - uu**2, 0, 1)) * (1 + 0.1 * np.cos(3 * np.pi * uu))
        heaps[name] = (sl, hw, _down((np.abs(uu) < 1) & (v < Hp / 2) & (v > Hp / 2 - topm), hw))
    sl1, hw, a1 = heaps["明火"]
    f = np.clip(0.4 + 0.08 * noise(hw, 1.5), 0, 1)[..., None]
    L_bed = 0.9 * (f * planck(850.0) + (1 - f) * planck(480.0)) + 0.1 * L_ENV
    rho = np.clip(0.8 + 0.06 * noise(hw, 1.2), 0.3, 1.0)[..., None]
    e = 1 - (1 - flame_eps(0.35)) ** rho
    L1 = cam((1 - e) * L_bed + e * planck(1150.0 + 10 * noise(hw, 1.5)), d)
    iid1 = new("明火")
    X[sl1] += a1[..., None] * (L1 - X[sl1])
    lab[sl1][a1 > 0.5] = K["明火"]
    inst[sl1][a1 > 0.5] = iid1
    target = L1.sum(-1)
    lo, hi = np.full(hw, 300.0), np.full(hw, 2000.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        low = cam(0.9 * planck(mid) + 0.1 * L_ENV, d).sum(-1) < target
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    T2 = (lo + hi) / 2
    sl2, _, a2 = heaps["炭火"]
    iid2 = new("炭火")
    X[sl2] += a2[..., None] * (cam(0.9 * planck(T2) + 0.1 * L_ENV, d) - X[sl2])
    lab[sl2][a2 > 0.5] = K["炭火"]
    inst[sl2][a2 > 0.5] = iid2
    extra["ember_T"] = [float(np.percentile(T2[a2 > 0.99], q)) for q in (5, 50, 95)]

    # -- jack-o'-lanterns by the path, a candle inside each
    for d, cx in sorted([(3.3, 215.0), (3.7, 60.0), (4.4, 120.0)], key=lambda t: -t[0]):
        iid = new("南瓜灯")
        s = IFOV * d
        rad = rng.uniform(0.36, 0.44) / 2 / s
        cyp = base_row(d) - rad
        sl, hw, u, v = window(cyp, cx, 1.4 * rad + 1)
        parts = _pumpkin(u, v, rad)
        opaque(sl, _down(parts["skin"], hw), T_AIR + rng.uniform(0, 2), 0.95, d, "南瓜灯", iid)
        opaque(sl, _down(parts["stem"], hw), T_AIR - 1, 0.93, d, "南瓜灯", iid)
        opaque(sl, _down(parts["face"], hw), T_AIR + rng.uniform(15, 35), 0.95, d, "南瓜灯", iid)
        A = rng.uniform(1.0, 2.0) * 1e-4  # visible candle flame, m^2
        ay, ax = np.sqrt(A / np.pi * 2.5) / s, np.sqrt(A / np.pi / 2.5) / s
        slc, hwc, uc_, vc_ = window(cyp + 0.42 * rad, cx, ay + 1)
        ac = _down((uc_ / ax) ** 2 + (vc_ / ay) ** 2 < 1, hwc)
        transparent(slc, ac[..., None] * flame_eps(0.1, 0.4), 1300.0, d, "南瓜灯", iid, ac > 0.01)

    # -- bats in the sky
    for d, r_, c, span in [(10.0, 70, 120, 0.35), (12.0, 112, 215, 0.3), (9.0, 45, 300, 0.4),
                           (14.0, 92, 470, 0.3)]:
        iid = new("蝙蝠")
        S = span / (IFOV * d)
        sl, hw, u, v = window(r_, c, 0.6 * S + 1)
        ang = rng.normal(0, 0.3)
        ca, sa = np.cos(ang), np.sin(ang)
        m = _poly((ca * u + sa * v) / S, (-sa * u + ca * v) / S, _BAT)
        opaque(sl, _down(m, hw), T_AIR + rng.uniform(8, 18), 0.95, d, "蝙蝠", iid)

    return X.astype(np.float32), lab, inst, objs, extra


X, lab, inst, objs, extra = build(True)
X0, _, _, _, _ = build(False)
BB, BB0 = X.sum(2), X0.sum(2)
print("built; ember T (5/50/95%):", [round(t) for t in extra["ember_T"]])


# %% 3. The author's stretch (save_bands_as_png arithmetic), and the "看得出" checks
def lims(img):
    v = img[img > 0]
    p2, p98 = np.percentile(v, (2, 98))
    return float(p2), float(p98)


def gray(img, lm):
    return np.clip((img - lm[0]) / (lm[1] - lm[0]) * 255.0, 0, 255)


def stretch_u8(img):
    return gray(img, lims(img)).astype(np.uint8)


bg_all = lab == 0
masks = {}
for iid in range(1, len(objs)):
    m = inst == iid
    if not m.any():
        continue
    core = ndimage.binary_erosion(m, iterations=1)
    ring = ndimage.binary_dilation(m, iterations=6) & ~ndimage.binary_dilation(m, iterations=2) & bg_all
    masks[iid] = (m, core if core.sum() >= 3 else m, ring)
wisp_core = {iid: np.zeros((N, N), bool) for iid, _, _ in extra["wisps"]}
for iid, sl, r in extra["wisps"]:
    wisp_core[iid][sl] = r > 0.5

def crop_around(kinds, pad):
    ys, xs = np.nonzero(np.isin(lab, [K[k] for k in kinds]))
    return (slice(max(ys.min() - pad, 0), min(ys.max() + pad + 1, N)),
            slice(max(xs.min() - pad, 0), min(xs.max() + pad + 1, N)))


FULL = (slice(0, N), slice(0, N))
CROP12 = crop_around(["明火", "炭火"], 10)       # the two fires
CROP3 = crop_around(["鬼火", "墓碑"], 8)         # graves and ghost fire
print("crops", CROP12, CROP3)
PANELS = ["宽波段"] + [f"{i + 1:02d}" for i in range(12)]


def panel_img(i, with_gas=True):
    if i == 0:
        return BB if with_gas else BB0
    return (X if with_gas else X0)[..., i - 1]


def judge(crop):
    """For each panel: which instances are 看得出, and whether ① and ② can be told apart."""
    res = []
    for p in range(13):
        img, img0 = panel_img(p)[crop], panel_img(p, False)[crop]
        lm = lims(img)
        G, G0 = gray(img, lm), gray(img0, lm)
        seen = {}
        for iid, (m, core, ring) in masks.items():
            kind = objs[iid]["kind"]
            mc, cc, rc = m[crop], core[crop], ring[crop]
            if cc.sum() < 3 or mc.sum() < 0.5 * m.sum():  # skip targets mostly outside the crop
                continue
            if kind == "鬼火":
                wc = wisp_core[iid][crop]
                if wc.sum() < 5:
                    continue
                dG = float((G - G0)[wc].mean())
                tex = float((G0 - ndimage.gaussian_filter(G0, 3))[wc].std())
                seen[iid] = (abs(dG) >= 25 and abs(dG) >= 2 * max(tex, 1.0), dG)
            else:
                if rc.sum() < 8:
                    continue
                # the whole target, or its brightest / darkest tenth (a pumpkin's face, a lit window)
                g, gr = G[cc], float(G[rc].mean())
                dG = max((float(g.mean()) - gr, float(np.percentile(g, 90)) - gr,
                          float(np.percentile(g, 10)) - gr), key=abs)
                seen[iid] = (abs(dG) >= 25 and abs(dG) >= 2 * max(float(G[rc].std()), 1.0), dG)
        c1, c2 = masks[[i for i in masks if objs[i]["kind"] == "明火"][0]][1][crop], \
            masks[[i for i in masks if objs[i]["kind"] == "炭火"][0]][1][crop]
        pair = float(G[c1].mean() - G[c2].mean()) if c1.any() and c2.any() else None
        res.append({"seen": seen, "pair": pair})
    return res


J = {"full": judge(FULL), "fires": judge(CROP12), "graves": judge(CROP3)}
for view in ("full", "graves"):
    print(view, "ghost-fire grey change per panel:",
          [round(max((v[1] for i, v in r["seen"].items() if objs[i]["kind"] == "鬼火"),
                     key=abs, default=0), 1) for r in J[view]])

# %% 4. Save the plain grey images, the cube and the verdicts
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "bands").mkdir(exist_ok=True)
Image.fromarray(stretch_u8(BB)).save(OUT / "bands" / "broadband.png")
for i in range(12):
    Image.fromarray(stretch_u8(X[..., i])).save(OUT / "bands" / f"night_Band_{i + 1:02d}.png")
with h5py.File(OUT / "night_scene.h5", "w") as h:
    h.create_dataset("gt_cube", data=X, compression="gzip")
    h.create_dataset("wavelengths", data=WL.astype(np.float32))
    h.create_dataset("labels", data=lab, compression="gzip")
    h.create_dataset("instances", data=inst, compression="gzip")
    h.attrs["kinds"] = json.dumps(KINDS, ensure_ascii=False)
    h.attrs["objects"] = json.dumps(objs, ensure_ascii=False)

summary = {}
for view, res in J.items():
    kinds_seen = {}
    for p, r in enumerate(res):
        for iid, (ok, _) in r["seen"].items():
            k = objs[iid]["kind"]
            kinds_seen.setdefault(k, set())
            if ok:
                kinds_seen[k].add(PANELS[p])
    summary[view] = {k: sorted(v, key=PANELS.index) for k, v in kinds_seen.items()}
    summary[view]["①②灰度差"] = [None if r["pair"] is None else round(r["pair"], 1) for r in res]
m1 = X[masks[[i for i in masks if objs[i]["kind"] == "明火"][0]][1]].mean(0)
m2 = X[masks[[i for i in masks if objs[i]["kind"] == "炭火"][0]][1]].mean(0)
summary["①/② 各波段亮度比"] = (m1 / m2).round(3).tolist()
summary["①/② 宽波段"] = round(float(m1.sum() / m2.sum()), 4)
summary["炭火温度 K (5/50/95%)"] = [round(t) for t in extra["ember_T"]]
gc = np.zeros((N, N), bool)
for c in wisp_core.values():
    gc |= c
summary["鬼火 宽波段变化 %"] = round(float((BB[gc] / BB0[gc]).mean() - 1) * 100, 3)
summary["鬼火 第1波段变化 %"] = round(float((X[gc, 0] / X0[gc, 0]).mean() - 1) * 100, 2)
(OUT / "verdicts.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False))

# %% 5. Figures: plain and marked, same layout
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
COL = {"明火": "#ff3030", "炭火": "#2f9bff", "鬼火": "#39ff14", "墓碑": "#ff9f1a", "幽灵": "#ff4dff",
       "南瓜灯": "#ffd400", "蝙蝠": "#00e5ff", "鬼屋": "#b388ff", "?": "#ffffff"}


def bbox(m, crop):
    mc = m[crop]
    ys, xs = np.nonzero(mc)
    return xs.min() - 2.5, ys.min() - 2.5, xs.max() - xs.min() + 5, ys.max() - ys.min() + 5


def marks(ax, view, crop, p, text):
    r = J[view][p]
    pair_ok = r["pair"] is not None and abs(r["pair"]) >= 25
    texted = set()
    for iid, (ok, _) in r["seen"].items():
        kind = objs[iid]["kind"]
        if not ok:
            continue
        dashed = False
        if kind in ("明火", "炭火") and not pair_ok:
            kind, dashed = "?", True
        x, y, w, h = bbox(masks[iid][0], crop)
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=COL[kind], lw=1.6 if text else 0.9,
                               ls="--" if dashed else "-"))
        name = "热点?" if kind == "?" else kind
        if text and name not in texted:
            texted.add(name)
            ax.text(x + w / 2, y - 3, name, color=COL[kind], fontsize=11 if p == 0 else 8,
                    ha="center", va="bottom", weight="bold",
                    bbox=dict(fc="black", ec="none", alpha=0.55, pad=1))


def figure(marked: bool, path: Path):
    fig = plt.figure(figsize=(17, 17.5))
    gs = fig.add_gridspec(8, 7, height_ratios=[1, 1, 1, 0.36, 0.36, 0.62, 0.62, 1.1],
                          hspace=0.4, wspace=0.08)

    def show(ax, img, title, size=10):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=size)
        ax.set_xticks([]); ax.set_yticks([])

    ax = fig.add_subplot(gs[0:3, 0:3])
    show(ax, stretch_u8(BB), "宽波段（12 个波段相加），0-255 拉伸", 13)
    if marked:
        marks(ax, "full", FULL, 0, True)
    for i in range(12):
        a = fig.add_subplot(gs[i // 4, 3 + i % 4])
        show(a, stretch_u8(X[..., i]), f"波段 {i + 1:02d}  {WL[i]:.2f} µm")
        if marked:
            marks(a, "full", FULL, i + 1, False)
    for row0, crop, view, tag in ((3, CROP12, "fires", "放大两堆火"), (5, CROP3, "graves", "放大墓地")):
        for p in range(13):
            a = fig.add_subplot(gs[row0 + p // 7, p % 7])
            img = BB[crop] if p == 0 else X[crop][..., p - 1]
            t = f"{tag}  宽波段" if p == 0 else f"{p:02d}  {WL[p - 1]:.2f} µm"
            show(a, stretch_u8(img), t, 9)
            if marked:
                marks(a, view, crop, p, False)

    ax = fig.add_subplot(gs[7, 0:3])
    ax.plot(WL, m1, "o-", color=COL["明火"], label="明火")
    ax.plot(WL, m2, "s-", color=COL["炭火"], label="炭火")
    ax.set_xlabel("波长 (µm)"); ax.set_ylabel("辐亮度 W/(m²·sr·µm)")
    ax.set_title(f"两堆火的光谱：宽波段一样亮（{m1.sum() / m2.sum():.3f}），形状不同", fontsize=11)
    ax.legend(); ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[7, 4:7])
    ax.axhline(1, color="gray", lw=0.8)
    ax.plot(WL, (X[gc] / X0[gc]).mean(0), "o-", color="#2ca02c", label="鬼火 / 没有鬼火")
    ax.set_xlabel("波长 (µm)")
    ax.set_title(f"鬼火：宽波段只变 {summary['鬼火 宽波段变化 %']:+.2f}%", fontsize=11)
    ax.legend(); ax.grid(alpha=0.3)
    if marked:
        handles = [Line2D([], [], color=COL[k], lw=3, label=k) for k in
                   ("明火", "炭火", "鬼火", "幽灵", "南瓜灯", "蝙蝠", "墓碑", "鬼屋")]
        handles.append(Line2D([], [], color="black", lw=1.5, ls="--", label="热点?"))
        lg = fig.add_subplot(gs[7, 3])
        lg.axis("off")
        lg.legend(handles=handles, loc="center", fontsize=10, frameon=False)
        fig.text(0.5, 0.06, "标记 = 这张 0-255 图里看得出：目标（或它最亮、最暗的一成像素）和周围灰度差 ≥25，"
                 "且 ≥2 倍背景起伏。热点? = 两堆火灰度差 <25，分不清哪堆是明火", ha="center", fontsize=10)
    fig.savefig(path, dpi=85, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


figure(False, OUT / "haunted_night_plain.png")
figure(True, OUT / "haunted_night_marked.png")
