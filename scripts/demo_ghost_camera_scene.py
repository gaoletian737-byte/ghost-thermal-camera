"""一张能用的演示场景：万圣节夜里，突出 12 个波段比宽波段多看出来的东西。

改动说明（相对 scripts/demo_haunted_night.py，旧脚本和旧图都不动）
  1. 主角放在画面中间、做大：
       ① 明火   炭堆上盖着火焰（碳烟 + 热 CO2 / H2O）
       ② 炭火   同样形状的炭堆，没有明火（灰体）；逐像素配温度，让宽波段和 ① 一样亮
       ③ 鬼火   墓地上方飘的沼气（CH4），衬着夜空，比上一版大
     幽灵（人）、南瓜灯（里面点蜡烛）、墓碑、鬼屋（热烟囱）、蝙蝠放在旁边当背景故事。
  2. 不再只给单波段灰度图（火在 2%-98% 拉伸里总是 255），改用三张"指数图"，宽波段算不出来：
       明火指数  4.18 um 比 4.06、4.67 um 连线高多少（热 CO2 鼓包）。灰体（炭火、烟囱）= 0
       颜色温度  3.90 和 4.97 um 两个波段的比值算出的温度（维恩近似），不用知道发射率
       鬼火指数  3.28 um 比 3.59、3.74 um 外推高多少（CH4），再减去周围平滑的背景值
     这三个指数都用 ln(L * lambda^5) 对 1/lambda 的直线：灰体在这条线上，气体会离开这条线。
  3. 识别规则：4.06 um 亮温 > 400 K 算"热"；热且明火指数 > 0.08 = 明火；热但不鼓 = 热，不是明火；
     鬼火指数 > 0.03 且连成 >= 30 像素 = 鬼火。
  4. 数据立方体存成和 MASTER 块一样的格式（gt_cube），app 的场景列表能直接读到。
假设值（不是测的）：天空发射率、空气吸收律、火焰发射率、CH4 吸收 A1=0.25 A2=0.12、所有温度。
没算：火光照到地面和物体的反射光、鬼火本身的冷火光。
本图的指数用真实 12 个波段算，还没有经过超表面压缩和 SRNet 还原。

Run:  python scripts/demo_ghost_camera_scene.py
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
from app.haunted import _BAT, _down, _fft_gauss, _poly, _pumpkin, _tomb, bt, planck, wavelengths  # noqa: E402

OUT = ROOT / "data" / "demo_ghost_camera"
N, SS = 512, 4
IFOV = 2.0e-3      # rad per pixel
H_CAM = 0.9        # camera height, m (low tripod)
H0 = 210           # horizon row
T_AIR = 284.0
T_ATM = T_AIR - 6.0
T_GAS = T_AIR
C2 = 14387.77      # um K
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
        X[sl] = (1 - ae) * X[sl] + ae * cam(planck(np.asarray(T, dtype=np.float64)), d)
        lab[sl][mask] = K[kind]
        inst[sl][mask] = iid

    rows = np.arange(N) + 0.5
    cols = np.arange(N) + 0.5
    # -- sky
    X[:H0] = (sky_eps((H0 - rows[:H0]) * IFOV) * planck(T_ATM))[:, None, :]
    # -- ground: grass, soil patches, a stone path to the house
    D = np.repeat(np.minimum(H_CAM / np.tan((rows[H0:] - H0) * IFOV), 3000.0)[:, None], N, 1)
    Xm = (cols - N / 2)[None, :] * IFOV * D
    z = np.zeros((2,) + D.shape)
    for i in range(2):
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
    D_HOUSE, C_HOUSE = 45.0, 330.0
    x_door = (C_HOUSE - N / 2) * IFOV * D_HOUSE
    b = (x_door + 1.8) / (D_HOUSE - 1.6)
    path = (np.abs(Xm - (-1.8 + b * (D - 1.6))) < 0.6) & (D < D_HOUSE)
    soil = z[0] > 0.9
    Tg = np.where(path, T_AIR + 1.0, np.where(soil, T_AIR - 1.0, T_AIR - 3.5)) + 0.6 * z[1]
    Eg = np.select([path, soil], [0.90, 0.94], 0.97)
    X[H0:] = cam(Eg[..., None] * planck(Tg) + (1 - Eg[..., None]) * L_DOWN, D)

    # -- woods behind the house (right side only; the graves keep open sky behind them)
    d_t = 120.0
    s = IFOV * d_t
    x_m = (cols - N / 2) * s
    prof = np.zeros(N)
    for lam_t, amp_t in ((rng.uniform(15, 40), 0.30), (rng.uniform(5, 12), 0.18), (rng.uniform(1, 3), 0.06)):
        for _ in range(3):
            prof += amp_t / 3 * np.cos(2 * np.pi * x_m / (lam_t * rng.uniform(0.7, 1.4)) + rng.uniform(0, 6.3))
    Ht = rng.uniform(8, 14) * np.clip(1 + prof, 0.3, None) * np.clip((cols - 270) / 40, 0, 1)
    top = base_row(d_t) - Ht / s
    a_t = np.clip(rows[:, None] - top[None, :] + 0.5, 0, 1) * (rows[:, None] < base_row(d_t))
    opaque((slice(0, N), slice(0, N)), a_t, T_AIR - 0.5 + 0.4 * noise((N, N), 1.5), 0.97, d_t)

    # -- haunted house with lit windows and a hot chimney flue (hot, but not a fire)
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
            if i == 0 and j == 1:
                m = (np.abs(u - uj) < 0.5 / s) & (v > vb - 2.1 / s) & (v < vb)
                opaque(sl, _down(m, hw), T_AIR + 3, 0.9, d, "鬼屋", iid)
                continue
            vj = vb - fh * (i + 0.55)
            m = (np.abs(u - uj) < 0.5 / s) & (np.abs(v - vj) < 0.6 / s)
            opaque(sl, _down(m, hw), T_AIR + (12 if lit[i][j] else 2), 0.85, d, "鬼屋", iid)

    # -- graveyard (far to near)
    for d, c, w, h, cross in sorted([(12.0, 28, 0.6, 0.9, False), (11.5, 95, 0.5, 0.8, True),
                                     (11.0, 165, 0.55, 1.0, False), (12.5, 225, 0.5, 0.8, False),
                                     (9.5, 58, 0.5, 0.75, False), (9.0, 130, 0.45, 0.8, True),
                                     (9.5, 200, 0.55, 0.7, False)], key=lambda t: -t[0]):
        iid = new("墓碑")
        s = IFOV * d
        wp, hp = w / s, h / s
        sl, hw, u, v = window(base_row(d) - hp / 2, c, 0.75 * max(wp, hp) + 1)
        opaque(sl, _down(_tomb(u, v, wp, hp, cross)["tomb"], hw), T_AIR + rng.uniform(1, 3),
               0.91, d, "墓碑", iid)

    # -- ③ ghost fire: swamp gas floating above the graves, against the night sky
    wisps = []
    for d, c, y_m, wm, hm in [(7.5, 62, 1.45, 0.6, 1.1), (7.5, 140, 1.7, 0.55, 1.0),
                              (7.5, 212, 1.4, 0.5, 0.9)]:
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
    d, cx = 7.0, 455.0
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

    # -- ① flaming fire and ② embers, centre stage: same heap shape, same broadband per pixel
    d = 4.5
    s = IFOV * d
    Wp, Hp, rb = 0.7 / s, 0.35 / s, base_row(d)
    heaps = {}
    for name, cx in (("明火", 250.0), ("炭火", 360.0)):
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

    # -- jack-o'-lanterns, a real candle flame inside each
    for d, cx in sorted([(3.3, 70.0), (3.6, 145.0), (3.2, 470.0)], key=lambda t: -t[0]):
        iid = new("南瓜灯")
        s = IFOV * d
        rad = rng.uniform(0.36, 0.44) / 2 / s
        cyp = base_row(d) - rad
        sl, hw, u, v = window(cyp, cx, 1.4 * rad + 1)
        parts = _pumpkin(u, v, rad)
        opaque(sl, _down(parts["skin"], hw), T_AIR + rng.uniform(0, 2), 0.95, d, "南瓜灯", iid)
        opaque(sl, _down(parts["stem"], hw), T_AIR - 1, 0.93, d, "南瓜灯", iid)
        opaque(sl, _down(parts["face"], hw), T_AIR + rng.uniform(15, 35), 0.95, d, "南瓜灯", iid)
        A = rng.uniform(1.0, 2.0) * 1e-4
        ay, ax = np.sqrt(A / np.pi * 2.5) / s, np.sqrt(A / np.pi / 2.5) / s
        slc, hwc, uc_, vc_ = window(cyp + 0.42 * rad, cx, ay + 1)
        ac = _down((uc_ / ax) ** 2 + (vc_ / ay) ** 2 < 1, hwc)
        transparent(slc, ac[..., None] * flame_eps(0.1, 0.4), 1300.0, d, "南瓜灯", iid, ac > 0.01)

    # -- bats
    for d, r_, c, span in [(10.0, 60, 120, 0.35), (12.0, 95, 300, 0.3), (9.0, 40, 400, 0.4),
                           (14.0, 80, 480, 0.3)]:
        iid = new("蝙蝠")
        S = span / (IFOV * d)
        sl, hw, u, v = window(r_, c, 0.6 * S + 1)
        ang = rng.normal(0, 0.3)
        ca, sa = np.cos(ang), np.sin(ang)
        m = _poly((ca * u + sa * v) / S, (-sa * u + ca * v) / S, _BAT)
        opaque(sl, _down(m, hw), T_AIR + rng.uniform(8, 18), 0.95, d, "蝙蝠", iid)

    return X.astype(np.float32), lab, inst, objs, extra


X, lab, inst, objs, extra = build(True)
X0 = build(False)[0]
BB = X.sum(2)


# %% 3. What 12 bands can tell, and broadband cannot
def gray_line(A):
    """y = ln(L * lambda^5) against x = 1 / lambda. A greybody is a straight line (Wien)."""
    return np.log(np.maximum(A, 1e-9) * WL**5), 1.0 / WL


y, xw = gray_line(X)


def off_line(k, a, b):
    """How far band k sits off the straight line through bands a and b."""
    return y[..., k] - (y[..., a] + (y[..., b] - y[..., a]) * (xw[k] - xw[a]) / (xw[b] - xw[a]))


T4 = bt(X[..., 5], 5)
hot = np.nan_to_num(T4) > 400.0
flame_idx = off_line(6, 5, 8)                                  # 4.18 vs 4.06 - 4.67 um
T_colour = C2 * (xw[4] - xw[10]) / np.maximum(y[..., 10] - y[..., 4], 1e-6)  # 3.90 / 4.97 um
# Ghost-fire index: a matched filter for "3.28 and 3.44 um go up, the other 10 bands do not".
# ln radiance minus its local mean (Gaussian, 25 px), then whitened by the scene's own band
# covariance, so warm or cold objects (which change all bands together) are not flagged.
# Signature t = CH4 absorption ratio in bands 1 : 2 (0.25 : 0.12).
ly = np.log(np.maximum(X.astype(np.float64), 1e-9))
hp = ly - np.stack([ndimage.gaussian_filter(ly[..., k], 25) for k in range(12)], -1)
t_sig = np.zeros(12); t_sig[0], t_sig[1] = 1.0, A_CH4[1] / A_CH4[0]
R = hp[~hot]
mu = R.mean(0)
Ci = np.linalg.inv(np.cov((R - mu).T) + 1e-8 * np.eye(12))
ghost_idx = np.where(hot, 0.0, ((hp - mu) @ Ci @ t_sig) / np.sqrt(t_sig @ Ci @ t_sig))

is_flame = hot & (flame_idx > 0.08)
is_hot_noflame = hot & ~is_flame
cand = ghost_idx > 5.0
comp, n = ndimage.label(cand)
sizes = ndimage.sum(cand, comp, range(1, n + 1))
is_ghostfire = np.isin(comp, 1 + np.nonzero(sizes >= 30)[0])

m1, m2 = lab == K["明火"], lab == K["炭火"]
core1 = ndimage.binary_erosion(m1, iterations=2)
core2 = ndimage.binary_erosion(m2, iterations=2)
gtrue = lab == K["鬼火"]
near_heaps = ndimage.binary_dilation(m1 | m2, iterations=3)
near_gas = ndimage.binary_dilation(gtrue, iterations=8)  # faint gas tails reach past the label
wisp_hit = [round(float((is_ghostfire & (inst == iid)).sum() / max((inst == iid).sum(), 1)), 2)
            for iid, _, _ in extra["wisps"]]
nums = {
    "宽波段 ①/②": round(float(BB[core1].mean() / BB[core2].mean()), 4),
    "4.06um 亮温 ① ② K": [round(float(np.median(T4[core1]))), round(float(np.median(T4[core2])))],
    "明火指数 ① ② 烟囱": [round(float(np.median(flame_idx[core1])), 3),
                       round(float(np.median(flame_idx[core2])), 3),
                       round(float(np.median(flame_idx[(lab == K["鬼屋"]) & hot])), 3)],
    "颜色温度 ① ② 烟囱 K": [round(float(np.median(T_colour[core1]))), round(float(np.median(T_colour[core2]))),
                        round(float(np.median(T_colour[(lab == K["鬼屋"]) & hot])))],
    "炭火真实温度 K (5/50/95%)": [round(t) for t in extra["ember_T"]],
    "鬼火 宽波段变化 %": round(float((BB[gtrue] / X0.sum(2)[gtrue]).mean() - 1) * 100, 3),
    "鬼火 3.28um 变化 %": round(float((X[gtrue, 0] / X0[gtrue, 0]).mean() - 1) * 100, 2),
    "鬼火指数 中位数 鬼火内 / 背景": [round(float(np.median(ghost_idx[gtrue])), 2),
                            round(float(np.median(np.abs(ghost_idx[(lab == 0) & ~near_gas]))), 2)],
    "识别 明火像素: 真明火(含边) / 蜡烛 / 别处": [int((is_flame & near_heaps).sum()),
                                  int((is_flame & (lab == K["南瓜灯"])).sum()),
                                  int((is_flame & ~near_heaps & (lab != K["南瓜灯"])).sum())],
    "识别 明火像素里有多少落在炭火上": int((is_flame & m2).sum()),
    "识别 热非明火像素: 真炭火(含边) / 烟囱 / 别处": [int((is_hot_noflame & near_heaps).sum()),
                                     int((is_hot_noflame & (lab == K["鬼屋"])).sum()),
                                     int((is_hot_noflame & ~near_heaps & (lab != K["鬼屋"])).sum())],
    "识别 炭火像素里有多少被认成明火": int((is_flame & m2).sum()),
    "识别 鬼火: 每团找到的比例": wisp_hit,
    "识别 鬼火: 离鬼火 8 px 以外的误报像素": int((is_ghostfire & ~near_gas).sum()),
}
print(json.dumps(nums, ensure_ascii=False, indent=1))


# %% 4. Save the cube (MASTER chunk layout) and the author's 0-255 band images
def stretch_u8(img):
    v = img[img > 0]
    p2, p98 = np.percentile(v, (2, 98))
    return np.clip((img - p2) / (p98 - p2) * 255.0, 0, 255).astype(np.uint8)


OUT.mkdir(parents=True, exist_ok=True)
(OUT / "bands").mkdir(exist_ok=True)
Image.fromarray(stretch_u8(BB)).save(OUT / "bands" / "broadband.png")
for i in range(12):
    Image.fromarray(stretch_u8(X[..., i])).save(OUT / "bands" / f"scene_Band_{i + 1:02d}.png")
with h5py.File(OUT / "ghost_camera_scene.h5", "w") as h:
    h.create_dataset("gt_cube", data=X, compression="gzip")
    h.create_dataset("wavelengths", data=WL.astype(np.float32))
    h.create_dataset("labels", data=lab, compression="gzip")
    h.attrs["kinds"] = json.dumps(KINDS, ensure_ascii=False)
(OUT / "numbers.json").write_text(json.dumps(nums, ensure_ascii=False, indent=1), encoding="utf-8")

# %% 5. One figure
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
G = stretch_u8(BB)
fig = plt.figure(figsize=(16, 15.5))
gs = fig.add_gridspec(3, 6, height_ratios=[1.55, 1.0, 0.62], hspace=0.22, wspace=0.25)


def base(ax, title, dim=1.0):
    ax.imshow(G * dim, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(title, fontsize=13)
    ax.set_xticks([]); ax.set_yticks([])


def center(mask):
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.min()


def tag(ax, x, y, text, color):
    ax.text(x, y, text, color=color, fontsize=12, ha="center", va="bottom", weight="bold",
            bbox=dict(fc="black", ec=color, alpha=0.75, pad=2))


# row 1 left: an ordinary thermal camera
ax = fig.add_subplot(gs[0, 0:3])
base(ax, "普通热像仪（3-5 µm 宽波段）")
x1, y1 = center(m1); x2, y2 = center(m2); xg, yg = center(gtrue)
tag(ax, x1, y1 - 6, "热点 ?", "#ffffff")
tag(ax, x2, y2 - 6, "热点 ?", "#ffffff")
ax.text(xg, yg + 40, "（这里有鬼火，看不见）", color="#bbbbbb", fontsize=11, ha="center")
ax.text(256, 505, f"两堆火一样亮（{nums['宽波段 ①/②']:.3f}）：分不出哪堆是明火", color="white",
        fontsize=11, ha="center", va="bottom", bbox=dict(fc="black", alpha=0.6, ec="none"))

# row 1 right: the ghost thermal camera
ax = fig.add_subplot(gs[0, 3:6])
base(ax, "幽灵热像仪（12 个波段）认出的", dim=0.75)
ov = np.zeros((N, N, 4))
ov[is_flame] = (1.0, 0.15, 0.15, 0.95)
ov[is_hot_noflame] = (0.2, 0.6, 1.0, 0.95)
ov[is_ghostfire] = (0.2, 1.0, 0.3, 0.6)
ax.imshow(ov, interpolation="nearest")
tag(ax, x1, y1 - 6, f"明火 {nums['颜色温度 ① ② 烟囱 K'][0]} K", "#ff4040")
tag(ax, x2, y2 - 6, f"炭火 {nums['颜色温度 ① ② 烟囱 K'][1]} K", "#40a0ff")
tag(ax, xg, yg - 6, "鬼火（沼气）", "#40ff60")
hx, hy = center((lab == K["鬼屋"]) & hot)
tag(ax, hx, hy - 6, f"烟囱 {nums['颜色温度 ① ② 烟囱 K'][2]} K，不是火", "#40a0ff")
ax.text(256, 505, "南瓜灯里的蜡烛也被认成明火（它就是明火）", color="white", fontsize=11,
        ha="center", va="bottom", bbox=dict(fc="black", alpha=0.6, ec="none"))

# row 2: the three index maps
def index_map(ax, val, mask, vmin, vmax, cmap, title, unit):
    base(ax, title, dim=0.45)
    im = ax.imshow(np.ma.masked_where(~mask, val), cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(unit, fontsize=10)
    ax.title.set_fontsize(12)


index_map(fig.add_subplot(gs[1, 0:2]), flame_idx, hot, -0.1, 0.3, "coolwarm",
          "明火指数：4.18 µm 鼓起多少（热的地方）", "ln 比值")
index_map(fig.add_subplot(gs[1, 2:4]), T_colour, hot, 400, 1400, "inferno",
          "颜色温度：3.90 / 4.97 µm（热的地方）", "K")
index_map(fig.add_subplot(gs[1, 4:6]), np.clip(ghost_idx, 0, None), ~hot, 0, 10, "viridis",
          "鬼火指数：只有 3.28、3.44 µm 变亮", "倍（背景起伏）")

# row 3: why — the spectra
ax = fig.add_subplot(gs[2, 0:3])
s1, s2 = X[core1].mean(0), X[core2].mean(0)
ax.plot(WL, s1, "o-", color="#e03030", label="明火")
ax.plot(WL, s2, "s-", color="#2f80ff", label="炭火")
ax.axvspan(4.12, 4.24, color="#e03030", alpha=0.12)
ax.set_xlabel("波长 (µm)"); ax.set_ylabel("辐亮度 W/(m²·sr·µm)")
ax.set_title("两堆火：12 个波段加起来一样，形状不同", fontsize=12)
ax.legend(); ax.grid(alpha=0.3)
ax = fig.add_subplot(gs[2, 3:6])
ax.axhline(0, color="gray", lw=0.8)
ax.plot(WL, (X[gtrue] / X0[gtrue]).mean(0) * 100 - 100, "o-", color="#2ca02c")
ax.axvspan(3.2, 3.36, color="#2ca02c", alpha=0.12)
ax.set_xlabel("波长 (µm)"); ax.set_ylabel("变亮 %")
ax.set_title(f"鬼火：只有 3.28 µm 变亮 {nums['鬼火 3.28um 变化 %']:.1f}%，宽波段只变 "
             f"{nums['鬼火 宽波段变化 %']:.2f}%", fontsize=12)
ax.grid(alpha=0.3)
fig.text(0.5, 0.005, "指数用真实 12 个波段算（还没经过超表面压缩和 SRNet 还原）。温度、气体吸收等是假设值。",
         ha="center", fontsize=10, color="#555555")
fig.savefig(OUT / "ghost_camera_scene.png", dpi=80, bbox_inches="tight")
print("saved", OUT / "ghost_camera_scene.png")
