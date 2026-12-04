"""Night scenes in the style of the fixed demo scene, with every layout number as a parameter.

The scene recipe is scripts/demo_ghost_camera_scene.py (build), unchanged; only its constants moved
into a parameter dict. FIXED reproduces data/demo_ghost_camera/ghost_camera_scene.h5 bit for bit
(checked in scripts/make_night_dataset.py), so every variant follows the same standard:
night, 512 x 512 x 12, ① flaming fire and ② embers with equal broadband pixel by pixel,
③ swamp gas (CH4) against the night sky, plus graves, ghost, pumpkins, house, woods, bats.
sample(seed) draws a new layout; the RNG call order of build() is the same as the original.
"""
from __future__ import annotations

import copy

import numpy as np

from .haunted import _BAT, _down, _fft_gauss, _poly, _pumpkin, _tomb, bt, planck, wavelengths  # noqa: F401

N, SS = 512, 4
IFOV = 2.0e-3
WL = wavelengths()
EPS_SKY_Z = np.array([0.30, 0.22, 0.14, 0.10, 0.10, 0.14, 0.60, 0.45, 0.28, 0.28, 0.32, 0.45])
D_EQ = np.array([2000.0] * 6 + [8000.0, 8000.0] + [2000.0] * 4)
GAS_FLAME = {6: 0.25, 7: 0.14, 11: 0.04}
KINDS = ["背景", "明火", "炭火", "鬼火", "墓碑", "幽灵", "南瓜灯", "蝙蝠", "鬼屋"]
K = {n: i for i, n in enumerate(KINDS)}
CH4_RATIO = 0.48  # band-2 / band-1 absorption, as in the fixed scene (0.12 / 0.25)

FIXED = {
    "seed": 1031, "T_air": 284.0, "H0": 210, "H_cam": 0.9, "A_ch4": (0.25, 0.12),
    "path": {"x0": -1.8, "d0": 1.6},
    "woods": {"d": 120.0, "c0": 270.0, "dir": 1, "H": (8, 14)},
    "house": {"d": 45.0, "c": 330.0, "W": 9.0, "Hw": 5.0, "Hr": 3.0, "uc": 0.28, "T_flue": 420.0,
              "lit": [[True, False, True], [True, True, False]]},
    "tombs": [(12.0, 28, 0.6, 0.9, False), (11.5, 95, 0.5, 0.8, True), (11.0, 165, 0.55, 1.0, False),
              (12.5, 225, 0.5, 0.8, False), (9.5, 58, 0.5, 0.75, False), (9.0, 130, 0.45, 0.8, True),
              (9.5, 200, 0.55, 0.7, False)],
    "wisps": [(7.5, 62, 1.45, 0.6, 1.1), (7.5, 140, 1.7, 0.55, 1.0), (7.5, 212, 1.4, 0.5, 0.9)],
    "ghost": {"d": 7.0, "c": 455.0, "dT": 17},
    "heaps": {"d": 4.5, "W": 0.7, "H": 0.35, "c_flame": 250.0, "c_ember": 360.0, "f": 0.4,
              "T_coal": 850.0, "T_ash": 480.0, "rho": 0.8, "eps4": 0.35, "T_flame": 1150.0, "gas": 1.0},
    "pumpkins": [(3.3, 70.0), (3.6, 145.0), (3.2, 470.0)],
    "bats": [(10.0, 60, 120, 0.35), (12.0, 95, 300, 0.3), (9.0, 40, 400, 0.4), (14.0, 80, 480, 0.3)],
}


def tau(d):
    d = np.asarray(d, dtype=np.float64)[..., None]
    return 1.0 - np.clip(EPS_SKY_Z * np.sqrt(np.clip(d, 0, None) / D_EQ), 0, 0.98)


def sky_eps(elev):
    m = 1.0 / np.sin(np.clip(np.asarray(elev, dtype=np.float64), 0.02, np.pi / 2))[..., None]
    return 1.0 - (1.0 - EPS_SKY_Z) ** m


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


def build(p: dict, with_gas: bool = True):
    """(X float32 (512, 512, 12), labels, instances, objects, extra). Same p, same scene."""
    T_AIR, H0, H_CAM = p["T_air"], p["H0"], p["H_cam"]
    T_ATM, T_GAS = T_AIR - 6.0, T_AIR
    A_CH4 = np.zeros(12); A_CH4[0], A_CH4[1] = p["A_ch4"]
    B_AIR = planck(T_AIR)
    L_DOWN = sky_eps(0.6) * planck(T_ATM)
    L_ENV = 0.5 * L_DOWN + 0.5 * planck(T_AIR - 2)

    def cam(Ls, d):
        t = tau(d)
        return t * Ls + (1 - t) * B_AIR

    def base_row(d):
        return H0 + np.arctan(H_CAM / d) / IFOV

    rng = np.random.default_rng(p["seed"])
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
    # -- ground: grass, soil patches, a stone path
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
    hs, pa = p["house"], p["path"]
    if hs is not None:
        D_end, C_end = hs["d"], hs["c"]
    else:
        D_end, C_end = pa["d_end"], pa["c_end"]
    x_door = (C_end - N / 2) * IFOV * D_end
    b = (x_door - pa["x0"]) / (D_end - pa["d0"])
    path = (np.abs(Xm - (pa["x0"] + b * (D - pa["d0"]))) < 0.6) & (D < D_end)
    soil = z[0] > 0.9
    Tg = np.where(path, T_AIR + 1.0, np.where(soil, T_AIR - 1.0, T_AIR - 3.5)) + 0.6 * z[1]
    Eg = np.select([path, soil], [0.90, 0.94], 0.97)
    X[H0:] = cam(Eg[..., None] * planck(Tg) + (1 - Eg[..., None]) * L_DOWN, D)

    # -- woods (on one side, so the graves keep open sky behind them)
    wd = p["woods"]
    if wd is not None:
        d_t = wd["d"]
        s = IFOV * d_t
        x_m = (cols - N / 2) * s
        prof = np.zeros(N)
        for lam_t, amp_t in ((rng.uniform(15, 40), 0.30), (rng.uniform(5, 12), 0.18), (rng.uniform(1, 3), 0.06)):
            for _ in range(3):
                prof += amp_t / 3 * np.cos(2 * np.pi * x_m / (lam_t * rng.uniform(0.7, 1.4)) + rng.uniform(0, 6.3))
        ramp = np.clip((cols - wd["c0"]) / 40, 0, 1) if wd["dir"] > 0 else np.clip((wd["c0"] - cols) / 40, 0, 1)
        Ht = rng.uniform(*wd["H"]) * np.clip(1 + prof, 0.3, None) * ramp
        top = base_row(d_t) - Ht / s
        a_t = np.clip(rows[:, None] - top[None, :] + 0.5, 0, 1) * (rows[:, None] < base_row(d_t))
        opaque((slice(0, N), slice(0, N)), a_t, T_AIR - 0.5 + 0.4 * noise((N, N), 1.5), 0.97, d_t)

    # -- haunted house with lit windows and a hot chimney flue (hot, but not a fire)
    if hs is not None:
        iid = new("鬼屋")
        d = hs["d"]
        s = IFOV * d
        W, Hw, Hr = hs["W"], hs["Hw"], hs["Hr"]
        Wp, Hwp, Hrp = W / s, Hw / s, Hr / s
        rb = base_row(d)
        Htot = Hwp + Hrp + 2.0 / s
        cy = rb - Htot / 2
        sl, hw, u, v = window(cy, hs["c"], max(0.6 * Wp, Htot / 2) + 2)
        vb = rb - cy
        ve = vb - Hwp
        ov = 0.06 * Wp
        opaque(sl, _down((np.abs(u) < Wp / 2) & (v < vb) & (v >= ve), hw), T_AIR + 4, 0.9, d, "鬼屋", iid)
        uc = hs["uc"] * Wp
        v_roof = ve - Hrp * (1 - abs(uc) / (Wp / 2 + ov))
        top_s = v_roof - 1.2 / s
        opaque(sl, _down((np.abs(u - uc) < 0.35 / s) & (v > top_s) & (v < v_roof + 0.3 / s), hw),
               T_AIR + 10, 0.92, d, "鬼屋", iid)
        opaque(sl, _down(_poly(u, v, [(-Wp / 2 - ov, ve), (Wp / 2 + ov, ve), (0, ve - Hrp)]), hw),
               T_AIR - 1.5, 0.9, d, "鬼屋", iid)
        opaque(sl, _down((np.abs(u - uc) < 0.12 / s) & (v > top_s - 0.5 / s) & (v <= top_s), hw),
               hs["T_flue"], 0.85, d, "鬼屋", iid)
        fh = Hwp / 2
        lit = hs["lit"]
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
    for d, c, w, h, cross in sorted(p["tombs"], key=lambda t: -t[0]):
        iid = new("墓碑")
        s = IFOV * d
        wp, hp = w / s, h / s
        sl, hw, u, v = window(base_row(d) - hp / 2, c, 0.75 * max(wp, hp) + 1)
        opaque(sl, _down(_tomb(u, v, wp, hp, cross)["tomb"], hw), T_AIR + rng.uniform(1, 3),
               0.91, d, "墓碑", iid)

    # -- ③ ghost fire: swamp gas above the graves, against the night sky
    wisps = []
    for d, c, y_m, wm, hm in p["wisps"]:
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
    gh = p["ghost"]
    if gh is not None:
        iid = new("幽灵")
        d, cx = gh["d"], gh["c"]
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
        opaque(sl, _down(full & ~holes, hw), T_AIR + gh["dT"], 0.9, d, "幽灵", iid)
        opaque(sl, _down(holes, hw), 306.0, 0.98, d, "幽灵", iid)

    # -- ① flaming fire and ② embers: same heap shape, same broadband per pixel
    hp_ = p["heaps"]
    d = hp_["d"]
    s = IFOV * d
    Wp, Hp, rb = hp_["W"] / s, hp_["H"] / s, base_row(d)
    heaps = {}
    for name, cx in (("明火", hp_["c_flame"]), ("炭火", hp_["c_ember"])):
        sl, hw, u, v = window(rb - Hp / 2, cx, max(Wp / 2, Hp / 2) + 2)
        uu = 2 * u / Wp
        topm = Hp * np.sqrt(np.clip(1 - uu**2, 0, 1)) * (1 + 0.1 * np.cos(3 * np.pi * uu))
        heaps[name] = (sl, hw, _down((np.abs(uu) < 1) & (v < Hp / 2) & (v > Hp / 2 - topm), hw))
    sl1, hw, a1 = heaps["明火"]
    f = np.clip(hp_["f"] + 0.08 * noise(hw, 1.5), 0, 1)[..., None]
    L_bed = 0.9 * (f * planck(hp_["T_coal"]) + (1 - f) * planck(hp_["T_ash"])) + 0.1 * L_ENV
    rho = np.clip(hp_["rho"] + 0.06 * noise(hw, 1.2), 0.3, 1.0)[..., None]
    e = 1 - (1 - flame_eps(hp_["eps4"], hp_["gas"])) ** rho
    L1 = cam((1 - e) * L_bed + e * planck(hp_["T_flame"] + 10 * noise(hw, 1.5)), d)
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
    for d, cx in sorted(p["pumpkins"], key=lambda t: -t[0]):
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
    for d, r_, c, span in p["bats"]:
        iid = new("蝙蝠")
        S = span / (IFOV * d)
        sl, hw, u, v = window(r_, c, 0.6 * S + 1)
        ang = rng.normal(0, 0.3)
        ca, sa = np.cos(ang), np.sin(ang)
        m = _poly((ca * u + sa * v) / S, (-sa * u + ca * v) / S, _BAT)
        opaque(sl, _down(m, hw), T_AIR + rng.uniform(8, 18), 0.95, d, "蝙蝠", iid)

    return X.astype(np.float32), lab, inst, objs, extra


# ---------------------------------------------------------------- new layouts
def _free(intervals, lo, hi, width, rng, tries=200):
    """A centre in [lo, hi] whose [c - width/2, c + width/2] misses every interval."""
    for _ in range(tries):
        c = rng.uniform(lo, hi)
        if all(c + width / 2 < a or c - width / 2 > b for a, b in intervals):
            return c
    return None


def sample(seed: int, version: int = 2) -> dict:
    """A new layout drawn from ranges around FIXED. Graves and ghost fire on one side, woods and
    house on the other; mirrored at random. Returns None if the layout could not be placed.
    version 2 keeps the two heaps about as big as in FIXED (fire under 2% of the pixels, so the
    author's 2%-98% stretch still shows the rest of the scene); version 1 allowed bigger heaps."""
    r = np.random.default_rng(seed)
    p = copy.deepcopy(FIXED)
    p["seed"] = int(seed)
    p["T_air"] = float(r.uniform(278, 290))
    p["H0"] = int(r.integers(190, 231))
    p["H_cam"] = float(r.uniform(0.8, 1.1))
    a1 = float(r.uniform(0.20, 0.32))
    p["A_ch4"] = (a1, CH4_RATIO * a1)
    H0, Hc = p["H0"], p["H_cam"]
    side = 1 if r.random() < 0.5 else -1          # +1: graves on the left, as in FIXED

    def mx(c):                                     # mirror a column when the graves go right
        return float(c) if side > 0 else float(N - c)

    # woods and house on the right (before mirroring); they bound the open sky on the left
    c0 = float(r.uniform(255, 330))
    p["woods"] = None if r.random() < 0.15 else {"d": float(r.uniform(80, 200)), "c0": mx(c0), "dir": side, "H": (8, 14)}
    sky_right = c0 if p["woods"] is not None else N - 20.0
    if r.random() < 0.8:
        d = float(r.uniform(35, 60))
        W = float(r.uniform(7, 11))
        Wp = W / (IFOV * d)
        c = float(r.uniform(max(300, 0.6 * Wp + 230), min(440, N - 0.6 * Wp - 2)))
        p["house"] = {"d": d, "c": mx(c), "W": W, "Hw": float(r.uniform(4.2, 6.0)), "Hr": float(r.uniform(2.5, 3.5)),
                      "uc": float(r.choice([-1, 1]) * r.uniform(0.2, 0.32)), "T_flue": float(r.uniform(410, 450)),
                      "lit": [[bool(r.random() < 0.7) for _ in range(3)] for _ in range(2)]}
        p["path"] = {"x0": float(r.uniform(-2.5, -1.0) * side), "d0": 1.6}
        sky_right = min(sky_right, c - 0.6 * Wp - 2)
    else:
        p["house"] = None
        p["path"] = {"x0": float(r.uniform(-2.5, -1.0) * side), "d0": 1.6,
                     "d_end": float(r.uniform(30, 60)), "c_end": mx(r.uniform(260, 420))}
    if sky_right < 170:
        return None
    # graves: 4-9 stones, left part of the image
    tombs = []
    for _ in range(int(r.integers(4, 10))):
        tombs.append((float(r.uniform(8.5, 13.0)), mx(r.uniform(15, sky_right - 15)), float(r.uniform(0.4, 0.65)),
                      float(r.uniform(0.6, 1.05)), bool(r.random() < 0.3)))
    p["tombs"] = tombs
    # ghost fire: 2-4 wisps above the graves, apart, fully above the horizon, open sky behind
    wisps, used = [], []
    for _ in range(int(r.integers(2, 5))):
        for _try in range(100):
            d = float(r.uniform(6.5, 9.5)); s = IFOV * d
            wm, hm = float(r.uniform(0.42, 0.65)), float(r.uniform(0.75, 1.15))
            y_m = float(Hc + r.uniform(0.45, 1.0))
            R = 1.6 * max(wm / 2 / s, hm / 2 / s)
            cyw = H0 + (Hc - y_m) / s
            c = float(r.uniform(R + 3, sky_right - R - 3)) if sky_right - R - 3 > R + 3 else None
            if c is None or cyw + R > H0 - 2 or cyw - R < 3:
                continue
            if any(abs(c - c2) < (R + R2) * 0.8 for c2, _, R2 in used):
                continue
            used.append((c, cyw, R))
            wisps.append((d, mx(c), y_m, wm, hm))
            break
    if len(wisps) < 2:
        return None
    p["wisps"] = wisps
    gas_cols = [(mx(c) - R, mx(c) + R) if side > 0 else (mx(c) - R, mx(c) + R) for c, _, R in used]
    # ① ② heaps in the middle; integer centres so both windows have the same size
    hp = p["heaps"]
    d_lo, w_hi, h_hi = (3.8, 0.85, 0.42) if version == 1 else (4.3, 0.75, 0.38)
    hp.update({"d": float(r.uniform(d_lo, 6.0)), "W": float(r.uniform(0.55, w_hi)), "H": float(r.uniform(0.28, h_hi)),
               "f": float(r.uniform(0.3, 0.5)), "T_coal": float(r.uniform(780, 920)), "T_ash": float(r.uniform(430, 520)),
               "rho": float(r.uniform(0.7, 0.9)), "eps4": float(r.uniform(0.25, 0.45)),
               "T_flame": float(r.uniform(1050, 1250)), "gas": float(r.uniform(0.7, 1.3))})
    s = IFOV * hp["d"]
    Wp = hp["W"] / s
    R = max(Wp / 2, hp["H"] / s / 2) + 2
    for _try in range(100):
        c1 = float(np.round(r.uniform(150, 362)))
        c2 = float(np.round(c1 + (Wp + r.uniform(20, 60)) * (1 if r.random() < 0.5 else -1)))
        if R + 2 < min(c1, c2) and max(c1, c2) < N - R - 2:
            break
    else:
        return None
    hp["c_flame"], hp["c_ember"] = c1, c2
    taken = [(min(c1, c2) - R - 4, max(c1, c2) + R + 4)]
    # ghost (person): off the heaps and off the ghost fire, sometimes absent
    if r.random() < 0.85:
        d = float(r.uniform(5.5, 9.0))
        S = 1.7 / 0.88 / (IFOV * d)
        c = _free(taken + gas_cols, 0.35 * S, N - 0.35 * S, 0.6 * S + 4, r)
        p["ghost"] = None if c is None else {"d": d, "c": float(c), "dT": float(r.uniform(13, 20))}
    else:
        p["ghost"] = None
    # pumpkins in front, off the heaps
    pumps = []
    for _ in range(int(r.integers(1, 5))):
        d = float(r.uniform(2.8, 4.0))
        w = 1.4 * 0.44 / (IFOV * d) + 4
        c = _free(taken, w / 2, N - w / 2, w, r)
        if c is not None:
            pumps.append((d, float(c)))
            taken.append((c - w / 2, c + w / 2))
    p["pumpkins"] = pumps
    # bats in the sky, not over the ghost fire
    bats = []
    for _ in range(int(r.integers(2, 6))):
        for _try in range(50):
            d = float(r.uniform(8, 15)); S = 0.42 / (IFOV * d)
            rr, cc = float(r.uniform(25, max(30, H0 - 70))), float(r.uniform(20, N - 20))
            if all(abs(cc - mx(c)) > R2 + S or abs(rr - cy) > R2 + S for c, cy, R2 in used):
                bats.append((d, rr, cc, float(r.uniform(0.28, 0.42))))
                break
    p["bats"] = bats
    return p
