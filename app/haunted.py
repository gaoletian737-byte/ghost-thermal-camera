"""Haunted thermal scenes: 512 x 512 x 12 MWIR radiance cubes with labelled targets.

Background follows MASTER band statistics (app/master_stats.json, from scripts/master_stats.py):
  * land-cover patches drawn from the 8 MASTER spectral classes, each with its share,
    mean spectrum and 12 x 12 covariance;
  * texture from power-law fields with the MASTER slope (P(f) ~ f^-beta, beta ~ 2.56).
  Shares, class means and class covariances together fix each band's mean and variance
  (law of total variance), so the background reproduces MASTER band levels.
Targets:
  * objects   L = eps * B(T) + (1 - eps) * L_bg,  T = local ambient + dT,
              ambient = brightness temperature at 5.12 um of the background;
  * fire      L = p * B(T_f) + (1 - p) * L_bg,  T_f from fits to the 25 real MASTER fire
              pixels, peak radiance scaled to the real fire's 4.06 um peak.
Simplifications: band-centre Planck (no spectral response), no atmosphere, no camera model.
Every scene is drawn at full resolution; nothing is subsampled or skip-sampled.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath

STATS_PATH = Path(__file__).resolve().parent / "master_stats.json"
LABELS = ("background", "fire", "pumpkin", "ghost", "tombstone", "house", "window", "bat")
LID = {name: i for i, name in enumerate(LABELS)}
SIDE = 512
SS = 4  # supersampling per pixel side, for anti-aliased object edges
H_P, C_L, K_B = 6.62607015e-34, 2.99792458e8, 1.380649e-23


# ---------------------------------------------------------------- physics
@lru_cache(maxsize=1)
def stats() -> dict:
    return json.loads(STATS_PATH.read_text())


def wavelengths() -> np.ndarray:
    return np.array(stats()["wavelengths_um"], dtype=np.float64)


def planck(T) -> np.ndarray:
    """Band-centre Planck radiance, W m^-2 sr^-1 um^-1. T (...) -> (..., 12)."""
    lam = wavelengths() * 1e-6
    T = np.asarray(T, dtype=np.float64)[..., None]
    return 2 * H_P * C_L**2 / lam**5 / np.expm1(H_P * C_L / (lam * K_B * T)) * 1e-6


def bt(L: np.ndarray, k: int) -> np.ndarray:
    """Brightness temperature (K) of band k radiance."""
    lam = wavelengths()[k] * 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.where(L > 0, L * 1e6, np.nan)
        return (H_P * C_L / K_B) / (lam * np.log(2 * H_P * C_L**2 / (L * lam**5) + 1.0))


def fire_rule(X: np.ndarray) -> np.ndarray:
    """Author's fire test: T(4.06 um) > 360 K and T(4.06) - T(5.12) > 15 K."""
    T4, T11 = bt(X[..., 5], 5), bt(X[..., 11], 11)
    with np.errstate(invalid="ignore"):
        return (T4 > 360) & (T4 - T11 > 15)


# ---------------------------------------------------------------- background
def _fft_gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Periodic Gaussian blur over the last two axes."""
    n0, n1 = a.shape[-2:]
    fy = np.fft.fftfreq(n0)[:, None]
    fx = np.fft.rfftfreq(n1)[None, :]
    g = np.exp(-2 * np.pi**2 * sigma**2 * (fy**2 + fx**2))
    return np.fft.irfft2(np.fft.rfft2(a) * g, s=(n0, n1))


def power_fields(k: int, n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """k zero-mean, unit-variance fields with radial spectrum P(f) ~ f^-beta. (k, n, n)."""
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    f = np.hypot(fy, fx)
    f[0, 0] = np.inf
    amp = f ** (-beta / 2)
    spec = (rng.normal(size=(k, n, n // 2 + 1)) + 1j * rng.normal(size=(k, n, n // 2 + 1))) * amp
    z = np.fft.irfft2(spec, s=(n, n))
    z -= z.mean(axis=(1, 2), keepdims=True)
    z /= z.std(axis=(1, 2), keepdims=True)
    return z


def landcover(n: int, shares: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Patch map of len(shares) classes whose area fractions match `shares`."""
    K = len(shares)
    g = _fft_gauss(rng.normal(size=(K, n, n)), rng.uniform(10, 36))
    g /= g.std(axis=(1, 2), keepdims=True)
    b = np.zeros(K)
    for _ in range(40):
        lab = np.argmax(g + b[:, None, None], axis=0)
        frac = np.bincount(lab.ravel(), minlength=K) / lab.size
        b += 0.5 * (np.log(shares + 1e-4) - np.log(frac + 1e-4))
    return np.argmax(g + b[:, None, None], axis=0)


def _path(n: int, rng: np.random.Generator) -> np.ndarray:
    """A winding footpath, 2-5 px wide, as a boolean mask."""
    m = np.zeros((n, n), bool)
    y, x = rng.uniform(0, n), 0.0
    ang = rng.uniform(-0.5, 0.5)
    if rng.random() < 0.5:  # start from the top edge instead
        y, x, ang = 0.0, rng.uniform(0, n), np.pi / 2 + rng.uniform(-0.5, 0.5)
    r = rng.uniform(1.0, 2.5)
    yy, xx = np.mgrid[-3:4, -3:4]
    disk = yy**2 + xx**2 <= r**2
    for _ in range(int(2 * n)):
        ang += rng.normal(0, 0.06)
        y += np.sin(ang)
        x += np.cos(ang)
        if not (0 <= y < n and 0 <= x < n):
            break
        iy, ix = int(y), int(x)
        y0, x0 = max(iy - 3, 0), max(ix - 3, 0)
        y1, x1 = min(iy + 4, n), min(ix + 4, n)
        m[y0:y1, x0:x1] |= disk[y0 - iy + 3:y1 - iy + 3, x0 - ix + 3:x1 - ix + 3]
    return m


def background(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(X (n, n, 12) radiance, land-cover map (n, n))."""
    st = stats()
    cls = st["classes"]
    K = len(cls)
    shares = rng.dirichlet(np.array([c["share"] for c in cls]) * 30)
    lab = landcover(n, shares, rng)
    for _ in range(rng.integers(0, 3)):
        lab[_path(n, rng)] = K - 1  # paths use the warmest class (bare ground / asphalt)
    W = np.stack([(lab == c).astype(np.float64) for c in range(K)])
    W = _fft_gauss(W, 0.7)  # mixed pixels at patch edges
    W = np.clip(W, 0, None)
    W /= W.sum(0, keepdims=True)
    beta = st["texture_beta"][0] + rng.normal(0, st["texture_beta"][1])
    z = np.moveaxis(power_fields(12, n, beta, rng), 0, -1)  # (n, n, 12)
    X = np.zeros((n, n, 12))
    for c in range(K):
        cov = np.array(cls[c]["cov"])
        L = np.linalg.cholesky(cov + 1e-6 * np.trace(cov) / 12 * np.eye(12))
        X += W[c][..., None] * (np.array(cls[c]["mean"]) + z @ L.T)
    return np.clip(X, 0, None), lab


# ---------------------------------------------------------------- shapes
def _window(n, cy, cx, R, ang):
    y0, y1 = max(int(cy - R), 0), min(int(cy + R) + 2, n)
    x0, x1 = max(int(cx - R), 0), min(int(cx + R) + 2, n)
    ys = y0 + (np.arange((y1 - y0) * SS) + 0.5) / SS
    xs = x0 + (np.arange((x1 - x0) * SS) + 0.5) / SS
    PY, PX = np.meshgrid(ys, xs, indexing="ij")
    dy, dx = PY - cy, PX - cx
    c, s = np.cos(ang), np.sin(ang)
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (slice(y0, y1), slice(x0, x1)), (y1 - y0, x1 - x0), u, v


def _down(mask: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    return mask.reshape(h, SS, w, SS).mean(axis=(1, 3))


def _poly(u, v, verts) -> np.ndarray:
    pts = np.column_stack([u.ravel(), v.ravel()])
    return MPath(np.asarray(verts)).contains_points(pts).reshape(u.shape)


def _ghost(u, v, s):
    head = u**2 + (v + 0.15 * s) ** 2 < (0.3 * s) ** 2
    body = (np.abs(u) < 0.3 * s) & (v > -0.15 * s) & (
        v < 0.36 * s + 0.07 * s * np.cos(u / (0.3 * s) * 2.5 * np.pi))
    eyes = ((u - 0.11 * s) ** 2 + (v + 0.2 * s) ** 2 < (0.055 * s) ** 2) | (
        (u + 0.11 * s) ** 2 + (v + 0.2 * s) ** 2 < (0.055 * s) ** 2)
    mouth = u**2 + (v + 0.02 * s) ** 2 < (0.065 * s) ** 2
    return {"ghost": (head | body) & ~eyes & ~mouth}


def _pumpkin(u, v, r):
    body = (u / (1.15 * r)) ** 2 + (v / r) ** 2 < 1
    eyes = _poly(u, v, [(-0.55 * r, -0.12 * r), (-0.18 * r, -0.12 * r), (-0.36 * r, -0.48 * r)]) | \
        _poly(u, v, [(0.55 * r, -0.12 * r), (0.18 * r, -0.12 * r), (0.36 * r, -0.48 * r)])
    nose = _poly(u, v, [(-0.09 * r, 0.08 * r), (0.09 * r, 0.08 * r), (0, -0.1 * r)])
    mouth = ((u / (0.62 * r)) ** 2 + ((v - 0.22 * r) / (0.34 * r)) ** 2 < 1) & ~(
        (u / (0.62 * r)) ** 2 + ((v - 0.06 * r) / (0.34 * r)) ** 2 < 1)
    face = body & (eyes | nose | mouth)
    stem = (np.abs(u) < 0.13 * r) & (v > -1.25 * r) & (v < -0.85 * r)
    return {"skin": body & ~face, "face": face, "stem": stem}


def _tomb(u, v, w, h, cross):
    if cross:
        m = ((np.abs(u) < 0.18 * w) & (np.abs(v) < h / 2)) | (
            (np.abs(v + 0.2 * h) < 0.15 * h) & (np.abs(u) < w / 2))
    else:
        m = ((np.abs(u) < w / 2) & (v > -h / 2 + w / 2) & (v < h / 2)) | (
            u**2 + (v + h / 2 - w / 2) ** 2 < (w / 2) ** 2)
    return {"tomb": m}


_BAT = np.array([(-0.5, 0), (-0.35, -0.25), (-0.2, -0.1), (-0.08, -0.22), (0, -0.12),
                 (0.08, -0.22), (0.2, -0.1), (0.35, -0.25), (0.5, 0), (0.3, 0.05),
                 (0.15, 0.18), (0, 0.05), (-0.15, 0.18), (-0.3, 0.05)])


# ---------------------------------------------------------------- scene
@dataclass
class HauntedScene:
    X: np.ndarray          # (n, n, 12) float32 radiance, W m^-2 sr^-1 um^-1
    labels: np.ndarray     # (n, n) uint8, index into LABELS
    landcover: np.ndarray  # (n, n) uint8, MASTER spectral class
    objects: list = field(default_factory=list)


class _Painter:
    def __init__(self, X, rng):
        self.X, self.rng, self.n = X, rng, X.shape[0]
        self.labels = np.zeros(X.shape[:2], np.uint8)
        self.occ = np.zeros(X.shape[:2], bool)
        T = bt(X[..., 11], 11)
        T = np.where(np.isfinite(T), T, np.nanmedian(T))
        self.T_amb = _fft_gauss(T, 3.0)
        self.objects: list[dict] = []

    def place(self, R, near=None, spread=60.0, overlap=False):
        n = self.n
        for _ in range(60):
            if near is None:
                cy, cx = self.rng.uniform(R + 2, n - R - 2, size=2)
            else:
                cy, cx = np.array(near) + self.rng.normal(0, spread, 2)
                if not (R + 2 <= cy <= n - R - 2 and R + 2 <= cx <= n - R - 2):
                    continue
            sl = (slice(int(cy - R), int(cy + R) + 1), slice(int(cx - R), int(cx + R) + 1))
            if overlap or not self.occ[sl].any():
                if not overlap:
                    self.occ[sl] = True
                return float(cy), float(cx)
        return None

    def emit(self, sl, a, dT, eps, label, alpha=1.0):
        """Blend an emissive part of coverage a at ambient + dT."""
        sub = self.X[sl]
        L_obj = eps * planck(self.T_amb[sl] + dT) + (1 - eps) * sub
        sub += (alpha * a)[..., None] * (L_obj - sub)
        if label is not None:
            self.labels[sl][a > 0.5] = LID[label]

    def hot(self, y, x, p, T, label):
        """Sub-pixel flame of area fraction p at temperature T in pixel (y, x)."""
        y, x = int(y), int(x)
        self.X[y, x] = (1 - p) * self.X[y, x] + p * planck(T)
        if label is not None:
            self.labels[y, x] = LID[label]

    # -- objects
    def ghost(self, cy, cx):
        r = self.rng
        s, ang = r.uniform(14, 40), r.normal(0, 0.35)
        sl, hw, u, v = _window(self.n, cy, cx, 0.6 * s, ang)
        a = _fft_gauss(_down(_ghost(u, v, s)["ghost"], hw), 0.6)
        dT, alpha = r.uniform(6, 14), r.uniform(0.6, 0.9)
        self.emit(sl, np.clip(a, 0, 1), dT, 0.96, "ghost", alpha)
        self.objects.append({"type": "ghost", "cy": cy, "cx": cx, "size": s, "dT": dT,
                             "alpha": alpha})

    def pumpkin(self, cy, cx, r_=None):
        r = self.rng
        rad = r_ or r.uniform(3.5, 9)
        sl, hw, u, v = _window(self.n, cy, cx, 1.4 * rad, r.normal(0, 0.2))
        parts = _pumpkin(u, v, rad)
        dT_skin, dT_face = r.uniform(1, 4), r.uniform(25, 45)
        self.emit(sl, _down(parts["skin"], hw), dT_skin, 0.95, "pumpkin")
        self.emit(sl, _down(parts["stem"], hw), -2.0, 0.95, "pumpkin")
        self.emit(sl, _down(parts["face"], hw), dT_face, 0.95, "pumpkin")
        p, T = r.uniform(3e-4, 2e-3), r.uniform(900, 1100)
        self.hot(cy, cx, p, T, "pumpkin")
        self.objects.append({"type": "pumpkin", "cy": cy, "cx": cx, "radius": rad,
                             "dT_face": dT_face, "candle_p": p, "candle_T": T})

    def graveyard(self):
        r = self.rng
        rows, cols = int(r.integers(2, 5)), int(r.integers(3, 7))
        w, h = r.uniform(4, 6), r.uniform(6, 10)
        dy, dx = h * r.uniform(1.8, 2.6), w * r.uniform(2.0, 3.0)
        R = 0.5 * np.hypot(rows * dy, cols * dx) + h
        c = self.place(R)
        if c is None:
            return
        ang = r.uniform(-0.6, 0.6)
        ca, sa = np.cos(ang), np.sin(ang)
        for i in range(rows):
            for j in range(cols):
                if r.random() < 0.12:
                    continue  # an empty plot
                oy, ox = (i - (rows - 1) / 2) * dy, (j - (cols - 1) / 2) * dx
                ty, tx = c[0] + ca * oy + sa * ox, c[1] - sa * oy + ca * ox
                cross = r.random() < 0.3
                sl, hw, u, v = _window(self.n, ty, tx, h, ang + r.normal(0, 0.08))
                dT = r.uniform(-9, -4)
                self.emit(sl, _down(_tomb(u, v, w, h, cross)["tomb"], hw), dT, 0.92, "tombstone")
        self.objects.append({"type": "graveyard", "cy": c[0], "cx": c[1], "rows": rows,
                             "cols": cols, "angle": ang})
        return c

    def house(self):
        r = self.rng
        s = r.uniform(28, 56)
        aspect = r.uniform(1.2, 1.8)
        c = self.place(0.75 * s * aspect)
        if c is None:
            return None
        ang = r.uniform(-0.8, 0.8)
        sl, hw, u, v = _window(self.n, c[0], c[1], 0.75 * s * aspect, ang)
        hw_u, hw_v = 0.5 * s * aspect, 0.5 * s
        roof_a = (np.abs(u) < hw_u) & (v < 0) & (v > -hw_v)
        roof_b = (np.abs(u) < hw_u) & (v >= 0) & (v < hw_v)
        self.emit(sl, _down(roof_a, hw), r.uniform(-6, -2), 0.9, "house")
        self.emit(sl, _down(roof_b, hw), r.uniform(-4, 0), 0.9, "house")
        k = int(r.integers(2, 7))
        wsz = 0.11 * s
        win = np.zeros_like(u, bool)
        for i in range(k):
            wu = (i - (k - 1) / 2) * hw_u * 1.6 / max(k - 1, 1)
            wv = (0.45 if i % 2 else -0.45) * hw_v
            win |= (np.abs(u - wu) < wsz / 2) & (np.abs(v - wv) < wsz / 2)
        self.emit(sl, _down(win, hw), r.uniform(20, 35), 0.95, "window")
        # chimney: a small hot opening near one end of the ridge
        cu = 0.7 * hw_u * (1 if r.random() < 0.5 else -1)
        ca, sa = np.cos(ang), np.sin(ang)
        hy, hx = c[0] + sa * cu, c[1] + ca * cu
        p, T = r.uniform(2e-3, 1e-2), r.uniform(650, 850)
        self.hot(hy, hx, p, T, "house")
        self.objects.append({"type": "house", "cy": c[0], "cx": c[1], "size": s,
                             "windows": k, "chimney_p": p, "chimney_T": T})
        return c

    def bat(self, cy, cx):
        r = self.rng
        s = r.uniform(5, 11)
        sl, hw, u, v = _window(self.n, cy, cx, 0.6 * s, r.normal(0, 0.4))
        a = _down(_poly(u / s, v / s, _BAT), hw)
        dT = r.uniform(6, 12)
        self.emit(sl, a, dT, 0.97, "bat")
        self.objects.append({"type": "bat", "cy": cy, "cx": cx, "size": s, "dT": dT})

    def fire(self, cy, cx):
        r = self.rng
        st = stats()["fire"]
        T_f = float(np.clip(r.choice(st["fit_T_K"]) + r.normal(0, 60), 700, 1400))
        sig = r.uniform(0.4, 1.1)  # sized so a fire flags ~5-60 px, like the real one (25 px)
        elong, ang = r.uniform(1, 2), r.uniform(0, np.pi)
        R = 4 * sig * elong
        sl, hw, u, v = _window(self.n, cy, cx, R, ang)
        uu, vv = _down(u, hw), _down(v, hw)  # pixel-centre coordinates
        d2 = (uu / (sig * elong)) ** 2 + (vv / sig) ** 2
        # warm burn scar around the flames
        self.emit(sl, np.exp(-d2 / 9), r.uniform(8, 25), 0.95, None)
        bg5 = float(self.X[int(cy), int(cx), 5])
        L_pk = r.uniform(0.15, 1.5) * st["spectra_max"][5]
        p_pk = float(np.clip((L_pk - bg5) / (planck(T_f)[5] - bg5), 1e-4, 0.3))
        p = p_pk * np.exp(-d2 / 2) * r.lognormal(0, 0.3, size=d2.shape)
        p = np.where(p >= 2e-4, np.clip(p, 0, 0.3), 0.0)
        T_pix = T_f + r.normal(0, 40, size=p.shape)
        sub = self.X[sl]
        sub[:] = (1 - p)[..., None] * sub + p[..., None] * planck(T_pix)
        self.labels[sl][p > 0] = LID["fire"]
        self.objects.append({"type": "fire", "cy": cy, "cx": cx, "T_K": T_f, "p_peak": p_pk,
                             "pixels": int((p > 0).sum())})


def make_scene(seed: int, n: int = SIDE) -> HauntedScene:
    """One haunted scene. Same seed, same scene."""
    rng = np.random.default_rng(seed)
    X, lab = background(n, rng)
    P = _Painter(X, rng)
    if rng.random() < 0.6:
        P.graveyard()
    home = P.house() if rng.random() < 0.5 else None
    patch = P.place(30) if rng.random() < 0.5 else None
    if patch is not None:  # a pumpkin patch
        P.occ[int(patch[0]) - 30:int(patch[0]) + 31, int(patch[1]) - 30:int(patch[1]) + 31] = False
        for _ in range(rng.integers(4, 10)):
            c = P.place(10, near=patch, spread=14)
            if c:
                P.pumpkin(*c)
    for _ in range(rng.integers(1, 5)):
        c = P.place(10)
        if c:
            P.pumpkin(*c)
    for _ in range(rng.integers(0, 7) if home else rng.integers(0, 3)):
        c = P.place(7, near=home, spread=45) if home else P.place(7)
        if c:
            P.bat(*c)
    for _ in range(min(rng.poisson(1.5), 4)):
        c = P.place(12)
        if c:
            P.fire(*c)
    for _ in range(rng.integers(1, 6)):  # ghosts float over anything
        c = P.place(25, overlap=True)
        if c:
            P.ghost(*c)
    X = np.clip(P.X, 0, None).astype(np.float32)
    return HauntedScene(X, P.labels, lab.astype(np.uint8), P.objects)
