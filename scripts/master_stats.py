"""Measure what the haunted dataset must match: MASTER per-band levels, texture and real fire pixels.

Reads only public NASA MASTER L1B radiance (W m^-2 sr^-1 um^-1). Uses no camera model.
Every crop is a contiguous block of pixels: no strided (skip-pixel) sampling anywhere.
Output: app/master_stats.json, read by scripts/make_haunted_dataset.py.

Run:  python scripts/master_stats.py
"""
# %% 0. Settings
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.cluster.vq import kmeans2

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = r"E:\Users\24317\Desktop\data cube"
TEST = os.path.join("MASTERL1B_0800205_01_20071105_1943_1951_V02_MI", "chunk_01.h5")  # held out
FIRE_HDF = (r"E:\Users\24317\Desktop\hyperspectral dataset\master"
            r"\MASTER_RSL_November_2007_2015_1-20260211_103645"
            r"\MASTERL1B_0800211_13_20071112_1911_1914_V02.hdf")
FIRE_ROWS = (3818, 4330)  # 512 contiguous rows around the known fire (row 4074)
SIDE = 512
N_SAMPLE = 400_000        # pixels kept for percentiles and clustering
K = 8                     # spectral land-cover classes
OUT = ROOT / "app" / "master_stats.json"

WL = np.array([3.2807, 3.4346, 3.5916, 3.7414, 3.9003, 4.0559,
               4.1778, 4.5180, 4.6718, 4.8227, 4.9704, 5.1182])
H_P, C_L, K_B = 6.62607015e-34, 2.99792458e8, 1.380649e-23
rng = np.random.default_rng(0)


def planck(wl_um, T):
    """W m^-2 sr^-1 um^-1."""
    lam = np.asarray(wl_um) * 1e-6
    return 2 * H_P * C_L**2 / lam**5 / np.expm1(H_P * C_L / (lam * K_B * np.asarray(T))) * 1e-6


def bt(L, wl_um):
    """Brightness temperature (K) of radiance L (W m^-2 sr^-1 um^-1)."""
    lam = wl_um * 1e-6
    L = np.where(L > 0, L * 1e6, np.nan)
    return (H_P * C_L / K_B) / (lam * np.log(2 * H_P * C_L**2 / (L * lam**5) + 1.0))


def psd_slope(img):
    """Fit P(f) ~ f^-beta on the radially averaged power spectrum of one 512 x 512 block."""
    a = img - img.mean()
    P = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
    n = a.shape[0]
    y, x = np.indices(P.shape) - n // 2
    r = np.hypot(x, y).astype(int)
    radial = np.bincount(r.ravel(), P.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    f = np.arange(radial.size) / n
    keep = (f >= 2 / n) & (f <= 0.25)
    beta = -np.polyfit(np.log(f[keep]), np.log(radial[keep]), 1)[0]
    return float(beta)


# %% 1. Load MASTER chunks, contiguous 512 x 512 blocks
files = sorted(glob.glob(os.path.join(CHUNKS, "*_MI", "*.h5")))
files = [f for f in files if not f.endswith(TEST)]
s1 = np.zeros(12); s2 = np.zeros((12, 12)); n_all = 0
chunk_means, chunk_stds, betas, samples = [], [], [], []
for f in files:
    with h5py.File(f, "r") as h:
        x = np.asarray(h["gt_cube"], dtype=np.float64)       # (512, 716, 12)
    for left in (0, x.shape[1] - SIDE):                      # two contiguous blocks per chunk
        b = x[:SIDE, left:left + SIDE]
        p = b.reshape(-1, 12)
        s1 += p.sum(0); s2 += p.T @ p; n_all += p.shape[0]
        chunk_means.append(p.mean(0)); chunk_stds.append(p.std(0))
        betas.append(psd_slope(b.mean(2)))
        samples.append(p[rng.choice(p.shape[0], N_SAMPLE // (2 * len(files)), replace=False)])
samples = np.concatenate(samples)
mean = s1 / n_all
cov = s2 / n_all - np.outer(mean, mean)
std = np.sqrt(np.diag(cov))
corr = cov / np.outer(std, std)
chunk_means = np.array(chunk_means); chunk_stds = np.array(chunk_stds)
print(f"{len(files)} chunks -> {len(betas)} blocks of {SIDE} x {SIDE}, {n_all:,} pixels")
print("band  wl    mean     std      p1      p99")
for k in range(12):
    print(f"{k:4d} {WL[k]:.3f} {mean[k]:7.3f} {std[k]:7.3f} "
          f"{np.percentile(samples[:, k], 1):7.3f} {np.percentile(samples[:, k], 99):7.3f}")
print(f"texture slope beta: {np.mean(betas):.2f} +- {np.std(betas):.2f}")

# %% 2. Spectral classes (k-means on log radiance), each with mean, covariance and share
logs = np.log(np.clip(samples, 1e-3, None))
mu_l, sd_l = logs.mean(0), logs.std(0)
_, lab = kmeans2((logs - mu_l) / sd_l, K, seed=1, minit="++")
classes = []
for c in range(K):
    m = samples[lab == c]
    classes.append({"share": float(len(m) / len(samples)),
                    "mean": m.mean(0).tolist(),
                    "cov": np.cov(m.T).tolist(),
                    "bt_4um_K": float(np.nanmean(bt(m[:, 5], WL[5])))})
classes.sort(key=lambda d: np.mean(d["mean"]))
for i, d in enumerate(classes):
    print(f"class {i}: share {d['share']:.3f}  mean(3.28um) {d['mean'][0]:.3f}  "
          f"mean(5.12um) {d['mean'][11]:.3f}  BT4 {d['bt_4um_K']:.1f} K")

# %% 3. Real fire pixels: same 12 bands from the L1B file, 512 contiguous rows x 716 columns
from pyhdf.SD import SD, SDC  # noqa: E402

hdf = SD(FIRE_HDF, SDC.READ)
sds = hdf.select("CalibratedData")
att = sds.attributes()
scale = np.array(att["scale_factor"]); fill = att["_FillValue"]
eff = hdf.select("EffectiveCentralWavelength_IR_bands").get()
idx12 = [int(np.argmin(np.abs(eff - w))) for w in WL]
raw = sds[FIRE_ROWS[0]:FIRE_ROWS[1], :, :]                 # (512, 50, 716)
hdf.end()
cube = np.zeros((SIDE, raw.shape[2], 12))
for k, bi in enumerate(idx12):
    band = raw[:, bi, :].astype(np.float64)
    band[band == fill] = 0.0
    cube[..., k] = band * scale[bi]
T4 = bt(cube[..., 5], WL[5]); T11 = bt(cube[..., 11], WL[11])
fire = (T4 > 360) & (T4 - T11 > 15)                        # same rule as the author's fire test
L_fire = cube[fire]
bg = np.median(cube[~fire], axis=0)
print(f"fire pixels: {fire.sum()}  T4 max {np.nanmax(T4):.1f} K  dT max {np.nanmax(T4 - T11):.1f} K")

# Fit each fire pixel as  L = p * B(T) + (1 - p) * L_bg  (grid in T, least squares in p).
Ts = np.arange(400.0, 1501.0, 5.0)
fits = []
for L in L_fire:
    best = None
    for T in Ts:
        d = planck(WL, T) - bg
        p = float(np.clip(np.dot(L - bg, d) / np.dot(d, d), 1e-5, 1.0))
        err = float(np.sum((bg + p * d - L) ** 2))
        if best is None or err < best[2]:
            best = (T, p, err)
    fits.append(best[:2])
fits = np.array(fits)
print(f"fit fire T: {fits[:, 0].min():.0f}-{fits[:, 0].max():.0f} K, "
      f"fraction p: {fits[:, 1].min():.4f}-{fits[:, 1].max():.4f}")

# %% 4. Save
stats = {
    "source": "MASTER L1B, 12 MWIR bands; chunks in 'data cube' minus held-out " + TEST,
    "wavelengths_um": WL.tolist(),
    "block": SIDE, "n_blocks": len(betas), "n_pixels": int(n_all),
    "band_mean": mean.tolist(), "band_std": std.tolist(), "band_corr": corr.tolist(),
    "band_p1": np.percentile(samples, 1, axis=0).tolist(),
    "band_p50": np.percentile(samples, 50, axis=0).tolist(),
    "band_p99": np.percentile(samples, 99, axis=0).tolist(),
    "band_min": samples.min(0).tolist(), "band_max": samples.max(0).tolist(),
    "block_mean_std": chunk_means.std(0).tolist(),
    "block_std_mean": chunk_stds.mean(0).tolist(),
    "texture_beta": [float(np.mean(betas)), float(np.std(betas))],
    "classes": classes,
    "fire": {"file": os.path.basename(FIRE_HDF), "rows": list(FIRE_ROWS),
             "n_pixels": int(fire.sum()), "T4_max_K": float(np.nanmax(T4)),
             "dT_max_K": float(np.nanmax(T4 - T11)), "background": bg.tolist(),
             "spectra_max": L_fire.max(0).tolist(),
             "fit_T_K": fits[:, 0].tolist(), "fit_p": fits[:, 1].tolist()},
}
OUT.write_text(json.dumps(stats, indent=1))
print("saved", OUT)
