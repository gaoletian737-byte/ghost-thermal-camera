"""Scenes: MASTER L1B chunks (HDF5) or a synthetic Planck-mixture cube."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from skimage.filters import gaussian

DATASET = "gt_cube"
WAVELENGTHS = "wavelengths"
N_BANDS = 12
# MASTER mid-wave bands as stored in the author's chunks (um).
MASTER_WAVELENGTHS = np.array(
    [3.281, 3.435, 3.592, 3.741, 3.9, 4.056, 4.178, 4.518, 4.672, 4.823, 4.97, 5.118],
    dtype=np.float32,
)
MIN_CROP = 16


@dataclass(frozen=True)
class Scene:
    id: str
    name: str
    kind: str  # "master" or "synthetic"
    shape: tuple[int, int, int]
    path: str | None = None


def max_crop() -> int:
    """Largest crop side this host allows (env MAX_CROP, default 512)."""
    return int(os.environ.get("MAX_CROP", "512"))


def data_dirs() -> list[Path]:
    """Folders searched for MASTER chunks: env GHOST_DATA_DIRS (os.pathsep list), then ./data."""
    dirs = [Path(p) for p in os.environ.get("GHOST_DATA_DIRS", "").split(os.pathsep) if p]
    dirs.append(Path(__file__).resolve().parent.parent / "data")
    return dirs


SYNTHETIC = Scene("synthetic", "Synthetic haunted field", "synthetic", (256, 256, N_BANDS))


def list_scenes() -> list[Scene]:
    scenes: list[Scene] = []
    seen: set[str] = set()
    for d in data_dirs():
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*.h5")):
            try:
                with h5py.File(f, "r") as h:
                    if DATASET not in h or h[DATASET].ndim != 3 or h[DATASET].shape[2] != N_BANDS:
                        continue
                    shape = tuple(int(s) for s in h[DATASET].shape)
            except OSError:
                continue
            sid = f"{f.parent.name}/{f.stem}"
            if sid in seen:
                continue
            seen.add(sid)
            scenes.append(Scene(sid, f"{f.parent.name} {f.stem}", "master", shape, str(f)))
    scenes.append(SYNTHETIC)
    return scenes


def check_crop(shape: tuple[int, int, int], crop: tuple[int, int, int, int]) -> None:
    """crop = (top, left, height, width). Sides divisible by 4, within the scene and host limit."""
    top, left, ch, cw = crop
    H, W, _ = shape
    limit = max_crop()
    for side in (ch, cw):
        if side < MIN_CROP or side % 4 != 0:
            raise ValueError(f"crop sides must be multiples of 4 and >= {MIN_CROP}; got {ch} x {cw}")
        if side > limit:
            raise ValueError(f"crop side {side} exceeds this host's limit of {limit}")
    if top < 0 or left < 0 or top + ch > H or left + cw > W:
        raise ValueError(f"crop {crop} falls outside the scene of size {H} x {W}")


def _planck(wl_um: np.ndarray, T: float) -> np.ndarray:
    """Spectral radiance, W / (m^2 sr um)."""
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    wl = wl_um * 1e-6
    return (2 * h * c**2 / wl**5 / np.expm1(h * c / (wl * k * T))) * 1e-6


def synthetic_cube(shape: tuple[int, int, int] = SYNTHETIC.shape, seed: int = 42) -> np.ndarray:
    """Smooth abundance maps of 4 materials, each a grey body at its own temperature."""
    H, W, C = shape
    rng = np.random.default_rng(seed)
    temps = [285.0, 300.0, 315.0, 340.0]
    emiss = [0.95, 0.85, 0.9, 0.7]
    spectra = np.stack([e * _planck(MASTER_WAVELENGTHS[:C], T) for e, T in zip(emiss, temps)])
    maps = np.stack(
        [gaussian(rng.random((H, W)), sigma=s) for s in (12, 8, 5, 3)], axis=-1
    )
    maps = np.exp(8 * (maps - maps.mean(axis=(0, 1))))  # sharpen into blobs
    maps /= maps.sum(axis=-1, keepdims=True)
    return (maps @ spectra).astype(np.float32)


def load_cube(scene: Scene, crop: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (X (h, w, 12) float32, wavelengths (12,) float32) for the crop."""
    check_crop(scene.shape, crop)
    top, left, ch, cw = crop
    if scene.kind == "synthetic":
        X = synthetic_cube(scene.shape)[top : top + ch, left : left + cw]
        return X, MASTER_WAVELENGTHS.copy()
    with h5py.File(scene.path, "r") as h:
        X = np.asarray(h[DATASET][top : top + ch, left : left + cw, :], dtype=np.float32)
        wl = (
            np.asarray(h[WAVELENGTHS][()], dtype=np.float32)
            if WAVELENGTHS in h
            else MASTER_WAVELENGTHS.copy()
        )
    return X, wl
