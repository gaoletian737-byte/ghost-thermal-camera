"""Image quality metrics. data_range = X.max() - X.min() of the TRUE cube, always."""
from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def data_range(X: np.ndarray) -> float:
    return float(X.max() - X.min())


def psnr(X: np.ndarray, Xhat: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(X, Xhat, data_range=data_range(X)))


def ssim(X: np.ndarray, Xhat: np.ndarray) -> float:
    return float(structural_similarity(X, Xhat, data_range=data_range(X), channel_axis=2))


def band_psnr(X: np.ndarray, Xhat: np.ndarray) -> list[float]:
    """PSNR per band, using the whole-cube data_range so bands are comparable."""
    dr = data_range(X)
    return [
        float(peak_signal_noise_ratio(X[:, :, c], Xhat[:, :, c], data_range=dr))
        for c in range(X.shape[2])
    ]
