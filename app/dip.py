"""Deep Image Prior U-Net reconstruction (the "seance").

Network and defaults follow the author's notebook
`04 dip 改 函数 +热启动+unet +早停.ipynb`. One deliberate change is listed in design.md:
the returned cube is the network output at the best-loss iteration, so the image and
the reported best loss always belong together.
"""
from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .optics import forward_t


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, padding_mode="reflect"),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, padding_mode="reflect"),
        nn.BatchNorm2d(cout),
        nn.LeakyReLU(0.2, inplace=True),
    )


class Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = _block(cin, cout)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        return self.pool(skip), skip


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = _block(cin, cout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)
        return self.conv(torch.cat([skip, x], dim=1))


class DIPUNet(nn.Module):
    def __init__(self, in_channels: int = 32, out_channels: int = 12):
        super().__init__()
        self.down1 = Down(in_channels, 64)
        self.down2 = Down(64, 128)
        self.center = _block(128, 256)
        self.up1 = Up(256 + 128, 128)
        self.up2 = Up(128 + 64, 64)
        # Softplus keeps radiance non-negative.
        self.final = nn.Sequential(nn.Conv2d(64, out_channels, 1), nn.Softplus())

    def forward(self, x):
        x1, s1 = self.down1(x)
        x2, s2 = self.down2(x1)
        return self.final(self.up2(self.up1(self.center(x2), s2), s1))


def tv_loss(x: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])) + torch.mean(
        torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
    )


@dataclass
class SeanceConfig:
    iterations: int = 1500
    lr: float = 1e-3
    tau: float = 1e-4
    z_dim: int = 32
    z_noise: float = 0.01
    patience: int = 1500
    min_delta: float = 1e-4
    report_every: int = 10
    torch_seed: int = 0


@dataclass
class Result:
    Xhat: np.ndarray  # (H, W, C) float32, >= 0
    iterations_run: int
    best_iteration: int
    best_loss: float
    stopped_early: bool
    cancelled: bool
    error: str | None
    device: str
    seconds: float
    history: list[dict] = field(default_factory=list)


ProgressFn = Callable[[dict, np.ndarray], None]


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_numpy(x_t: torch.Tensor) -> np.ndarray:
    return x_t.detach().squeeze(0).permute(1, 2, 0).float().cpu().numpy()


def run_seance(
    Phi: np.ndarray,
    Y: np.ndarray,
    cfg: SeanceConfig | None = None,
    on_progress: ProgressFn | None = None,
    cancel_event: threading.Event | None = None,
    device: torch.device | None = None,
) -> Result:
    """Recover X (H, W, C) from snapshot Y (H, W) and mask Phi (H, W, C)."""
    cfg = cfg or SeanceConfig()
    device = device or pick_device()
    H, W, C = Phi.shape
    if Y.shape != (H, W):
        raise ValueError(f"Y must be {(H, W)}, got {Y.shape}")
    if H % 4 or W % 4 or H < 8 or W < 8:
        # Two poolings, then reflect padding needs >= 2 pixels at the bottleneck.
        raise ValueError(f"H and W must be multiples of 4 and >= 8, got {H} x {W}")

    torch.manual_seed(cfg.torch_seed)
    Phi_t = torch.from_numpy(Phi).permute(2, 0, 1).unsqueeze(0).to(device)
    Y_t = torch.from_numpy(Y).unsqueeze(0).unsqueeze(0).to(device)
    gen = torch.Generator(device=device).manual_seed(cfg.torch_seed)
    z = Y_t.repeat(1, cfg.z_dim, 1, 1)
    z = z + cfg.z_noise * torch.randn(z.shape, generator=gen, device=device)

    model = DIPUNet(cfg.z_dim, C).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    mse = nn.MSELoss()

    best_loss, best_it, best_state = math.inf, -1, None
    stall, it, stopped_early, cancelled, error = 0, -1, False, False, None
    history: list[dict] = []
    t0 = time.perf_counter()

    for it in range(cfg.iterations):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        opt.zero_grad()
        X_t = model(z)
        fid = mse(forward_t(X_t, Phi_t), Y_t)
        tv = cfg.tau * tv_loss(X_t)
        loss = fid + tv
        lv = loss.item()
        if not math.isfinite(lv):
            error = f"loss became {lv} at iteration {it}"
            break
        loss.backward()
        opt.step()

        if lv < best_loss - cfg.min_delta:
            best_loss, best_it, stall = lv, it, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stall += 1

        last = it == cfg.iterations - 1 or stall >= cfg.patience
        if it % cfg.report_every == 0 or last:
            info = {
                "iteration": it,
                "total": lv,
                "fidelity": fid.item(),
                "tv": tv.item(),
                "best_loss": best_loss,
                "seconds": time.perf_counter() - t0,
            }
            history.append(info)
            if on_progress is not None:
                on_progress(info, _to_numpy(X_t))
        if stall >= cfg.patience:
            stopped_early = True
            break

    if best_state is not None:  # eval mode at best weights, as in the author's notebook
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        best_X = model(z)
    return Result(
        Xhat=_to_numpy(best_X),
        iterations_run=it + 1,
        best_iteration=best_it,
        best_loss=best_loss,
        stopped_early=stopped_early,
        cancelled=cancelled,
        error=error,
        device=str(device),
        seconds=time.perf_counter() - t0,
        history=history,
    )
