"""Train SRNet on public MASTER chunks, following the original HyperspecI code only.

Source: github.com/bianlab/HyperspecI (Bian et al., Nature 2024), train_HyperspecI_V1.py,
DataProcess.py, getdataset.py, my_utils.py. What it models, and so what we model:
  * forward model  Y = sum_c X * Phi        (no gain, no bias, no dead pixels)
  * Phi            random sub-window of one big mask, divided by its own max
  * X              divided by its own max;   Y divided by its own max
  * target         X / Y_max * 10            (init_div_rat = 10)
  * noise          Gaussian on normalised Y, sigma picked from (0, 1, 2, 3)/255, clip [0, 1]
  * augmentation   random rot90 and flips
  * loss           RMSE + 0.5 * TV(out vs target) + 0.2 * MRAE
  * optimiser      Adam lr 4e-4, cosine to 1e-6, batch 8
Changes forced by our data, nothing else:
  * 12 bands instead of 61; patch 256 instead of 512 (our scenes are only 512 tall)
  * the mask is our own seeded uniform random mask (the paper's calibrated mask is hardware)
  * fewer iterations (one GPU)
Test chunk_01 is never seen in training.

Run:  python scripts/train_srnet.py --iters 20000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import metrics, srnet  # noqa: E402

DATA = r"E:\Users\24317\Desktop\data cube"
TEST = os.path.join("MASTERL1B_0800205_01_20071105_1943_1951_V02_MI", "chunk_01.h5")
SIGMAS = (0.0, 1 / 255, 2 / 255, 3 / 255)


def load_cubes(dev):
    files = sorted(glob.glob(os.path.join(DATA, "**", "*.h5"), recursive=True))
    cubes, test = [], None
    for f in files:
        with h5py.File(f, "r") as h:
            if h["gt_cube"].shape[-1] != 12:
                continue
            x = torch.from_numpy(np.asarray(h["gt_cube"], dtype=np.float32)).permute(2, 0, 1)
        if f.endswith(TEST):
            test = x
        else:
            cubes.append(x.to(dev))
    return cubes, test


def augment(x):
    x = torch.rot90(x, random.randint(0, 3), dims=(1, 2))
    if random.random() < 0.5:
        x = x.flip(2)
    if random.random() < 0.5:
        x = x.flip(1)
    return x


def crop(x, p):
    i = random.randint(0, x.shape[1] - p - 1)
    j = random.randint(0, x.shape[2] - p - 1)
    return x[:, i:i + p, j:j + p]


def mask_patches(full, p, b):
    out = []
    for _ in range(b):
        m = crop(full, p)
        out.append(m / m.max())
    return torch.stack(out)


def make_pair(hsi, mask, sigma):
    """DataProcess.get_mos_hsi, same arithmetic."""
    mos = torch.sum(hsi * mask, dim=1, keepdim=True)
    mos_max = mos.flatten(1).max(1)[0].view(-1, 1, 1, 1)
    target = hsi / mos_max * srnet.INIT_DIV_RAT
    inp = mos / mos_max
    if sigma > 0:
        inp = torch.clamp(inp + torch.randn_like(inp) * sigma, 0, 1.0)
    return inp, target


def loss_fn(out, tgt):
    rmse = torch.sqrt(torch.mean((out - tgt) ** 2))
    h = out.shape[2]
    w = out.shape[3]
    tv = 0.5 * ((out[:, :, 1:, :] - tgt[:, :, :h - 1, :]).abs().mean()
                + (out[:, :, :, 1:] - tgt[:, :, :, :w - 1]).abs().mean())
    mrae = 0.2 * torch.mean(torch.abs(out - tgt + 1e-4) / (tgt + 1e-4))
    return rmse + tv + mrae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--n_val", type=int, default=4)
    ap.add_argument("--out", default=str(srnet.WEIGHTS))
    a = ap.parse_args()

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    cubes, test = load_cubes(dev)
    val, train = cubes[: a.n_val], cubes[a.n_val:]
    print(f"train {len(train)}  val {len(val)}  test chunk_01 {tuple(test.shape)}", flush=True)

    full = torch.from_numpy(srnet.full_mask()).permute(2, 0, 1).to(dev)  # (12, 1024, 1024)
    model = srnet.build().to(dev)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=1e-6)

    # Fixed validation set: one crop + mask window per val cube, seeded.
    rs = random.getstate()
    random.seed(123)
    vset = []
    for x in val:
        h = crop(x, a.patch)[None]
        mm = mask_patches(full, a.patch, 1)
        vset.append(make_pair(h / h.max(), mm, 0.0) + (mm,))
    random.setstate(rs)

    best, t0 = 1e9, time.time()
    for it in range(1, a.iters + 1):
        model.train()
        hsi = torch.stack([crop(augment(random.choice(train)), a.patch) for _ in range(a.batch)])
        hsi = hsi / hsi.flatten(1).max(1)[0].view(-1, 1, 1, 1)
        m = mask_patches(full, a.patch, a.batch)
        inp, tgt = make_pair(hsi, m, random.choice(SIGMAS))
        loss = loss_fn(model(inp, m), tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if it % a.val_every == 0 or it == a.iters:
            model.eval()
            with torch.no_grad():
                v = float(np.mean([torch.sqrt(torch.mean((model(i, mm) - t) ** 2)).item()
                                   for i, t, mm in vset]))
            tag = ""
            if v < best:
                best = v
                torch.save(model.state_dict(), a.out)
                tag = "  saved"
            print(f"it {it:6d}  loss {loss.item():.5f}  val_rmse {v:.5f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:7.0f}s{tag}", flush=True)

    # Test on chunk_01, full 512 x 716, radiance units.
    model.load_state_dict(torch.load(a.out, map_location=dev, weights_only=True))
    X = test.permute(1, 2, 0).numpy()
    report = {}
    for seed in (100, 101, 102):
        Phi = srnet.mask_patch(X.shape[0], X.shape[1], seed)
        r = srnet.reconstruct(srnet.measure(X, Phi), Phi, model=model)
        report[seed] = (round(metrics.psnr(X, r.Xhat), 3), round(metrics.ssim(X, r.Xhat), 4))
    print("TEST chunk_01 (psnr_db, ssim) by mask seed:", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
