"""Run one seance from the command line and print honest numbers.

Example:
    python scripts/run_cli.py --h5 "E:/.../chunk_01.h5" --crop 0 0 128 128
    python scripts/run_cli.py --synthetic --crop 0 0 64 64 --iterations 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import data, metrics, optics  # noqa: E402
from app.dip import SeanceConfig, run_seance  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--h5", help="MASTER chunk with gt_cube (H, W, 12)")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--crop", type=int, nargs=4, metavar=("TOP", "LEFT", "H", "W"), default=[0, 0, 128, 128])
    p.add_argument("--seed", type=int, default=100, help="metasurface mask seed")
    p.add_argument("--iterations", type=int, default=1500)
    p.add_argument("--noise", type=float, default=0.0, help="sensor noise sigma (off by default)")
    a = p.parse_args()

    if a.synthetic:
        scene = data.SYNTHETIC
    else:
        import h5py
        with h5py.File(a.h5, "r") as h:
            shape = tuple(int(s) for s in h[data.DATASET].shape)
        scene = data.Scene("cli", Path(a.h5).name, "master", shape, a.h5)

    X, wl = data.load_cube(scene, tuple(a.crop))
    Phi = optics.make_mask(*X.shape, seed=a.seed)
    Y = optics.add_noise(optics.forward(X, Phi), a.noise, seed=a.seed + 1)

    def show(info, _):
        print(f"it {info['iteration']:4d}  total {info['total']:.6f}  "
              f"fid {info['fidelity']:.6f}  tv {info['tv']:.6f}", flush=True)

    res = run_seance(Phi, Y, SeanceConfig(iterations=a.iterations), on_progress=show)
    report = {
        "scene": scene.name, "crop": a.crop, "mask_seed": a.seed, "noise_sigma": a.noise,
        "device": res.device, "iterations_run": res.iterations_run,
        "best_iteration": res.best_iteration, "stopped_early": res.stopped_early,
        "seconds": round(res.seconds, 1), "best_loss": res.best_loss,
        "psnr_db": round(metrics.psnr(X, res.Xhat), 3), "ssim": round(metrics.ssim(X, res.Xhat), 4),
        "band_psnr_db": [round(v, 2) for v in metrics.band_psnr(X, res.Xhat)],
        "wavelengths_um": [round(float(v), 3) for v in wl], "error": res.error,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
