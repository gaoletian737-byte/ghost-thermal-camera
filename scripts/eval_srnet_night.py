"""Evaluate a night SRNet checkpoint on val / test scenes, two ways.

  plain     app/night_check.pass_test (global ghost-fire score, the test the truth is held to)
  reliable  app/night_check.pass_test_reliable (ghost-fire score on pixels the local least-squares fit
            explains well, the rule of app/mathrecon.py; needs --model v3)
Masks: val seed 100, test seeds 100, 101, 102 (srnet.mask_patch). Noise-free.

Run:  python scripts/eval_srnet_night.py --model v3 --ckpt models/srnet_night12_v3_bestl1.pth
"""
# %% 0. Settings
import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import mathrecon, night_check as NC, srnet  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="night25_v3")
ap.add_argument("--model", default="v3")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--splits", default="val,test")
ap.add_argument("--save", default="", help="save the reconstruction of scene_fixed / seed 100 here (.npz)")
a = ap.parse_args()
D = ROOT / "data" / a.data
FIXED_SHA16 = "0b26160002f655d3"
if a.model == "v1":
    from app import srnet_night as SN  # noqa: E402
else:
    from app import srnet_night_v3 as SN  # noqa: E402
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, mu, sd = SN.load(ROOT / a.ckpt, device=dev)

# %% 1. Run
rows = []
for split in a.splits.split(","):
    for f in sorted((D / split).glob("*.h5")):
        with h5py.File(f, "r") as h:
            X = h["gt_cube"][()]
            lab, inst, T_ref = h["labels"][()], h["instances"][()], json.loads(h.attrs["T_ref"])
        fixed = hashlib.sha256(X.tobytes()).hexdigest()[:16] == FIXED_SHA16
        X = X.astype(np.float64)
        for seed in ([100] if split == "val" else [100, 101, 102]):
            Phi = srnet.mask_patch(512, 512, seed)
            Y = (X * Phi).sum(2)
            if a.model == "v1":
                Xh = SN.reconstruct(Y, Phi, model, mu, sd)
            else:
                Xh = SN.reconstruct(Y, Phi, model, mu, sd,
                                    ln_s_ls=np.load(D / "ls_cache_v2" / f"{f.stem}_m{seed}.npy"))
            l1 = float(np.abs(np.log(Xh / Xh.sum(2, keepdims=True)) - np.log(X / X.sum(2, keepdims=True))).mean())
            out = {"split": split, "scene": f.stem, "fixed": fixed, "mask_seed": seed, "l1": round(l1, 5),
                   "plain": NC.pass_test(Xh, lab, T_ref, inst)}
            if a.model != "v1":
                _, q = mathrecon.local_ls(Y, Phi.astype(np.float64), win=12, stride=4)
                rel = NC.reliable_mask(q, NC.analyse(Xh)["hot"])
                out["reliable"] = NC.pass_test_reliable(Xh, lab, T_ref, inst, rel)
            rows.append(out)
            print(json.dumps(out, ensure_ascii=False), flush=True)
            if a.save and fixed and seed == 100:
                np.savez_compressed(ROOT / a.save, X=Xh.astype(np.float32), Y=Y.astype(np.float32))
(ROOT / a.ckpt).with_suffix(".eval.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
