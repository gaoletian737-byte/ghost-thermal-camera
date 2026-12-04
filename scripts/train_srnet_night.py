"""Train SRNet (app/srnet_night.py) on the 25 night scenes: 20 train, 3 val, 2 test (one is the fixed scene).

Data: data/<data>/{train,val,test}/*.h5 from scripts/make_night_dataset.py.
Each step: a random 512 x 512 scene, a random patch, a random left-right flip of the scene, a random
window of the seeded mask (divided by its max), Y = sum_c X * Phi (no noise unless --noise).
Loss: L1 between predicted and true ln colour, plus --w12 x L1 on the ln(band 1 / band 3) and
ln(band 2 / band 3) ratios (the ghost-fire bands).
Every --val_every steps: full 512 x 512 val scenes, mask seed 100: L1 and the pass test
(app/night_check.py). Saves the best L1 weights and the best (pass count, L1) weights.
End: both checkpoints on the 2 test scenes with mask seeds 100, 101, 102.

Run:  python -u scripts/train_srnet_night.py --iters 30000
"""
# %% 0. Settings
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import night_check as NC  # noqa: E402
from app import srnet  # noqa: E402
from app import srnet_night as SN  # noqa: E402

FIXED_SHA16 = "0b26160002f655d3"

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="night25_v3")
ap.add_argument("--iters", type=int, default=30000)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--patch", type=int, default=256)
ap.add_argument("--lr", type=float, default=4e-4)
ap.add_argument("--w12", type=float, default=1.0)
ap.add_argument("--noise", type=float, default=0.0, help="relative Gaussian noise on Y")
ap.add_argument("--val_every", type=int, default=1000)
ap.add_argument("--tag", default="v1")
ap.add_argument("--init", default="", help="start from these weights")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
OUT = ROOT / "models"
LOG = ROOT / "data" / a.data / f"train_{a.tag}.json"

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def load_split(split):
    out = []
    for f in sorted((ROOT / "data" / a.data / split).glob("*.h5")):
        with h5py.File(f, "r") as h:
            X = h["gt_cube"][()]
            out.append({"name": f.stem, "X": X, "lab": h["labels"][()], "inst": h["instances"][()],
                        "T_ref": json.loads(h.attrs["T_ref"]),
                        "sha16": hashlib.sha256(X.tobytes()).hexdigest()[:16]})
    return out


train, val, test = load_split("train"), load_split("val"), load_split("test")
assert any(s["sha16"] == FIXED_SHA16 for s in test), "the fixed scene is not in the test set"
assert not any(s["sha16"] == FIXED_SHA16 for s in train + val), "the fixed scene leaked into training"
print(f"train {len(train)}  val {len(val)}  test {len(test)}", flush=True)
Xtr = torch.stack([torch.from_numpy(s["X"]).permute(2, 0, 1) for s in train]).to(dev)  # (S, 12, 512, 512)
full = torch.from_numpy(srnet.full_mask()).permute(2, 0, 1).to(dev)                  # (12, 1024, 1024)


# %% 1. Batches
def batch(B, P):
    xs, ms = [], []
    for _ in range(B):
        x = Xtr[random.randrange(len(Xtr))]
        i, j = random.randint(0, 512 - P), random.randint(0, 512 - P)
        x = x[:, i:i + P, j:j + P]
        if random.random() < 0.5:
            x = x.flip(2)
        mi, mj = random.randint(0, 1024 - P), random.randint(0, 1024 - P)
        m = full[:, mi:mi + P, mj:mj + P]
        xs.append(x); ms.append(m / m.max())
    X, M = torch.stack(xs), torch.stack(ms)
    Y = (X * M).sum(1, keepdim=True)
    if a.noise > 0:
        Y = Y * (1 + a.noise * torch.randn_like(Y))
    return X, M, Y.clamp_min(1e-9)


# ln Y statistics from the training scenes (fixed, saved with the weights)
with torch.no_grad():
    ly = torch.cat([torch.log(batch(8, a.patch)[2]).flatten() for _ in range(20)])
    MU, SD = float(ly.mean()), float(ly.std())
print(f"ln Y mean {MU:.3f} sd {SD:.3f}", flush=True)


def log_colour_true(X):
    return torch.log(X.clamp_min(1e-12)) - torch.log(X.sum(1, keepdim=True).clamp_min(1e-12))


def loss_fn(ls_hat, ls):
    l1 = (ls_hat - ls).abs().mean()
    r = lambda t: torch.stack([t[:, 0] - t[:, 2], t[:, 1] - t[:, 2]], 1)  # noqa: E731
    return l1 + a.w12 * (r(ls_hat) - r(ls)).abs().mean(), l1


# %% 2. Evaluate on full scenes
def evaluate(model, scenes, seeds=(100,)):
    model.eval()
    out = []
    for s in scenes:
        for seed in seeds:
            Phi = srnet.mask_patch(512, 512, seed)
            Y = (s["X"].astype(np.float64) * Phi).sum(2)
            Xh = SN.reconstruct(Y, Phi, model, MU, SD)
            Xt = s["X"].astype(np.float64)
            l1 = float(np.abs(np.log(Xh / Xh.sum(2, keepdims=True)) - np.log(Xt / Xt.sum(2, keepdims=True))).mean())
            r = NC.pass_test(Xh, s["lab"], s["T_ref"], s["inst"])
            r.update({"scene": s["name"], "mask_seed": seed, "l1": round(l1, 5)})
            out.append(r)
    model.train()
    return out


# %% 3. Train
model = SN.build().to(dev)
if a.init:
    model.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["state"])
print(f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.999))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=1e-6)
ck = lambda: {"state": model.state_dict(), "mu": MU, "sd": SD, "args": vars(a)}  # noqa: E731
best_l1, best_key, hist, t0 = 1e9, (-1, -1e9), [], time.time()
for it in range(1, a.iters + 1):
    X, M, Y = batch(a.batch, a.patch)
    ls = log_colour_true(X)
    ls_hat = SN.log_colour(model, Y, M, MU, SD)
    loss, l1 = loss_fn(ls_hat, ls)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if it % 100 == 0:
        print(f"it {it:6d}  loss {loss.item():.5f}  l1 {l1.item():.5f}  lr {sched.get_last_lr()[0]:.2e}  "
              f"{time.time() - t0:6.0f}s", flush=True)
    if it % a.val_every == 0 or it == a.iters:
        v = evaluate(model, val)
        vl1 = float(np.mean([r["l1"] for r in v]))
        npass = sum(r["PASS"] for r in v)
        tag = ""
        if vl1 < best_l1:
            best_l1 = vl1
            torch.save(ck(), OUT / f"srnet_night12_{a.tag}_bestl1.pth"); tag += " bestL1"
        if (npass, -vl1) > best_key:
            best_key = (npass, -vl1)
            torch.save(ck(), OUT / f"srnet_night12_{a.tag}_bestpass.pth"); tag += " bestPASS"
        hist.append({"it": it, "val_l1": round(vl1, 5), "val_pass": npass, "val": v})
        print(f"VAL it {it}  l1 {vl1:.5f}  pass {npass}/{len(v)}  " +
              "  ".join(f"{r['scene']}:{r['wisp_hit']},ff{r['false_far']},fi{r['flame_idx']},T{r['T']}" for r in v) +
              tag, flush=True)
        LOG.write_text(json.dumps({"args": vars(a), "mu": MU, "sd": SD, "hist": hist}, indent=1), encoding="utf-8")
torch.save(ck(), OUT / f"srnet_night12_{a.tag}_last.pth")

# %% 4. Test
final = {}
for which in ("bestl1", "bestpass", "last"):
    model.load_state_dict(torch.load(OUT / f"srnet_night12_{a.tag}_{which}.pth", map_location=dev, weights_only=False)["state"])
    final[which] = evaluate(model, test, seeds=(100, 101, 102))
    for r in final[which]:
        print(f"TEST {which}  {r['scene']} seed {r['mask_seed']}  " + json.dumps(r), flush=True)
LOG.write_text(json.dumps({"args": vars(a), "mu": MU, "sd": SD, "hist": hist, "test": final}, indent=1), encoding="utf-8")
print("DONE", flush=True)
