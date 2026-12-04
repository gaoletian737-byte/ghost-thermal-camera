"""Train SRNet v4 (app/srnet_night_v4.py): SRNet corrects the least-squares colour only where the fit is poor.

改动说明（相对 scripts/train_srnet_night_v3.py；v3 文件不动）
  * Model: app/srnet_night_v4.py (gate G from the least-squares misfit q, cached as *_q.npy).
  * Loss: pixels of the two fires (true broadband > 10 x the patch median) weigh 10 x.
  * --init: start from a v3 checkpoint (same network).
  * Evaluation: val and test, plain pass test and the reliable-pixel pass test (app/night_check.py).
Masks: train seeds 1000-1011 (cached), val 100, test 100, 101, 102.

Run:  python -u scripts/train_srnet_night_v4.py --iters 20000 --init models/srnet_night12_v3_bestl1.pth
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
from app import srnet_night_v4 as SN  # noqa: E402

FIXED_SHA16 = "0b26160002f655d3"
TRAIN_SEEDS = list(range(1000, 1012))

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="night25_v3")
ap.add_argument("--iters", type=int, default=20000)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--patch", type=int, default=256)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--w12", type=float, default=1.0)
ap.add_argument("--wfire", type=float, default=10.0)
ap.add_argument("--val_every", type=int, default=1000)
ap.add_argument("--tag", default="v4")
ap.add_argument("--init", default="")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
OUT = ROOT / "models"
D = ROOT / "data" / a.data
C = D / "ls_cache_v2"
LOG = D / f"train_{a.tag}.json"
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def load_split(split, seeds):
    out = []
    for f in sorted((D / split).glob("*.h5")):
        with h5py.File(f, "r") as h:
            X = h["gt_cube"][()]
            out.append({"name": f.stem, "X": X, "lab": h["labels"][()], "inst": h["instances"][()],
                        "T_ref": json.loads(h.attrs["T_ref"]), "sha16": hashlib.sha256(X.tobytes()).hexdigest()[:16],
                        "ls": {s: np.load(C / f"{f.stem}_m{s}.npy") for s in seeds},
                        "q": {s: np.load(C / f"{f.stem}_m{s}_q.npy") for s in seeds}})
    return out


train = load_split("train", TRAIN_SEEDS)
val, test = load_split("val", [100]), load_split("test", [100, 101, 102])
assert any(s["sha16"] == FIXED_SHA16 for s in test), "the fixed scene is not in the test set"
assert not any(s["sha16"] == FIXED_SHA16 for s in train + val), "the fixed scene leaked into training"
print(f"train {len(train)} x {len(TRAIN_SEEDS)} masks  val {len(val)}  test {len(test)}", flush=True)
Xtr = torch.stack([torch.from_numpy(s["X"]).permute(2, 0, 1) for s in train]).to(dev)
Mtr = torch.stack([torch.from_numpy(srnet.mask_patch(512, 512, s)).permute(2, 0, 1) for s in TRAIN_SEEDS]).to(dev)
LStr = torch.from_numpy(np.stack([np.stack([s["ls"][k] for k in TRAIN_SEEDS]) for s in train]))         # fp16 CPU
Gtr = torch.from_numpy(np.stack([np.stack([SN.gate(s["q"][k]) for k in TRAIN_SEEDS]) for s in train]))  # fp32 CPU
for s in train:
    del s["ls"], s["q"]
print(f"gate: share of train pixels with G > 0.5: {(Gtr > 0.5).float().mean().item():.3f}", flush=True)


# %% 1. Batches
def batch(B, P):
    xs, ms, ls, gs = [], [], [], []
    for _ in range(B):
        i, k = random.randrange(len(train)), random.randrange(len(TRAIN_SEEDS))
        r0, c0 = random.randint(0, 512 - P), random.randint(0, 512 - P)
        x = Xtr[i, :, r0:r0 + P, c0:c0 + P]
        m = Mtr[k, :, r0:r0 + P, c0:c0 + P]
        l = LStr[i, k, :, r0:r0 + P, c0:c0 + P].to(dev, non_blocking=True).float()
        g = Gtr[i, k, r0:r0 + P, c0:c0 + P].to(dev, non_blocking=True)[None]
        if random.random() < 0.5:
            x, m, l, g = x.flip(2), m.flip(2), l.flip(2), g.flip(2)
        xs.append(x); ms.append(m); ls.append(l); gs.append(g)
    X, M, L, G = torch.stack(xs), torch.stack(ms), torch.stack(ls), torch.stack(gs)
    return X, M, (X * M).sum(1, keepdim=True).clamp_min(1e-9), L, G


with torch.no_grad():
    ly = torch.cat([torch.log(batch(8, a.patch)[2]).flatten() for _ in range(20)])
    MU, SD = float(ly.mean()), float(ly.std())
if a.init:
    ck0 = torch.load(ROOT / a.init, map_location=dev, weights_only=False)
    MU, SD = float(ck0["mu"]), float(ck0["sd"])
print(f"ln Y mean {MU:.3f} sd {SD:.3f}", flush=True)


def log_colour_true(X):
    return torch.log(X.clamp_min(1e-12)) - torch.log(X.sum(1, keepdim=True).clamp_min(1e-12))


def loss_fn(ls_hat, ls, X):
    b = X.sum(1, keepdim=True)
    w = 1 + (a.wfire - 1) * (b > 10 * b.flatten(1).median(1)[0].view(-1, 1, 1, 1)).float()
    err = (ls_hat - ls).abs()
    l1 = err.mean()
    r = lambda t: torch.stack([t[:, 0] - t[:, 2], t[:, 1] - t[:, 2]], 1)  # noqa: E731
    lw = (err * w).sum() / (w.sum() * err.shape[1])
    lr_ = ((r(ls_hat) - r(ls)).abs() * w).sum() / (w.sum() * 2)
    return lw + a.w12 * lr_, l1


# %% 2. Evaluate on full scenes
def evaluate(model, scenes, seeds):
    model.eval()
    out = []
    for s in scenes:
        for seed in seeds:
            Phi = srnet.mask_patch(512, 512, seed)
            Y = (s["X"].astype(np.float64) * Phi).sum(2)
            Xh = SN.reconstruct(Y, Phi, model, MU, SD, ln_s_ls=s["ls"][seed], q=s["q"][seed])
            Xt = s["X"].astype(np.float64)
            l1 = float(np.abs(np.log(Xh / Xh.sum(2, keepdims=True)) - np.log(Xt / Xt.sum(2, keepdims=True))).mean())
            rel = NC.reliable_mask(s["q"][seed], NC.analyse(Xh)["hot"])
            r = NC.pass_test_reliable(Xh, s["lab"], s["T_ref"], s["inst"], rel)
            r["plain_PASS"] = NC.pass_test(Xh, s["lab"], s["T_ref"], s["inst"])["PASS"]
            r.update({"scene": s["name"], "mask_seed": seed, "l1": round(l1, 5)})
            out.append(r)
    model.train()
    return out


def show(tag, v):
    return f"{tag}  l1 {np.mean([r['l1'] for r in v]):.5f}  pass {sum(r['PASS'] for r in v)}/{len(v)}  " + "  ".join(
        f"{r['scene']}/{r['mask_seed']}:{r['wisp_hit']},ff{r['false_far']},fi{r['flame_idx']},ef{r['embers_as_flame']},"
        f"T{r['T']}/{r['T_ref']}" for r in v)


# %% 3. Train
model = SN.build().to(dev)
if a.init:
    model.load_state_dict(ck0["state"])
print(f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
print(show("START VAL", evaluate(model, val, [100])), flush=True)
print(show("START TEST", evaluate(model, test, [100, 101, 102])), flush=True)
opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.999))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=1e-6)
ck = lambda: {"state": model.state_dict(), "mu": MU, "sd": SD, "args": vars(a)}  # noqa: E731
best_l1, best_key, hist, t0 = 1e9, (-1, -1e9), [], time.time()
for it in range(1, a.iters + 1):
    X, M, Y, L, G = batch(a.batch, a.patch)
    loss, l1 = loss_fn(SN.log_colour(model, Y, M, L, G, MU, SD), log_colour_true(X), X)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if it % 100 == 0:
        print(f"it {it:6d}  loss {loss.item():.5f}  l1 {l1.item():.5f}  lr {sched.get_last_lr()[0]:.2e}  "
              f"{time.time() - t0:6.0f}s", flush=True)
    if it % a.val_every == 0 or it == a.iters:
        v = evaluate(model, val, [100])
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
        print(show(f"VAL it {it}", v) + tag, flush=True)
        LOG.write_text(json.dumps({"args": vars(a), "mu": MU, "sd": SD, "hist": hist}, indent=1), encoding="utf-8")
torch.save(ck(), OUT / f"srnet_night12_{a.tag}_last.pth")

# %% 4. Test
final = {}
for which in ("bestl1", "bestpass", "last"):
    model.load_state_dict(torch.load(OUT / f"srnet_night12_{a.tag}_{which}.pth", map_location=dev, weights_only=False)["state"])
    final[which] = evaluate(model, test, [100, 101, 102])
    for r in final[which]:
        print(f"TEST {which}  {r['scene']} seed {r['mask_seed']}  " + json.dumps(r), flush=True)
LOG.write_text(json.dumps({"args": vars(a), "mu": MU, "sd": SD, "hist": hist, "test": final}, indent=1), encoding="utf-8")
print("DONE", flush=True)
