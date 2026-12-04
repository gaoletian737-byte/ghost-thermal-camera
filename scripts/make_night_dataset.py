"""25 night scenes in the style of the fixed demo scene: 20 train, 3 val, 2 test (one is the fixed scene).

Generator: app/night_scene.py. First it rebuilds the fixed scene from FIXED and checks it is identical
to data/demo_ghost_camera/ghost_camera_scene.h5 (that file is only read, never written).
Variants: night_scene.sample(seed) for seeds 5000, 5001, ... ; a layout that cannot be placed is skipped.
Val and test variants must pass the pass test on their own true cube (app/night_check.py), so the test
is fair; training variants only need a valid layout.
Each file: gt_cube (512, 512, 12) float32, wavelengths, labels, instances, gas_r (coverage of the gas),
attrs: params (JSON), T_ref (colour temperature of ① ② on the truth), truth_pass (JSON).

Run:  python scripts/make_night_dataset.py
"""
# %% 0. Settings
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import night_check as NC  # noqa: E402
from app import night_scene as NS  # noqa: E402

FIXED_FILE = ROOT / "data" / "demo_ghost_camera" / "ghost_camera_scene.h5"
FIXED_SHA = "48808A5F2170A5BC397BE91B05B101F78D4B1838B89D444F83F7AC725493B174"
OUT = ROOT / "data" / (sys.argv[1] if len(sys.argv) > 1 else "night25_v3")
# night25/ (version 1 layouts, heaps too big) and night25_v2/ (one scene's fire still hid the rest of
# the stretch) are kept as they were.
VERSION = 2
BG_VISIBLE = 10.0   # the author's 2%-98% stretch must show the scene: p98 < 10 x median background
N_TRAIN, N_VAL, N_TEST_NEW = 20, 3, 1


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def save(path, X, lab, inst, extra, params, T_ref, truth):
    gas_r = np.zeros(lab.shape, np.float32)
    for _, sl, r in extra["wisps"]:
        gas_r[sl] = np.maximum(gas_r[sl], r)
    with h5py.File(path, "w") as h:
        h.create_dataset("gt_cube", data=X, compression="gzip", shuffle=True)
        h.create_dataset("wavelengths", data=NS.WL.astype(np.float32))
        h.create_dataset("labels", data=lab, compression="gzip")
        h.create_dataset("instances", data=inst, compression="gzip")
        h.create_dataset("gas_r", data=gas_r, compression="gzip")
        h.attrs["kinds"] = json.dumps(NS.KINDS, ensure_ascii=False)
        h.attrs["params"] = json.dumps(jsonable(params))
        h.attrs["T_ref"] = json.dumps(T_ref)
        h.attrs["truth_pass"] = json.dumps(truth)


# %% 1. The fixed scene: rebuild, compare, copy into test/
assert sha(FIXED_FILE) == FIXED_SHA, "the fixed scene file changed"
with h5py.File(FIXED_FILE, "r") as h:
    Xf, labf = h["gt_cube"][()], h["labels"][()]
X1, lab1, inst1, _, ex1 = NS.build(NS.FIXED)
assert np.array_equal(X1, Xf) and np.array_equal(lab1, labf), "FIXED does not reproduce the scene"
for split in ("train", "val", "test"):
    (OUT / split).mkdir(parents=True, exist_ok=True)
T_ref = NC.truth_T(Xf, labf)
truth = NC.pass_test(Xf, labf, T_ref, inst1)
ref = NC.pass_test(Xf, labf, T_ref)  # connected parts: the same wisps, listed in another order
assert sorted(truth["wisp_hit"]) == sorted(ref["wisp_hit"]) and \
    {k: v for k, v in truth.items() if k != "wisp_hit"} == {k: v for k, v in ref.items() if k != "wisp_hit"}, \
    "instances and connected parts disagree on the fixed scene"
save(OUT / "test" / "scene_fixed.h5", Xf, labf, inst1, ex1, NS.FIXED, T_ref, truth)
index = [{"split": "test", "file": "test/scene_fixed.h5", "seed": NS.FIXED["seed"], "fixed": True,
          "cube_sha16": hashlib.sha256(Xf.tobytes()).hexdigest()[:16], "truth": truth}]
print("fixed scene copied; truth", json.dumps(truth), flush=True)

# %% 2. Variants
need = {"val": N_VAL, "test": N_TEST_NEW, "train": N_TRAIN}
seed, t0 = 5000, time.time()
while any(need.values()):
    p = NS.sample(seed, VERSION)
    seed += 1
    if p is None:
        continue
    X, lab, inst, _, ex = NS.build(p)
    B = X.sum(2)
    if np.percentile(B[B > 0], 98) > BG_VISIBLE * np.median(B[lab == 0]):
        continue
    T_ref = NC.truth_T(X, lab)
    truth = NC.pass_test(X, lab, T_ref, inst)
    if truth["PASS"] and (need["val"] or need["test"]):
        split = "val" if need["val"] else "test"
    elif need["train"]:
        split = "train"
    else:
        continue
    need[split] -= 1
    name = f"{split}/scene_{p['seed']}.h5"
    save(OUT / name, X, lab, inst, ex, p, T_ref, truth)
    index.append({"split": split, "file": name, "seed": p["seed"], "fixed": False,
                  "wisps": len(p["wisps"]), "house": p["house"] is not None, "ghost": p["ghost"] is not None,
                  "A1": round(p["A_ch4"][0], 3), "T_air": round(p["T_air"], 1), "truth": truth})
    print(f"{name}  wisps {len(p['wisps'])}  truth PASS {truth['PASS']}  {time.time() - t0:.0f}s", flush=True)
(OUT / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
assert sha(FIXED_FILE) == FIXED_SHA, "the fixed scene file changed"
print("done:", {s: sum(1 for e in index if e["split"] == s) for s in ("train", "val", "test")}, "fixed scene unchanged")

# %% 3. Preview: broadband of all 25 (author's 2%-98% stretch)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(5, 5, figsize=(20, 20))
for a, e in zip(ax.ravel(), index):
    with h5py.File(OUT / e["file"], "r") as h:
        B = h["gt_cube"][()].sum(2)
    v = B[B > 0]
    p2, p98 = np.percentile(v, (2, 98))
    a.imshow(np.clip((B - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8), cmap="gray", vmin=0, vmax=255)
    a.set_title(f"{e['split']}  {Path(e['file']).stem}", fontsize=11)
    a.axis("off")
plt.tight_layout()
plt.savefig(OUT / "preview_broadband.png", dpi=50)
print("saved", OUT / "preview_broadband.png")
