"""Score the night pipeline exactly as the web app runs it (app/night_api.seance).

Why this script (added 2026-12-04): scripts/train_srnet_night_v5.py scores with the least-squares
colour cached as float16 (data/night25_v3/ls_cache_v3). The web app computes that colour live
(float64, handed on as float32). The float16 rounding costs about 6 points of ghost-fire hits
(demo scene, mask 100: 32 / 60 / 52 % from the cache, 38 / 66 / 58 % live). The README table is made
with this script, so it matches what the web app and the hosted demo show.

Scenes are generated on the fly (no data files): the demo scene and test scene 5005 with masks
100, 101, 102, and the 4 new random nights the hosted demo replays (new6000 ... new6003), mask 100.
Noise-free snapshots. None of these scenes was used for training.

Run:  python scripts/eval_night_web_path.py      (about 1 min on a CPU; writes outputs/eval_night_web_path.json)
"""
# %% 0. Settings
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import mathrecon, night_api as NA, night_check as NC, srnet  # noqa: E402

RUNS = ([("demo", s) for s in (100, 101, 102)] + [("s5005", s) for s in (100, 101, 102)]
        + [(f"new{n}", 100) for n in range(6000, 6004)])

# %% 1. The web app's path for each scene and mask (capture, then seance)
SN, model, mu, sd, dev = NA._model_get()
rows = []
for sid, seed in RUNS:
    sc = NA._scene(sid)
    X, lab, inst = sc["X"], sc["lab"], sc["inst"]
    if sc["T_ref"] is None:
        sc["T_ref"] = NC.truth_T(X, lab)
    Phi = srnet.mask_patch(512, 512, seed).astype(np.float64)
    Y = (X * Phi).sum(2)
    t0 = time.time()
    ls, q = SN.ls_and_q(Y, Phi)
    Xh = SN.reconstruct(Y, Phi, model, mu, sd, ln_s_ls=ls, q=q, device=dev)
    rel = NC.reliable_mask(q, mathrecon.hot_mask(Xh))
    ind = mathrecon.indices(Xh, rel)
    r = NA._score(ind, lab, inst, sc["T_ref"])
    r.update({"scene": sid, "mask_seed": seed, "seconds": round(time.time() - t0, 1), "device": str(dev)})
    rows.append(r)
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}), flush=True)

# %% 2. Rows for the README table
for r in rows:
    hits = " / ".join(f"{round(100 * h)}" for h in r["wisp_hit"])
    print(f"| {r['scene']}, mask {r['mask_seed']} | {hits} % | {r['false_far']} | "
          f"{r['flame_idx'][0]:.2f} / {r['flame_idx'][1]:.2f} | {100 * r['embers_as_flame']:.1f}% | "
          f"{r['T'][0]} / {r['T'][1]} K (truth {r['T_ref'][0]} / {r['T_ref'][1]}) | {'✓' if r['PASS'] else '✗'} |")
allh = [h for r in rows for h in r["wisp_hit"]]
fl = [r["flame_idx"][0] for r in rows]
em = [r["flame_idx"][1] for r in rows]
ef = [r["embers_as_flame"] for r in rows]
dT1 = [abs(r["T"][0] / r["T_ref"][0] - 1) for r in rows]
dT2 = [abs(r["T"][1] / r["T_ref"][1] - 1) for r in rows]
print(f"ranges: ghost fires {min(allh):.2f}-{max(allh):.2f}, flame index {min(fl):.3f}-{max(fl):.3f}, "
      f"embers index {min(em):.3f}-{max(em):.3f}, embers as flame <= {max(ef):.3f}, "
      f"flame T error <= {max(dT1):.3f}, embers T error <= {max(dT2):.3f}, "
      f"false pixels <= {max(r['false_far'] for r in rows)}, all pass: {all(r['PASS'] for r in rows)}")

# %% 3. Save
out = ROOT / "outputs" / "eval_night_web_path.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
print("saved", out)
