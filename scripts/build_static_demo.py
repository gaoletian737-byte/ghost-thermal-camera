"""Build the static demo (free Hugging Face Static Space): the real pipeline's results, computed now.

Hugging Face runs Docker / Gradio Spaces only on a paid plan; Static Spaces are free. So this script
runs the live API in-process (FastAPI TestClient on app.main) for a list of scenes, and writes what the
page would have received, as flat files the same page replays (static/app.js, window.GHOST_STATIC):
  scenes.json, <id>_thumb.json, <id>_capture.json, <id>_seance.json,
  <id>_spectra.json + <id>_spectra.bin (truth and decoded spectra every 4 px, uint16 log radiance)
plus index.html (relative paths, static flag, a note), style.css, app.js and the Space README.
Scenes: the demo scene, the test scene 5005, the 3 validation scenes, and a pool of new random nights
(the first ones that can be placed from seed 6000 on, whatever their score).

Run:  python scripts/build_static_demo.py            -> dist/static_space/
"""
# %% 0. Settings
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient  # noqa: E402

from app import night_api, night_scene as NS  # noqa: E402
from app.main import app  # noqa: E402

OUT = ROOT / "dist" / "static_space"
STEP = 4
N_POOL = 4
KINDS_EN = [night_api.KIND_EN[k] for k in NS.KINDS]

# %% 1. Run the live API for every scene
client = TestClient(app)
if OUT.exists():
    shutil.rmtree(OUT)   # build output of this script only
OUT.mkdir(parents=True)


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


scenes = client.get("/api/night/scenes").json()
pool = []
seed = 6000
while len(pool) < N_POOL:
    sid = f"new{seed}"
    if client.get(f"/api/night/scene/{sid}/thumb").status_code == 200:
        pool.append({"id": sid, "name": f"Random night #{seed}", "note": "a new random layout, decoded ahead of time"})
    seed += 1
scenes["pool"] = pool
save("scenes.json", scenes)

summary = []
for s in scenes["scenes"] + pool:
    sid = s["id"]
    t0 = time.time()
    save(f"{sid}_thumb.json", client.get(f"/api/night/scene/{sid}/thumb").json())
    cap = client.post("/api/night/capture", json={"scene_id": sid, "mask_seed": 100}).json()
    tok = cap["token"]
    res = client.post("/api/night/seance", json={"token": tok}).json()
    cap["token"] = res["token"] = sid
    save(f"{sid}_capture.json", cap)
    save(f"{sid}_seance.json", res)
    c = night_api._captures[tok]
    X, Xh, lab = c["scene"]["X"], c["Xh"].astype(np.float64), c["scene"]["lab"]
    o = STEP // 2
    cubes = np.stack([X[o::STEP, o::STEP], Xh[o::STEP, o::STEP]])          # (2, n, n, 12)
    ln = np.log(np.maximum(cubes, 1e-9))
    lmin, lmax = float(ln.min()), float(ln.max())
    q = np.round((ln - lmin) / (lmax - lmin) * 65535).astype("<u2")
    (OUT / f"{sid}_spectra.bin").write_bytes(q.tobytes())
    save(f"{sid}_spectra.json", {"step": STEP, "n": int(cubes.shape[1]), "lmin": lmin, "lmax": lmax,
                                 "wavelengths_um": scenes["wavelengths_um"], "kinds": KINDS_EN,
                                 "labels": lab[o::STEP, o::STEP].astype(int).ravel().tolist()})
    summary.append((sid, res["score"]["PASS"], round(time.time() - t0, 1)))
    print(sid, "PASS" if res["score"]["PASS"] else "not pass", f"{time.time() - t0:.1f}s", flush=True)

# %% 2. The page, with relative paths and the static flag
html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
html = html.replace('href="/static/style.css"', 'href="style.css"')
html = html.replace('<script src="/static/app.js"></script>',
                    '<script>window.GHOST_STATIC = true;</script>\n  <script src="app.js"></script>')
note = ('<p class="hint"><b>Hosted demo:</b> these nights were decoded by the real pipeline ahead of time '
        '(free static hosting has no Python). To decode new nights live, run the app locally: see '
        '<a href="https://github.com/gaoletian737-byte/ghost-thermal-camera">GitHub</a>.</p>')
marker = '<p class="hint">The scenes are simulated nights'
assert marker in html
html = html.replace(marker, note + "\n      " + marker)
(OUT / "index.html").write_text(html, encoding="utf-8")
shutil.copy2(ROOT / "static" / "style.css", OUT / "style.css")
shutil.copy2(ROOT / "static" / "app.js", OUT / "app.js")
shutil.copy2(ROOT / "space" / "README_static.md", OUT / "README.md")
size = sum(p.stat().st_size for p in OUT.iterdir()) / 2**20
print(f"wrote {len(list(OUT.iterdir()))} files, {size:.1f} MiB to {OUT}")
