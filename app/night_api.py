"""HTTP API for the night demo: one snapshot -> 12 bands -> what a broadband camera cannot find.

Scenes are generated on the fly by app/night_scene.py (no data files): the fixed demo scene (FIXED),
the val / test scenes of data/night25_v3 (never used for training), and new random nights.
Pipeline per seance (no truth is used to reconstruct; truth is only used to score):
  snapshot  Y = sum_c X * Phi, Phi = srnet.mask_patch(512, 512, mask_seed)
  colour    local least squares (app/srnet_night_v5.ls_and_q), then SRNet v5 corrects it where the
            fit is poor  ->  X_hat (512, 512, 12)
  indices   flame index, colour temperature, ghost-fire score (app/mathrecon.indices, reliable pixels)
  objects   connected parts: open flame / embers / hot but not fire / ghost fire
  score     the pass test of app/night_check.py against the scene's labels
"""
from __future__ import annotations

import base64
import io
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel, Field
from scipy import ndimage

from . import mathrecon, night_check as NC, night_scene as NS, srnet

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models" / "srnet_night12_v5_bestpass.pth"
router = APIRouter(prefix="/api/night", tags=["night"])

SCENES = OrderedDict([
    ("demo", {"name": "Graveyard night", "note": "the demo scene (test, never trained on)", "seed": None}),
    ("s5005", {"name": "Hill house night", "note": "test scene, never trained on", "seed": 5005}),
    ("s5001", {"name": "Lonely ghost night", "note": "validation scene", "seed": 5001}),
    ("s5003", {"name": "Pumpkin path night", "note": "validation scene", "seed": 5003}),
    ("s5004", {"name": "Twin graves night", "note": "validation scene", "seed": 5004}),
])
KIND_COLOUR = {"flame": (255, 64, 64), "embers": (64, 160, 255), "hot": (64, 160, 255), "ghostfire": (64, 255, 96)}
KIND_EN = {"背景": "background", "明火": "open flame", "炭火": "embers", "鬼火": "ghost fire (swamp gas)",
           "墓碑": "tombstone", "幽灵": "ghost (a person under a sheet)", "南瓜灯": "jack-o'-lantern",
           "蝙蝠": "bat", "鬼屋": "haunted house"}

_lock = threading.Lock()
_model_lock = threading.Lock()
_scene_cache: "OrderedDict[str, dict]" = OrderedDict()
_captures: "OrderedDict[str, dict]" = OrderedDict()
_busy = threading.Semaphore(2)
_model = None


# ---------------------------------------------------------------- helpers
def _png(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _stretch(img):
    v = img[img > 0]
    p2, p98 = np.percentile(v, (2, 98)) if v.size else (0.0, 1.0)
    return np.clip((img - p2) / max(p98 - p2, 1e-12) * 255.0, 0, 255).astype(np.uint8)


def _stretch_band(img, hot):
    """Band picture (added 2026-12-04): the 2-98% stretch over the pixels that are not hot, so the fires
    clip to white. In nights whose two fire heaps cover ~2% of the picture, the plain stretch spends the
    grey levels on the fires and the swamp gas drops to about 1 grey level above the sky."""
    v = img[(img > 0) & ~hot]
    if v.size == 0:
        return _stretch(img)
    p2, p98 = np.percentile(v, (2, 98))
    return np.clip((img - p2) / max(p98 - p2, 1e-12) * 255.0, 0, 255).astype(np.uint8)


def _overlay(base_grey: np.ndarray, rgba: np.ndarray, dim: float = 0.55) -> np.ndarray:
    """Dimmed grey background with an RGBA layer on top -> RGB uint8."""
    g = (base_grey.astype(np.float64) * dim)[..., None].repeat(3, -1)
    a = rgba[..., 3:4] / 255.0
    return np.clip(g * (1 - a) + rgba[..., :3] * a, 0, 255).astype(np.uint8)


def _cmap(values, mask, lo, hi, name, fade=None):
    """Colour map over a grey picture. fade=(a, b): opacity ramps from 0 at value a to 1 at b."""
    import matplotlib
    cm = matplotlib.colormaps[name]
    v = np.nan_to_num(values)
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    rgba = (cm(t) * 255).astype(np.uint8)
    alpha = np.ones(v.shape) if fade is None else np.clip((v - fade[0]) / (fade[1] - fade[0]), 0, 1)
    rgba[..., 3] = np.where(mask, alpha * 255, 0).astype(np.uint8)
    return rgba


def _model_get():
    global _model
    with _model_lock:
        if _model is None:
            from . import srnet_night_v5 as SN
            if not WEIGHTS.is_file():
                raise HTTPException(503, f"weights missing: {WEIGHTS.name}")
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            m, mu, sd = SN.load(WEIGHTS, device=dev)
            _model = (SN, m, mu, sd, dev)
        return _model


def _params(scene_id: str) -> dict:
    if scene_id in SCENES:
        seed = SCENES[scene_id]["seed"]
        return NS.FIXED if seed is None else NS.sample(seed, 2)
    if scene_id.startswith("new"):
        try:
            seed = int(scene_id[3:])
        except ValueError:
            raise HTTPException(422, "new scenes are named new<seed>, e.g. new7001") from None
        if not 6000 <= seed <= 10 ** 6:
            raise HTTPException(422, "new<seed>: seed must be 6000 .. 1000000 (5000-5999 are the dataset)")
        for s in range(seed, seed + 50):
            p = NS.sample(s, 2)
            if p is not None:
                return p
        raise HTTPException(422, "could not place a scene near this seed")
    raise HTTPException(404, f"unknown scene {scene_id!r}")


def _scene(scene_id: str) -> dict:
    with _lock:
        if scene_id in _scene_cache:
            _scene_cache.move_to_end(scene_id)
            return _scene_cache[scene_id]
    p = _params(scene_id)
    X, lab, inst, _, _ = NS.build(p)
    X = X.astype(np.float64)
    sc = {"id": scene_id, "X": X, "lab": lab, "inst": inst, "T_ref": None,
          "bb_png": _png(_stretch(X.sum(2))), "seed": p["seed"]}
    with _lock:
        _scene_cache[scene_id] = sc
        while len(_scene_cache) > 8:
            _scene_cache.popitem(last=False)
    return sc


def _objects(ind, lab):
    """Connected parts of what the 12 bands say, with their colour temperature.
    Flame pixels closer than 3 px are merged, so one fire is one object."""
    out = []
    T = ind["T_colour"]
    flame = ndimage.binary_closing(ind["is_flame"], iterations=3) & ind["hot"]
    for kind, mask, min_px in (("flame", flame, 6), ("hot", ind["hot"] & ~flame, 4),
                               ("ghostfire", ind["is_ghostfire"], 30)):
        comp, n = ndimage.label(mask)
        for i in range(1, n + 1):
            m = comp == i
            if m.sum() < min_px:
                continue
            ys, xs = np.nonzero(m)
            o = {"kind": kind, "x": int(round(xs.mean())), "y": int(ys.min()), "y_bottom": int(ys.max()),
                 "pixels": int(m.sum())}
            if kind != "ghostfire":
                o["T_K"] = int(round(float(np.median(T[m]))))
                if kind == "hot":
                    o["kind"] = "embers" if o["T_K"] > 600 else "hot"
            out.append(o)
    return out


def _score(ind, lab, inst, T_ref):
    """night_check.pass_test_reliable, computed from the indices already at hand."""
    gas = lab == NC.GAS
    parts = [gas & (inst == i) for i in np.unique(inst[gas])]
    near = ndimage.binary_dilation(gas, iterations=8)
    c1, c2 = NC.fire_cores(lab)
    det = ind["is_ghostfire"]
    hits = [float((det & m).sum() / m.sum()) for m in parts]
    r = {"wisp_hit": [round(h, 2) for h in hits], "false_far": int((det & ~near).sum()),
         "flame_idx": [round(float(np.median(ind["flame"][c1])), 3), round(float(np.median(ind["flame"][c2])), 3)],
         "embers_as_flame": round(float((ind["is_flame"] & (lab == NC.EMBER)).sum() / max((lab == NC.EMBER).sum(), 1)), 3),
         "T": [round(float(np.median(ind["T_colour"][c1]))), round(float(np.median(ind["T_colour"][c2])))],
         "T_ref": [round(T_ref[0]), round(T_ref[1])]}
    r["checks"] = {
        "every ghost fire found (>= 20% of its pixels)": bool(parts) and min(hits) >= 0.20,
        "false ghost-fire pixels <= 50": r["false_far"] <= 50,
        "flame shows the 4.18 um CO2 bump (>= 0.15)": r["flame_idx"][0] >= 0.15,
        "embers show no bump (<= 0.05)": r["flame_idx"][1] <= 0.05,
        "embers read as flame <= 10%": r["embers_as_flame"] <= 0.10,
        "temperatures within 10%": abs(r["T"][0] / T_ref[0] - 1) <= 0.10 and abs(r["T"][1] / T_ref[1] - 1) <= 0.10,
    }
    r["PASS"] = all(r["checks"].values())
    return r


# ---------------------------------------------------------------- models
class CaptureIn(BaseModel):
    scene_id: str = "demo"
    mask_seed: int = Field(100, ge=0, le=10 ** 6)


class SeanceIn(BaseModel):
    token: str


# ---------------------------------------------------------------- routes
@router.get("/scenes")
def scenes():
    return {"scenes": [{"id": k, **{kk: v for kk, v in s.items() if kk != "seed"}} for k, s in SCENES.items()],
            "wavelengths_um": [round(float(w), 3) for w in NS.WL],
            "device": "cuda" if torch.cuda.is_available() else "cpu"}


@router.get("/scene/{scene_id}/thumb")
def thumb(scene_id: str):
    sc = _scene(scene_id)
    return {"id": scene_id, "broadband_png": sc["bb_png"]}


@router.post("/capture")
def capture(body: CaptureIn):
    t0 = time.time()
    sc = _scene(body.scene_id)
    Phi = srnet.mask_patch(512, 512, body.mask_seed).astype(np.float64)
    Y = (sc["X"] * Phi).sum(2)
    tok = secrets.token_urlsafe(12)
    with _lock:
        _captures[tok] = {"scene": sc, "Phi": Phi, "Y": Y, "mask_seed": body.mask_seed, "result": None}
        while len(_captures) > 20:
            _captures.popitem(last=False)
    X = sc["X"]
    hot_truth = mathrecon.hot_mask(X)
    comp, n = ndimage.label(hot_truth)
    spots = []
    for i in range(1, n + 1):
        m = comp == i
        if m.sum() >= 30:
            ys, xs = np.nonzero(m)
            spots.append({"x": int(round(xs.mean())), "y": int(ys.min()), "pixels": int(m.sum())})
    return {"token": tok, "scene_id": body.scene_id, "mask_seed": body.mask_seed,
            "snapshot_png": _png(_stretch(Y)), "broadband_png": sc["bb_png"],
            "mask_png": _png((Phi[:, :, 0] * 255).astype(np.uint8)),
            "hot_spots": spots, "seconds": round(time.time() - t0, 2)}


@router.post("/seance")
def seance(body: SeanceIn):
    cap = _captures.get(body.token)
    if cap is None:
        raise HTTPException(404, "capture expired or unknown; capture again")
    if cap["result"] is not None:
        return cap["result"]
    if not _busy.acquire(timeout=1):
        raise HTTPException(503, "the spirits are busy, try again in a minute")
    try:
        SN, model, mu, sd, dev = _model_get()
        sc, Phi, Y = cap["scene"], cap["Phi"], cap["Y"]
        t0 = time.time()
        ls, q = SN.ls_and_q(Y, Phi)
        t_ls = time.time() - t0
        t0 = time.time()
        with _model_lock:
            Xh = SN.reconstruct(Y, Phi, model, mu, sd, ln_s_ls=ls, q=q, device=dev)
        t_net = time.time() - t0
        t0 = time.time()
        rel = NC.reliable_mask(q, mathrecon.hot_mask(Xh))
        ind = mathrecon.indices(Xh, rel)
        t_ind = time.time() - t0
        X, lab, inst = sc["X"], sc["lab"], sc["inst"]
        if sc["T_ref"] is None:
            sc["T_ref"] = NC.truth_T(X, lab)   # truth, only used to score
        grey = _stretch(X.sum(2))
        det = np.zeros(X.shape[:2] + (4,), np.uint8)
        det[ind["hot"] & ~ind["is_flame"]] = (*KIND_COLOUR["embers"], 240)
        det[ind["is_flame"]] = (*KIND_COLOUR["flame"], 240)
        det[ind["is_ghostfire"]] = (*KIND_COLOUR["ghostfire"], 190)
        hot = ind["hot"]
        hot_h = ndimage.binary_dilation(hot, iterations=2)                    # each cube's own hot pixels
        hot_t = ndimage.binary_dilation(mathrecon.hot_mask(X), iterations=2)
        res = {
            "token": body.token,
            "decoded_png": _png(_overlay(grey, det, 0.75)),
            "bands_decoded": [_png(_stretch_band(Xh[..., k], hot_h)) for k in range(12)],
            "bands_true": [_png(_stretch_band(X[..., k], hot_t)) for k in range(12)],
            "flame_png": _png(_overlay(grey, _cmap(ind["flame"], hot, -0.1, 0.3, "coolwarm"), 0.45)),
            "temperature_png": _png(_overlay(grey, _cmap(ind["T_colour"], hot, 400, 1400, "inferno"), 0.45)),
            "ghost_png": _png(_overlay(grey, _cmap(np.clip(ind["ghost"], 0, 10), ind["ghost"] != 0, 0, 10,
                                                    "viridis", fade=(1.5, 5.0)), 0.45)),
            "objects": _objects(ind, lab),
            "score": _score(ind, lab, inst, sc["T_ref"]),
            "seconds": {"least_squares": round(t_ls, 2), "srnet": round(t_net, 2), "indices": round(t_ind, 2)},
            "device": str(dev),
        }
        cap["Xh"] = Xh.astype(np.float32)
        cap["result"] = res
        return res
    finally:
        _busy.release()


@router.get("/spectrum")
def spectrum(token: str, x: int, y: int):
    cap = _captures.get(token)
    if cap is None:
        raise HTTPException(404, "capture expired or unknown")
    if not (0 <= x < 512 and 0 <= y < 512):
        raise HTTPException(422, "pixel must be inside 512 x 512")
    X = cap["scene"]["X"]
    out = {"wavelengths_um": [round(float(w), 3) for w in NS.WL], "true": X[y, x].tolist(),
           "label": KIND_EN[NS.KINDS[int(cap["scene"]["lab"][y, x])]]}
    if "Xh" in cap:
        out["decoded"] = cap["Xh"][y, x].astype(float).tolist()
    return out
