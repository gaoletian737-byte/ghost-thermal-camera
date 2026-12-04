"""HTTP API. Run locally:  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"""
from __future__ import annotations

import asyncio
import io
import json
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import data, metrics, optics, render, srnet
from .dip import SeanceConfig, pick_device, run_seance

MAX_SESSIONS = 20
SESSION_TTL_S = 30 * 60
HOST_CAP = 2  # concurrent seances on this host
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Ghost Thermal Camera")


# ---------------------------------------------------------------- state

@dataclass
class Session:
    token: str
    scene: data.Scene
    crop: tuple[int, int, int, int]
    seed: int
    noise: float
    X: np.ndarray
    Phi: np.ndarray
    Y: np.ndarray
    wavelengths: np.ndarray
    engine: str = "dip"
    created: float = field(default_factory=time.time)
    seance_id: str | None = None


@dataclass
class Seance:
    id: str
    session: Session
    cfg: SeanceConfig
    preview_band: int
    cancel: threading.Event = field(default_factory=threading.Event)
    events: list[tuple[str, dict]] = field(default_factory=list)
    Xhat: np.ndarray | None = None
    finished: bool = False


_lock = threading.Lock()
_sessions: dict[str, Session] = {}
_seances: dict[str, Seance] = {}


def _running() -> int:
    return sum(1 for s in _seances.values() if not s.finished)


def _gc() -> None:
    """Drop old sessions (and their seances) once they are idle. Caller holds _lock."""
    now = time.time()
    for tok, s in list(_sessions.items()):
        sc = _seances.get(s.seance_id) if s.seance_id else None
        busy = sc is not None and not sc.finished
        if now - s.created > SESSION_TTL_S and not busy:
            _sessions.pop(tok, None)
            if s.seance_id:
                _seances.pop(s.seance_id, None)
    while len(_sessions) > MAX_SESSIONS:
        idle = [s for s in _sessions.values()
                if not (s.seance_id and not _seances[s.seance_id].finished)]
        if not idle:
            break
        oldest = min(idle, key=lambda s: s.created)
        _sessions.pop(oldest.token, None)
        if oldest.seance_id:
            _seances.pop(oldest.seance_id, None)


def _scene(scene_id: str) -> data.Scene:
    for s in data.list_scenes():
        if s.id == scene_id:
            return s
    raise HTTPException(404, f"unknown scene {scene_id!r}")


def _session(token: str) -> Session:
    s = _sessions.get(token)
    if s is None:
        raise HTTPException(404, "session expired or unknown; encode again")
    return s


def _seance(sid: str) -> Seance:
    s = _seances.get(sid)
    if s is None:
        raise HTTPException(404, "unknown seance")
    return s


def _band_ok(k: int, C: int) -> None:
    if not 0 <= k < C:
        raise HTTPException(422, f"band must be 0..{C - 1}")


# ---------------------------------------------------------------- models

class EncodeIn(BaseModel):
    scene_id: str
    crop: tuple[int, int, int, int] = Field(description="top, left, height, width")
    seed: int = 100
    noise: float = Field(0.0, ge=0.0)
    band: int = 0
    engine: str = Field("srnet", pattern="^(srnet|dip)$",
                        description="srnet: trained SRNet + camera noise; dip: unsupervised DIP")


class SeanceIn(BaseModel):
    token: str
    iterations: int = Field(1500, ge=1, le=5000)
    lr: float = Field(1e-3, gt=0, le=1e-1)
    tau: float = Field(1e-4, ge=0, le=1.0)
    patience: int = Field(1500, ge=1, le=5000)
    report_every: int = Field(10, ge=1, le=100)
    preview_band: int = 0


# ---------------------------------------------------------------- routes

@app.get("/api/scenes")
def scenes():
    return {
        "scenes": [asdict(s) | {"path": None} for s in data.list_scenes()],
        "max_crop": data.max_crop(),
        "min_crop": data.MIN_CROP,
        "device": str(pick_device()),
    }


@app.post("/api/encode")
def encode(body: EncodeIn):
    scene = _scene(body.scene_id)
    try:
        X, wl = data.load_cube(scene, body.crop)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    _band_ok(body.band, X.shape[2])
    if body.engine == "srnet":
        if not srnet.available():
            raise HTTPException(503, "SRNet weights are not installed on this host; use engine=dip")
        if body.noise > 0.05:
            raise HTTPException(422, "for srnet, noise is relative to max(Y); trained range is 0..3/255")
        try:
            Phi = srnet.mask_patch(X.shape[0], X.shape[1], body.seed)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        Y = srnet.measure(X, Phi, body.noise, seed=body.seed + 1)
    else:
        Phi = optics.make_mask(*X.shape, seed=body.seed)
        Y = optics.add_noise(optics.forward(X, Phi), body.noise, seed=body.seed + 1)
    s = Session(secrets.token_urlsafe(12), scene, tuple(body.crop), body.seed, body.noise, X, Phi, Y, wl,
                engine=body.engine)
    with _lock:
        _gc()
        _sessions[s.token] = s
    return {
        "token": s.token,
        "engine": s.engine,
        "shape": list(X.shape),
        "wavelengths": [round(float(v), 3) for v in wl],
        "scene": {"id": scene.id, "name": scene.name, "kind": scene.kind},
        "snapshot_png": render.to_png_b64(render.stretch(Y)),
        "mask_png": render.to_png_b64((Phi[:, :, body.band] * 255).astype(np.uint8)),
        "false_colour_png": render.to_png_b64(render.false_colour(X)),
    }


@app.get("/api/encode/{token}/mask/{band}")
def mask_band(token: str, band: int):
    s = _session(token)
    _band_ok(band, s.Phi.shape[2])
    return Response(render.to_png_bytes((s.Phi[:, :, band] * 255).astype(np.uint8)), media_type="image/png")


def _worker(sc: Seance) -> None:
    sess = sc.session
    lims = render.limits(sess.X[:, :, sc.preview_band])

    def progress(info: dict, Xh: np.ndarray) -> None:
        png = render.to_png_b64(render.stretch(Xh[:, :, sc.preview_band], lims))
        sc.events.append(("progress", info | {"preview_png": png}))

    try:
        if sess.engine == "srnet":
            _srnet_worker(sc)
            return
        res = run_seance(sess.Phi, sess.Y, sc.cfg, on_progress=progress, cancel_event=sc.cancel)
        sc.Xhat = res.Xhat
        summary = {
            "settings": {
                "scene": sess.scene.name, "scene_kind": sess.scene.kind, "crop": list(sess.crop),
                "mask_seed": sess.seed, "noise_sigma": sess.noise, "device": res.device,
                "iterations_limit": sc.cfg.iterations, "lr": sc.cfg.lr, "tau": sc.cfg.tau,
                "patience": sc.cfg.patience,
            },
            "iterations_run": res.iterations_run,
            "best_iteration": res.best_iteration,
            "best_loss": res.best_loss,
            "stopped_early": res.stopped_early,
            "seconds": round(res.seconds, 2),
        }
        if res.error:
            sc.events.append(("error", summary | {"message": res.error}))
        elif res.cancelled:
            sc.events.append(("cancelled", summary))
        else:
            X = sess.X
            sc.events.append(("done", summary | {
                "psnr_db": metrics.psnr(X, res.Xhat),
                "ssim": metrics.ssim(X, res.Xhat),
                "band_psnr_db": metrics.band_psnr(X, res.Xhat),
            }))
    except Exception as e:  # report, never hang the stream
        sc.events.append(("error", {"message": f"{type(e).__name__}: {e}"}))
    finally:
        sc.finished = True


def _srnet_worker(sc: Seance) -> None:
    """One forward pass of the trained SRNet. Emits one progress event, then done."""
    sess = sc.session
    res = srnet.reconstruct(sess.Y, sess.Phi)
    sc.Xhat = res.Xhat
    lims = render.limits(sess.X[:, :, sc.preview_band])
    png = render.to_png_b64(render.stretch(res.Xhat[:, :, sc.preview_band], lims))
    sc.events.append(("progress", {"iteration": 0, "seconds": res.seconds, "preview_png": png}))
    X = sess.X
    sc.events.append(("done", {
        "settings": {
            "engine": "srnet", "scene": sess.scene.name, "scene_kind": sess.scene.kind,
            "crop": list(sess.crop), "mask_seed": sess.seed, "device": res.device,
            "noise_sigma_rel": sess.noise,
        },
        "iterations_run": 1,
        "seconds": round(res.seconds, 3),
        "psnr_db": metrics.psnr(X, res.Xhat),
        "ssim": metrics.ssim(X, res.Xhat),
        "band_psnr_db": metrics.band_psnr(X, res.Xhat),
    }))


@app.post("/api/seance")
def start_seance(body: SeanceIn):
    with _lock:
        sess = _session(body.token)
        _band_ok(body.preview_band, sess.X.shape[2])
        if sess.seance_id and not _seances[sess.seance_id].finished:
            raise HTTPException(409, "a seance is already running for this snapshot; banish it first")
        if _running() >= HOST_CAP:
            raise HTTPException(503, "the spirits are busy, try again in a minute")
        cfg = SeanceConfig(iterations=body.iterations, lr=body.lr, tau=body.tau,
                           patience=body.patience, report_every=body.report_every)
        sc = Seance(secrets.token_urlsafe(12), sess, cfg, body.preview_band)
        _seances[sc.id] = sc
        sess.seance_id = sc.id
    threading.Thread(target=_worker, args=(sc,), daemon=True, name=f"seance-{sc.id}").start()
    return {"seance_id": sc.id}


@app.get("/api/seance/{sid}/events")
async def seance_events(sid: str, request: Request, since: int = 0):
    sc = _seance(sid)

    async def stream():
        i, last_beat = max(0, since), time.monotonic()
        while True:
            while i < len(sc.events):
                kind, payload = sc.events[i]
                i += 1
                yield f"id: {i}\nevent: {kind}\ndata: {json.dumps(payload)}\n\n"
            if sc.finished and i >= len(sc.events):
                return
            if await request.is_disconnected():
                sc.cancel.set()  # nobody is watching: stop the seance
                return
            if time.monotonic() - last_beat > 15:
                last_beat = time.monotonic()
                yield ": keep-alive\n\n"
            await asyncio.sleep(0.1)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/seance/{sid}/banish", status_code=202)
def banish(sid: str):
    _seance(sid).cancel.set()
    return {"ok": True}


def _done(sid: str) -> Seance:
    sc = _seance(sid)
    if sc.Xhat is None:
        raise HTTPException(409, "the seance has not finished yet")
    return sc


@app.get("/api/seance/{sid}/band/{k}")
def band_png(sid: str, k: int, kind: str = Query("pred", pattern="^(true|pred)$")):
    sc = _done(sid)
    X = sc.session.X
    _band_ok(k, X.shape[2])
    lims = render.limits(X[:, :, k])  # truth and prediction share one scale
    src = X if kind == "true" else sc.Xhat
    return Response(render.to_png_bytes(render.stretch(src[:, :, k], lims)), media_type="image/png")


@app.get("/api/seance/{sid}/spectrum")
def spectrum(sid: str, x: int, y: int):
    sc = _done(sid)
    X = sc.session.X
    H, W, _ = X.shape
    if not (0 <= x < W and 0 <= y < H):
        raise HTTPException(422, f"pixel must be inside {W} x {H}")
    return {
        "wavelengths": [round(float(v), 3) for v in sc.session.wavelengths],
        "true": X[y, x].tolist(),
        "pred": sc.Xhat[y, x].tolist(),
    }


# ---------------------------------------------------------------- static UI

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")


# ---------------------------------------------------------------- night demo (added 2026-12-04)
from .night_api import router as night_router  # noqa: E402

app.include_router(night_router)
