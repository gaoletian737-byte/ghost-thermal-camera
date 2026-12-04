# Design: Ghost Thermal Camera

## Overview

A FastAPI server owns all numerics (NumPy + PyTorch). A single static HTML/JS page is the
UI. A séance streams progress to the page with Server-Sent Events (SSE).

```
Browser (static/index.html)
   |  GET /api/scenes, POST /api/encode, POST /api/seance
   |  GET /api/seance/{id}/events  (SSE stream)
   v
FastAPI (app/main.py)
   |-> data.py      load MASTER chunk or synthetic cube, crop
   |-> optics.py    build Phi, forward model Y = sum(X * Phi)
   |-> dip.py       U-Net, warm start, loss, early stop, cancel
   |-> metrics.py   PSNR, SSIM, per-band PSNR
   |-> render.py    2%-98% stretch, PNG/base64, false colour
```

## Components and interfaces

### data.py

- `list_scenes() -> list[Scene]`
- `load_cube(scene_id, crop: tuple[int,int,int,int]) -> (X: float32[H,W,12], wavelengths: float32[12])`
- MASTER chunk format (from the author's files): HDF5 with datasets `gt_cube` `(512, 716, 12)` and `wavelengths`.
- Real data facts (checked 2026-12-03 on `..._V02_MI/chunk_01.h5`): wavelengths 3.281-5.118 um, values -0.145 to 4.24, mean 1.41. Negative pixels exist; Softplus output cannot reach them, so they set a small error floor.
- Synthetic fallback: Planck radiance mixtures (seed 42) at the 12 MASTER wavelengths.

### optics.py

- `make_mask(h, w, c, seed) -> float32[H,W,C]` using `np.random.default_rng(seed).random(...)`.
- `forward(X, Phi) -> float32[H,W]`: `np.sum(X * Phi, axis=2)`.
- Torch twin `forward_t(X_t, Phi_t)`: `torch.sum(X_t * Phi_t, dim=1, keepdim=True)` with tensors `(1, C, H, W)`.
- Optional noise (off by default): additive Gaussian on `Y` with a stated sigma.

### dip.py

Network, same structure as in the author's earlier, unpublished lab notebook:

| Part | Layers |
|---|---|
| down1 | 2 x (Conv3x3 reflect, BN, LeakyReLU 0.2), 32 -> 64, MaxPool 2 |
| down2 | same, 64 -> 128, MaxPool 2 |
| center | 2 x conv, 128 -> 256 |
| up1 | bilinear x2, concat skip, 384 -> 128 |
| up2 | bilinear x2, concat skip, 192 -> 64 |
| final | Conv1x1 64 -> 12, Softplus |

Optimisation defaults (from the notebook, configurable):

| Setting | Default |
|---|---|
| input `z` (warm start) | `Y` repeated to 32 channels + N(0, 0.01) noise |
| optimiser | Adam, lr 1e-3 |
| loss | `MSE(forward_t(Xhat, Phi), Y) + tau * TV(Xhat)`, tau = 1e-3 |
| TV | mean abs difference along H plus along W |
| max iterations | 1000 |
| early stop | patience 50, min_delta 1e-4, restore best weights |

Change from the notebook (stated on purpose): the notebook restores the best weights and
then calls `model.eval()`, which switches BatchNorm to running statistics, so the final
image is not the one that produced the best loss. The app keeps the network output from
the best-loss iteration instead, so the image and the reported best loss match.

`run_seance(Phi, Y, cfg, on_progress, cancel_event) -> Result` runs in a worker
thread. It calls `on_progress` every `cfg.report_every` (default 10) iterations and checks
`cancel_event` every iteration.

### metrics.py

- `psnr(X, Xhat)` and `ssim(X, Xhat)` from scikit-image, `data_range = X.max() - X.min()`, `channel_axis=2` for SSIM.
- `band_psnr(X, Xhat) -> float[12]`.

### render.py

- `stretch(band) -> uint8`: 2%-98% percentile stretch over pixels > 0, same as the notebook.
- `to_png_b64(uint8 array) -> str`.
- `false_colour(X)`: three bands mapped to RGB for the scene preview.

### main.py (HTTP API)

| Route | Body / params | Returns |
|---|---|---|
| `GET /api/scenes` | | scene list, max crop for this host |
| `POST /api/encode` | scene, crop, seed, noise | snapshot PNG, mask PNG for a band, session token |
| `POST /api/seance` | token, cfg | séance id (409 if one is running) |
| `GET /api/seance/{id}/events` | | SSE: `progress`, `done`, `error`, `cancelled` |
| `POST /api/seance/{id}/banish` | | 202 |
| `GET /api/seance/{id}/band/{k}` | `kind=true|pred` | PNG |
| `GET /api/seance/{id}/spectrum` | `x, y` | true and predicted 12-point spectra |

State lives in memory, keyed by token. One worker thread per séance. A host-wide cap of
2 concurrent séances protects the free CPU host.

### Front end (static/)

Four panels in a row, one per step: **Choose -> Encode -> Summon -> Compare**.
Fog overlay opacity follows `1 - normalised progress`. Slider compare uses two stacked
canvases with a clip rectangle. Spectrum plot is a small inline SVG. No build step.

## Data models

```python
@dataclass
class SeanceConfig:
    iterations: int = 1000
    lr: float = 1e-3
    tau: float = 1e-3
    z_dim: int = 32
    patience: int = 50
    min_delta: float = 1e-4
    report_every: int = 10
    torch_seed: int = 0

@dataclass
class Result:
    Xhat: np.ndarray          # (H, W, 12), float32, >= 0
    iterations_run: int
    stopped_early: bool
    best_loss: float
    device: str
```

## Error handling

| Case | Behaviour |
|---|---|
| MASTER file missing | synthetic scene, labelled "synthetic" |
| crop not divisible by 4 or too large | 422 with the allowed sizes |
| second séance from same token | 409 with a plain message |
| host cap reached | 503 "the spirits are busy, try again in a minute" |
| NaN in loss | stop, send `error` event, keep last good weights |
| client disconnects | cancel the séance |

## Correctness properties (property-based tests, Hypothesis)

1. **Linearity**: `forward(a*X1 + b*X2, Phi) == a*forward(X1, Phi) + b*forward(X2, Phi)` (within float tolerance).
2. **Shape**: `forward` maps `(H, W, C)` to `(H, W)` for any valid H, W, C.
3. **Determinism**: same `(h, w, c, seed)` gives the same mask; values lie in `[0, 1)`.
4. **Torch/NumPy agreement**: `forward_t` equals `forward` after permuting axes.
5. **Non-negative output**: the U-Net output is `>= 0` for any input.
6. **Stretch range**: `stretch` output is `uint8` in `[0, 255]`, including constant bands.
7. **Metric sanity**: `psnr(X, X)` is infinite; `ssim(X, X) == 1`.
8. **Shape round trip**: U-Net output shape equals `(1, 12, H, W)` for every H, W divisible by 4 and at least 8.
   (Found by Hypothesis on 2026-12-03: side 4 fails, because the bottleneck is 1 px and reflect padding needs 2. The app's minimum crop is 16.)

## Testing strategy

- `pytest` + `hypothesis` for the properties above (fast, CPU).
- One smoke test: 32 x 32 synthetic crop, 30 iterations, loss goes down, no NaN.
- One API test with FastAPI `TestClient`: encode, start séance, receive at least one `progress` and one `done` event.
- Manual: full 512 x 716 run on a local RTX 3060 Ti for the demo video, numbers recorded with settings.

## Deployment

- Local: `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
- Public: Hugging Face Space (Docker SDK, CPU basic). `MAX_CROP=128` set by environment.

## Version 2: the night pipeline (added 2026-12-04, after it was built)

This is the version that was submitted. It replaced the DIP / MASTER design above once the experiments
showed that brightness metrics (PSNR, SSIM) hardly tell an ideal broadband camera from the 12-band one
(tasks 11-14). The sections above are kept as the first design.

```
Browser (static/index.html, static/app.js)
   |  GET /api/night/scenes, GET /api/night/scene/{id}/thumb
   |  POST /api/night/capture, POST /api/night/seance, GET /api/night/spectrum
   v
FastAPI (app/main.py includes app/night_api.py)
   |-> night_scene.py     build the night (FIXED = demo scene; sample(seed) = new layouts)
   |-> srnet.py           mask_patch(512, 512, seed); snapshot Y = sum_k Phi_k X_k, noise-free
   |-> srnet_night_v5.py  local least squares + gated SRNet -> decoded cube
   |-> mathrecon.py       indices on reliable pixels: flame index, colour temperature, ghost score
   |-> night_check.py     pass test against the simulation's truth (only to score)
```

### Components

- `night_scene.py`: physics-based night generator, 512 x 512 x 12 (3.28-5.12 um): sky emission, path
  absorption, graves, a ghost, pumpkins with candles, a haunted house with a hot flue, an open flame and
  an ember heap made equally bright in broadband pixel by pixel, methane wisps against the sky.
  `FIXED` rebuilds the demo scene bit for bit. Labels used by the pass test: 1 flame, 2 embers, 3 gas.
- `srnet.py` `mask_patch(h, w, seed)`: a window of one random 1024 x 1024 x 12 mask (seed 2024),
  divided by its maximum. The web app uses window 100.
- `srnet_night_v5.py`: local weighted least squares in 8 x 8 windows (stride 2) gives a colour and a
  misfit `q` per pixel. Gate `G = sigmoid(4 ln(q / (10 median q)))`. SRNet (Bian et al., Nature 2024;
  network code fetched at setup) corrects the least-squares colour only where `G` is high, which is at
  fires and edges. Brightness comes from each pixel's own measurement.
- `mathrecon.py` `indices(A, reliable)`:
  - flame index: how far ln(L * lambda^5) at 4.18 um sticks out above the straight line (in 1/lambda)
    from 4.06 to 4.67 um; a flame pixel is hot (brightness temperature at 4.06 um > 400 K) with index > 0.08;
  - colour temperature from 3.90 and 4.97 um (Wien form), so no emissivity is needed;
  - ghost score: matched filter for "3.28 um up, 3.44 um up by 0.48 of that, the rest unchanged" on
    ln radiance minus its 25-px local mean, whitened by the background covariance, on reliable pixels
    only (misfit < 5 x median, away from hot pixels); detections are score > 5 in parts of >= 30 px.
- `night_check.py`: the pass test. Every wisp has >= 20% of its pixels detected; <= 50 detections
  farther than 8 px from any wisp; flame index >= 0.15 for the flame and <= 0.05 for the embers;
  <= 10% of the embers read as flame; both colour temperatures within 10% of the truth's.
- `night_api.py`, `static/`: the web app. Scenes are generated on the fly, so no data download is needed.
- `scripts/build_static_demo.py`, `space/README_static.md`: the hosted demo, 9 nights decoded ahead of
  time by the same API and replayed by the same page (`window.GHOST_STATIC`).
- `scripts/eval_night_web_path.py`: the README results table, scored with the web app's own code path.

### Testing

- `tests/test_night.py`, `tests/test_night_api.py` and the property tests above; 30 tests in all.
- Training and evaluation scripts keep the demo scene out of training and validation (checked by its
  SHA256).

### Deployment

- Local: `python scripts/fetch_srnet_arch.py`, then `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`.
- Public: free Hugging Face Spaces run no Python, so the public URL is a static Space. `space/Dockerfile*`
  build the live night app for a plan that runs Python, and fetch SRNet's network code during the build.

### Band pictures (added 2026-12-04)

Section 4 of the page shows each band stretched to 0-255 over the pixels that are not hot
(`night_api._stretch_band`; hot = `mathrecon.hot_mask` of the cube shown, grown by 2 px), so the fires
clip to white. The plain 2-98% stretch over all pixels spent the grey levels on the fires in nights
whose two heaps cover about 2% of the picture, and the swamp gas (3-6% above the sky at 3.28 and
3.44 um) dropped to about 1 grey level. Other pictures (broadband, snapshot, overlays) keep the plain stretch.
