# 👻 Ghost Thermal Camera

**One snapshot. Twelve colours of heat. See what a thermal camera can't.**

Kiroween 2026 entry, **Frankenstein** category: metasurface optics + compressive imaging + a trained
network + spectral physics, stitched into one haunted web app.

- Live app: [huggingface.co/spaces/letian-gao/ghost-thermal-camera](https://huggingface.co/spaces/letian-gao/ghost-thermal-camera)
  — a free static Space that replays 9 nights the real pipeline decoded ahead of time (Hugging Face
  runs Python Spaces only on a paid plan). To decode new nights live, run the app locally (below).
- Demo video (2 min 24 s, English voice-over and captions): [youtu.be/wgA4IjgteLs](https://youtu.be/wgA4IjgteLs)
- How Kiro was used: [KIRO.md](https://github.com/gaoletian737-byte/ghost-thermal-camera/blob/main/KIRO.md) · Spec: [`.kiro/specs/ghost-thermal-camera/`](https://github.com/gaoletian737-byte/ghost-thermal-camera/tree/main/.kiro/specs/ghost-thermal-camera)

![Ordinary thermal camera vs ghost camera](https://raw.githubusercontent.com/gaoletian737-byte/ghost-thermal-camera/main/docs/demo_srnet_night_en.png)

## Why

An ordinary thermal camera adds up all of 3–5 µm into one number per pixel. It sees *how bright*,
never *what colour*. On Halloween night that hides three things:

| What | Ordinary thermal camera | Ghost camera (12 bands) |
|---|---|---|
| An open flame and a heap of embers | Two identical hot spots (broadband ratio 1.000) | The flame's hot CO₂ makes a bump at 4.18 µm; the embers don't |
| How hot each one is | Brightness mixes temperature, emissivity and size | 3.90 / 4.97 µm ratio gives temperature without emissivity |
| Swamp gas (the "ghost fire", will-o'-the-wisp) | Changes the picture by 0.1% | Only 3.28 and 3.44 µm brighten, so it stands out |
| A hot chimney flue | Another hot spot | ~440 K, no bump: hot, but not a fire |

## How it works

1. **Encode.** A random metasurface in front of one detector gives every pixel its own transmission in
   each of 12 mid-wave infrared bands (3.28–5.12 µm). One exposure records the coded "ghost image":
   `y = Σ_k Φ_k · x_k`.
2. **Decode (the séance).** Local weighted least squares (no training) recovers the colour wherever the
   scene is smooth. SRNet, trained on 20 simulated nights, corrects only the pixels that this fit
   explains poorly: fires and edges. Brightness comes from each pixel's own measurement.
3. **Read the colours of heat.** Flame index (4.18 µm bump), colour temperature (3.90 / 4.97 µm) and a
   matched filter for methane (3.28 + 3.44 µm).

## Results

Noise-free snapshots, SRNet mask windows 100, 101, 102. Scenes never used in training. Scored with the
web app's own code path: `python scripts/eval_night_web_path.py` (about 1 min on a CPU).
"Pass" = every ghost fire has ≥ 20% of its pixels found, ≤ 50 false ghost-fire pixels, flame index
≥ 0.15 for the flame and ≤ 0.05 for the embers, ≤ 10% of the embers read as flame, temperatures
within 10% of the truth.

| Scene | Ghost fires found | False pixels | Flame index (flame / embers) | Embers read as flame | Temperature (flame / embers) | Pass |
|---|---|---|---|---|---|---|
| Demo scene, mask 100 | 38 / 66 / 58 % | 0 | 0.34 / −0.01 | 0.1% | 1231 / 906 K (truth 1190 / 906) | ✓ |
| Demo scene, mask 101 | 37 / 65 / 59 % | 0 | 0.34 / −0.01 | 0.1% | 1223 / 907 K | ✓ |
| Demo scene, mask 102 | 38 / 66 / 57 % | 0 | 0.34 / −0.01 | 0.1% | 1231 / 907 K | ✓ |
| Test scene 5005, masks 100–102 | 50–68 % | 0 | 0.28–0.30 / −0.01 | 0–0.1% | 1273–1291 / 946–947 K (truth 1279 / 944) | ✓ |
| 4 new random nights (6000–6003), mask 100 | 44–69 % | 0 | 0.30–0.36 / −0.01 | 0–0.2% | flame within 9%, embers within 0.3% of the truth | ✓ |

An earlier version of this table came from the training script's own check, which reads the
least-squares colour from a float16 cache; that rounding lowered the ghost-fire hits by about 6 points
(demo scene, mask 100: 32 / 60 / 52 %). The web app computes the colour live, as above.

A séance takes about 6 s on a 2-thread CPU in our test (least squares 5.0 s, SRNet 0.7 s, indices 0.5 s).

What did **not** work:

| Try | Result |
|---|---|
| SRNet alone (`app/srnet_night.py`, v1) | Colour error ~2%; the two heaps come out identical; no ghost fire |
| SRNet correcting least squares everywhere (v3) | Its ~1% changes in the sky hide the 5% gas signal |
| PnP-GAP with FFDNet (KAIR) instead of TV | Worse than TV on these scenes |
| Training-free only (`app/mathrecon.py`) | Passes too, but takes ~80 s per scene |

## Honest notes

- The scenes are simulated (`app/night_scene.py`). Temperatures, sky and flame emissivities, the
  path absorption and the CH₄ absorption (25% in band 1) are assumed values, not measurements.
- The snapshot is noise-free. The training-free method loses the ghost fire at 0.1% sensor noise;
  SRNet v5 has not been tested with noise yet.
- The ghost-fire score is judged on pixels the least-squares fit explains well (misfit < 5 × median);
  over the whole image it gives about 300 false pixels.
- 20 training scenes from the same generator as the test scenes; the demo scene itself was never used
  for training or validation.

## Run locally

```
pip install -r requirements.txt
python scripts/fetch_srnet_arch.py        # SRNet's code, fetched from its authors (see Credits)
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Scenes are generated on the fly; no data download is needed.

Reproduce the network (one GPU, about 1.5 h in total):

```
python scripts/make_night_dataset.py night25_v3          # 20 train / 3 val / 2 test, demo scene included
python scripts/precompute_local_ls_v2.py && python scripts/precompute_local_ls_q.py
python scripts/precompute_local_ls_v3.py
python -u scripts/train_srnet_night_v3.py --iters 20000   # stopped at 11k in our run
python -u scripts/train_srnet_night_v4.py --iters 20000 --init models/srnet_night12_v3_bestl1.pth   # stopped at 6k
python -u scripts/train_srnet_night_v5.py --iters 15000 --init models/srnet_night12_v4_bestpass.pth
```

## Map

| Path | What |
|---|---|
| `app/night_scene.py` | Night scene generator; `FIXED` rebuilds the demo scene bit for bit |
| `app/night_check.py` | The pass test |
| `app/mathrecon.py` | Training-free reconstruction (PnP-GAP + TV, local least squares) and the indices |
| `app/srnet_night_v5.py` | SRNet correcting least squares where its fit is poor |
| `app/night_api.py`, `static/` | The web app |
| `app/optics.py`, `app/dip.py`, `app/srnet.py`, `app/haunted.py` | The first version: MASTER airborne data, DIP and SRNet engines, dataset v1 |
| `scripts/` | Dataset, training, evaluation and figure scripts |
| `space/`, `scripts/build_static_demo.py` | The hosted static demo (results of the real pipeline, replayed by the same page) |
| `space/Dockerfile*`, `scripts/deploy_space.py` | A live Docker Space, for a Hugging Face plan that runs Python |

## Credits

- SRNet: Bian *et al.*, "A broadband hyperspectral image sensor with high spatio-temporal resolution",
  *Nature* 2024. Its network code ([YuzheZhang-1999/HyperspecI](https://github.com/YuzheZhang-1999/HyperspecI))
  has no license, so it is not in this repository; `scripts/fetch_srnet_arch.py` downloads the pinned
  version. Our weights are trained by us: the night model on our own simulated scenes, and the
  first-version model on public NASA MASTER data.
- PnP-GAP: Yuan *et al.*, "Plug-and-Play Algorithms for Large-scale Snapshot Compressive Imaging",
  CVPR 2020 ([PnP-SCI](https://github.com/liuyang12/PnP-SCI)); re-implemented here with a TV prior.
- MASTER airborne data (NASA) for the first version and its band statistics.
- The idea of reading flames from the 4.3 µm CO₂ emission follows the MODIS / fire remote-sensing literature.

The first README is kept at [docs/README_v1.md](docs/README_v1.md).

## License

MIT, see [LICENSE](LICENSE).
