# Devpost submission (draft to copy from)

> This is the draft written before submitting. The final text is the one on Devpost:
> https://devpost.com/software/ghost-thermal-camera

**Project name:** Ghost Thermal Camera

**Elevator pitch (≤ 200 characters):**
One snapshot, twelve colours of heat: a metasurface thermal camera that tells a real flame from embers, reads temperature, and sees the swamp gas a thermal camera can't.

**Category:** Frankenstein

**Links**
- Code: https://github.com/gaoletian737-byte/ghost-thermal-camera (MIT, `.kiro/` at the root)
- Working app: https://huggingface.co/spaces/letian-gao/ghost-thermal-camera (static replay of 9 nights decoded by the real pipeline; the live server runs locally, see README)
- Demo video: https://youtu.be/wgA4IjgteLs

**Built with:** python, pytorch, numpy, scipy, scikit-image, fastapi, uvicorn, html, javascript, css, hugging-face-spaces, docker, playwright, kiro, kiro-crew

---

## Inspiration

A thermal camera tells you *how bright* something is, never *what colour* its heat is. Two piles on a
Halloween night can look exactly alike to it: one is an open flame, the other is smouldering embers.
And the will-o'-the-wisp of old stories, swamp methane drifting over a graveyard, changes a thermal
picture by a tenth of a percent. Spectral cameras can see all of this, but they scan, filter one band
at a time, or cost a fortune. I work on random metasurfaces that let one detector take all 12 bands in
one shot, so I stitched that optics to a decoder, a neural network and some flame physics.

## What it does

1. **Pick a haunted night** (simulated, 512 × 512 pixels, 12 mid-wave infrared bands, 3.3–5.1 µm).
2. **Take one snapshot** through a random metasurface: one coded "ghost image".
3. **Hold the séance**: decode all 12 bands from that single snapshot in about 6 s.
4. **Read the colours of heat**:
   - *Flame index*: hot CO₂ in a real flame makes a bump at 4.18 µm; embers and a hot chimney don't.
   - *Colour temperature* from 3.90 / 4.97 µm, without knowing emissivity.
   - *Ghost-fire score*: only 3.28 and 3.44 µm brighten where methane hangs in front of the cold sky.
5. Click any pixel to compare its decoded spectrum with the truth, and see a scoreboard of checks.

## How we built it

- **Optics model**: y = Σ_k Φ_k · x_k, one random transmission per pixel and band.
- **Scenes**: a physics-based night generator (sky emission, path absorption, graves, ghost, pumpkins
  with candles, a haunted house, a flame and an ember heap made equally bright pixel by pixel, methane
  wisps). One fixed demo scene, plus 24 more: 20 to train, 3 to validate, 1 more to test.
- **Decoder**: local weighted least squares (no training) recovers the colour where the scene is
  smooth; SRNet (Bian et al., Nature 2024), trained on our 20 nights, corrects only the pixels that
  fit poorly — fires and edges. A sigmoid gate on the fit's own misfit decides where SRNet may act.
- **App**: FastAPI + one static page (plain HTML/CSS/JS), scenes generated on the fly. The hosted
  version is a free static Hugging Face Space that replays 9 nights the real pipeline decoded; the
  live server runs locally.
- **Kiro**: spec-driven (14 tasks), three steering docs (physics and honesty, product, tech), two
  hooks (written for the Kiro IDE; they did not run in Kiro Crew), Hypothesis property tests, and
  Kiro Crew's memory, long-job monitoring, work ledger and browser automation. Details in KIRO.md.

## Challenges we ran into

- The first themed dataset made warm targets brightest in the CO₂ bands — atmospheric absorption was
  applied to the background but not to the targets. Fixed by rebuilding the scenes from physics.
- PSNR and SSIM hardly tell an ideal broadband camera from the 12-band one, because they measure
  brightness. We moved to tests of what only colour can tell.
- SRNet alone reached ~2% colour error and could not tell the two heaps apart; the methane signal is
  5% in one band. Letting SRNet correct a least-squares estimate everywhere hid the gas again. The
  gate (SRNet only where the fit is poor) finally passed every check.
- A power cut wiped a file and took the GPU server down mid-project; training moved to a desktop GPU.

## Accomplishments that we're proud of

- On scenes never used in training (the demo night, a test night and 4 random nights), from one
  noise-free snapshot: every methane wisp found (37–69% of its pixels, 0 false pixels), the flame and
  the embers told apart (flame index 0.28–0.36 vs about −0.01, ≤ 0.2% of the embers read as flame),
  and temperatures within 10% for the flame and 1% for the embers (demo night: 1231 K vs 1190 K,
  906 K vs 906 K).
- Everything that failed is in the README, with numbers.

## What we learned

That the honest test is not "is the picture sharp?" but "can you tell what only the spectrum can tell?",
and that a classical estimate plus a gated network can beat the network alone.

## What's next

Sensor noise (the training-free method loses the gas at 0.1% noise; the SRNet version has not been tested with noise yet), real metasurface masks, and real
night-time measurements.

---

## YouTube (published 2026-12-04: https://youtu.be/wgA4IjgteLs, public)

**Title:** Ghost Thermal Camera — one snapshot, twelve colours of heat (Kiroween 2026)

**Description:**
A random metasurface in front of one infrared detector records 12 mid-wave bands in one snapshot. The séance decodes them, and the colours of heat tell a real flame from embers that look exactly as bright, read temperature without emissivity, and reveal swamp gas a thermal camera cannot see.

Built with Kiro for Kiroween 2026 (Frankenstein category).
Try it: https://huggingface.co/spaces/letian-gao/ghost-thermal-camera
Code: https://github.com/gaoletian737-byte/ghost-thermal-camera

Simulated scenes with assumed values; noise-free snapshots.
Narration: synthetic voice (Kokoro-82M, Apache-2.0).

**Settings:** not made for kids; no paid promotion; "altered or synthetic content" = yes (AI voice);
embedding allowed. Video file: `data/demo_video/ghost_thermal_camera_demo_v3_voice.webm`, made by
`scripts/record_demo_video.py` (picture) and `scripts/make_voiceover.py` (voice).
