# How Kiro was used

Everything in this repository was written between 3 and 4 December 2026 in **Kiro Crew**, Kiro's
desktop agent app, by one person talking to Kiro in Chinese. The person decided the science and the
look; Kiro wrote the code, ran the experiments and reported numbers. Earlier lab notebooks were used
only as reference; their camera model and calibrated mask are unpublished and were kept out of this
repository on purpose.

## Spec-driven development

`.kiro/specs/ghost-thermal-camera/` holds `requirements.md`, `design.md` and `tasks.md`. The spec was
written first (tasks 1–9: optics, data, DIP, metrics, API, front end, deploy, submission) and then
**kept in step with the science** instead of being thrown away:

- Task 10: when the person asked for a themed training set, the dataset generator was added as a task
  before any code.
- Tasks 11–13: when the experiments showed that broadband and 12 bands differ only for some targets,
  the plan changed to one night scene, a training-free decoder, and a 25-scene dataset for SRNet.
- Task 14: the web app was re-specified on top of the night pipeline.
- `requirements.md` and `design.md` were written for the first version (MASTER data and DIP). Their
  "Version 2" sections, which describe the night pipeline, were added on 4 December, after it was built.

Each task names its files and its check, so "done" always meant "the test or the number exists".
Compared with plain chatting ("vibe coding"), the spec stopped us twice from building UI on top of a
result that later turned out to be wrong.

## Steering

`.kiro/steering/` has three always-on documents:

- `physics-and-honesty.md` — the forward model is exactly `y = Σ X·Φ`; report only numbers the code
  produced, with seed, crop and device; never present a result tuned on the test scene as untuned.
  This is why the README lists what failed (pure SRNet, FFDNet), states that the scenes are simulated
  with assumed values, and says the ghost-fire test only counts reliable pixels.
- `product.md` — spooky words in the UI, plain words in the docs; every screen must teach the idea.
- `tech.md` — Python 3.12, plain HTML/JS, servers bound to 127.0.0.1, big data never in git, `.kiro/`
  never ignored.

## Hooks

`.kiro/hooks/` defines two agent hooks for the Kiro IDE:

- **Physics guard** — when `optics.py`, `dip.py` or `metrics.py` is saved, review the change against
  the physics steering (forward model, mask range, non-negative output, metric definition).
- **Run tests on save** — when a Python file in `app/` or `tests/` is saved, run `pytest -q` and report
  the first failure.

The two hooks were written for the Kiro IDE; the project was built in Kiro Crew, where they did not run.

## Property-based testing

`tests/test_properties.py` uses Hypothesis on the optics and metrics: the forward model is linear, the
mask is deterministic and inside [0, 1), the NumPy and PyTorch forward models agree, the U-Net output is
non-negative, the 0–255 stretch stays in range. Hypothesis found that a 4-pixel crop crashes the
U-Net, which became the minimum-crop rule in the spec and the API. The suite has
30 tests (`tests/`), including the night scenes and the web API.

## Kiro Crew features that made the difference

- **Persistent memory and learned rules.** The person's rules carried across sessions: save new
  versions (`_v2`, `_v3`, …) instead of overwriting, keep the unpublished camera model private, try the
  lab GPU server first. When that server was unreachable (probably down after a power cut), Kiro said
  so and trained on the local RTX 3060 Ti instead.
- **Long background jobs done carefully.** Training runs were started in the background, checked for
  life in the first two minutes, then read from their logs every few minutes. That caught a bad cache
  (values of −707) within minutes instead of after an hour.
- **A durable work ledger.** The overnight goal ("find a method that detects the ghost fire, else train
  SRNet until it passes; the demo scene must not change") was written to the session ledger with the
  SHA256 of the demo scene, so the work survived context compaction.
- **Several sessions on one project.** A separate review session read the other chats and the repo and
  flagged two problems before publishing: the SRNet code has no license (now fetched, not copied) and
  two scripts held the person's private gain curve (now kept local).
- **Web research** for the physics: the MODIS "blue spike" of hot CO₂ near 4.3 µm, will-o'-the-wisp
  and methane, PnP-SCI and KAIR for plug-and-play decoders.
- **Browser automation** to check the web app: headless Edge clicks through capture → séance →
  spectrum and takes screenshots before anything is pushed.

## What Kiro got wrong, and how it was caught

- The first themed dataset made warm targets brightest in the CO₂ bands. The person asked "is this
  scientific?"; Kiro traced it to atmospheric absorption applied to the background but not to the
  targets, and retracted its earlier claim.
- PSNR and SSIM barely separate an ideal broadband camera from the 12-band one (33.8 vs 36.1 dB on a
  MASTER scene), because they are dominated by brightness. Kiro moved the evaluation to what only
  colour can tell: flame index, temperature and gas.
- Pure SRNet failed; instead of tuning on the test scene, Kiro wrote the pass test first, kept the
  demo scene out of training, and reported every failed version.
