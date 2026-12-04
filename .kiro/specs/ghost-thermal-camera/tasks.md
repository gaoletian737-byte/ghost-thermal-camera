# Tasks: Ghost Thermal Camera

- [x] 1. Project skeleton
  - [x] 1.1 `requirements.txt`, `app/` package, `static/`, `tests/`, `scripts/`
  - [x] 1.2 `pytest` runs (17 tests pass, 2026-12-03)
  - _Requirements: 6.1_

- [x] 2. Optics core
  - [x] 2.1 `optics.make_mask` and `optics.forward` (NumPy)
  - [x] 2.2 `optics.forward_t` (Torch)
  - [x] 2.3 Property tests 1-4
  - _Requirements: 2.1, 2.2, 2.4_

- [ ] 3. Data loading
  - [x] 3.1 MASTER HDF5 loader (`gt_cube`, `wavelengths`) with crop
  - [x] 3.2 Synthetic fallback cube
  - [ ] 3.3 `scripts/find_master_data.py`: locate or download MASTER chunks
  - _Requirements: 1.1, 1.2, 1.4, 1.5, 6.4_

- [x] 4. DIP reconstruction
  - [x] 4.1 U-Net as in design
  - [x] 4.2 Warm start, loss with TV, early stop, best-weight restore
  - [x] 4.3 Progress callback and cancel event
  - [x] 4.4 NaN guard
  - [x] 4.5 Property tests 5 and 8, smoke test
  - _Requirements: 3.1-3.4, 3.7_

- [x] 5. Metrics and rendering
  - [x] 5.1 PSNR, SSIM, per-band PSNR
  - [x] 5.2 2%-98% stretch, PNG/base64, false colour
  - [x] 5.3 Property tests 6 and 7
  - _Requirements: 4.1, 4.2, 4.5_

- [x] 6. HTTP API
  - [x] 6.1 Scenes and encode routes
  - [x] 6.2 Séance start, SSE events, banish, concurrency limits
  - [x] 6.3 Band PNG and spectrum routes
  - [x] 6.4 API test with `TestClient`
  - _Requirements: 1.3, 2.3, 3.2, 3.5, 3.6, 4.3, 4.4_

- [ ] 7. Haunted front end
  - [ ] 7.1 Four-panel layout, dark theme, keyboard focus order
  - [ ] 7.2 Live loss chart and fog-to-sharp preview
  - [ ] 7.3 Compare slider, band picker, spectrum plot on click
  - [ ] 7.4 Reduced-motion support
  - _Requirements: 4.3, 4.4, 5.1-5.4_
  - Note 2026-12-04: superseded by 14 (the front end was rebuilt on the night pipeline)

- [ ] 8. Deploy
  - [ ] 8.1 Dockerfile for Hugging Face Spaces, `MAX_CROP=128`
  - [x] 8.2 Public URL works end to end
  - _Requirements: 6.2, 6.3_
  - Note 2026-12-04: free Spaces run no Python, so the public URL is a static Space
    (`scripts/build_static_demo.py`) that replays 9 nights the real pipeline decoded. `space/Dockerfile*`
    build the live night app for a plan that runs Python; `MAX_CROP` belonged to the DIP version.

- [ ] 9. Submission
  - [ ] 9.1 Full-size GPU run, record numbers with settings
  - [x] 9.2 README: what, why, how to run, how Kiro was used
  - [x] 9.3 Demo video under 3 minutes on YouTube (public)
  - [x] 9.4 Devpost form, Frankenstein category
  - [x] 9.5 Consistency pass before the deadline (added 2026-12-04): README table from
    `scripts/eval_night_web_path.py`, hooks wording, spec Version 2 sections, full links in the README
  - Note 2026-12-04: 9.1 superseded by the night pipeline; the first version's full-image result on
    MASTER (33.8 dB ideal broadband vs 36.1 dB SRNet) is quoted in KIRO.md without its full settings

- [ ] 10. Haunted training dataset (added 2026-12-03)
  - [x] 10.1 `scripts/master_stats.py`: MASTER band mean/std/correlation, 8 spectral classes, texture slope, real fire pixels -> `app/master_stats.json` (contiguous 512 x 512 blocks only)
  - [x] 10.2 `app/haunted.py`: 512 x 512 x 12 scenes, background matched to MASTER band levels, targets: fire, pumpkin, ghost, tombstone, house, window, bat
  - [x] 10.3 `scripts/make_haunted_dataset.py`: 160 train / 20 val / 20 test to `data/haunted/`, band comparison in `summary.json`, `previews.png`
  - [x] 10.4 `tests/test_haunted.py` (4 tests)
  - [ ] 10.5 Train SRNet on the haunted set with 512 x 512 patches

  - Note 2026-12-04: 10.5 superseded by 13 (the user chose one night scene as the standard, then 25 night scenes)

- [x] 11. Night demo scene (added 2026-12-04)
  - [x] 11.1 `scripts/demo_ghost_camera_scene.py`: one 512 x 512 x 12 night scene; flaming fire and embers with equal broadband pixel by pixel, swamp-gas ghost fire (CH4) against the sky, graves, ghost, pumpkins, haunted house with a hot flue, bats
  - [x] 11.2 Three spectral indices a broadband camera cannot compute: flame index (4.18 um bump of hot CO2), colour temperature (3.90 / 4.97 um), ghost-fire matched filter (3.28 + 3.44 um)
  - [x] 11.3 `scripts/demo_broadband_vs_12bands_scene.py`: broadband vs 12 bands, 0-255 stretch, zooms
- [x] 12. Training-free reconstruction (added 2026-12-04)
  - [x] 12.1 `app/mathrecon.py`: PnP-GAP with a TV prior (hot pixels) + local weighted least squares (the rest); ghost score on reliable pixels
  - [x] 12.2 `scripts/eval_mathrecon.py`: passes on masks 100, 101, 102 (noise-free); noise limit recorded
- [x] 13. Night dataset and SRNet (added 2026-12-04)
  - [x] 13.1 `app/night_scene.py`: FIXED reproduces the demo scene bit for bit; `sample()` draws new layouts
  - [x] 13.2 `scripts/make_night_dataset.py`: 20 train / 3 val / 2 test (the demo scene is a test scene)
  - [x] 13.3 `app/night_check.py`: the pass test (plain and reliable-pixel versions)
  - [x] 13.4 SRNet v1 (pure) fails; v5 (`app/srnet_night_v5.py`: corrects the least-squares colour only where its fit is poor) passes both test scenes on masks 100-102
  - [x] 13.5 `tests/test_night.py`
- [x] 14. Web app on the night pipeline (replaces 7)
  - [x] 14.1 API: scenes generated on the fly, snapshot, seance (least squares + SRNet v5), indices, detections, spectrum
  - [x] 14.2 Front end: dark Halloween page; broadband vs 12 bands; three index maps; detections; spectrum on click; reduced motion
  - [x] 14.3 `scripts/fetch_srnet_arch.py` in the Docker build (SRNet code is not redistributed): both `space/Dockerfile` and `space/Dockerfile.github` run it
  - [x] 14.4 Band pictures stretched over the pixels that are not hot, fires clipped to white (added 2026-12-04): in nights whose fire heaps cover ~2% of the picture (the demo night, random nights 6001 and 6003) the plain 2-98% stretch left the swamp gas about 1 grey level above the sky
