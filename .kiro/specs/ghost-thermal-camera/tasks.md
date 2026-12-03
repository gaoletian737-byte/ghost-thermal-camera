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

- [ ] 8. Deploy
  - [ ] 8.1 Dockerfile for Hugging Face Spaces, `MAX_CROP=128`
  - [ ] 8.2 Public URL works end to end
  - _Requirements: 6.2, 6.3_

- [ ] 9. Submission
  - [ ] 9.1 Full-size GPU run, record numbers with settings
  - [ ] 9.2 README: what, why, how to run, how Kiro was used
  - [ ] 9.3 Demo video under 3 minutes on YouTube (public)
  - [ ] 9.4 Devpost form, Frankenstein category
