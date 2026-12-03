# Requirements: Ghost Thermal Camera

## Introduction

Ghost Thermal Camera is a web app for the Kiroween 2026 hackathon (Frankenstein category).
It stitches together three things that do not usually meet:

1. **Metasurface optics**: a random metasurface mask squeezes a 12-band mid-wave infrared
   cube (MASTER bands 3.3-5.1 um) into one 2D snapshot.
2. **Unsupervised deep learning**: a Deep Image Prior (DIP) U-Net recovers all 12 bands from
   that single snapshot, with no training data.
3. **A haunted web UI**: the user watches the 12 "ghost" bands rise out of the blurred
   snapshot in real time.

The physics and the reconstruction method come from the author's own research on
metasurface spectral encoding. The app code is written new for this hackathon, with Kiro.

## Glossary

| Term | Meaning |
|---|---|
| Cube `X` | Infrared scene, shape `(H, W, 12)`, one image per band |
| Mask `Phi` | Metasurface transmission per pixel and band, shape `(H, W, 12)`, values in `[0, 1)` |
| Snapshot `Y` | What the sensor records: `Y = sum over bands of X * Phi`, shape `(H, W)` |
| DIP | Deep Image Prior: fit a randomly initialised network so its output, pushed through `Phi`, matches `Y` |
| Séance | One reconstruction run, shown live in the UI |

## Requirements

### Requirement 1: Choose a scene

**User story:** As a visitor, I want to pick an infrared scene, so that I have something to encode.

#### Acceptance criteria

1. WHEN the app loads THE SYSTEM SHALL list the available scenes (bundled sample crops and, if present, local MASTER chunks).
2. WHEN no MASTER data file is found THE SYSTEM SHALL fall back to a synthetic 12-band cube and label it "synthetic".
3. WHEN the user picks a scene THE SYSTEM SHALL show a false-colour preview and the 12 band wavelengths.
4. WHEN the user picks a crop size THE SYSTEM SHALL only offer sizes divisible by 4 (the U-Net pools twice).
5. WHILE running on the public CPU host THE SYSTEM SHALL limit the crop to at most 128 x 128 pixels.

### Requirement 2: Encode with a metasurface

**User story:** As a visitor, I want to see the scene squeezed into one ghostly snapshot, so that I understand what the camera records.

#### Acceptance criteria

1. WHEN the user presses "Encode" THE SYSTEM SHALL build `Phi` from a uniform random generator with a user-visible seed.
2. WHEN `Phi` is built THE SYSTEM SHALL compute `Y = sum_c X[:, :, c] * Phi[:, :, c]` exactly, with no extra noise unless the user turns noise on.
3. WHEN the snapshot is ready THE SYSTEM SHALL display `Y` and a heat map of `Phi` for a band the user selects.
4. WHEN the same scene, crop and seed are used again THE SYSTEM SHALL produce the identical `Phi` and `Y`.

### Requirement 3: Run the séance (reconstruction)

**User story:** As a visitor, I want to watch the 12 bands come back, so that I see the method work.

#### Acceptance criteria

1. WHEN the user presses "Summon" THE SYSTEM SHALL start a DIP U-Net reconstruction on the server.
2. WHILE the séance runs THE SYSTEM SHALL stream, at least every 10 iterations: iteration number, total loss, fidelity loss, TV loss, and a preview image of the selected band.
3. WHEN the loss has not dropped by at least `min_delta` for `patience` iterations THE SYSTEM SHALL stop early and restore the best weights.
4. WHEN the run reaches the iteration limit THE SYSTEM SHALL stop and keep the best weights.
5. WHEN the user presses "Banish" THE SYSTEM SHALL cancel the run within 2 seconds.
6. WHILE a séance runs THE SYSTEM SHALL refuse a second concurrent séance from the same browser and say why.
7. THE SYSTEM SHALL keep every reconstructed value non-negative (radiance cannot be negative).

### Requirement 4: Compare and measure

**User story:** As a visitor or judge, I want honest numbers, so that I can trust the result.

#### Acceptance criteria

1. WHEN a séance ends THE SYSTEM SHALL report PSNR and SSIM over the whole cube, using `data_range = max(X) - min(X)`.
2. WHEN a séance ends THE SYSTEM SHALL report per-band PSNR.
3. WHEN the user drags the comparison slider THE SYSTEM SHALL reveal truth on one side and reconstruction on the other for the selected band.
4. WHEN the user clicks a pixel THE SYSTEM SHALL plot the true and reconstructed 12-point spectra at that pixel.
5. THE SYSTEM SHALL state the settings used (crop, seed, iterations run, early-stop iteration, device) next to every number.
6. THE SYSTEM SHALL NOT claim any result that the run did not produce.

### Requirement 5: Haunted design

**User story:** As a visitor, I want the app to feel like a séance, so that it is fun and memorable.

#### Acceptance criteria

1. THE SYSTEM SHALL use a dark theme with readable contrast (WCAG AA for body text).
2. WHEN the reconstruction improves THE SYSTEM SHALL fade the band preview from fog to sharp.
3. WHERE the user has "reduce motion" set THE SYSTEM SHALL turn off the fog and flicker animations.
4. THE SYSTEM SHALL work with keyboard only.

### Requirement 6: Run anywhere

**User story:** As a judge, I want to open a link or run one command, so that I can test the app.

#### Acceptance criteria

1. THE SYSTEM SHALL run with `pip install -r requirements.txt` and one start command.
2. THE SYSTEM SHALL use CUDA when it is available and fall back to CPU otherwise.
3. THE SYSTEM SHALL be deployable to a public URL (Hugging Face Spaces, CPU).
4. THE SYSTEM SHALL ship without large data files; a script downloads or locates MASTER data.

## Open questions

- Can MASTER L1B crops be redistributed in the repo? Until confirmed, the repo ships only a synthetic sample and a download script.
