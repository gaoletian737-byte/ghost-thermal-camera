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

## Requirements, version 2: the night pipeline (added 2026-12-04, after it was built)

Requirements 1-6 describe the first version (MASTER data and DIP). The submitted app follows these.

### Requirement 7: A night with things one band cannot tell

**User story:** As a judge, I want a scene where a broadband thermal camera fails, so that the 12 bands have something to prove.

#### Acceptance criteria

1. THE SYSTEM SHALL generate 512 x 512 x 12 night scenes (3.28-5.12 um) from physics: sky emission, path absorption, graves, a ghost, pumpkins with candles, a haunted house with a hot flue.
2. THE SYSTEM SHALL place an open flame and an ember heap that are equally bright in broadband, pixel by pixel.
3. THE SYSTEM SHALL place methane wisps against the sky that change the broadband picture by about 0.1%.
4. WHEN the scene id is `demo` THE SYSTEM SHALL rebuild the fixed demo scene bit for bit, and the demo scene SHALL NOT be used for training or validation.

### Requirement 8: Decode one snapshot

**User story:** As a visitor, I want all 12 bands back from one coded image, so that I see what the metasurface camera can do.

#### Acceptance criteria

1. WHEN the user takes a snapshot THE SYSTEM SHALL compute `Y = sum_k Phi_k X_k` with a seeded mask window, with no noise.
2. WHEN the user holds the séance THE SYSTEM SHALL decode all 12 bands from `Y` alone: local least squares, corrected by SRNet only where the least-squares misfit is high.
3. THE SYSTEM SHALL take each pixel's brightness from its own measurement.

### Requirement 9: Read the colours of heat

**User story:** As a visitor, I want to see what only the spectrum can tell, so that I understand why 12 bands matter.

#### Acceptance criteria

1. WHEN the séance ends THE SYSTEM SHALL show a flame index map (4.18 um bump), a colour temperature map (3.90 / 4.97 um) and a ghost-fire score map (3.28 + 3.44 um matched filter).
2. THE SYSTEM SHALL compute the ghost-fire score only on pixels the least-squares fit explains well, and say so on the page.
3. WHEN the user clicks a pixel THE SYSTEM SHALL plot the decoded and the true 12-band spectrum.

### Requirement 10: An honest scoreboard

**User story:** As a judge, I want every claim checked against the truth, so that I can trust the result.

#### Acceptance criteria

1. WHEN the séance ends THE SYSTEM SHALL score it against the simulation's truth with the pass test (`app/night_check.py`) and show every check.
2. THE SYSTEM SHALL NOT tune on the demo or test scenes, and the README SHALL list what did not work.
3. THE SYSTEM SHALL say on the page that the scenes are simulated and the snapshot is noise-free.

### Requirement 11: Open it without Python

**User story:** As a judge, I want a link that works in a browser, so that I can try the app without installing anything.

#### Acceptance criteria

1. THE SYSTEM SHALL offer a hosted static demo that replays nights the real pipeline decoded ahead of time, and say so on the page.
2. THE SYSTEM SHALL run live on a local machine with `pip install -r requirements.txt`, `python scripts/fetch_srnet_arch.py` and one start command.
