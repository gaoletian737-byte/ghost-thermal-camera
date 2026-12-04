# 👻 Ghost Thermal Camera

Squeeze 12 thermal infrared bands into one snapshot with a random metasurface, then
summon them back with an unsupervised Deep Image Prior U-Net, live in your browser.

Kiroween 2026 entry, **Frankenstein** category: metasurface optics + unsupervised deep
learning + a haunted web UI.

> Work in progress. Spec: [`.kiro/specs/ghost-thermal-camera/`](.kiro/specs/ghost-thermal-camera/).

## How it works

1. **Choose** a thermal scene (MASTER airborne data, mid-wave infrared 3.3-5.1 um, 12 bands).
2. **Encode**: each pixel passes a random metasurface; the sensor sums the bands into one image.
3. **Summon**: a U-Net learns, with no training data, a 12-band cube whose encoded image matches the snapshot.
4. **Compare**: slide between truth and reconstruction; read PSNR, SSIM and per-pixel spectra.

## Run locally

```
pip install -r requirements.txt
python -m pytest
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Point the app at MASTER chunks (HDF5 with `gt_cube` of shape `(H, W, 12)`) with
`GHOST_DATA_DIRS=<folder>`; without data it uses a synthetic scene.
Command-line run: `python scripts/run_cli.py --synthetic --crop 0 0 64 64`.

## License

MIT, see [LICENSE](LICENSE).
