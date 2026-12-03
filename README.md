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

## License

MIT, see [LICENSE](LICENSE).
