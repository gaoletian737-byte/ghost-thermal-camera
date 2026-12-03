---
inclusion: always
---

# Physics and honesty rules

- The forward model is exactly `Y = sum over bands of X * Phi`. Do not add gain, offset or noise unless the user turns it on and the UI says so.
- `Phi` values are transmissions in `[0, 1)`. Never let them go outside that range.
- Reconstructed radiance must stay non-negative (Softplus output). Do not swap it for ReLU or no activation.
- PSNR and SSIM use `data_range = X.max() - X.min()` over the true cube. Do not change the metric silently; if it changes, show old and new definitions side by side.
- Only report numbers the code actually produced, together with crop, seed, iterations run and device.
- Do not tune hyperparameters on the test scene and then present the result as untuned.
- When a result comes from the author's earlier notebooks, say so. New app code is the only thing submitted as hackathon work.
