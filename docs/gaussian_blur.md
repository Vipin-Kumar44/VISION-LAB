# Gaussian Blur - implementation notes (reference algorithm)

**Kernel.** `G(x,y) = exp(-(x²/2σx² + y²/2σy²)) / (2π σx σy)` sampled at integer offsets −r…r (`k = 2r+1`), divided by its sum so Σ K = 1. Because the Gaussian is separable the code builds `K = outer(ky, kx)` from normalised 1-D vectors; `max|K − G/ΣG|` is reported (≈1e-17).

**Borders.** `np.pad` with: reflect101 (`reflect`, OpenCV default), replicate (`edge`), reflect (`symmetric`), constant 0, wrap. `source_index()` explains which image pixel each border cell copies; tests prove it equals `np.pad` even when the pad is wider than the image.

**Arithmetic.** uint8 → float64; two exact 1-D passes; `np.rint` (round half to even); clip to [0,255]; uint8. The inspector evaluates the explicit 2-D sum Σ K·I and reports whether `clip(round(S))` equals the real output pixel (`matches_output`). Tests assert this for **every pixel** of gray and RGB test images under three border modes, and compare the whole output with `scipy.ndimage.correlate` for all five modes.

**Analysis.** Per-channel mean/std/min/max, 256-bin histograms, mean absolute difference, RMSE, PSNR (null when identical), SSIM (scikit-image, window ≤ 7, `data_range=255`), edge energy (mean |Δx| + mean |Δy| of luminance). Reference for all comparisons is the original image; the UI states that PSNR/SSIM are not quality scores for a blur.

**Approximation (labelled).** "Bell inside window" = `erf((r+½)/(σx√2))·erf((r+½)/(σy√2))`, the fraction of an ideal continuous Gaussian that fits the window.

**Limits.** kernel 3-31 (odd), σ 0.1-20.
