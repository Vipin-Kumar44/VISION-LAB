"""Category C/F - enhancement, noise, restoration and quality metrics.

Noise, denoising, deblurring and quality-metric demos need a *reference*. They therefore create a clearly labelled
SIMULATED degraded copy of the uploaded image (fixed seed) and compare against the uploaded original."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage
from skimage.metrics import structural_similarity

from ..core.generic import P, Result, _stack, algo, gray_u8, image_stage, luma, matrix_stage, norm_u8, plot_stage, rgb_u8, table_stage, u8

SEED = 12345
C = dict(category="enhancement")


def _lut_inspector(lutfn):
    def inspect(src, p, x, y, out):
        lut = lutfn(p)
        names = ["Gray"] if src.ndim == 2 else ["R", "G", "B"]
        s, o = _stack(src), _stack(out)
        lines = [f"{n}: LUT[{int(s[y, x, c])}] = {int(lut[s[y, x, c]])}   |   actual output {int(o[y, x, c])}   {'✓ equal' if lut[s[y, x, c]] == o[y, x, c] else '≠ differs'}" for c, n in enumerate(names)]
        return {"lines": lines, "verified": all(lut[s[y, x, c]] == o[y, x, c] for c in range(len(names)))}
    return inspect


def _lut_algo(id, lutfn, params, eq, what, how, apps, **kw):
    @algo(id, params=params, equations=eq, what=what, how=how, applications=apps, locality="Per-pixel look-up: the output depends only on the pixel's own value.", inspect=_lut_inspector(lutfn), **C, **kw)
    def run(img, p):
        lut = lutfn(p); out = lut[img]
        x = np.arange(256)
        clipped = int(((img.astype(int) != out.astype(int)) & ((out == 0) | (out == 255))).sum())
        return Result(out, [plot_stage("curve", "Intensity transfer curve", x, [("output", lut), ("identity", x)], "How each input value is mapped. Departure from the diagonal = change.", "line", "input", "output"),
                            image_stage("result", "Adjusted image", out, "Every pixel passed through the curve.")],
                      {"pixels_pushed_to_0_or_255": clipped, "mean_before": float(img.mean()), "mean_after": float(out.mean())})
    return run


_lut_algo("brightness_adjustment", lambda p: u8(np.arange(256) + p["beta"]), [P.int("beta", "Brightness offset β", 40, -255, 255, "Added to every value.")],
          [("Rule", r"g=\operatorname{clip}(I+\beta)")], "Brightness adjustment adds a constant to every pixel, shifting the whole histogram right (brighter) or left (darker).",
          ["Pick β.", "Add β to every channel value.", "Clip to 0-255 (values pushed past the ends are lost)."], ["Exposure correction"])
_lut_algo("contrast_adjustment", lambda p: u8((np.arange(256) - 128) * p["alpha"] + 128 + p["beta"]), [P.num("alpha", "Contrast α", 1.5, 0.1, 4.0, "Gain around mid-gray.", 0.1), P.int("beta", "Offset β", 0, -128, 128, "Brightness offset.")],
          [("Rule", r"g=\operatorname{clip}\big(\alpha\,(I-128)+128+\beta\big)")], "Contrast scaling stretches (α>1) or compresses (α<1) values around mid-gray, widening or narrowing the histogram.",
          ["Subtract the pivot 128.", "Multiply by α.", "Add the pivot back and β; clip."], ["Flat/hazy images", "Display tuning"])
_lut_algo("gamma_correction", lambda p: u8(255.0 * (np.arange(256) / 255.0) ** p["gamma"]), [P.num("gamma", "Gamma γ", 0.6, 0.1, 5.0, "γ<1 brightens shadows, γ>1 darkens.", 0.05)],
          [("Power law", r"g=255\,\Big(\frac{I}{255}\Big)^{\gamma}")], "Gamma correction applies a power curve: it changes mid-tones strongly while barely touching black and white.",
          ["Normalise to 0-1.", "Raise to the power γ.", "Scale back to 0-255."], ["Display calibration", "Shadow recovery"])


def _equalise_lut(ch):
    h = np.bincount(ch.ravel(), minlength=256); cdf = np.cumsum(h); cmin = cdf[np.nonzero(h)[0][0]]
    n = ch.size
    if n == cmin:
        return np.arange(256, dtype=np.uint8), h, cdf
    return u8((cdf - cmin) / (n - cmin) * 255.0), h, cdf


@algo("histogram_equalization", params=[], category="enhancement", locality="Global: the mapping comes from the whole image's histogram, then is applied per pixel.",
      what="Histogram equalisation spreads the most common intensities apart so the histogram becomes flatter, boosting global contrast.",
      how=["Count how often each level occurs (histogram).", "Accumulate into the CDF.", "Map each level r to (CDF(r) − CDFmin)/(N − CDFmin) × 255.", "For colour images this is applied to luminance only (Y of YCrCb) so hues stay put."],
      equations=[("Mapping", r"s_k=\operatorname{round}\!\Big(\frac{\mathrm{CDF}(r_k)-\mathrm{CDF}_{\min}}{N-\mathrm{CDF}_{\min}}\,255\Big)")], applications=["Low-contrast photos", "X-ray enhancement"],
      limitation="Global equalisation can over-amplify noise in flat regions (see CLAHE).",
      inspect=lambda src, p, x, y, out: {"lines": [f"level {int(gray_u8(src)[y, x]) if src.ndim == 2 else int(cv2.cvtColor(src, cv2.COLOR_RGB2YCrCb)[y, x, 0])} → LUT → {int(_stack(out)[y, x, 0]) if src.ndim == 2 else int(cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)[y, x, 0])} (luminance)"], "verified": None})
def equalise(img, p):
    if img.ndim == 2:
        Y = img
    else:
        ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb); Y = ycc[..., 0]
    lut, h, cdf = _equalise_lut(Y)
    Ye = lut[Y]
    out = Ye if img.ndim == 2 else cv2.cvtColor(np.dstack([Ye, ycc[..., 1], ycc[..., 2]]), cv2.COLOR_YCrCb2RGB)
    he = np.bincount(Ye.ravel(), minlength=256)
    ref = cv2.equalizeHist(Y)
    x = np.arange(256)
    return Result(out, [plot_stage("hist", "Histogram before / after", x, [("before", h), ("after", he)], "After equalisation the levels are spread across the range.", "line", "intensity", "count"),
                        plot_stage("cdf", "CDF and mapping", x, [("CDF (normalised)", cdf / cdf[-1] * 255), ("mapping LUT", lut)], "The mapping follows the cumulative distribution.", "line", "intensity", "value"),
                        image_stage("result", "Equalised image", out, "Contrast stretched according to the CDF.")],
                  {"max_lut_diff_vs_opencv": int(np.abs(Ye.astype(int) - ref.astype(int)).max()), "levels_before": int((h > 0).sum()), "levels_after": int((he > 0).sum())})


@algo("clahe", category="enhancement", locality="Local: equalisation is done per tile, then blended.",
      params=[P.num("clip", "Clip limit", 2.0, 1.0, 10.0, "Caps histogram bin height to limit noise amplification.", 0.5), P.int("tiles", "Tile grid (N×N)", 8, 2, 16, "Image is split into N×N tiles.")],
      what="CLAHE equalises small tiles separately, clipping each tile's histogram so noise is not over-amplified, and blends neighbouring tiles with bilinear interpolation.",
      how=["Split the image into tiles.", "Clip each tile histogram at the limit and redistribute the excess.", "Equalise each tile.", "Interpolate between tile mappings to avoid seams."],
      equations=[("Clipped redistribution", r"h'_k=\min(h_k,\ell)+\frac{1}{L}\sum_j\max(h_j-\ell,0)")], applications=["Medical images", "Underwater/low-light photos"],
      limitation="Uses OpenCV's CLAHE implementation (not re-implemented here); it is applied to luminance for colour images.")
def clahe(img, p):
    c = cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=(p["tiles"], p["tiles"]))
    if img.ndim == 2:
        out = c.apply(img); Y = img
    else:
        ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb); Y = ycc[..., 0]
        out = cv2.cvtColor(np.dstack([c.apply(Y), ycc[..., 1], ycc[..., 2]]), cv2.COLOR_YCrCb2RGB)
    glob = cv2.equalizeHist(Y)
    return Result(out, [image_stage("global", "For comparison: global equalisation", glob, "Global equalisation uses one mapping for the whole image."), image_stage("result", "CLAHE", out, "Local contrast boosted with limited noise gain.")],
                  {"clip_limit": p["clip"], "tiles": p["tiles"], "std_before": float(Y.std()), "std_after": float(gray_u8(out).std())})


@algo("white_balance", params=[P.sel("method", "Method", "gray_world", [("gray_world", "Gray world"), ("max_rgb", "White patch (max RGB)")], "How channel gains are estimated.")], requires="color", **C,
      locality="Global: gains come from whole-image statistics, then apply per pixel.",
      what="White balance rescales the colour channels so that a neutral object looks neutral. Gray-world assumes the average colour of the scene is gray; white-patch assumes the brightest value is white.",
      how=["Measure each channel's mean (or max).", "Compute gains so the channels are equal.", "Multiply each channel by its gain and clip."],
      equations=[("Gray-world gain", r"g_c=\frac{\bar{I}}{\bar{I}_c},\quad \bar I=\tfrac13(\bar I_R+\bar I_G+\bar I_B)"), ("Applied", r"I'_c=\operatorname{clip}(g_c\,I_c)")], applications=["Colour cast removal"],
      limitation="Both are assumptions; a scene dominated by one colour (e.g. a green field) will be 'corrected' wrongly.")
def wb(img, p):
    f = img.astype(np.float64)
    ref = f.mean(axis=(0, 1)) if p["method"] == "gray_world" else f.max(axis=(0, 1))
    gains = ref.mean() / ref if p["method"] == "gray_world" else ref.max() / ref
    out = u8(f * gains)
    return Result(out, [table_stage("gains", "Channel statistics and gains", ["channel", "statistic", "gain"], [[n, f"{ref[i]:.2f}", f"{gains[i]:.4f}"] for i, n in enumerate("RGB")], "Gain = target / channel statistic."), image_stage("result", "Balanced image", out, "Channels rescaled; colour cast reduced.")],
                  {"gains": gains.tolist(), "channel_means_after": out.reshape(-1, 3).mean(0).tolist()})


# ------------------------------------------------------------------- noise


def _noise_algo(id, kind, params, eq, what, how):
    @algo(id, params=params, category="enhancement", equations=eq, what=what, how=how, applications=["Robustness testing", "Teaching denoising"], locality="Per-pixel and random (seeded, so it is reproducible).",
          simulated="This algorithm intentionally ADDS synthetic noise (fixed random seed) to your image.")
    def run(img, p):
        rng = np.random.default_rng(SEED); f = img.astype(np.float64)
        if kind == "gauss":
            n = rng.normal(p["mean"], p["sigma"], img.shape); out = u8(f + n); extra = {"empirical_noise_std": float((out.astype(float) - f).std())}
        elif kind == "sp":
            r = rng.random(img.shape[:2]); out = img.copy(); out[r < p["amount"] / 2] = 0; out[(r >= p["amount"] / 2) & (r < p["amount"])] = 255
            extra = {"corrupted_fraction": float((r < p["amount"]).mean())}
        else:
            lam = np.maximum(f * p["scale"], 0) / 1.0
            out = u8(rng.poisson(lam) / p["scale"]); extra = {"empirical_noise_std": float((out.astype(float) - f).std())}
        d = out.astype(float) - f
        dimg, lo, hi = norm_u8(d)
        hist, edges = np.histogram(d.ravel(), bins=41)
        return Result(out, [image_stage("noise", "Noise pattern (added − original)", dimg, f"Scaled for display: black = {lo:.0f}, white = {hi:.0f}."),
                            plot_stage("nh", "Noise distribution", (edges[:-1] + edges[1:]) / 2, [("count", hist)], "Histogram of the actual added values.", "bar", "noise value", "count"),
                            image_stage("result", "Noisy image", out, "Original + synthetic noise.")], {"psnr_db_vs_original": None if not d.any() else float(10 * math.log10(255 ** 2 / (d ** 2).mean())), **extra, "seed": SEED})
    return run


_noise_algo("gaussian_noise", "gauss", [P.num("sigma", "Noise σ", 20.0, 0.0, 100.0, "Standard deviation of the noise.", 1.0), P.num("mean", "Noise mean", 0.0, -50.0, 50.0, "Bias of the noise.", 1.0)],
            [("Model", r"g=\operatorname{clip}(I+n),\quad n\sim\mathcal N(\mu,\sigma^2)")], "Gaussian noise adds a small random number, drawn from a bell curve, to every pixel. It models sensor and thermal noise.", ["Draw one random value per pixel and channel.", "Add it to the image.", "Round and clip."])
_noise_algo("salt_and_pepper_noise", "sp", [P.num("amount", "Corrupted fraction", 0.05, 0.0, 0.5, "Share of pixels set to black or white.", 0.01)],
            [("Model", r"g(p)=\begin{cases}0&\text{prob. }a/2\\255&\text{prob. }a/2\\I(p)&\text{else}\end{cases}")], "Salt-and-pepper noise randomly flips some pixels to pure black or white, like dead pixels or transmission errors.", ["Draw a uniform random number per pixel.", "Lowest a/2 → black, next a/2 → white.", "The rest are unchanged."])
_noise_algo("poisson_noise", "poisson", [P.num("scale", "Photon scale", 0.2, 0.01, 2.0, "Expected photon count per intensity level (less = noisier).", 0.01)],
            [("Model", r"g=\frac{1}{s}\,\mathrm{Poisson}(s\,I)")], "Poisson (shot) noise comes from the random arrival of photons: brighter pixels have larger but relatively smaller noise (σ² = mean).", ["Treat s·I as the expected photon count.", "Draw a Poisson sample per pixel.", "Divide by s to return to image units."])


# -------------------------------------------------------------- restoration


def _degraded_noise(img, sigma=25.0):
    return u8(img.astype(np.float64) + np.random.default_rng(SEED).normal(0, sigma, img.shape))


def _psnr(a, b):
    m = ((a.astype(float) - b.astype(float)) ** 2).mean()
    return float("inf") if m == 0 else 10 * math.log10(255 ** 2 / m)


def _ssim(a, b):
    return float(structural_similarity(a, b, data_range=255, channel_axis=2 if a.ndim == 3 else None, win_size=7))


@algo("image_denoising", category="enhancement", compare=True, locality="Local (window-based) for gaussian/median/bilateral; non-local (patch search) for NL-means.",
      params=[P.num("sigma", "Simulated noise σ", 25.0, 5.0, 80.0, "Gaussian noise added to YOUR image to create a noisy test copy.", 1.0),
              P.sel("method", "Denoiser", "median", [("gaussian", "Gaussian blur"), ("median", "Median"), ("bilateral", "Bilateral"), ("nlm", "Non-local means")], "Which filter removes the noise."),
              P.int("strength", "Strength", 5, 3, 15, "Window size (odd) / search strength.", step=2, odd=True)],
      what="Denoising removes random variation while keeping real detail. Because a clean reference is needed to judge it, this lab adds simulated Gaussian noise to your image, denoises it, and measures how close the result is to your original.",
      how=["Add seeded Gaussian noise to the uploaded image (simulation).", "Apply the chosen denoiser.", "Compare noisy and denoised images with the original using PSNR/SSIM."],
      equations=[("PSNR", r"\mathrm{PSNR}=10\log_{10}\frac{255^2}{\mathrm{MSE}}"), ("Gaussian weights", r"w\propto e^{-d^2/2\sigma^2}")], applications=["Low-light photography", "Medical imaging"],
      simulated="The noisy image is SIMULATED from your upload (fixed seed). Scores compare against your upload, which is treated as the clean ground truth.",
      limitation="Uses OpenCV filters; the uploaded image may already contain noise, which this demo cannot separate.")
def denoise(img, p):
    noisy = _degraded_noise(img, p["sigma"]); k = p["strength"]
    if p["method"] == "gaussian":
        out = cv2.GaussianBlur(noisy, (k, k), 0)
    elif p["method"] == "median":
        out = cv2.medianBlur(noisy, k)
    elif p["method"] == "bilateral":
        out = cv2.bilateralFilter(noisy, k, 75, 75)
    else:
        out = cv2.fastNlMeansDenoising(noisy, None, h=p["sigma"] * 0.6, templateWindowSize=7, searchWindowSize=21) if img.ndim == 2 else cv2.fastNlMeansDenoisingColored(noisy, None, p["sigma"] * 0.6, p["sigma"] * 0.6, 7, 21)
    return Result(out, [image_stage("noisy", "Simulated noisy copy", noisy, f"Your image + Gaussian noise σ={p['sigma']:g} (seed {SEED})."), image_stage("result", "Denoised", out, f"{p['method']} filter.")],
                  {"psnr_noisy_db": _psnr(img, noisy), "psnr_denoised_db": _psnr(img, out), "ssim_noisy": _ssim(img, noisy), "ssim_denoised": _ssim(img, out)}, ["Simulation: noise was added to your image so that the result can be scored against it."])


@algo("basic_deblurring", category="enhancement", compare=True, locality="Global: Wiener filtering acts on the whole spectrum.",
      params=[P.num("blur", "Simulated blur σ", 2.0, 0.5, 6.0, "Gaussian PSF used to blur YOUR image.", 0.1), P.num("noise", "Added noise σ", 2.0, 0.0, 20.0, "Small noise added after blurring.", 0.5),
              P.num("k", "Wiener constant K", 0.01, 0.0001, 1.0, "Noise-to-signal ratio; larger = safer, blurrier.", 0.001)],
      what="Deblurring tries to undo a known blur. With a known blur kernel (PSF) the Wiener filter divides in the frequency domain while limiting noise amplification. Here the blur is simulated so the true answer is known.",
      how=["Blur your image with a Gaussian PSF (simulation) and add slight noise.", "FFT of the blurred image and of the PSF.", "Multiply by the Wiener filter H*/(|H|²+K).", "Inverse FFT."],
      equations=[("Degradation", r"G=H\cdot F+N"), ("Wiener filter", r"\hat F=\frac{H^{*}}{|H|^2+K}\,G")], applications=["Motion/defocus correction"], simulated="The blur and noise are SIMULATED from your image; the PSF is known exactly (an ideal situation).",
      limitation="Real blur is rarely known exactly; with the wrong PSF Wiener deblurring produces ringing.")
def deblur(img, p):
    f = img.astype(np.float64); s = _stack(f)
    blurred = np.stack([ndimage.gaussian_filter(s[..., c], p["blur"], mode="wrap") for c in range(s.shape[-1])], -1)
    blurred += np.random.default_rng(SEED).normal(0, p["noise"], blurred.shape)
    h, w = img.shape[:2]
    psf = np.zeros((h, w)); psf[0, 0] = 1; psf = ndimage.gaussian_filter(psf, p["blur"], mode="wrap")
    H = np.fft.fft2(psf)
    W = np.conj(H) / (np.abs(H) ** 2 + p["k"])
    rec = np.stack([np.real(np.fft.ifft2(np.fft.fft2(blurred[..., c]) * W)) for c in range(s.shape[-1])], -1)
    bl, out = u8(blurred[..., 0] if img.ndim == 2 else blurred), u8(rec[..., 0] if img.ndim == 2 else rec)
    return Result(out, [image_stage("blurred", "Simulated blurred copy", bl, f"Gaussian PSF σ={p['blur']:g}, noise σ={p['noise']:g}."), image_stage("psf", "PSF (magnified centre)", norm_u8(np.fft.fftshift(psf)[h // 2 - 15:h // 2 + 16, w // 2 - 15:w // 2 + 16])[0], "The known blur kernel."),
                        image_stage("result", "Wiener restoration", out, "Blur partially inverted.")],
                  {"psnr_blurred_db": _psnr(img, bl), "psnr_restored_db": _psnr(img, out), "ssim_blurred": _ssim(img, bl), "ssim_restored": _ssim(img, out)}, ["Simulation: blur/noise were applied to your image; scores compare against your upload."])


@algo("image_quality_metrics", category="enhancement", compare=True, locality="Global statistics (PSNR/MSE) and local windows (SSIM).",
      params=[P.sel("degrade", "Simulated degradation", "jpeg", [("jpeg", "JPEG compression"), ("noise", "Gaussian noise"), ("blur", "Gaussian blur"), ("quant", "Colour quantisation")], "Applied to your image to create the test copy."),
              P.int("level", "Level", 30, 1, 100, "JPEG: quality; noise: σ; blur: σ×10; quantisation: levels.")],
      what="Image quality metrics put a number on how different a processed image is from a reference. MSE and PSNR measure pixel error; SSIM measures structural similarity.",
      how=["Create a degraded copy of your image (simulation).", "MSE = mean squared pixel error.", "PSNR = 10·log10(255²/MSE).", "SSIM compares local luminance, contrast and structure."],
      equations=[("MSE", r"\mathrm{MSE}=\frac1N\sum (I-J)^2"), ("PSNR", r"\mathrm{PSNR}=10\log_{10}\frac{255^2}{\mathrm{MSE}}"), ("SSIM", r"\mathrm{SSIM}=\frac{(2\mu_x\mu_y+c_1)(2\sigma_{xy}+c_2)}{(\mu_x^2+\mu_y^2+c_1)(\sigma_x^2+\sigma_y^2+c_2)}")],
      applications=["Codec tuning", "Benchmarking restoration"], simulated="The test copy is SIMULATED from your image; your upload plays the reference.", limitation="PSNR does not always agree with perceived quality.")
def quality(img, p):
    lv = p["level"]
    if p["degrade"] == "jpeg":
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img, [cv2.IMWRITE_JPEG_QUALITY, lv]); dec = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
        deg = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB) if img.ndim == 3 else dec; extra = {"jpeg_bytes": int(len(enc))}
    elif p["degrade"] == "noise":
        deg = _degraded_noise(img, float(lv)); extra = {}
    elif p["degrade"] == "blur":
        deg = cv2.GaussianBlur(img, (0, 0), max(lv / 10, 0.1)); extra = {}
    else:
        L = max(2, min(lv, 64)); deg = u8(np.floor(img.astype(float) * L / 256) * 255 / (L - 1)); extra = {"levels": L}
    d = np.abs(img.astype(float) - deg.astype(float)); dm = d if d.ndim == 2 else d.max(2)
    mse = float((d ** 2).mean())
    vals = {"mse": mse, "rmse": math.sqrt(mse), "psnr_db": None if mse == 0 else _psnr(img, deg), "ssim": _ssim(img, deg), "snr_db": None if mse == 0 else float(10 * math.log10((img.astype(float) ** 2).mean() / mse)), **extra}
    return Result(deg, [image_stage("degraded", "Degraded copy", deg, "Simulated degradation of your image."), image_stage("error", "Absolute error map", norm_u8(dm)[0], f"Scaled so the maximum error ({dm.max():.0f}) is white."),
                        table_stage("m", "Metrics (degraded vs your upload)", ["metric", "value"], [[k, "—" if v is None else f"{v:.4f}"] for k, v in vals.items()], "All computed from the two images.")], vals, ["Simulation: the degraded copy is generated from your image."])
