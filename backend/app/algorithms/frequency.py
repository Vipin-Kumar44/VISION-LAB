"""Category H - frequency domain. All transforms are real FFT/DCT computations on the uploaded image."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.generic import P, Result, _stack, algo, gray_u8, image_stage, luma, matrix_stage, norm_u8, plot_stage, rgb_u8, u8

C = dict(category="frequency_domain")
GLOBAL = "Global: every output pixel depends on every input pixel (each frequency coefficient sums the whole image)."


def spectrum(g: np.ndarray):
    F = np.fft.fftshift(np.fft.fft2(g.astype(np.float64)))
    return F


def logmag(F):
    return norm_u8(np.log1p(np.abs(F)))[0]


def dist_grid(h, w):
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    return np.hypot(u - w // 2, v - h // 2)


def apply_mask(img, H):
    """Multiply the centred spectrum of every channel by H and invert. Returns float array (unclipped)."""
    s = _stack(img).astype(np.float64)
    out = np.stack([np.real(np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(s[..., c])) * H))) for c in range(s.shape[-1])], -1)
    return out[..., 0] if img.ndim == 2 else out


def _cut(p, h, w):
    return max(1e-6, p["cutoff"] / 100.0 * min(h, w) / 2.0)


def _mask_stage(H):
    return image_stage("mask", "Frequency mask H(u,v)", u8(H * 255), "White = frequency passes (×1), black = removed (×0). The centre is the zero frequency (overall brightness).")


def _freq_filter(id, Hfn, extra_params, eq, what, how, apps, **kw):
    @algo(id, params=[P.sel("mode", "Type", "low", [("low", "Low-pass (keep smooth)"), ("high", "High-pass (keep detail)")], "Pass low or high frequencies."),
                      P.int("cutoff", "Cutoff radius (% of half-size)", 20, 1, 100, "Distance from the spectrum centre, as a percentage of half the smaller image side.")] + extra_params,
          equations=eq, what=what, how=how, applications=apps, locality=GLOBAL, category="frequency_domain",
          limitation="Filtering is circular (the image is treated as periodic), so strong sharp cut-offs can create ringing and wrap-around at borders.", **kw)
    def run(img, p):
        h, w = img.shape[:2]; D = dist_grid(h, w)
        Hl = Hfn(D, _cut(p, h, w), p); H = Hl if p["mode"] == "low" else 1.0 - Hl
        g = luma(img); F = spectrum(g)
        res = apply_mask(img, H); out = u8(res)
        E = (np.abs(F) ** 2); kept = float((E * H ** 2).sum() / E.sum())
        return Result(out, [image_stage("spec", "Input spectrum (log magnitude)", logmag(F), "log(1+|F|), zero frequency at the centre."), _mask_stage(H),
                            image_stage("fspec", "Filtered spectrum", logmag(F * H), "Spectrum after multiplying by the mask."), image_stage("result", "Filtered image (inverse FFT)", out, "Back in the spatial domain.")],
                      {"cutoff_radius_px": float(_cut(p, h, w)), "energy_kept_fraction": kept, "mean_before": float(img.mean()), "mean_after": float(out.mean())})
    return run


_freq_filter("ideal_low_pass_filter", lambda D, D0, p: (D <= D0).astype(float), [], [("Mask", r"H(u,v)=\begin{cases}1&D(u,v)\le D_0\\0&\text{else}\end{cases}"), ("Filtering", r"g=\mathcal F^{-1}\{H\cdot\mathcal F\{I\}\}")],
             "An ideal filter keeps every frequency inside a circle and removes everything outside. Low-pass blurs; its sharp cut-off causes ringing.", ["FFT the image and centre it.", "Build a circular 0/1 mask.", "Multiply and inverse FFT."], ["Teaching ringing", "Smoothing"])
_freq_filter("ideal_high_pass_filter", lambda D, D0, p: (D <= D0).astype(float), [], [("Mask", r"H(u,v)=\begin{cases}0&D(u,v)\le D_0\\1&\text{else}\end{cases}"), ("Filtering", r"g=\mathcal F^{-1}\{H\cdot\mathcal F\{I\}\}")],
             "An ideal high-pass removes the low frequencies inside a circle, leaving edges and fine detail (and a dark, mean-free image).", ["FFT and centre.", "Zero everything inside the circle.", "Inverse FFT."], ["Edge emphasis"])
_freq_filter("gaussian_frequency_filter", lambda D, D0, p: np.exp(-(D ** 2) / (2 * D0 ** 2)), [], [("Mask", r"H_{LP}(u,v)=e^{-D^2(u,v)/2D_0^2},\quad H_{HP}=1-H_{LP}"), ("Spatial equivalent", r"\text{a Gaussian in frequency}\iff\text{a Gaussian in space}")],
             "A Gaussian frequency filter fades frequencies smoothly instead of cutting them, so there is no ringing. Low-pass equals a Gaussian blur.", ["FFT and centre.", "Multiply by a Gaussian bell (or 1 minus it).", "Inverse FFT."], ["Ringing-free smoothing"])
_freq_filter("butterworth_filter", lambda D, D0, p: 1.0 / (1.0 + (D / D0) ** (2 * p["order"])), [P.int("order", "Order n", 2, 1, 10, "Steepness of the roll-off (higher → closer to ideal).")],
             [("Mask", r"H_{LP}(u,v)=\frac{1}{1+\big(D/D_0\big)^{2n}}"), ("High-pass", r"H_{HP}=1-H_{LP}")], "The Butterworth filter has an adjustable steepness n: n=1 is gentle like a Gaussian, large n approaches the ideal filter.", ["FFT and centre.", "Multiply by the Butterworth curve.", "Inverse FFT."], ["Tunable smoothing/sharpening"])

# -------------------------------------------------------------- spectra


@algo("discrete_fourier_transform", **C, compare=False, locality="Global along the row: each frequency coefficient sums all N samples.",
      params=[P.int("row", "Row (% of height)", 50, 0, 100, "Which image row to analyse."), P.int("n", "Samples N", 128, 16, 256, "Number of samples taken from the centre of the row.")],
      what="The DFT writes a signal as a sum of sine waves. Here the full N×N DFT matrix is built and multiplied by one row of your image, then compared to the FFT algorithm.",
      how=["Take N samples x[n] from a row.", "Build the DFT matrix W[k,n] = e^{−2πi kn/N}.", "X = W·x: coefficient k says how much of frequency k/N is present.", "Compare with numpy's FFT (same numbers, O(N log N))."],
      equations=[("DFT", r"X[k]=\sum_{n=0}^{N-1}x[n]\,e^{-2\pi i\,kn/N}"), ("Inverse", r"x[n]=\frac1N\sum_{k=0}^{N-1}X[k]\,e^{2\pi i\,kn/N}")], applications=["Signal analysis", "Understanding the FFT"])
def dft1d(img, p):
    g = luma(img); h, w = g.shape; y = int(round(p["row"] / 100 * (h - 1))); n = min(p["n"], w); a = (w - n) // 2
    x = g[y, a:a + n]; k = np.arange(n); W = np.exp(-2j * np.pi * np.outer(k, k) / n); X = W @ x; ref = np.fft.fft(x)
    xr = np.real(np.conj(W) @ X / n)
    mk = rgb_u8(img).copy(); cv2.line(mk, (a, y), (a + n - 1, y), (201, 107, 66), 3)
    half = n // 2 + 1
    return Result(mk, [image_stage("row", "Analysed row segment", mk, f"Row {y}, columns {a}-{a + n - 1} (orange)."), plot_stage("sig", "Signal x[n]", np.arange(n), [("intensity", x)], "The raw intensity profile.", "line", "n", "intensity"),
                       plot_stage("mag", "|X[k]| (first half)", k[:half], [("|X[k]|", np.abs(X)[:half])], "DC (k=0) is the sum of the signal; peaks mark repeating patterns.", "bar", "k", "magnitude"),
                       matrix_stage("W", "DFT matrix real part (first 8×8)", np.real(W[:8, :8]), "cos(2πkn/N); the imaginary part is the sine.", None, ".3f")],
                  {"N": n, "dc_term": float(np.real(X[0])), "max_abs_diff_vs_numpy_fft": float(np.abs(X - ref).max()), "max_roundtrip_error": float(np.abs(xr - x).max())})


@algo("2d_fft", **C, compare=False, locality=GLOBAL, params=[P.bool("log", "Log scale", True, "Display log(1+|F|) so weaker frequencies are visible.")],
      what="The 2-D FFT turns an image into a map of spatial frequencies. The centre is the overall brightness; points farther out are finer detail; the direction of a bright streak is perpendicular to the edges it comes from.",
      how=["Convert to luminance.", "Compute the 2-D FFT.", "Shift the zero frequency to the centre.", "Show magnitude and phase; confirm the inverse FFT returns the image."],
      equations=[("2-D DFT", r"F(u,v)=\sum_{x=0}^{W-1}\sum_{y=0}^{H-1}I(x,y)\,e^{-2\pi i\left(\frac{ux}{W}+\frac{vy}{H}\right)}")], applications=["Periodic noise", "Texture analysis"])
def fft2d(img, p):
    g = luma(img); F = spectrum(g); m = np.abs(F)
    disp = logmag(F) if p["log"] else norm_u8(m)[0]
    ph = u8((np.angle(F) + np.pi) / (2 * np.pi) * 255)
    rec = np.real(np.fft.ifft2(np.fft.ifftshift(F)))
    return Result(disp, [image_stage("lum", "Luminance input", u8(g), "Y = 0.299R + 0.587G + 0.114B."), image_stage("mag", "Magnitude spectrum", disp, "Bright centre = DC; streaks = oriented structure."),
                         image_stage("phase", "Phase spectrum (−π…π → 0…255)", ph, "Phase holds where structures are."), image_stage("rec", "Inverse FFT", u8(rec), "Exact reconstruction (round-off only).")],
                  {"dc_value": float(m[g.shape[0] // 2, g.shape[1] // 2]), "mean_intensity_times_pixels": float(g.sum()), "max_roundtrip_error": float(np.abs(rec - g).max()), "energy_in_low_frequencies_pct": float(100 * (m[dist_grid(*g.shape) <= min(g.shape) / 16] ** 2).sum() / (m ** 2).sum())}, ["The spectrum is of the luminance channel."])


@algo("magnitude_spectrum", **C, compare=False, locality=GLOBAL, params=[P.sel("scale", "Display scale", "log", [("log", "log(1 + |F|)"), ("linear", "Linear"), ("sqrt", "Square root")], "Compression of the huge dynamic range.")],
      what="The magnitude spectrum shows how strongly each spatial frequency is present, ignoring where it is. It is nearly unchanged when the image is shifted.",
      how=["FFT of the luminance.", "Take |F|.", "Compress the dynamic range for display."], equations=[("Magnitude", r"|F(u,v)|=\sqrt{\Re^2+\Im^2}"), ("Display", r"\log\big(1+|F|\big)")], applications=["Texture classification", "Blur detection"])
def magspec(img, p):
    F = spectrum(luma(img)); m = np.abs(F)
    v = {"log": np.log1p(m), "linear": m, "sqrt": np.sqrt(m)}[p["scale"]]; out = norm_u8(v)[0]
    hist = np.bincount(np.minimum(dist_grid(*m.shape).astype(int), min(m.shape) // 2).ravel(), weights=m.ravel()); cnt = np.bincount(np.minimum(dist_grid(*m.shape).astype(int), min(m.shape) // 2).ravel())
    rad = hist / np.maximum(cnt, 1)
    return Result(out, [image_stage("result", "Magnitude spectrum", out, f"{p['scale']} scale."), plot_stage("radial", "Radial average of |F|", np.arange(len(rad)), [("mean |F|", np.log10(rad + 1))], "Natural images lose energy at high frequency (roughly 1/f).", "line", "radius (frequency)", "log10(mean |F|)")],
                  {"max_magnitude": float(m.max()), "dc_over_next_largest": float(m.max() / np.sort(m.ravel())[-2])})


@algo("phase_spectrum", **C, compare=False, locality=GLOBAL, params=[],
      what="The phase spectrum records where each sine wave is positioned. Surprisingly, phase carries most of the image's recognisable structure: rebuilding with phase alone looks far more like the picture than magnitude alone.",
      how=["FFT of the luminance.", "Split into magnitude and phase.", "Rebuild with (a) phase only and unit magnitude, (b) magnitude only and zero phase."], equations=[("Phase", r"\varphi(u,v)=\arg F(u,v)"), ("Phase-only", r"g_\varphi=\mathcal F^{-1}\{e^{i\varphi}\}"), ("Magnitude-only", r"g_m=\mathcal F^{-1}\{|F|\}")], applications=["Image registration", "Understanding structure vs energy"])
def phspec(img, p):
    g = luma(img); F = np.fft.fft2(g); ph = np.angle(F)
    gp = np.real(np.fft.ifft2(np.exp(1j * ph))); gm = np.real(np.fft.ifft2(np.abs(F)))
    phase_img = u8((np.fft.fftshift(ph) + np.pi) / (2 * np.pi) * 255)
    # robust display of the phase-only image
    dp = np.clip((gp - np.percentile(gp, 1)) / (np.percentile(gp, 99) - np.percentile(gp, 1) + 1e-12), 0, 1)
    dm = np.log1p(np.abs(np.fft.fftshift(gm))); 
    corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return Result(phase_img, [image_stage("phase", "Phase spectrum", phase_img, "Looks like noise, but it encodes the structure."), image_stage("ponly", "Phase-only reconstruction", u8(dp * 255), "Unit magnitude + original phase: edges and shapes survive."),
                              image_stage("monly", "Magnitude-only reconstruction", norm_u8(dm)[0], "Original magnitude + zero phase: a centred blob, structure lost (shifted for display, log scale).")],
                  {"corr_phase_only_vs_original": corr(gp, g), "corr_magnitude_only_vs_original": corr(gm, g)})


@algo("frequency_shifting", **C, compare=False, locality=GLOBAL, params=[],
      what="Multiplying the image by (−1)^(x+y) before the FFT moves the zero frequency to the centre of the spectrum - this is the 'centred spectrum' used everywhere. It is the shift property of the Fourier transform.",
      how=["Compute FFT of I.", "Compute FFT of I·(−1)^(x+y).", "Compare with fftshift of the first spectrum - they are the same."],
      equations=[("Shift theorem", r"I(x,y)\,e^{2\pi i(u_0x/W+v_0y/H)}\ \Longleftrightarrow\ F(u-u_0,\,v-v_0)"), ("Centering", r"(-1)^{x+y}=e^{i\pi(x+y)}\ \Rightarrow\ u_0=W/2,\ v_0=H/2")], applications=["Centred display", "Modulation"],
      limitation="The exact equality needs even image width and height; otherwise the shift differs by one pixel and the reported difference is non-zero.")
def fshift(img, p):
    g = luma(img); h, w = g.shape; yy, xx = np.mgrid[0:h, 0:w]
    a = np.fft.fft2(g); b = np.fft.fft2(g * ((-1.0) ** (xx + yy))); c = np.fft.fftshift(a)
    return Result(logmag(c), [image_stage("raw", "FFT without shifting", norm_u8(np.log1p(np.abs(a)))[0], "Zero frequency in the top-left corner."), image_stage("mod", "FFT of I·(−1)^(x+y)", logmag(b), "The zero frequency moved to the centre."), image_stage("result", "fftshift of the plain FFT", logmag(c), "Identical picture.")],
                  {"max_abs_diff_modulated_vs_fftshift": float(np.abs(b - c).max()), "even_dimensions": bool(h % 2 == 0 and w % 2 == 0)})


@algo("inverse_fourier_transform", **C, compare=True, locality=GLOBAL, params=[P.num("keep", "Coefficients kept (%)", 5.0, 0.1, 100.0, "Keep only the largest-magnitude frequency coefficients.", 0.1)],
      what="The inverse FFT rebuilds the image from its frequencies. With every coefficient the image returns exactly; keeping only the strongest few percent already gives a recognisable (compressed) version.",
      how=["FFT the image.", "Keep only the largest k% of coefficients by magnitude (zero the rest).", "Inverse FFT."], equations=[("Inverse", r"I(x,y)=\frac1{WH}\sum_{u,v}F(u,v)\,e^{2\pi i(ux/W+vy/H)}")], applications=["Compression idea", "Verifying transforms"])
def ifft(img, p):
    s = _stack(img).astype(np.float64); outs = []
    for c in range(s.shape[-1]):
        F = np.fft.fft2(s[..., c]); m = np.abs(F).ravel(); k = max(1, int(round(m.size * p["keep"] / 100)))
        thr = np.partition(m, -k)[-k]; outs.append(np.real(np.fft.ifft2(np.where(np.abs(F) >= thr, F, 0))))
    rec = np.stack(outs, -1); out = u8(rec[..., 0] if img.ndim == 2 else rec)
    full = np.real(np.fft.ifft2(np.fft.fft2(s[..., 0])))
    F0 = spectrum(luma(img)); mm = np.abs(F0); thr0 = np.partition(mm.ravel(), -max(1, int(round(mm.size * p["keep"] / 100))))[-max(1, int(round(mm.size * p["keep"] / 100)))]
    return Result(out, [image_stage("mask", "Kept coefficients (white) on the spectrum", u8((mm >= thr0) * 255), "Usually concentrated near the centre (low frequencies)."), image_stage("result", "Reconstruction", out, f"{p['keep']:g}% of the coefficients.")],
                  {"full_reconstruction_max_error": float(np.abs(full - s[..., 0]).max()), "coefficients_kept_pct": p["keep"]})


# ------------------------------------------------------------------- DCT


def dct_matrix(n=8):
    k, i = np.mgrid[0:n, 0:n]
    M = np.sqrt(2.0 / n) * np.cos((2 * i + 1) * k * np.pi / (2 * n)); M[0] /= np.sqrt(2)
    return M


@algo("dct_basics", **C, compare=True, locality="Block-local: each 8×8 block is transformed independently.",
      params=[P.int("keep", "Coefficients kept per block", 10, 1, 64, "Zig-zag order: lowest-frequency coefficients first.")],
      what="The DCT expresses each 8×8 block as a mix of 64 cosine patterns. Most energy sits in the first few low-frequency coefficients, which is why JPEG can discard the rest.",
      how=["Split the luminance into 8×8 blocks (padding the edge by replication).", "Apply the orthonormal 2-D DCT: C = M·B·Mᵀ.", "Keep the first k coefficients in zig-zag order.", "Invert: B' = Mᵀ·C·M."],
      equations=[("DCT matrix", r"M_{k,n}=\alpha_k\cos\!\Big[\frac{(2n+1)k\pi}{16}\Big]"), ("Block transform", r"C=M\,B\,M^{T},\qquad B=M^{T}CM")], applications=["JPEG", "Compression"],
      limitation="Operates on luminance only; colour is restored from the original chroma. No quantisation tables or entropy coding.")
def dct(img, p):
    M = dct_matrix(8); g = luma(img); h, w = g.shape; H, W = -(-h // 8) * 8, -(-w // 8) * 8
    gp = np.pad(g, ((0, H - h), (0, W - w)), mode="edge") - 128
    B = gp.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)
    Cc = np.einsum("ij,abjk,lk->abil", M, B, M)
    zz = sorted(((i, j) for i in range(8) for j in range(8)), key=lambda t: (t[0] + t[1], t[1] if (t[0] + t[1]) % 2 == 0 else t[0]))
    mask = np.zeros((8, 8)); [mask.__setitem__(t, 1) for t in zz[:p["keep"]]]
    R = np.einsum("ji,abjk,kl->abil", M, Cc * mask, M)
    rec = R.transpose(0, 2, 1, 3).reshape(H, W)[:h, :w] + 128
    ref = np.stack([cv2.dct(B[a, b].astype(np.float32)) for a in range(min(2, B.shape[0])) for b in range(min(2, B.shape[1]))])
    mine = np.stack([Cc[a, b] for a in range(min(2, B.shape[0])) for b in range(min(2, B.shape[1]))])
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb) if img.ndim == 3 else None
    out = u8(rec) if img.ndim == 2 else cv2.cvtColor(np.dstack([u8(rec), ycc[..., 1], ycc[..., 2]]), cv2.COLOR_YCrCb2RGB)
    basis = np.zeros((8 * 9, 8 * 9)); 
    for i in range(8):
        for j in range(8):
            basis[i * 9:i * 9 + 8, j * 9:j * 9 + 8] = norm_u8(np.outer(M[i], M[j]))[0]
    basis_img = cv2.resize(u8(basis), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    energy = (Cc ** 2).sum(axis=(0, 1)); energy = energy / energy.sum()
    return Result(out, [image_stage("basis", "The 64 DCT basis patterns", basis_img, "Top-left = constant (DC); moving right/down = faster oscillations."), matrix_stage("energy", "Share of energy per coefficient (%)", energy * 100, "Almost everything is in the top-left corner.", None, ".2f"),
                        image_stage("result", "Reconstruction", out, f"Only {p['keep']} of 64 coefficients per block.")],
                  {"energy_kept_pct": float(100 * energy[mask.astype(bool)].sum()), "max_abs_diff_vs_cv2_dct": float(np.abs(mine - ref).max()), "coefficients_kept": p["keep"]})
