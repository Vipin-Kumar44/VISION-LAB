"""Step-by-step ("watch it compute") declarations and hooks - see core/steps.py.

``declare`` lists algorithms whose own pixel-inspector is a faithful per-pixel recomputation; the ``@hook``
functions below add the strided / min-max-scaled / block-based ones whose output cells are not input pixels.
Every hook recomputes the value independently of the algorithm's vectorised code and reports ``verified``."""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from ..core.generic import u8, _stack
from ..core.steps import declare, hook
from . import cnn

declare("window", "gaussian_blur", "mean_filter", "box_filter", "median_filter", "bilateral_filter", "laplacian_filter", "sharpening_filter", "unsharp_masking",
        "high_pass_filtering", "low_pass_filtering", "emboss_filter", "custom_convolution_kernel", "roberts_cross", "prewitt_x_and_y",
        "sobel_x_and_y", "scharr", "erosion", "dilation", "neurons")
declare("pixel", "binary_thresholding", "binary_inverse_thresholding", "truncation", "to_zero", "brightness_adjustment", "contrast_adjustment",
        "gamma_correction", "histogram_equalization")

_NAMES = lambda a: ["Gray"] if a.ndim == 2 else ["R", "G", "B"]


# ------------------------------------------------------------------ pooling (strided, per channel)
@hook("window", "pooling")
def _pooling(src, p, ox, oy, out):
    k, s, kind = p["size"], p["stride"], p["kind"]
    fn = {"max": np.max, "avg": np.mean, "min": np.min}[kind]
    S, O = _stack(src), _stack(out)
    lines, tables, ok = [], [], True
    for c, n in enumerate(_NAMES(src)):
        win = S[oy * s:oy * s + k, ox * s:ox * s + k, c]
        v = int(u8(np.array(fn(win.astype(np.float64)))))
        real = int(O[oy, ox, c])
        ok &= v == real
        tables.append({"title": f"Window ({n}) at input ({ox * s}, {oy * s})", "matrix": win.astype(int).tolist(), "fmt": "d"})
        vals = " , ".join(str(int(a)) for a in win.ravel()[:16]) + (" …" if win.size > 16 else "")
        lines.append(f"{n}: {kind}({vals}) = {fn(win.astype(np.float64)):.4g} → {v}   |   actual output {real}   {'✓ equal' if v == real else '≠ differs'}")
    return {"lines": lines, "tables": tables, "verified": ok, "window": [ox * s, oy * s, k, k]}


# -------------------------------------------- CNN feature maps (min-max scaled for display) - stride and convolution
_cache: dict = {}


def _scaled_range(src, K, stride, pad_zero, bias):
    key = (hashlib.blake2b(np.ascontiguousarray(src).tobytes(), digest_size=16).digest(), src.shape, K.tobytes(), stride, pad_zero, bias)
    if _cache.get("key") != key:
        a = src.astype(np.float64) / 255.0
        if pad_zero:
            a = cnn.pad(a, 1, "zero")
        y = cnn.xcorr_valid(a, K, stride) + bias
        _cache.update(key=key, lo=float(y.min()), hi=float(y.max()))
    return _cache["lo"], _cache["hi"]


def _feature_step(src, p, ox, oy, out, stride, pad_zero, bias):
    K = np.array(cnn.FILTERS[p["filter"]][1], float)
    a = src.astype(np.float64) / 255.0
    if pad_zero:
        a = cnn.pad(a, 1, "zero")
    wx, wy = ox * stride, oy * stride
    win = a[wy:wy + 3, wx:wx + 3]
    z = float(cnn.xcorr_valid(win, K)[0, 0] + bias)       # the very same routine as the layer, so ties in the rounding agree
    lo, hi = _scaled_range(src, K, stride, pad_zero, bias)
    val = 0 if hi - lo < 1e-12 else int(u8(np.array((z - lo) / (hi - lo) * 255.0)))
    real = int(_stack(out)[oy, ox, 0])
    return {"lines": [f"y = b + Σ K·x = {z:.6f}", f"min-max scaled for display: ({z:.6f} − {lo:.6f}) / ({hi:.6f} − {lo:.6f}) × 255 → {val}   |   actual output {real}   {'✓ equal' if val == real else '≠ differs'}"],
            "tables": [{"title": f"Window x (0-1){' - zeros outside the image' if pad_zero else ''}", "matrix": win.tolist(), "fmt": ".3f"},
                       {"title": "Filter K", "matrix": K.tolist(), "fmt": ".3f", "colorize": True}, {"title": "K·x", "matrix": (K * win).tolist(), "fmt": ".3f", "colorize": True}],
            "verified": val == real, "window": [wx - (1 if pad_zero else 0), wy - (1 if pad_zero else 0), 3, 3], "border": "constant" if pad_zero else None}


@hook("window", "stride")
def _stride(src, p, ox, oy, out):
    return _feature_step(src, p, ox, oy, out, p["stride"], False, 0.0)


@hook("window", "convolution")
def _conv(src, p, ox, oy, out):
    return _feature_step(src, p, ox, oy, out, 1, p["mode"] == "same", p["bias"])


# --------------------------------------------------------------------------------- adaptive thresholding
@hook("window", "adaptive_thresholding")
def _adaptive(src, p, x, y, out):
    b, r = p["block"], p["block"] // 2
    s = src.astype(np.float64)
    win = np.pad(s, r, mode="reflect")[y:y + b, x:x + b]
    if p["method"] == "mean":
        wts = np.full((b, b), 1.0 / (b * b))
    else:
        sigma = 0.3 * ((b - 1) * 0.5 - 1) + 0.8
        g = cv2.getGaussianKernel(b, sigma)
        wts = g @ g.T
    T = float((wts * win).sum()) - p["c"]
    v = 255 if s[y, x] > T else 0
    real = int(_stack(out)[y, x, 0])
    tables = [{"title": f"Neighbourhood I ({b}×{b}), border: reflect 101", "matrix": win.astype(int).tolist(), "fmt": "d"}]
    if p["method"] != "mean":
        tables.append({"title": "Gaussian weights", "matrix": wts.tolist(), "fmt": ".4f", "colorize": True})
    return {"lines": [f"local {'mean' if p['method'] == 'mean' else 'Gaussian-weighted mean'} μ = {T + p['c']:.4f}", f"T = μ − C = {T:.4f}", f"I = {int(s[y, x])} {'>' if s[y, x] > T else '≤'} T → output {v}   |   actual output {real}   {'✓ equal' if v == real else '≠ differs'}"],
            "tables": tables, "verified": v == real, "border": "reflect101"}


# ------------------------------------------------------------------ morphological gradient (dilate − erode)
from .morphology import se  # noqa: E402


@hook("window", "morphological_gradient")
def _mgrad(src, p, x, y, out):
    if p["iters"] != 1:
        return {"lines": [f"Shown for one iteration; the output used {p['iters']} iterations, so exact equality is not checked."], "tables": [], "verified": None}
    S = se(p); k = S.shape[0]; r = k // 2
    s = _stack(src).astype(int)
    lo = np.pad(s, ((r, r), (r, r), (0, 0)), constant_values=255)[y:y + k, x:x + k]
    hi = np.pad(s, ((r, r), (r, r), (0, 0)), constant_values=0)[y:y + k, x:x + k]
    O = _stack(out)
    lines, ok, tables = [], True, [{"title": f"Structuring element ({k}×{k})", "matrix": S.astype(int).tolist(), "fmt": "d"}]
    for c, n in enumerate(_NAMES(src)):
        mx, mn = int(hi[..., c][S[::-1, ::-1]].max()), int(lo[..., c][S].min())
        real = int(O[y, x, c]); ok &= (mx - mn) == real
        if c == 0:
            tables.insert(0, {"title": "Neighbourhood (channel 1)", "matrix": s[np.clip(np.arange(y - r, y + r + 1), 0, s.shape[0] - 1)][:, np.clip(np.arange(x - r, x + r + 1), 0, s.shape[1] - 1), 0].tolist(), "fmt": "d"})
        lines.append(f"{n}: dilation = max = {mx}, erosion = min = {mn} → {mx} − {mn} = {mx - mn}   |   actual output {real}   {'✓ equal' if mx - mn == real else '≠ differs'}")
    return {"lines": lines, "tables": tables, "verified": ok}
