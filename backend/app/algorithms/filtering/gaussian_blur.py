"""Gaussian Blur - the reference implementation for every VisionLab algorithm.

Everything the UI shows for this algorithm is produced here from the user's pixels:

* the kernel is generated from the Gaussian formula for the requested size / sigma,
* border handling is explicit (``np.pad`` + an index map that explains it),
* the convolution is computed in float64, then rounded (half-to-even) and clipped
  to uint8, exactly as described to the user,
* the pixel inspector recomputes the weighted sum for ONE pixel from the explicit
  neighbourhood and reports whether it equals the real output pixel.

Arithmetic note
---------------
The 2-D Gaussian is separable: K(i, j) = ky(j) * kx(i).  The full-image
convolution therefore runs as two 1-D passes (O(k) instead of O(k^2) per pixel).
The inspector evaluates the full 2-D sum.  The two differ only at the ~1e-16
floating-point level, which can matter only if a value lies within 1e-12 of
x.5.  The inspector always reports the *actual* output pixel and an explicit
``matches_output`` flag, so any discrepancy would be visible rather than hidden.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from skimage.metrics import structural_similarity

from ...core.errors import ParamError
from ...core.registry import AlgorithmImpl
from .gaussian_blur_content import META, BORDER_MODES, EQUATIONS

_NP_MODE = {k: v["np_mode"] for k, v in BORDER_MODES.items()}




# ----------------------------------------------------------------- parameters
def validate_params(params: dict) -> dict:
    try:
        size = int(params.get("kernel_size", 5))
        sigma_x = float(params.get("sigma_x", 1.0))
        link = bool(params.get("link_sigma", True))
        sigma_y_raw = params.get("sigma_y", None)
        border = str(params.get("border", "reflect101"))
    except (TypeError, ValueError) as exc:
        raise ParamError("Parameters have the wrong type.") from exc
    if size < 3 or size > 31 or size % 2 == 0:
        raise ParamError("kernel_size must be an odd integer between 3 and 31.")
    if not (0.1 <= sigma_x <= 20.0) or not math.isfinite(sigma_x):
        raise ParamError("sigma_x must be between 0.1 and 20.")
    if link or sigma_y_raw is None:
        sigma_y = sigma_x
    else:
        try:
            sigma_y = float(sigma_y_raw)
        except (TypeError, ValueError) as exc:
            raise ParamError("sigma_y must be a number.") from exc
        if not (0.1 <= sigma_y <= 20.0) or not math.isfinite(sigma_y):
            raise ParamError("sigma_y must be between 0.1 and 20.")
    if border not in BORDER_MODES:
        raise ParamError(f"border must be one of {sorted(BORDER_MODES)}.")
    return {"kernel_size": size, "sigma_x": sigma_x, "sigma_y": sigma_y,
            "link_sigma": bool(link or sigma_y_raw is None), "border": border}


# ------------------------------------------------------------------- kernel
def make_kernel(size: int, sigma_x: float, sigma_y: float) -> dict[str, Any]:
    """Build the Gaussian kernel from G(x,y) = exp(-(x²/2σx² + y²/2σy²)) / (2π σx σy)."""
    r = size // 2
    ax = np.arange(-r, r + 1, dtype=np.float64)
    gx = np.exp(-(ax ** 2) / (2.0 * sigma_x ** 2))
    gy = np.exp(-(ax ** 2) / (2.0 * sigma_y ** 2))
    kx = gx / gx.sum()
    ky = gy / gy.sum()
    K = np.outer(ky, kx)  # K[j, i] = ky(j) * kx(i): rows = y, cols = x
    X, Y = np.meshgrid(ax, ax)
    G = np.exp(-(X ** 2 / (2 * sigma_x ** 2) + Y ** 2 / (2 * sigma_y ** 2))) / (2 * math.pi * sigma_x * sigma_y)
    raw_sum = float(G.sum())
    return {"r": r, "kx": kx, "ky": ky, "K": K, "G_raw": G, "raw_sum": raw_sum,
            "norm_err": float(np.max(np.abs(K - G / raw_sum)))}


# ------------------------------------------------------------------- border
def pad_image(img: np.ndarray, r: int, border: str) -> np.ndarray:
    pad = ((r, r), (r, r)) + (((0, 0),) if img.ndim == 3 else ())
    return np.pad(img, pad, mode=_NP_MODE[border])


def source_index(i: int, n: int, border: str) -> int | None:
    """Source coordinate (0..n-1) that padded coordinate ``i`` copies; None for zero padding."""
    if 0 <= i < n:
        return i
    if border == "constant":
        return None
    if border == "replicate":
        return min(max(i, 0), n - 1)
    if border == "wrap":
        return i % n
    if border == "reflect101":
        p = 2 * (n - 1)
        i = i % p
        return p - i if i >= n else i
    if border == "reflect":
        p = 2 * n
        i = i % p
        return p - 1 - i if i >= n else i
    raise ParamError("unknown border")


def _stack(img: np.ndarray) -> np.ndarray:
    return img[:, :, None] if img.ndim == 2 else img


def _channel_names(img: np.ndarray) -> list[str]:
    return ["Gray"] if img.ndim == 2 else ["R", "G", "B"]


# --------------------------------------------------------------- convolution
def convolve_float(padded: np.ndarray, kx: np.ndarray, ky: np.ndarray, h: int, w: int) -> np.ndarray:
    """Two exact 1-D passes over the padded image, float64. Returns (h, w, C)."""
    P = _stack(padded).astype(np.float64)
    k = kx.size
    tmp = np.zeros((P.shape[0], w, P.shape[2]))
    for i in range(k):
        tmp += kx[i] * P[:, i:i + w, :]
    out = np.zeros((h, w, P.shape[2]))
    for j in range(k):
        out += ky[j] * tmp[j:j + h, :, :]
    return out


def to_uint8(values: np.ndarray) -> np.ndarray:
    """Round half to even (np.rint), clip to [0, 255], cast to uint8."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ analysis
def _hist(img: np.ndarray) -> list[list[int]]:
    s = _stack(img)
    return [np.bincount(s[:, :, c].ravel(), minlength=256).tolist() for c in range(s.shape[2])]


def _stats(img: np.ndarray) -> list[dict]:
    s = _stack(img).astype(np.float64)
    names = _channel_names(img)
    return [{"channel": names[c], "mean": float(s[:, :, c].mean()), "std": float(s[:, :, c].std()),
             "min": int(s[:, :, c].min()), "max": int(s[:, :, c].max())} for c in range(s.shape[2])]


def _luma(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.float64)
    return a if a.ndim == 2 else 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]


def _edge_energy(img: np.ndarray) -> float:
    L = _luma(img)
    return float(np.abs(np.diff(L, axis=1)).mean() + np.abs(np.diff(L, axis=0)).mean())


def analyse_change(src: np.ndarray, out: np.ndarray) -> dict:
    a = src.astype(np.float64)
    b = out.astype(np.float64)
    diff = np.abs(a - b)
    mse = float(((a - b) ** 2).mean())
    h, w = src.shape[:2]
    win = min(7, h, w)
    if win % 2 == 0:
        win -= 1
    ssim = float(structural_similarity(src, out, data_range=255, win_size=win,
                                       channel_axis=2 if src.ndim == 3 else None))
    ee_in, ee_out = _edge_energy(src), _edge_energy(out)
    dmax = float(diff.max())
    gain = 255.0 / dmax if dmax > 0 else 1.0
    return {
        "stats_input": _stats(src), "stats_output": _stats(out),
        "stats_basis": "per channel (R, G, B)" if src.ndim == 3 else "single gray channel",
        "histogram_input": _hist(src), "histogram_output": _hist(out),
        "difference": {
            "mean_abs_difference": float(diff.mean()), "max_abs_difference": dmax,
            "rmse": math.sqrt(mse), "mse": mse,
            "psnr_db": None if mse == 0 else float(10 * math.log10(255.0 ** 2 / mse)),
            "ssim": ssim, "ssim_window": win,
            "changed_pixel_fraction": float((diff.max(axis=2) > 0).mean() if diff.ndim == 3 else (diff > 0).mean()),
            "difference_gain": gain,
            "reference": "input image (original)",
            "interpretation": ("PSNR and SSIM here measure how far the blurred output is from the ORIGINAL. "
                               "Lower similarity means more smoothing - it is not a quality score, and a higher "
                               "PSNR does not mean a 'better' picture."),
        },
        "sharpness": {"edge_energy_input": ee_in, "edge_energy_output": ee_out,
                      "edge_energy_ratio": ee_out / ee_in if ee_in > 0 else None,
                      "definition": "mean |horizontal diff| + mean |vertical diff| of luminance"},
    }


# ----------------------------------------------------------------- the class
class GaussianBlur(AlgorithmImpl):
    meta = META

    def validate(self, params: dict) -> dict:
        return validate_params(params)

    # .................................................................. run
    def run(self, image: np.ndarray, params: dict) -> dict:
        p = validate_params(params)
        h, w = image.shape[:2]
        kd = make_kernel(p["kernel_size"], p["sigma_x"], p["sigma_y"])
        r = kd["r"]
        t0 = time.perf_counter()
        padded = pad_image(image, r, p["border"])
        full = convolve_float(padded, kd["kx"], kd["ky"], h, w)
        out_u8 = to_uint8(full)
        output = out_u8[:, :, 0] if image.ndim == 2 else out_u8
        elapsed = (time.perf_counter() - t0) * 1000.0

        analysis = analyse_change(image, output)
        dmap = np.abs(image.astype(np.float64) - output.astype(np.float64))
        dmap = dmap if dmap.ndim == 2 else dmap.max(axis=2)
        diff_img = np.clip(np.rint(dmap * analysis["difference"]["difference_gain"]), 0, 255).astype(np.uint8)

        rounding = full - np.rint(full)
        K = kd["K"]
        sx, sy, size = p["sigma_x"], p["sigma_y"], p["kernel_size"]
        mass = math.erf((r + 0.5) / (sx * math.sqrt(2))) * math.erf((r + 0.5) / (sy * math.sqrt(2)))
        kernel = {
            "size": size, "radius": r, "sigma_x": sx, "sigma_y": sy,
            "matrix": K.tolist(), "row_x": kd["kx"].tolist(), "row_y": kd["ky"].tolist(),
            "sum": float(K.sum()), "raw_sum_before_normalisation": kd["raw_sum"],
            "center_weight": float(K[r, r]), "min_weight": float(K.min()), "max_weight": float(K.max()),
            "separable": True, "max_abs_error_vs_direct_2d_normalisation": kd["norm_err"],
            "continuous_mass_inside_window_approx": mass,
            "mass_note": ("Approximation: fraction of the ideal, infinitely wide Gaussian that falls inside "
                          "this window (via the error function). Below ~0.99 the window truncates the bell."),
        }
        math_data = {
            "equations": EQUATIONS,
            "values": {"kernel_size": size, "radius": r, "sigma_x": sx, "sigma_y": sy,
                       "border": p["border"], "border_label": BORDER_MODES[p["border"]]["label"],
                       "border_description": BORDER_MODES[p["border"]]["description"]},
            "arithmetic": {
                "compute_dtype": "float64", "input_dtype": "uint8", "output_dtype": "uint8",
                "rounding": "round half to even (numpy.rint)", "clipping": "clip to [0, 255]",
                "clipped_values": int(np.count_nonzero((full < 0) | (full > 255))),
                "max_rounding_error": float(np.abs(rounding).max()),
                "implementation_note": ("Full image = two exact 1-D passes (kernel is separable); the pixel "
                                        "inspector evaluates the explicit 2-D sum. They agree to ~1e-13."),
            },
            "locality": ("Local operation: each output pixel depends only on the "
                         f"{size}×{size} input neighbourhood around it."),
        }
        stages = [
            {"id": "input", "title": "Original image", "kind": "image", "image": "input",
             "explanation": "The uploaded image, decoded to 8-bit and used as the only source of every number below.",
             "numbers": {"width": w, "height": h, "channels": 1 if image.ndim == 2 else 3}},
            {"id": "kernel", "title": "Kernel generation", "kind": "matrix", "image": None,
             "explanation": (f"The {size}×{size} kernel is built from the Gaussian formula with σx={sx:g}, σy={sy:g}, "
                             f"then divided by its sum ({kd['raw_sum']:.6f}) so the weights add up to 1."),
             "numbers": {"sum": kernel["sum"], "center_weight": kernel["center_weight"],
                         "raw_sum_before_normalisation": kd["raw_sum"]}},
            {"id": "padding", "title": "Border padding", "kind": "image", "image": "padded",
             "explanation": (f"{BORDER_MODES[p['border']]['label']}: the image is extended by {r} pixel(s) on every side "
                             f"so border pixels also have a full {size}×{size} neighbourhood. "
                             + BORDER_MODES[p["border"]]["description"]),
             "numbers": {"padded_width": w + 2 * r, "padded_height": h + 2 * r, "pad": r}},
            {"id": "neighborhood", "title": "Neighbourhood selection", "kind": "on_demand", "image": None,
             "explanation": "For one output pixel, the matching k×k block of input pixels is picked. Click any pixel to see it."},
            {"id": "weighted", "title": "Weighted multiplication", "kind": "on_demand", "image": None,
             "explanation": "Each neighbour is multiplied by the kernel weight at the same position (element-wise)."},
            {"id": "sum", "title": "Summation and rounding", "kind": "on_demand", "image": None,
             "explanation": "The products are added; the sum is rounded half-to-even and clipped to 0-255 to give the output pixel."},
            {"id": "convolution", "title": "Convolution across the image", "kind": "image", "image": "output",
             "explanation": "Sliding the kernel over every pixel (two exact 1-D passes) produces the blurred image.",
             "numbers": {"processing_time_ms": elapsed, "clipped_values": math_data["arithmetic"]["clipped_values"]}},
            {"id": "difference", "title": "Difference from original", "kind": "image", "image": "difference",
             "explanation": (f"|original − blurred| (largest channel difference), multiplied by "
                             f"{analysis['difference']['difference_gain']:.2f} so the biggest change is white."),
             "numbers": {"gain": analysis["difference"]["difference_gain"]}},
        ]
        return {
            "arrays": {"output": output, "padded": padded, "difference": diff_img},
            "data": {
                "algorithm": "gaussian_blur",
                "parameters": p,
                "input_metadata": {"width": w, "height": h, "channels": 1 if image.ndim == 2 else 3,
                                   "dtype": str(image.dtype), "channel_names": _channel_names(image)},
                "output_metadata": {"width": w, "height": h, "channels": 1 if image.ndim == 2 else 3,
                                    "dtype": str(output.dtype)},
                "kernel": kernel, "mathematical_data": math_data, "stages": stages,
                "change_analysis": analysis,
                "metrics": {"processing_time_ms": elapsed},
                "processing_time_ms": elapsed,
            },
        }

    # ............................................................... inspect
    def inspect(self, image: np.ndarray, params: dict, x: int, y: int, output: np.ndarray | None = None) -> dict:
        p = validate_params(params)
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            raise ParamError(f"Pixel ({x}, {y}) is outside the {w}×{h} image.")
        kd = make_kernel(p["kernel_size"], p["sigma_x"], p["sigma_y"])
        r, K = kd["r"], kd["K"]
        padded = pad_image(image, r, p["border"])
        if output is None:
            output = self.run(image, p)["arrays"]["output"]
        win = _stack(padded)[y:y + 2 * r + 1, x:x + 2 * r + 1, :]  # window centred on (x, y)
        src = [[None] * (2 * r + 1) for _ in range(2 * r + 1)]
        pad_mask = [[False] * (2 * r + 1) for _ in range(2 * r + 1)]
        n_pad = 0
        for j in range(-r, r + 1):
            for i in range(-r, r + 1):
                sx_, sy_ = source_index(x + i, w, p["border"]), source_index(y + j, h, p["border"])
                inside = 0 <= x + i < w and 0 <= y + j < h
                pad_mask[j + r][i + r] = not inside
                n_pad += 0 if inside else 1
                src[j + r][i + r] = None if (sx_ is None or sy_ is None) else [int(sx_), int(sy_)]
        names = _channel_names(image)
        out_s = _stack(output)
        channels = []
        for c in range(win.shape[2]):
            nb = win[:, :, c].astype(np.float64)
            prod = K * nb
            total = float(prod.sum())
            rounded = float(np.rint(total))
            clipped = int(min(max(rounded, 0.0), 255.0))
            actual = int(out_s[y, x, c])
            channels.append({
                "channel": names[c], "neighborhood": win[:, :, c].astype(int).tolist(),
                "products": prod.tolist(), "weighted_sum": total, "rounded": int(rounded),
                "clipped": clipped, "output_pixel": actual, "matches_output": clipped == actual,
                "input_pixel": int(_stack(image)[y, x, c]),
            })
        return {
            "x": x, "y": y, "kernel_size": p["kernel_size"], "radius": r, "border": p["border"],
            "kernel": K.tolist(), "channels": channels, "is_padding": pad_mask, "source_coordinates": src,
            "padding_cells": n_pad, "total_cells": (2 * r + 1) ** 2,
            "touches_border": n_pad > 0,
            "border_explanation": (
                f"{n_pad} of {(2 * r + 1) ** 2} neighbourhood cells lie outside the image and are filled by "
                f"'{BORDER_MODES[p['border']]['label']}'. " + BORDER_MODES[p["border"]]["description"]
                if n_pad else "The whole neighbourhood lies inside the image: no border handling is needed."),
            "all_match": all(c["matches_output"] for c in channels),
            "dependency": f"Local: depends only on the {p['kernel_size']}×{p['kernel_size']} neighbourhood shown.",
        }

    # ........................................................ step-by-step view
    def steps(self, image: np.ndarray, params: dict, x0: int, y0: int, wd: int, ht: int, output: np.ndarray | None = None) -> dict:
        from ...core.steps import build_steps
        from ...core.generic import jsonable
        from .._kernel import kernel_inspector
        p = validate_params(params)
        if output is None:
            output = self.run(image, p)["arrays"]["output"]

        def kfn(q):
            return make_kernel(q["kernel_size"], q["sigma_x"], q["sigma_y"])["K"], q["border"]
        return jsonable(build_steps(algo_id="gaussian_blur", src=image, out=output, params=p, inspect_fn=kernel_inspector(kfn, lambda s: s, "round, clip to 0-255"),
                                    x0=x0, y0=y0, w=wd, h=ht, mode="window", border=p["border"]))

    # ................................................................ region
    def region(self, image: np.ndarray, params: dict, x0: int, y0: int, wd: int, ht: int,
               output: np.ndarray | None = None) -> dict:
        p = validate_params(params)
        h, w = image.shape[:2]
        if wd < 1 or ht < 1 or x0 < 0 or y0 < 0 or x0 + wd > w or y0 + ht > h:
            raise ParamError("Region must lie fully inside the image.")
        kd = make_kernel(p["kernel_size"], p["sigma_x"], p["sigma_y"])
        r, K = kd["r"], kd["K"]
        padded = _stack(pad_image(image, r, p["border"]))
        if output is None:
            output = self.run(image, p)["arrays"]["output"]
        out_s, in_s = _stack(output), _stack(image)
        patch = padded[y0:y0 + ht + 2 * r, x0:x0 + wd + 2 * r, :]
        mask = [[not (0 <= x0 - r + i < w and 0 <= y0 - r + j < h) for i in range(wd + 2 * r)]
                for j in range(ht + 2 * r)]
        sums = np.zeros((ht, wd, patch.shape[2]))
        for j in range(ht):
            for i in range(wd):
                sums[j, i] = (K[:, :, None] * patch[j:j + 2 * r + 1, i:i + 2 * r + 1, :].astype(np.float64)).sum(axis=(0, 1))
        return {
            "x0": x0, "y0": y0, "width": wd, "height": ht, "radius": r, "kernel": K.tolist(),
            "channel_names": _channel_names(image),
            "patch": patch.astype(int).tolist(), "patch_is_padding": mask,
            "input": in_s[y0:y0 + ht, x0:x0 + wd, :].astype(int).tolist(),
            "weighted_sums": sums.tolist(),
            "output": out_s[y0:y0 + ht, x0:x0 + wd, :].astype(int).tolist(),
        }
