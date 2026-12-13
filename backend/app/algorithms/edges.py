"""Category C - edge detection. Gradient operators share one pipeline; Canny is implemented stage by stage."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from ..core.generic import (P, Result, algo, colormap, image_stage, matrix_stage, norm_u8, u8, _stack)
from ._kernel import BORDER_PARAM, correlate, odd_param, window
from .filtering.gaussian_blur import make_kernel

_GRAD = {
    "roberts_cross": ("Roberts Cross", [[0, 0, 0], [0, 1, 0], [0, 0, -1]], [[0, 0, 0], [0, 0, 1], [0, -1, 0]], "2×2 diagonal differences I(x,y)−I(x+1,y+1) and I(x+1,y)−I(x,y+1) (placed in a 3×3 grid, centre = (x,y))", "Smallest operator: very sensitive to noise."),
    "prewitt_x_and_y": ("Prewitt", [[-1, 0, 1]] * 3, [[-1, -1, -1], [0, 0, 0], [1, 1, 1]], "equal weights across three rows/columns", "Less rotation-accurate than Sobel."),
    "sobel_x_and_y": ("Sobel", [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], "smoothing weights 1-2-1 across the derivative", "Approximates gradients only; no thinning or thresholding."),
    "scharr": ("Scharr", [[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], [[-3, -10, -3], [0, 0, 0], [3, 10, 3]], "weights 3-10-3, optimised for rotational symmetry", "Same support as Sobel; larger response values."),
}


def _grad_algo(id, nm, kx, ky, desc, limit):
    Kx, Ky = np.array(kx, float), np.array(ky, float)

    _memo: dict = {}

    def parts(img, p):
        key = (img.tobytes(), img.shape, p["border"], p["normalize"])          # the inspector calls this once per pixel
        if _memo.get("key") == key:
            return _memo["val"]
        val = _parts(img, p)
        _memo.update(key=key, val=val)
        return val

    def _parts(img, p):
        gx, gy = correlate(img, Kx, p["border"]), correlate(img, Ky, p["border"])
        mag = np.hypot(gx, gy)
        scale = 255.0 / mag.max() if p["normalize"] and mag.max() > 0 else 1.0
        return gx, gy, mag, scale

    def inspect(src, p, x, y, out):
        k = 3
        win = window(src, x, y, k, p["border"])[..., 0].astype(float)
        gx, gy = float((Kx * win).sum()), float((Ky * win).sum())
        _, _, mag, scale = parts(src, p)
        m = float(np.hypot(gx, gy))
        val = int(np.clip(np.rint(m * scale), 0, 255))
        real = int(_stack(out)[y, x, 0])
        return {"tables": [{"title": "Neighbourhood I", "matrix": win.astype(int).tolist(), "fmt": "d"},
                           {"title": "Kernel Kx", "matrix": Kx.tolist(), "fmt": "g", "colorize": True}, {"title": "Kernel Ky", "matrix": Ky.tolist(), "fmt": "g", "colorize": True},
                           {"title": "Kx·I", "matrix": (Kx * win).tolist(), "fmt": "g"}, {"title": "Ky·I", "matrix": (Ky * win).tolist(), "fmt": "g"}],
                "lines": [f"Gx = Σ Kx·I = {gx:g}", f"Gy = Σ Ky·I = {gy:g}", f"|∇I| = √(Gx²+Gy²) = {m:.4f}", f"direction θ = atan2(Gy,Gx) = {np.degrees(np.arctan2(gy, gx)):.2f}°",
                          f"× scale {scale:.5f} → {val}   |   actual output {real}   {'✓ equal' if val == real else '≠ differs'}"], "verified": val == real}

    @algo(id, category="edge_detection", requires="gray", compare=False, inspect=inspect, locality="Local: 3×3 neighbourhood.", limitation=limit,
          params=[P.bool("normalize", "Scale to full range", True, "Multiply so the strongest edge is 255."), P.int("threshold", "Edge threshold (0-255)", 60, 0, 255, "Used for the thresholded edge-map stage."), BORDER_PARAM],
          what=f"{nm} estimates the intensity gradient with two small kernels ({desc}). Large gradient magnitude marks an edge; the angle gives its direction.",
          how=["Correlate the image with the horizontal kernel Kx → Gx.", "Correlate with the vertical kernel Ky → Gy.", "Magnitude √(Gx²+Gy²), direction atan2(Gy, Gx)."],
          equations=[("Gradient", r"\nabla I=(G_x,G_y)"), ("Magnitude", r"|\nabla I|=\sqrt{G_x^{2}+G_y^{2}}"), ("Direction", r"\theta=\operatorname{atan2}(G_y,G_x)")],
          applications=["Edge maps", "Feature extraction", "Canny's first stage"])
    def run(img, p):
        gx, gy, mag, scale = parts(img, p)
        out = u8(mag * scale)
        ang = np.arctan2(gy, gx)
        hsv = np.stack([((ang + np.pi) / (2 * np.pi) * 179).astype(np.uint8), np.full(ang.shape, 255, np.uint8), out], 2)
        gxn, glo, ghi = norm_u8(np.abs(gx))
        gyn, _, ghi2 = norm_u8(np.abs(gy))
        return Result(out, [matrix_stage("kx", "Horizontal kernel Kx", Kx, "Responds to left-right intensity change (vertical edges).", fmt="g"),
                            matrix_stage("ky", "Vertical kernel Ky", Ky, "Responds to up-down intensity change (horizontal edges).", fmt="g"),
                            image_stage("gx", "|Gx|", gxn, f"Absolute horizontal gradient, scaled (max {ghi:.1f})."), image_stage("gy", "|Gy|", gyn, f"Absolute vertical gradient, scaled (max {ghi2:.1f})."),
                            image_stage("magnitude", "Gradient magnitude", out, "√(Gx²+Gy²) " + ("scaled to 0-255." if p["normalize"] else "clipped to 0-255.")),
                            image_stage("direction", "Gradient direction (colour = angle, brightness = magnitude)", cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), "Hue encodes θ from −180° to +180°."),
                            image_stage("edges", "Thresholded edges", ((out > p["threshold"]) * 255).astype(np.uint8), f"Pixels with magnitude > {p['threshold']}.")],
                      {"max_gradient": float(mag.max()), "scale": scale, "edge_pixels": int((out > p["threshold"]).sum())})
    return run


for _id, (_n, _kx, _ky, _d, _l) in _GRAD.items():
    _grad_algo(_id, _n, _kx, _ky, _d, _l)


def _zero_cross(L, thr):
    """Sign change between a pixel and its right/down neighbour with a large enough jump."""
    zc = np.zeros(L.shape, bool)
    ch1 = (np.sign(L[:, :-1]) * np.sign(L[:, 1:]) < 0) & (np.abs(L[:, :-1] - L[:, 1:]) > thr)
    ch2 = (np.sign(L[:-1, :]) * np.sign(L[1:, :]) < 0) & (np.abs(L[:-1, :] - L[1:, :]) > thr)
    zc[:, :-1] |= ch1
    zc[:-1, :] |= ch2
    return zc


@algo("laplacian", category="edge_detection", requires="gray", compare=False, locality="Local: 3×3 neighbourhood.", limitation="Second derivatives amplify noise; no direction information.",
      params=[P.sel("connectivity", "Neighbourhood", "4", [("4", "4-neighbour"), ("8", "8-neighbour")], "Neighbours used."), P.num("zc_threshold", "Zero-crossing threshold", 10.0, 0.0, 200.0, "Minimum jump across zero to count as an edge.", 1.0), BORDER_PARAM],
      what="The Laplacian is the sum of second derivatives. At an edge it swings from positive to negative, so edges sit at its zero-crossings.",
      how=["Apply the Laplacian kernel.", "|response| is large near edges.", "Mark places where the sign flips with a large jump."],
      equations=[("Laplacian", r"\nabla^{2}I=I_{xx}+I_{yy}"), ("Zero-crossing", r"L(p)\,L(q)<0,\ |L(p)-L(q)|>T")], applications=["Blob/edge detection", "Basis for LoG"])
def laplacian_edge(img, p):
    K = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float) if p["connectivity"] == "4" else np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], float)
    L = correlate(img, K, p["border"])
    zc = _zero_cross(L, p["zc_threshold"])
    ab, lo, hi = norm_u8(np.abs(L))
    return Result((zc * 255).astype(np.uint8), [matrix_stage("kernel", "Laplacian kernel", K, "Sums to 0: flat regions give 0.", fmt="g"),
                                                image_stage("response", "|Laplacian response|", ab, f"Absolute response scaled; max |L| = {hi:.1f}."),
                                                image_stage("signed", "Signed response (128 = 0)", u8(np.clip(L, -127, 127) + 128), "Dark = negative, light = positive."),
                                                image_stage("zc", "Zero-crossings", (zc * 255).astype(np.uint8), "Sign changes with a jump above the threshold.")],
                  {"max_abs_response": float(np.abs(L).max()), "zero_crossings": int(zc.sum())})


@algo("laplacian_of_gaussian", category="edge_detection", requires="gray", compare=False, locality="Local: radius ≈ 3σ.", limitation="σ must match the scale of the edges you want.",
      params=[P.num("sigma", "σ", 1.5, 0.5, 6.0, "Scale: larger finds coarser edges.", 0.1), P.num("zc_threshold", "Zero-crossing threshold", 4.0, 0.0, 100.0, "Minimum jump across zero.", 0.5)],
      what="Laplacian of Gaussian first smooths (suppressing noise) and then takes the second derivative, all in one kernel - the 'Mexican hat'. Edges appear at zero-crossings.",
      how=["Build the LoG kernel for σ.", "Correlate with the image.", "Find zero-crossings."],
      equations=[("LoG", r"\nabla^{2}G(x,y)=-\frac{1}{\pi\sigma^{4}}\Big(1-\frac{x^{2}+y^{2}}{2\sigma^{2}}\Big)e^{-\frac{x^{2}+y^{2}}{2\sigma^{2}}}")], applications=["Blob detection (scale-space)", "Marr-Hildreth edges"])
def log(img, p):
    s = p["sigma"]
    r = int(np.ceil(3 * s))
    ax = np.arange(-r, r + 1, dtype=float)
    X, Y = np.meshgrid(ax, ax)
    R2 = X ** 2 + Y ** 2
    K = -(1 / (np.pi * s ** 4)) * (1 - R2 / (2 * s ** 2)) * np.exp(-R2 / (2 * s ** 2))
    K -= K.mean()                                   # discrete kernel must sum to 0
    L = correlate(img, K, "reflect101")
    zc = _zero_cross(L, p["zc_threshold"])
    sn, _, _ = norm_u8(L)
    return Result((zc * 255).astype(np.uint8), [matrix_stage("kernel", "LoG kernel", K, f"{K.shape[0]}×{K.shape[0]}; sum forced to 0 (it was {K.sum() + K.mean() * K.size:.2e}).", fmt=".4f"),
                                                image_stage("response", "LoG response (scaled)", sn, "Signed response, min-max scaled."), image_stage("zc", "Zero-crossings", (zc * 255).astype(np.uint8), "Edges.")],
                  {"kernel_size": K.shape[0], "kernel_sum": float(K.sum()), "zero_crossings": int(zc.sum())})


# ------------------------------------------------------------------------------- Canny
def canny_stages(g: np.ndarray, ksize: int, sigma: float, low: float, high: float):
    sm_f = correlate(g, make_kernel(ksize, sigma, sigma)["K"], "reflect101")
    sm = u8(sm_f)
    Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
    gx, gy = correlate(sm, Kx, "reflect101"), correlate(sm, Kx.T, "reflect101")
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0          # fold to [0,180): edge orientation is axis-like
    q = np.zeros(ang.shape, int)                                      # 0:0° 1:45° 2:90° 3:135°
    q[(ang >= 22.5) & (ang < 67.5)] = 1
    q[(ang >= 67.5) & (ang < 112.5)] = 2
    q[(ang >= 112.5) & (ang < 157.5)] = 3
    Pm = np.pad(mag, 1)
    h, w = mag.shape
    nb = {0: (Pm[1:h + 1, 0:w], Pm[1:h + 1, 2:w + 2]), 1: (Pm[2:h + 2, 2:w + 2], Pm[0:h, 0:w]),            # 45°: (x+1,y+1)/(x-1,y-1) (image y points down)
          2: (Pm[0:h, 1:w + 1], Pm[2:h + 2, 1:w + 1]), 3: (Pm[0:h, 2:w + 2], Pm[2:h + 2, 0:w])}            # 135°: (x+1,y-1)/(x-1,y+1)
    keep = np.zeros(mag.shape, bool)
    for d, (a, b) in nb.items():
        keep |= (q == d) & (mag >= a) & (mag >= b)
    nms = np.where(keep, mag, 0.0)
    strong, weak = nms >= high, (nms >= low) & (nms < high)
    lab, n = ndimage.label(strong | weak, structure=np.ones((3, 3)))
    has_strong = np.zeros(n + 1, bool)
    has_strong[np.unique(lab[strong])] = True
    has_strong[0] = False
    final = has_strong[lab]
    return dict(smooth=sm, gx=gx, gy=gy, mag=mag, ang=ang, nms=nms, strong=strong, weak=weak, final=final, ncomp=n)


@algo("canny_edge_detection", category="edge_detection", requires="gray", compare=False, locality="Mostly local, but hysteresis connects edges across the whole image (global dependency).",
      limitation="Educational implementation: NMS uses 4 quantised directions and no sub-pixel interpolation, so results differ slightly from cv2.Canny (the agreement is reported below).",
      params=[odd_param("ksize", "Gaussian kernel size", 5, 3, 15), P.num("sigma", "Gaussian σ", 1.4, 0.5, 5.0, "Pre-smoothing strength.", 0.1),
              P.int("low", "Lower threshold", 50, 1, 1000, "Gradient magnitude (unnormalised Sobel) below this is discarded."), P.int("high", "Upper threshold", 150, 2, 1500, "Magnitude at/above this is a strong edge.")],
      what="Canny is a multi-stage edge detector: smooth, find gradients, thin edges to one pixel, and keep only edge chains that contain a strong response.",
      how=["Gaussian smoothing removes noise.", "Sobel gradients give magnitude and direction.", "Non-maximum suppression keeps only ridge-top pixels along the gradient.", "Double threshold labels strong/weak candidates.", "Hysteresis keeps weak pixels only if connected to a strong pixel."],
      equations=[("Smoothing", r"I_s=G_\sigma*I"), ("Gradient", r"|\nabla I_s|=\sqrt{G_x^2+G_y^2}"), ("NMS", r"M(p)=\begin{cases}|\nabla I|&|\nabla I|\ge\text{both neighbours along }\theta\\0&\text{else}\end{cases}"), ("Hysteresis", r"\text{keep weak }p\iff p\leadsto\text{strong via 8-connected path}")],
      applications=["Object boundary extraction", "Lane detection", "Preprocessing for Hough/contours"])
def canny(img, p):
    lo, hi = float(min(p["low"], p["high"])), float(max(p["low"], p["high"]))
    s = canny_stages(img, p["ksize"], p["sigma"], lo, hi)
    out = (s["final"] * 255).astype(np.uint8)
    mag8, _, mhi = norm_u8(s["mag"])
    ang_img = cv2.cvtColor(np.stack([(s["ang"] / 180 * 179).astype(np.uint8), np.full(img.shape, 255, np.uint8), mag8], 2), cv2.COLOR_HSV2RGB)
    dt = np.zeros(img.shape, np.uint8)
    dt[s["weak"]] = 128
    dt[s["strong"]] = 255
    ref = cv2.Canny(s["smooth"], lo, hi, apertureSize=3, L2gradient=True) > 0   # same pre-smoothed input, so only NMS/hysteresis differ
    inter, union = int((s["final"] & ref).sum()), int((s["final"] | ref).sum())
    return Result(out, [image_stage("smooth", "1. Gaussian smoothing", s["smooth"], f"{p['ksize']}×{p['ksize']}, σ={p['sigma']}."),
                        image_stage("magnitude", "2. Gradient magnitude", mag8, f"Sobel on the smoothed image; max = {mhi:.1f} (scaled to display)."),
                        image_stage("direction", "2b. Gradient orientation (hue) × magnitude", ang_img, "Orientation folded to 0-180° (an edge has no 'sign')."),
                        image_stage("nms", "3. Non-maximum suppression", norm_u8(s["nms"])[0], f"{int((s['nms'] > 0).sum()):,} thin-edge candidates remain."),
                        image_stage("double", "4. Double threshold", dt, f"white = strong (≥{hi:g}), gray = weak ({lo:g}-{hi:g}); {int(s['strong'].sum())} strong, {int(s['weak'].sum())} weak."),
                        image_stage("hysteresis", "5. Hysteresis result", out, "Weak pixels kept only if 8-connected to a strong pixel.")],
                  {"strong_pixels": int(s["strong"].sum()), "weak_pixels": int(s["weak"].sum()), "final_edge_pixels": int(s["final"].sum()), "connected_components": int(s["ncomp"]),
                   "iou_with_cv2_canny": inter / union if union else 1.0})
