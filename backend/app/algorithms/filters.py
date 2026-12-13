"""Category B - spatial filtering (linear kernels share an exact, verifiable inspector)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from ..core.generic import (P, Result, algo, image_stage, matrix_stage, plot_stage, table_stage, u8, gray_u8, _stack)
from ._kernel import BORDER_PARAM, correlate, kernel_inspector, odd_param, window, _SCIPY
from .filtering.gaussian_blur import make_kernel


def _kernel_filter(img, K, border, post=lambda s: s):
    return u8(post(correlate(img, K, border)))


def _linear_algo(id, kfn, post=lambda s: s, post_text="round, clip to 0-255", extra_params=None, requires="any", **kw):
    """Register a linear filter whose kernel is produced by ``kfn(p) -> (K, border)``."""
    @algo(id, params=(extra_params or []), requires=requires, inspect=kernel_inspector(kfn, post, post_text), **kw)
    def run(img, p):
        K, border = kfn(p)
        S = correlate(img, K, border)
        out = u8(post(S))
        st = [matrix_stage("kernel", "Kernel", K, f"{K.shape[0]}×{K.shape[1]} weights; Σ = {K.sum():.4f}.", {"sum": float(K.sum())}, ".4f"),
              image_stage("output", "Filtered image", out, "Each pixel replaced by the weighted sum of its neighbourhood (correlation), then rounded and clipped.")]
        return Result(out, st, {"kernel_sum": float(K.sum()), "border": border, "clipped_values": int(((post(S) < 0) | (post(S) > 255)).sum())})
    return run


_SZ = lambda d=3: [odd_param(default=d), BORDER_PARAM]


def _mean_k(p):
    k = p["size"]
    return np.full((k, k), 1.0 / (k * k)), p["border"]


_linear_algo("mean_filter", _mean_k, extra_params=_SZ(3), category="spatial_filtering",
             what="The mean filter replaces each pixel by the average of its neighbourhood. Every neighbour has the same weight, so noise is reduced but edges blur too.",
             how=["Slide a k×k window over the image.", "Add up the k² values and divide by k².", "Write the result to the output pixel."],
             equations=[("Mean", r"O(x,y)=\frac{1}{k^{2}}\sum_{j=-r}^{r}\sum_{i=-r}^{r}I(x+i,y+j)")], applications=["Quick noise reduction", "Background estimation"],
             locality="Local: depends on the k×k neighbourhood.", limitation="Blurs edges as much as noise; uniform weights cause blocky artefacts.")


def _box_k(p):
    k = p["size"]
    return np.full((k, k), (1.0 / (k * k)) if p["normalize"] else 1.0), p["border"]


_linear_algo("box_filter", _box_k, extra_params=_SZ(5) + [P.bool("normalize", "Normalize", True, "Divide by k². If off, sums saturate to white.")], category="spatial_filtering",
             what="The box filter sums a rectangular neighbourhood. Normalised, it is the mean filter; un-normalised, values add up and clip at 255.",
             how=["Sum the window.", "Optionally divide by the window area.", "Clip to 0-255."], equations=[("Box", r"O=\sum_{\text{window}}I\;\Big/\;k^{2}\ \text{(if normalised)}")],
             applications=["Integral-image fast blur", "Local energy"], locality="Local: depends on the k×k neighbourhood.")


@algo("median_filter", category="spatial_filtering", params=[odd_param(default=3), BORDER_PARAM], locality="Local: depends on the k×k neighbourhood.",
      what="The median filter replaces each pixel by the middle value of its sorted neighbourhood. Extreme outliers such as salt-and-pepper noise never reach the middle, so they vanish while edges stay sharp.",
      how=["Collect the k² values around the pixel.", "Sort them.", "Take the middle one."], equations=[("Median", r"O(x,y)=\operatorname{median}\{I(x+i,y+j)\}")],
      applications=["Salt-and-pepper noise removal", "Despeckling"], limitation="Can erase thin lines and corners; non-linear, so it has no kernel.",
      inspect=lambda src, p, x, y, out: _median_inspect(src, p, x, y, out))
def median_filter(img, p):
    k = p["size"]
    s = _stack(img)
    o = np.stack([ndimage.median_filter(s[..., c], size=k, mode=_SCIPY[p["border"]]) for c in range(s.shape[-1])], -1)
    out = o[..., 0] if img.ndim == 2 else o
    h, w = img.shape[:2]
    win = np.sort(window(img, w // 2, h // 2, k, p["border"])[..., 0].ravel())
    return Result(out, [plot_stage("sorted", "Sorted neighbourhood of the centre pixel", np.arange(len(win)), [("value", win)], f"The {len(win)} values around ({w // 2}, {h // 2}), sorted. The middle one (index {len(win) // 2}) = {win[len(win) // 2]} is the output.", "line", "rank", "value", [(len(win) // 2, "median")]),
                           image_stage("output", "Median-filtered image", out, "Every pixel replaced by its neighbourhood median.")],
                  {"median_at_centre": int(win[len(win) // 2]), "window_values": len(win)})


def _median_inspect(src, p, x, y, out):
    k = p["size"]
    win = window(src, x, y, k, p["border"])
    names = ["Gray"] if src.ndim == 2 else ["R", "G", "B"]
    lines, tables, ok = [], [], True
    o = _stack(out)
    for c, n in enumerate(names):
        v = win[..., c].ravel()
        srt = np.sort(v)
        med = int(srt[len(srt) // 2])
        ok &= med == int(o[y, x, c])
        if c == 0:
            tables.append({"title": f"Neighbourhood ({n})", "matrix": win[..., 0].astype(int).tolist(), "fmt": "d"})
            tables.append({"title": "Sorted values (row)", "matrix": [srt.astype(int).tolist()], "fmt": "d"})
        lines.append(f"{n}: sorted middle (index {len(srt) // 2}) = {med}   |   actual output {int(o[y, x, c])}   {'✓ equal' if med == int(o[y, x, c]) else '≠ differs'}")
    return {"lines": lines, "tables": tables, "verified": ok}


@algo("bilateral_filter", category="spatial_filtering", locality="Local: depends on the (2r+1)² neighbourhood and on intensity differences within it.",
      params=[P.int("radius", "Radius r", 3, 1, 5, "Neighbourhood radius in pixels."), P.num("sigma_s", "Spatial σ", 2.0, 0.5, 10.0, "How fast weight falls with distance.", 0.5),
              P.num("sigma_r", "Range σ", 25.0, 1.0, 120.0, "How different in intensity a neighbour may be and still count.", 1.0)],
      what="The bilateral filter blurs like a Gaussian but ignores neighbours whose intensity is very different, so it smooths flat areas while keeping edges.",
      how=["Spatial weight: Gaussian of pixel distance.", "Range weight: Gaussian of colour difference to the centre pixel.", "Multiply the weights, normalise, average."],
      equations=[("Weights", r"w=\exp\!\Big(-\frac{\|p-q\|^{2}}{2\sigma_s^{2}}\Big)\exp\!\Big(-\frac{\|I_p-I_q\|^{2}}{2\sigma_r^{2}}\Big)"), ("Output", r"O_p=\frac{\sum_q w\,I_q}{\sum_q w}")],
      applications=["Edge-preserving denoising", "Cartoon/tone-mapping effects"], limitation="Slow for large radii; can create gradient reversal artefacts.",
      inspect=lambda src, p, x, y, out: _bilateral_inspect(src, p, x, y, out))
def bilateral(img, p):
    out = _bilateral(img, p["radius"], p["sigma_s"], p["sigma_r"])
    r = p["radius"]
    ax = np.arange(-r, r + 1)
    sw = np.exp(-(ax[None, :] ** 2 + ax[:, None] ** 2) / (2 * p["sigma_s"] ** 2))
    return Result(out, [matrix_stage("spatial", "Spatial weights (same for every pixel)", sw, "Depends only on distance from the centre.", fmt=".4f"),
                        image_stage("output", "Bilateral-filtered image", out, "Weights combine distance AND intensity similarity per pixel.")],
                  {"radius": r, "sigma_s": p["sigma_s"], "sigma_r": p["sigma_r"]})


def _bilateral(img, r, ss, sr):
    s = _stack(img).astype(np.float64)
    P_ = np.pad(s, ((r, r), (r, r), (0, 0)), mode="reflect")
    h, w = s.shape[:2]
    num, den = np.zeros_like(s), np.zeros((h, w, 1))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            q = P_[r + dy:r + dy + h, r + dx:r + dx + w]
            ws = np.exp(-(dx * dx + dy * dy) / (2 * ss * ss))
            wr = np.exp(-((q - s) ** 2).sum(axis=2, keepdims=True) / (2 * sr * sr))
            num += ws * wr * q
            den += ws * wr
    o = u8(num / den)
    return o[..., 0] if img.ndim == 2 else o


def _bilateral_inspect(src, p, x, y, out):
    r = p["radius"]
    win = window(src, x, y, 2 * r + 1, "reflect101").astype(np.float64)
    ax = np.arange(-r, r + 1)
    sw = np.exp(-(ax[None, :] ** 2 + ax[:, None] ** 2) / (2 * p["sigma_s"] ** 2))
    c = win[r, r]
    rw = np.exp(-((win - c) ** 2).sum(axis=2) / (2 * p["sigma_r"] ** 2))
    cw = sw * rw
    val = (cw[..., None] * win).sum(axis=(0, 1)) / cw.sum()
    o = _stack(out)[y, x]
    ok = bool((u8(val) == o).all())
    names = ["Gray"] if src.ndim == 2 else ["R", "G", "B"]
    return {"tables": [{"title": f"Neighbourhood ({names[0]})", "matrix": win[..., 0].astype(int).tolist(), "fmt": "d"},
                       {"title": "Spatial weights", "matrix": sw.tolist(), "fmt": ".3f", "colorize": True},
                       {"title": "Range weights (similarity to centre)", "matrix": rw.tolist(), "fmt": ".3f", "colorize": True},
                       {"title": "Combined weights", "matrix": cw.tolist(), "fmt": ".3f", "colorize": True}],
            "lines": [f"Σw = {cw.sum():.4f}", f"weighted mean = {np.round(val, 4).tolist()} → {u8(val).tolist()}   |   actual output {o.tolist()}   {'✓ equal' if ok else '≠ differs'}"], "verified": ok}


def _lap_k(p):
    K = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float) if p["connectivity"] == "4" else np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], float)
    return K, p["border"]


_linear_algo("laplacian_filter", _lap_k, post=np.abs, post_text="|S|, round, clip",
             extra_params=[P.sel("connectivity", "Neighbourhood", "4", [("4", "4-neighbour"), ("8", "8-neighbour")], "Which neighbours are used."), BORDER_PARAM], requires="gray", category="spatial_filtering",
             what="The Laplacian measures how different a pixel is from the average of its neighbours - the second derivative of intensity. It is zero in flat areas and large at edges and fine detail.",
             how=["Weights: +1 on neighbours, negative sum at the centre.", "Weighted sum = 'neighbours minus centre'.", "Take the absolute value to display."],
             equations=[("Laplacian", r"\nabla^{2}I=\frac{\partial^{2}I}{\partial x^{2}}+\frac{\partial^{2}I}{\partial y^{2}}"), ("Discrete (4-nbr)", r"\nabla^{2}I\approx I_{x+1}+I_{x-1}+I_{y+1}+I_{y-1}-4I")],
             applications=["Edge/detail detection", "Sharpening (subtract it)"], locality="Local: 3×3 neighbourhood.", limitation="Very sensitive to noise.", compare=False)


def _sharp_k(p):
    s = p["strength"]
    K = np.array([[0, -s, 0], [-s, 1 + 4 * s, -s], [0, -s, 0]], float)
    return K, p["border"]


_linear_algo("sharpening_filter", _sharp_k, extra_params=[P.num("strength", "Strength", 1.0, 0.0, 3.0, "How strongly detail is boosted.", 0.1), BORDER_PARAM], category="spatial_filtering",
             what="A sharpening kernel boosts the centre pixel and subtracts its neighbours, so differences from the local average are exaggerated.",
             how=["Centre weight 1+4s, neighbours −s.", "Weights still sum to 1: flat areas stay unchanged.", "Edges gain contrast."],
             equations=[("Kernel", r"K=\delta-s\,\nabla^{2}\;\Rightarrow\;\begin{bmatrix}0&-s&0\\-s&1+4s&-s\\0&-s&0\end{bmatrix}")], applications=["Recovering crispness", "Print preparation"],
             locality="Local: 3×3 neighbourhood.", limitation="Amplifies noise and can create halos.")


def _usm_k(p):
    r = int(np.ceil(3 * p["sigma"]))
    G = make_kernel(2 * r + 1, p["sigma"], p["sigma"])["K"]
    D = np.zeros_like(G)
    D[r, r] = 1.0
    return (1 + p["amount"]) * D - p["amount"] * G, p["border"]


_linear_algo("unsharp_masking", _usm_k, extra_params=[P.num("sigma", "Blur σ", 1.5, 0.3, 5.0, "Width of the blur that is subtracted.", 0.1),
                                                      P.num("amount", "Amount", 1.0, 0.0, 4.0, "Strength of the added detail.", 0.1), BORDER_PARAM], category="spatial_filtering",
             what="Unsharp masking subtracts a blurred copy from the image to isolate detail, then adds that detail back, scaled.",
             how=["Blur the image with a Gaussian.", "detail = original − blurred.", "output = original + amount × detail."],
             equations=[("USM", r"O=I+a\,(I-G_\sigma*I)"), ("As one kernel", r"K=(1+a)\,\delta-a\,G_\sigma")], applications=["Photographic sharpening", "Microscopy"],
             locality="Local: radius ≈ 3σ.", limitation="Halos around strong edges when amount is high.")


def _hp_k(p):
    r = int(np.ceil(3 * p["sigma"]))
    G = make_kernel(2 * r + 1, p["sigma"], p["sigma"])["K"]
    D = np.zeros_like(G)
    D[r, r] = 1.0
    return D - G, p["border"]


_linear_algo("high_pass_filtering", _hp_k, post=lambda s: s + 128, post_text="S + 128, round, clip",
             extra_params=[P.num("sigma", "Cut-off σ", 2.0, 0.3, 8.0, "Larger σ keeps more mid-frequency detail.", 0.1), BORDER_PARAM], category="spatial_filtering",
             what="A high-pass filter removes smooth variation and keeps rapid changes (edges, texture). Here it is the image minus its Gaussian blur, shifted to mid-gray so negatives are visible.",
             how=["Blur the image.", "Subtract the blur from the original.", "Add 128 so zero change is mid-gray."], equations=[("High-pass", r"O=I-G_\sigma*I+128")],
             applications=["Detail extraction", "Preprocessing for sharpening"], locality="Local: radius ≈ 3σ.", compare=False)


def _tri(k):
    t = 1 - np.abs(np.linspace(-1, 1, k + 2)[1:-1])
    K = np.outer(t, t)
    return K / K.sum()


def _lp_k(p):
    k = p["size"]
    K = {"box": np.full((k, k), 1 / (k * k)), "gaussian": make_kernel(k, k / 6, k / 6)["K"], "triangle": _tri(k)}[p["type"]]
    return K, p["border"]


_linear_algo("low_pass_filtering", _lp_k, extra_params=[odd_param(default=7), P.sel("type", "Kernel shape", "gaussian", [("box", "Box"), ("gaussian", "Gaussian (σ = k/6)"), ("triangle", "Triangle")], "Weight profile."), BORDER_PARAM],
             category="spatial_filtering", what="A low-pass filter keeps slow intensity changes and suppresses fast ones. The kernel shape decides how smooth the cut-off is.",
             how=["Choose a weight profile.", "Normalise so weights sum to 1.", "Slide over the image."], equations=[("Low-pass", r"O=K*I,\quad\sum K=1")], applications=["Smoothing", "Anti-aliasing"],
             locality="Local: k×k neighbourhood.")

_EMB = {"n": [[0, 1, 0], [0, 0, 0], [0, -1, 0]], "ne": [[0, 0, 1], [0, 0, 0], [-1, 0, 0]], "e": [[0, 0, 0], [-1, 0, 1], [0, 0, 0]], "se": [[-1, 0, 0], [0, 0, 0], [0, 0, 1]],
        "s": [[0, -1, 0], [0, 0, 0], [0, 1, 0]], "sw": [[0, 0, -1], [0, 0, 0], [1, 0, 0]], "w": [[0, 0, 0], [1, 0, -1], [0, 0, 0]], "nw": [[1, 0, 0], [0, 0, 0], [0, 0, -1]]}


def _emb_k(p):
    return np.array(_EMB[p["direction"]], float) * p["strength"], p["border"]


_linear_algo("emboss_filter", _emb_k, post=lambda s: s + 128, post_text="S + 128, round, clip", requires="gray",
             extra_params=[P.sel("direction", "Light direction", "nw", [(k, k.upper()) for k in _EMB], "Direction of the relief shading."), P.num("strength", "Strength", 1.0, 0.25, 4.0, "Multiplies the kernel.", 0.25), BORDER_PARAM],
             category="spatial_filtering", what="Emboss computes a directional difference between opposite neighbours and adds mid-gray, so edges look raised or sunken as if lit from one side.",
             how=["Subtract the neighbour on one side from the opposite side.", "Add 128 so flat regions become mid-gray.", "Edges facing the light brighten, others darken."],
             equations=[("Emboss", r"O=\sum K\,I+128,\ \ \sum K=0")], applications=["Stylised effects", "Surface relief visualisation"], locality="Local: 3×3 neighbourhood.", compare=False)

_PRESET = {"identity": [[0, 0, 0], [0, 1, 0], [0, 0, 0]], "blur": [[1, 1, 1], [1, 1, 1], [1, 1, 1]], "sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], "edge": [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
           "sobel_x": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], "emboss": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]}


def _cust_k(p):
    K = np.array([[p[f"k{i * 3 + j}"] for j in range(3)] for i in range(3)], float) if p["preset"] == "custom" else np.array(_PRESET[p["preset"]], float)
    if p["normalize"] and abs(K.sum()) > 1e-9:
        K = K / K.sum()
    return K, p["border"]


_linear_algo("custom_convolution_kernel", _cust_k, post=lambda s: s, post_text="round, clip",
             extra_params=[P.sel("preset", "Preset", "sharpen", [(k, k.replace("_", " ").title()) for k in _PRESET] + [("custom", "Custom (use the 9 weights)")], "Choose a preset or 'custom'."),
                           *[P.num(f"k{i}", f"Weight [{i // 3},{i % 3}]", 1.0 if i == 4 else 0.0, -10, 10, "Used when preset = custom.", 0.1) for i in range(9)],
                           P.bool("normalize", "Divide by Σ weights", False, "Normalise if the weights do not sum to 0."), BORDER_PARAM],
             category="spatial_filtering", what="Any small grid of weights defines a linear filter. Try presets, then edit the nine numbers yourself and see the exact arithmetic for any pixel.",
             how=["Define a 3×3 kernel.", "Multiply each neighbour by its weight and add.", "Round and clip."], equations=[("Correlation", r"O(x,y)=\sum_{i,j=-1}^{1}K(i,j)\,I(x+i,y+j)")],
             applications=["Prototyping filters", "Learning how convolution works"], locality="Local: 3×3 neighbourhood.", limitation="Computes correlation (kernel not flipped); identical to convolution for symmetric kernels.", compare=True)
