"""Category E - mathematical morphology (own scipy implementations, cross-checked against OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from ..core.generic import P, Result, _stack, algo, image_stage, matrix_stage, rgb_u8, u8

SE_PARAMS = [P.sel("shape", "Structuring element", "rect", [("rect", "Rectangle"), ("ellipse", "Ellipse"), ("cross", "Cross")], "Shape of the probing neighbourhood."),
             P.int("size", "Element size", 5, 3, 31, "Width/height (odd).", step=2, odd=True), P.int("iters", "Iterations", 1, 1, 10, "How many times the operation is repeated.")]
_SHAPES = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}


def se(p) -> np.ndarray:
    return cv2.getStructuringElement(_SHAPES[p["shape"]], (p["size"], p["size"])).astype(bool)


def _chan(img, f):
    s = _stack(img)
    o = np.stack([f(s[..., c]) for c in range(s.shape[-1])], axis=-1)
    return o[..., 0] if img.ndim == 2 else o


def erode(img, S, it=1):
    for _ in range(it):  # outside the image never limits the minimum: pad with the neutral value 255
        img = _chan(img, lambda c: ndimage.grey_erosion(c, footprint=S, mode="constant", cval=255))
    return img


def dilate(img, S, it=1):
    S = S[::-1, ::-1]  # dilation uses the reflected element (matters only for asymmetric ones)
    for _ in range(it):
        img = _chan(img, lambda c: ndimage.grey_dilation(c, footprint=S, mode="constant", cval=0))
    return img


def _inspector(op):
    def inspect(src, p, x, y, out):
        if p.get("iters", 1) != 1:
            return {"lines": [f"Inspector shows one iteration; the output used {p['iters']} iterations, so exact equality is not checked."], "verified": None}
        S = se(p); k = S.shape[0]; r = k // 2
        neutral = 255 if op == "min" else 0
        s = _stack(src).astype(int)
        pad = np.pad(s, ((r, r), (r, r), (0, 0)), constant_values=neutral)
        win = pad[y:y + k, x:x + k, :]
        names = ["Gray"] if src.ndim == 2 else ["R", "G", "B"]
        lines, ok, tables = [], True, [{"title": f"Structuring element ({k}×{k})", "matrix": S.astype(int).tolist(), "fmt": "d"}]
        for c, n in enumerate(names):
            vals = win[..., c][S]
            v = int(vals.min() if op == "min" else vals.max())
            real = int(_stack(out)[y, x, c])
            ok &= v == real
            if c == 0:
                tables.insert(0, {"title": "Neighbourhood (channel 1; neutral value outside the image)", "matrix": win[..., 0].tolist(), "fmt": "d"})
            lines.append(f"{n}: {op}( {len(vals)} values under the element ) = {v}   |   actual output {real}   {'✓ equal' if v == real else '≠ differs'}")
        return {"lines": lines, "tables": tables, "verified": ok}
    return inspect


def _kernel_stage(S):
    return matrix_stage("se", "Structuring element", S.astype(int), "1 = pixel is part of the probe; 0 = ignored.", None, "d")


def _ref(img, op, p):
    return cv2.morphologyEx(img, op, cv2.getStructuringElement(_SHAPES[p["shape"]], (p["size"], p["size"])), iterations=p["iters"])


COMMON = dict(category="morphology", compare=True, locality="Local: depends on the pixels under the structuring element.")


@algo("erosion", params=SE_PARAMS, inspect=_inspector("min"), what="Erosion shrinks bright regions: each pixel becomes the minimum under the structuring element. Small bright specks vanish.",
      how=["Place the element on every pixel.", "Take the minimum of the values it covers.", "Repeat for the chosen iterations."], equations=[("Grayscale erosion", r"(I\ominus S)(x,y)=\min_{(i,j)\in S} I(x+i,\,y+j)")],
      applications=["Remove noise specks", "Separate touching objects"], **COMMON)
def erosion(img, p):
    S = se(p); out = erode(img, S, p["iters"])
    return Result(out, [_kernel_stage(S), image_stage("result", "Eroded image", out, "Bright areas shrink.")],
                  {"max_abs_diff_vs_opencv": int(np.abs(out.astype(int) - _ref(img, cv2.MORPH_ERODE, p).astype(int)).max())})


@algo("dilation", params=SE_PARAMS, inspect=_inspector("max"), what="Dilation grows bright regions: each pixel becomes the maximum under the structuring element. Small dark holes fill in.",
      how=["Place the element on every pixel.", "Take the maximum of the values it covers.", "Repeat for the chosen iterations."], equations=[("Grayscale dilation", r"(I\oplus S)(x,y)=\max_{(i,j)\in S} I(x-i,\,y-j)")],
      applications=["Fill small gaps", "Connect broken strokes"], **COMMON)
def dilation(img, p):
    S = se(p); out = dilate(img, S, p["iters"])
    return Result(out, [_kernel_stage(S), image_stage("result", "Dilated image", out, "Bright areas grow.")],
                  {"max_abs_diff_vs_opencv": int(np.abs(out.astype(int) - _ref(img, cv2.MORPH_DILATE, p).astype(int)).max())})


@algo("opening", params=SE_PARAMS, what="Opening = erosion then dilation. It removes small bright objects while keeping the size of larger ones.",
      how=["Erode (removes small bright details).", "Dilate (restores the surviving shapes)."], equations=[("Opening", r"I\circ S=(I\ominus S)\oplus S")], applications=["Noise removal", "Separating shapes"], **COMMON)
def opening(img, p):
    S = se(p); e = erode(img, S, p["iters"]); out = dilate(e, S, p["iters"])
    return Result(out, [_kernel_stage(S), image_stage("erode", "1. Erosion", e, "Small bright details disappear."), image_stage("result", "2. Dilation = opening", out, "Surviving shapes regain their size.")],
                  {"max_abs_diff_vs_opencv": int(np.abs(out.astype(int) - _ref(img, cv2.MORPH_OPEN, p).astype(int)).max())})


@algo("closing", params=SE_PARAMS, what="Closing = dilation then erosion. It fills small dark holes and gaps while keeping overall size.",
      how=["Dilate (fills small dark details).", "Erode (restores the outer size)."], equations=[("Closing", r"I\bullet S=(I\oplus S)\ominus S")], applications=["Fill holes", "Join broken edges"], **COMMON)
def closing(img, p):
    S = se(p); d = dilate(img, S, p["iters"]); out = erode(d, S, p["iters"])
    return Result(out, [_kernel_stage(S), image_stage("dilate", "1. Dilation", d, "Small dark details fill in."), image_stage("result", "2. Erosion = closing", out, "Outer size is restored.")],
                  {"max_abs_diff_vs_opencv": int(np.abs(out.astype(int) - _ref(img, cv2.MORPH_CLOSE, p).astype(int)).max())})


@algo("morphological_gradient", params=SE_PARAMS, what="The morphological gradient is dilation minus erosion. It is large where intensity changes - an outline of objects.",
      how=["Dilate the image.", "Erode the image.", "Subtract: D − E."], equations=[("Gradient", r"\nabla_m I=(I\oplus S)-(I\ominus S)")], applications=["Object outlines", "Edge thickness control"], **COMMON)
def mgrad(img, p):
    S = se(p); d, e = dilate(img, S, p["iters"]), erode(img, S, p["iters"]); out = (d.astype(int) - e.astype(int)).astype(np.uint8)
    return Result(out, [image_stage("d", "Dilation", d, "Upper envelope."), image_stage("e", "Erosion", e, "Lower envelope."), image_stage("result", "Dilation − erosion", out, "Bright where the envelopes differ.")],
                  {"max_abs_diff_vs_opencv": int(np.abs(out.astype(int) - _ref(img, cv2.MORPH_GRADIENT, p).astype(int)).max())})


@algo("top_hat", params=SE_PARAMS, what="Top-hat is the image minus its opening. It keeps bright details smaller than the structuring element and removes the background.",
      how=["Open the image (removes small bright detail).", "Subtract the opening from the original."], equations=[("Top-hat", r"T(I)=I-(I\circ S)")], applications=["Uneven background removal", "Small bright feature extraction"], **COMMON)
def tophat(img, p):
    S = se(p); o = dilate(erode(img, S, p["iters"]), S, p["iters"]); out = (img.astype(int) - o.astype(int)).astype(np.uint8)
    return Result(out, [image_stage("open", "Opening (background estimate)", o, "Bright details smaller than the element are gone."), image_stage("result", "Image − opening", out, "Only the small bright details remain.")],
                  {"max_abs_diff_vs_opencv": int(np.abs(out.astype(int) - _ref(img, cv2.MORPH_TOPHAT, p).astype(int)).max())})


@algo("black_hat", params=SE_PARAMS, what="Black-hat is closing minus the image. It keeps dark details smaller than the structuring element.",
      how=["Close the image (fills small dark detail).", "Subtract the original from the closing."], equations=[("Black-hat", r"B(I)=(I\bullet S)-I")], applications=["Dark spots, cracks, text on bright background"], **COMMON)
def blackhat(img, p):
    S = se(p); c = erode(dilate(img, S, p["iters"]), S, p["iters"]); out = (c.astype(int) - img.astype(int)).astype(np.uint8)
    return Result(out, [image_stage("close", "Closing (background estimate)", c, "Small dark details are filled."), image_stage("result", "Closing − image", out, "Only the small dark details remain.")],
                  {"max_abs_diff_vs_opencv": int(np.abs(out.astype(int) - _ref(img, cv2.MORPH_BLACKHAT, p).astype(int)).max())})


_PATTERNS = {
    "isolated": ("Isolated white pixel", [[-1, -1, -1], [-1, 1, -1], [-1, -1, -1]]),
    "corner_tl": ("Top-left corner", [[-1, -1, -1], [-1, 1, 1], [-1, 1, 0]]),
    "end_h": ("Horizontal line end (right)", [[0, -1, 0], [1, 1, -1], [0, -1, 0]]),
    "hole": ("Single-pixel hole", [[1, 1, 1], [1, -1, 1], [1, 1, 1]]),
}


@algo("hit_or_miss", requires="binary", compare=False, category="morphology", locality="Local: tests an exact pixel pattern around each pixel.",
      params=[P.sel("pattern", "Pattern to find", "isolated", [(k, v[0]) for k, v in _PATTERNS.items()], "1 must be foreground, -1 must be background, 0 = don't care.")],
      what="Hit-or-miss finds an exact arrangement of foreground and background pixels. It is erosion of the image by the 'hit' part AND erosion of the complement by the 'miss' part.",
      how=["Split the pattern into 'must be white' and 'must be black' pixels.", "Erode the image with the first, the inverse image with the second.", "Keep pixels where both succeed."],
      equations=[("Hit-or-miss", r"I\circledast B=(I\ominus B_1)\cap(I^{c}\ominus B_2)")], applications=["Corner/endpoint detection", "Pattern spotting in binary shapes"],
      limitation="Binary operation: colour images are converted to gray and Otsu-thresholded first (a notice says so).")
def hitmiss(img, p):
    k = np.array(_PATTERNS[p["pattern"]][1]); b = img > 127
    # border_value=1: pixels outside the image never veto a match (OpenCV's neutral-border convention)
    e = lambda m, S: ndimage.binary_erosion(m, structure=S, border_value=1) if S.any() else np.ones_like(m)
    hit = e(b, k == 1) & e(~b, k == -1)
    ref = cv2.morphologyEx(img, cv2.MORPH_HITMISS, k.astype(np.int8)) > 0
    out = (hit * 255).astype(np.uint8)
    ov = rgb_u8(img).copy(); ov[ndimage.binary_dilation(hit, np.ones((5, 5)))] = (201, 107, 66)
    return Result(out, [matrix_stage("pattern", "Pattern (1 hit, -1 miss, 0 ignore)", k, "A pixel matches when the 3×3 neighbourhood agrees on every non-zero cell.", None, "d"),
                        image_stage("matches", "Matches (white)", out, f"{int(hit.sum())} matching pixel(s)."), image_stage("overlay", "Matches highlighted", ov, "Orange blobs mark matches (enlarged for visibility).")],
                  {"matches": int(hit.sum()), "pixels_differing_from_opencv": int((hit != ref).sum())})
