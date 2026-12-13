"""Category A - image fundamentals. Every stage is a real array/number computed from the input."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.generic import (P, Result, algo, colormap, gray_u8, image_stage, luma, matrix_stage, norm_u8, note_stage,
                            plot_stage, rgb_u8, table_stage, u8)

# --------------------------------------------------------------------------- helpers


def _tint(ch: np.ndarray, c: int) -> np.ndarray:
    z = np.zeros(ch.shape + (3,), np.uint8)
    z[..., c] = ch
    return z


def _box(img, x0, y0, s, color=(201, 107, 66)):
    o = rgb_u8(img).copy()
    cv2.rectangle(o, (x0, y0), (x0 + s - 1, y0 + s - 1), color, max(1, min(o.shape[:2]) // 200))
    return o


def _clamp_region(img, p, s):
    h, w = img.shape[:2]
    return max(0, min(p["x"], w - s)), max(0, min(p["y"], h - s))


# ---------------------------------------------------------------------------- A.1-A.3


@algo("pixel_representation", category="fundamentals", compare=False, locality="Shows raw values; nothing is transformed.",
      params=[P.int("x", "Region x", 0, 0, 4000, "Left column of the region (clamped to the image)."),
              P.int("y", "Region y", 0, 0, 4000, "Top row of the region (clamped to the image)."),
              P.int("size", "Region size", 8, 2, 12, "Side of the square region, in pixels.")],
      what="An image is an array of numbers. Each pixel stores one value (gray) or three (red, green, blue), each from 0 to 255.",
      how=["Choose a small region.", "The platform reads the actual stored values of that region.", "The matrices show exactly what the computer holds."],
      equations=[("A pixel", r"I(x,y)\in\{0,1,\dots,255\}"), ("RGB pixel", r"I(x,y)=\big(R,G,B\big)")],
      applications=["Debugging image pipelines", "Understanding every other algorithm"])
def pixel_representation(img, p):
    s = p["size"]
    x0, y0 = _clamp_region(img, p, s)
    reg = img[y0:y0 + s, x0:x0 + s]
    st = [image_stage("crop", "The region, enlarged", cv2.resize(rgb_u8(reg), None, fx=24, fy=24, interpolation=cv2.INTER_NEAREST),
                      f"Pixels ({x0}, {y0}) to ({x0 + s - 1}, {y0 + s - 1}) shown with nearest-neighbour enlargement so every pixel is a visible square.")]
    names = ["Gray"] if img.ndim == 2 else ["R", "G", "B"]
    for c, n in enumerate(names):
        m = reg if img.ndim == 2 else reg[..., c]
        st.append(matrix_stage(f"values_{n.lower()}", f"Stored values - {n}", m, f"The {s}×{s} array of {n} values (row = y, column = x).", fmt="d"))
    st.append(note_stage("memory", "How it is stored", f"The full image is a uint8 array of shape {img.shape}: {img.size:,} numbers, one byte each ({img.size / 1024:.1f} KB uncompressed)."))
    return Result(_box(img, x0, y0, s), st, {"region_x": x0, "region_y": y0, "array_shape": str(img.shape), "bytes": int(img.size)})


@algo("image_coordinates", category="fundamentals", compare=False, locality="Shows the coordinate system; nothing is transformed.",
      params=[P.int("step", "Grid spacing (px)", 64, 8, 512, "Distance between labelled grid lines.")],
      what="Pixels are addressed by (x, y): x counts columns from the left, y counts rows from the top. In code the order flips: array[y, x].",
      how=["The origin (0, 0) is the top-left pixel.", "x grows to the right, y grows downward.", "Array indexing is array[row, column] = array[y, x]."],
      equations=[("Mapping", r"(x,y)\;\longmapsto\;\mathrm{array}[\,y,\,x\,]")],
      applications=["Cropping and region selection", "Geometric transforms", "Reading OpenCV/NumPy code"])
def image_coordinates(img, p):
    o = rgb_u8(img).copy()
    h, w = o.shape[:2]
    st_ = p["step"]
    fs = max(0.35, min(w, h) / 900)
    for x in range(0, w, st_):
        cv2.line(o, (x, 0), (x, h - 1), (201, 107, 66), 1)
        cv2.putText(o, f"x={x}", (x + 2, 12 + int(fs * 6)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
        cv2.putText(o, f"x={x}", (x + 2, 12 + int(fs * 6)), cv2.FONT_HERSHEY_SIMPLEX, fs, (40, 40, 40), 1)
    for y in range(st_, h, st_):
        cv2.line(o, (0, y), (w - 1, y), (201, 107, 66), 1)
        cv2.putText(o, f"y={y}", (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
        cv2.putText(o, f"y={y}", (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (40, 40, 40), 1)
    pts = [("top-left", 0, 0), ("top-right", w - 1, 0), ("centre", w // 2, h // 2), ("bottom-left", 0, h - 1), ("bottom-right", w - 1, h - 1)]
    rows = [[n, x, y, f"array[{y}, {x}]", str(img[y, x].tolist() if img.ndim == 3 else int(img[y, x]))] for n, x, y in pts]
    return Result(o, [table_stage("indexing", "Coordinates and array indices", ["point", "x", "y", "index", "value"], rows,
                                  "Real values at five landmark pixels. Note array[y, x]: the row index comes first."),
                      image_stage("grid", "Coordinate grid", o, "The input with labelled grid lines every {} pixels.".format(st_))],
                  {"width": w, "height": h, "pixels": w * h})


@algo("image_resolution", category="fundamentals", compare=False, locality="Each low-resolution pixel summarises a block of input pixels.",
      params=[P.int("factor", "Reduction factor", 4, 1, 32, "Divide width and height by this number.")],
      what="Resolution is the number of pixels. Fewer pixels means less detail can be represented, so the picture looks blocky.",
      how=["Average each factor×factor block into one pixel (area resampling).", "Show the small image at its true size.", "Enlarge by nearest-neighbour so you can see the blocks at the original size."],
      equations=[("Pixel count", r"N=W\times H"), ("Block average", r"I'(i,j)=\frac{1}{f^{2}}\sum_{u,v=0}^{f-1} I(fi+u,\,fj+v)")],
      applications=["Thumbnails", "Choosing sensor/print resolution", "Speeding up processing"])
def image_resolution(img, p):
    f = p["factor"]
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return Result(up, [image_stage("small", "Low-resolution image (true size)", small, f"{small.shape[1]}×{small.shape[0]} pixels = {small.shape[1] * small.shape[0]:,}."),
                       image_stage("enlarged", "Enlarged for comparison", up, "Same pixels shown at the original size with nearest-neighbour enlargement.")],
                  {"original_pixels": w * h, "low_res_pixels": small.shape[0] * small.shape[1], "reduction": f"{(w * h) / (small.shape[0] * small.shape[1]):.1f}×"})


# ---------------------------------------------------------------------------- A.4-A.8


@algo("rgb_and_bgr_color_models", category="fundamentals", requires="color", compare=False, locality="Per-pixel channel reordering.",
      what="A colour image stores three channels. Libraries disagree about their order: Pillow and web use RGB, OpenCV historically uses BGR. Mixing them swaps red and blue.",
      how=["Split the image into its three channels.", "Show each channel's contribution as a coloured layer.", "Swap channel 0 and 2 to see what a mix-up looks like."],
      equations=[("RGB", r"I(x,y)=(R,G,B)"), ("BGR order", r"I_{\mathrm{BGR}}=(B,G,R)")], applications=["Fixing swapped-colour bugs", "Interoperating OpenCV, Pillow, Matplotlib"])
def rgb_bgr(img, p):
    swapped = img[..., ::-1].copy()
    st = [image_stage(n.lower(), f"{n} channel as colour", _tint(img[..., c], c), f"Only the {n} values kept; the other two channels set to 0.") for c, n in enumerate("RGB")]
    st.append(image_stage("swapped", "Interpreted in the wrong order (BGR)", swapped, "The same bytes read as B,G,R: red and blue trade places."))
    return Result(swapped, st, {"mean_R": float(img[..., 0].mean()), "mean_G": float(img[..., 1].mean()), "mean_B": float(img[..., 2].mean())})


_GRAY = {"rec601": (0.299, 0.587, 0.114, "ITU-R BT.601 luma (OpenCV, Pillow)"), "rec709": (0.2126, 0.7152, 0.0722, "ITU-R BT.709 luma (HDTV)"),
         "average": (1 / 3, 1 / 3, 1 / 3, "plain average")}


@algo("grayscale_conversion", category="fundamentals", requires="color", compare=False, locality="Per-pixel: each output depends only on its own R, G, B.",
      params=[P.sel("method", "Method", "rec601", [("rec601", "Luma Rec.601"), ("rec709", "Luma Rec.709"), ("average", "Average"), ("lightness", "Lightness (max+min)/2"),
                                                   ("red", "Red channel only"), ("green", "Green channel only"), ("blue", "Blue channel only")], "How the three channels are combined.")],
      what="Grayscale conversion collapses colour to one brightness value per pixel. Because the eye is most sensitive to green, good methods weight green most.",
      how=["Pick weights for R, G, B.", "Multiply each channel by its weight.", "Add, round and clip to 0-255."],
      equations=[("Luma", r"Y=w_R R+w_G G+w_B B"), ("Rec.601", r"Y=0.299R+0.587G+0.114B")],
      applications=["Preprocessing for edges, features, thresholding", "Saving bandwidth"])
def grayscale_conversion(img, p):
    m = p["method"]
    a = img.astype(np.float64)
    if m in _GRAY:
        wr, wg, wb, desc = _GRAY[m]
        y = wr * a[..., 0] + wg * a[..., 1] + wb * a[..., 2]
        parts = [(n, w_ * a[..., c]) for c, (n, w_) in enumerate(zip("RGB", (wr, wg, wb)))]
    elif m == "lightness":
        y = (a.max(axis=2) + a.min(axis=2)) / 2
        desc, wr, wg, wb, parts = "(max + min) / 2", 0, 0, 0, []
    else:
        c = "rgb".index(m[0])
        y, desc, wr, wg, wb, parts = a[..., c], f"{m} channel only", 0, 0, 0, []
    out = u8(y)
    st = [image_stage(f"contrib_{n.lower()}", f"Contribution of {n}", u8(v), f"{n} × its weight - the part of the gray value that comes from {n}.") for n, v in parts]
    st.append(table_stage("weights", "Weights used", ["method", "wR", "wG", "wB"], [[desc, wr, wg, wb]], "Weights sum to 1 for luma methods, so a neutral gray keeps its value.") if parts else note_stage("rule", "Rule", desc))
    return Result(out, st, {"method": desc, "mean_gray": float(out.mean())})


@algo("hsv_and_hsl", category="fundamentals", requires="color", compare=False, locality="Per-pixel colour-space transform.",
      params=[P.sel("space", "Colour space", "hsv", [("hsv", "HSV"), ("hls", "HSL (HLS)")], "Which cylindrical model."),
              P.int("hue_shift", "Hue shift (°)", 0, -180, 180, "Rotate hue around the colour wheel."),
              P.num("sat_scale", "Saturation scale", 1.0, 0.0, 3.0, "Multiply saturation (clipped).", 0.05)],
      what="HSV and HSL describe colour as hue (which colour), saturation (how vivid) and value/lightness (how bright). Editing them is more intuitive than editing RGB.",
      how=["Convert RGB to the chosen space.", "Rotate hue / scale saturation.", "Convert back to RGB."],
      equations=[("Value", r"V=\max(R,G,B)"), ("Saturation (HSV)", r"S=\frac{V-\min(R,G,B)}{V}")], applications=["Colour grading", "Colour-based segmentation"])
def hsv_hsl(img, p):
    code, back = (cv2.COLOR_RGB2HSV, cv2.COLOR_HSV2RGB) if p["space"] == "hsv" else (cv2.COLOR_RGB2HLS, cv2.COLOR_HLS2RGB)
    t = cv2.cvtColor(img, code)
    h = t[..., 0]
    hsv = p["space"] == "hsv"
    sat_i, third_i = (1, 2) if hsv else (2, 1)          # channel order: HSV = H,S,V   HLS = H,L,S
    hue_img = cv2.cvtColor(np.stack([h, np.full_like(h, 255), np.full_like(h, 255)], 2), cv2.COLOR_HSV2RGB)
    m = t.copy()
    m[..., 0] = ((h.astype(int) + int(round(p["hue_shift"] / 2))) % 180).astype(np.uint8)   # 8-bit hue = degrees / 2
    m[..., sat_i] = np.clip(np.rint(m[..., sat_i].astype(float) * p["sat_scale"]), 0, 255).astype(np.uint8)
    out = cv2.cvtColor(m, back)
    third_name = "Value" if hsv else "Lightness"
    st = [image_stage("hue", "Hue (as colour wheel)", hue_img, "Hue angle drawn at full saturation and value (8-bit hue = degrees / 2)."),
          image_stage("sat", "Saturation", t[..., sat_i], "Vividness: black = gray, white = pure colour."),
          image_stage("third", third_name, t[..., third_i], f"{third_name} channel.")]
    return Result(out, st, {"mean_hue_deg": float(h.mean() * 2), "mean_saturation": float(t[..., sat_i].mean())})


@algo("cmyk_basics", category="fundamentals", requires="color", compare=True, locality="Per-pixel.",
      what="Print uses subtractive ink: cyan, magenta, yellow and black. This is the naive RGB-to-CMYK formula (real printing uses ICC colour profiles).",
      how=["K = 1 − max(R,G,B).", "C, M, Y = (1 − channel − K) / (1 − K).", "Rebuild RGB with R = 255(1−C)(1−K) to check the round trip."],
      equations=[("Black", r"K=1-\max(R',G',B')"), ("Cyan", r"C=\frac{1-R'-K}{1-K}"), ("Rebuild", r"R=255(1-C)(1-K)")],
      applications=["Print preparation", "Understanding subtractive colour"],
      limitation="Naive formula only: no colour management, so it is not what a printer driver would produce.")
def cmyk(img, p):
    a = img.astype(np.float64) / 255.0
    K = 1 - a.max(axis=2)
    d = np.where(1 - K < 1e-12, 1.0, 1 - K)
    C, M, Y = [np.where(1 - K < 1e-12, 0.0, (1 - a[..., i] - K) / d) for i in range(3)]
    rec = u8(255 * np.stack([(1 - C) * (1 - K), (1 - M) * (1 - K), (1 - Y) * (1 - K)], 2))
    ink = lambda v: u8(255 * (1 - v))  # dark = lots of ink
    st = [image_stage(n.lower(), f"{n} ink", ink(v), f"{n} coverage 0-1 drawn as ink: darker = more {n}.") for n, v in zip("CMYK", (C, M, Y, K))]
    return Result(rec, st, {"max_round_trip_error": int(np.abs(rec.astype(int) - img.astype(int)).max()), "mean_K": float(K.mean())})


@algo("binary_images", category="fundamentals", requires="gray", compare=False, locality="Per-pixel comparison with a threshold.",
      params=[P.int("threshold", "Threshold T", 128, 0, 255, "Pixels above T become white."), P.bool("invert", "Invert", False, "Swap white and black.")],
      what="A binary image has only two values - foreground and background. It is the simplest mask and the input to many shape algorithms.",
      how=["Compare every pixel with T.", "Above T → 255, otherwise 0.", "Optionally invert."], equations=[("Rule", r"B(x,y)=\begin{cases}255&I(x,y)>T\\0&\text{otherwise}\end{cases}")],
      applications=["Masks", "Document scanning", "Morphology and contours"])
def binary_images(img, p):
    m = img > p["threshold"]
    m = ~m if p["invert"] else m
    out = (m * 255).astype(np.uint8)
    hist = np.bincount(img.ravel(), minlength=256)
    return Result(out, [plot_stage("hist", "Histogram with threshold", np.arange(256), [("pixels", hist)], "Pixels to the right of the line become white.", "bar", "intensity", "count", [(p["threshold"], f"T = {p['threshold']}")]),
                        image_stage("mask", "Binary mask", out, "255 = foreground, 0 = background.")],
                  {"foreground_fraction": float(m.mean()), "threshold": p["threshold"]})


@algo("bit_depth", category="fundamentals", compare=True, locality="Per-pixel.",
      params=[P.int("bits", "Bits per channel", 3, 1, 8, "Number of bits kept; 2^bits levels."), P.int("plane", "Bit plane to display", 7, 0, 7, "0 = least significant, 7 = most significant.")],
      what="Bit depth is the number of bits per channel, setting how many brightness levels exist (2^b). Too few levels cause visible banding (false contours).",
      how=["Keep only the top b bits of every value.", "Spread the remaining levels over 0-255.", "A bit plane shows which pixels have a given bit set."],
      equations=[("Levels", r"L=2^{b}"), ("Quantised", r"I'=\operatorname{round}\!\Big(\frac{\lfloor I\,L/256\rfloor\cdot 255}{L-1}\Big)")], applications=["Compression", "Display limitations"])
def bit_depth(img, p):
    L = 2 ** p["bits"]
    q = np.floor(img.astype(np.float64) * L / 256.0)
    out = u8(q * 255.0 / (L - 1)) if L > 1 else np.zeros_like(img)
    plane = (((img >> p["plane"]) & 1) * 255).astype(np.uint8)
    lut = np.arange(256)
    lut_out = u8(np.floor(lut * L / 256.0) * 255.0 / (L - 1))
    return Result(out, [plot_stage("lut", "Intensity mapping (staircase)", lut, [("input→output", lut_out), ("identity", lut)], f"{L} levels: every input range collapses to one output value.", "line", "input", "output"),
                        image_stage("plane", f"Bit plane {p['plane']}", plane, "White where this bit of the original value is 1.")],
                  {"levels": L, "distinct_values_in_output": int(len(np.unique(out)))})


@algo("image_channels", category="fundamentals", compare=False, locality="Per-pixel.",
      params=[P.sel("view", "Channel to show", "red", [("red", "Red"), ("green", "Green"), ("blue", "Blue"), ("luma", "Luminance")], "Which plane becomes the output.")],
      what="A colour image is a stack of channel planes. Each plane alone is a grayscale image that tells how much of that colour is present.",
      how=["Split the array along its last axis.", "Display one plane as gray.", "Compare planes: bright means 'a lot of this colour'."],
      equations=[("Stack", r"I=\big[\,R\;|\;G\;|\;B\,\big]")], applications=["Colour analysis", "Debugging colour pipelines"])
def image_channels(img, p):
    if img.ndim == 2:
        return Result(img, [image_stage("gray", "Single channel", img, "A grayscale image has only one channel.")], {"channels": 1})
    sel = {"red": img[..., 0], "green": img[..., 1], "blue": img[..., 2], "luma": u8(luma(img))}[p["view"]]
    st = [image_stage(n.lower(), f"{n} plane", img[..., c], f"Brighter pixels contain more {n}.") for c, n in enumerate("RGB")]
    return Result(sel, st, {f"mean_{n}": float(img[..., c].mean()) for c, n in enumerate("RGB")})


@algo("sampling", category="fundamentals", compare=False, locality="Keeps one pixel per block.",
      params=[P.int("factor", "Keep every n-th pixel", 4, 2, 16, "Spatial down-sampling factor."), P.bool("antialias", "Low-pass first (anti-alias)", False, "Blur before sampling.")],
      what="Sampling turns a continuous scene into discrete pixels. Sampling too sparsely creates aliasing: fine patterns turn into false coarse ones.",
      how=["Optionally blur (low-pass) to remove detail too fine for the new grid.", "Keep every n-th pixel in x and y.", "Enlarge with nearest-neighbour to compare."],
      equations=[("Sampling", r"I_s(i,j)=I(fi,\,fj)"), ("Nyquist", r"f_{\max}<\tfrac12 f_s")], applications=["Resizing", "Avoiding moiré"])
def sampling(img, p):
    f = p["factor"]
    src = cv2.GaussianBlur(img, (0, 0), f * 0.5) if p["antialias"] else img
    small = np.ascontiguousarray(src[::f, ::f])
    out = cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return Result(out, [image_stage("small", "Sampled image (true size)", small, f"{small.shape[1]}×{small.shape[0]} pixels kept."),
                        image_stage("pre", "Image before sampling", src, "Blurred first." if p["antialias"] else "Unmodified: fine detail may alias.")],
                  {"kept_pixels": int(small.shape[0] * small.shape[1])})


@algo("quantization", category="fundamentals", compare=True, locality="Per-pixel.",
      params=[P.int("levels", "Gray levels", 8, 2, 128, "Number of output intensity levels.")],
      what="Quantization rounds continuous brightness to a few allowed levels. The rounding error is bounded by half a step.",
      how=["Step size Δ = 255 / (L − 1).", "Round each value to the nearest multiple of Δ.", "Error = original − quantised, between ±Δ/2."],
      equations=[("Step", r"\Delta=\frac{255}{L-1}"), ("Quantise", r"q=\Delta\cdot\operatorname{round}(I/\Delta)")], applications=["Compression", "Posterisation"])
def quantization(img, p):
    d = 255.0 / (p["levels"] - 1)
    out = u8(np.rint(img.astype(np.float64) / d) * d)
    err = img.astype(np.float64) - out.astype(np.float64)
    e8, lo, hi = norm_u8(err)
    x = np.arange(256)
    return Result(out, [plot_stage("stair", "Quantiser staircase", x, [("output", u8(np.rint(x / d) * d)), ("identity", x)], f"{p['levels']} levels, Δ = {d:.2f}.", "line", "input", "output"),
                        image_stage("error", "Quantisation error (scaled)", e8, f"Error range {lo:.1f} … {hi:.1f}; 128 = zero error after scaling.")],
                  {"step": d, "max_abs_error": float(np.abs(err).max()), "theoretical_max": d / 2})


@algo("image_histograms", category="fundamentals", compare=False, locality="Global: uses every pixel.",
      params=[P.sel("channel", "Channel", "luma", [("luma", "Luminance"), ("red", "Red"), ("green", "Green"), ("blue", "Blue")], "Which values to count."),
              P.int("bins", "Bins", 64, 8, 256, "Number of intensity bins.", 8)],
      what="A histogram counts how many pixels have each brightness. It shows contrast, exposure and clipping at a glance, but nothing about where the pixels are.",
      how=["Pick a channel.", "Count pixels per intensity bin.", "Read mean, spread and entropy from the counts."],
      equations=[("Histogram", r"h(k)=\#\{(x,y):I(x,y)=k\}"), ("Entropy", r"H=-\sum_k p_k\log_2 p_k")], applications=["Exposure checking", "Thresholding", "Equalisation"])
def histograms(img, p):
    ch = u8(luma(img)) if img.ndim == 2 or p["channel"] == "luma" else img[..., "rgb".index(p["channel"][0])]
    counts, edges = np.histogram(ch, bins=p["bins"], range=(0, 256))
    pr = counts / counts.sum()
    ent = float(-(pr[pr > 0] * np.log2(pr[pr > 0])).sum())
    W, H = 512, 256
    canvas = np.full((H, W, 3), 255, np.uint8)
    bw = W / p["bins"]
    for i, c in enumerate(counts):
        hh = int(c / counts.max() * (H - 10))
        cv2.rectangle(canvas, (int(i * bw), H - hh), (int((i + 1) * bw) - 1, H - 1), (60, 60, 60), -1)
    return Result(canvas, [plot_stage("hist", "Histogram", edges[:-1], [("pixels", counts)], "Counts per bin.", "bar", "intensity", "pixels"),
                           image_stage("channel", "Channel analysed", ch, "The values that were counted.")],
                  {"mean": float(ch.mean()), "median": float(np.median(ch)), "std": float(ch.std()), "entropy_bits": ent, "min": int(ch.min()), "max": int(ch.max())})


# ---------------------------------------------------------------------------- A.14-A.17 interpolation


def _bicubic_w(t, a=-0.75):
    t = abs(t)
    if t <= 1:
        return (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1
    if t < 2:
        return a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a
    return 0.0


def _sample_table(img, scale, ox, oy, method):
    """Hand-computed interpolation of ONE output pixel (first channel) using OpenCV's pixel-centre convention."""
    h, w = img.shape[:2]
    ch = img if img.ndim == 2 else img[..., 0]
    sx, sy = (ox + 0.5) / scale - 0.5, (oy + 0.5) / scale - 0.5
    if method == "nearest":
        xi, yi = int(np.clip(math.floor(ox / scale), 0, w - 1)), int(np.clip(math.floor(oy / scale), 0, h - 1))
        return float(ch[yi, xi]), [[xi, yi, 1.0, int(ch[yi, xi])]], sx, sy
    taps = 2 if method == "bilinear" else 4
    x0, y0 = math.floor(sx), math.floor(sy)
    off = range(0, 2) if taps == 2 else range(-1, 3)
    fx, fy = sx - x0, sy - y0
    rows, tot = [], 0.0
    for j in off:
        for i in off:
            wx = (1 - fx if i == 0 else fx) if taps == 2 else _bicubic_w(fx - i)
            wy = (1 - fy if j == 0 else fy) if taps == 2 else _bicubic_w(fy - j)
            xi, yi = int(np.clip(x0 + i, 0, w - 1)), int(np.clip(y0 + j, 0, h - 1))
            wt = wx * wy
            tot += wt * float(ch[yi, xi])
            rows.append([xi, yi, wt, int(ch[yi, xi])])
    return tot, rows, sx, sy


def _interp_algo(id, method, flag, name_txt, taps_txt, eq):
    @algo(id, category="fundamentals", compare=False, locality=f"Each output pixel depends on {taps_txt} input pixels.",
          params=[P.num("scale", "Scale factor", 4.0, 0.25, 8.0, "Output size / input size.", 0.25),
                  P.int("ox", "Inspect output x", 10, 0, 4000, "Output pixel whose calculation is shown (clamped)."),
                  P.int("oy", "Inspect output y", 10, 0, 4000, "Output pixel whose calculation is shown (clamped).")],
          what=f"{name_txt} estimates the value between existing pixels when an image is resized. This one uses {taps_txt} neighbouring pixels.",
          how=["Map each output pixel centre back into the input image.", f"Take the {taps_txt} nearest input pixels.", "Combine them with the interpolation weights."],
          equations=eq, applications=["Resizing", "Zooming", "Geometric warps"])
    def run(img, p):
        h, w = img.shape[:2]
        s = p["scale"]
        W, H = max(1, int(round(w * s))), max(1, int(round(h * s)))
        out = cv2.resize(img, (W, H), interpolation=flag)
        ox, oy = min(p["ox"], W - 1), min(p["oy"], H - 1)
        val, rows, sx, sy = _sample_table(img, s, ox, oy, method)
        real = int(out[oy, ox] if out.ndim == 2 else out[oy, ox, 0])
        st = [image_stage("result", f"{name_txt} result", out, f"{W}×{H} pixels."),
              table_stage("taps", f"Calculation for output pixel ({ox}, {oy})", ["source x", "source y", "weight", "value"], rows,
                          f"Output centre maps to source ({sx:.4f}, {sy:.4f}). Weighted sum = {val:.4f} → {int(np.clip(np.rint(val), 0, 255))}; OpenCV produced {real} (OpenCV uses fixed-point weights, so ±1 is expected).")]
        crop = img[max(0, int(sy) - 3):int(sy) + 4, max(0, int(sx) - 3):int(sx) + 4]
        st.append(image_stage("neighbourhood", "Source neighbourhood, enlarged", cv2.resize(rgb_u8(crop), None, fx=24, fy=24, interpolation=cv2.INTER_NEAREST), "The input pixels around the sampled location."))
        return Result(out, st, {"hand_computed": val, "opencv_value": real, "abs_difference": abs(val - real), "source_x": sx, "source_y": sy})
    return run


_interp_algo("nearest_neighbor_interpolation", "nearest", cv2.INTER_NEAREST, "Nearest-neighbour interpolation", "1", [("Rule", r"I'(x)=I\big(\lfloor x/s\rfloor\big)")])
_interp_algo("bilinear_interpolation", "bilinear", cv2.INTER_LINEAR, "Bilinear interpolation", "4 (2×2)", [("Bilinear", r"I'=\sum_{i,j\in\{0,1\}}w_i w_j\,I(x_0+i,y_0+j)"), ("Weights", r"w_0=1-f,\;w_1=f")])
_interp_algo("bicubic_interpolation", "bicubic", cv2.INTER_CUBIC, "Bicubic interpolation", "16 (4×4)", [("Cubic kernel", r"w(t)=\begin{cases}(a+2)|t|^3-(a+3)|t|^2+1&|t|\le1\\a|t|^3-5a|t|^2+8a|t|-4a&1<|t|<2\end{cases}"), ("OpenCV", r"a=-0.75")])


@algo("image_interpolation", category="fundamentals", compare=False, locality="Each output pixel uses a small input neighbourhood.",
      params=[P.sel("method", "Method", "bicubic", [("nearest", "Nearest"), ("bilinear", "Bilinear"), ("bicubic", "Bicubic"), ("lanczos", "Lanczos 8×8"), ("area", "Area")], "Resampling filter."),
              P.num("scale", "Scale factor", 4.0, 0.25, 8.0, "Output size / input size.", 0.25)],
      what="Interpolation estimates pixel values at positions between the original samples. Higher-order methods give smoother, sharper results at higher cost.",
      how=["Map each output pixel back to the input.", "Combine neighbours with method-specific weights.", "Compare methods on the same crop."],
      equations=[("General", r"I'(x)=\sum_k I(k)\,h(x-k)")], applications=["Resizing", "Warping", "Rotation"])
def image_interp(img, p):
    fl = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4, "area": cv2.INTER_AREA}
    h, w = img.shape[:2]
    W, H = max(1, int(round(w * p["scale"]))), max(1, int(round(h * p["scale"])))
    out = cv2.resize(img, (W, H), interpolation=fl[p["method"]])
    c = img[h // 2 - 8:h // 2 + 8, w // 2 - 8:w // 2 + 8]
    tiles = [cv2.resize(rgb_u8(c), (160, 160), interpolation=fl[m]) for m in ("nearest", "bilinear", "bicubic", "lanczos")]
    return Result(out, [image_stage("compare", "Centre 16×16 crop ×10: nearest | bilinear | bicubic | Lanczos", np.hstack(tiles), "The same 16×16 pixels enlarged by each method.")],
                  {"output_size": f"{W}×{H}"})
