"""Category D - segmentation: thresholding, Otsu, adaptive, k-means, watershed, region growing, contours."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from ..core.generic import P, Result, algo, colormap, gray_u8, image_stage, norm_u8, plot_stage, rgb_u8, table_stage, u8

# ---------------------------------------------------------------- fixed thresholds


def _thr_stages(img, T, out, rule_text):
    hist = np.bincount(img.ravel(), minlength=256)
    return [plot_stage("hist", "Histogram and threshold", np.arange(256), [("pixels", hist)], "Pixels are classified by which side of the line their intensity lies on.", "bar", "intensity", "count", [(T, f"T = {T}")]),
            image_stage("result", "Thresholded image", out, rule_text)]


def _thr_rule(kind, g, T, maxv):
    g16 = g.astype(np.int32)
    if kind == "binary":
        return np.where(g16 > T, maxv, 0).astype(np.uint8)
    if kind == "binary_inv":
        return np.where(g16 > T, 0, maxv).astype(np.uint8)
    if kind == "trunc":
        return np.minimum(g16, T).astype(np.uint8)
    return np.where(g16 > T, g16, 0).astype(np.uint8)  # tozero


_THR = {
    "binary_thresholding": ("binary", r"g(x,y)=\begin{cases}M&I>T\\0&\text{else}\end{cases}", "Pixels brighter than T become M (white), the rest 0.", "Every pixel above T becomes the maximum value; the rest become black."),
    "binary_inverse_thresholding": ("binary_inv", r"g(x,y)=\begin{cases}0&I>T\\M&\text{else}\end{cases}", "The opposite of binary thresholding.", "Bright pixels become black, dark pixels become white."),
    "truncation": ("trunc", r"g(x,y)=\min\big(I(x,y),\,T\big)", "Values above T are clipped to T; darker values are untouched.", "Everything brighter than T is flattened to T, so highlights are capped while shadows stay."),
    "to_zero": ("tozero", r"g(x,y)=\begin{cases}I(x,y)&I>T\\0&\text{else}\end{cases}", "Values at or below T are set to zero; brighter values are untouched.", "Dark pixels are removed; bright pixels keep their original intensity."),
}
for _id, (_kind, _eq, _what, _rule) in _THR.items():
    def _make(id=_id, kind=_kind, eq=_eq, what=_what, rule=_rule):
        @algo(id, category="segmentation", requires="gray", compare=kind in ("trunc", "tozero"), locality="Per-pixel: each output pixel depends only on its own input value.",
              params=[P.int("threshold", "Threshold T", 128, 0, 255, "Intensity cut-off."), P.int("maxval", "Maximum value M", 255, 1, 255, "Value given to pixels that pass (binary modes only).")],
              what=what, how=["Pick a threshold T.", "Compare every pixel with T independently.", "Write the rule's result to the output."],
              equations=[("Rule", eq)], applications=["Foreground/background separation", "Document binarisation", "Masks"],
              inspect=lambda src, p, x, y, out: {"lines": [f"I = {int(src[y, x])},  T = {p['threshold']}  →  {_thr_rule(kind, src[y:y+1, x:x+1], p['threshold'], p['maxval'])[0, 0]}  (actual output {int(out[y, x])})"],
                                                   "verified": int(_thr_rule(kind, src[y:y+1, x:x+1], p["threshold"], p["maxval"])[0, 0]) == int(out[y, x])})
        def run(img, p):
            out = _thr_rule(kind, img, p["threshold"], p["maxval"])
            ref = {"binary": cv2.THRESH_BINARY, "binary_inv": cv2.THRESH_BINARY_INV, "trunc": cv2.THRESH_TRUNC, "tozero": cv2.THRESH_TOZERO}[kind]
            cvout = cv2.threshold(img, p["threshold"], p["maxval"], ref)[1]
            return Result(out, _thr_stages(img, p["threshold"], out, rule), {"threshold": p["threshold"], "pixels_changed_to_max_or_kept": int((img > p["threshold"]).sum()), "max_abs_diff_vs_opencv": int(np.abs(out.astype(int) - cvout.astype(int)).max())})
        return run
    _make()

# -------------------------------------------------------------------------- Otsu


def otsu_threshold(g: np.ndarray):
    """Exact Otsu: maximise between-class variance over all 256 thresholds. Returns (T, sigma_b2[256], p)."""
    h = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    p = h / h.sum()
    w0 = np.cumsum(p)
    m = np.cumsum(p * np.arange(256))
    mt = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mt * w0 - m) ** 2 / (w0 * (1 - w0))
    sb = np.nan_to_num(sb, nan=0.0, posinf=0.0, neginf=0.0)
    return int(np.argmax(sb)), sb, p


@algo("otsu_thresholding", category="segmentation", requires="gray", compare=False, locality="Global: the threshold is computed from the whole histogram, then applied per pixel.",
      params=[P.bool("blur", "Gaussian pre-blur (5×5)", False, "Smoothing first often makes the histogram more clearly two-peaked.")],
      what="Otsu's method chooses the threshold automatically: it tries every T and keeps the one that best separates the pixels into two classes (largest between-class variance).",
      how=["Build the normalised histogram.", "For every T compute class weights ω₀, ω₁ and means μ₀, μ₁.", "Compute σ²_b(T) = ω₀ω₁(μ₀−μ₁)².", "Pick the T with the largest σ²_b and threshold."],
      equations=[("Between-class variance", r"\sigma_b^2(T)=\omega_0(T)\,\omega_1(T)\,\big[\mu_0(T)-\mu_1(T)\big]^2"), ("Optimal T", r"T^*=\arg\max_T\ \sigma_b^2(T)")],
      applications=["Automatic binarisation", "Document scanning", "Cell counting"],
      limitation="Works best when the histogram has two clear modes; uneven lighting breaks the assumption (use adaptive thresholding).")
def otsu(img, p):
    g = cv2.GaussianBlur(img, (5, 5), 0) if p["blur"] else img
    T, sb, prob = otsu_threshold(g)
    out = np.where(g > T, 255, 0).astype(np.uint8)
    cvT = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    w0 = prob[:T + 1].sum(); w1 = 1 - w0
    mu0 = (np.arange(T + 1) * prob[:T + 1]).sum() / w0 if w0 > 0 else 0.0
    mu1 = (np.arange(T + 1, 256) * prob[T + 1:]).sum() / w1 if w1 > 0 else 0.0
    hist = np.bincount(g.ravel(), minlength=256)
    return Result(out, [plot_stage("hist", "Histogram", np.arange(256), [("pixels", hist)], "Otsu looks for the cut that best splits this histogram into two groups.", "bar", "intensity", "count", [(T, f"T* = {T}")]),
                        plot_stage("sigma", "Between-class variance σ²_b(T)", np.arange(256), [("σ²_b", sb)], "The peak is the optimal threshold.", "line", "T", "σ²_b", [(T, f"T* = {T}")]),
                        image_stage("result", "Segmented image", out, "Pixels above T* are white.")],
                  {"T_star": T, "omega0": float(w0), "omega1": float(w1), "mu0": float(mu0), "mu1": float(mu1), "sigma_b2_max": float(sb[T]), "opencv_threshold": float(cvT), "agrees_with_opencv": bool(int(cvT) == T)})

# --------------------------------------------------------------------- adaptive


@algo("adaptive_thresholding", category="segmentation", requires="gray", compare=False, locality="Local: each pixel's threshold comes from its block×block neighbourhood.",
      params=[P.sel("method", "Local statistic", "mean", [("mean", "Neighbourhood mean"), ("gaussian", "Gaussian-weighted mean")], "How the local threshold is computed."),
              P.int("block", "Block size", 25, 3, 99, "Neighbourhood width (odd).", step=2, odd=True), P.int("c", "Constant C", 8, -50, 50, "Subtracted from the local statistic.")],
      what="Adaptive thresholding gives each pixel its own threshold from its neighbourhood, so it copes with uneven lighting where a single global T fails.",
      how=["For every pixel compute the local mean (or Gaussian-weighted mean).", "Subtract C to get T(x,y).", "White if I(x,y) > T(x,y), else black."],
      equations=[("Local threshold", r"T(x,y)=\mu_{\text{block}}(x,y)-C"), ("Rule", r"g=\begin{cases}255&I>T(x,y)\\0&\text{else}\end{cases}")],
      applications=["Photographed documents", "Uneven illumination"])
def adaptive(img, p):
    b = p["block"]
    if p["method"] == "mean":
        Tm = ndimage.uniform_filter(img.astype(np.float64), size=b, mode="mirror")
    else:
        sigma = 0.3 * ((b - 1) * 0.5 - 1) + 0.8
        Tm = cv2.GaussianBlur(img.astype(np.float64), (b, b), sigma, borderType=cv2.BORDER_REFLECT_101)
    Tmap = Tm - p["c"]
    out = np.where(img > Tmap, 255, 0).astype(np.uint8)
    m = cv2.ADAPTIVE_THRESH_MEAN_C if p["method"] == "mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    ref = cv2.adaptiveThreshold(img, 255, m, cv2.THRESH_BINARY, b, p["c"])
    glob = np.where(img > cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)[0], 255, 0).astype(np.uint8)
    Tshow, lo, hi = norm_u8(Tmap)
    return Result(out, [image_stage("tmap", "Local threshold map T(x,y)", Tshow, f"Brighter = higher threshold (range {lo:.1f}-{hi:.1f}, scaled for display)."),
                        image_stage("result", "Adaptive result", out, "Each pixel compared with its own threshold."),
                        image_stage("global", "For comparison: global Otsu", glob, "A single threshold fails where lighting varies.")],
                  {"block": b, "C": p["c"], "pixels_differing_from_opencv": int((out != ref).sum()), "min_T": float(Tmap.min()), "max_T": float(Tmap.max())})

# ---------------------------------------------------------------------- k-means


@algo("k_means_segmentation", category="segmentation", requires="color", compare=True, locality="Global: cluster centres are computed from every pixel.",
      params=[P.int("k", "Clusters K", 4, 2, 12, "Number of colour groups."), P.int("attempts", "Attempts", 3, 1, 10, "Restarts; the best (lowest compactness) is kept.")],
      what="K-means groups pixels by colour: it alternately assigns each pixel to the nearest centre and moves each centre to the mean of its pixels, until the groups stop changing.",
      how=["Treat each pixel as a point (R,G,B).", "Pick K starting centres.", "Assign every pixel to its nearest centre.", "Move centres to the cluster means; repeat.", "Paint each pixel with its centre colour."],
      equations=[("Objective", r"\min_{\{c_k\}}\sum_{p}\|I(p)-c_{k(p)}\|^2"), ("Update", r"c_k=\frac{1}{|S_k|}\sum_{p\in S_k}I(p)")],
      applications=["Colour quantisation", "Region segmentation", "Palette extraction"],
      limitation="Uses the OpenCV implementation with a fixed random seed (reproducible). Spatial position is ignored, so far-apart regions of one colour share a cluster.")
def kmeans(img, p):
    h, w = img.shape[:2]
    cv2.setRNGSeed(0)
    data = img.reshape(-1, 3).astype(np.float32)
    comp, labels, centers = cv2.kmeans(data, p["k"], None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), p["attempts"], cv2.KMEANS_PP_CENTERS)
    centers_u = u8(centers)
    lab = labels.reshape(h, w)
    out = centers_u[lab]
    order = np.argsort(-np.bincount(lab.ravel(), minlength=p["k"]))
    lmap = colormap(u8(lab * 255.0 / max(1, p["k"] - 1)), cv2.COLORMAP_TURBO)
    counts = np.bincount(lab.ravel(), minlength=p["k"])
    rows = [[int(i), f"({centers_u[i][0]}, {centers_u[i][1]}, {centers_u[i][2]})", int(counts[i]), f"{100 * counts[i] / lab.size:.1f}%"] for i in order]
    return Result(out, [image_stage("labels", "Cluster index map", lmap, "Each pixel's cluster index (colour = index only, no meaning)."),
                        table_stage("centers", "Cluster centres", ["cluster", "centre RGB", "pixels", "share"], rows, "Final centre colours and sizes."),
                        image_stage("result", "Segmented image", out, "Every pixel replaced by its cluster's centre colour.")],
                  {"K": p["k"], "compactness": float(comp), "colors_in_output": int(len(np.unique(out.reshape(-1, 3), axis=0)))})

# --------------------------------------------------------------------- watershed


@algo("watershed", category="segmentation", requires="color", compare=False, locality="Global: flooding connects regions across the whole image.",
      params=[P.num("fg", "Sure-foreground level", 0.5, 0.1, 0.9, "Fraction of the maximum distance used to find object cores.", 0.05)],
      what="Watershed treats the image like a landscape and floods it from marker points; where floods from different markers meet, a boundary is drawn. Good for splitting touching objects.",
      how=["Binarise with Otsu.", "Distance transform: how far each foreground pixel is from the background.", "Cores = distance above a fraction of its maximum (sure foreground).", "Label cores as markers; unknown band = neither sure fg nor bg.", "Flood from markers; boundaries become −1."],
      equations=[("Distance transform", r"d(p)=\min_{q\in\text{bg}}\|p-q\|"), ("Markers", r"M=\{p:\ d(p)>\alpha\max d\}")],
      applications=["Separating touching coins/cells", "Particle counting"],
      limitation="Uses OpenCV's watershed on automatically generated markers; over/under-segmentation depends on the fraction and on the image.")
def watershed(img, p):
    g = gray_u8(img)
    T = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    b = (g > T).astype(np.uint8)
    if b.mean() > 0.5:  # make objects the minority class
        b = 1 - b
    b = cv2.morphologyEx(b * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    sure_bg = cv2.dilate(b, np.ones((3, 3), np.uint8), iterations=3)
    dist = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    sure_fg = (dist > p["fg"] * dist.max()).astype(np.uint8) * 255 if dist.max() > 0 else np.zeros_like(b)
    unknown = cv2.subtract(sure_bg, sure_fg)
    n, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    ws = cv2.watershed(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), markers.astype(np.int32))
    out = img.copy()
    out[ws == -1] = (255, 0, 0)
    seg = colormap(u8(np.where(ws > 1, (ws * 37) % 255, 0)), cv2.COLORMAP_TURBO)
    seg[ws <= 1] = 0
    return Result(out, [image_stage("binary", "1. Otsu foreground", b, f"T = {T:.0f}; objects are white."),
                        image_stage("dist", "2. Distance transform", norm_u8(dist)[0], f"Distance to the nearest background pixel (max {dist.max():.1f} px)."),
                        image_stage("fg", "3. Sure foreground (cores)", sure_fg, f"Distance > {p['fg']:.2f}·max → {n - 1} core(s)."),
                        image_stage("unknown", "4. Unknown band", unknown, "Neither sure object nor sure background - the flood decides here."),
                        image_stage("regions", "5. Flooded regions", seg, "Colour = region id (identifier only)."),
                        image_stage("result", "Boundaries on the original", out, "Red = watershed lines (label −1).")],
                  {"regions_found": int(n - 1), "boundary_pixels": int((ws == -1).sum()), "otsu_T": float(T)})

# ---------------------------------------------------------------- region growing


@algo("region_growing", category="segmentation", requires="gray", compare=False, locality="Global along connectivity: the region spreads from the seed through connected similar pixels.",
      params=[P.int("seed_x", "Seed X (% of width)", 50, 0, 100, "Seed column as a percentage of the width."), P.int("seed_y", "Seed Y (% of height)", 50, 0, 100, "Seed row as a percentage of the height."),
              P.int("tol", "Tolerance", 20, 0, 255, "A pixel joins if |I − seed value| ≤ tolerance."), P.sel("conn", "Connectivity", "8", [("4", "4-connected"), ("8", "8-connected")], "Which neighbours count as adjacent.")],
      what="Region growing starts at a seed pixel and absorbs neighbouring pixels whose intensity is close enough to the seed, expanding until nothing more qualifies.",
      how=["Choose a seed and read its value (mean of its 3×3 neighbourhood).", "Mark every pixel within the tolerance of that value.", "Keep only the marked pixels connected to the seed."],
      equations=[("Membership", r"p\in R\iff |I(p)-I(s)|\le\tau\ \wedge\ p\leadsto s")], applications=["Interactive selection", "Medical region extraction"],
      limitation="Compares with the fixed seed value (not a running mean); a different growth criterion would give different regions.")
def region_growing(img, p):
    h, w = img.shape
    sx, sy = int(round(p["seed_x"] / 100 * (w - 1))), int(round(p["seed_y"] / 100 * (h - 1)))
    sv = float(img[max(0, sy - 1):sy + 2, max(0, sx - 1):sx + 2].mean())
    cand = np.abs(img.astype(np.float64) - sv) <= p["tol"]
    st = np.ones((3, 3)) if p["conn"] == "8" else ndimage.generate_binary_structure(2, 1)
    lab, _ = ndimage.label(cand, structure=st)
    region = (lab == lab[sy, sx]) if cand[sy, sx] else np.zeros_like(cand)
    ov = rgb_u8(img).copy()
    ov[region] = (0.45 * ov[region] + 0.55 * np.array([201, 107, 66])).astype(np.uint8)
    cv2.drawMarker(ov, (sx, sy), (255, 255, 255), cv2.MARKER_CROSS, 15, 2)
    out = (region * 255).astype(np.uint8)
    return Result(out, [image_stage("cand", "Pixels within tolerance (anywhere)", (cand * 255).astype(np.uint8), "Similar in value, but not necessarily connected to the seed."),
                        image_stage("overlay", "Grown region over the image", ov, f"Seed at ({sx}, {sy}), value {sv:.1f}.")],
                  {"seed": [sx, sy], "seed_value": sv, "region_pixels": int(region.sum()), "region_fraction": float(region.mean())})

# ------------------------------------------------------------------- contours


@algo("contour_detection", category="segmentation", requires="gray", compare=False, locality="Global: contours trace connected shapes of the binary image.",
      params=[P.int("threshold", "Threshold (0 = Otsu)", 0, 0, 255, "Binarisation level; 0 means automatic Otsu."), P.bool("invert", "Objects are dark", False, "Invert the binary image first."),
              P.int("min_area", "Minimum area (px)", 50, 0, 100000, "Smaller contours are ignored.")],
      what="A contour is the boundary curve of a connected white shape. Finding contours turns a mask into measurable shapes (area, perimeter, bounding box).",
      how=["Binarise the image.", "Trace the border of each white connected component (Suzuki-Abe).", "Measure area (Green's theorem) and perimeter (arc length) of each contour."],
      equations=[("Area", r"A=\tfrac12\Big|\sum_i (x_i y_{i+1}-x_{i+1}y_i)\Big|"), ("Perimeter", r"P=\sum_i\|p_{i+1}-p_i\|")], applications=["Shape analysis", "Object counting"])
def contours(img, p):
    if p["threshold"] == 0:
        T, b = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        T, b = cv2.threshold(img, p["threshold"], 255, cv2.THRESH_BINARY)
    if p["invert"]:
        b = 255 - b
    cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if cv2.contourArea(c) >= p["min_area"]]
    cs.sort(key=cv2.contourArea, reverse=True)
    out = rgb_u8(img).copy()
    cv2.drawContours(out, cs, -1, (201, 107, 66), 2)
    rows = []
    for i, c in enumerate(cs[:12]):
        x, y, w, h = cv2.boundingRect(c)
        rows.append([i + 1, f"{cv2.contourArea(c):.1f}", f"{cv2.arcLength(c, True):.1f}", f"({x}, {y}, {w}×{h})", len(c)])
    return Result(out, [image_stage("binary", "1. Binary image", b, f"Threshold {T:.0f}."),
                        image_stage("contours", "2. Contours", out, f"{len(cs)} external contour(s) of area ≥ {p['min_area']}."),
                        table_stage("measures", "Largest contours", ["#", "area px²", "perimeter px", "bbox (x, y, w×h)", "points"], rows, "Measured with OpenCV's contourArea and arcLength.")],
                  {"contours_found": len(cs), "threshold_used": float(T)})
