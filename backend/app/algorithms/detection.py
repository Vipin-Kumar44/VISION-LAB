"""Category J - detection building blocks: sliding window, pyramids, HOG, IoU, NMS, anchors, box regression.
No pretrained detector is used; boxes come from template matching or are user-specified parameters (stated in each lesson)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage
from skimage.feature import hog as sk_hog

from ..core.errors import ParamError
from ..core.generic import P, Result, algo, image_stage, matrix_stage, norm_u8, plot_stage, rgb_u8, table_stage, u8, luma, gray_u8

C = dict(category="object_detection")
BOXP = lambda pre, cx, cy, w, h: [P.int(f"{pre}cx", f"{pre.upper()} centre X %", cx, 0, 100, "Box centre as % of width."), P.int(f"{pre}cy", f"{pre.upper()} centre Y %", cy, 0, 100, "Box centre as % of height."),
                                  P.int(f"{pre}w", f"{pre.upper()} width %", w, 2, 100, "Box width as % of image width."), P.int(f"{pre}h", f"{pre.upper()} height %", h, 2, 100, "Box height as % of image height.")]


def box_from(p, pre, W, H):
    cx, cy, w, h = p[f"{pre}cx"] / 100 * W, p[f"{pre}cy"] / 100 * H, max(2.0, p[f"{pre}w"] / 100 * W), max(2.0, p[f"{pre}h"] / 100 * H)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0, inter, ua


def iou_matrix(A, B):
    A, B = np.asarray(A, float), np.asarray(B, float)
    ix = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = ix * iy; aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (aa[:, None] + ab[None] - inter + 1e-12)


def nms(boxes, scores, thr):
    order = np.argsort(-scores, kind="stable"); keep = []
    while len(order):
        i = order[0]; keep.append(int(i))
        if len(order) == 1: break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]; order = order[1:][ious <= thr]
    return keep


def draw_box(img, b, col, th=2, label=None):
    x0, y0, x1, y1 = (int(round(v)) for v in b); cv2.rectangle(img, (x0, y0), (x1, y1), col, th, cv2.LINE_AA)
    if label: cv2.putText(img, label, (x0 + 3, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


ORANGE, SAGE, TERRA, WHITE = (201, 107, 66), (87, 148, 122), (169, 79, 53), (255, 255, 255)


def ncc_both(g, t):
    """Normalised cross-correlation (zero-mean) for every valid window position - direct formula via box sums."""
    g = g.astype(np.float64); t = t.astype(np.float64); th, tw = t.shape; n = t.size
    tz = t - t.mean(); tn = math.sqrt((tz ** 2).sum())
    num = ndimage.correlate(g, tz, mode="constant")
    s1 = ndimage.uniform_filter(g, size=(th, tw), mode="constant") * n; s2 = ndimage.uniform_filter(g ** 2, size=(th, tw), mode="constant") * n
    den = np.sqrt(np.maximum(s2 - s1 ** 2 / n, 0)) * tn
    if tn < 1e-9:
        raise ParamError("The template is a flat patch (no variation), so normalised cross-correlation is undefined. Move or enlarge the template over a textured area.")
    ok = den > 1e-9                      # windows with zero variance have an undefined score; they are set to 0
    m = np.where(ok, num / np.maximum(den, 1e-9), 0.0)
    sl = (slice(th // 2, th // 2 + g.shape[0] - th + 1), slice(tw // 2, tw // 2 + g.shape[1] - tw + 1))
    return m[sl], ok[sl]


def ncc_map(g, t):
    return ncc_both(g, t)[0]


TPL = BOXP("t", 50, 50, 14, 14)


def _template(g, p):
    H, W = g.shape; b = box_from(p, "t", W, H).round().astype(int); b = np.clip(b, 0, [W, H, W, H])
    t = g[b[1]:b[3], b[0]:b[2]]; return t, b


@algo("sliding_window", requires="gray", compare=False, locality="Local per window, global over all positions: every window position is scored.", **C,
      params=TPL + [P.num("thr", "Score threshold", 0.8, 0.3, 0.99, "Windows with NCC above this are detections.", 0.01), P.num("iou", "NMS IoU", 0.3, 0.05, 0.9, "Overlapping detections above this IoU are merged.", 0.05)],
      what="A sliding-window detector slides a window over every position and scores how well it matches a model. Here the model is a patch cut from your own image and the score is normalised cross-correlation; high-scoring windows are detections.",
      how=["Cut a template from your image (parameters).", "For every window position compute NCC with the template.", "Threshold the score map.", "Suppress overlapping boxes with NMS."],
      equations=[("NCC", r"\mathrm{NCC}(x,y)=\frac{\sum_{i,j}(I-\bar I)(T-\bar T)}{\sqrt{\sum(I-\bar I)^2\sum(T-\bar T)^2}}")], applications=["Template matching", "Classical object detection"],
      limitation="Not scale or rotation invariant (see image pyramids). The 'model' is a cropped patch, not a learned detector.")
def slide(img, p):
    t, b = _template(img, p)
    if t.shape[0] < 3 or t.shape[1] < 3 or t.shape[0] > img.shape[0] or t.shape[1] > img.shape[1]: raise ValueError("Template too small or larger than the image.")
    m, okm = ncc_both(img, t); ref = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
    th, tw = t.shape; ys, xs = np.nonzero(m >= p["thr"])
    boxes = np.stack([xs, ys, xs + tw, ys + th], 1).astype(float) if len(xs) else np.zeros((0, 4)); sc = m[ys, xs]
    keep = nms(boxes, sc, p["iou"]) if len(boxes) else []
    o = rgb_u8(img).copy(); draw_box(o, b, ORANGE, 3, "template")
    for k in keep: draw_box(o, boxes[k], SAGE, 2, f"{sc[k]:.2f}")
    hm = norm_u8(np.clip(m, -1, 1))[0]
    L = ref.shape; mm = m[:L[0], :L[1]]
    return Result(o, [image_stage("tpl", "Template", cv2.resize(t, None, fx=max(1, 64 // t.shape[1]), fy=max(1, 64 // t.shape[1]), interpolation=cv2.INTER_NEAREST), f"{tw}×{th} px patch from your image."),
                      image_stage("map", "NCC score map", hm, "Brighter = better match at that window position."), image_stage("result", "Detections after NMS", o, f"{len(xs)} windows ≥ threshold → {len(keep)} after NMS.")],
                  {"windows_evaluated": int(m.size), "windows_above_threshold": int(len(xs)), "detections_after_nms": len(keep), "max_abs_diff_vs_opencv_matchTemplate": float(np.abs(mm - ref)[okm].max()) if mm.shape == ref.shape and okm.any() else None, "windows_with_undefined_score": int((~okm).sum())})


def pyr_down(a):
    k = np.array([1, 4, 6, 4, 1], float) / 16.0
    s = a.astype(np.float64); s = ndimage.correlate1d(s, k, axis=0, mode="mirror"); s = ndimage.correlate1d(s, k, axis=1, mode="mirror")
    return s[::2, ::2]


@algo("image_pyramids", compare=False, locality="Local 5×5 smoothing per level, repeated.", **C,
      params=[P.int("levels", "Levels", 4, 2, 7, "Number of pyramid levels."), P.sel("kind", "Pyramid", "gaussian", [("gaussian", "Gaussian"), ("laplacian", "Laplacian")], "Gaussian = progressively smaller blurred copies; Laplacian = detail lost at each step.")],
      what="An image pyramid is the same image at several resolutions. Detectors search every level, so an object is found whatever its size. Each level is a blurred copy with half the width and height.",
      how=["Blur with the 5-tap binomial kernel [1 4 6 4 1]/16 in x and y.", "Keep every second row and column.", "Repeat. The Laplacian level is the detail lost: L_i = G_i − up(G_{i+1})."],
      equations=[("Kernel", r"w=\tfrac1{16}[1\ 4\ 6\ 4\ 1]"), ("Reduce", r"G_{i+1}=\downarrow\!\big(w*G_i\big)"), ("Laplacian level", r"L_i=G_i-\uparrow G_{i+1}")], applications=["Multi-scale detection", "Blending", "SIFT/ORB scale space"])
def pyramid(img, p):
    levels = [img.astype(np.float64)]
    for _ in range(p["levels"] - 1): levels.append(pyr_down(levels[-1]))
    ref = img.copy(); diffs = []
    for i in range(1, len(levels)): ref = cv2.pyrDown(ref); diffs.append(float(np.abs(u8(levels[i]).astype(int) - ref.astype(int)).max()) if ref.shape == levels[i].shape else None)
    if p["kind"] == "laplacian":
        ims = []
        for i in range(len(levels) - 1):
            up = cv2.resize(levels[i + 1], (levels[i].shape[1], levels[i].shape[0]), interpolation=cv2.INTER_LINEAR); ims.append(u8(levels[i] - up + 128))
        ims.append(u8(levels[-1]))
    else: ims = [u8(l) for l in levels]
    H = ims[0].shape[0]; canvas = np.full((H, sum(i.shape[1] for i in ims) + 6 * (len(ims) - 1)) + ((3,) if img.ndim == 3 else ()), 247, np.uint8); x = 0
    for i in ims: canvas[:i.shape[0], x:x + i.shape[1]] = i; x += i.shape[1] + 6
    sizes = [[l.shape[1], l.shape[0], int(l.size)] for l in levels]
    return Result(canvas, [table_stage("sizes", "Level sizes", ["level", "width", "height"], [[i, s[0], s[1]] for i, s in enumerate(sizes)], "Each level halves both dimensions (rounded up)."), image_stage("result", "Pyramid levels side by side (not to scale of display)", canvas, "Laplacian levels are shown +128 so zero detail is mid-gray." if p["kind"] == "laplacian" else "Each copy is smaller and smoother.")],
                  {"levels": len(levels), "pixels_per_level": [s[2] for s in sizes], "max_abs_diff_vs_opencv_pyrDown_per_level": diffs})


@algo("hog", requires="gray", compare=False, locality="Local cells (8×8) normalised over overlapping 2×2-cell blocks.", **C,
      params=[P.int("cell", "Cell size (px)", 8, 4, 32, "Pixels per cell side."), P.int("bins", "Orientation bins", 9, 4, 18, "Unsigned gradient bins over 0-180°."), P.int("block", "Block (cells)", 2, 1, 4, "Cells per block side for normalisation.")],
      what="HOG describes shape by the distribution of edge directions. The image is split into cells; each cell makes a histogram of gradient orientations weighted by magnitude; blocks of cells are normalised so lighting changes matter less.",
      how=["Gradients with the [−1 0 1] kernel.", "Magnitude and unsigned orientation (0-180°).", "Per cell: histogram of orientations weighted by magnitude.", "Normalise overlapping blocks (L2-Hys: normalise, clip at 0.2, renormalise)."],
      equations=[("Gradient", r"G_x=I(x{+}1)-I(x{-}1),\ G_y=I(y{+}1)-I(y{-}1)"), ("Orientation", r"\theta=\operatorname{atan2}(G_y,G_x)\bmod 180^\circ"), ("L2-Hys", r"v\leftarrow\frac{v}{\sqrt{\|v\|^2+\epsilon^2}},\ v\leftarrow\min(v,0.2),\ \text{renormalise}")], applications=["Pedestrian detection", "Shape descriptors"],
      limitation="Cell histograms use hard orientation binning (as in scikit-image), without Dalal-Triggs trilinear interpolation. The image is cropped to a whole number of cells.")
def hogalgo(img, p):
    c, B, nb = p["cell"], p["block"], p["bins"]; h, w = (img.shape[0] // c) * c, (img.shape[1] // c) * c
    if h < c * B or w < c * B: raise ValueError("Image too small for this cell/block size.")
    g = img[:h, :w].astype(np.float64)
    gx = np.zeros_like(g); gy = np.zeros_like(g); gx[:, 1:-1] = g[:, 2:] - g[:, :-2]; gy[1:-1] = g[2:] - g[:-2]
    mag = np.hypot(gx, gy); ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    b = np.minimum((ang / (180.0 / nb)).astype(int), nb - 1)
    ch, cw = h // c, w // c; cells = np.zeros((ch, cw, nb))
    for k in range(nb): cells[..., k] = (mag * (b == k)).reshape(ch, c, cw, c).sum(axis=(1, 3))
    vecs = []
    for i in range(ch - B + 1):
        for j in range(cw - B + 1):
            v = cells[i:i + B, j:j + B].ravel(); v = v / np.sqrt((v ** 2).sum() + 1e-5 ** 2); v = np.minimum(v, 0.2); v = v / np.sqrt((v ** 2).sum() + 1e-5 ** 2); vecs.append(v)
    vec = np.concatenate(vecs)
    ref = sk_hog(img[:h, :w], orientations=nb, pixels_per_cell=(c, c), cells_per_block=(B, B), block_norm="L2-Hys", feature_vector=True)
    vis = np.zeros((ch * 16, cw * 16), np.uint8); cm = cells.max() + 1e-12
    for i in range(ch):
        for j in range(cw):
            for k in range(nb):
                a = math.radians((k + 0.5) * 180 / nb + 90); r = 7 * cells[i, j, k] / cm; cx, cy = j * 16 + 8, i * 16 + 8
                cv2.line(vis, (int(cx - r * math.cos(a)), int(cy - r * math.sin(a))), (int(cx + r * math.cos(a)), int(cy + r * math.sin(a))), 255, 1)
    gimg = norm_u8(mag)[0]
    return Result(vis, [image_stage("mag", "Gradient magnitude", gimg, "Strong edges."), image_stage("result", "HOG glyphs (line = dominant edge direction in each cell)", vis, "Line length ∝ histogram bin strength. Lines are drawn ⟂ to the gradient, i.e. along the edge."),
                        matrix_stage("cell0", "Histogram of cell (0,0)", cells[0, 0][None], f"{nb} orientation bins.", None, ".1f")],
                  {"cells": [ch, cw], "descriptor_length": int(vec.size), "max_abs_diff_vs_skimage_hog": float(np.abs(vec - ref).max()) if vec.shape == ref.shape else None})


@algo("intersection_over_union", compare=False, locality="Geometric (two rectangles).", **C, params=BOXP("a", 40, 45, 40, 40) + BOXP("b", 55, 55, 40, 40),
      what="IoU is how much two boxes overlap: the area of their intersection divided by the area of their union. It is 0 for disjoint boxes and 1 for identical ones, and is the standard way to judge a detection.",
      how=["Intersection = overlap in x × overlap in y.", "Union = area A + area B − intersection.", "IoU = intersection / union."],
      equations=[("IoU", r"\mathrm{IoU}=\frac{|A\cap B|}{|A\cup B|}=\frac{|A\cap B|}{|A|+|B|-|A\cap B|}")], applications=["Detection metrics", "NMS", "Anchor matching"],
      limitation="The two boxes are set by the sliders - they are not detections.")
def iouf(img, p):
    H, W = img.shape[:2]; A, Bx = box_from(p, "a", W, H), box_from(p, "b", W, H); v, inter, uni = iou(A, Bx)
    o = rgb_u8(img).copy(); ov = o.copy()
    x0, y0, x1, y1 = max(A[0], Bx[0]), max(A[1], Bx[1]), min(A[2], Bx[2]), min(A[3], Bx[3])
    if x1 > x0 and y1 > y0: cv2.rectangle(ov, (int(x0), int(y0)), (int(x1), int(y1)), SAGE, -1)
    o = cv2.addWeighted(ov, 0.5, o, 0.5, 0); draw_box(o, A, ORANGE, 2, "A"); draw_box(o, Bx, TERRA, 2, "B")
    ref = float(cv2.intersectConvexConvex(A[[0, 1, 2, 1, 2, 3, 0, 3]].reshape(4, 2).astype(np.float32), Bx[[0, 1, 2, 1, 2, 3, 0, 3]].reshape(4, 2).astype(np.float32))[0]) if False else None
    return Result(o, [image_stage("result", "Boxes and overlap (green)", o, "Orange = A, brown = B, green = intersection."), table_stage("calc", "Calculation", ["quantity", "px²"], [["area A", f"{(A[2]-A[0])*(A[3]-A[1]):.1f}"], ["area B", f"{(Bx[2]-Bx[0])*(Bx[3]-Bx[1]):.1f}"], ["intersection", f"{inter:.1f}"], ["union", f"{uni:.1f}"], ["IoU", f"{v:.5f}"]], "Exact arithmetic on the box coordinates.")],
                  {"iou": v, "intersection": inter, "union": uni, "A": A.tolist(), "B": Bx.tolist()})


@algo("non_maximum_suppression", requires="gray", compare=False, locality="Global over the set of candidate boxes.", **C,
      params=TPL + [P.num("thr", "Candidate score threshold", 0.6, 0.2, 0.99, "NCC above this makes a candidate box.", 0.01), P.num("iou", "NMS IoU threshold", 0.3, 0.05, 0.9, "Boxes overlapping a better box by more than this are removed.", 0.05)],
      what="Detectors fire several times around one object. Non-maximum suppression keeps the best-scoring box and removes neighbours that overlap it too much, repeating until none is left.",
      how=["Sort boxes by score.", "Keep the top box.", "Remove boxes whose IoU with it exceeds the threshold.", "Repeat with the remaining boxes."], equations=[("Suppression rule", r"\text{remove } b_j\ \text{if}\ \mathrm{IoU}(b_i,b_j)>\tau,\ s_i\ge s_j")],
      applications=["Every modern detector"], limitation="Candidates come from template matching on a patch cut from your image.")
def nmsf(img, p):
    t, b = _template(img, p); m = ncc_map(img, t); th, tw = t.shape
    ys, xs = np.nonzero(m >= p["thr"]); boxes = np.stack([xs, ys, xs + tw, ys + th], 1).astype(float); sc = m[ys, xs]
    if len(boxes) > 3000: top = np.argsort(-sc)[:3000]; boxes, sc = boxes[top], sc[top]
    keep = nms(boxes, sc, p["iou"]) if len(boxes) else []
    ref = cv2.dnn.NMSBoxes([[float(x[0]), float(x[1]), float(x[2] - x[0]), float(x[3] - x[1])] for x in boxes], sc.tolist(), 0.0, float(p["iou"])) if len(boxes) else []
    before = rgb_u8(img).copy()
    for bb in boxes[:300]: draw_box(before, bb, TERRA, 1)
    after = rgb_u8(img).copy()
    for k in keep: draw_box(after, boxes[k], SAGE, 2, f"{sc[k]:.2f}")
    return Result(after, [image_stage("before", "Candidate boxes (up to 300 shown)", before, f"{len(boxes)} candidates."), image_stage("result", "After NMS", after, f"{len(keep)} boxes kept.")],
                  {"candidates": int(len(boxes)), "kept": len(keep), "same_set_as_opencv_NMSBoxes": bool(set(keep) == set(int(i) for i in np.array(ref).ravel())) if len(boxes) else True})


@algo("anchor_boxes", compare=False, locality="Geometric.", **C, params=[P.int("stride", "Anchor grid stride (px)", 64, 16, 256, "Distance between anchor centres."), P.sel("scales", "Scales", "s3", [("s1", "1 scale (0.2)"), ("s3", "3 scales (0.1, 0.2, 0.4)")], "Anchor size relative to the shorter side."), P.sel("ratios", "Aspect ratios", "r3", [("r1", "1:1"), ("r3", "1:2, 1:1, 2:1")], "Width:height ratios.")] + BOXP("g", 50, 50, 30, 40),
      what="Anchor boxes are a fixed set of reference rectangles of several sizes and shapes tiled over the image. A detector classifies each anchor and adjusts it; during training an anchor is 'positive' if its IoU with a ground-truth box is high.",
      how=["Place anchor centres on a regular grid.", "At each centre create boxes for every scale × ratio.", "Compute IoU with the ground-truth box (slider-defined).", "Anchors with IoU ≥ 0.5 are positive."],
      equations=[("Anchor size", r"w=s\sqrt{r}\,S,\quad h=\frac{s}{\sqrt{r}}\,S"), ("Positive", r"\mathrm{IoU}(a,g)\ge 0.5")], applications=["Faster R-CNN", "SSD", "RetinaNet"], limitation="Illustrates anchor generation and matching only; no network predicts anything here.")
def anchors(img, p):
    H, W = img.shape[:2]; S = min(H, W); sc = [0.2] if p["scales"] == "s1" else [0.1, 0.2, 0.4]; rt = [1.0] if p["ratios"] == "r1" else [0.5, 1.0, 2.0]
    cs = [(x, y) for y in np.arange(p["stride"] / 2, H, p["stride"]) for x in np.arange(p["stride"] / 2, W, p["stride"])]
    A = np.array([[cx - S * s * math.sqrt(r) / 2, cy - S * s / math.sqrt(r) / 2, cx + S * s * math.sqrt(r) / 2, cy + S * s / math.sqrt(r) / 2] for cx, cy in cs for s in sc for r in rt])
    G = box_from(p, "g", W, H); ious = iou_matrix(A, G[None])[:, 0]; pos = ious >= 0.5
    cen = rgb_u8(img).copy(); mid = cs[len(cs) // 2]
    for s in sc:
        for r in rt: draw_box(cen, [mid[0] - S * s * math.sqrt(r) / 2, mid[1] - S * s / math.sqrt(r) / 2, mid[0] + S * s * math.sqrt(r) / 2, mid[1] + S * s / math.sqrt(r) / 2], ORANGE, 1)
    o = rgb_u8(img).copy()
    for a in A[pos][:80]: draw_box(o, a, SAGE, 1)
    draw_box(o, G, ORANGE, 3, "ground truth"); best = int(np.argmax(ious)); draw_box(o, A[best], TERRA, 2, f"best IoU {ious[best]:.2f}")
    return Result(o, [image_stage("one", "Anchors at one location", cen, f"{len(sc) * len(rt)} anchors per location (scales × ratios)."), image_stage("result", "Positive anchors (green) vs ground truth", o, f"{int(pos.sum())} of {len(A)} anchors have IoU ≥ 0.5.")],
                  {"anchor_locations": len(cs), "anchors_per_location": len(sc) * len(rt), "total_anchors": len(A), "positive_anchors": int(pos.sum()), "best_iou": float(ious.max())})


@algo("bounding_box_regression", compare=False, locality="Geometric.", **C, params=BOXP("a", 45, 50, 25, 25) + BOXP("g", 55, 50, 30, 35),
      what="A detector doesn't predict a box from scratch - it predicts four small corrections (tx, ty, tw, th) that move a reference box (anchor/proposal) onto the object. Here the exact targets are computed from an anchor and a ground-truth box and then decoded back.",
      how=["Encode: shift of the centre relative to the anchor size, and log-ratio of widths and heights.", "Decode: apply the four numbers to the anchor.", "Check the decoded box equals the ground truth."],
      equations=[("Encode", r"t_x=\frac{x_g-x_a}{w_a},\ t_y=\frac{y_g-y_a}{h_a},\ t_w=\ln\frac{w_g}{w_a},\ t_h=\ln\frac{h_g}{h_a}"), ("Decode", r"x=x_a+t_xw_a,\ w=w_a e^{t_w}")], applications=["R-CNN family", "SSD", "YOLO"],
      limitation="Targets are computed analytically from two slider-defined boxes; no regression network is trained or run.")
def bbreg(img, p):
    H, W = img.shape[:2]; a, g = box_from(p, "a", W, H), box_from(p, "g", W, H)
    ctr = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1])
    xa, ya, wa, ha = ctr(a); xg, yg, wg, hg = ctr(g); t = np.array([(xg - xa) / wa, (yg - ya) / ha, math.log(wg / wa), math.log(hg / ha)])
    x, y, w, h = xa + t[0] * wa, ya + t[1] * ha, wa * math.exp(t[2]), ha * math.exp(t[3]); d = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    o = rgb_u8(img).copy(); draw_box(o, a, TERRA, 2, "anchor"); draw_box(o, g, ORANGE, 2, "ground truth")
    steps = rgb_u8(img).copy()
    for f in (0.25, 0.5, 0.75): draw_box(steps, [xa + f * t[0] * wa - wa * math.exp(f * t[2]) / 2, ya + f * t[1] * ha - ha * math.exp(f * t[3]) / 2, xa + f * t[0] * wa + wa * math.exp(f * t[2]) / 2, ya + f * t[1] * ha + ha * math.exp(f * t[3]) / 2], SAGE, 1)
    draw_box(steps, a, TERRA, 2); draw_box(steps, d, ORANGE, 2)
    return Result(steps, [image_stage("boxes", "Anchor and target", o, "The regression must move the brown box onto the orange one."), image_stage("result", "Anchor → decoded box (green = intermediate steps)", steps, "Interpolating (tx,ty,tw,th) from 0 to full."),
                          table_stage("t", "Regression targets", ["t", "value"], [["tx", f"{t[0]:.5f}"], ["ty", f"{t[1]:.5f}"], ["tw", f"{t[2]:.5f}"], ["th", f"{t[3]:.5f}"]], "These four numbers are what a detector learns to predict.")],
                  {"tx": t[0], "ty": t[1], "tw": t[2], "th": t[3], "decode_max_error_px": float(np.abs(d - g).max()), "iou_anchor_gt": iou(a, g)[0], "iou_decoded_gt": iou(d, g)[0]})
