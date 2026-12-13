"""Category G - geometric transformations by inverse mapping + bilinear sampling (own implementation, checked vs OpenCV)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

from ..core.generic import P, Result, _stack, algo, image_stage, matrix_stage, rgb_u8, table_stage

C = dict(category="geometry", locality="Per-pixel inverse mapping: every output pixel looks up one (generally fractional) location in the input.")
INTERP_NOTE = "Output pixels are sampled from the input with bilinear interpolation; positions outside the input count as black (0), so pixels within one pixel of the border blend with black."


def warp(img: np.ndarray, M: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Forward matrix M (3×3, input→output). Computes inverse mapping and samples bilinearly in float64."""
    h, w = (size[1], size[0]) if size else img.shape[:2]
    Mi = np.linalg.inv(M)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    den = Mi[2, 0] * xs + Mi[2, 1] * ys + Mi[2, 2]
    sx = (Mi[0, 0] * xs + Mi[0, 1] * ys + Mi[0, 2]) / den
    sy = (Mi[1, 0] * xs + Mi[1, 1] * ys + Mi[1, 2]) / den
    s = _stack(img).astype(np.float64)
    out = np.stack([ndimage.map_coordinates(s[..., c], [sy, sx], order=1, mode="grid-constant", cval=0.0) for c in range(s.shape[-1])], -1)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out[..., 0] if img.ndim == 2 else out


def src_coords(M, x, y):
    v = np.linalg.inv(M) @ np.array([x, y, 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def _inspect(M_of):
    def inspect(src, p, x, y, out):
        M = M_of(p, src.shape[1], src.shape[0]); u, v = src_coords(M, x, y)
        h, w = src.shape[:2]; x0, y0 = math.floor(u), math.floor(v); fx, fy = u - x0, v - y0
        lines = [f"Output ({x}, {y}) ← inverse mapping → input ({u:.4f}, {v:.4f})"]
        inside = -1 < u < w and -1 < v < h   # within one pixel of the image: neighbours outside count as 0
        s = _stack(src).astype(np.float64)
        names = ["Gray"] if src.ndim == 2 else ["R", "G", "B"]
        ok = True
        if not inside:
            lines.append("That location is outside the input image → black (0).")
            ok = bool((_stack(out)[y, x] == 0).all())
        else:
            lines.append(f"Fractional parts: fx = {fx:.4f}, fy = {fy:.4f}; weights = (1−fx)(1−fy), fx(1−fy), (1−fx)fy, fx·fy")
            for c, n in enumerate(names):
                def px(a, b): return s[b, a, c] if 0 <= a < w and 0 <= b < h else 0.0   # outside = constant 0
                val = (1 - fx) * (1 - fy) * px(x0, y0) + fx * (1 - fy) * px(x0 + 1, y0) + (1 - fx) * fy * px(x0, y0 + 1) + fx * fy * px(x0 + 1, y0 + 1)
                r = int(np.clip(np.rint(val), 0, 255)); real = int(_stack(out)[y, x, c]); ok &= r == real
                lines.append(f"{n}: {val:.4f} → round → {r}   |   actual output {real}   {'✓ equal' if r == real else '≠ differs'}")
        return {"lines": lines, "tables": [{"title": "Forward matrix M (input → output)", "matrix": M.tolist(), "fmt": ".4f"}, {"title": "Inverse M⁻¹ (used for sampling)", "matrix": np.linalg.inv(M).tolist(), "fmt": ".4f"}], "verified": ok}
    return inspect


def _grid_overlay(img, M, size=None):
    """Draw the original frame + a grid, mapped through M, on a canvas of the output size (a geometric picture of M)."""
    h, w = size[::-1] if size else img.shape[:2]
    ih, iw = img.shape[:2]
    canvas = np.full((h, w, 3), 247, np.uint8)
    def tp(x, y):
        v = M @ np.array([x, y, 1.0]); return (int(round(v[0] / v[2])), int(round(v[1] / v[2])))
    for i in range(0, 11):
        a = i / 10
        cv2.line(canvas, tp(a * (iw - 1), 0), tp(a * (iw - 1), ih - 1), (169, 79, 53) if i in (0, 10) else (220, 214, 203), 1 + (i in (0, 10)), cv2.LINE_AA)
        cv2.line(canvas, tp(0, a * (ih - 1)), tp(iw - 1, a * (ih - 1)), (169, 79, 53) if i in (0, 10) else (220, 214, 203), 1 + (i in (0, 10)), cv2.LINE_AA)
    return canvas


def _centre(w, h):
    return (w - 1) / 2.0, (h - 1) / 2.0


def _about_centre(T, w, h):
    cx, cy = _centre(w, h)
    return np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]]) @ T @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])


def _geo(id, Mfn, params, eq, what, how, apps, cvname="warpAffine", **kw):
    @algo(id, params=params, equations=eq, what=what, how=how, applications=apps, inspect=_inspect(Mfn), **C, **kw)
    def run(img, p):
        h, w = img.shape[:2]; M = Mfn(p, w, h); out = warp(img, M)
        ref = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR) if cvname == "p" else cv2.warpAffine(img, M[:2], (w, h), flags=cv2.INTER_LINEAR)
        d = np.abs(out.astype(int) - ref.astype(int))
        inside = out.sum(axis=-1 if out.ndim == 3 else None) > 0
        return Result(out, [matrix_stage("M", "Transformation matrix (homogeneous)", M, "Maps input (x, y, 1) to output coordinates.", {"determinant": float(np.linalg.det(M))}, ".4f"),
                            image_stage("grid", "What the matrix does to a grid", _grid_overlay(img, M), "A regular grid on the input, mapped through M (red = image frame)."),
                            image_stage("result", "Transformed image", out, INTERP_NOTE)],
                      {"matrix": M.tolist(), "determinant": float(np.linalg.det(M)), "max_abs_diff_vs_opencv": int(d.max()), "pixels_differing_by_more_than_1_vs_opencv": int((d > 1).sum()), "mean_abs_diff_vs_opencv": float(d.mean())})
    return run


_geo("translation", lambda p, w, h: np.array([[1, 0, p["tx"]], [0, 1, p["ty"]], [0, 0, 1.0]]),
     [P.int("tx", "Shift X (px)", 40, -500, 500, "Positive moves right."), P.int("ty", "Shift Y (px)", 25, -500, 500, "Positive moves down.")],
     [("Matrix", r"\begin{bmatrix}x'\\y'\\1\end{bmatrix}=\begin{bmatrix}1&0&t_x\\0&1&t_y\\0&0&1\end{bmatrix}\begin{bmatrix}x\\y\\1\end{bmatrix}")], "Translation slides every pixel by a fixed offset. Content pushed beyond the frame is lost and uncovered space is black.",
     ["Build the translation matrix.", "Invert it: output pixel ← input pixel − t.", "Sample the input there."], ["Image alignment", "Data augmentation"])
_geo("rotation", lambda p, w, h: _about_centre(np.array([[math.cos(math.radians(p["angle"])), -math.sin(math.radians(p["angle"])), 0], [math.sin(math.radians(p["angle"])), math.cos(math.radians(p["angle"])), 0], [0, 0, 1.0]]), w, h),
     [P.num("angle", "Angle (° clockwise)", 25.0, -180.0, 180.0, "Rotation about the image centre (y axis points down, so positive looks clockwise).", 1.0)],
     [("Rotation", r"R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}"), ("About the centre c", r"p'=R\,(p-c)+c")], "Rotation turns the image around its centre. Corners rotate out of the frame and empty corners appear.",
     ["Move the centre to the origin.", "Rotate by θ.", "Move back; sample by inverse mapping."], ["Deskewing", "Augmentation"])
_geo("scaling", lambda p, w, h: _about_centre(np.diag([p["sx"], p["sy"], 1.0]), w, h),
     [P.num("sx", "Scale X", 0.6, 0.1, 3.0, "Horizontal factor.", 0.05), P.num("sy", "Scale Y", 0.6, 0.1, 3.0, "Vertical factor.", 0.05)],
     [("Scaling", r"S=\begin{bmatrix}s_x&0\\0&s_y\end{bmatrix}"), ("About the centre c", r"p'=S\,(p-c)+c")], "Scaling stretches or shrinks the image. The canvas keeps its size, so shrinking leaves a black border and enlarging crops.", ["Scale about the centre.", "Inverse mapping gives each output pixel's source.", "Bilinear sampling fills in values."], ["Resizing", "Zoom"],
     limitation="Shrinking uses plain bilinear sampling without prefiltering, so strong downscaling may alias.")
_geo("reflection", lambda p, w, h: {"h": np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1.0]]), "v": np.array([[1, 0, 0], [0, -1, h - 1], [0, 0, 1.0]]), "both": np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1.0]])}[p["axis"]],
     [P.sel("axis", "Mirror", "h", [("h", "Left↔right"), ("v", "Top↔bottom"), ("both", "Both (180°)")], "Which axis to mirror across.")],
     [("Horizontal flip", r"x'=(W-1)-x,\quad y'=y")], "Reflection mirrors the image. Because coordinates map to exact integers, the result is a perfect pixel-for-pixel flip with no interpolation.", ["Build the flip matrix.", "Each output pixel copies exactly one input pixel."], ["Augmentation", "Symmetry tests"])
_geo("shearing", lambda p, w, h: _about_centre(np.array([[1, p["shx"], 0], [p["shy"], 1, 0], [0, 0, 1.0]]), w, h),
     [P.num("shx", "Shear X", 0.3, -1.0, 1.0, "x' = x + shx·y", 0.05), P.num("shy", "Shear Y", 0.0, -1.0, 1.0, "y' = y + shy·x", 0.05)],
     [("Shear", r"\begin{bmatrix}x'\\y'\end{bmatrix}=\begin{bmatrix}1&sh_x\\sh_y&1\end{bmatrix}\begin{bmatrix}x\\y\end{bmatrix}")], "Shearing slants the image: rows slide sideways in proportion to their height (or columns vertically).", ["Build the shear matrix.", "Apply it about the centre.", "Sample by inverse mapping."], ["Italic-style slant", "Perspective approximations"])
_geo("affine_transformation", lambda p, w, h: _about_centre(np.array([[p["a"], p["b"], p["tx"]], [p["c"], p["d"], p["ty"]], [0, 0, 1.0]]), w, h),
     [P.num("a", "a", 0.9, -2.0, 2.0, "x' coefficient of x", 0.05), P.num("b", "b", 0.3, -2.0, 2.0, "x' coefficient of y", 0.05), P.num("c", "c", -0.2, -2.0, 2.0, "y' coefficient of x", 0.05), P.num("d", "d", 0.9, -2.0, 2.0, "y' coefficient of y", 0.05),
      P.int("tx", "Shift X", 10, -300, 300, "Translation x"), P.int("ty", "Shift Y", 0, -300, 300, "Translation y")],
     [("Affine", r"\begin{bmatrix}x'\\y'\\1\end{bmatrix}=\begin{bmatrix}a&b&t_x\\c&d&t_y\\0&0&1\end{bmatrix}\begin{bmatrix}x\\y\\1\end{bmatrix}")], "An affine transform combines rotation, scaling, shear and translation. Straight lines stay straight and parallel lines stay parallel.", ["Choose the six numbers.", "Apply them about the centre.", "Resample."], ["Registration", "Augmentation"],
     limitation="The matrix must be invertible (determinant ≠ 0).")


# --------------------------------------------------------- projective


def dlt_homography(src: np.ndarray, dst: np.ndarray):
    """Direct Linear Transform: solve A h = 0 by SVD. Returns (H, A, singular_values)."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.array(A, float)
    _, S, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2], A, S


_CORNERS = [P.int(n, l, d, -40, 40, "Corner shift as % of image size.") for n, l, d in [("tlx", "Top-left X %", 12), ("tly", "Top-left Y %", 5), ("trx", "Top-right X %", -12), ("try_", "Top-right Y %", 5), ("blx", "Bottom-left X %", -4), ("bly", "Bottom-left Y %", -3), ("brx", "Bottom-right X %", 4), ("bry", "Bottom-right Y %", -3)]]


def _quad(p, w, h):
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
    d = np.array([[p["tlx"], p["tly"]], [p["trx"], p["try_"]], [p["brx"], p["bry"]], [p["blx"], p["bly"]]], float) / 100.0 * np.array([w, h])
    return src, src + d


def _hmat(p, w, h):
    s, d = _quad(p, w, h); return dlt_homography(s, d)[0]


def _quad_img(img, s, d):
    c = rgb_u8(img).copy(); cv2.polylines(c, [s.astype(np.int32)], True, (255, 255, 255), 2, cv2.LINE_AA); cv2.polylines(c, [d.astype(np.int32)], True, (201, 107, 66), 2, cv2.LINE_AA)
    for (x, y) in d: cv2.circle(c, (int(x), int(y)), 5, (201, 107, 66), -1)
    return c


for _id, _what in (("perspective_transformation", "A perspective transform moves four corner points of the image to four new positions; straight lines stay straight but parallel lines may converge, like viewing a sheet from an angle."),
                   ("homography", "A homography is the 3×3 matrix that maps one plane to another. It is estimated here from four point pairs with the Direct Linear Transform (SVD), then used to warp the image.")):
    def _mk(id=_id, what=_what):
        @algo(id, params=_CORNERS, inspect=_inspect(_hmat), what=what, how=["Choose 4 source corners and 4 destination points.", "Each pair gives two linear equations; stack 8 equations in 9 unknowns.", "Solve A·h = 0 with SVD (smallest singular vector).", "Normalise so H₂₂ = 1; warp by inverse mapping, dividing by w."],
              equations=[("Projective map", r"\begin{bmatrix}u\\v\\w\end{bmatrix}=H\begin{bmatrix}x\\y\\1\end{bmatrix},\quad x'=u/w,\ y'=v/w"), ("DLT row pair", r"\begin{bmatrix}-x&-y&-1&0&0&0&ux&uy&u\\0&0&0&-x&-y&-1&vx&vy&v\end{bmatrix}h=0")],
              applications=["Document rectification", "Planar AR", "Image stitching"], limitation="Corner shifts are percentages; extreme values can make the matrix near-singular.", **C)
        def run(img, p):
            h, w = img.shape[:2]; s, d = _quad(p, w, h); H, A, S = dlt_homography(s, d); out = warp(img, H)
            Hcv = cv2.getPerspectiveTransform(s.astype(np.float32), d.astype(np.float32)); Hcv = Hcv / Hcv[2, 2]
            ref = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR); df = np.abs(out.astype(int) - ref.astype(int))
            err = np.abs((H @ np.c_[s, np.ones(4)].T).T[:, :2] / (H @ np.c_[s, np.ones(4)].T).T[:, 2:] - d).max()
            return Result(out, [image_stage("pts", "Source (white) and destination (orange) corners", _quad_img(img, s, d), "Four correspondences define the transform."),
                                matrix_stage("A", "DLT matrix A (8×9)", A, "Two rows per correspondence.", None, ".1f"),
                                matrix_stage("H", "Homography H (from SVD)", H, f"Smallest singular value = {S[-1]:.2e} (≈0: exact solution).", None, ".5f"),
                                image_stage("result", "Warped image", out, INTERP_NOTE)],
                          {"H": H.tolist(), "smallest_singular_value": float(S[-1]), "corner_reprojection_error_px": float(err), "max_abs_diff_H_vs_opencv": float(np.abs(H - Hcv).max()), "max_abs_diff_vs_opencv_warp": int(df.max())})
        return run
    _mk()


@algo("image_warping", params=[P.int("amp", "Wave amplitude (px)", 12, 0, 60, "Maximum displacement."), P.int("wl", "Wavelength (px)", 80, 10, 400, "Distance between ripples."), P.sel("dir", "Displace along", "x", [("x", "Horizontally (rows ripple)"), ("y", "Vertically"), ("both", "Both")], "Direction of the displacement field.")],
      category="geometry", locality="Per-pixel: each output pixel reads one displaced input location.",
      what="General warping moves pixels by an arbitrary displacement field instead of a single matrix. Here a sine-wave field makes the image ripple.",
      how=["Define a map (u, v) giving, for each output pixel, where to read in the input.", "Sample the input there with bilinear interpolation."], equations=[("Warp field", r"u=x+A\sin\!\big(2\pi y/\lambda\big),\quad v=y"), ("Output", r"g(x,y)=I(u,v)")],
      applications=["Lens-distortion correction", "Image morphing", "Special effects"])
def warping(img, p):
    h, w = img.shape[:2]; ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    u = xs + (p["amp"] * np.sin(2 * np.pi * ys / p["wl"]) if p["dir"] in ("x", "both") else 0)
    v = ys + (p["amp"] * np.sin(2 * np.pi * xs / p["wl"]) if p["dir"] in ("y", "both") else 0)
    s = _stack(img).astype(np.float64)
    out = np.clip(np.rint(np.stack([ndimage.map_coordinates(s[..., c], [v, u], order=1, mode="grid-constant", cval=0.0) for c in range(s.shape[-1])], -1)), 0, 255).astype(np.uint8)
    out = out[..., 0] if img.ndim == 2 else out
    ref = cv2.remap(img, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    disp = np.hypot(u - xs, v - ys)
    g = rgb_u8(img).copy() * 0 + 247
    for yy in range(0, h, max(8, h // 24)):
        pts = np.stack([u[yy], v[yy]], 1).astype(np.int32); cv2.polylines(g, [pts], False, (169, 79, 53), 1, cv2.LINE_AA)
    for xx in range(0, w, max(8, w // 24)):
        pts = np.stack([u[:, xx], v[:, xx]], 1).astype(np.int32); cv2.polylines(g, [pts], False, (135, 148, 122), 1, cv2.LINE_AA)
    return Result(out, [image_stage("field", "Sampling positions drawn as a bent grid", g, "Where each output row/column reads from the input."), image_stage("result", "Warped image", out, INTERP_NOTE)],
                  {"max_displacement_px": float(disp.max()), "max_abs_diff_vs_opencv_remap": int(np.abs(out.astype(int) - ref.astype(int)).max())})
