"""Category M - image stitching: detection, matching, homography estimation, warping, blending, panorama.

Two views are needed. If the user supplies a second photo it is used as is. Otherwise a clearly labelled SIMULATED
pair is cut from the uploaded image (overlapping crops, one with a small rotation, zoom and brightness change), so
the estimated transform can be compared with the known true one."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.errors import ParamError
from ..core.generic import P, Result, algo, gray_u8, image_stage, matrix_stage, plot_stage, rgb_u8, table_stage, u8
from .features import shrink

C = dict(category="stitching", compare=False)
SIM = ("No second image was chosen, so a SIMULATED pair was cut from your image: view A is its left ~62 %, view B is the right ~62 % after a small "
       "rotation (3°), zoom (×1.03) and a brightness change (×0.88). The true transform is known and is compared with the estimate.")
IMG_B = P.image("image_b", "Second image (view B)", "Choose or upload an overlapping photo. Leave empty to use a simulated overlapping view built from the main image.")
DET = P.sel("detector", "Feature detector", "sift", [("sift", "SIFT (float, robust)"), ("orb", "ORB (binary, fast)")], "SIFT copes better with scale, lighting and small images; ORB is faster but finds fewer reliable matches.")
RATIO = P.num("ratio", "Lowe ratio", 0.75, 0.4, 0.95, "Keep a match only if best distance < ratio × second best.", 0.01)
THR = P.num("thr", "RANSAC threshold (px)", 3.0, 0.5, 20.0, "Maximum reprojection error for a match to count as an inlier.", 0.5)
NF = P.int("n", "Max features per image", 1500, 100, 4000, "Strongest keypoints kept in each image.")
LIMIT = "Planar/pure-rotation assumption: a single homography is exact only for a flat scene or a camera that rotates without translating."


def get_pair(img, p):
    """-> dict(A, B, Ht (B→A true homography or None), simulated, notes)."""
    notes = []
    A, sa = shrink(img, 800)
    arr = p.get("_arr_image_b")
    if arr is not None:
        B, sb = shrink(arr, 800)
        if A.ndim == 3 and B.ndim == 2: B = rgb_u8(B); notes.append("Second image is gray; it was replicated to three channels to match the first.")
        if A.ndim == 2 and B.ndim == 3: B = gray_u8(B); notes.append("Second image is colour; it was converted to grayscale to match the first.")
        if sa < 1 or sb < 1: notes.append("Images larger than 800 px were downscaled for speed.")
        return dict(A=A, B=B, Ht=None, simulated=False, notes=notes)
    h, w = A.shape[:2]
    if w < 60 or h < 40: raise ParamError("Image too small to build a simulated pair.")
    cut_a, cut_b = int(w * 0.62), int(w * 0.38)
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -3.0, 1.03)
    Bp = cv2.warpAffine(A, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    Bp = u8(Bp.astype(np.float64) * 0.88)
    B = Bp[:, cut_b:]
    Mh = np.vstack([M, [0, 0, 1.0]])
    T = np.array([[1, 0, cut_b], [0, 1, 0], [0, 0, 1.0]])
    Ht = np.linalg.inv(Mh) @ T                      # B pixel → B' pixel → original (= A) pixel
    notes.append("Simulation: " + SIM)
    if sa < 1: notes.append(f"Image downscaled by {sa:.3f} for speed.")
    return dict(A=A[:, :cut_a], B=B, Ht=Ht, simulated=True, notes=notes)


def _kp(g, detector, n):
    d = cv2.SIFT_create(nfeatures=n) if detector == "sift" else cv2.ORB_create(nfeatures=n)
    return d.detectAndCompute(g, None)


def _ratio_match(d1, d2, detector, ratio):
    bf = cv2.BFMatcher(cv2.NORM_L2 if detector == "sift" else cv2.NORM_HAMMING)
    return [m for m, n in (x for x in bf.knnMatch(d1, d2, k=2) if len(x) == 2) if m.distance < ratio * n.distance]


def analyse_pair(pair, p, need_H=True):
    A, B = pair["A"], pair["B"]
    kA, dA = _kp(gray_u8(A), p["detector"], p["n"]); kB, dB = _kp(gray_u8(B), p["detector"], p["n"])
    if dA is None or dB is None or len(kA) < 8 or len(kB) < 8:
        raise ParamError("Too few features were found in one of the images (it may be too flat or too small).")
    good = _ratio_match(dB, dA, p["detector"], p.get("ratio", 0.75))       # query = B, train = A, so H maps B → A
    out = dict(kA=kA, kB=kB, good=good, H=None, inl=None)
    if need_H:
        if len(good) < 8: raise ParamError(f"Only {len(good)} matches survived the ratio test - the images probably do not overlap enough (need ≥ 8).")
        ptsB = np.float32([kB[m.queryIdx].pt for m in good]); ptsA = np.float32([kA[m.trainIdx].pt for m in good])
        H, mask = cv2.findHomography(ptsB, ptsA, cv2.RANSAC, p["thr"])
        if H is None or not np.isfinite(H).all(): raise ParamError("RANSAC could not find a consistent homography - the images may not overlap.")
        out.update(H=H, inl=mask.ravel().astype(bool), ptsA=ptsA, ptsB=ptsB)
    return out


def corner_error(H, Ht, size):
    w, h = size; c = np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None]
    return float(np.linalg.norm(cv2.perspectiveTransform(c, H)[0] - cv2.perspectiveTransform(c, Ht)[0], axis=1).max())


def draw_kps(img, kps, col=(201, 107, 66)):
    return cv2.drawKeypoints(rgb_u8(img), kps, None, color=col, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)


def pair_image(A, B):
    h = max(A.shape[0], B.shape[0]); pad = lambda x: np.vstack([rgb_u8(x), np.full((h - x.shape[0], x.shape[1], 3), 247, np.uint8)])
    return np.hstack([pad(A), np.full((h, 8, 3), 247, np.uint8), pad(B)])


def canvas_for(A, B, H):
    hA, wA = A.shape[:2]; hB, wB = B.shape[:2]
    cB = cv2.perspectiveTransform(np.float32([[0, 0], [wB, 0], [wB, hB], [0, hB]])[None], H)[0]
    allp = np.vstack([cB, [[0, 0], [wA, 0], [wA, hA], [0, hA]]])
    x0, y0 = np.floor(allp.min(0)).astype(int); x1, y1 = np.ceil(allp.max(0)).astype(int)
    W, Hh = int(x1 - x0), int(y1 - y0)
    if W > 4000 or Hh > 4000 or W < 2 or Hh < 2: raise ParamError(f"The estimated transform gives an unreasonable canvas ({W}×{Hh}); the match is probably wrong.")
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    return T, (W, Hh), cB


def warp_both(A, B, H):
    T, (W, Hh), cB = canvas_for(A, B, H)
    wa = cv2.warpPerspective(A, T, (W, Hh), flags=cv2.INTER_LINEAR); wb = cv2.warpPerspective(B, T @ H, (W, Hh), flags=cv2.INTER_LINEAR)
    ma = cv2.warpPerspective(np.full(A.shape[:2], 255, np.uint8), T, (W, Hh), flags=cv2.INTER_NEAREST) > 0
    mb = cv2.warpPerspective(np.full(B.shape[:2], 255, np.uint8), T @ H, (W, Hh), flags=cv2.INTER_NEAREST) > 0
    return wa, wb, ma, mb, T, cB


def blend(wa, wb, ma, mb, mode):
    both = ma & mb; out = np.zeros_like(wa); f = lambda x: x.astype(np.float64)
    if mode == "none":                                      # image B simply overwrites A where they overlap
        out[ma] = wa[ma]; out[mb] = wb[mb]
        wA = (ma & ~mb).astype(float); wB = mb.astype(float)
        return out, wA, wB
    if mode == "average":
        wA = ma.astype(float); wB = mb.astype(float)
    else:                                                   # feather: weight = distance to the nearest border of that image
        wA = cv2.distanceTransform(ma.astype(np.uint8), cv2.DIST_L2, 3).astype(np.float64); wB = cv2.distanceTransform(mb.astype(np.uint8), cv2.DIST_L2, 3).astype(np.float64)
    s = wA + wB; s[s == 0] = 1
    k = (lambda w: w[..., None]) if wa.ndim == 3 else (lambda w: w)
    out = u8((f(wa) * k(wA) + f(wb) * k(wB)) / k(s))
    return out, wA / s, wB / s


STAGE_PAIR = lambda pair: image_stage("views", "The two views (A left, B right)", pair_image(pair["A"], pair["B"]), "Simulated pair cut from your image." if pair["simulated"] else "Your two images (downscaled to ≤ 800 px).", label="computed")


def _stitch_algo(id, *, params, what, how, equations, apps, runner, locality="Global: features from both images are matched and one transform is fitted to all inliers."):
    @algo(id, params=[IMG_B] + params, requires="any", simulated=SIM, limitation=LIMIT, what=what, how=how, equations=equations, applications=apps, locality=locality, **C)
    def run(img, p):
        pair = get_pair(img, p)
        res = runner(pair, p)
        res.notes = pair["notes"] + res.notes
        return res
    return run


# ---------------------------------------------------------------------- 1
def _r_detect(pair, p):
    A, B = pair["A"], pair["B"]; a = analyse_pair(pair, p, need_H=False); va, vb = draw_kps(A, a["kA"]), draw_kps(B, a["kB"]); out = pair_image(va, vb)
    return Result(out, [STAGE_PAIR(pair), image_stage("a", "Keypoints in A", va, f"{len(a['kA'])} keypoints."), image_stage("b", "Keypoints in B", vb, f"{len(a['kB'])} keypoints."),
                        image_stage("result", "Keypoints in both views", out, "Circles show scale; lines show orientation.")], {"keypoints_A": len(a["kA"]), "keypoints_B": len(a["kB"]), "detector": p["detector"], "view_A_size": [A.shape[1], A.shape[0]], "view_B_size": [B.shape[1], B.shape[0]]})
_stitch_algo("stitching_feature_detection", params=[DET, NF], runner=_r_detect, locality="Local per keypoint (each described by a patch around it).",
             what="Stitching starts by finding distinctive points - corners and blobs - that can be recognised again in the other photo. Here keypoints are detected in both views.",
             how=["Detect keypoints (ORB or SIFT) in each view.", "Each keypoint carries a location, a scale and an orientation.", "Compute a descriptor for every keypoint so it can be compared across images."],
             equations=[("Binary descriptor (ORB)", r"\tau(p;a,b)=\mathbb 1[I(a)<I(b)]"), ("DoG extrema (SIFT)", r"D(x,y,\sigma)=G(k\sigma)*I-G(\sigma)*I")], apps=["Panoramas", "Image registration"])


# ---------------------------------------------------------------------- 2
def _match_vis(pair, a, inl=None, maxn=80):
    A, B = pair["A"], pair["B"]; g = a["good"]
    if inl is None: return cv2.drawMatches(rgb_u8(B), a["kB"], rgb_u8(A), a["kA"], g[:maxn], None, matchColor=(87, 148, 122), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    ok = [m for m, i in zip(g, inl) if i][:maxn]; bad = [m for m, i in zip(g, inl) if not i][:40]
    v = cv2.drawMatches(rgb_u8(B), a["kB"], rgb_u8(A), a["kA"], ok, None, matchColor=(87, 148, 122), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return cv2.drawMatches(rgb_u8(B), a["kB"], rgb_u8(A), a["kA"], bad, v, matchColor=(169, 79, 53), flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG | cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)


def _truth_stats(pair, a, good):
    if pair["Ht"] is None or not good: return {}
    pb = np.float32([a["kB"][m.queryIdx].pt for m in good]); pa = np.float32([a["kA"][m.trainIdx].pt for m in good])
    e = np.linalg.norm(cv2.perspectiveTransform(pb[None], pair["Ht"])[0] - pa, axis=1)
    return {"matches_correct_pct_vs_true_transform": float(100 * (e < 3).mean()), "median_match_error_px_vs_truth": float(np.median(e))}


def _r_match(pair, p):
    a = analyse_pair(pair, p, need_H=False); v = _match_vis(pair, a)
    if not a["good"]: raise ParamError("No matches survived the ratio test. Raise the ratio or use SIFT.")
    dists = sorted(m.distance for m in a["good"])
    return Result(v, [STAGE_PAIR(pair), image_stage("result", "Matches B → A", v, "Lines join descriptors that are mutually similar and unambiguous (ratio test)."),
                      plot_stage("d", "Descriptor distance of accepted matches", np.arange(len(dists)), [("distance", dists)], "Smaller = more similar.", "line", "match rank", "distance")],
                  {"keypoints_A": len(a["kA"]), "keypoints_B": len(a["kB"]), "matches_after_ratio_test": len(a["good"]), **_truth_stats(pair, a, a["good"])})
_stitch_algo("stitching_feature_matching", params=[DET, RATIO, NF], runner=_r_match,
             what="Matching pairs each keypoint of view B with its most similar keypoint in view A. Lowe's ratio test discards ambiguous pairs where the best and second-best candidates are almost equally good.",
             how=["Compare every descriptor of B with every descriptor of A.", "Find the two nearest neighbours of each.", "Keep the match only if best < ratio × second best."],
             equations=[("Distance", r"d_H(a,b)=\sum_i a_i\oplus b_i\ \ \text{or}\ \ \|a-b\|_2"), ("Ratio test", r"d_1<\rho\,d_2")], apps=["Panoramas", "Object recognition"])


# ---------------------------------------------------------------------- 3
def _r_h(pair, p):
    A, B = pair["A"], pair["B"]; a = analyse_pair(pair, p); H, inl = a["H"], a["inl"]
    v = _match_vis(pair, a, inl)
    proj = cv2.perspectiveTransform(a["ptsB"][None], H)[0]; err = np.linalg.norm(proj - a["ptsA"], axis=1)
    outline = rgb_u8(A).copy(); cB = cv2.perspectiveTransform(np.float32([[0, 0], [B.shape[1], 0], [B.shape[1], B.shape[0]], [0, B.shape[0]]])[None], H)[0]
    cv2.polylines(outline, [cB.astype(np.int32)], True, (201, 107, 66), 3, cv2.LINE_AA)
    hist, edges = np.histogram(np.minimum(err[inl], p["thr"]), bins=20)
    st = [STAGE_PAIR(pair), image_stage("matches", "Inliers (green) and outliers (red)", v, f"{int(inl.sum())} of {len(inl)} matches agree with the model."),
          matrix_stage("H", "Estimated homography H (B → A)", H / H[2, 2], "Maps a point of B to the same scene point in A.", None, ".5f"),
          image_stage("result", "Outline of B projected into A", outline, "Orange = where B falls inside A's frame."),
          plot_stage("err", "Reprojection error of inliers", (edges[:-1] + edges[1:]) / 2, [("matches", hist)], "Pixels between the projected point and its match.", "bar", "error (px)", "count")]
    vals = {"matches": len(inl), "inliers": int(inl.sum()), "inlier_ratio": float(inl.mean()), "mean_inlier_error_px": float(err[inl].mean())}
    if pair["Ht"] is not None:
        st.append(matrix_stage("Ht", "TRUE homography of the simulation", pair["Ht"] / pair["Ht"][2, 2], "Known by construction.", None, ".5f"))
        vals["max_corner_error_px_vs_true_homography"] = corner_error(H, pair["Ht"], (B.shape[1], B.shape[0]))
    return Result(outline, st, vals)
_stitch_algo("homography_estimation", params=[DET, RATIO, THR, NF], runner=_r_h,
             what="Given the matches, RANSAC fits a homography - the 3×3 matrix that moves points of view B onto view A - while ignoring wrong matches (outliers).",
             how=["Match features (as in the previous step).", "Repeatedly fit H from 4 random matches (DLT).", "Count inliers whose reprojection error is below the threshold.", "Keep the best model and refit it on all its inliers."],
             equations=[("Projective map", r"\begin{bmatrix}x'\\y'\\w\end{bmatrix}=H\begin{bmatrix}x\\y\\1\end{bmatrix}"), ("Inlier test", r"\|p_A-\pi(Hp_B)\|<\tau")], apps=["Panoramas", "Planar tracking"])


# ---------------------------------------------------------------------- 4
def _r_warp(pair, p):
    A, B = pair["A"], pair["B"]; a = analyse_pair(pair, p); wa, wb, ma, mb, T, cB = warp_both(A, B, a["H"])
    outl = rgb_u8(wa).copy(); cv2.polylines(outl, [(cB + T[:2, 2]).astype(np.int32)], True, (201, 107, 66), 3, cv2.LINE_AA)
    over = rgb_u8(wa).copy(); over[mb] = rgb_u8(wb)[mb]
    return Result(over, [STAGE_PAIR(pair), image_stage("a", "View A on the canvas", wa, "A is only translated so that nothing is cut off."), image_stage("b", "View B warped into A's frame", wb, "B resampled with H (bilinear)."),
                         image_stage("outline", "Frames on the canvas", outl, "Orange = B's frame after warping."), image_stage("result", "B pasted over A (no blending)", over, "Seams and exposure differences are still visible.")],
                  {"canvas_size": [int(wa.shape[1]), int(wa.shape[0])], "overlap_pixels": int((ma & mb).sum()), "inliers": int(a["inl"].sum())})
_stitch_algo("stitching_image_warping", params=[DET, RATIO, THR, NF], runner=_r_warp,
             what="Warping resamples view B with the estimated homography so that it lands in view A's coordinate frame on a larger shared canvas.",
             how=["Transform B's corners with H to find the needed canvas.", "Translate so all coordinates are positive.", "Resample B by inverse mapping with bilinear interpolation."],
             equations=[("Inverse mapping", r"B_w(x,y)=B\big(\pi(H^{-1}p)\big)")], apps=["Panoramas", "Mosaics"])


# ---------------------------------------------------------------------- 5/6
BL = P.sel("mode", "Blending", "feather", [("none", "None (paste B over A)"), ("average", "Average in overlap"), ("feather", "Feathering (distance weights)")], "How the overlap is combined.")


def _r_blend(pair, p, crop=False):
    A, B = pair["A"], pair["B"]; a = analyse_pair(pair, p); wa, wb, ma, mb, T, cB = warp_both(A, B, a["H"])
    out, wA, wB = blend(wa, wb, ma, mb, p["mode"]); both = ma & mb
    g1, g2 = luma_f(wa), luma_f(wb)
    mism = float(np.abs(g1[both] - g2[both]).mean()) if both.any() else 0.0
    gain = float(g1[both].mean() / max(g2[both].mean(), 1e-9)) if both.any() else 1.0
    st = [STAGE_PAIR(pair), image_stage("wa", "A on the canvas", wa, "Warped view A."), image_stage("wb", "B warped", wb, "Warped view B."), image_stage("w", "Weight of A (feather map)", u8(wA * 255), "White = take from A, black = take from B; the ramp hides the seam.")]
    vals = {"canvas_size": [int(out.shape[1]), int(out.shape[0])], "overlap_pixels": int(both.sum()), "mean_abs_difference_in_overlap_before_blending": mism, "brightness_ratio_A_over_B_in_overlap": gain, "blending": p["mode"]}
    if crop:
        valid = ma | mb; ys, xs = np.nonzero(valid); out = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        try:
            code, ref = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch([rgb_u8(A)[..., ::-1].copy(), rgb_u8(B)[..., ::-1].copy()])
            vals["opencv_stitcher_status"] = "ok" if code == 0 else f"failed (code {code})"; vals["opencv_stitcher_size"] = [int(ref.shape[1]), int(ref.shape[0])] if code == 0 else None
        except cv2.error:
            vals["opencv_stitcher_status"] = "error"
    st.append(image_stage("result", "Panorama" if crop else "Blended image", out, "Warped views combined in the overlap with the chosen blending."))
    return Result(out, st, vals)


def luma_f(x):
    return x.astype(np.float64) if x.ndim == 2 else 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


_stitch_algo("image_blending", params=[BL, DET, RATIO, THR, NF], runner=_r_blend,
             what="After warping, the two views overlap and may differ in exposure. Blending combines them so that the seam disappears: feathering weights each pixel by its distance to its own image border, so A fades out as B fades in.",
             how=["Warp both views onto the canvas and keep a validity mask for each.", "Weights: distance transform of each mask.", "Blend: (wA·A + wB·B) / (wA + wB)."],
             equations=[("Feathering", r"I=\frac{w_A I_A+w_B I_B}{w_A+w_B},\quad w=\operatorname{dist}(p,\partial\text{image})")], apps=["Panoramas", "Exposure matching"])
_stitch_algo("panorama_generation", params=[DET, RATIO, THR, NF, P.sel("mode", "Blending", "feather", [("none", "None"), ("average", "Average"), ("feather", "Feathering")], "Seam treatment.")], runner=lambda pair, p: _r_blend(pair, p, crop=True),
             what="The full pipeline: detect features, match them, estimate the homography with RANSAC, warp the second view, blend, and crop the empty border. The result is a wider image than either input.",
             how=["Detect and describe features.", "Match with the ratio test.", "Estimate H with RANSAC.", "Warp B into A's frame.", "Blend the overlap.", "Crop to the used area."],
             equations=[("Pipeline", r"I_{pano}=\operatorname{blend}\big(A,\ \operatorname{warp}(B;H)\big)")], apps=["Panorama photography", "Aerial mosaics"])
