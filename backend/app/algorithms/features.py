"""Category I - feature detection, descriptors, matching and RANSAC.

Harris, Shi-Tomasi and FAST are implemented from the maths and cross-checked against OpenCV.
SIFT/ORB/FLANN use OpenCV's implementations (labelled). Matching and RANSAC need a second view: a clearly
labelled SIMULATED view is generated from the upload with a KNOWN transform, so estimated results can be
checked against ground truth."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

from ..core.generic import P, Result, algo, gray_u8, image_stage, matrix_stage, norm_u8, plot_stage, rgb_u8, table_stage, u8
from .geometry import dlt_homography

C = dict(category="feature_detection")
MAXSIDE = 1000


def shrink(img, maxside=MAXSIDE):
    h, w = img.shape[:2]
    s = min(1.0, maxside / max(h, w))
    if s < 1:
        return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s
    return img, 1.0


def _nms_peaks(R, thr, radius=3, maxn=500):
    mx = ndimage.maximum_filter(R, size=2 * radius + 1)
    ys, xs = np.nonzero((R == mx) & (R > thr))
    order = np.argsort(-R[ys, xs])[:maxn]
    return xs[order], ys[order]


def _draw(img, xs, ys, r=4, col=(201, 107, 66)):
    o = rgb_u8(img).copy()
    for x, y in zip(xs, ys):
        cv2.circle(o, (int(x), int(y)), r, col, 1, cv2.LINE_AA)
        cv2.circle(o, (int(x), int(y)), 1, (255, 255, 255), -1)
    return o


def structure_tensor(g, block, ksize_scale=True):
    """Gradients + box-summed products, scaled exactly like OpenCV's cornerEigenValsVecs for float input."""
    f = g.astype(np.float32) / 255.0 * 255.0   # keep the 0..255 scale; cv2 divides by 255 for 8-bit, we replicate below
    scale = 1.0 / (4.0 * block * 255.0)
    Ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64) * scale
    Iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64) * scale
    box = lambda a: ndimage.uniform_filter(a, size=block, mode="mirror") * block * block
    return Ix, Iy, box(Ix * Ix), box(Iy * Iy), box(Ix * Iy)


@algo("harris_corner_detection", requires="gray", compare=False, locality="Local: uses a block×block window around each pixel (then non-maximum suppression).", **C,
      params=[P.int("block", "Window size", 3, 2, 11, "Neighbourhood summed in the structure tensor."), P.num("k", "Harris k", 0.04, 0.01, 0.1, "Empirical constant, usually 0.04-0.06.", 0.01),
              P.num("rel", "Threshold (× max R)", 0.01, 0.0005, 0.5, "Corners need R above this fraction of the strongest response.", 0.005)],
      what="A corner is a point where the image changes strongly in every direction. Harris measures this with the structure tensor: two large eigenvalues mean a corner, one large means an edge, none means a flat area.",
      how=["Compute gradients Ix, Iy.", "Sum Ix², Iy², IxIy over a window to form the 2×2 matrix M.", "R = det(M) − k·trace(M)².", "Keep local maxima of R above a threshold."],
      equations=[("Structure tensor", r"M=\sum_{w}\begin{bmatrix}I_x^2&I_xI_y\\I_xI_y&I_y^2\end{bmatrix}"), ("Response", r"R=\det M-k\,(\operatorname{tr}M)^2=\lambda_1\lambda_2-k(\lambda_1+\lambda_2)^2")],
      applications=["Tracking", "Stitching", "Calibration"],
      limitation="Not scale-invariant: the same corner at a different zoom may be missed.")
def harris(img, p):
    Ix, Iy, Sxx, Syy, Sxy = structure_tensor(img, p["block"])
    R = (Sxx * Syy - Sxy ** 2) - p["k"] * (Sxx + Syy) ** 2
    ref = cv2.cornerHarris(img, p["block"], 3, p["k"]).astype(np.float64)
    xs, ys = _nms_peaks(R, p["rel"] * R.max())
    # R is negative on edges, large positive on corners
    Rn = norm_u8(np.sign(R) * np.log1p(np.abs(R) / (np.abs(R).max() + 1e-30) * 1e4))[0]
    err = float(np.abs(R - ref).max() / (np.abs(ref).max() + 1e-30))
    return Result(_draw(img, xs, ys), [image_stage("grad", "Gradient magnitude", norm_u8(np.hypot(Ix, Iy))[0], "Edges and corners both have strong gradients."), image_stage("R", "Harris response R (signed log scale)", Rn, "Bright = corner (R>0); dark = edge (R<0); mid-gray = flat."),
                                      image_stage("result", "Detected corners", _draw(img, xs, ys), f"{len(xs)} corners (local maxima of R above {p['rel']:g}·max R).")],
                  {"corners": len(xs), "max_R": float(R.max()), "min_R": float(R.min()), "max_relative_diff_R_vs_opencv": err})


@algo("shi_tomasi", requires="gray", compare=False, locality="Local: window-based structure tensor.", **C,
      params=[P.int("block", "Window size", 3, 2, 11, "Neighbourhood summed in the structure tensor."), P.int("n", "Max corners", 200, 5, 1000, "Strongest corners kept."), P.int("dist", "Min distance (px)", 8, 1, 50, "Minimum spacing between corners."), P.num("q", "Quality level", 0.02, 0.001, 0.5, "Fraction of the best corner's score required.", 0.005)],
      what="Shi-Tomasi ('good features to track') scores a point by the smaller eigenvalue of the structure tensor. If even the weaker direction changes strongly, the point is a stable corner.",
      how=["Compute the structure tensor M as in Harris.", "Score = λ_min(M) (closed form for a 2×2 matrix).", "Keep strong, well-separated local maxima."], equations=[("Score", r"R=\min(\lambda_1,\lambda_2)=\frac{a+c}{2}-\sqrt{\Big(\frac{a-c}{2}\Big)^2+b^2}"), ("with", r"M=\begin{bmatrix}a&b\\b&c\end{bmatrix}")],
      applications=["Feature tracking (KLT)", "SLAM"])
def shitomasi(img, p):
    _, _, a, c, b = structure_tensor(img, p["block"])
    R = (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b ** 2)
    ref = cv2.cornerMinEigenVal(img, p["block"], 3).astype(np.float64)
    order = np.argsort(-R.ravel()); thr = p["q"] * R.max(); pts = []
    taken = np.zeros(R.shape, bool); r = p["dist"]
    for idx in order[:200000]:
        if R.flat[idx] < thr or len(pts) >= p["n"]: break
        y, x = divmod(int(idx), R.shape[1])
        if not taken[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].any():
            pts.append((x, y)); taken[y, x] = True
    xs, ys = (np.array(t) for t in zip(*pts)) if pts else (np.array([]), np.array([]))
    gt = cv2.goodFeaturesToTrack(img, p["n"], p["q"], p["dist"], blockSize=p["block"])
    return Result(_draw(img, xs, ys), [image_stage("R", "λ_min map", norm_u8(np.sqrt(np.maximum(R, 0)))[0], "Bright where both gradient directions are strong."), image_stage("result", "Strongest corners", _draw(img, xs, ys), f"{len(xs)} corners with spacing ≥ {r}px.")],
                  {"corners": len(xs), "max_relative_diff_score_vs_opencv": float(np.abs(R - ref).max() / (np.abs(ref).max() + 1e-30)), "opencv_goodFeaturesToTrack_count": 0 if gt is None else int(len(gt))})


_CIRCLE = [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3), (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)]


def fast_score(g, t, n=9):
    """FAST segment test: n contiguous circle pixels all brighter than I+t or all darker than I-t."""
    h, w = g.shape; gi = g.astype(np.int16); pad = np.pad(gi, 3, mode="edge")
    ring = np.stack([pad[3 + dy:3 + dy + h, 3 + dx:3 + dx + w] for dx, dy in _CIRCLE])
    br, dk = ring > gi + t, ring < gi - t
    def run(m):
        mm = np.concatenate([m, m[:n - 1]], 0).astype(np.int16)
        cs = np.cumsum(np.concatenate([np.zeros((1,) + m.shape[1:], np.int16), mm], 0), 0)
        return ((cs[n:] - cs[:-n]) == n).any(0)
    ok = run(br) | run(dk)
    border = np.zeros_like(ok); border[3:-3, 3:-3] = True
    score = np.maximum(np.where(br, ring - gi - t, 0).sum(0), np.where(dk, gi - ring - t, 0).sum(0))
    return ok & border, score


@algo("fast", requires="gray", compare=False, locality="Local: only the 16 pixels on a radius-3 circle are examined.", **C,
      params=[P.int("t", "Threshold t", 20, 1, 100, "Minimum brightness difference."), P.bool("nms", "Non-maximum suppression", True, "Keep only the best corner in each 3×3 neighbourhood.")],
      what="FAST asks a quick question about 16 pixels on a small circle: are 9 or more consecutive ones all brighter, or all darker, than the centre by at least t? If yes, it is a corner. It is very fast.",
      how=["For each pixel compare 16 circle pixels with I(p) ± t.", "Look for a run of ≥ 9 contiguous brighter or darker pixels.", "Optionally keep the highest-scoring pixel per neighbourhood."], equations=[("Segment test", r"\exists\ \text{9 contiguous }x:\ I_x>I_p+t\ \ \text{or}\ \ I_x<I_p-t")],
      applications=["Real-time tracking", "SLAM front ends"], limitation="Not scale-invariant. The score used for NMS is the sum of absolute differences beyond t (OpenCV's differs slightly, so NMS results may vary).")
def fast(img, p):
    ok, score = fast_score(img, p["t"])
    keep = ok.copy()
    if p["nms"]:
        mx = ndimage.maximum_filter(np.where(ok, score, 0), size=3); keep = ok & (score >= mx)
    ys, xs = np.nonzero(keep)
    ref = cv2.FastFeatureDetector_create(p["t"], False, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16).detect(img)
    rset = {(int(k.pt[0]), int(k.pt[1])) for k in ref}; mine = {(int(x), int(y)) for x, y in zip(xs, ys)} if not p["nms"] else {(int(x), int(y)) for x, y in zip(*np.nonzero(ok)[::-1])}
    ring_demo = rgb_u8(img).copy()
    if len(xs):
        i = len(xs) // 2; cx, cy = int(xs[i]), int(ys[i])
        for dx, dy in _CIRCLE: cv2.circle(ring_demo, (cx + dx, cy + dy), 0, (201, 107, 66), -1)
    return Result(_draw(img, xs, ys, 3), [image_stage("test", "Pixels passing the segment test (before NMS)", (ok * 255).astype(np.uint8), f"{int(ok.sum())} pixels."), image_stage("result", "FAST corners", _draw(img, xs, ys, 3), f"{len(xs)} corners.")],
                  {"corners": int(len(xs)), "passing_segment_test": int(ok.sum()), "segment_test_pixels_vs_opencv_no_nms": len(rset), "exact_set_match_with_opencv_no_nms": bool(rset == {(int(x), int(y)) for x, y in zip(*np.nonzero(ok)[::-1])})})


def _kp_table(kps, des, n=12):
    return table_stage("kps", f"Strongest {min(n, len(kps))} keypoints", ["#", "x", "y", "size", "angle°", "response"], [[i + 1, f"{k.pt[0]:.1f}", f"{k.pt[1]:.1f}", f"{k.size:.1f}", f"{k.angle:.1f}", f"{k.response:.4g}"] for i, k in enumerate(sorted(kps, key=lambda k: -k.response)[:n])], "Location, scale (size) and dominant orientation of each keypoint.")


@algo("sift", requires="gray", compare=False, locality="Scale-space local: each keypoint uses a patch whose size grows with its scale.", **C,
      params=[P.int("n", "Max features", 300, 10, 2000, "Strongest keypoints kept."), P.num("contrast", "Contrast threshold", 0.04, 0.005, 0.2, "Rejects low-contrast keypoints.", 0.005)],
      what="SIFT finds blob-like keypoints that stay recognisable when the image is scaled or rotated, and describes each by a 128-number histogram of local gradient directions.",
      how=["Build a Gaussian scale space and difference-of-Gaussians (DoG).", "Keypoints = extrema in space and scale.", "Reject weak/edge-like points.", "Assign a dominant orientation.", "Describe the patch: 4×4 cells × 8 orientation bins = 128 numbers."],
      equations=[("DoG", r"D(x,y,\sigma)=G(x,y,k\sigma)*I-G(x,y,\sigma)*I"), ("Descriptor", r"d\in\mathbb R^{128}=4\times4\ \text{cells}\times 8\ \text{orientation bins}")], applications=["Object recognition", "Stitching", "3-D reconstruction"],
      limitation="Computed with OpenCV's SIFT implementation (not re-implemented here). Images larger than 1000 px are downscaled first.")
def sift(img, p):
    g, s = shrink(img); d = cv2.SIFT_create(nfeatures=p["n"], contrastThreshold=p["contrast"]); kps, des = d.detectAndCompute(g, None)
    vis = cv2.drawKeypoints(rgb_u8(g), kps, None, color=(201, 107, 66), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    st = [image_stage("result", "Keypoints (circle = scale, line = orientation)", vis, f"{len(kps)} keypoints."), _kp_table(kps, des)]
    if des is not None and len(des):
        k0 = int(np.argmax([k.response for k in kps])); st.append(matrix_stage("desc", "Strongest keypoint's descriptor (8 bins × 16 cells)", des[k0].reshape(16, 8), "Each row = one of 4×4 spatial cells; columns = gradient-direction bins.", None, ".0f"))
    return Result(vis, st, {"keypoints": len(kps), "descriptor_length": 128, "scale_factor_used": s}, ([f"Image downscaled by {s:.3f} for speed (max side {MAXSIDE}px)."] if s < 1 else []))


@algo("orb", requires="gray", compare=False, locality="Local: FAST corners on a pyramid + a 31×31 patch descriptor.", **C,
      params=[P.int("n", "Max features", 400, 10, 2000, "Strongest keypoints kept."), P.num("scale", "Pyramid scale factor", 1.2, 1.1, 2.0, "Ratio between pyramid levels.", 0.05), P.int("levels", "Pyramid levels", 8, 1, 12, "Number of scales.")],
      what="ORB is a fast alternative to SIFT: FAST corners on an image pyramid, an orientation from the patch's intensity centroid, and a 256-bit binary descriptor (BRIEF) compared by Hamming distance.",
      how=["Detect FAST corners at several scales and rank them with Harris.", "Orientation = angle of the intensity centroid.", "Descriptor: 256 pairwise intensity comparisons rotated by that angle.", "Match with Hamming distance."], equations=[("Orientation", r"\theta=\operatorname{atan2}(m_{01},m_{10}),\ m_{pq}=\sum x^py^qI(x,y)"), ("Binary test", r"\tau(p;a,b)=\begin{cases}1&I(a)<I(b)\\0&\text{else}\end{cases}")],
      applications=["Real-time SLAM", "Mobile matching"], limitation="Computed with OpenCV's ORB implementation. Images larger than 1000 px are downscaled first.")
def orb(img, p):
    g, s = shrink(img); d = cv2.ORB_create(nfeatures=p["n"], scaleFactor=p["scale"], nlevels=p["levels"]); kps, des = d.detectAndCompute(g, None)
    vis = cv2.drawKeypoints(rgb_u8(g), kps, None, color=(201, 107, 66), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    st = [image_stage("result", "ORB keypoints", vis, f"{len(kps)} keypoints."), _kp_table(kps, des)]
    if des is not None and len(des):
        k0 = int(np.argmax([k.response for k in kps])); bits = np.unpackbits(des[k0]).reshape(16, 16); st.append(matrix_stage("desc", "Strongest keypoint's 256-bit descriptor", bits, "Each bit is one pairwise brightness comparison.", None, "d"))
    return Result(vis, st, {"keypoints": len(kps), "descriptor_bits": 256, "scale_factor_used": s}, ([f"Image downscaled by {s:.3f} for speed (max side {MAXSIDE}px)."] if s < 1 else []))


# ------------------------------------------------------- simulated second view

VIEW = [P.num("angle", "Simulated rotation (°)", 15.0, -60, 60, "Rotation of the second view.", 1.0), P.num("scale", "Simulated scale", 1.2, 0.6, 1.8, "Zoom of the second view.", 0.05),
        P.int("tx", "Simulated shift X", 30, -150, 150, "Horizontal shift."), P.int("ty", "Simulated shift Y", 20, -150, 150, "Vertical shift.")]
SIM = "The second view is SIMULATED from your image with a known rotation/scale/shift. It plays the role of a second photo, and lets estimated results be checked against the true transform."


def make_view(g, p):
    h, w = g.shape[:2]; M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), p["angle"], p["scale"]); M[:, 2] += (p["tx"], p["ty"])
    H = np.vstack([M, [0, 0, 1.0]]); return cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR), H


def _detect(g, kind, n=800):
    if kind == "sift":
        return cv2.SIFT_create(nfeatures=n).detectAndCompute(g, None)
    return cv2.ORB_create(nfeatures=n).detectAndCompute(g, None)


def _match(d1, d2, kind, matcher, ratio):
    if matcher == "flann":
        cv2.setRNGSeed(0); np.random.seed(0)   # FLANN builds randomised trees: fix the seed so results are reproducible
        if kind == "sift":
            fl = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64)); knn = fl.knnMatch(d1, d2, k=2)
        else:
            fl = cv2.FlannBasedMatcher(dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1), dict(checks=64)); knn = [m for m in fl.knnMatch(d1, d2, k=2) if len(m) == 2]
    else:
        bf = cv2.BFMatcher(cv2.NORM_L2 if kind == "sift" else cv2.NORM_HAMMING); knn = bf.knnMatch(d1, d2, k=2)
    return [m for m, n in (x for x in knn if len(x) == 2) if m.distance < ratio * n.distance]


def _true_err(H, k1, k2, good):
    a = np.float32([k1[m.queryIdx].pt for m in good]); b = np.float32([k2[m.trainIdx].pt for m in good])
    proj = cv2.perspectiveTransform(a[None], H)[0]; return np.linalg.norm(proj - b, axis=1)


def _match_algo(id, kind, matcher, what, how, eq, apps, lim=""):
    @algo(id, requires="gray", compare=False, locality="Global search: each descriptor is compared with descriptors across the whole second image.", **C, simulated=SIM, limitation=lim,
          params=[P.num("ratio", "Lowe ratio", 0.75, 0.4, 0.95, "A match is kept if best distance < ratio × second-best.", 0.01)] + VIEW, what=what, how=how, equations=eq, applications=apps)
    def run(img, p):
        g, s = shrink(img, 800); g2, Ht = make_view(g, p)
        k1, d1 = _detect(g, kind); k2, d2 = _detect(g2, kind)
        if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
            return Result(rgb_u8(g), [image_stage("result", "Not enough keypoints", rgb_u8(g), "Too few features were found.")], {"matches": 0})
        good = _match(d1, d2, kind, matcher, p["ratio"]); err = _true_err(Ht, k1, k2, good) if good else np.array([])
        correct = err < 3.0
        vis = cv2.drawMatches(rgb_u8(g), k1, rgb_u8(g2), k2, [m for m, c in zip(good, correct) if c][:80], None, matchColor=(135, 148, 122), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        bad = [m for m, c in zip(good, correct) if not c][:40]
        vis = cv2.drawMatches(rgb_u8(g), k1, rgb_u8(g2), k2, bad, vis, matchColor=(169, 79, 53), flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG | cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        return Result(vis, [image_stage("view", "Simulated second view", rgb_u8(g2), f"Your image rotated {p['angle']:g}°, scaled ×{p['scale']:g}, shifted ({p['tx']}, {p['ty']})."),
                            image_stage("result", "Matches (green = geometrically correct, red = wrong)", vis, "Correctness is judged against the known simulated transform (error < 3 px)."),
                            plot_stage("hist", "Descriptor distance of accepted matches", np.arange(len(good)), [("distance", sorted(m.distance for m in good))], "Sorted distances; smaller = more similar.", "line", "match rank", "distance")],
                      {"keypoints_view1": len(k1), "keypoints_view2": len(k2), "matches_after_ratio_test": len(good), "correct_matches_pct": float(100 * correct.mean()) if len(good) else 0.0, "median_error_px": float(np.median(err)) if len(good) else None, "scale_factor_used": s},
                      ["Simulation: the second view was generated from your image with a known transform."] + ([f"Image downscaled by {s:.3f} for speed."] if s < 1 else []))
    return run


_match_algo("brute_force_matching", "orb", "bf", "Brute-force matching compares each descriptor in image 1 with every descriptor in image 2 and picks the closest. Lowe's ratio test discards ambiguous matches.",
            ["Detect ORB keypoints in both views.", "For each descriptor find the two nearest (Hamming distance).", "Keep it if best < ratio × second best."], [("Hamming distance", r"d_H(a,b)=\sum_i a_i\oplus b_i"), ("Ratio test", r"d_1<\rho\,d_2")], ["Image alignment", "Object recognition"])
_match_algo("flann_matching", "sift", "flann", "FLANN finds approximate nearest neighbours quickly using a KD-tree forest, which matters when there are thousands of 128-D SIFT descriptors.",
            ["Detect SIFT keypoints in both views.", "Build randomised KD-trees on view 2's descriptors.", "Query two nearest neighbours; apply the ratio test."], [("Euclidean distance", r"d(a,b)=\|a-b\|_2"), ("Ratio test", r"d_1<\rho\,d_2")], ["Large-scale matching"],
            "Approximate search can miss the true nearest neighbour; OpenCV's FLANN implementation is used.")


@algo("ransac", requires="gray", compare=False, locality="Global: estimates one transform from many scattered matches.", **C, simulated=SIM,
      params=[P.int("iters", "Iterations", 500, 10, 5000, "Random 4-point trials."), P.num("thr", "Inlier threshold (px)", 3.0, 0.5, 20.0, "Reprojection error allowed for an inlier.", 0.5), P.num("ratio", "Lowe ratio", 0.85, 0.5, 0.99, "Loose on purpose so outliers exist.", 0.01)] + VIEW,
      what="RANSAC estimates a transform from matches that contain wrong ones. It repeatedly fits a homography to 4 random matches, counts how many other matches agree (inliers) and keeps the best model.",
      how=["Match ORB features between the two views (some matches will be wrong).", "Repeat: pick 4 matches, solve the homography with DLT.", "Count matches with reprojection error < threshold.", "Keep the model with most inliers and refit on all its inliers."],
      equations=[("Trials needed", r"N=\frac{\log(1-p)}{\log\!\big(1-w^{4}\big)}"), ("Inlier test", r"\|x'_i-Hx_i\|<\tau")], applications=["Stitching", "Pose estimation", "Outlier removal"],
      limitation="The random generator is seeded, so results are reproducible. The estimate is validated against the simulation's true transform.")
def ransac(img, p):
    g, s = shrink(img, 800); g2, Ht = make_view(g, p)
    k1, d1 = _detect(g, "orb"); k2, d2 = _detect(g2, "orb")
    good = _match(d1, d2, "orb", "bf", p["ratio"]) if d1 is not None and d2 is not None and len(k1) > 4 and len(k2) > 4 else []
    if len(good) < 4:
        return Result(rgb_u8(g), [image_stage("result", "Too few matches", rgb_u8(g), "Fewer than 4 matches survived.")], {"matches": len(good)})
    a = np.float64([k1[m.queryIdx].pt for m in good]); b = np.float64([k2[m.trainIdx].pt for m in good])
    rng = np.random.default_rng(7); best, bestin, hist = None, np.zeros(len(a), bool), []
    for _ in range(p["iters"]):
        idx = rng.choice(len(a), 4, replace=False)
        try:
            H, _, S = dlt_homography(a[idx], b[idx])
            if S[-1] > 1e-6 and False: continue
            q = (H @ np.c_[a, np.ones(len(a))].T).T; pr = q[:, :2] / q[:, 2:3]
        except Exception:
            hist.append(hist[-1] if hist else 0); continue
        if not np.isfinite(pr).all():
            hist.append(hist[-1] if hist else 0); continue
        inl = np.linalg.norm(pr - b, axis=1) < p["thr"]
        if inl.sum() > bestin.sum(): best, bestin = H, inl
        hist.append(int(bestin.sum()))
    if best is None or bestin.sum() < 4:
        return Result(rgb_u8(g), [image_stage("result", "No consistent model", rgb_u8(g), "RANSAC found no model with ≥ 4 inliers.")], {"matches": len(good)})
    Hr, _ = cv2.findHomography(a[bestin], b[bestin], 0); Hr = Hr if Hr is not None and np.isfinite(Hr).all() else best
    cvH, cvmask = cv2.findHomography(a, b, cv2.RANSAC, p["thr"])   # may be None when OpenCV cannot find a model
    w_, h_ = g.shape[1], g.shape[0]; corners = np.float32([[0, 0], [w_, 0], [w_, h_], [0, h_]])[None]
    cerr = lambda H: float(np.linalg.norm(cv2.perspectiveTransform(corners, H)[0] - cv2.perspectiveTransform(corners, Ht)[0], axis=1).max())
    truth_inl = np.linalg.norm(cv2.perspectiveTransform(a[None].astype(np.float32), Ht)[0] - b, axis=1) < p["thr"]
    vis = cv2.drawMatches(rgb_u8(g), k1, rgb_u8(g2), k2, [m for m, i in zip(good, bestin) if i][:80], None, matchColor=(135, 148, 122), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    vis = cv2.drawMatches(rgb_u8(g), k1, rgb_u8(g2), k2, [m for m, i in zip(good, bestin) if not i][:40], vis, matchColor=(169, 79, 53), flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG | cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return Result(vis, [image_stage("result", "Inliers (green) and outliers (red)", vis, f"{int(bestin.sum())} of {len(good)} matches agree with the best model."),
                        plot_stage("conv", "Best inlier count vs iteration", np.arange(1, len(hist) + 1), [("inliers", hist)], "The best model improves quickly, then plateaus.", "line", "iteration", "inliers"),
                        matrix_stage("H", "Estimated homography (refit on inliers)", Hr / Hr[2, 2], "Maps view-1 points to view-2.", None, ".5f"), matrix_stage("Ht", "TRUE homography of the simulation", Ht, "Known by construction.", None, ".5f")],
                  {"matches": len(good), "inliers": int(bestin.sum()), "inlier_ratio": float(bestin.mean()), "max_corner_error_px_vs_truth": cerr(Hr), "opencv_RANSAC_max_corner_error_px": cerr(cvH) if cvH is not None else None, "opencv_inliers": int(cvmask.sum()) if cvmask is not None else None,
                   "truly_consistent_matches": int(truth_inl.sum()), "scale_factor_used": s}, ["Simulation: second view generated with a known transform; the estimate is compared with it."])
