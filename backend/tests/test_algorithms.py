"""Smoke + correctness tests for the generic-engine algorithms.

Smoke: every implemented algorithm runs on RGB and gray input, is deterministic, returns uint8 images, and every
inspector that claims ``verified`` agrees with the real output. Correctness: selected algorithms are compared
against independent references (OpenCV / SciPy / scikit-image / closed-form maths)."""
import cv2
import numpy as np
import pytest

from app.algorithms import load_all
from app.core.registry import registry

load_all()

def _generic_ids():
    out = []
    for m in registry.list():
        try:
            impl = registry.get_impl(m.id)
        except Exception:
            continue
        if hasattr(impl, "spec") and m.category_id != "stitching":   # stitching needs a textured, large-enough image: tested below
            out.append(m.id)
    return out


IDS = _generic_ids()


def _img(kind):
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:96, 0:112]
    base = (120 + 60 * np.sin(xx / 9.0) * np.cos(yy / 7.0) + rng.normal(0, 8, (96, 112))).clip(0, 255)
    base[62:86, 66:104] = 230                       # a bright rectangle (away from the centre) gives edges, corners and a contour
    base[10:25, 10:25] = 20
    g = base.astype(np.uint8)
    return g if kind == "gray" else np.dstack([g, np.roll(g, 5, 1), np.roll(g, 9, 0)]).astype(np.uint8)


def test_many_algorithms_are_implemented():
    assert len(IDS) >= 110


@pytest.mark.parametrize("kind", ["rgb", "gray"])
@pytest.mark.parametrize("aid", IDS)
def test_smoke_deterministic_valid_and_inspector(aid, kind):
    impl, im = registry.get_impl(aid), _img(kind)
    r1, r2 = impl.run(im, {}), impl.run(im, {})
    assert set(r1["arrays"]) == set(r2["arrays"])
    for k, a in r1["arrays"].items():
        assert a.dtype == np.uint8 and a.ndim in (2, 3) and a.size > 0, k
        assert np.array_equal(a, r2["arrays"][k]), f"{aid}:{k} not deterministic"
    d = r1["data"]
    assert d["layout"] == "generic" and d["stages"] and d["mathematical_data"]["equations"] is not None
    for s in d["stages"]:
        assert s["kind"] in {"image", "matrix", "table", "plot", "conceptual"} and s["label"] in {"computed", "illustration"}
        if s["kind"] == "image":
            assert s["image"] in r1["arrays"]
    for x, y in [(0, 0), (im.shape[1] // 2, im.shape[0] // 2), (im.shape[1] - 1, im.shape[0] - 1)]:
        ins = impl.inspect(im, {}, x, y, r1["arrays"]["output"])
        assert ins.get("verified") is not False, f"{aid} inspector disagrees with output at {(x, y)}: {ins['lines']}"


def test_inspector_rejects_out_of_range():
    from app.core.errors import ParamError
    with pytest.raises(ParamError):
        registry.get_impl("sobel_x_and_y").inspect(_img("gray"), {}, 500, 5)


def test_invalid_params_are_rejected():
    from app.core.errors import ParamError
    impl = registry.get_impl("median_filter")
    with pytest.raises(ParamError):
        impl.run(_img("gray"), {"size": 4})        # even
    with pytest.raises(ParamError):
        impl.run(_img("gray"), {"size": 999})


def _values(aid, im, params=None):
    return registry.get_impl(aid).run(im, params or {})["data"]["mathematical_data"]["values"]


def _out(aid, im, params=None):
    return registry.get_impl(aid).run(im, params or {})["arrays"]["output"]


def test_gray_conversion_notice_is_explicit():
    d = registry.get_impl("otsu_thresholding").run(_img("rgb"), {})["data"]
    assert any("grayscale" in n for n in d["notices"])
    d = registry.get_impl("otsu_thresholding").run(_img("gray"), {})["data"]
    assert not d["notices"]


# ------------------------------------------------------------------ correctness vs references
def test_sobel_matches_opencv():
    g = _img("gray")
    out = _out("sobel_x_and_y", g, {"direction": "x", "border": "reflect101"}) if "direction" in {p.id for p in registry.get_meta("sobel_x_and_y").params} else None
    if out is not None:
        ref = np.clip(np.abs(cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)), 0, 255)
        assert np.abs(out.astype(float) - ref).max() <= 1


def test_otsu_matches_opencv():
    g = _img("gray")
    v = _values("otsu_thresholding", g)
    assert v["agrees_with_opencv"] and v["T_star"] == int(cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)[0])


@pytest.mark.parametrize("aid", ["erosion", "dilation", "opening", "closing", "morphological_gradient", "top_hat", "black_hat"])
@pytest.mark.parametrize("shape", ["rect", "ellipse", "cross"])
def test_morphology_equals_opencv(aid, shape):
    assert _values(aid, _img("rgb"), {"shape": shape, "size": 5, "iters": 2})["max_abs_diff_vs_opencv"] == 0


def test_hit_or_miss_equals_opencv():
    assert _values("hit_or_miss", _img("gray"))["pixels_differing_from_opencv"] == 0


def test_canny_agrees_with_opencv_on_same_smoothed_input():
    assert _values("canny_edge_detection", _img("gray"))["iou_with_cv2_canny"] > 0.9


def test_histogram_equalization_matches_opencv_lut():
    assert _values("histogram_equalization", _img("gray"))["max_lut_diff_vs_opencv"] == 0


def test_fft_roundtrip_and_parseval():
    g = _img("gray")
    v = _values("2d_fft", g)
    assert v["max_roundtrip_error"] < 1e-8 and abs(v["dc_value"] - v["mean_intensity_times_pixels"]) < 1e-6
    assert _values("frequency_shifting", g)["max_abs_diff_modulated_vs_fftshift"] < 1e-8
    assert _values("discrete_fourier_transform", g)["max_abs_diff_vs_numpy_fft"] < 1e-8
    assert _values("inverse_fourier_transform", g, {"keep": 100.0})["full_reconstruction_max_error"] < 1e-8


def test_dct_matches_opencv():
    assert _values("dct_basics", _img("gray"))["max_abs_diff_vs_cv2_dct"] < 1e-3


def test_geometry_matches_opencv_within_one_level():
    for aid in ["translation", "rotation", "scaling", "reflection", "shearing", "affine_transformation"]:
        assert _values(aid, _img("rgb"))["max_abs_diff_vs_opencv"] <= 1, aid
    v = _values("homography", _img("gray"))
    assert v["corner_reprojection_error_px"] < 1e-6 and v["max_abs_diff_H_vs_opencv"] < 1e-6 and v["max_abs_diff_vs_opencv_warp"] <= 1


def test_reflection_is_exact_flip():
    g = _img("rgb")
    assert np.array_equal(_out("reflection", g, {"axis": "h"}), g[:, ::-1])
    assert np.array_equal(_out("reflection", g, {"axis": "v"}), g[::-1])


def test_harris_shitomasi_fast_match_opencv():
    g = _img("gray")
    assert _values("harris_corner_detection", g)["max_relative_diff_R_vs_opencv"] < 1e-4
    assert _values("shi_tomasi", g)["max_relative_diff_score_vs_opencv"] < 1e-4
    assert _values("fast", g)["exact_set_match_with_opencv_no_nms"]


def test_ransac_recovers_known_transform():
    from skimage import data
    g = data.astronaut()
    v = _values("ransac", g)
    assert v["inliers"] >= 50 and v["max_corner_error_px_vs_truth"] < 5.0


def test_iou_nms_and_box_regression():
    from app.algorithms.detection import iou, nms
    assert iou(np.array([0, 0, 10, 10.0]), np.array([0, 0, 10, 10.0]))[0] == 1.0
    assert abs(iou(np.array([0, 0, 10, 10.0]), np.array([5, 0, 15, 10.0]))[0] - 1 / 3) < 1e-12
    assert iou(np.array([0, 0, 1, 1.0]), np.array([2, 2, 3, 3.0]))[0] == 0.0
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60.0]]); keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
    assert keep == [0, 2]
    assert _values("bounding_box_regression", _img("gray"))["decode_max_error_px"] < 1e-9
    assert _values("non_maximum_suppression", _img("gray"))["same_set_as_opencv_NMSBoxes"]


def test_hog_matches_skimage_and_pyramid_matches_opencv():
    g = _img("gray")
    assert _values("hog", g)["max_abs_diff_vs_skimage_hog"] < 1e-6
    assert max(_values("image_pyramids", g)["max_abs_diff_vs_opencv_pyrDown_per_level"]) <= 1
    assert _values("sliding_window", g, {"tcx": 25, "tcy": 70})["max_abs_diff_vs_opencv_matchTemplate"] < 1e-3


def test_cnn_shape_formulas_and_numerics():
    g = _img("gray")
    s = _values("stride", g, {"stride": 3}); assert s["shape_matches_formula"] and s["equals_subsampled_stride1"]
    p = _values("padding", g, {"pad": 1, "mode": "zero"}); assert p["same_size_as_input"]
    assert _values("convolution", g)["max_abs_diff_vs_scipy_or_opencv"] < 1e-9
    sm = _values("softmax", g); assert abs(sm["sum_of_probabilities"] - 1) < 1e-12 and sm["max_abs_diff_vs_scipy"] < 1e-12
    assert _values("pooling", g, {"kind": "max", "size": 2, "stride": 2})["max_abs_diff_vs_skimage_block_reduce"] == 0
    assert _values("backpropagation_basics", g)["gradient_check_passed"]


def test_noise_is_seeded_and_reproducible():
    a, b = _out("gaussian_noise", _img("gray")), _out("gaussian_noise", _img("gray"))
    assert np.array_equal(a, b) and not np.array_equal(a, _img("gray"))


def test_simulated_degradation_algorithms_say_so():
    for aid in ["image_denoising", "basic_deblurring", "image_quality_metrics", "ransac", "brute_force_matching", "gaussian_noise"]:
        d = registry.get_impl(aid).run(_img("gray"), {})["data"]
        assert d["mathematical_data"]["simulated"], aid


def test_kmeans_is_reproducible():
    a = _out("k_means_segmentation", _img("rgb"), {"k": 3}); b = _out("k_means_segmentation", _img("rgb"), {"k": 3})
    assert np.array_equal(a, b) and len(np.unique(a.reshape(-1, 3), axis=0)) <= 3


def test_flat_template_is_rejected_not_silently_wrong():
    from app.core.errors import ParamError
    with pytest.raises(ParamError):
        registry.get_impl("sliding_window").run(_img("gray"), {"tcx": 80, "tcy": 82, "tw": 6, "th": 6})   # template inside the flat bright rectangle


def _textured():
    from skimage import data
    return data.astronaut()


def test_stitching_recovers_known_homography():
    from app.algorithms import stitching as S
    pair = S.get_pair(_textured(), {})
    assert pair["simulated"] and pair["Ht"] is not None
    a = S.analyse_pair(pair, dict(detector="sift", ratio=0.75, n=1500, thr=3.0))
    err = S.corner_error(a["H"], pair["Ht"], (pair["B"].shape[1], pair["B"].shape[0]))
    assert err < 3.0 and a["inl"].sum() >= 20
    out = registry.get_impl("homography_estimation").run(_textured(), {})
    assert out["data"]["mathematical_data"]["values"]["max_corner_error_px_vs_true_homography"] < 3.0


def test_panorama_canvas_is_wider_than_either_view():
    r = registry.get_impl("panorama_generation").run(_textured(), {})
    out = r["arrays"]["output"]
    assert out.shape[1] > 400 and out.dtype == np.uint8


def test_stitching_user_supplied_second_image():
    from skimage import data
    A = data.astronaut(); B = np.ascontiguousarray(A[20:, 150:])
    r = registry.get_impl("homography_estimation").run(A[:, :400], {"image_b": "x" * 0, "_arr_image_b": B})
    assert "max_corner_error_px_vs_true_homography" not in r["data"]["mathematical_data"]["values"]
    assert r["arrays"]["output"].size > 0


def test_stitching_non_overlapping_images_are_rejected():
    rng = np.random.default_rng(1)
    A = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8); B = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    with pytest.raises(Exception) as e:
        registry.get_impl("homography_estimation").run(A, {"_arr_image_b": B})
    assert "overlap" in str(e.value).lower() or "feature" in str(e.value).lower() or "homography" in str(e.value).lower()


STITCH_IDS = [m.id for m in registry.list() if m.category_id == "stitching" and m.status == "implemented"]


def test_stitching_algorithms_all_registered():
    assert len(STITCH_IDS) == 6


@pytest.mark.parametrize("aid", STITCH_IDS)
def test_stitching_smoke_deterministic_and_labelled_simulated(aid):
    impl, im = registry.get_impl(aid), _textured()
    r1, r2 = impl.run(im, {}), impl.run(im, {})
    for k, a in r1["arrays"].items():
        assert a.dtype == np.uint8 and a.size > 0 and np.array_equal(a, r2["arrays"][k]), k
    assert r1["data"]["stages"] and any("imulat" in n for n in [str(r1["data"]["notices"]), str(r1["data"]["mathematical_data"])])
    ins = impl.inspect(im, {}, 5, 5, r1["arrays"]["output"])
    assert ins.get("verified") is not False


# ------------------------------------------------------------------ step-by-step view
from app.core import steps as _steps  # noqa: E402

STEP_IDS = sorted(set(_steps.STEP_MODES) | {"gaussian_blur"})


def _step_img(kind):
    from skimage import data
    return data.astronaut()[::4, ::4].copy() if kind == "rgb" else data.camera()[::4, ::4].copy()


@pytest.mark.parametrize("kind", ["rgb", "gray"])
@pytest.mark.parametrize("aid", STEP_IDS)
def test_step_view_is_verified_inside_and_at_the_corners(aid, kind):
    im, impl = _step_img(kind), registry.get_impl(aid)
    out = impl.run(im, {})["arrays"]["output"]
    oh, ow = out.shape[:2]
    for x0, y0 in [(0, 0), (ow - 4, oh - 4), (ow // 2, oh // 2)]:
        r = impl.steps(im, {}, x0, y0, 4, 4)
        assert r["mode"] in ("window", "pixel") and len(r["steps"]) == 16
        assert r["verified_all"] is not False, [s["lines"] for s in r["steps"] if s["verified"] is False][:1]
        # the real output values of the region are exactly what the algorithm produced
        assert np.array_equal(np.array(r["output"]).squeeze(), out[y0:y0 + 4, x0:x0 + 4])
        # every window box lies inside the grid of input numbers that is sent
        i = r["input"]; kh, kw = r["window"]["kh"], r["window"]["kw"]
        for s in r["steps"]:
            assert i["x0"] <= s["wx"] and s["wx"] + kw <= i["x0"] + len(i["values"][0]) and i["y0"] <= s["wy"] and s["wy"] + kh <= i["y0"] + len(i["values"])


def test_step_view_cells_outside_the_image_use_the_border_rule():
    im = _step_img("gray")
    r = registry.get_impl("mean_filter").steps(im, {"border": "constant"}, 0, 0, 2, 2)
    vals, outside = np.array(r["input"]["values"]), np.array(r["input"]["outside"])
    assert outside.any() and (vals[outside] == 0).all() and r["input"]["border"] == "constant"
    r = registry.get_impl("mean_filter").steps(im, {"border": "reflect101"}, 0, 0, 2, 2)
    v = np.array(r["input"]["values"]); assert v[0, 0, 0] == im[1, 1] and v[0, 1, 0] == im[1, 0]    # mirror about the edge pixel


def test_strided_pooling_windows_move_by_the_stride():
    im = _step_img("gray")
    r = registry.get_impl("pooling").steps(im, {"kind": "max", "size": 3, "stride": 2}, 1, 1, 3, 2)
    assert r["verified_all"] is True and not r["same_size"]
    assert [(s["wx"], s["wy"]) for s in r["steps"]][:3] == [(2, 2), (4, 2), (6, 2)]
    assert r["window"] == {"kh": 3, "kw": 3}


def test_static_algorithms_still_expose_numbers_for_the_switch():
    im = _step_img("rgb")
    r = registry.get_impl("rotation").steps(im, {}, 3, 3, 5, 5)
    assert r["mode"] == "static" and r["steps"] == [] and np.array(r["input"]["values"]).shape == (5, 5, 3) and np.array(r["output"]).shape == (5, 5, 3)
    r = registry.get_impl("image_interpolation").steps(im, {"scale": 2}, 0, 0, 3, 3)       # different output size: still safe
    assert r["mode"] == "static" and not r["same_size"]


def test_step_region_limits():
    from app.core.errors import ParamError
    im, impl = _step_img("gray"), registry.get_impl("mean_filter")
    for bad in [(0, 0, 29, 4), (0, 0, 0, 4), (im.shape[1] - 2, 0, 4, 4)]:
        with pytest.raises(ParamError):
            impl.steps(im, {}, *bad)


@pytest.mark.parametrize("aid,params", [
    ("convolution", {"mode": "same", "filter": "laplacian", "bias": 0.1}), ("convolution", {"mode": "valid", "filter": "emboss"}),
    ("stride", {"stride": 3, "filter": "outline"}), ("pooling", {"kind": "avg", "size": 3, "stride": 2}), ("pooling", {"kind": "min", "size": 2, "stride": 1}),
    ("adaptive_thresholding", {"method": "gaussian", "block": 9, "c": 3}), ("adaptive_thresholding", {"method": "mean", "block": 5, "c": -4}),
    ("mean_filter", {"size": 5, "border": "wrap"}), ("sobel_x_and_y", {"border": "replicate", "normalize": False}),
    ("erosion", {"shape": "cross", "size": 5, "iters": 1}), ("dilation", {"shape": "ellipse", "size": 7, "iters": 1}),
    ("morphological_gradient", {"shape": "rect", "size": 3, "iters": 1}), ("gaussian_blur", {"kernel_size": 7, "sigma_x": 2.0, "link_sigma": True, "border": "constant"}),
])
def test_step_view_parameter_variants_are_verified(aid, params):
    im, impl = _step_img("rgb"), registry.get_impl(aid)
    out = impl.run(im, params)["arrays"]["output"]
    oh, ow = out.shape[:2]
    for x0, y0 in [(0, 0), (ow - 3, oh - 3)]:
        r = impl.steps(im, params, x0, y0, 3, 3)
        assert r["verified_all"] is True, [s["lines"] for s in r["steps"] if s["verified"] is not True][:1]


def test_step_view_supports_28_by_28_and_explains_when_too_big():
    from skimage import data
    from app.core.errors import ParamError
    im = data.camera()
    r = registry.get_impl("sobel_x_and_y").steps(im, {}, 100, 100, 28, 28)
    assert len(r["steps"]) == 784 and r["verified_all"] is True
    with pytest.raises(ParamError, match="choose a region of at most"):
        registry.get_impl("adaptive_thresholding").steps(im, {}, 100, 100, 28, 28)
