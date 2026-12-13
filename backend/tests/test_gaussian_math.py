"""Known-value and consistency tests for the Gaussian Blur engine."""
import math

import numpy as np
import pytest
from scipy import ndimage

from app.algorithms.filtering.gaussian_blur import (
    GaussianBlur, ParamError, make_kernel, pad_image, source_index, validate_params)

g = GaussianBlur()


def test_kernel_sums_to_one_and_is_symmetric():
    for size, s in [(3, 0.5), (5, 1.0), (9, 2.5), (31, 7.0)]:
        K = make_kernel(size, s, s)["K"]
        assert K.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(K, K.T) and np.allclose(K, K[::-1, ::-1])
        assert K.argmax() == (size // 2) * size + size // 2


def test_kernel_matches_formula_by_hand():
    # 3x3, sigma=1: raw weights exp(-d2/2) / (2*pi); normalise by their sum.
    kd = make_kernel(3, 1.0, 1.0)
    raw = {0: 1.0, 1: math.exp(-0.5), 2: math.exp(-1.0)}  # by squared distance 0,1,2
    total = raw[0] + 4 * raw[1] + 4 * raw[2]
    K = kd["K"]
    assert K[1, 1] == pytest.approx(raw[0] / total, rel=1e-12)
    assert K[0, 1] == pytest.approx(raw[1] / total, rel=1e-12)
    assert K[0, 0] == pytest.approx(raw[2] / total, rel=1e-12)
    # raw_sum before normalisation = sum of 1/(2 pi s^2) * exp(...)
    assert kd["raw_sum"] == pytest.approx(total / (2 * math.pi), rel=1e-12)


def test_anisotropic_kernel_orientation():
    K = make_kernel(7, 3.0, 0.5)["K"]   # wide in x, narrow in y
    assert K[3, 6] > K[6, 3]            # same distance: x-neighbour weighs more


def test_known_3x3_output_value():
    img = np.zeros((5, 5), np.uint8)
    img[2, 2] = 255
    out = g.run(img, {"kernel_size": 3, "sigma_x": 1.0})["arrays"]["output"]
    K = make_kernel(3, 1, 1)["K"]
    assert out[2, 2] == int(np.rint(255 * K[1, 1]))
    assert out[2, 3] == int(np.rint(255 * K[1, 2]))


def test_constant_image_unchanged_every_border():
    img = np.full((9, 11, 3), 123, np.uint8)
    for border in ["reflect101", "replicate", "reflect", "wrap"]:
        out = g.run(img, {"kernel_size": 7, "sigma_x": 2.0, "border": border})["arrays"]["output"]
        assert (out == 123).all(), border


def test_constant_border_darkens_edges():
    img = np.full((9, 9), 200, np.uint8)
    out = g.run(img, {"kernel_size": 5, "sigma_x": 1.5, "border": "constant"})["arrays"]["output"]
    assert out[0, 0] < out[4, 4] == 200


@pytest.mark.parametrize("border,scipy_mode", [("reflect101", "mirror"), ("replicate", "nearest"),
                                               ("reflect", "reflect"), ("wrap", "wrap"), ("constant", "constant")])
def test_against_scipy_reference(rgb_image, border, scipy_mode):
    p = {"kernel_size": 7, "sigma_x": 1.7, "sigma_y": 1.7, "border": border}
    out = g.run(rgb_image, p)["arrays"]["output"]
    K = make_kernel(7, 1.7, 1.7)["K"]
    ref = np.stack([ndimage.correlate(rgb_image[:, :, c].astype(float), K, mode=scipy_mode, cval=0.0)
                    for c in range(3)], axis=2)
    ref = np.clip(np.rint(ref), 0, 255).astype(np.uint8)
    assert np.abs(out.astype(int) - ref.astype(int)).max() <= 1  # allow ties at .5
    assert (out != ref).mean() < 1e-4


@pytest.mark.parametrize("border", ["reflect101", "replicate", "reflect", "wrap", "constant"])
def test_source_index_agrees_with_numpy_pad(border):
    n, r = 5, 9  # pad wider than the image to test repeated reflection
    idx = np.arange(n, dtype=np.int64) + 1  # +1 so that 0 means "constant zero"
    padded = np.pad(idx, r, mode={"reflect101": "reflect", "replicate": "edge", "reflect": "symmetric",
                                  "wrap": "wrap", "constant": "constant"}[border])
    for k, v in enumerate(padded):
        src = source_index(k - r, n, border)
        assert (src is None and v == 0) or (src is not None and src + 1 == v), (border, k)


def test_inspector_matches_output_for_every_pixel_rgb_and_gray(rgb_image, gray_image):
    for img in (rgb_image, gray_image):
        for border in ("reflect101", "constant", "wrap"):
            p = {"kernel_size": 5, "sigma_x": 1.3, "border": border}
            out = g.run(img, p)["arrays"]["output"]
            h, w = img.shape[:2]
            for y in range(h):
                for x in range(w):
                    ins = g.inspect(img, p, x, y, out)
                    assert ins["all_match"], (border, x, y)


def test_inspector_neighbourhood_is_the_real_window(rgb_image):
    p = {"kernel_size": 3, "sigma_x": 1.0}
    ins = g.inspect(rgb_image, p, 10, 12)
    win = np.array(ins["channels"][0]["neighborhood"])
    assert (win == rgb_image[11:14, 9:12, 0]).all()
    assert ins["padding_cells"] == 0
    corner = g.inspect(rgb_image, p, 0, 0)
    assert corner["padding_cells"] == 5 and corner["touches_border"]


def test_region_outputs_equal_full_output(rgb_image):
    p = {"kernel_size": 5, "sigma_x": 1.0}
    out = g.run(rgb_image, p)["arrays"]["output"]
    reg = g.region(rgb_image, p, 0, 0, 4, 4, out)
    assert (np.array(reg["output"]) == out[:4, :4, :]).all()
    assert np.allclose(np.rint(np.array(reg["weighted_sums"])), out[:4, :4, :], atol=1)


def test_change_analysis_values(rgb_image):
    r = g.run(rgb_image, {"kernel_size": 7, "sigma_x": 2.0})
    ca = r["data"]["change_analysis"]
    out = r["arrays"]["output"].astype(float)
    assert ca["difference"]["mean_abs_difference"] == pytest.approx(np.abs(out - rgb_image).mean())
    assert ca["difference"]["rmse"] == pytest.approx(math.sqrt(((out - rgb_image) ** 2).mean()))
    assert 0 <= ca["difference"]["ssim"] < 1
    assert ca["stats_output"][0]["std"] < ca["stats_input"][0]["std"]       # smoothing lowers variance
    assert ca["sharpness"]["edge_energy_ratio"] < 1
    assert sum(ca["histogram_input"][0]) == rgb_image.shape[0] * rgb_image.shape[1]


def test_identical_output_has_infinite_psnr_none():
    img = np.full((6, 6), 50, np.uint8)
    ca = g.run(img, {"kernel_size": 3, "sigma_x": 1.0})["data"]["change_analysis"]
    assert ca["difference"]["psnr_db"] is None and ca["difference"]["max_abs_difference"] == 0


def test_deterministic(rgb_image):
    a = g.run(rgb_image, {"kernel_size": 9, "sigma_x": 2.2})["arrays"]["output"]
    b = g.run(rgb_image, {"kernel_size": 9, "sigma_x": 2.2})["arrays"]["output"]
    assert (a == b).all()


def test_tiny_image_larger_than_kernel_radius():
    img = (np.arange(9, dtype=np.uint8) * 20).reshape(3, 3)
    out = g.run(img, {"kernel_size": 9, "sigma_x": 2.0, "border": "reflect101"})["arrays"]["output"]
    assert out.shape == (3, 3)
    ins = g.inspect(img, {"kernel_size": 9, "sigma_x": 2.0}, 1, 1, out)
    assert ins["all_match"]


@pytest.mark.parametrize("bad", [{"kernel_size": 4}, {"kernel_size": 1}, {"kernel_size": 33},
                                 {"sigma_x": 0}, {"sigma_x": 99}, {"sigma_x": float("nan")},
                                 {"border": "nope"}, {"kernel_size": "x"},
                                 {"link_sigma": False, "sigma_y": 0}])
def test_parameter_validation(bad):
    with pytest.raises(ParamError):
        validate_params(bad)


def test_link_sigma():
    assert validate_params({"sigma_x": 2.0, "sigma_y": 9.0})["sigma_y"] == 2.0
    assert validate_params({"sigma_x": 2.0, "sigma_y": 9.0, "link_sigma": False})["sigma_y"] == 9.0
