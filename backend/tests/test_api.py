import io

import numpy as np
from PIL import Image

from .conftest import png_bytes


def upload(client, arr, name="a.png", ctype="image/png"):
    return client.post("/api/images", files={"file": (name, png_bytes(arr), ctype)})


def test_catalog_and_registry(client):
    h = client.get("/api/health").json()
    assert h["implemented"] > 100 and h["implemented"] < h["total"] and h["total"] > 150
    cats = client.get("/api/categories").json()
    assert len(cats) == 16 and sum(c["count"] for c in cats) == h["total"]
    algos = client.get("/api/algorithms", params={"q": "gaussian"}).json()
    assert any(a["id"] == "gaussian_blur" and a["status"] == "implemented" for a in algos)
    ids = [a["id"] for a in client.get("/api/algorithms").json()]
    assert len(ids) == len(set(ids))
    one = client.get("/api/algorithms/gaussian_blur").json()
    assert one["params"][0]["id"] == "kernel_size" and one["content"]["what"]
    assert client.get("/api/algorithms/does_not_exist").status_code == 404


def test_planned_algorithm_is_honestly_unavailable(client):
    sample = client.get("/api/samples").json()[0]["id"]
    r = client.post("/api/algorithms/yolo/process", json={"image_id": sample, "params": {}})
    assert r.status_code == 501 and "not implemented" in r.json()["detail"]


def test_upload_process_roundtrip_matches_output_image(client, rgb_image):
    rec = upload(client, rgb_image).json()
    assert rec["width"] == 37 and rec["height"] == 30 and rec["channels"] == 3
    body = {"image_id": rec["id"], "params": {"kernel_size": 5, "sigma_x": 1.4}}
    res = client.post("/api/algorithms/gaussian_blur/process", json=body).json()
    served = Image.open(io.BytesIO(client.get(res["images"]["output"]).content))
    assert (np.asarray(served) == np.asarray(Image.open(io.BytesIO(client.get(res["images"]["output"]).content)))).all()
    # the served PNG equals an independent recomputation
    from app.algorithms.filtering.gaussian_blur import GaussianBlur
    ref = GaussianBlur().run(rgb_image, body["params"])["arrays"]["output"]
    assert (np.asarray(served) == ref).all()
    assert res["kernel"]["size"] == 5 and abs(res["kernel"]["sum"] - 1) < 1e-12
    again = client.post("/api/algorithms/gaussian_blur/process", json=body).json()
    assert again["cache_hit"] and again["result_id"] == res["result_id"]


def test_inspect_matches_served_output_pixel(client, rgb_image):
    rec = upload(client, rgb_image).json()
    body = {"image_id": rec["id"], "params": {"kernel_size": 7, "sigma_x": 2.0, "border": "replicate"}}
    res = client.post("/api/algorithms/gaussian_blur/process", json=body).json()
    served = np.asarray(Image.open(io.BytesIO(client.get(res["images"]["output"]).content)))
    for (x, y) in [(0, 0), (36, 29), (18, 15), (0, 29)]:
        ins = client.post("/api/algorithms/gaussian_blur/inspect", json=body | {"x": x, "y": y}).json()
        assert ins["all_match"]
        for c, ch in enumerate(ins["channels"]):
            assert ch["output_pixel"] == int(served[y, x, c]) == ch["clipped"]


def test_region_endpoint_and_limits(client, rgb_image):
    rec = upload(client, rgb_image).json()
    body = {"image_id": rec["id"], "params": {}, "x0": 2, "y0": 3, "width": 4, "height": 4}
    r = client.post("/api/algorithms/gaussian_blur/region", json=body)
    assert r.status_code == 200 and len(r.json()["output"]) == 4
    assert client.post("/api/algorithms/gaussian_blur/region", json=body | {"width": 20}).status_code == 422
    assert client.post("/api/algorithms/gaussian_blur/region", json=body | {"x0": 40}).status_code == 422


def test_grayscale_upload(client, gray_image):
    rec = upload(client, gray_image).json()
    assert rec["channels"] == 1
    res = client.post("/api/algorithms/gaussian_blur/process", json={"image_id": rec["id"], "params": {}}).json()
    assert res["input_metadata"]["channel_names"] == ["Gray"]


def test_validation_errors(client, rgb_image):
    rec = upload(client, rgb_image).json()
    for params in ({"kernel_size": 4}, {"sigma_x": -1}, {"border": "x"}):
        r = client.post("/api/algorithms/gaussian_blur/process", json={"image_id": rec["id"], "params": params})
        assert r.status_code == 422
    inspect_oob = client.post("/api/algorithms/gaussian_blur/inspect",
                              json={"image_id": rec["id"], "params": {}, "x": 999, "y": 0})
    assert inspect_oob.status_code == 422


def test_missing_and_malformed_ids(client):
    assert client.post("/api/algorithms/gaussian_blur/process",
                       json={"image_id": "0" * 32, "params": {}}).status_code == 404
    for bad in ["../../etc/passwd", "..%2f..%2fsecret", "A" * 32, "sample-../x"]:
        r = client.post("/api/algorithms/gaussian_blur/process", json={"image_id": bad, "params": {}})
        assert r.status_code in (400, 404, 422), bad
    assert client.get("/api/images/..%2f..%2fx.png").status_code == 404
    assert client.get("/api/results/" + "0" * 32 + "/../output.png").status_code in (404, 422)


def test_upload_security(client):
    # not an image, but named .png
    r = client.post("/api/images", files={"file": ("evil.png", b"<?php echo 1; ?>", "image/png")})
    assert r.status_code == 400
    # empty
    assert client.post("/api/images", files={"file": ("e.png", b"", "image/png")}).status_code == 400
    # PNG signature but truncated/corrupt body
    good = png_bytes(np.zeros((10, 10, 3), np.uint8))
    assert client.post("/api/images", files={"file": ("c.png", good[:40], "image/png")}).status_code == 400
    # gif is not allowed
    buf = io.BytesIO(); Image.new("RGB", (8, 8)).save(buf, format="GIF")
    assert client.post("/api/images", files={"file": ("a.gif", buf.getvalue(), "image/gif")}).status_code == 400
    # too small
    assert upload(client, np.zeros((2, 2), np.uint8)).status_code == 400
    # too many pixels
    assert upload(client, np.zeros((2200, 2200), np.uint8)).status_code == 400
    # too large (bytes)
    assert client.post("/api/images", files={"file": ("big.png", b"\x89PNG\r\n\x1a\n" + b"0" * (11 * 1024 * 1024),
                                                      "image/png")}).status_code in (400, 413)


def test_rgba_is_composited_and_flagged(client):
    rgba = np.zeros((10, 10, 4), np.uint8)  # fully transparent -> white background
    r = client.post("/api/images", files={"file": ("t.png", png_bytes(rgba), "image/png")}).json()
    assert r["alpha_discarded"] is True and r["channels"] == 3
    served = np.asarray(Image.open(io.BytesIO(client.get(f"/api/images/{r['id']}.png").content)))
    assert (served == 255).all()


def test_samples_listed_and_processable(client):
    s = client.get("/api/samples").json()
    assert {x["id"] for x in s} == {"sample-noise", "sample-gray"}
    res = client.post("/api/algorithms/gaussian_blur/process", json={"image_id": "sample-noise", "params": {}})
    assert res.status_code == 200
    assert client.get("/api/images/sample-noise.png").status_code == 200


def test_cleanup_removes_expired(client, rgb_image, monkeypatch):
    import os, time
    from app.core import config
    rec = upload(client, rgb_image).json()
    store = client.app.state.store
    p = store.image_path(rec["id"])
    old = time.time() - config.RETENTION_SECONDS - 10
    os.utime(p, (old, old))
    assert store.cleanup() >= 1 and not p.exists()


# ---------------------------------------------------------------- generic-engine algorithms through the API
def test_generic_algorithm_full_api_roundtrip(client, rgb_image):
    rec = upload(client, rgb_image).json()
    r = client.post("/api/algorithms/sobel_x_and_y/process", json={"image_id": rec["id"], "params": {}})
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["layout"] == "generic" and res["stages"] and any("grayscale" in n for n in res["notices"])
    out = np.asarray(Image.open(io.BytesIO(client.get(res["images"]["output"]).content)))
    assert out.shape[:2] == (30, 37)
    for st in res["stages"]:
        if st["kind"] == "image":
            assert client.get(res["images"][st["image"]]).status_code == 200
    ins = client.post("/api/algorithms/sobel_x_and_y/inspect", json={"image_id": rec["id"], "params": {}, "x": 5, "y": 6}).json()
    assert ins["verified"] is True and ins["output_pixel"] is not None
    # cache: second identical call is a cache hit with the same result id
    r2 = client.post("/api/algorithms/sobel_x_and_y/process", json={"image_id": rec["id"], "params": {}}).json()
    assert r2["cache_hit"] and r2["result_id"] == res["result_id"]


def test_generic_validation_errors_are_400_or_422(client, rgb_image):
    rec = upload(client, rgb_image).json()
    r = client.post("/api/algorithms/median_filter/process", json={"image_id": rec["id"], "params": {"size": 4}})
    assert r.status_code in (400, 422)
    r = client.post("/api/algorithms/median_filter/process", json={"image_id": "../../etc/passwd", "params": {}})
    assert r.status_code in (400, 404, 422)


def test_output_size_changing_algorithm_has_no_pixel_pairing(client, rgb_image):
    rec = upload(client, rgb_image).json()
    ins = client.post("/api/algorithms/pooling/inspect", json={"image_id": rec["id"], "params": {}, "x": 3, "y": 3}).json()
    assert ins.get("same_size") is False and "note" in ins


# ---------------------------------------------------------------- pipelines
def test_pipeline_chains_outputs_and_reports_conversions(client, rgb_image):
    rec = upload(client, rgb_image).json()
    steps = [{"algorithm": "gaussian_blur", "params": {"kernel_size": 5}}, {"algorithm": "canny_edge_detection", "params": {"low": 20, "high": 60}},
             {"algorithm": "dilation", "params": {"size": 3}}]
    r = client.post("/api/pipeline/run", json={"image_id": rec["id"], "steps": steps})
    assert r.status_code == 200, r.text
    res = r.json()
    assert [s["algorithm"] for s in res["steps"]] == [s["algorithm"] for s in steps]
    assert res["steps"][0]["input_image_id"] == rec["id"]
    for a, b in zip(res["steps"], res["steps"][1:]):
        assert b["input_image_id"] == a["output_image_id"]          # each step gets the previous output
    assert any("grayscale" in n for n in res["steps"][1]["notices"])  # Canny needs gray: reported, not silent
    # the step output equals what the standalone process endpoint returns for the same input
    first_in = res["steps"][1]["input_image_id"]
    solo = client.post("/api/algorithms/canny_edge_detection/process", json={"image_id": first_in, "params": {"low": 20, "high": 60}}).json()
    assert solo["result_id"] == res["steps"][1]["result_id"]
    a = np.asarray(Image.open(io.BytesIO(client.get(res["steps"][2]["output_url"]).content)))
    assert a.shape == (30, 37)


def test_pipeline_validation(client, rgb_image):
    rec = upload(client, rgb_image).json()
    assert client.post("/api/pipeline/run", json={"image_id": rec["id"], "steps": []}).status_code == 422
    assert client.post("/api/pipeline/run", json={"image_id": rec["id"], "steps": [{"algorithm": "yolo"}]}).status_code == 422
    assert client.post("/api/pipeline/run", json={"image_id": rec["id"], "steps": [{"algorithm": "../x"}]}).status_code == 422
    assert client.post("/api/pipeline/run", json={"image_id": rec["id"], "steps": [{"algorithm": "median_filter", "params": {"size": 4}}]}).status_code == 422
    assert client.post("/api/pipeline/run", json={"image_id": rec["id"], "steps": [{"algorithm": "erosion"}] * 9}).status_code == 422
    assert client.post("/api/pipeline/run", json={"image_id": "0" * 32, "steps": [{"algorithm": "erosion"}]}).status_code == 404


def test_two_image_stitching_via_api(client):
    from skimage import data
    A = data.astronaut(); B = np.ascontiguousarray(A[10:, 160:])
    ia = upload(client, A[:, :400]).json()["id"]; ib = upload(client, B).json()["id"]
    r = client.post("/api/algorithms/homography_estimation/process", json={"image_id": ia, "params": {"image_b": ib}})
    assert r.status_code == 200, r.text
    meta = client.get("/api/algorithms/homography_estimation").json()
    assert any(p["id"] == "image_b" and p["type"] == "image" for p in meta["params"])
    sim = client.post("/api/algorithms/homography_estimation/process", json={"image_id": ia, "params": {}}).json()
    assert sim["mathematical_data"]["values"].get("max_corner_error_px_vs_true_homography") is not None
    assert r.json()["mathematical_data"]["values"].get("max_corner_error_px_vs_true_homography") is None


def test_invalid_second_image_id_is_422(client, rgb_image):
    ia = upload(client, rgb_image).json()["id"]
    r = client.post("/api/algorithms/homography_estimation/process", json={"image_id": ia, "params": {"image_b": "../etc/passwd"}})
    assert r.status_code == 422


def test_steps_endpoint_and_catalog_flag(client):
    sample = client.get("/api/samples").json()[0]["id"]
    meta = client.get("/api/algorithms/sobel_x_and_y").json()
    assert meta["step_mode"] == "window" and client.get("/api/algorithms/rotation").json()["step_mode"] == "static" and client.get("/api/algorithms/gaussian_blur").json()["step_mode"] == "window"
    r = client.post("/api/algorithms/sobel_x_and_y/steps", json={"image_id": sample, "params": {}, "x0": 10, "y0": 10, "width": 3, "height": 3})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["mode"] == "window" and len(d["steps"]) == 9 and d["verified_all"] is True and d["window"] == {"kh": 3, "kw": 3}
    # the output numbers equal the PNG served for the same parameters
    res = client.post("/api/algorithms/sobel_x_and_y/process", json={"image_id": sample, "params": {}}).json()
    png = np.asarray(Image.open(io.BytesIO(client.get(res["images"]["output"]).content)).convert("L"))
    assert np.array(d["output"]).squeeze().tolist() == png[10:13, 10:13].tolist()
    g = client.post("/api/algorithms/gaussian_blur/steps", json={"image_id": sample, "params": {}, "x0": 0, "y0": 0, "width": 4, "height": 4})
    assert g.status_code == 200 and g.json()["verified_all"] is True
    bad = client.post("/api/algorithms/sobel_x_and_y/steps", json={"image_id": sample, "params": {}, "x0": 0, "y0": 0, "width": 30, "height": 4})
    assert bad.status_code == 422
    assert client.post("/api/algorithms/yolo/steps", json={"image_id": sample, "params": {}, "x0": 0, "y0": 0, "width": 3, "height": 3}).status_code in (404, 501)
