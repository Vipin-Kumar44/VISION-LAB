import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app


@pytest.fixture()
def client(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    rng = np.random.default_rng(1)
    Image.fromarray((rng.random((32, 40, 3)) * 255).astype(np.uint8)).save(samples / "noise.png")
    Image.fromarray((rng.random((24, 24)) * 255).astype(np.uint8)).save(samples / "gray.png")
    app = create_app(tmp_path / "data", samples)
    with TestClient(app) as c:
        yield c


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def rgb_image():
    return (np.random.default_rng(7).random((30, 37, 3)) * 255).astype(np.uint8)


@pytest.fixture()
def gray_image():
    return (np.random.default_rng(8).random((21, 26)) * 255).astype(np.uint8)
