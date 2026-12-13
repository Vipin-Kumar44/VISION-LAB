"""Secure image intake and storage.

Security properties
-------------------
* The file *signature* (magic bytes) is checked - the filename is never trusted.
* Dimensions are read from the header and validated BEFORE pixels are decoded.
* Every stored image gets a server-generated random id; clients never supply paths.
* Ids are matched against a strict regex, so path traversal is impossible.
* Everything is re-encoded to a clean 8-bit PNG; the original bytes are discarded.
* Temp files older than RETENTION_SECONDS are deleted.
"""
from __future__ import annotations

import io
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from . import config

Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS * 4  # Pillow's own decompression-bomb guard

_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SAMPLE_RE = re.compile(r"^sample-[a-z0-9]{2,24}$")

_MAGIC = {
    "PNG": lambda b: b.startswith(b"\x89PNG\r\n\x1a\n"),
    "JPEG": lambda b: b.startswith(b"\xff\xd8\xff"),
    "BMP": lambda b: b.startswith(b"BM"),
    "WEBP": lambda b: b[:4] == b"RIFF" and b[8:12] == b"WEBP",
}


class ImageError(ValueError):
    """Raised for any rejected / unreadable image. Message is safe to show users."""


class ImageNotFound(ImageError):
    """The id is well-formed but no such (non-expired) image exists."""


@dataclass
class ImageRecord:
    id: str
    width: int
    height: int
    channels: int
    dtype: str
    source_format: str
    source_mode: str
    bit_depth_source: int
    size_bytes: int
    alpha_discarded: bool
    kind: str  # "upload" | "sample"
    name: str

    def to_dict(self) -> dict:
        return asdict(self)


class ImageStore:
    def __init__(self, root: Path | None = None, sample_dir: Path | None = None):
        self.root = Path(root or config.DATA_DIR)
        self.sample_dir = Path(sample_dir or config.SAMPLE_DIR)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        (self.root / "results").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._arrays: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._records: dict[str, ImageRecord] = {}

    # ------------------------------------------------------------------ paths
    def image_path(self, image_id: str) -> Path:
        if not self.valid_id(image_id):
            raise ImageError("Invalid image id.")
        if _SAMPLE_RE.match(image_id):
            p = self.sample_dir / f"{image_id[len('sample-'):]}.png"
        else:
            p = self.root / "images" / f"{image_id}.png"
        return p

    def result_dir(self, result_id: str) -> Path:
        if not _ID_RE.match(result_id):
            raise ImageError("Invalid result id.")
        d = self.root / "results" / result_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def valid_id(image_id: str) -> bool:
        return bool(_ID_RE.match(image_id) or _SAMPLE_RE.match(image_id))

    # --------------------------------------------------------------- intake
    def ingest(self, data: bytes, filename: str = "upload") -> ImageRecord:
        if len(data) == 0:
            raise ImageError("The file is empty.")
        if len(data) > config.MAX_UPLOAD_BYTES:
            raise ImageError(f"File too large (limit {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
        head = data[:16]
        fmt = next((name for name, test in _MAGIC.items() if test(head)), None)
        if fmt is None or fmt not in config.ALLOWED_FORMATS:
            raise ImageError("Unsupported file type. Allowed: PNG, JPEG, BMP, WEBP.")
        try:
            img = Image.open(io.BytesIO(data))
            if img.format != fmt:
                raise ImageError("File content does not match its signature.")
            w, h = img.size  # header only - nothing decoded yet
            self._check_dims(w, h)
            img.load()
        except ImageError:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ImageError("The image could not be decoded (corrupt or unsupported).") from exc

        arr, meta = self._normalise(img)
        image_id = uuid.uuid4().hex
        Image.fromarray(arr).save(self.root / "images" / f"{image_id}.png", format="PNG")
        rec = ImageRecord(
            id=image_id, width=w, height=h, channels=1 if arr.ndim == 2 else 3,
            dtype="uint8", source_format=fmt, source_mode=img.mode,
            bit_depth_source=meta["bits"], size_bytes=len(data),
            alpha_discarded=meta["alpha"], kind="upload", name=Path(filename).name[:80] or "upload",
        )
        with self._lock:
            self._records[image_id] = rec
        self.cleanup()
        return rec

    def add_derived(self, arr: np.ndarray, name: str) -> ImageRecord:
        """Store an algorithm output (uint8 gray/RGB) as a temporary image so it can feed the next pipeline step.
        The same dimension limits as uploads apply; there is no file to sniff because the bytes are ours."""
        if arr.dtype != np.uint8 or arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
            raise ImageError("Derived image must be uint8 gray or RGB.")
        h, w = arr.shape[:2]
        self._check_dims(w, h)
        image_id = uuid.uuid4().hex
        Image.fromarray(arr).save(self.root / "images" / f"{image_id}.png", format="PNG")
        rec = ImageRecord(id=image_id, width=w, height=h, channels=1 if arr.ndim == 2 else 3, dtype="uint8", source_format="PNG",
                          source_mode="L" if arr.ndim == 2 else "RGB", bit_depth_source=8, size_bytes=int(arr.nbytes), alpha_discarded=False,
                          kind="upload", name=name[:80])
        with self._lock:
            self._records[image_id] = rec
        return rec

    @staticmethod
    def _check_dims(w: int, h: int) -> None:
        if min(w, h) < config.MIN_SIDE:
            raise ImageError(f"Image too small (minimum {config.MIN_SIDE} px per side).")
        if max(w, h) > config.MAX_SIDE:
            raise ImageError(f"Image too large (maximum {config.MAX_SIDE} px per side).")
        if w * h > config.MAX_PIXELS:
            raise ImageError(f"Image has too many pixels (maximum {config.MAX_PIXELS:,}).")

    @staticmethod
    def _normalise(img: Image.Image) -> tuple[np.ndarray, dict]:
        """Convert any supported mode to uint8 gray (H,W) or RGB (H,W,3)."""
        alpha = False
        bits = 8
        mode = img.mode
        if mode in ("I;16", "I;16L", "I;16B", "I"):
            a = np.asarray(img).astype(np.float64)
            bits = 16
            return np.clip(np.rint(a / 257.0), 0, 255).astype(np.uint8), {"bits": bits, "alpha": False}
        if mode == "1":
            bits = 1
            return (np.asarray(img.convert("L"))).astype(np.uint8), {"bits": bits, "alpha": False}
        if mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            alpha = True
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, rgba).convert("RGB")
            return np.asarray(img, dtype=np.uint8).copy(), {"bits": bits, "alpha": alpha}
        if mode == "L":
            return np.asarray(img, dtype=np.uint8).copy(), {"bits": bits, "alpha": False}
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy(), {"bits": bits, "alpha": False}

    # ----------------------------------------------------------------- read
    def load(self, image_id: str) -> np.ndarray:
        with self._lock:
            if image_id in self._arrays:
                self._arrays.move_to_end(image_id)
                return self._arrays[image_id]
        p = self.image_path(image_id)
        if not p.is_file():
            raise ImageNotFound("Image not found (it may have expired). Please upload it again.")
        with Image.open(p) as img:
            arr = np.asarray(img.convert("L") if img.mode == "L" else img.convert("RGB"), dtype=np.uint8).copy()
        arr.setflags(write=False)
        with self._lock:
            self._arrays[image_id] = arr
            while len(self._arrays) > config.ARRAY_CACHE_SIZE:
                self._arrays.popitem(last=False)
        return arr

    def record(self, image_id: str) -> ImageRecord:
        with self._lock:
            if image_id in self._records:
                return self._records[image_id]
        arr = self.load(image_id)
        is_sample = bool(_SAMPLE_RE.match(image_id))
        rec = ImageRecord(
            id=image_id, width=arr.shape[1], height=arr.shape[0],
            channels=1 if arr.ndim == 2 else 3, dtype="uint8",
            source_format="PNG", source_mode="L" if arr.ndim == 2 else "RGB",
            bit_depth_source=8, size_bytes=self.image_path(image_id).stat().st_size,
            alpha_discarded=False, kind="sample" if is_sample else "upload",
            name=image_id[len("sample-"):] if is_sample else image_id[:8],
        )
        with self._lock:
            self._records[image_id] = rec
        return rec

    def list_samples(self) -> list[ImageRecord]:
        out = []
        if self.sample_dir.is_dir():
            for p in sorted(self.sample_dir.glob("*.png")):
                sid = f"sample-{p.stem}"
                if _SAMPLE_RE.match(sid):
                    out.append(self.record(sid))
        return out

    # -------------------------------------------------------------- cleanup
    def cleanup(self) -> int:
        """Delete expired temp files. Returns number of removed files/dirs."""
        cutoff = time.time() - config.RETENTION_SECONDS
        removed = 0
        for sub in ("images", "results"):
            base = self.root / sub
            if not base.is_dir():
                continue
            for p in base.iterdir():
                try:
                    if p.stat().st_mtime < cutoff:
                        if p.is_dir():
                            for q in p.iterdir():
                                q.unlink(missing_ok=True)
                            p.rmdir()
                        else:
                            p.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    continue
        return removed
