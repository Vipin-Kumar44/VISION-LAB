"""Central configuration and hard limits for VisionLab.

All limits live here so security-relevant numbers are easy to audit.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# --- upload / image limits -------------------------------------------------
MAX_UPLOAD_BYTES = 10 * 1024 * 1024        # 10 MB per file
MAX_PIXELS = 3_000_000                      # width * height
MAX_SIDE = 4096                             # longest edge
MIN_SIDE = 3                                # smallest edge accepted
ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "WEBP"}

# --- processing limits -----------------------------------------------------
PROCESS_TIMEOUT_S = 30.0                    # per request
MAX_REGION = 8                              # max side of the animation region

# --- storage ---------------------------------------------------------------
DATA_DIR = Path(os.environ.get("VISIONLAB_DATA", Path(tempfile.gettempdir()) / "visionlab"))
RETENTION_SECONDS = 60 * 60                 # temp files deleted after 1 hour
RESULT_CACHE_SIZE = 32                      # cached JSON responses
ARRAY_CACHE_SIZE = 6                        # cached decoded arrays

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_DIR = Path(os.environ.get("VISIONLAB_SAMPLES", REPO_ROOT / "sample_images"))

CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
