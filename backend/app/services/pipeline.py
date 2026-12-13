"""Pipelines: a chain of algorithms where each step receives exactly the image the previous step produced.

Every step is an ordinary ``ProcessingService.process`` call (same validation, caching and result storage as the
single-algorithm workspace), so a step can be opened afterwards in its own workspace with the same numbers.
Automatic input conversions (colour -> gray, gray -> binary) are reported per step; nothing is converted silently."""
from __future__ import annotations

import time

import numpy as np
from PIL import Image

from ..core.errors import ParamError
from ..core.image_store import ImageStore
from ..core.registry import registry
from .processing import ProcessingService

MAX_STEPS = 8


def _scalar_values(values: dict) -> dict:
    out = {}
    for k, v in (values or {}).items():
        if isinstance(v, (int, float, bool)) or v is None or (isinstance(v, str) and len(v) <= 30):   # keep prose out of the step summary
            out[k] = v
        if len(out) >= 12:
            break
    return out


class PipelineService:
    def __init__(self, store: ImageStore, processing: ProcessingService):
        self.store, self.processing = store, processing

    def run(self, image_id: str, steps: list[dict]) -> dict:
        if not 1 <= len(steps) <= MAX_STEPS:
            raise ParamError(f"A pipeline needs 1-{MAX_STEPS} steps.")
        for i, s in enumerate(steps):
            try:
                meta = registry.get_meta(str(s.get("algorithm", "")))
            except KeyError:
                raise ParamError(f"Step {i + 1}: unknown algorithm '{s.get('algorithm')}'.")
            if meta.status != "implemented":
                raise ParamError(f"Step {i + 1}: '{meta.name}' is planned and cannot run yet.")
        current = image_id
        rec0 = self.store.record(image_id)
        out_steps, t0 = [], time.perf_counter()
        for i, s in enumerate(steps):
            algo = s["algorithm"]
            try:
                payload = self.processing.process(algo, current, s.get("params") or {})
            except ParamError as e:
                raise ParamError(f"Step {i + 1} ({registry.get_meta(algo).name}): {e}")
            rid = payload["result_id"]
            arr = np.asarray(Image.open(self.store.root / "results" / rid / "output.png"))
            before = self.store.load(current)
            try:
                nxt = self.store.add_derived(arr, f"pipeline step {i + 1}: {registry.get_meta(algo).name}")
            except ValueError as e:
                raise ParamError(f"Step {i + 1} ({registry.get_meta(algo).name}) produced an image that cannot be passed on: {e}")
            change = None
            if before.shape[:2] == arr.shape[:2]:
                a = before if before.ndim == arr.ndim else (before if before.ndim == 2 else np.asarray(Image.fromarray(before).convert("L")))
                b = arr if before.ndim == arr.ndim else (arr if arr.ndim == 2 else np.asarray(Image.fromarray(arr).convert("L")))
                change = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean())
            md = payload.get("mathematical_data", {})
            out_steps.append({
                "index": i, "algorithm": algo, "name": registry.get_meta(algo).name, "parameters": payload.get("parameters", {}),
                "input_image_id": current, "output_image_id": nxt.id, "output_url": f"/api/images/{nxt.id}.png",
                "result_id": rid, "input_size": [int(before.shape[1]), int(before.shape[0])], "output_size": [int(arr.shape[1]), int(arr.shape[0])],
                "input_channels": 1 if before.ndim == 2 else 3, "output_channels": 1 if arr.ndim == 2 else 3,
                "notices": payload.get("notices", []), "simulated": md.get("simulated", ""), "values": _scalar_values(md.get("values", {})),
                "mean_abs_change_vs_input": change, "processing_time_ms": payload.get("processing_time_ms"),
            })
            current = nxt.id
        return {"input": {"image_id": image_id, "url": f"/api/images/{image_id}.png", "width": rec0.width, "height": rec0.height, "name": rec0.name},
                "steps": out_steps, "total_time_ms": (time.perf_counter() - t0) * 1000.0}
