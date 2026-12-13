"""Run an algorithm on a stored image, persist outputs, cache results."""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict

import numpy as np
from PIL import Image

from ..core import config
from ..core.image_store import ImageStore
from ..core.registry import registry


class ProcessingService:
    def __init__(self, store: ImageStore):
        self.store = store
        self._lock = threading.Lock()
        self._json: "OrderedDict[str, dict]" = OrderedDict()
        self._arrays: "OrderedDict[str, dict[str, np.ndarray]]" = OrderedDict()

    @staticmethod
    def result_id(algo_id: str, image_id: str, params: dict) -> str:
        blob = json.dumps([algo_id, image_id, params], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def process(self, algo_id: str, image_id: str, raw_params: dict) -> dict:
        impl = registry.get_impl(algo_id)
        params = impl.validate(raw_params)          # normalised -> stable cache key
        rid = self.result_id(algo_id, image_id, params)
        with self._lock:
            if rid in self._json and self._outputs_exist(rid):
                self._json.move_to_end(rid)
                return {**self._json[rid], "cache_hit": True}
        image = self.store.load(image_id)
        result = impl.run(image, self._with_arrays(impl, params))
        d = self.store.result_dir(rid)
        for name, arr in result["arrays"].items():
            Image.fromarray(arr).save(d / f"{name}.png", format="PNG", compress_level=3)
        payload = dict(result["data"])
        payload.update({
            "result_id": rid, "image_id": image_id, "cache_hit": False,
            "images": {"input": f"/api/images/{image_id}.png",
                       **{n: f"/api/results/{rid}/{n}.png" for n in result["arrays"]}},
            "input_record": self.store.record(image_id).to_dict(),
        })
        with self._lock:
            self._json[rid] = payload
            self._arrays[rid] = result["arrays"]
            while len(self._json) > config.RESULT_CACHE_SIZE:
                self._json.popitem(last=False)
            while len(self._arrays) > 8:
                self._arrays.popitem(last=False)
        return payload

    def _with_arrays(self, impl, params: dict) -> dict:
        """Load the extra images named by 'image' parameters (e.g. the second photo of a panorama)."""
        extra = {f"_arr_{d.id}": self.store.load(params[d.id]) for d in impl.meta.params if d.type == "image" and params.get(d.id)}
        return {**params, **extra} if extra else params

    def _outputs_exist(self, rid: str) -> bool:
        return (self.store.root / "results" / rid / "output.png").is_file()

    def output_array(self, algo_id: str, image_id: str, params: dict) -> np.ndarray | None:
        rid = self.result_id(algo_id, image_id, params)
        with self._lock:
            arrs = self._arrays.get(rid)
        return None if arrs is None else arrs["output"]

    def inspect(self, algo_id: str, image_id: str, raw_params: dict, x: int, y: int) -> dict:
        impl = registry.get_impl(algo_id)
        params = impl.validate(raw_params)
        image = self.store.load(image_id)
        return impl.inspect(image, self._with_arrays(impl, params), x, y, self.output_array(algo_id, image_id, params))

    def region(self, algo_id: str, image_id: str, raw_params: dict, x0: int, y0: int, w: int, h: int) -> dict:
        if w > config.MAX_REGION or h > config.MAX_REGION:
            from ..core.errors import ParamError
            raise ParamError(f"Region limited to {config.MAX_REGION}×{config.MAX_REGION} pixels.")
        impl = registry.get_impl(algo_id)
        params = impl.validate(raw_params)
        image = self.store.load(image_id)
        return impl.region(image, params, x0, y0, w, h, self.output_array(algo_id, image_id, params))

    def steps(self, algo_id: str, image_id: str, raw_params: dict, x0: int, y0: int, w: int, h: int) -> dict:
        impl = registry.get_impl(algo_id)
        params = impl.validate(raw_params)
        image = self.store.load(image_id)
        return impl.steps(image, self._with_arrays(impl, params), x0, y0, w, h, self.output_array(algo_id, image_id, params))
