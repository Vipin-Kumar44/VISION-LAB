"""Declarative engine for algorithms with real intermediate results.

An algorithm is a plain function ``fn(img, p) -> Result`` plus a ``@algo`` declaration of its
parameters and teaching copy. The engine handles validation, input preparation (with explicit
notices), storing every image stage, change analysis, a generic pixel inspector and JSON safety,
so a new algorithm is typically 20-60 lines and automatically gets a full workspace.

Rules enforced here (scientific honesty):
  * every stage image must be a real uint8 array produced by the algorithm;
  * stages carry a ``label``: "computed" (a real array/number) or "illustration" (explanatory);
  * automatic input conversions are reported as notices, never silent.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .errors import ParamError
from .registry import AlgorithmImpl, AlgorithmMeta, ParamDef, ParamOption, registry, slugify

# ------------------------------------------------------------------ pixel helpers


def luma(img: np.ndarray) -> np.ndarray:
    """Float luminance (Y = 0.299R + 0.587G + 0.114B) of an RGB or gray uint8 image."""
    a = img.astype(np.float64)
    return a if a.ndim == 2 else 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def gray_u8(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def rgb_u8(img: np.ndarray) -> np.ndarray:
    return np.stack([img] * 3, axis=2) if img.ndim == 2 else img


def u8(x: np.ndarray) -> np.ndarray:
    """round half to even, clip to [0,255], uint8 - the platform's standard conversion."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def norm_u8(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Min-max scale a float map to uint8 for display. Returns (image, lo, hi)."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros(x.shape, np.uint8), lo, hi
    return u8((x - lo) / (hi - lo) * 255.0), lo, hi


def colormap(x: np.ndarray, cmap: int = cv2.COLORMAP_VIRIDIS) -> np.ndarray:
    """Pseudo-colour a uint8 scalar map (RGB out). Colour is only an encoding of the scalar value."""
    return cv2.cvtColor(cv2.applyColorMap(x, cmap), cv2.COLOR_BGR2RGB)


def side_by_side(*imgs: np.ndarray) -> np.ndarray:
    h = max(i.shape[0] for i in imgs)
    out = []
    for i in imgs:
        i = rgb_u8(i)
        pad = np.full((h - i.shape[0], i.shape[1], 3), 255, np.uint8)
        out.append(np.vstack([i, pad]))
    return np.hstack(out)


# --------------------------------------------------------------- stage / result


@dataclass
class Stage:
    id: str
    title: str
    kind: str  # image | matrix | table | plot | conceptual
    explanation: str
    image: Optional[np.ndarray] = None
    data: Any = None
    numbers: Optional[dict] = None
    label: str = "computed"  # computed | illustration


def image_stage(id: str, title: str, img: np.ndarray, explanation: str, numbers: dict | None = None, label: str = "computed") -> Stage:
    return Stage(id, title, "image", explanation, image=img, numbers=numbers, label=label)


def matrix_stage(id: str, title: str, m, explanation: str, numbers: dict | None = None, fmt: str = "g") -> Stage:
    return Stage(id, title, "matrix", explanation, data={"matrix": np.asarray(m).tolist(), "fmt": fmt}, numbers=numbers)


def table_stage(id: str, title: str, columns: list[str], rows: list[list], explanation: str, numbers: dict | None = None) -> Stage:
    return Stage(id, title, "table", explanation, data={"columns": columns, "rows": rows}, numbers=numbers)


def plot_stage(id: str, title: str, x, series: list[tuple[str, Any]], explanation: str, kind: str = "line",
               xlabel: str = "", ylabel: str = "", vlines: list[tuple[float, str]] | None = None, numbers: dict | None = None) -> Stage:
    return Stage(id, title, "plot", explanation, numbers=numbers, data={
        "x": np.asarray(x).tolist(), "series": [{"name": n, "y": np.asarray(y).tolist()} for n, y in series],
        "kind": kind, "xlabel": xlabel, "ylabel": ylabel, "vlines": [{"x": float(a), "label": b} for a, b in (vlines or [])]})


def note_stage(id: str, title: str, text: str) -> Stage:
    return Stage(id, title, "conceptual", text, label="illustration")


@dataclass
class Result:
    output: np.ndarray
    stages: list[Stage]
    values: dict = field(default_factory=dict)  # computed numbers shown in the maths section
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------- params


class P:
    @staticmethod
    def int(id, label, default, lo, hi, desc, step=1, odd=False) -> ParamDef:
        return ParamDef(id, label, "integer", default, desc, lo, hi, step, odd)

    @staticmethod
    def num(id, label, default, lo, hi, desc, step=0.1) -> ParamDef:
        return ParamDef(id, label, "number", default, desc, lo, hi, step)

    @staticmethod
    def sel(id, label, default, options: list[tuple[str, str]], desc) -> ParamDef:
        return ParamDef(id, label, "select", default, desc, options=[ParamOption(v, l) for v, l in options])

    @staticmethod
    def bool(id, label, default, desc) -> ParamDef:
        return ParamDef(id, label, "boolean", default, desc)

    @staticmethod
    def image(id, label, desc) -> ParamDef:
        return ParamDef(id, label, "image", "", desc)


def validate_against(defs: list[ParamDef], params: dict) -> dict:
    out = {}
    for d in defs:
        v = params.get(d.id, d.default)
        try:
            if d.type == "integer":
                if isinstance(v, bool) or (isinstance(v, float) and v != int(v)):
                    raise ValueError
                v = int(v)
            elif d.type == "number":
                v = float(v)
                if not math.isfinite(v):
                    raise ValueError
            elif d.type == "boolean":
                v = bool(v)
            elif d.type == "image":
                v = str(v or "")
                if v and not re.fullmatch(r"[0-9a-f]{32}|sample-[a-z0-9]{2,24}", v):
                    raise ParamError(f"{d.label}: not a valid image id.")
            else:
                v = str(v)
        except (TypeError, ValueError):
            raise ParamError(f"{d.label}: wrong type.")
        if d.type in ("integer", "number"):
            if d.min is not None and v < d.min or d.max is not None and v > d.max:
                raise ParamError(f"{d.label} must be between {d.min:g} and {d.max:g}.")
            if d.odd_only and v % 2 == 0:
                raise ParamError(f"{d.label} must be odd.")
        if d.type == "select" and v not in {o.value for o in d.options}:
            raise ParamError(f"{d.label}: choose one of {[o.value for o in d.options]}.")
        out[d.id] = v
    return out


# ------------------------------------------------------------- JSON + analysis


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _chan_names(a: np.ndarray) -> list[str]:
    return ["Gray"] if a.ndim == 2 else ["R", "G", "B"]


def _stack(a: np.ndarray) -> np.ndarray:
    return a[..., None] if a.ndim == 2 else a


def analyse(src: np.ndarray, out: np.ndarray, compare: bool) -> dict:
    """Generic before/after analysis. Pairwise metrics are computed only if shapes allow and are valid."""
    def stats(a):
        s = _stack(a).astype(np.float64)
        return [{"channel": n, "mean": float(s[..., c].mean()), "std": float(s[..., c].std()),
                 "min": int(s[..., c].min()), "max": int(s[..., c].max())} for c, n in enumerate(_chan_names(a))]

    def hist(a):
        s = _stack(a)
        return [np.bincount(s[..., c].ravel(), minlength=256).tolist() for c in range(s.shape[-1])]

    same_hw = src.shape[:2] == out.shape[:2]
    res: dict = {"stats_input": stats(src), "stats_output": stats(out), "stats_basis": "per channel",
                 "histogram_input": hist(src), "histogram_output": hist(out), "same_size": same_hw,
                 "channel_names_input": _chan_names(src), "channel_names_output": _chan_names(out), "difference": None}
    if same_hw and compare:
        a, b, basis = src, out, "RGB channels" if src.ndim == out.ndim == 3 else "gray"
        if src.ndim != out.ndim:
            a, b, basis = gray_u8(src), gray_u8(out), "luminance (the two images have different channel counts)"
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        mse = float((d ** 2).mean())
        win = min(7, a.shape[0], a.shape[1])
        win -= 1 - win % 2
        ssim = float(structural_similarity(a, b, data_range=255, win_size=win, channel_axis=2 if a.ndim == 3 else None))
        dmax = float(d.max())
        dd = d if d.ndim == 2 else d.max(axis=2)
        res["difference"] = {
            "mean_abs_difference": float(d.mean()), "max_abs_difference": dmax, "rmse": math.sqrt(mse),
            "psnr_db": None if mse == 0 else float(10 * math.log10(255.0 ** 2 / mse)), "ssim": ssim, "ssim_window": win,
            "changed_pixel_fraction": float((dd > 0).mean()), "difference_gain": 255.0 / dmax if dmax > 0 else 1.0,
            "basis": basis, "reference": "input image (original)"}
    return res


# --------------------------------------------------------------------- engine


@dataclass
class Spec:
    id: str
    params: list[ParamDef]
    what: str
    how: list[str]
    equations: list[tuple[str, str]]
    applications: list[str]
    locality: str
    requires: str = "any"          # any | gray | binary | color
    compare: bool = True           # pairwise metrics (PSNR/SSIM/...) meaningful?
    inspect: Optional[Callable] = None
    deep: list[str] = field(default_factory=list)
    limitation: str = ""
    name: str = ""
    category: str = ""
    difficulty: str = ""
    summary: str = ""
    concept: str = ""
    simulated: str = ""            # non-empty => demonstration uses a simulated second view / degraded copy


def prepare(img: np.ndarray, requires: str, notices: list[str]) -> np.ndarray:
    if requires in ("gray", "binary") and img.ndim == 3:
        notices.append("This algorithm works on one channel, so the colour image was first converted to grayscale: Y = 0.299R + 0.587G + 0.114B.")
        img = gray_u8(img)
    if requires == "binary":
        t, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        notices.append(f"This algorithm needs a binary image, so the grayscale image was thresholded with Otsu's method (T = {t:.0f}).")
    if requires == "color" and img.ndim == 2:
        notices.append("This algorithm needs a colour image; the grayscale input was replicated into three identical channels.")
        img = rgb_u8(img)
    return img


class GenericImpl(AlgorithmImpl):
    def __init__(self, meta: AlgorithmMeta, spec: Spec, fn: Callable[[np.ndarray, dict], Result]):
        self.meta, self.spec, self.fn = meta, spec, fn

    def validate(self, params: dict) -> dict:
        return validate_against(self.meta.params, params)

    def run(self, image: np.ndarray, params: dict) -> dict:
        p = self.validate(params)
        for k, v in params.items():          # arrays of user-chosen extra images, injected by the service (not user input)
            if k.startswith("_arr_"):
                p[k] = v
        notices: list[str] = []
        t0 = time.perf_counter()
        src = prepare(image, self.spec.requires, notices)
        res = self.fn(src, p)
        elapsed = (time.perf_counter() - t0) * 1000.0
        out = res.output
        assert out.dtype == np.uint8 and out.ndim in (2, 3), f"{self.meta.id}: output must be uint8 (H,W[,3])"
        arrays: dict[str, np.ndarray] = {"output": out}
        stages = []
        for s in res.stages:
            key = None
            if s.image is not None:
                assert s.image.dtype == np.uint8, f"{self.meta.id}/{s.id}: stage image must be uint8"
                key = f"stage_{slugify(s.id)}"
                arrays[key] = s.image
            stages.append({"id": s.id, "title": s.title, "kind": s.kind, "explanation": s.explanation, "image": key,
                           "data": jsonable(s.data), "numbers": jsonable(s.numbers), "label": s.label,
                           "size": [int(s.image.shape[1]), int(s.image.shape[0])] if s.image is not None else None})
        analysis = analyse(image, out, self.spec.compare)
        if analysis["difference"]:
            d = np.abs(image.astype(np.float64) - out.astype(np.float64)) if image.ndim == out.ndim else np.abs(
                gray_u8(image).astype(np.float64) - gray_u8(out).astype(np.float64))
            d = d if d.ndim == 2 else d.max(axis=2)
            arrays["difference"] = u8(d * analysis["difference"]["difference_gain"])
        sp = self.spec
        return {"arrays": arrays, "data": jsonable({
            "layout": "generic", "algorithm": self.meta.id, "parameters": p, "notices": notices + res.notes,
            "input_metadata": {"width": image.shape[1], "height": image.shape[0], "channels": 1 if image.ndim == 2 else 3,
                               "dtype": "uint8", "channel_names": _chan_names(image)},
            "output_metadata": {"width": out.shape[1], "height": out.shape[0], "channels": 1 if out.ndim == 2 else 3, "dtype": "uint8"},
            "stages": stages,
            "mathematical_data": {"equations": [{"title": t, "tex": x} for t, x in sp.equations], "values": res.values,
                                  "locality": sp.locality, "simulated": sp.simulated},
            "change_analysis": analysis, "metrics": {"processing_time_ms": elapsed}, "processing_time_ms": elapsed})}

    def steps(self, image: np.ndarray, params: dict, x0: int, y0: int, w: int, h: int, output: np.ndarray | None = None) -> dict:
        from .steps import build_steps
        p = self.validate(params)
        for k, v in params.items():
            if k.startswith("_arr_"):
                p[k] = v
        notices: list[str] = []
        src = prepare(image, self.spec.requires, notices)
        if output is None:
            output = self.run(image, p)["arrays"]["output"]
        return jsonable(build_steps(algo_id=self.meta.id, src=src, out=output, params=p, inspect_fn=self.spec.inspect, x0=x0, y0=y0, w=w, h=h,
                                    border=p.get("border"), notices=notices))

    def inspect(self, image: np.ndarray, params: dict, x: int, y: int, output: np.ndarray | None = None) -> dict:
        p = self.validate(params)
        for k, v in params.items():
            if k.startswith("_arr_"):
                p[k] = v
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            raise ParamError(f"Pixel ({x}, {y}) is outside the {w}×{h} image.")
        notices: list[str] = []
        src = prepare(image, self.spec.requires, notices)
        if output is None:
            output = self.run(image, p)["arrays"]["output"]

        def patch(a, r=3):
            s = _stack(a)
            ys, xs = np.clip(np.arange(y - r, y + r + 1), 0, s.shape[0] - 1), np.clip(np.arange(x - r, x + r + 1), 0, s.shape[1] - 1)
            inside = [[bool(0 <= y + j < s.shape[0] and 0 <= x + i < s.shape[1]) for i in range(-r, r + 1)] for j in range(-r, r + 1)]
            return s[np.ix_(ys, xs)].astype(int).transpose(2, 0, 1).tolist(), inside

        same = output.shape[:2] == image.shape[:2]
        ip, inside = patch(src)
        d = {"x": x, "y": y, "layout": "generic", "channel_names_input": _chan_names(src),
             "input_pixel": _stack(src)[y, x].astype(int).tolist(), "input_patch": ip, "patch_inside": inside,
             "same_size": same, "dependency": self.spec.locality, "notices": notices, "lines": [], "tables": []}
        if same:
            op, _ = patch(output)
            d.update({"output_pixel": _stack(output)[y, x].astype(int).tolist(), "output_patch": op, "channel_names_output": _chan_names(output)})
        else:
            d["note"] = "The output has a different size, so there is no one-to-one output pixel for this input pixel."
        if self.spec.inspect:
            extra = self.spec.inspect(src, p, x, y, output)
            if extra:
                d["lines"], d["tables"] = extra.get("lines", []), extra.get("tables", [])
                d["verified"] = extra.get("verified")
        return jsonable(d)


def algo(id: str, *, params: list[ParamDef] | None = None, what: str, how: list[str], equations: list[tuple[str, str]] | None = None,
         applications: list[str] | None = None, locality: str = "", requires: str = "any", compare: bool = True,
         inspect: Callable | None = None, deep: list[str] | None = None, limitation: str = "", simulated: str = "",
         name: str | None = None, category: str | None = None, difficulty: str = "intermediate", summary: str | None = None,
         concept: str | None = None):
    """Register ``fn`` as the implementation of catalog entry ``id`` (or create the entry if it is new)."""

    def deco(fn: Callable[[np.ndarray, dict], Result]):
        try:
            meta = registry.get_meta(id)
        except KeyError:
            meta = AlgorithmMeta(id=id, name=name or id.replace("_", " ").title(), category_id=category or "enhancement",
                                 difficulty=difficulty, summary=summary or what, math_concept=concept or "")
        meta.params = params or []
        meta.applications = applications or []
        meta.input_types = ["RGB (8-bit)", "Grayscale (8-bit)"]
        meta.visualizations = ["image_pair", "stage_timeline", "pixel_inspector", "histogram", "stats_table", "equation"]
        meta.supports_pixel_inspector = True
        meta.supports_region_animation = False
        meta.metrics = ["mean", "std", "min", "max"] + (["mean_abs_difference", "rmse", "psnr", "ssim"] if compare else [])
        meta.content = {"layout": "generic", "tagline": meta.summary, "what": what, "how": how, "deep": deep or [],
                        "limitation": limitation, "limitations": limitation, "simulated": simulated, "requires": requires,
                        "locality": locality}
        spec = Spec(id, meta.params, what, how, equations or [], applications or [], locality, requires, compare, inspect,
                    deep or [], limitation, simulated=simulated)
        registry.register(GenericImpl(meta, spec, fn))
        return fn

    return deco
