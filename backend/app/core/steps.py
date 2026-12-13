"""Step-by-step ("watch it compute") view of a small region.

Everything shown is produced by the backend: the input numbers, the window that slides over them, the
per-position arithmetic (taken from each algorithm's own *independent recomputation*, the same one the pixel
inspector uses) and the real output values. ``verified`` says whether that recomputation reproduced the real
output at this position; it is never assumed.

Three modes:
* ``window`` - an output value is made from a k×k neighbourhood that slides one position at a time;
* ``pixel``  - an output value is made from the single input pixel at the same position (no neighbourhood);
* ``static`` - no sliding-window story applies (global/geometric/frequency algorithms): the view only shows
  the input and output numbers of the region, so the number/image switch still works.
"""
from __future__ import annotations

import numpy as np

from .errors import ParamError

MAX_SIDE = 28                 # output cells per side
MAX_NUMBERS = 600_000         # response-size guard (cells × table entries)

# Algorithms whose registered inspector is a faithful per-output-pixel recomputation of a window or a single pixel.
# (id -> declared mode). Anything not listed is "static".
STEP_MODES: dict[str, str] = {}
# Border handling used to *display* cells outside the image, keyed by the parameter name in the algorithm.
_NP_BORDER = {"reflect101": "reflect", "replicate": "edge", "reflect": "symmetric", "constant": "constant", "wrap": "wrap"}


# id -> hook(src, params, ox, oy, out) -> {lines, tables, verified[, window=[wx, wy, kh, kw], border]} for algorithms whose
# output cells do not line up with input pixels (strided windows) or that have no ordinary inspector.
STEP_HOOKS: dict[str, object] = {}


def declare(mode: str, *ids: str) -> None:
    for i in ids:
        STEP_MODES[i] = mode


def hook(mode: str, id: str):
    def deco(fn):
        STEP_MODES[id] = mode
        STEP_HOOKS[id] = fn
        return fn
    return deco


def _stack(a: np.ndarray) -> np.ndarray:
    return a[..., None] if a.ndim == 2 else a


def _names(a: np.ndarray) -> list[str]:
    return ["Gray"] if a.ndim == 2 else ["R", "G", "B"]


def _window_shape(tables: list[dict]) -> tuple[int, int]:
    """Size of the neighbourhood = the first matrix table the algorithm's inspector prints."""
    for t in tables or []:
        m = t.get("matrix")
        if m and isinstance(m, list) and m and isinstance(m[0], list):
            return len(m), len(m[0])
    return 1, 1


def build_steps(*, algo_id: str, src: np.ndarray, out: np.ndarray, params: dict, inspect_fn, x0: int, y0: int, w: int, h: int,
                mode: str | None = None, border: str | None = None, notices: list[str] | None = None) -> dict:
    """``inspect_fn(src, p, ox, oy, out) -> {lines, tables, verified}`` is the algorithm's per-output-pixel recomputation."""
    inspect_fn = STEP_HOOKS.get(algo_id, inspect_fn)
    strided = algo_id in STEP_HOOKS
    mode = mode or STEP_MODES.get(algo_id, "static")
    ih, iw = src.shape[:2]
    oh, ow = out.shape[:2]
    if w < 1 or h < 1 or w > MAX_SIDE or h > MAX_SIDE:
        raise ParamError(f"Choose a region between 1×1 and {MAX_SIDE}×{MAX_SIDE} pixels.")
    if x0 < 0 or y0 < 0 or x0 + w > ow or y0 + h > oh:
        raise ParamError(f"The region must lie inside the {ow}×{oh} output image.")
    same = (ih, iw) == (oh, ow)
    if mode != "static" and (inspect_fn is None or (not same and not strided)):
        mode = "static"
    s_in, s_out = _stack(src), _stack(out)
    res: dict = {"mode": mode, "algorithm": algo_id, "region": {"x0": x0, "y0": y0, "width": w, "height": h},
                 "channel_names_input": _names(src), "channel_names_output": _names(out),
                 "output": s_out[y0:y0 + h, x0:x0 + w, :].astype(int).tolist(), "notices": list(notices or []),
                 "same_size": same, "steps": [], "window": None, "verified_all": None}

    steps, kh, kw = [], 1, 1
    if mode != "static":
        for y in range(y0, y0 + h):
            for x in range(x0, x0 + w):
                d = inspect_fn(src, params, x, y, out) or {}
                st = {"x": x, "y": y, "pixel_in": s_in[y, x].astype(int).tolist() if same else None, "pixel_out": s_out[y, x].astype(int).tolist(),
                      "lines": d.get("lines", []), "tables": d.get("tables", []), "verified": d.get("verified")}
                if d.get("window"):
                    st["win"] = [int(v) for v in d["window"]]
                if d.get("border"):
                    border = d["border"]
                steps.append(st)
        if mode == "window":
            kh, kw = (steps[0]["win"][2], steps[0]["win"][3]) if "win" in steps[0] else _window_shape(steps[0]["tables"])
            if (kh, kw) == (1, 1):
                mode = res["mode"] = "pixel"
        for st in steps:                       # top-left input cell of this step's window (centred unless the algorithm says so)
            wx, wy = (st["win"][0], st["win"][1]) if "win" in st else (st["x"] - (kw - 1) // 2, st["y"] - (kh - 1) // 2)
            st["wx"], st["wy"] = wx, wy
            st.pop("win", None)
        size = sum(len(str(t.get("matrix"))) for st in steps for t in st["tables"]) // 3
        if size > MAX_NUMBERS:
            per = max(1, size // max(1, len(steps)))
            fit = int((MAX_NUMBERS / per) ** 0.5)
            raise ParamError(f"A {w}×{h} region is too large to send for this {kh}×{kw} window; choose a region of at most {max(1, min(fit, MAX_SIDE))}×{max(1, min(fit, MAX_SIDE))}.")
        vs = [st["verified"] for st in steps]
        res["verified_all"] = None if any(v is None for v in vs) else all(vs)
    res["window"] = {"kh": kh, "kw": kw} if mode in ("window", "pixel") else None
    res["steps"] = steps

    # input numbers: the union of every window (so the window box never leaves the grid); cells outside the image are marked
    if steps:
        px0, py0 = min(st["wx"] for st in steps), min(st["wy"] for st in steps)
        px1, py1 = max(st["wx"] for st in steps) + kw, max(st["wy"] for st in steps) + kh
    else:
        px0, py0, px1, py1 = x0, y0, x0 + w, y0 + h
    pw, ph = px1 - px0, py1 - py0
    ys, xs = np.arange(py0, py0 + ph), np.arange(px0, px0 + pw)
    outside = ((ys[:, None] < 0) | (ys[:, None] >= ih) | (xs[None, :] < 0) | (xs[None, :] >= iw))
    if mode == "static" and not same:
        # different output size: show the input pixels at the same coordinates (clipped) as context only
        ys, xs = np.clip(ys, 0, ih - 1), np.clip(xs, 0, iw - 1)
        outside = np.zeros_like(outside)
        res["notices"].append("The output has a different size from the input, so output cells do not line up one-to-one with input cells; the input numbers shown are the pixels at the same coordinates.")
    if outside.any() and border in _NP_BORDER:
        yi, xi = _border_index(ys, ih, border), _border_index(xs, iw, border)       # index arithmetic handles any offset under every rule
        vals = s_in[np.ix_(yi, xi)] if border != "constant" else np.where(outside[..., None], 0, s_in[np.ix_(np.clip(ys, 0, ih - 1), np.clip(xs, 0, iw - 1))])
        known = np.ones_like(outside)
    else:
        vals = s_in[np.ix_(np.clip(ys, 0, ih - 1), np.clip(xs, 0, iw - 1))]
        known = ~outside
    res["input"] = {"x0": int(px0), "y0": int(py0), "values": vals.astype(int).tolist(), "outside": outside.tolist(), "known": known.tolist(),
                    "border": border if outside.any() else None}
    return res


def _border_index(idx: np.ndarray, n: int, mode: str) -> np.ndarray:
    """Index of the image pixel that supplies a cell outside the image under the algorithm's border rule."""
    if mode == "replicate":
        return np.clip(idx, 0, n - 1)
    if mode == "wrap":
        return idx % n
    if mode == "constant":
        return np.clip(idx, 0, n - 1)
    period = 2 * (n - 1) if mode == "reflect101" and n > 1 else 2 * n
    j = idx % period
    if mode == "reflect101":
        return np.where(j < n, j, period - j) if n > 1 else np.zeros_like(idx)
    return np.where(j < n, j, period - 1 - j)             # "reflect": edge pixel repeated


def apply_to_registry() -> None:
    """Tell the catalogue which algorithms have a step-by-step view (run after every algorithm module is imported)."""
    from .registry import registry
    for m in registry.list(status="implemented"):
        m.step_mode = STEP_MODES.get(m.id, "static")
