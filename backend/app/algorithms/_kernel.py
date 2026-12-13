"""Shared helpers for linear (kernel) filters: exact float64 correlation, borders and a pixel inspector
whose arithmetic matches the real output (same border mode, rounding and clipping)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..core.generic import P, _stack

BORDERS = [("reflect101", "Reflect 101 (default)"), ("replicate", "Replicate"), ("reflect", "Reflect"),
           ("constant", "Constant zero"), ("wrap", "Wrap around")]
_SCIPY = {"reflect101": "mirror", "replicate": "nearest", "reflect": "reflect", "constant": "constant", "wrap": "wrap"}
_NP = {"reflect101": "reflect", "replicate": "edge", "reflect": "symmetric", "constant": "constant", "wrap": "wrap"}
BORDER_PARAM = P.sel("border", "Border handling", "reflect101", BORDERS,
                     "How pixels outside the image are supplied so edge pixels still get a full neighbourhood.")


def correlate(img: np.ndarray, K: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """float64 correlation of every channel with K (flip K yourself for true convolution)."""
    s = _stack(img).astype(np.float64)
    out = np.stack([ndimage.correlate(s[..., c], K, mode=_SCIPY[border], cval=0.0) for c in range(s.shape[-1])], axis=-1)
    return out[..., 0] if img.ndim == 2 else out


def window(img: np.ndarray, x: int, y: int, k: int, border: str) -> np.ndarray:
    """k×k×C neighbourhood centred on (x,y) with the same border rule as the filter."""
    r = k // 2
    s = _stack(img)
    pad = np.pad(s, ((r, r), (r, r), (0, 0)), mode=_NP[border])
    return pad[y:y + k, x:x + k, :]


def kernel_inspector(kfn, post, post_text: str):
    """Build a Spec.inspect for filters of the form out = post(sum K*I). ``kfn(p)`` returns (K, border)."""

    def inspect(src, p, x, y, output):
        K, border = kfn(p)
        k = K.shape[0]
        win = window(src, x, y, k, border).astype(np.float64)
        names = ["Gray"] if src.ndim == 2 else ["R", "G", "B"]
        out_s = _stack(output)
        lines, ok = [], True
        tables = [{"title": f"Kernel K ({k}×{k})", "matrix": K.tolist(), "fmt": ".4f", "colorize": True}]
        for c, n in enumerate(names):
            prod = K * win[..., c]
            S = float(prod.sum())
            val = int(np.clip(np.rint(post(np.array(S))), 0, 255))
            real = int(out_s[y, x, c])
            ok &= val == real
            if c == 0 or src.ndim == 2:
                tables.insert(0, {"title": f"Neighbourhood I (channel {n}), border: {border}", "matrix": win[..., c].astype(int).tolist(), "fmt": "d"})
                tables.append({"title": f"Products K·I ({n})", "matrix": prod.tolist(), "fmt": ".3f", "colorize": True})
            lines.append(f"{n}: S = ΣK·I = {S:.6f} → {post_text} → {val}   |   actual output {real}   {'✓ equal' if val == real else '≠ differs'}")
        return {"lines": lines, "tables": tables, "verified": ok}

    return inspect


def odd_param(id="size", label="Kernel size", default=3, lo=3, hi=15):
    return P.int(id, label, default, lo, hi, "Width and height of the square window (odd).", step=2, odd=True)
