"""Algorithm registry.

Metadata (what an algorithm *is*), implementation (what it *does*) and the
educational copy (what we *say* about it) are separate concerns:

* ``AlgorithmMeta``  - serialisable description sent to the frontend.
* ``AlgorithmImpl``  - Python class with ``run`` / ``inspect`` / ``region``.
* the registry maps ``id`` -> (meta, impl or None).

A new algorithm is added by creating a module that calls ``registry.register``.
Nothing else in the platform has to change.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Literal, Optional

import numpy as np

Status = Literal["implemented", "planned"]
Difficulty = Literal["beginner", "intermediate", "advanced"]


@dataclass
class ParamOption:
    value: str
    label: str


@dataclass
class ParamDef:
    id: str
    label: str
    type: Literal["integer", "number", "select", "boolean", "image"]
    default: Any
    description: str
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    odd_only: bool = False
    options: list[ParamOption] = field(default_factory=list)
    # id of a boolean param; when that param is true this control is disabled
    disabled_when: Optional[str] = None


@dataclass
class StageDef:
    id: str
    title: str
    # "image"      -> a real computed image array
    # "matrix"     -> real computed numbers
    # "on_demand"  -> real computation for ONE selected pixel (inspector)
    # "conceptual" -> explanatory step, not a separately stored array
    kind: Literal["image", "matrix", "on_demand", "conceptual"]
    blurb: str


@dataclass
class AlgorithmMeta:
    id: str
    name: str
    category_id: str
    difficulty: Difficulty
    summary: str
    math_concept: str
    status: Status = "planned"
    applications: list[str] = field(default_factory=list)
    input_types: list[str] = field(default_factory=list)
    visualizations: list[str] = field(default_factory=list)
    params: list[ParamDef] = field(default_factory=list)
    stages: list[StageDef] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    supports_pixel_inspector: bool = False
    supports_region_animation: bool = False
    step_mode: str = "static"        # window | pixel | static (see core/steps.py)
    # educational copy (intro, how-it-works, deep dive, terminology, concept checks)
    content: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Category:
    id: str
    letter: str
    name: str
    blurb: str


class AlgorithmImpl:
    """Execution contract every implemented algorithm follows."""

    meta: AlgorithmMeta

    def validate(self, params: dict) -> dict:  # pragma: no cover - interface
        raise NotImplementedError

    def run(self, image: np.ndarray, params: dict) -> dict:  # pragma: no cover
        raise NotImplementedError

    def inspect(self, image: np.ndarray, params: dict, x: int, y: int) -> dict:  # pragma: no cover
        raise NotImplementedError

    def region(self, image: np.ndarray, params: dict, x0: int, y0: int, w: int, h: int) -> dict:  # pragma: no cover
        raise NotImplementedError

    def steps(self, image: np.ndarray, params: dict, x0: int, y0: int, w: int, h: int, output: np.ndarray | None = None) -> dict:  # pragma: no cover
        raise NotImplementedError


def slugify(name: str) -> str:
    s = name.lower().replace("&", "and")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


class Registry:
    def __init__(self) -> None:
        self.categories: dict[str, Category] = {}
        self._meta: dict[str, AlgorithmMeta] = {}
        self._impl: dict[str, AlgorithmImpl] = {}

    def add_category(self, c: Category) -> None:
        self.categories[c.id] = c

    def add_meta(self, m: AlgorithmMeta) -> None:
        self._meta[m.id] = m

    def register(self, impl: AlgorithmImpl) -> None:
        impl.meta.status = "implemented"
        self._meta[impl.meta.id] = impl.meta
        self._impl[impl.meta.id] = impl

    def get_meta(self, algo_id: str) -> AlgorithmMeta:
        if algo_id not in self._meta:
            raise KeyError(algo_id)
        return self._meta[algo_id]

    def get_impl(self, algo_id: str) -> AlgorithmImpl:
        if algo_id not in self._impl:
            raise KeyError(algo_id)
        return self._impl[algo_id]

    def list(self, category: str | None = None, q: str | None = None,
             status: str | None = None) -> list[AlgorithmMeta]:
        items = list(self._meta.values())
        if category:
            items = [m for m in items if m.category_id == category]
        if status:
            items = [m for m in items if m.status == status]
        if q:
            ql = q.lower()
            items = [m for m in items if ql in m.name.lower() or ql in m.summary.lower()
                     or ql in m.math_concept.lower()]
        return items


registry = Registry()
