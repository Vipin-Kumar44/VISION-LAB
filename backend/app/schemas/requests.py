"""Request bodies. Algorithm parameters are validated by the algorithm itself."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ProcessRequest(BaseModel):
    image_id: str = Field(min_length=8, max_length=40)
    params: dict[str, Any] = Field(default_factory=dict)


class InspectRequest(ProcessRequest):
    x: int = Field(ge=0, le=100_000)
    y: int = Field(ge=0, le=100_000)


class RegionRequest(ProcessRequest):
    x0: int = Field(ge=0, le=100_000)
    y0: int = Field(ge=0, le=100_000)
    width: int = Field(ge=1, le=64)
    height: int = Field(ge=1, le=64)


class PipelineStep(BaseModel):
    algorithm: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    params: dict[str, Any] = Field(default_factory=dict)


class PipelineRequest(BaseModel):
    image_id: str = Field(min_length=8, max_length=40)
    steps: list[PipelineStep] = Field(min_length=1, max_length=8)
