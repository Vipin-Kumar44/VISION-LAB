"""REST API. Thin layer: validation, limits, error mapping - no image maths here."""
from __future__ import annotations

import asyncio
import re

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from ..core.errors import ParamError
from ..core import config
from ..core.image_store import ImageError, ImageNotFound, ImageStore
from ..core.registry import registry
from ..schemas.requests import InspectRequest, PipelineRequest, ProcessRequest, RegionRequest
from ..services.pipeline import PipelineService
from ..services.processing import ProcessingService

router = APIRouter(prefix="/api")

_RESULT_NAME = re.compile(r"^[a-z0-9_]{1,48}$")
_PNG_HEADERS = {"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=300"}


def _store(request: Request) -> ImageStore:
    return request.app.state.store


def _svc(request: Request) -> ProcessingService:
    return request.app.state.service


def _impl_or_404(algo_id: str):
    try:
        meta = registry.get_meta(algo_id)
    except KeyError:
        raise HTTPException(404, "Unknown algorithm.")
    if meta.status != "implemented":
        raise HTTPException(501, f"'{meta.name}' is planned but not implemented yet.")
    return registry.get_impl(algo_id)


async def _run(fn, *args):
    """Run blocking work in a thread with a wall-clock timeout and uniform error mapping."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(fn, *args), timeout=config.PROCESS_TIMEOUT_S)
    except asyncio.TimeoutError:
        raise HTTPException(504, "Processing took too long and was cancelled. Try a smaller image or kernel.")
    except ImageNotFound as exc:
        raise HTTPException(404, str(exc))
    except ImageError as exc:
        raise HTTPException(400, str(exc))
    except ParamError as exc:
        raise HTTPException(422, str(exc))


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "implemented": len(registry.list(status="implemented")), "total": len(registry.list())}


@router.get("/categories")
def categories() -> list[dict]:
    out = []
    for c in registry.categories.values():
        items = registry.list(category=c.id)
        out.append({"id": c.id, "letter": c.letter, "name": c.name, "blurb": c.blurb,
                    "count": len(items), "implemented": sum(1 for m in items if m.status == "implemented")})
    return out


@router.get("/algorithms")
def list_algorithms(category: str | None = None, q: str | None = None, status: str | None = None) -> list[dict]:
    if q is not None and len(q) > 80:
        raise HTTPException(422, "Search text too long.")
    return [m.to_dict() | {"content": {}} for m in registry.list(category, q, status)]


@router.get("/algorithms/{algo_id}")
def get_algorithm(algo_id: str) -> dict:
    if not re.fullmatch(r"[a-z0-9_]{1,64}", algo_id):
        raise HTTPException(404, "Unknown algorithm.")
    try:
        return registry.get_meta(algo_id).to_dict()
    except KeyError:
        raise HTTPException(404, "Unknown algorithm.")


# ---------------------------------------------------------------- images
@router.get("/samples")
def samples(request: Request) -> list[dict]:
    return [r.to_dict() for r in _store(request).list_samples()]


@router.post("/images")
async def upload_image(request: Request, file: UploadFile = File(...)) -> dict:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > config.MAX_UPLOAD_BYTES + 64 * 1024:
        raise HTTPException(413, "File too large.")
    chunks, total = [], 0
    while True:
        chunk = await file.read(1024 * 256)
        if not chunk:
            break
        total += len(chunk)
        if total > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"File too large (limit {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
        chunks.append(chunk)
    data = b"".join(chunks)
    rec = await _run(_store(request).ingest, data, file.filename or "upload")
    return rec.to_dict() | {"url": f"/api/images/{rec.id}.png"}


@router.get("/images/{image_id}.png")
def image_png(image_id: str, request: Request):
    store = _store(request)
    if not store.valid_id(image_id):
        raise HTTPException(404, "Image not found.")
    p = store.image_path(image_id)
    if not p.is_file():
        raise HTTPException(404, "Image not found (it may have expired).")
    return FileResponse(p, media_type="image/png", headers=_PNG_HEADERS)


@router.get("/images/{image_id}/info")
async def image_info(image_id: str, request: Request) -> dict:
    store = _store(request)
    if not store.valid_id(image_id):
        raise HTTPException(404, "Image not found.")
    rec = await _run(store.record, image_id)
    return rec.to_dict()


@router.get("/results/{result_id}/{name}.png")
def result_png(result_id: str, name: str, request: Request):
    if not _RESULT_NAME.match(name) or not re.fullmatch(r"[0-9a-f]{32}", result_id):
        raise HTTPException(404, "Result not found.")
    p = _store(request).root / "results" / result_id / f"{name}.png"
    if not p.is_file():
        raise HTTPException(404, "Result not found (it may have expired).")
    return FileResponse(p, media_type="image/png", headers=_PNG_HEADERS)


# ------------------------------------------------------------ processing
@router.post("/algorithms/{algo_id}/process")
async def process(algo_id: str, body: ProcessRequest, request: Request) -> dict:
    _impl_or_404(algo_id)
    return await _run(_svc(request).process, algo_id, body.image_id, body.params)


@router.post("/algorithms/{algo_id}/inspect")
async def inspect(algo_id: str, body: InspectRequest, request: Request) -> dict:
    impl = _impl_or_404(algo_id)
    if not impl.meta.supports_pixel_inspector:
        raise HTTPException(501, "This algorithm has no pixel inspector.")
    return await _run(_svc(request).inspect, algo_id, body.image_id, body.params, body.x, body.y)


@router.post("/algorithms/{algo_id}/region")
async def region(algo_id: str, body: RegionRequest, request: Request) -> dict:
    impl = _impl_or_404(algo_id)
    if not impl.meta.supports_region_animation:
        raise HTTPException(501, "This algorithm has no region animation.")
    return await _run(_svc(request).region, algo_id, body.image_id, body.params,
                      body.x0, body.y0, body.width, body.height)


@router.post("/algorithms/{algo_id}/steps")
async def steps(algo_id: str, body: RegionRequest, request: Request) -> dict:
    _impl_or_404(algo_id)
    return await _run(_svc(request).steps, algo_id, body.image_id, body.params, body.x0, body.y0, body.width, body.height)


# -------------------------------------------------------------- pipelines
@router.post("/pipeline/run")
async def run_pipeline(body: PipelineRequest, request: Request) -> dict:
    svc = PipelineService(_store(request), _svc(request))
    try:
        return await asyncio.wait_for(asyncio.to_thread(svc.run, body.image_id, [s.model_dump() for s in body.steps]), timeout=config.PROCESS_TIMEOUT_S * 3)
    except asyncio.TimeoutError:
        raise HTTPException(504, "The pipeline took too long and was cancelled. Use fewer or lighter steps, or a smaller image.")
    except ImageNotFound as exc:
        raise HTTPException(404, str(exc))
    except ImageError as exc:
        raise HTTPException(400, str(exc))
    except ParamError as exc:
        raise HTTPException(422, str(exc))
