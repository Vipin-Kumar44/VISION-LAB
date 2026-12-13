"""VisionLab API entry point.   Run:  python -m uvicorn app.main:app --reload"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .algorithms import load_all
from .api.routes import router
from .core import config
from .core.image_store import ImageStore
from .services.processing import ProcessingService

log = logging.getLogger("visionlab")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(data_dir=None, sample_dir=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_all()
        store = ImageStore(data_dir, sample_dir)
        app.state.store = store
        app.state.service = ProcessingService(store)
        log.info("VisionLab ready - data dir %s, samples %s", store.root, store.sample_dir)

        async def janitor():
            while True:
                await asyncio.sleep(600)
                n = await asyncio.to_thread(store.cleanup)
                if n:
                    log.info("cleanup removed %d expired entries", n)

        task = asyncio.create_task(janitor())
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(title="VisionLab API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    app.include_router(router)
    return app


app = create_app()
