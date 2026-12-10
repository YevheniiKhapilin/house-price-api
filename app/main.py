import logging
import os
import sqlite3
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, AsyncIterator

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response

from app.db import PredictionStore
from app.logging_conf import configure_logging
from app.model import HousingModel
from app.schemas import Health, HousingFeatures, Prediction, Stats

logger = logging.getLogger("housing.api")


def create_app(model_path: Path | None = None, db_path: Path | None = None) -> FastAPI:
    artifact = model_path or Path(os.getenv("MODEL_PATH", "models/model.joblib"))
    store = PredictionStore(
        db_path or Path(os.getenv("DB_PATH", "data/predictions.db"))
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(os.getenv("LOG_LEVEL", "INFO").upper())
        try:
            model = await run_in_threadpool(HousingModel.load, artifact)
            await store.initialize()
        except Exception:
            logger.exception("startup_failed")
            raise
        app.state.model = model
        logger.info("model_loaded", extra={"fields": {"model_version": model.version}})
        yield

    app = FastAPI(
        title="California Housing Price API", version="1.0.0", lifespan=lifespan
    )

    @app.middleware("http")
    async def log_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = perf_counter()
        fields = {"method": request.method, "path": request.url.path}
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("request_failed", extra={"fields": fields})
            raise
        fields.update(
            status=response.status_code,
            latency_ms=round((perf_counter() - started) * 1000, 3),
        )
        logger.info("request", extra={"fields": fields})
        return response

    async def record(
        features: HousingFeatures, prediction: Prediction, latency_ms: float
    ) -> None:
        try:
            await store.record(features, prediction, latency_ms)
        except sqlite3.Error:
            logger.exception("prediction_log_failed")

    @app.get("/health")
    async def health(request: Request) -> Health:
        return Health(status="ok", model_version=request.app.state.model.version)

    @app.post("/predict")
    async def predict(
        features: HousingFeatures, request: Request, background_tasks: BackgroundTasks
    ) -> Prediction:
        started = perf_counter()
        model: HousingModel = request.app.state.model
        try:
            price = await run_in_threadpool(model.predict_usd, features)
        except (ValueError, ArithmeticError):
            logger.exception("inference_failed")
            raise HTTPException(500, "Prediction failed") from None
        prediction = Prediction(predicted_price_usd=price, model_version=model.version)
        latency_ms = round((perf_counter() - started) * 1000, 3)
        background_tasks.add_task(record, features, prediction, latency_ms)
        return prediction

    @app.get("/stats")
    async def stats(limit: Annotated[int, Query(ge=1, le=100)] = 10) -> Stats:
        try:
            return await store.stats(limit)
        except sqlite3.Error:
            logger.exception("stats_failed")
            raise HTTPException(503, "Prediction statistics are unavailable") from None

    return app


app = create_app()
