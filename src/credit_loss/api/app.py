"""Aplicación FastAPI local para inferencia ECL sobre models/champion/."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from credit_loss.api.predictor import BatchSizeExceededError, ChampionPredictor
from credit_loss.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    SinglePredictResponse,
)
from credit_loss.config import PROJECT_ROOT, AppConfig, load_config
from credit_loss.data.schema import OriginationLoan
from credit_loss.registry.lineage import resolve_path


def _sanitize_json_value(value: Any) -> Any:
    """Reemplaza floats no finitos (NaN/Inf) por texto para serializar errores 422 en JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json_value(v) for v in value]
    return value


def _require_predictor(request: Request) -> ChampionPredictor:
    predictor: ChampionPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="El predictor del bundle @champion no está inicializado.",
        )
    return predictor


PredictorDep = Annotated[ChampionPredictor, Depends(_require_predictor)]


def create_app(
    config: AppConfig | None = None,
    *,
    bundle_dir: Path | str | None = None,
    predictor: ChampionPredictor | None = None,
) -> FastAPI:
    """Construye la app FastAPI con carga fail-fast del bundle en lifespan (sin MLflow)."""
    cfg = config or load_config()
    resolved_bundle_dir = (
        Path(bundle_dir)
        if bundle_dir is not None
        else resolve_path(cfg.paths.champion_dir, PROJECT_ROOT)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if predictor is not None:
            app.state.predictor = predictor
        else:
            app.state.predictor = ChampionPredictor.from_bundle_dir(
                resolved_bundle_dir,
                verify_checksums=cfg.api.verify_checksums_on_startup,
                max_batch_size=cfg.api.max_batch_size,
            )
        try:
            yield
        finally:
            app.state.predictor = None

    app = FastAPI(
        title="credit_loss ECL API",
        description=(
            "API backend local para estimación conservadora de pérdida esperada "
            "(ECL = PD × LGD × EAD) sobre variables de originación."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.predictor = None

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors = _sanitize_json_value(exc.errors())
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(safe_errors)},
        )

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health(active_predictor: PredictorDep) -> HealthResponse:
        return active_predictor.health()

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
    def model_info(active_predictor: PredictorDep) -> ModelInfoResponse:
        return active_predictor.model_info()

    @app.post("/predict", response_model=SinglePredictResponse, tags=["inference"])
    def predict(loan: OriginationLoan, active_predictor: PredictorDep) -> SinglePredictResponse:
        return active_predictor.predict_one(loan)

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
    def predict_batch(
        payload: BatchPredictRequest,
        active_predictor: PredictorDep,
    ) -> BatchPredictResponse:
        try:
            return active_predictor.predict_batch(payload.loans)
        except BatchSizeExceededError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
