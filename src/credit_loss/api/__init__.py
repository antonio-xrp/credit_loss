"""Paquete de inferencia local FastAPI desacoplado de MLflow."""

from credit_loss.api.app import create_app
from credit_loss.api.predictor import BatchSizeExceededError, ChampionPredictor
from credit_loss.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    LoanPredictionItem,
    ModelInfoResponse,
    SinglePredictResponse,
)

__all__ = [
    "BatchPredictRequest",
    "BatchPredictResponse",
    "BatchSizeExceededError",
    "ChampionPredictor",
    "HealthResponse",
    "LoanPredictionItem",
    "ModelInfoResponse",
    "SinglePredictResponse",
    "create_app",
]
