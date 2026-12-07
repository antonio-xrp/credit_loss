"""Paquete principal del modelo local de riesgo de crédito (ECL)."""

from credit_loss.cli import main
from credit_loss.config import DEFAULT_CONFIG_PATH, AppConfig, load_config

__all__ = ["AppConfig", "DEFAULT_CONFIG_PATH", "load_config", "main"]
