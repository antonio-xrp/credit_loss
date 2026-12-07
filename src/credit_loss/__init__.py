"""Paquete principal del modelo local de riesgo de crédito (ECL)."""

from credit_loss.config import DEFAULT_CONFIG_PATH, AppConfig, load_config

__all__ = ["AppConfig", "DEFAULT_CONFIG_PATH", "load_config", "main"]


def main() -> None:
    """Punto de entrada base del paquete credit-loss."""
    config = load_config()
    print(
        f"credit-loss listo | seed={config.seed} | split={config.split.strategy} "
        f"| perfil={config.modeling.policy_profile}"
    )
