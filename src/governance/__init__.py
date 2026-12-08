"""Model governance, registry, and Model Card generation."""

from src.governance.model_card import build_model_card, save_model_registry

__all__ = ["build_model_card", "save_model_registry"]
