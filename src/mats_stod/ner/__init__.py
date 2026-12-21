"""Named-entity recognition with a local fine-tuned XLM-R model."""

from .models import Entity, NerRecord
from .tagger import NerAgent, NerModelError, build_tagger, resolve_model_path

__all__ = [
    "Entity",
    "NerAgent",
    "NerModelError",
    "NerRecord",
    "build_tagger",
    "resolve_model_path",
]