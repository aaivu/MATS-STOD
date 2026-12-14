"""Named-entity tagging with a fine-tuned XLM-R token-classification model.

The model labels tokens in BIO format (B-PER, I-ORG, ...). The Hugging Face
token-classification pipeline groups those labels into entity spans with
offsets into the input string, so the entity text is always sliced from the
source rather than decoded from tokens (decoding can drop zero-width joiners).

No LLM call is made. The model is loaded once per process and reused.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from ..config import Settings
from ..schemas import Segment
from .models import Entity, NerRecord

#: Environment variable naming the model folder when `ner.model_path` is unset.
MODEL_PATH_ENV = "MATS_STOD_NER_MODEL"

#: Whitespace the pipeline would not treat as a word boundary. Mapping each to a
#: plain space keeps every offset unchanged.
_WHITESPACE = {ord(c): " " for c in "\r\t\v\f\u00a0"}
_LINE = re.compile(r"[^\n\u2028\u2029]+")

_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_HASHED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "sentencepiece.bpe.model")


class NerModelError(RuntimeError):
    """The NER model is missing, unreadable or misconfigured."""


class Tagger(Protocol):
    fingerprint: str

    def tag(self, text: str) -> list[dict[str, Any]]:
        """Raw pipeline output: dicts with entity_group, start, end and score."""
        ...


def resolve_model_path(settings: Settings) -> Path:
    raw = settings.ner.model_path or os.environ.get(MODEL_PATH_ENV)
    if not raw:
        raise NerModelError(
            f"NER is enabled but no model is configured. Set ner.model_path or "
            f"{MODEL_PATH_ENV} (for example in .env) to the fine-tuned model folder."
        )
    path = Path(raw).expanduser()
    if not (path / "config.json").is_file():
        raise NerModelError(f"NER model folder has no config.json: {path}")
    return path


@lru_cache(maxsize=4)
def _fingerprint(path: str) -> str:
    """sha256 over the model's config, tokenizer and weights."""
    digest = hashlib.sha256()
    folder = Path(path)
    for name in (*_HASHED_FILES, *_WEIGHT_FILES):
        file = folder / name
        if not file.is_file():
            continue
        digest.update(name.encode())
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


class HFTagger:
    """Wraps a transformers token-classification pipeline."""

    def __init__(self, path: Path, device: int, stride: int) -> None:
        try:
            from transformers import pipeline
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise NerModelError(
                "transformers is not installed. Run: uv sync --dev --extra ner"
            ) from exc
        self.fingerprint = _fingerprint(str(path))
        self.stride = stride
        # "first": each word takes the label of its first sub-token, the usual
        # way BIO token classifiers are trained and decoded.
        self._pipe = pipeline(
            "token-classification", model=str(path), tokenizer=str(path),
            aggregation_strategy="first", device=device,
        )

    def tag(self, text: str) -> list[dict[str, Any]]:
        # A stride lets the pipeline cover text longer than 512 tokens.
        return list(self._pipe(text, stride=self.stride))


@lru_cache(maxsize=2)
def _load(path: str, device: int, stride: int) -> HFTagger:
    return HFTagger(Path(path), device, stride)


def build_tagger(settings: Settings) -> Tagger:
    """The configured tagger. Tests replace this function with a stub."""
    path = resolve_model_path(settings)
    return _load(str(path.resolve()), settings.ner.device, settings.ner.stride)


class NerAgent:
    """Tags one segment and keeps only exact, configured, confident spans."""

    def __init__(self, settings: Settings, tagger: Tagger) -> None:
        self.settings = settings
        self.tagger = tagger
        # The entity table is optional: without it, every entity goes to the model.
        # Several tables are merged into one index, first table first.
        self.index = None
        if settings.ner.entity_table:
            # Imported here because table.py imports NerModelError from this module.
            from .table import entity_table_paths, load_entity_index
            paths = tuple(str(Path(p)) for p in entity_table_paths(settings.ner.entity_table))
            self.index = load_entity_index(paths, settings.langs.source, settings.langs.target)

    def extract(self, segment: Segment) -> NerRecord:
        text = segment.text
        started = time.perf_counter()
        # Tag line by line: a line break ends a heading, address line or list
        # row, and an entity never continues across it.
        raw: list[dict[str, Any]] = []
        for line in _LINE.finditer(text):
            if not line.group().strip():
                continue
            for item in self.tagger.tag(line.group().translate(_WHITESPACE)):
                raw.append({**item, "start": int(item["start"]) + line.start(),
                            "end": int(item["end"]) + line.start()})
        elapsed = time.perf_counter() - started

        allowed = set(self.settings.ner.entity_types)
        entities: list[Entity] = []
        lookup_s = 0.0
        for item in raw:
            label = str(item.get("entity_group", "")).removeprefix("B-").removeprefix("I-")
            score = float(item.get("score", 0.0))
            if label not in allowed or score < self.settings.ner.min_score:
                continue
            start, end = int(item["start"]), int(item["end"])
            # Offsets can include a leading space from the sub-word marker.
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start >= end:
                continue
            span = text[start:end]
            target = table_name = None
            if self.index is not None:
                lookup_started = time.perf_counter()
                found = self.index.lookup(span)
                lookup_s += time.perf_counter() - lookup_started
                if found is not None:
                    target, table_name = found
            entities.append(Entity(text=span, label=label,
                                   char_start=start, char_end=end, score=round(score, 4),
                                   target=target, target_source=table_name))
        return NerRecord(seg_id=segment.seg_id, model_fingerprint=self.tagger.fingerprint,
                         entities=entities, latency_s=round(elapsed, 6),
                         lookup_latency_s=round(lookup_s, 6))