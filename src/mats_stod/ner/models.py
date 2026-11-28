"""Per-segment named-entity records."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Readable names for the model's BIO labels, used in the translation prompt.
TYPE_NAMES = {"PER": "PERSON", "ORG": "ORGANIZATION", "LOC": "LOCATION", "MISC": "MISC"}


class Entity(BaseModel):
    """One detected entity. Offsets are relative to the segment text."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    label: str
    char_start: int = Field(ge=0)
    char_end: int
    score: float

    @model_validator(mode="after")
    def check_span(self) -> Entity:
        if self.char_end - self.char_start != len(self.text):
            raise ValueError("entity span length does not match its text")
        return self


class NerRecord(BaseModel):
    """All entities detected in one segment by one model."""

    model_config = ConfigDict(extra="forbid")

    seg_id: str
    model_fingerprint: str
    entities: list[Entity] = Field(default_factory=list)
    latency_s: float = 0.0

    def prompt_payload(self) -> list[dict[str, Any]]:
        """Unique (text, type) pairs in order of first appearance."""
        seen: set[tuple[str, str]] = set()
        payload: list[dict[str, Any]] = []
        for entity in sorted(self.entities, key=lambda e: e.char_start):
            key = (entity.text, entity.label)
            if key in seen:
                continue
            seen.add(key)
            payload.append({"text": entity.text,
                            "type": TYPE_NAMES.get(entity.label, entity.label)})
        return payload