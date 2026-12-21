"""Per-segment named-entity records."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Readable names for the model's BIO labels, used in the translation prompt.
TYPE_NAMES = {"PER": "PERSON", "ORG": "ORGANIZATION", "LOC": "LOCATION", "MISC": "MISC"}


def parts_with_gaps(text: str, parts: list[dict[str, str]]) -> list[dict[str, str]]:
    """The whole entity as parts in order. Words between the known parts are listed without a
    target: when they are left out, the LLM tends to drop them from the translation."""
    out: list[dict[str, str]] = []
    position = 0

    def gap(piece: str) -> None:
        piece = piece.strip(" ,.;:()\t\u00a0")
        if any(ch.isalnum() for ch in piece):
            out.append({"text": piece})

    for part in parts:
        start = text.index(part["text"], position)
        gap(text[position:start])
        out.append({"text": part["text"], "target": part["target"]})
        position = start + len(part["text"])
    gap(text[position:])
    return out


class Entity(BaseModel):
    """One detected entity. Offsets are relative to the segment text."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    label: str
    char_start: int = Field(ge=0)
    char_end: int
    score: float
    #: Approved target-language term from the entity table, or None when not in the table.
    target: str | None = None
    #: Name of the table that supplied `target` (file stem), e.g. "si-ta".
    target_source: str | None = None
    #: Hybrid NER only: "xlmr" (kept as tagged), "xlmr+llm" (span or type changed by the LLM)
    #: or "llm" (added by the LLM); None when no LLM pass ran.
    origin: str | None = None
    #: Hybrid NER only: the base (dictionary) form the LLM gave, used as a second lookup.
    base: str | None = None
    #: How the table term was found: "text", "base" or "stem"; None when not found.
    match: str | None = None
    #: Component-wise lookup only: terms for parts of an entity not found as a whole, each
    #: {"text", "target", "table"}; None when nothing was found or the lookup is off.
    parts: list[dict[str, str]] | None = None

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
    #: Time spent looking entities up in the entity tables (excluded from latency_s).
    lookup_latency_s: float = 0.0
    #: Hybrid NER only: LLM seconds of the refinement call(s), and what it changed.
    refine_latency_s: float = 0.0
    refine: dict[str, Any] | None = None

    def prompt_payload(self) -> list[dict[str, Any]]:
        """Unique entities in order of first appearance.

        Entities found in the entity table carry their approved "target" term; the others
        have no "target" key and are left to the model.
        """
        seen: set[tuple[str, str]] = set()
        payload: list[dict[str, Any]] = []
        for entity in sorted(self.entities, key=lambda e: e.char_start):
            key = (entity.text, entity.label)
            if key in seen:
                continue
            seen.add(key)
            item: dict[str, Any] = {"text": entity.text,
                                    "type": TYPE_NAMES.get(entity.label, entity.label)}
            if entity.target is not None:
                item["target"] = entity.target
            elif entity.parts:
                item["parts"] = parts_with_gaps(entity.text, entity.parts)
            payload.append(item)
        return payload