"""Hybrid NER: an LLM pass over the XLM-R tagger's entities, one call per segment.

The LLM sees the segment text and the tagger's candidates, and returns the corrected list:
noise dropped (single letters, numbers, common words), spans and types fixed, missed names
added, and the base (dictionary) form of each entity. Every returned entity must occur in
the segment text, or it is discarded, so the LLM cannot invent entities. Each entity is
looked up in the entity tables by its text, then by its base form. If the LLM answer cannot
be parsed, the tagger's entities are kept unchanged.
"""

from __future__ import annotations

import json
import time
from typing import Any

from ..config import Settings
from ..llm.base import Message, ParseError, parse_json_response
from ..llm.client import CachedLLM
from ..prompts.registry import render
from ..schemas import Segment
from .models import Entity, NerRecord

_TYPES = {"PER": "PER", "PERSON": "PER", "ORG": "ORG", "ORGANIZATION": "ORG",
          "ORGANISATION": "ORG", "LOC": "LOC", "LOCATION": "LOC", "MISC": "MISC"}
SCHEMA = {"type": "object", "properties": {"entities": {"type": "array"}},
          "required": ["entities"]}


class NerRefiner:
    def __init__(self, settings: Settings, llm: CachedLLM, index: Any | None) -> None:
        self.settings = settings
        self.llm = llm
        self.index = index  # EntityIndex from the NerAgent, or None (no tables)

    def refine(self, segment: Segment, record: NerRecord) -> NerRecord:
        ner = self.settings.ner
        add_only = ner.refine == "add"
        version = ner.add_prompt_version if add_only else ner.refine_prompt_version
        allowed = list(ner.entity_types)
        candidates = [{"text": e.text, "type": e.label} for e in record.entities]
        prompt = render(
            version,
            source_lang=self.settings.langs.source_name,
            types=", ".join(allowed),
            candidates=json.dumps(candidates, ensure_ascii=False) if candidates else "(none)",
            segment=segment.text,
        )
        items = None
        seconds = 0.0
        attempts = 0
        for attempt in range(2):
            attempts += 1
            body = prompt if not attempt else prompt + "\nReturn valid JSON only."
            response = self.llm.complete(
                [Message("user", body)], schema=SCHEMA, purpose="ner_refinement",
                trace_context={"doc_id": segment.doc_id, "seg_id": segment.seg_id,
                               "prompt_version": version,
                               "attempt": attempt + 1},
                max_output_tokens=ner.refine_max_output_tokens, temperature=0.0,
                thinking_budget=0,
            )
            seconds += response.latency_s
            try:
                items = parse_json_response(response.text, "entities")
                if isinstance(items, list):
                    break
                items = None
            except ParseError:
                items = None
        if items is None:
            return record.model_copy(update={
                "refine_latency_s": round(seconds, 6),
                "refine": {"failed": True, "attempts": attempts}})

        text = segment.text
        tagged = record.entities
        if add_only:
            return self._add_missed(segment, record, items, seconds, attempts)
        entities: list[Entity] = []
        taken: list[tuple[int, int]] = []
        invalid = 0
        lookup_s = 0.0
        for item in items:
            if not isinstance(item, dict):
                invalid += 1
                continue
            span = str(item.get("text") or "").strip()
            label = _TYPES.get(str(item.get("type") or "").strip().upper())
            if not span or label not in allowed or sum(ch.isalpha() for ch in span) < 2:
                invalid += 1
                continue
            start = _free_occurrence(text, span, taken)
            if start < 0:  # not in the text: never trust an invented span
                invalid += 1
                continue
            end = start + len(span)
            taken.append((start, end))
            base = str(item.get("base") or "").strip() or None

            same = next((e for e in tagged if e.char_start == start and e.char_end == end), None)
            overlaps = any(e.char_start < end and start < e.char_end for e in tagged)
            if same is not None and same.label == label:
                origin = "xlmr"
            elif same is not None or overlaps:
                origin = "xlmr+llm"
            else:
                origin = "llm"

            target = table = how = None
            if self.index is not None:
                started = time.perf_counter()
                found = self.index.lookup(span)
                how = "text" if found else None
                if found is None and base and base != span:
                    found = self.index.lookup(base)
                    how = "base" if found else None
                lookup_s += time.perf_counter() - started
                if found is not None:
                    target, table = found
            entities.append(Entity(
                text=span, label=label, char_start=start, char_end=end,
                score=same.score if same is not None else 0.0,
                target=target, target_source=table, origin=origin, base=base, match=how))

        kept_spans = [(e.char_start, e.char_end) for e in entities]
        dropped = sum(1 for e in tagged
                      if not any(s < e.char_end and e.char_start < t for s, t in kept_spans))
        entities.sort(key=lambda e: e.char_start)
        return record.model_copy(update={
            "entities": entities,
            "lookup_latency_s": round(lookup_s, 6),
            "refine_latency_s": round(seconds, 6),
            "refine": {
                "failed": False, "attempts": attempts,
                "tagger_entities": len(tagged), "final_entities": len(entities),
                "kept": sum(1 for e in entities if e.origin == "xlmr"),
                "changed": sum(1 for e in entities if e.origin == "xlmr+llm"),
                "added": sum(1 for e in entities if e.origin == "llm"),
                "dropped": dropped, "invalid": invalid,
                "found_by_text": sum(1 for e in entities if e.match == "text"),
                "found_by_base": sum(1 for e in entities if e.match == "base"),
            },
        })


    def _add_missed(self, segment: Segment, record: NerRecord, items: list,
                    seconds: float, attempts: int) -> NerRecord:
        """"add" mode: keep every tagger entity as it is, append the LLM's new ones.

        A new entity must occur in the text and must not overlap a tagger entity (an
        overlapping answer would be a correction, which this mode does not allow).
        """
        allowed = list(self.settings.ner.entity_types)
        text = segment.text
        tagged = [e.model_copy(update={"origin": "xlmr"}) for e in record.entities]
        taken = [(e.char_start, e.char_end) for e in tagged]
        added: list[Entity] = []
        invalid = overlapping = 0
        lookup_s = record.lookup_latency_s
        for item in items:
            if not isinstance(item, dict):
                invalid += 1
                continue
            span = str(item.get("text") or "").strip()
            label = _TYPES.get(str(item.get("type") or "").strip().upper())
            if not span or label not in allowed or sum(ch.isalpha() for ch in span) < 2:
                invalid += 1
                continue
            if text.find(span) < 0:  # not in the text: never trust an invented span
                invalid += 1
                continue
            start = _free_occurrence(text, span, taken)
            if start < 0:  # every occurrence overlaps an entity already listed
                overlapping += 1
                continue
            end = start + len(span)
            taken.append((start, end))
            base = str(item.get("base") or "").strip() or None
            target = table = how = None
            if self.index is not None:
                started = time.perf_counter()
                found = self.index.lookup(span)
                how = "text" if found else None
                if found is None and base and base != span:
                    found = self.index.lookup(base)
                    how = "base" if found else None
                lookup_s += time.perf_counter() - started
                if found is not None:
                    target, table = found
            added.append(Entity(text=span, label=label, char_start=start, char_end=end,
                                score=0.0, target=target, target_source=table,
                                origin="llm", base=base, match=how))
        entities = sorted(tagged + added, key=lambda e: e.char_start)
        return record.model_copy(update={
            "entities": entities,
            "lookup_latency_s": round(lookup_s, 6),
            "refine_latency_s": round(seconds, 6),
            "refine": {
                "failed": False, "attempts": attempts,
                "tagger_entities": len(tagged), "final_entities": len(entities),
                "added": len(added), "overlapping": overlapping, "invalid": invalid,
                "added_found_in_table": sum(1 for e in added if e.target is not None),
                "added_found_by_base": sum(1 for e in added if e.match == "base"),
            },
        })


def _free_occurrence(text: str, span: str, taken: list[tuple[int, int]]) -> int:
    """First occurrence of `span` that does not overlap an entity already placed."""
    start = text.find(span)
    while start >= 0:
        end = start + len(span)
        if not any(s < end and start < t for s, t in taken):
            return start
        start = text.find(span, start + 1)
    return -1
