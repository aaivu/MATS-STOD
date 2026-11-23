"""Fixed-context experiments over existing sentence lines.

Optional E1 scans target sentences; no splitting, segmentation or graphs run.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import Settings
from ..llm.client import CachedLLM
from ..schemas import Segment, TranslationRecord
from ..terminology import GlossaryStore, TerminologyAgent
from ..translation.context import ContextBlock
from ..translation.translator import Translator

MODE = "fixed_context_translation_only"
E1_MODE = "fixed_context_e1"
MODES = {MODE, E1_MODE}


def build_terminology_agent(settings: Settings, llm: CachedLLM) -> TerminologyAgent | None:
    """Load the E1 glossary once, before any translation requests."""
    if settings.translation.condition == MODE:
        return None
    if settings.translation.condition != E1_MODE:
        raise ValueError("Use a fixed-context experiment configuration")
    if not settings.terminology.enabled or settings.terminology.method != "python_scan":
        raise ValueError("fixed_context_e1 requires terminology.enabled: true and method: python_scan")
    glossary = GlossaryStore.from_settings(settings)
    glossary.validate_direction(settings.langs.source, settings.langs.target)
    return TerminologyAgent(settings, llm, glossary)



def load_sentences(path: Path, doc_id: str) -> list[Segment]:
    """Read existing sentence-per-line text or sentence JSON, preserving order.

    Entries are strings or objects with text (and optional seg_id/sentence_id).
    Existing offsets and IDs are retained; missing offsets are synthetic and
    used only for the existing result schema, never for sentence selection.
    """
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(raw)
        items = payload.get("sentences") if isinstance(payload, dict) else payload
    else:
        # Line boundaries are already supplied by the dataset. Never inspect
        # punctuation, abbreviations, or sentence-ending rules.
        items = []
        cursor = 0
        for line in raw.splitlines(keepends=True):
            text = line.rstrip("\r\n")
            if text.strip():
                items.append({"text": text, "char_start": cursor,
                              "char_end": cursor + len(text)})
            cursor += len(line)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected nonempty sentence-per-line text or an ordered JSON sentence list")
    sentences = []
    offset = 0
    for i, item in enumerate(items):
        entry = {"text": item} if isinstance(item, str) else item
        if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
            raise ValueError(f"{path}: sentence {i + 1} must contain text")
        text = entry["text"]
        if not text.strip():
            raise ValueError(f"{path}: sentence {i + 1} is empty")
        if "doc_id" in entry and entry["doc_id"] != doc_id:
            raise ValueError(f"{path}: sentence belongs to a different document")
        start = entry.get("char_start", offset)
        end = entry.get("char_end", start + len(text))
        sentences.append(Segment(
            seg_id=str(entry.get("seg_id", entry.get("sentence_id", f"{doc_id}:s{i + 1}"))),
            doc_id=doc_id, order=i, text=text, char_start=start, char_end=end,
            metadata={"input_order": entry.get("order", i)},
        ))
        offset = end + 1
    if len({s.seg_id for s in sentences}) != len(sentences):
        raise ValueError(f"{path}: duplicate sentence IDs")
    return sentences


def translate_sentences(
    sentences: list[Segment], settings: Settings, llm: CachedLLM,
    terminology_agent: TerminologyAgent | None = None,
) -> list[TranslationRecord]:
    if settings.translation.condition not in MODES:
        raise ValueError("Use a fixed-context experiment configuration")
    if settings.translation.condition == E1_MODE:
        terminology_agent = terminology_agent or build_terminology_agent(settings, llm)
    else:
        terminology_agent = None
    if len({s.doc_id for s in sentences}) > 1:
        raise ValueError("A context window must stay within one document")
    if len({s.seg_id for s in sentences}) != len(sentences):
        raise ValueError("Duplicate sentence IDs")
    translator = Translator(settings, llm)
    records = []
    for i, target in enumerate(sentences):
        previous = sentences[max(0, i - settings.translation.context_before):i]
        following = sentences[i + 1:i + 1 + settings.translation.context_after]
        context_ids = [s.seg_id for s in previous + following]
        context = ContextBlock(
            text="Previous context:\n" + "\n".join(s.text for s in previous)
                 + "\n\nFollowing context:\n" + "\n".join(s.text for s in following),
            seg_ids=context_ids, selected_seg_ids=context_ids,
        )
        terminology = terminology_agent.extract(target) if terminology_agent else None
        record = translator.translate_segment(
            target, context, settings.translation.condition, terminology
        )
        if terminology is not None:
            record.metadata["terminology"] = terminology.model_dump(mode="json")
        record.metadata.update(
            previous_context=[s.text for s in previous],
            target_source=target.text,
            following_context=[s.text for s in following],
            previous_context_seg_ids=[s.seg_id for s in previous],
            following_context_seg_ids=[s.seg_id for s in following],
        )
        records.append(record)
    return records


def assemble_translation(
    path: Path, sentences: list[Segment], records: list[TranslationRecord],
) -> str:
    """Replace supplied sentence spans, retaining all input separators."""
    if len(records) != len(sentences) or any(
        record.seg_id != sentence.seg_id
        for sentence, record in zip(sentences, records)
    ):
        raise ValueError("Translations must match the supplied sentences in order")
    if path.suffix.lower() == ".json":
        return "\n".join(record.target_text for record in records) + "\n"
    raw = path.read_text(encoding="utf-8")
    parts = []
    cursor = 0
    for sentence, record in zip(sentences, records):
        if sentence.char_start < cursor or raw[sentence.char_start:sentence.char_end] != sentence.text:
            raise ValueError("Sentence offsets do not match the original input")
        parts.extend([raw[cursor:sentence.char_start], record.target_text])
        cursor = sentence.char_end
    parts.append(raw[cursor:])
    return "".join(parts)
