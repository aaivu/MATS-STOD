"""The DAG-context translation condition's context strategy.

A segment's context is its selected ancestors in the discourse graph
(`DiscourseGraph.ancestors`), rendered as source/translation pairs so that
consistency ties back to how earlier segments were actually rendered, not
just what they said. Nearest ancestors are kept when the token budget is
tight, because the nearest context is the most likely to carry the pronoun or
term the current segment depends on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import Settings
from ..io.text import estimate_tokens
from ..schemas import Segment, TranslationRecord


@dataclass
class ContextBlock:
    """What a segment is shown before its own text."""

    text: str
    seg_ids: list[str] = field(default_factory=list)
    truncated: bool = False
    selected_seg_ids: list[str] = field(default_factory=list)
    dropped_seg_ids: list[str] = field(default_factory=list)
    estimated_tokens_before: int = 0
    estimated_tokens_after: int = 0
    empty_reason: str | None = None


def _pair_lines(
    seg_ids: list[str],
    segments_by_id: dict[str, Segment],
    records: dict[str, TranslationRecord],
) -> list[str]:
    """Render ancestor segments as source/translation pairs.

    The translation is included when available, because consistency is the
    thing context is supposed to buy: showing only the source tells the model
    what was said, not how it was rendered.
    """
    lines: list[str] = []
    for sid in seg_ids:
        seg = segments_by_id[sid]
        lines.append(f"[{seg.order}] source: {seg.text}")
        rec = records.get(sid)
        if rec is not None:
            lines.append(f"[{seg.order}] translation: {rec.target_text}")
    return lines


def build_raw_parent_context(
    parent_ids: list[str],
    segments_by_id: dict[str, Segment],
    records: dict[str, TranslationRecord],
    settings: Settings,
) -> tuple[ContextBlock, dict]:
    """M4 (connected_blocks_raw_context): the direct parents' complete raw text.

    Reuses the dag_raw_context formatter (`_pair_lines`): for every direct parent, in
    reading order, its complete original source text and the translation this run
    generated for it. Nothing is summarised, extracted or truncated; an over-long
    request fails in the translator's capacity check instead. A parent without a
    finished translation is an error, never a silent source-only context. Returns the
    context and an audit record (what the model was shown, its estimated tokens).
    """
    cpt = settings.translation.chars_per_token_estimate
    parents = sorted(set(parent_ids), key=lambda sid: segments_by_id[sid].order)
    missing = [sid for sid in parents if sid not in records]
    if missing:
        raise RuntimeError(f"Cannot build raw context: parents {missing} have no translation")
    text = "\n".join(_pair_lines(parents, segments_by_id, records))
    source_tokens = sum(estimate_tokens(segments_by_id[sid].text, cpt) for sid in parents)
    target_tokens = sum(estimate_tokens(records[sid].target_text, cpt) for sid in parents)
    tokens = estimate_tokens(text, cpt) if text else 0
    audit = {
        "parent_ids": parents,
        "context_type": "raw_bilingual_direct_parents",
        "sources": [{"seg_id": sid, "text": segments_by_id[sid].text} for sid in parents],
        "translations": [{"seg_id": sid, "text": records[sid].target_text} for sid in parents],
        "prompt_context": text,
        "context_tokens_est": tokens,
        "source_context_tokens_est": source_tokens,
        "target_context_tokens_est": target_tokens,
        "truncated": False,
    }
    block = ContextBlock(
        text=text, seg_ids=parents, selected_seg_ids=parents,
        estimated_tokens_before=tokens, estimated_tokens_after=tokens,
        empty_reason=None if parents else "no_direct_parents",
    )
    return block, audit


def build_dag_context(
    parent_ids: list[str],
    segments_by_id: dict[str, Segment],
    records: dict[str, TranslationRecord],
    settings: Settings,
) -> ContextBlock:
    """The context block for a segment: its discourse-graph ancestors.

    `parent_ids` contains the ancestors selected by the caller. IDs are
    deduplicated and sorted by reading order; the earliest whole ancestor
    is dropped first until the block fits the estimated token budget.
    """
    if not parent_ids:
        return ContextBlock(text="", seg_ids=[], empty_reason="no_selected_ancestors")

    budget = settings.translation.context_token_budget
    cpt = settings.translation.chars_per_token_estimate
    selected = sorted(set(parent_ids), key=lambda sid: segments_by_id[sid].order)
    kept = list(selected)
    before = estimate_tokens("\n".join(_pair_lines(selected, segments_by_id, records)), cpt)
    truncated = False
    while kept:
        text = "\n".join(_pair_lines(kept, segments_by_id, records))
        if estimate_tokens(text, cpt) <= budget:
            return ContextBlock(
                text=text, seg_ids=kept, truncated=truncated,
                selected_seg_ids=selected, dropped_seg_ids=selected[:len(selected) - len(kept)],
                estimated_tokens_before=before, estimated_tokens_after=estimate_tokens(text, cpt),
            )
        kept.pop(0)
        truncated = True
    return ContextBlock(
        text="", seg_ids=[], truncated=truncated, selected_seg_ids=selected,
        dropped_seg_ids=selected, estimated_tokens_before=before,
        empty_reason="context_budget_exhausted",
    )
