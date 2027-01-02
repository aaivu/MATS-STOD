"""Translation dispatch, GRAFT memory, and raw-context comparison.

A document is segmented and connected through graph_pipeline. The default first
resolves terminology for every segment, then executes alternating translation
and local-memory extraction stages in reading order, merging only direct-parent
memories. The retained raw-context condition uses an all-parent barrier per
segment and depth-selected raw passages.

LangGraph is used here, and nowhere else in the pipeline, per DECISIONS.md
D25: this is the one stage with real per-node state and a use for
checkpointing. Progress is checkpointed to SQLite keyed by (run, doc_id), so
a run interrupted partway resumes from its last completed segment instead of
re-translating the document, when re-invoked against the same run directory
and thread id.
"""

from __future__ import annotations

import hashlib
import json
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from ..config import Settings
from ..evaluation.terminology import load_terminology_gold, score_terminology
from ..graph.export import write_graphml, write_json, write_mermaid
from ..io.parallel import DocPair
from ..io.runs import RunDir
from ..io.workflow_trace import WorkflowTrace
from ..llm.client import CachedLLM
from ..ner import NerAgent, NerRecord, build_tagger
from ..ner.components import ComponentIndex, add_parts, load_component_index
from ..ner.refine import NerRefiner
from ..ner.table import (
    StemEntityIndex, add_stem_matches, entity_table_paths, load_stem_index, normalize_text,
)
from ..prompts.registry import prompt_text
from ..schemas import DiscourseGraph, Segment, TranslationRecord
from ..terminology import GlossaryStore, TerminologyAgent, TerminologyRecord
from ..translation.context import ContextBlock, build_dag_context
from ..translation.memory import MemoryAgent, MemoryRecord, merge_memories
from ..translation.translator import Translator
from .graph_pipeline import build_document_graph

STRATEGY_NAME = "dag_raw_context"


def strategy_name(settings: Settings) -> str:
    return settings.translation.condition


class _TranslationState(TypedDict):
    fingerprint: str
    graph_fingerprint: str
    #: Keyed by seg_id, holding a TranslationRecord dumped to a plain dict so
    #: the checkpointer serialises it without depending on pydantic support.
    #: `operator.or_` merges the partial updates concurrent nodes each return
    #: in the same superstep, rather than one overwriting another's.
    records: Annotated[dict[str, dict[str, Any]], operator.or_]
    memories: Annotated[dict[str, dict[str, Any]], operator.or_]
    memory_contexts: Annotated[dict[str, dict[str, Any]], operator.or_]
    terminology: Annotated[dict[str, dict[str, Any]], operator.or_]


@dataclass
class DocumentTranslation:
    """Everything one document produced under its configured condition."""

    doc_id: str
    direction: str
    strategy: str
    segments: list[Segment]
    records: list[TranslationRecord]
    output_text: str
    reference_text: str | None
    source_text: str
    #: The discourse graph translation order and context were drawn from,
    #: kept so it can be exported alongside the translation that used it.
    graph: DiscourseGraph | None
    graph_stats: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    memories: list[MemoryRecord] = field(default_factory=list)
    memory_contexts: dict[str, Any] = field(default_factory=dict)
    terminology: list[TerminologyRecord] = field(default_factory=list)
    glossary_snapshot: dict[str, Any] | None = None
    terminology_evaluation: dict[str, Any] | None = None
    ner: list[NerRecord] = field(default_factory=list)

def _ner_stats(ner_records: list[NerRecord], settings: Settings) -> dict[str, Any]:
    by_type: dict[str, int] = {}
    by_table: dict[str, int] = {}
    for record in ner_records:
        for entity in record.entities:
            by_type[entity.label] = by_type.get(entity.label, 0) + 1
            if entity.target_source:
                by_table[entity.target_source] = by_table.get(entity.target_source, 0) + 1
    return {
        "ner_lookup_latency_s": round(sum(r.lookup_latency_s for r in ner_records), 6),
        "n_ner_found_by_table": dict(sorted(by_table.items())),
        "ner_enabled": settings.ner.enabled,
        "n_ner_entities": sum(by_type.values()),
        "n_ner_segments_with_entities": sum(1 for r in ner_records if r.entities),
        "ner_entity_types": dict(sorted(by_type.items())),
        "ner_latency_s": round(sum(r.latency_s for r in ner_records), 6),
        **(_refine_stats(ner_records) if settings.ner.refine != "none" else {}),
        **({"n_ner_with_parts": sum(1 for r in ner_records for e in r.entities if e.parts)}
           if settings.ner.component_table else {}),
        **({"n_ner_stem_matches": sum(1 for r in ner_records for e in r.entities
                                      if e.match == "stem")}
           if settings.ner.stem_lookup else {}),
    }


def _refine_stats(ner_records: list[NerRecord]) -> dict[str, Any]:
    """Hybrid NER: what the LLM pass changed, summed over the document's segments."""
    totals: dict[str, int] = {}
    for record in ner_records:
        for key, value in (record.refine or {}).items():
            if isinstance(value, bool):
                value = int(value)
            if isinstance(value, int):
                totals[key] = totals.get(key, 0) + value
    return {
        "ner_refine_latency_s": round(sum(r.refine_latency_s for r in ner_records), 6),
        "ner_refine": dict(sorted(totals.items())),
    }


def _extract_entities(
    pair: DocPair, ordered: list[Segment], agent: NerAgent, llm: CachedLLM,
    refiner: NerRefiner | None = None, components: ComponentIndex | None = None,
    stems: StemEntityIndex | None = None,
) -> dict[str, NerRecord]:
    """Step 3: tag every segment before translation. Recomputed on resume rather than
    checkpointed. With hybrid NER, an LLM pass then corrects each segment's entities.
    Then, if on: parts for entities with no table match, and the stem lookup for those still
    without either."""
    records: dict[str, NerRecord] = {}
    for segment in ordered:
        record = agent.extract(segment)
        if refiner is not None:
            record = refiner.refine(segment, record)
        if components is not None:
            record = add_parts(record, components)
        if stems is not None:
            record = add_stem_matches(record, stems)
        records[segment.seg_id] = record
        if llm.trace is not None:
            llm.trace.record_stage(
                "ner_extraction", "completed", doc_id=pair.doc_id, seg_id=segment.seg_id,
                entities=record.prompt_payload(), latency_s=record.latency_s,
            )
    return records


def _translation_stats(
    records: list[TranslationRecord], terminology_records: list[TerminologyRecord],
    settings: Settings,
) -> dict[str, Any]:
    n_candidates = sum(len(record.candidates) for record in terminology_records)
    n_matches = sum(len(record.matches) for record in terminology_records)
    n_unmatched = sum(len(record.unmatched_candidates) for record in terminology_records)
    lookup_total = n_matches + n_unmatched
    method_counts: dict[str, int] = {}
    source_kind_counts: dict[str, int] = {}
    for record in terminology_records:
        for match in record.matches:
            key = "+".join(match.resolution_methods)
            method_counts[key] = method_counts.get(key, 0) + 1
            source_kind_counts[match.source_term_kind] = (
                source_kind_counts.get(match.source_term_kind, 0) + 1
            )
    return {
        "n_flagged_segments": sum(1 for r in records if r.flags),
        "n_terminology_candidates": n_candidates,
        "n_terminology_matches": n_matches,
        "n_unmatched_terminology_candidates": n_unmatched,
        "glossary_hit_rate": round(n_matches / lookup_total, 4) if lookup_total else 0.0,
        "terminology_method": settings.terminology.method,
        "terminology_resolution_methods": dict(sorted(method_counts.items())),
        "terminology_source_term_kinds": dict(sorted(source_kind_counts.items())),
        "terminology_latency_s": round(sum(r.latency_s for r in terminology_records), 6),
    }


def _load_document_glossary(
    pair: DocPair, settings: Settings, llm: CachedLLM, *, active: bool,
) -> GlossaryStore | None:
    if not active:
        if llm.trace is not None:
            reason = ("terminology disabled" if not settings.terminology.enabled
                      else "translation condition has no terminology stage")
            llm.trace.record_stage("terminology_extraction", "skipped", doc_id=pair.doc_id,
                                   reason=reason)
        return None

    configured_path = settings.terminology.glossary_path
    with llm.audit_stage("glossary_loading", doc_id=pair.doc_id,
                         configured_path=configured_path) as audit:
        glossary = GlossaryStore.from_settings(settings)
        glossary.validate_direction(settings.langs.source, settings.langs.target)
        if llm.trace is not None:
            provenance = {
                "resolved_path": str(glossary.path), "version": glossary.data.version,
                "domain": glossary.data.domain, "sha256": glossary.content_hash,
                "entry_count": len(glossary.data.entries),
            }
            llm.trace.record_glossary(doc_id=pair.doc_id, configured_path=configured_path,
                                      **provenance)
            audit.update(provenance)
    return glossary


def translate_whole_document(
    pair: DocPair, settings: Settings, llm: CachedLLM, *, evaluate: bool = True
) -> DocumentTranslation:
    """One whole-document translation request, with optional terminology lookup.

    A single Segment is an output record, not a segmentation operation. The
    complete source is sent unchanged apart from the shared newline masking.
    References are retained only for the later evaluation stage.
    """
    segments: list[Segment] = []
    records: list[TranslationRecord] = []
    terminology_records: list[TerminologyRecord] = []
    glossary = _load_document_glossary(pair, settings, llm, active=settings.terminology.enabled)
    if llm.trace is not None:
        for stage in ("parsing", "segmentation", "edge_inference", "graph_assembly",
                      "memory_extraction"):
            llm.trace.record_stage(stage, "skipped", doc_id=pair.doc_id,
                                   reason="whole-document translation")
    if pair.source_text.strip():
        segment = Segment(
            seg_id=f"{pair.doc_id}:document", doc_id=pair.doc_id, order=0,
            text=pair.source_text, char_start=0, char_end=len(pair.source_text),
        )
        segments.append(segment)
        terminology = None
        if glossary is not None:
            terminology = TerminologyAgent(settings, llm, glossary).extract(segment)
            terminology_records.append(terminology)
        records.append(Translator(settings, llm, glossary).translate_segment(
            segment, ContextBlock(text="", empty_reason="single_llm_document"),
            "single_llm_document", terminology=terminology,
        ))
    elif llm.trace is not None:
        if glossary is not None:
            llm.trace.record_stage("terminology_extraction", "skipped", doc_id=pair.doc_id,
                                   reason="empty source document")
        llm.trace.record_stage("translation", "skipped", doc_id=pair.doc_id,
                               reason="empty source document")
    terminology_evaluation = None
    if glossary is not None and evaluate and segments:
        gold = load_terminology_gold(
            settings.paths.gold_terminology, pair.doc_id,
            settings.langs.source, pair.source_text,
        )
        if gold is not None:
            terminology_evaluation = score_terminology(
                gold, pair.source_text, segments, terminology_records, records,
                glossary, settings.langs.source, settings.langs.target,
            )
    return DocumentTranslation(
        doc_id=pair.doc_id, direction=pair.direction, strategy="single_llm_document",
        segments=segments, records=records,
        output_text=records[0].target_text if records else "",
        source_text=pair.source_text, reference_text=pair.reference_text, graph=None,
        stats=_translation_stats(records, terminology_records, settings),
        terminology=terminology_records,
        glossary_snapshot=glossary.snapshot() if glossary is not None else None,
        terminology_evaluation=terminology_evaluation,
    )


def _make_node(
    seg_id: str,
    parent_ids: list[str],
    context_ids: list[str],
    segments_by_id: dict[str, Segment],
    settings: Settings,
    translator: Translator,
    ner: NerRecord | None = None,
):
    def node(state: _TranslationState) -> dict[str, Any]:
        records = {sid: TranslationRecord.model_validate(r) for sid, r in state["records"].items()}
        missing = sorted(set(parent_ids + context_ids) - records.keys())
        if missing:
            raise RuntimeError(f"Cannot translate {seg_id}: missing dependency records {missing}")
        context = build_dag_context(context_ids, segments_by_id, records, settings)
        extra = {"ner": ner} if ner is not None else {}
        record = translator.translate_segment(segments_by_id[seg_id], context, STRATEGY_NAME,
                                              **extra)
        return {"records": {seg_id: record.model_dump(mode="json")}}

    return node


def _build_graph_app(
    graph: DiscourseGraph,
    segments_by_id: dict[str, Segment],
    settings: Settings,
    translator: Translator,
    ner_records: dict[str, NerRecord] | None = None,
):
    """A LangGraph StateGraph with one node per segment, wired from `graph`'s edges."""
    builder = StateGraph(_TranslationState)
    parents_of = {s.seg_id: graph.parents(s.seg_id) for s in graph.segments}
    children_of = {s.seg_id: graph.children(s.seg_id) for s in graph.segments}

    for seg_id, parent_ids in parents_of.items():
        context_ids = graph.ancestors(seg_id, settings.translation.dag_context_depth)
        node = _make_node(seg_id, parent_ids, context_ids, segments_by_id, settings, translator,
                          (ner_records or {}).get(seg_id))
        builder.add_node(seg_id, node)

    for seg_id, parent_ids in parents_of.items():
        if not parent_ids:
            builder.add_edge(START, seg_id)
        else:
            builder.add_edge(parent_ids, seg_id)
        if not children_of[seg_id]:
            builder.add_edge(seg_id, END)

    return builder


def _build_memory_app(
    graph: DiscourseGraph,
    settings: Settings,
    llm: CachedLLM,
    glossary: GlossaryStore | None = None,
    ner_records: dict[str, NerRecord] | None = None
):
    """Run terminology before reading-order translation, with memory for GRAFT."""
    builder = StateGraph(_TranslationState)
    segments = {s.seg_id: s for s in graph.segments}
    condition = settings.translation.condition
    agent = MemoryAgent(settings, llm) if settings.translation.uses_graph_memory else None
    terminology_agent: TerminologyAgent | None = None
    if settings.terminology.enabled:
        glossary = glossary or GlossaryStore.from_settings(settings)
        glossary.validate_direction(settings.langs.source, settings.langs.target)
        terminology_agent = TerminologyAgent(settings, llm, glossary)
    translator = Translator(settings, llm, glossary)

    def terminology_node(sid):
        def run(state):
            assert terminology_agent is not None
            record = terminology_agent.extract(segments[sid])
            return {"terminology": {sid: record.model_dump(mode="json")}}

        return run

    def translation_node(sid):
        def run(state):
            if agent is None:
                context = ContextBlock(text="", empty_reason=condition)
            else:
                memories = {k: MemoryRecord.model_validate(v)
                            for k, v in state["memories"].items()}
                context, audit = merge_memories(graph.parents(sid), segments, memories)
            terminology = None
            if settings.terminology.enabled:
                raw = state["terminology"].get(sid)
                if raw is None:
                    raise RuntimeError(f"Cannot translate {sid}: terminology prepass is incomplete")
                terminology = TerminologyRecord.model_validate(raw)
            record = translator.translate_segment(
                segments[sid], context, condition, terminology,
                ner=(ner_records or {}).get(sid),
            )
            update = {"records": {sid: record.model_dump(mode="json")}}
            if agent is not None:
                update["memory_contexts"] = {sid: audit}
            return update
        return run

    def memory_node(sid):
        def run(state):
            assert agent is not None
            record = TranslationRecord.model_validate(state["records"][sid])
            memory = agent.extract(segments[sid], record)
            return {"memories": {sid: memory.model_dump(mode="json")}}
        return run

    ordered = sorted(graph.segments, key=lambda s: s.order)
    previous: str | list[str] = START
    if terminology_agent is not None:
        terminology_nodes: list[str] = []
        for segment in ordered:
            name = f"terminology_{segment.order}"
            builder.add_node(name, terminology_node(segment.seg_id))
            builder.add_edge(START, name)
            terminology_nodes.append(name)
        # A list-valued edge is an all-node barrier: no translation starts
        # until the terminology record for every segment has checkpointed.
        previous = terminology_nodes

    for segment in ordered:
        sid = segment.seg_id
        trans, mem = f"translate_{segment.order}", f"memory_{segment.order}"
        builder.add_node(trans, translation_node(sid))
        builder.add_edge(previous, trans)
        previous = trans
        if agent is not None:
            builder.add_node(mem, memory_node(sid))
            builder.add_edge(trans, mem)
            previous = mem
    builder.add_edge(previous, END)
    return builder


def _reassemble(source_text: str, ordered: list[Segment], records: list[TranslationRecord]) -> str:
    """Join translated segments with the exact whitespace that separated their sources.

    A fixed separator (a blank line, a single join character) would be a
    guess; the source text already says what stood between two segments,
    whether that is a paragraph break, a single line break inside a letter
    header, or nothing at all.
    """
    parts: list[str] = []
    for i, (seg, rec) in enumerate(zip(ordered, records, strict=True)):
        if i > 0:
            parts.append(source_text[ordered[i - 1].char_end : seg.char_start])
        parts.append(rec.target_text)
    return "".join(parts)


class CheckpointCompatibilityError(RuntimeError):
    """Saved state belongs to a different input or execution contract."""


def _fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def translate_document(
    pair: DocPair,
    settings: Settings,
    llm: CachedLLM,
    checkpointer: BaseCheckpointSaver | None,
    *,
    evaluate: bool = True,
    restart_unfinished: bool = False,
) -> DocumentTranslation:
    """Translate directly or build and execute the selected graph condition.

    `restart_unfinished`: the caller knows this document has no finished translation; if its
    checkpoint was made with a different graph, start it again instead of failing."""
    if settings.translation.condition == "single_llm_document":
        if settings.ner.enabled:
            raise ValueError("NER is only wired into the graph translation conditions")
        return translate_whole_document(pair, settings, llm, evaluate=evaluate)
    if checkpointer is None:
        raise ValueError("Graph translation requires a checkpointer")
    condition = settings.translation.condition
    uses_memory = settings.translation.uses_graph_memory
    terminology_pipeline = uses_memory or condition == "independent_blocks"
    terminology_active = terminology_pipeline and settings.terminology.enabled
    ner_agent = NerAgent(settings, build_tagger(settings)) if settings.ner.enabled else None
    glossary = _load_document_glossary(pair, settings, llm, active=terminology_active)
    if llm.trace is not None and not uses_memory:
        reason = "independent block translation" if condition == "independent_blocks" else (
            "raw-context translation"
        )
        llm.trace.record_stage("memory_extraction", "skipped", doc_id=pair.doc_id,
                               reason=reason)
    prompt_versions = [
        settings.segmentation.prompt_version,
        settings.graph.prompt_version,
        settings.translation.prompt_version,
        settings.memory.prompt_version,
    ]
    if condition == "independent_blocks":
        prompt_versions = [settings.translation.prompt_version]
    elif condition == "connected_blocks":
        prompt_versions.remove(settings.segmentation.prompt_version)
    if terminology_active:
        prompt_versions.append(settings.terminology.prompt_version)
    if settings.ner.enabled and settings.ner.refine != "none":
        prompt_versions.append(settings.ner.add_prompt_version if settings.ner.refine == "add"
                               else settings.ner.refine_prompt_version)
    config = {"configurable": {"thread_id": f"{pair.direction}:{pair.doc_id}"}}
    checkpoint_settings = settings.model_dump(mode="json")
    if checkpoint_settings.get("graph_llm") is None:                            # NEW
        # Runs without a second model keep the same execution contract as before.  # NEW
        checkpoint_settings.pop("graph_llm", None)
    if checkpoint_settings.get("relation", {}).get("method") == "llm":
        # LLM runs keep the same execution contract as before the relation setting existed.
        checkpoint_settings.pop("relation", None)
    if settings.segmentation_input_unit == "sentence":
        # Sentence mode has the same execution contract as pre-section runs.
        del checkpoint_settings["segmentation"]["input_unit"]
    if not settings.ner.enabled:
        # NER off has the same execution contract as pre-NER runs.
        del checkpoint_settings["ner"]
    elif settings.ner.refine == "none":
        # Without the LLM pass, the contract is the same as before hybrid NER existed.
        for key in ("refine", "refine_prompt_version", "add_prompt_version",
                    "refine_max_output_tokens"):
            del checkpoint_settings["ner"][key]
    if settings.ner.enabled and settings.ner.component_table is None:
        # Same contract as before component-wise lookup existed.
        del checkpoint_settings["ner"]["component_table"]
    if settings.ner.enabled and not settings.ner.stem_lookup:
        # Same contract as before morphology-aware lookup existed.
        del checkpoint_settings["ner"]["stem_lookup"]
    if not settings.terminology.whole_words:
        # Same contract as before whole-word term matching existed.
        del checkpoint_settings["terminology"]["whole_words"]
    fingerprint = _fingerprint({
        "execution_version": 5,
        "source": pair.source_text,
        "settings": checkpoint_settings,
        "prompts": {v: prompt_text(v) for v in prompt_versions},
        "glossary_hash": glossary.content_hash if glossary is not None else None,
        **({"ner_model": ner_agent.tagger.fingerprint} if ner_agent is not None else {}),
        "provider": llm.provider.provider,
        "model": llm.model,
    })
    checkpoint = checkpointer.get_tuple(config)
    saved = checkpoint.checkpoint.get("channel_values", {}) if checkpoint else {}
    if checkpoint and saved.get("fingerprint") != fingerprint:
        if not restart_unfinished:
            raise CheckpointCompatibilityError(
                "Checkpoint is legacy or incompatible with this source/configuration. "
                "Use a fresh --run-id; existing checkpoints were left unchanged."
            )
        # The caller knows this document has no finished translation (--skip-done): its
        # partial state was made with other prompts or settings, so start it again.
        checkpointer.delete_thread(config["configurable"]["thread_id"])
        checkpoint, saved = None, {}
    doc = build_document_graph(pair, settings, llm)
    graph_fingerprint = _fingerprint({
        "segments": [s.model_dump(mode="json") for s in doc.graph.segments],
        "edges": sorted(e.key() for e in doc.graph.edges),
    })
    if checkpoint and saved.get("graph_fingerprint") != graph_fingerprint:
        if not restart_unfinished:
            raise CheckpointCompatibilityError(
                "Rebuilt graph differs from the checkpoint. Use a fresh --run-id."
            )
        # Segmentation and edges are LLM decisions: without a cache, a retry of a document
        # that failed part-way can build a different graph, and the old partial state can
        # never be resumed. The caller knows this document is unfinished, so its partial
        # state is discarded and it is translated from the start, with the new graph.
        checkpointer.delete_thread(config["configurable"]["thread_id"])
        checkpoint, saved = None, {}
    ordered = sorted(doc.graph.segments, key=lambda s: s.order)

    if not ordered:
        if llm.trace is not None:
            if terminology_active:
                llm.trace.record_stage("terminology_extraction", "skipped", doc_id=pair.doc_id,
                                       reason="no segments")
            if uses_memory:
                llm.trace.record_stage("memory_extraction", "skipped", doc_id=pair.doc_id,
                                       reason="no segments")
            llm.trace.record_stage("translation", "skipped", doc_id=pair.doc_id,
                                   reason="no segments")
        return DocumentTranslation(
            doc_id=pair.doc_id,
            direction=pair.direction,
            strategy=strategy_name(settings),
            segments=[],
            records=[],
            output_text="",
            reference_text=pair.reference_text,
            source_text=pair.source_text,
            graph=doc.graph,
            graph_stats=doc.stats,
            stats={
                "n_flagged_segments": 0,
                "n_terminology_candidates": 0,
                "n_terminology_matches": 0,
                "n_unmatched_terminology_candidates": 0,
                "glossary_hit_rate": 0.0,
                "terminology_method": settings.terminology.method,
                "terminology_resolution_methods": {},
                "terminology_source_term_kinds": {},
                "terminology_latency_s": 0.0,
                **_ner_stats([], settings),
            },
            glossary_snapshot=glossary.snapshot() if glossary is not None else None,
        )

    if checkpoint and llm.trace is not None:
        for channel, stage in (
            ("terminology", "terminology_extraction"), ("records", "translation"),
            ("memories", "memory_extraction"),
        ):
            reused_ids = set(saved.get(channel, {}))
            # Successful parallel nodes can have pending writes even when
            # another node prevented the whole superstep from committing.
            for _, pending_channel, values in checkpoint.pending_writes or []:
                if pending_channel == channel:
                    reused_ids.update(values)
            for segment in ordered:
                if segment.seg_id in reused_ids:
                    llm.trace.reuse_stage(stage, pair.doc_id, segment.seg_id)

    refiner = (NerRefiner(settings, llm, ner_agent.index)
               if ner_agent is not None and settings.ner.refine != "none" else None)
    components = (load_component_index(
        settings.ner.component_table, tuple(entity_table_paths(settings.ner.entity_table)),
        settings.langs.source, settings.langs.target)
        if ner_agent is not None and settings.ner.component_table else None)
    stems = (load_stem_index(
        tuple(str(Path(p)) for p in entity_table_paths(settings.ner.entity_table)),
        settings.langs.source, settings.langs.target)
        if ner_agent is not None and settings.ner.stem_lookup and settings.ner.entity_table
        else None)
    ner_records = (_extract_entities(pair, ordered, ner_agent, llm, refiner, components, stems)
                if ner_agent is not None else {})
    segments_by_id = {s.seg_id: s for s in ordered}
    translator = Translator(settings, llm)
    if terminology_pipeline:
        builder = _build_memory_app(doc.graph, settings, llm, glossary, ner_records)
    else:
        builder = _build_graph_app(doc.graph, segments_by_id, settings, translator, ner_records)
    app = builder.compile(checkpointer=checkpointer)

    config = {
        "configurable": {"thread_id": f"{pair.direction}:{pair.doc_id}"},
        # Baseline uses one parallel terminology superstep, then two stages per
        # segment: translation and memory extraction.
        "recursion_limit": 2 * len(ordered) + 12,
    }
    # Invoking with a fresh input always (re)starts the thread from scratch,
    # discarding whatever the checkpointer already has for it. Resuming means
    # invoking with `None`, which tells LangGraph to continue the existing
    # thread's state instead — the entire reason a checkpointer was worth
    # adding (D25).
    initial = {"records": {}, "memories": {}, "memory_contexts": {}, "terminology": {},
               "fingerprint": fingerprint, "graph_fingerprint": graph_fingerprint}
    final_state = app.invoke(None if checkpoint else initial, config=config)

    records_by_id = {
        seg_id: TranslationRecord.model_validate(rec)
        for seg_id, rec in final_state["records"].items()
    }
    records = [records_by_id[s.seg_id] for s in ordered]
    output = _reassemble(pair.source_text, ordered, records)

    terminology_records = [
        TerminologyRecord.model_validate(final_state["terminology"][s.seg_id])
        for s in ordered
        if s.seg_id in final_state.get("terminology", {})
    ]
    stats = _translation_stats(records, terminology_records, settings)
    ner_list = [ner_records[s.seg_id] for s in ordered if s.seg_id in ner_records]
    stats.update(_ner_stats(ner_list, settings))

    terminology_evaluation = None
    if glossary is not None and evaluate:
        gold = load_terminology_gold(
            settings.paths.gold_terminology,
            pair.doc_id,
            settings.langs.source,
            pair.source_text,
        )
        if gold is not None:
            terminology_evaluation = score_terminology(
                gold,
                pair.source_text,
                ordered,
                terminology_records,
                records,
                glossary,
                settings.langs.source,
                settings.langs.target,
            )

    return DocumentTranslation(
        doc_id=pair.doc_id,
        direction=pair.direction,
        strategy=strategy_name(settings),
        segments=ordered,
        records=records,
        output_text=output,
        reference_text=pair.reference_text,
        source_text=pair.source_text,
        graph=doc.graph,
        graph_stats=doc.stats,
        stats=stats,
        memories=[MemoryRecord.model_validate(final_state["memories"][s.seg_id])
                  for s in ordered if s.seg_id in final_state.get("memories", {})],
        memory_contexts=final_state.get("memory_contexts", {}),
        terminology=terminology_records,
        glossary_snapshot=glossary.snapshot() if glossary is not None else None,
        terminology_evaluation=terminology_evaluation,
        ner=ner_list,
    )


def _entity_lookup_rows(result: DocumentTranslation) -> list[dict[str, Any]]:
    """One row per entity: whether the entity table had it, and whether its term reached the output."""
    outputs = {record.seg_id: record.target_text for record in result.records}
    rows: list[dict[str, Any]] = []
    for ner_record in result.ner:
        output = normalize_text(outputs.get(ner_record.seg_id, ""))
        for entity in ner_record.entities:
            term = entity.target
            rows.append({
                "seg_id": ner_record.seg_id,
                "source_text": entity.text,
                "type": entity.label,
                "status": "found" if term is not None else "not_found",
                "target_term": term,
                "table": entity.target_source,
                "term_in_output": (normalize_text(term) in output) if term is not None else None,
                **({"origin": entity.origin, "base": entity.base, "match": entity.match}
                   if entity.origin is not None else {}),
                **({"parts": [{**p, "term_in_output": normalize_text(p["target"]) in output}
                              for p in entity.parts]} if entity.parts else {}),
            })
    return rows


def write_document_artifacts(
    run: RunDir, result: DocumentTranslation, trace: WorkflowTrace | None = None,
) -> None:
    """Persist one document's artifacts so any stage can be re-run alone."""
    base = run.subdir("documents") / result.doc_id
    base.mkdir(parents=True, exist_ok=True)
    run.write_json(f"documents/{result.doc_id}/segments.json", result.segments)
    run.write_json(f"documents/{result.doc_id}/records.json", result.records)
    if run.settings.translation.uses_graph_memory:
        run.write_json(f"documents/{result.doc_id}/memories.json", result.memories)
        run.write_json(f"documents/{result.doc_id}/memory_contexts.json", result.memory_contexts)
    if result.terminology:
        run.write_json(f"documents/{result.doc_id}/terminology.json", result.terminology)
    if result.ner:
        run.write_json(f"documents/{result.doc_id}/ner.json", result.ner)
        run.write_json(f"documents/{result.doc_id}/entity_lookup.json",
                       _entity_lookup_rows(result))
    if result.terminology_evaluation is not None:
        run.write_json(
            f"documents/{result.doc_id}/terminology_evaluation.json",
            result.terminology_evaluation,
        )
    if result.glossary_snapshot is not None:
        snapshot_path = Path(run.path) / "glossary_snapshot.json"
        if snapshot_path.exists():
            if run.read_json("glossary_snapshot.json") != result.glossary_snapshot:
                raise RuntimeError("run glossary snapshot differs from this document")
        else:
            run.write_json("glossary_snapshot.json", result.glossary_snapshot)
    run.write_text(f"documents/{result.doc_id}/translation.txt", result.output_text + "\n")
    run.write_json(f"documents/{result.doc_id}/evaluation_input.json", {
        "source": result.source_text, "reference": result.reference_text,
    })
    run.write_json(
        f"documents/{result.doc_id}/stats.json",
        {"stats": result.stats, "graph_stats": result.graph_stats, "direction": result.direction},
    )
    if result.segments and result.graph is not None:
        write_json(result.graph, base / "graph.json")
        write_mermaid(result.graph, base / "graph.mmd")
        write_graphml(result.graph, base / "graph.graphml")
    if trace is not None:
        artifacts = {
            "segments": "segments.json", "records": "records.json",
            "translation": "translation.txt", "stats": "stats.json",
        }
        if result.ner:
            artifacts["ner"] = "ner.json"
        if run.settings.translation.uses_graph_memory:
            artifacts.update(memories="memories.json", memory_contexts="memory_contexts.json")
        if result.terminology:
            artifacts["terminology"] = "terminology.json"
        if result.terminology_evaluation is not None:
            artifacts["terminology_evaluation"] = "terminology_evaluation.json"
        if result.segments and result.graph is not None:
            artifacts["graph"] = "graph.json"
        paths = {key: trace.artifact(f"documents/{result.doc_id}/{name}")
                 for key, name in artifacts.items()}
        if result.glossary_snapshot is not None:
            paths["glossary_snapshot"] = trace.artifact("glossary_snapshot.json")
        trace.record_stage("document_artifacts", "completed", doc_id=result.doc_id,
                           artifacts=paths)


def checkpoint_path(run: RunDir) -> Path:
    """Where this run's LangGraph checkpoints live.

    One file per run, with documents distinguished by thread id, rather than
    one file per document: the checkpointer's own SQLite connection already
    serialises concurrent writers, and one small file is easier to inspect or
    delete than many.
    """
    p = Path(run.path) / "checkpoints.sqlite"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
