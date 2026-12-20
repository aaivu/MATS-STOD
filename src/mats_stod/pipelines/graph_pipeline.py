"""Graph-building pipeline.

Segments a document, runs pass 1 (deterministic structural edges) and pass 2
(the configured inferrer), assembles the result and writes the artifacts.
Kept apart from translation so that building a graph costs only edge calls,
and so a graph can be rebuilt from a cache without retranslating anything.

Structural edges are merged first, so that when a deterministic edge and an
inferred one describe the same pair the deterministic one is the copy that
survives deduplication.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Settings
from ..evaluation.annotate import gold_stem
from ..evaluation.edge_score import (
    EdgeScore,
    build_report_section,
    load_gold_edges,
    score_edges,
)
from ..graph.assemble import assemble_graph
from ..graph.export import write_graphml, write_json, write_mermaid
from ..graph.graft_edges import GraftPairwiseEdgeInferrer
from ..graph.stats import aggregate_graph_stats, graph_stats
from ..graph.structural_edges import infer_structural_edges
from ..io.parallel import DocPair
from ..io.runs import RunDir
from ..llm.client import CachedLLM
from ..llm.factory import graph_llm_for
from ..schemas import DiscourseGraph
from .segment_pipeline import segment_document


@dataclass
class DocumentGraph:
    doc_id: str
    direction: str
    source_lang: str
    graph: DiscourseGraph
    stats: dict[str, Any] = field(default_factory=dict)


class BaselineConfigurationError(ValueError):
    """A graph ablation must not be labeled as the GRAFT baseline."""


def build_document_graph(pair: DocPair, settings: Settings, llm: CachedLLM) -> DocumentGraph:
    """Segment one document and build its discourse graph."""
    if settings.translation.uses_graph_memory and (
        settings.graph.max_parents > 0 or settings.graph.max_pair_distance is not None
        or settings.graph.transitive_reduction
    ):
        raise BaselineConfigurationError(
            f"{settings.translation.condition} requires max_parents: 0, max_pair_distance: null, "
            "transitive_reduction: false. Choose dag_raw_context for graph ablations."
        )
    if (settings.relation.method in ("sequential", "lexical_tfidf", "semantic_labse",
                                     "semantic_bge_m3")
            and not settings.translation.keeps_blank_line_blocks):
        raise ValueError(f"relation.method: {settings.relation.method} needs translation."
                         "condition: connected_blocks (one structural block = one segment)")
    llm = graph_llm_for(settings, llm)
    t_start = time.perf_counter()
    seg = segment_document(pair, settings, llm)
    t_blocks = time.perf_counter()
    if settings.translation.condition == "independent_blocks":
        graph = DiscourseGraph(doc_id=pair.doc_id, segments=seg.segments)
        return DocumentGraph(
            doc_id=pair.doc_id,
            direction=pair.direction,
            source_lang=pair.source_lang,
            graph=graph,
            stats={
                **graph_stats(graph),
                "segmenter": seg.stats["segmenter"],
                "input_unit": seg.stats["input_unit"],
                "n_input_units": seg.stats["n_input_units"],
            },
        )
    if settings.relation.method == "sequential":
        from ..relation.sequential import SequentialEdgeInferrer
        inferrer = SequentialEdgeInferrer(settings)
    elif settings.relation.method == "lexical_tfidf":
        from ..relation.lexical import LexicalEdgeInferrer
        inferrer = LexicalEdgeInferrer(settings)
    elif settings.relation.method == "semantic_labse":
        from ..relation.semantic import SemanticEdgeInferrer
        inferrer = SemanticEdgeInferrer(settings)
    elif settings.relation.method == "labse":
        from ..relation.labse import LabseEdgeInferrer
        inferrer = LabseEdgeInferrer(settings)
    elif settings.relation.method == "bge_reranker":
        from ..relation.reranker import RerankerEdgeInferrer
        inferrer = RerankerEdgeInferrer(settings)
    elif settings.relation.method == "nli":
        from ..relation.nli import NliEdgeInferrer
        inferrer = NliEdgeInferrer(settings)
    elif settings.relation.method == "labse_dcba":
        from ..relation.dcba import DcbaEdgeInferrer
        inferrer = DcbaEdgeInferrer(settings)
    elif settings.relation.method in ("semantic_labse", "semantic_bge_m3"):
        from ..relation.semantic import SemanticEdgeInferrer
        inferrer = SemanticEdgeInferrer(settings)
    else:
        inferrer = GraftPairwiseEdgeInferrer(settings, llm)

    structural = []
    if not settings.translation.uses_graph_memory:
        with llm.audit_stage("structural_edges", doc_id=pair.doc_id) as audit:
            structural = infer_structural_edges(seg.document, seg.segments)
            audit.update(n_edges=len(structural))
    elif llm.trace is not None:
        llm.trace.record_stage("structural_edges", "skipped", doc_id=pair.doc_id,
                               reason="GRAFT uses continuation and inferred edges")
    with llm.audit_stage("edge_inference", doc_id=pair.doc_id) as audit:
        inferred = inferrer.infer(seg.segments)
        audit.update(stats=inferred.stats)

    with llm.audit_stage("graph_assembly", doc_id=pair.doc_id) as audit:
        graph, assembly = assemble_graph(
            doc_id=seg.doc_id,
            segments=seg.segments,
            proposed=[*structural, *inferred.edges],
            settings=settings,
            raw_text=seg.document.raw_text,
        )
        audit.update(stats=assembly.as_dict())
    t_graph = time.perf_counter()

    stats = graph_stats(graph)
    stats.update(
        {
            "edge_inferrer": inferrer.name,
            "segmenter": seg.stats.get("segmenter"),
            "input_unit": seg.stats.get("input_unit"),
            "n_input_units": seg.stats.get("n_input_units"),
            "n_structural_proposed": len(structural),
            "n_inferred_proposed": len(inferred.edges),
            "assembly": assembly.as_dict(),
            # Wall-clock, CPU-side: parsing + block preparation, then edges + assembly.
            "timing": {
                "block_identification_s": round(t_blocks - t_start, 6),
                "graph_construction_s": round(t_graph - t_blocks, 6),
            },
        }
    )
    stats.update({f"inferrer_{k}": v for k, v in inferred.stats.items() if k != "inferrer"})
    for key in ("boundaries", "relation_seconds", "n_chunked_blocks", "merge_threshold",
                "truncated_pairs", "n_truncated_pairs", "hypothesis", "label_index", "dcba"):
        if key in seg.stats:
            stats[f"segmentation_{key}"] = seg.stats[key]

    return DocumentGraph(
        doc_id=seg.doc_id,
        direction=seg.direction,
        source_lang=seg.document.source_lang,
        graph=graph,
        stats=stats,
    )


def score_against_gold(doc: DocumentGraph, settings: Settings) -> EdgeScore | None:
    """Score one graph if gold edges exist for it in this source language.

    Gold is language-specific for the same reason segmentation gold is: the
    two sides of a pair are different documents, annotated separately.
    """
    stem = gold_stem(doc.doc_id, doc.source_lang)
    gold_path = Path(settings.paths.gold_edges) / f"{stem}.json"
    if not gold_path.exists():
        return None
    return score_edges(doc.doc_id, doc.graph, load_gold_edges(gold_path))


def run_graph_build(
    pairs: list[DocPair],
    settings: Settings,
    llm: CachedLLM,
    run: RunDir,
) -> dict[str, Any]:
    """Build a graph for every document, score where possible, write artifacts."""
    results: list[DocumentGraph] = []
    scores: list[EdgeScore] = []

    for pair in pairs:
        doc = build_document_graph(pair, settings, llm)
        results.append(doc)

        base = run.subdir("documents") / doc.doc_id
        write_json(doc.graph, base / "graph.json")
        write_mermaid(doc.graph, base / "graph.mmd")
        write_graphml(doc.graph, base / "graph.graphml")
        run.write_json(f"documents/{doc.doc_id}/graph_stats.json", doc.stats)
        if llm.trace is not None:
            llm.trace.record_stage(
                "document_artifacts", "completed", doc_id=doc.doc_id, artifacts={
                    "graph": llm.trace.artifact(f"documents/{doc.doc_id}/graph.json"),
                    "stats": llm.trace.artifact(f"documents/{doc.doc_id}/graph_stats.json"),
                },
            )
        run.log(
            "graph_built",
            doc_id=doc.doc_id,
            direction=doc.direction,
            n_edges=doc.stats["n_edges"],
            adjacent_only_share=doc.stats["adjacent_only_share"],
            llm_calls=doc.stats.get("inferrer_llm_calls", 0),
        )

        score = score_against_gold(doc, settings)
        if score is not None:
            scores.append(score)

    out: dict[str, Any] = {"graph_stats": _aggregate(results)}
    if scores:
        out["edge_scores"] = build_report_section(scores)
    else:
        out["notes"] = [
            "No gold edge files found, so edge precision, recall and F1 were not "
            "computed. Create gold files with `mats-stod annotate-template` and "
            "`mats-stod annotate-import`."
        ]
    return out


def _aggregate(results: list[DocumentGraph]) -> dict[str, Any]:
    if not results:
        return {"n_documents": 0}
    agg = aggregate_graph_stats([r.stats for r in results])
    agg["edge_inferrer"] = results[0].stats.get("edge_inferrer")
    agg["segmenter"] = results[0].stats.get("segmenter")
    agg["llm_calls_total"] = sum(r.stats.get("inferrer_llm_calls", 0) for r in results)
    return agg
