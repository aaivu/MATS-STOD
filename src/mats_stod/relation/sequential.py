"""Sequential-only relationship identification (Experiment L0, the DAG baseline).

One structural block = one segment = one DAG node = one translation unit: the
segments come unchanged from the blank-line blocks (`connected_blocks`
condition), and this inferrer connects every segment to its immediate
successor and to nothing else:

    S1 -> S2 -> S3 -> ... -> SN        (N - 1 edges, none non-sequential)

No model, no LLM call, no threshold. Each edge carries its relationship labels
and individual scores in `Edge.relations` ({"sequential": 1.0}), the structure
L1-L4 extend with lexical (and later other) relationship scores on the same edge.
The edge type stays `continuation`, the label every earlier experiment gave the
predecessor edge, so the graph validates against the existing edge types.
"""

from __future__ import annotations

import time

from ..config import Settings
from ..graph.edge_inference import EdgeInferenceResult, EdgeInferrer
from ..schemas import Edge, Segment

SEQUENTIAL = "sequential"
SEQUENTIAL_SCORE = 1.0


def sequential_edges(segments: list[Segment]) -> list[Edge]:
    """Si -> Si+1 for every consecutive pair in reading order (N - 1 edges)."""
    ordered = sorted(segments, key=lambda s: s.order)
    return [
        Edge(src=a.seg_id, dst=b.seg_id, type="continuation", origin="structural",
             evidence=None, confidence=SEQUENTIAL_SCORE,
             relations={SEQUENTIAL: SEQUENTIAL_SCORE})
        for a, b in zip(ordered, ordered[1:], strict=False)
    ]


class SequentialEdgeInferrer(EdgeInferrer):
    """Immediate-successor edges only."""

    name = "sequential"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def infer(self, segments: list[Segment]) -> EdgeInferenceResult:
        t0 = time.perf_counter()
        edges = sequential_edges(segments)
        return EdgeInferenceResult(edges=edges, stats={
            "inferrer": self.name,
            "llm_calls": 0,
            "n_planned_calls": 0,
            "n_pairs": 0,
            "relation_types": [SEQUENTIAL],
            "n_sequential_edges": len(edges),
            "n_non_sequential_edges": 0,
            "relation_seconds": round(time.perf_counter() - t0, 6),
        })