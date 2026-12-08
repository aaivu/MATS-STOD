"""LaBSE + Document-Level Contextualized Block Attention (DCBA), Experiment E4.

One fixed configuration. Embeddings come from the exact LaBSE procedure of the
LaBSE experiment (same model, NFC + whitespace preprocessing, sentence-aware
chunking with averaging, L2 normalisation, embedding cache: `get_embedder`).
Each block's embedding is then enhanced with a training-free document-level
self-attention (Q = K = V = E, identity projections, no trainable weights,
no multi-head, no positional embeddings, no feed-forward layer):

    E = L2Normalize(LaBSE(B))          n x 768
    M = E E^T                          original cosine similarity (saved unmasked)
    L = M / T, diagonal = -inf         temperature-scaled, self-masked logits
    A = RowSoftmax(L)                  attention weights (diag 0, rows sum to 1)
    C = A E                            attention-weighted context (not normalised)
    H = L2Normalize((1 - alpha) E + alpha C)
    R = H H^T                          final relationship scores (cosine scale)

T = 0.20, alpha = 0.30, one layer. No extra 1/sqrt(768) scaling, no sigmoid,
no rescaling of cosine to [0, 1]. A is never used directly for decisions.
Attention weights and scores are not calibrated probabilities; T, alpha and the
0.60 thresholds are proposed experimental choices, not tuned values.

1. Segmentation (static pairwise): attention over all blocks of the document;
   decision for each consecutive pair uses R_block[i, i+1] >= threshold. Merged
   segments are not re-scored. The original LaBSE decision M_block[i, i+1] >=
   threshold is recorded for comparison.
2. Edges: each final segment is embedded anew from its full original text (same
   LaBSE procedure), attention is applied over all segments, and every
   non-adjacent pair Si -> Sj (i < j-1) with R_segment[i, j] >= edge threshold gets
   an edge (weight = enhanced score). Si -> Si+1 is the unconditional continuation
   edge, as in the previous experiments; adjacent scores are saved for analysis.
   R is symmetric: edge direction comes from document order, not from attention.

Differences from the LaBSE baseline: static pairwise merging (the baseline grew a
discourse greedily) and float64 attention arithmetic. Embedding generation is
identical. Translation always uses the full original segment texts.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np

from ..config import RelationSettings, Settings
from ..graph.edge_inference import EdgeInferenceResult, EdgeInferrer
from ..parsing.plaintext import PlainTextParser
from ..schemas import Document, Edge, Segment
from ..segmentation.base import SegmentationResult, Segmenter, make_segment, segment_length_stats
from .labse import get_embedder  # identical LaBSE embedding procedure and cache


@dataclass
class DcbaResult:
    """All matrices of one document-level contextualisation."""

    E: np.ndarray  # n x d, L2-normalised LaBSE embeddings
    M: np.ndarray  # n x n, original cosine similarity (unmasked)
    L: np.ndarray  # n x n, masked attention logits
    A: np.ndarray  # n x n, attention weights
    C: np.ndarray  # n x d, contextual embeddings
    H: np.ndarray  # n x d, context-enhanced embeddings
    R: np.ndarray  # n x n, final relationship scores


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


def _check(res: DcbaResult, self_mask: bool) -> None:
    n = res.M.shape[0]
    problems = []
    if not np.allclose(res.M, res.M.T, atol=1e-6):
        problems.append("M is not symmetric")
    if not np.allclose(np.diag(res.M), 1.0, atol=1e-4):
        problems.append("diag(M) is not ~1")
    if n >= 2:
        if not np.isfinite(res.A).all():
            problems.append("A has NaN/inf")
        if (res.A < 0).any():
            problems.append("A has negative weights")
        if not np.allclose(res.A.sum(axis=1), 1.0, atol=1e-6):
            problems.append("rows of A do not sum to 1")
        if self_mask and not np.allclose(np.diag(res.A), 0.0):
            problems.append("diag(A) is not 0")
    if not np.isfinite(res.R).all():
        problems.append("R has NaN/inf")
    if problems:
        raise RuntimeError("DCBA attention check failed: " + "; ".join(problems))


def contextualize(E: np.ndarray, temperature: float, alpha: float,
                  self_mask: bool = True) -> DcbaResult:
    """Training-free document-level self-attention over one document's units."""
    E = l2_normalize(np.asarray(E, dtype=np.float64))
    n = E.shape[0]
    if n == 0:
        raise ValueError("DCBA needs at least one block or segment")
    M = E @ E.T
    if n == 1:
        # Nothing to attend to: no softmax over a fully masked row.
        res = DcbaResult(E, M, np.zeros((1, 1)), np.zeros((1, 1)),
                         np.zeros_like(E), E.copy(), E @ E.T)
        _check(res, self_mask)
        return res
    L = M / temperature
    if self_mask:
        np.fill_diagonal(L, -np.inf)
    W = np.exp(L - L.max(axis=1, keepdims=True))  # numerically stable; exp(-inf) = 0
    A = W / W.sum(axis=1, keepdims=True)
    C = A @ E
    H = l2_normalize((1.0 - alpha) * E + alpha * C)
    res = DcbaResult(E, M, L, A, C, H, H @ H.T)
    _check(res, self_mask)
    return res


def _matrix(x: np.ndarray) -> list[list[float | None]]:
    """JSON-safe matrix: rounded floats, None for -inf (masked diagonal)."""
    return [[round(float(v), 6) if np.isfinite(v) else None for v in row] for row in x]


def _saved(res: DcbaResult, ids: list[str], rs: RelationSettings) -> dict:
    return {"ids": ids, "temperature": rs.dcba_temperature, "alpha": rs.dcba_alpha,
            "layers": rs.dcba_layers, "self_mask": rs.dcba_self_mask,
            "M": _matrix(res.M), "L": _matrix(res.L), "A": _matrix(res.A), "R": _matrix(res.R)}


def _run(settings: Settings, texts: list[str]) -> DcbaResult:
    rs = settings.relation
    if rs.dcba_layers != 1:
        raise ValueError("only one DCBA aggregation layer is implemented")
    vectors = get_embedder(settings).embed(texts)
    return contextualize(vectors, rs.dcba_temperature, rs.dcba_alpha, rs.dcba_self_mask)


def _edge_threshold(rs: RelationSettings) -> float:
    return rs.edge_threshold if rs.edge_threshold is not None else rs.threshold


class DcbaSegmenter(Segmenter):
    """Static pairwise merging on the context-enhanced block matrix R_block."""

    name = "labse_dcba"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rs = settings.relation

    def segment(self, document: Document) -> SegmentationResult:
        t0 = time.perf_counter()
        if not document.blocks:
            document = PlainTextParser().parse(
                document.raw_text, document.doc_id, document.source_lang)
        blocks = list(document.blocks)
        base = {"segmenter": self.name, "input_unit": "blank_line",
                "n_input_units": len(blocks), "llm_calls": 0}
        if not blocks:
            return SegmentationResult(segments=[], stats=base)

        raw = document.raw_text
        texts = [raw[b.char_start : b.char_end] for b in blocks]
        res = _run(self.settings, texts)
        embedder = get_embedder(self.settings)
        n_chunked = sum(1 for t in set(texts) if embedder.n_chunks(t) > 1)

        boundaries: list[dict] = []
        groups: list[list[int]] = [[0]]
        for k in range(1, len(blocks)):
            enhanced, original = float(res.R[k - 1, k]), float(res.M[k - 1, k])
            merge = int(enhanced >= self.rs.threshold)
            original_merge = int(original >= self.rs.threshold)
            boundaries.append({
                "discourse_block_ids": [blocks[k - 1].block_id],
                "block_a": blocks[k - 1].block_id,
                "block_b": blocks[k].block_id,
                "cosine": enhanced,  # decision score, same key as the LaBSE run
                "enhanced": enhanced,
                "original": original,
                "score_change": enhanced - original,
                "decision": merge,
                "original_decision": original_merge,
                "decision_changed": merge != original_merge,
            })
            if merge:
                groups[-1].append(k)
            else:
                groups.append([k])

        segments = [
            make_segment(
                document, order,
                blocks[g[0]].char_start, blocks[g[-1]].char_end,
                [blocks[i].block_id for i in g],
                seg_type=blocks[g[0]].type,
                metadata={"segmenter": self.name, "n_sections": len(g)},
            )
            for order, g in enumerate(groups)
        ]
        stats = segment_length_stats(segments)
        stats.update({
            **base,
            "model": self.rs.model_name,
            "merge_threshold": self.rs.threshold,
            "comparison": "static_pairwise on R_block (document-level block attention)",
            "boundaries": boundaries,
            "n_chunked_blocks": n_chunked,
            "dcba": _saved(res, [b.block_id for b in blocks], self.rs),
            "relation_seconds": round(time.perf_counter() - t0, 4),
        })
        return SegmentationResult(segments=segments, stats=stats)


class DcbaEdgeInferrer(EdgeInferrer):
    """Continuation edge to the predecessor, plus Si -> Sj for every non-adjacent
    pair with R_segment[i, j] >= edge threshold."""

    name = "labse_dcba"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rs = settings.relation

    def infer(self, segments: list[Segment]) -> EdgeInferenceResult:
        t0 = time.perf_counter()
        threshold = _edge_threshold(self.rs)
        ordered = sorted(segments, key=lambda s: s.order)
        n = len(ordered)
        edges = [
            Edge(src=ordered[i].seg_id, dst=ordered[i + 1].seg_id,
                 type="continuation", origin="structural", evidence=None)
            for i in range(n - 1)
        ]
        pairs: list[dict] = []
        saved = None
        if n >= 1:
            res = _run(self.settings, [s.text for s in ordered])
            saved = _saved(res, [s.seg_id for s in ordered], self.rs)
            for j in range(1, n):
                for i in range(j):
                    enhanced, original = float(res.R[i, j]), float(res.M[i, j])
                    adjacent = i == j - 1
                    above = int(enhanced >= threshold)
                    pairs.append({
                        "src": ordered[i].seg_id, "dst": ordered[j].seg_id,
                        "adjacent": adjacent,
                        "cosine": enhanced, "enhanced": enhanced, "original": original,
                        "score_change": enhanced - original,
                        "above_threshold": above,
                        "original_above_threshold": int(original >= threshold),
                        # Adjacent pairs are always connected (continuation).
                        "decision": 1 if adjacent else above,
                    })
                    if above and not adjacent:
                        edges.append(Edge(src=ordered[i].seg_id, dst=ordered[j].seg_id,
                                          type="graft_dependency", origin="embedding",
                                          evidence=None, confidence=round(enhanced, 6)))

        non_adjacent = [p for p in pairs if not p["adjacent"]]
        yes = sum(p["decision"] for p in non_adjacent)
        if ordered:
            print(f"Edge plan [{ordered[0].doc_id}]: {n} segments, {len(non_adjacent)} DCBA "
                  f"decisions (+{len(pairs) - len(non_adjacent)} adjacent pairs scored "
                  "for the record).", file=sys.stderr)
        return EdgeInferenceResult(edges=edges, stats={
            "inferrer": self.name,
            "llm_calls": 0,
            "n_planned_calls": 0,
            "n_pairs": len(non_adjacent),
            "n_adjacent_scored": len(pairs) - len(non_adjacent),
            "decisions_yes": yes,
            "yes_rate": round(yes / len(non_adjacent), 4) if non_adjacent else 0.0,
            "n_predecessor_edges": max(n - 1, 0),
            "threshold": threshold,
            "pairs": pairs,
            "dcba": saved,
            "relation_seconds": round(time.perf_counter() - t0, 4),
        })