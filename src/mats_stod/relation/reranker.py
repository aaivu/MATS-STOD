"""BGE Reranker v2 m3 cross-encoder relationship identification (Experiment 3).

One fixed configuration. Mirrors the GRAFT LLM pipeline (and the LaBSE run) step
for step, replacing each yes/no LLM call with "normalised reranker score >= threshold":

1. Segmentation (GRAFT discourse agent): a discourse starts at one blank-line
   block and grows greedily. For each next block:
   query = the next block, passage = the discourse built so far.
   score >= threshold -> MERGE (1); otherwise SEPARATE (0) and the block starts
   the next discourse.
2. Edges (GRAFT edge agent): every segment links to its predecessor
   (continuation, unconditional, as in GRAFT). For every non-adjacent pair
   Si -> Sj (i < j-1): query = Sj (the segment to translate), passage = Si.
   score >= edge threshold -> dependency edge. Adjacent pairs are also scored
   and saved, for analysis only; they do not change the graph.

Scoring: the cross-encoder reads the (query, passage) pair jointly and returns
one raw logit. No embeddings, no cosine similarity, no top-K filtering: every
required pair is scored. FlagEmbedding is called with normalize=False so the raw
logit is kept; sigmoid is applied exactly once here (identical to FlagEmbedding's
normalize=True). Normalised scores are relevance scores, not calibrated
probabilities, and 0.60 is an initial experimental threshold, not a tuned one.

Token budget (no silent truncation): a pair longer than max_seq_length, special
tokens included, is shortened before scoring. The budget
B = max_seq_length - special tokens is split evenly between query and passage;
a text that needs less than its half keeps all of it and the other text gets the
rest. A shortened text keeps its first and last tokens (head + tail, half each),
so the opening and the closing of both texts are retained. Every shortened pair
is recorded in the stats. Segment texts used for translation are never changed.
"""

from __future__ import annotations

import hashlib
import math
import random
import sys
import time

import numpy as np

from ..config import RelationSettings, Settings
from ..graph.edge_inference import EdgeInferenceResult, EdgeInferrer
from ..parsing.plaintext import PlainTextParser
from ..schemas import Document, Edge, Segment
from ..segmentation.base import SegmentationResult, Segmenter, make_segment, segment_length_stats
from .labse import preprocess  # NFC + whitespace only; no LaBSE model is loaded

TRUNCATION_STRATEGY = "balanced_budget_head_tail"


def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class BgeRerankerScorer:
    """Loads the cross-encoder once; caches one result per (query, passage) pair."""

    def __init__(self, rs: RelationSettings) -> None:
        try:
            import torch
            from FlagEmbedding import FlagReranker
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "FlagEmbedding is not installed. Run: uv sync --extra reranker"
            ) from exc
        random.seed(rs.seed)
        np.random.seed(rs.seed)
        torch.manual_seed(rs.seed)
        self.rs = rs
        self.device = rs.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.fp16 = rs.use_fp16 and self.device.startswith("cuda")
        self.reranker = FlagReranker(
            rs.model_name, use_fp16=self.fp16, devices=[self.device], normalize=False,
        )
        self.tokenizer = self.reranker.tokenizer
        self.n_special = self.tokenizer.num_special_tokens_to_add(pair=True)
        self.budget = rs.max_seq_length - self.n_special
        self._cache: dict[str, dict] = {}
        print(f"Reranker loaded: {rs.model_name} on {self.device} "
              f"(fp16={self.fp16}, max_seq_length={rs.max_seq_length})", file=sys.stderr)

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]

    def _head_tail(self, ids: list[int], keep: int) -> str:
        tail = keep // 2
        kept = ids[: keep - tail] + (ids[len(ids) - tail:] if tail else [])
        return self.tokenizer.decode(
            kept, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()

    def fit(self, query: str, passage: str) -> tuple[str, str, dict | None]:
        """Return the pair unchanged if it fits; otherwise shorten it (documented above)."""
        q_ids, p_ids = self._ids(query), self._ids(passage)
        if len(q_ids) + len(p_ids) <= self.budget:
            return query, passage, None
        half = self.budget // 2
        if len(q_ids) <= half:
            q_keep = len(q_ids)
        elif len(p_ids) <= self.budget - half:
            q_keep = self.budget - len(p_ids)
        else:
            q_keep = half
        p_keep = self.budget - q_keep
        for _ in range(50):
            q_text = query if q_keep >= len(q_ids) else self._head_tail(q_ids, q_keep)
            p_text = passage if p_keep >= len(p_ids) else self._head_tail(p_ids, p_keep)
            n = len(self._ids(q_text)) + len(self._ids(p_text))
            if n <= self.budget:
                break
            # Decoding and re-tokenising can add a token or two: take them off a shortened side.
            over = n - self.budget
            q_cut, p_cut = q_keep < len(q_ids), p_keep < len(p_ids)
            if q_cut and (not p_cut or q_keep >= p_keep):
                q_keep -= over
            else:
                p_keep -= over
        else:
            raise RuntimeError("could not fit a pair into the reranker token budget")
        return q_text, p_text, {
            "strategy": TRUNCATION_STRATEGY,
            "max_seq_length": self.rs.max_seq_length,
            "special_tokens": self.n_special,
            "query_tokens": len(q_ids),
            "passage_tokens": len(p_ids),
            "query_kept": len(self._ids(q_text)),
            "passage_kept": len(self._ids(p_text)),
        }

    def score(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """Score (query, passage) pairs: raw logit, normalised score, truncation record."""
        keys: list[str] = []
        todo: dict[str, tuple[str, str, dict | None]] = {}
        for query, passage in pairs:
            q, p = preprocess(query), preprocess(passage)
            key = hashlib.sha256(f"{q}\x00{p}".encode()).hexdigest()
            keys.append(key)
            if key not in self._cache and key not in todo:
                todo[key] = self.fit(q, p)
        if todo:
            raw = self.reranker.compute_score(
                [[q, p] for q, p, _ in todo.values()],
                batch_size=self.rs.batch_size,
                max_length=self.rs.max_seq_length,
                # The budget above already fits each pair, so FlagEmbedding cuts nothing.
                query_max_length=self.rs.max_seq_length,
                normalize=False,
            )
            raw = np.atleast_1d(np.asarray(raw, dtype=float))
            if len(raw) != len(todo):
                raise RuntimeError(f"reranker returned {len(raw)} scores for {len(todo)} pairs")
            for (key, (_, _, info)), logit in zip(todo.items(), raw, strict=True):
                logit = float(logit)
                self._cache[key] = {
                    "raw_score": logit,
                    "score": sigmoid(logit) if self.rs.normalize_scores else logit,
                    "truncation": info,
                }
        return [self._cache[k] for k in keys]


_SCORERS: dict[tuple, BgeRerankerScorer] = {}


def get_scorer(settings: Settings) -> BgeRerankerScorer:
    rs = settings.relation
    key = (rs.model_name, rs.device, rs.max_seq_length, rs.batch_size,
           rs.normalize_scores, rs.use_fp16, rs.seed)
    if key not in _SCORERS:
        _SCORERS[key] = BgeRerankerScorer(rs)
    return _SCORERS[key]


def _edge_threshold(rs: RelationSettings) -> float:
    return rs.edge_threshold if rs.edge_threshold is not None else rs.threshold


class RerankerSegmenter(Segmenter):
    """GRAFT discourse agent with the reranker: grow a discourse while
    score(query = next block, passage = discourse so far) >= threshold."""

    name = "bge_reranker"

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

        scorer = get_scorer(self.settings)
        raw = document.raw_text
        boundaries: list[dict] = []
        truncated: list[dict] = []
        groups: list[list[int]] = [[0]]
        for k in range(1, len(blocks)):
            current = groups[-1]
            discourse = raw[blocks[current[0]].char_start : blocks[current[-1]].char_end]
            next_block = raw[blocks[k].char_start : blocks[k].char_end]
            res = scorer.score([(next_block, discourse)])[0]  # (query, passage)
            merge = int(res["score"] >= self.rs.threshold)
            passage_ids = [blocks[i].block_id for i in current]
            if res["truncation"]:
                truncated.append({"stage": "segmentation", "query": blocks[k].block_id,
                                  "passage": "+".join(passage_ids), **res["truncation"]})
            boundaries.append({
                "discourse_block_ids": passage_ids,
                "block_a": blocks[k - 1].block_id,
                "block_b": blocks[k].block_id,
                "raw_score": res["raw_score"],
                "score": res["score"],
                "decision": merge,
                "truncated": res["truncation"] is not None,
            })
            if merge:
                current.append(k)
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
            "comparison": "query=next_block, passage=discourse_so_far",
            "boundaries": boundaries,
            "truncated_pairs": truncated,
            "n_truncated_pairs": len(truncated),
            "relation_seconds": round(time.perf_counter() - t0, 4),
        })
        return SegmentationResult(segments=segments, stats=stats)


class RerankerEdgeInferrer(EdgeInferrer):
    """GRAFT edge agent with the reranker: continuation edge to the predecessor, plus
    an edge Si -> Sj for every non-adjacent pair with score(query=Sj, passage=Si) >= threshold."""

    name = "bge_reranker"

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
        jobs = [(i, j) for j in range(1, n) for i in range(j)]
        results = (get_scorer(self.settings).score(
            [(ordered[j].text, ordered[i].text) for i, j in jobs]) if jobs else [])

        pairs: list[dict] = []
        truncated: list[dict] = []
        for (i, j), res in zip(jobs, results, strict=True):
            src, dst = ordered[i].seg_id, ordered[j].seg_id
            adjacent = i == j - 1
            above = int(res["score"] >= threshold)
            pairs.append({
                "src": src, "dst": dst, "adjacent": adjacent,
                "raw_score": res["raw_score"], "score": res["score"],
                "above_threshold": above,
                # Adjacent pairs are always connected (continuation), as in GRAFT.
                "decision": 1 if adjacent else above,
                "truncated": res["truncation"] is not None,
            })
            if res["truncation"]:
                truncated.append({"stage": "edge", "query": dst, "passage": src,
                                  **res["truncation"]})
            if above and not adjacent:
                edges.append(Edge(src=src, dst=dst, type="graft_dependency", origin="reranker",
                                  evidence=None, confidence=round(res["score"], 6)))

        non_adjacent = [p for p in pairs if not p["adjacent"]]
        yes = sum(p["decision"] for p in non_adjacent)
        if ordered:
            n_adj = len(pairs) - len(non_adjacent)
            print(f"Edge plan [{ordered[0].doc_id}]: {n} segments, "
                  f"{len(non_adjacent)} reranker decisions "
                  f"(+{n_adj} adjacent pairs scored for the record).", file=sys.stderr)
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
            "truncated_pairs": truncated,
            "n_truncated_pairs": len(truncated),
            "relation_seconds": round(time.perf_counter() - t0, 4),
        })