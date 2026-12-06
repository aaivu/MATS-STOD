"""LaBSE semantic-similarity relationship identification (one fixed configuration).

Mirrors the GRAFT LLM pipeline step for step, replacing each yes/no LLM call
with "cosine similarity >= threshold":

1. Segmentation (as the GRAFT discourse agent): a discourse starts at one
   blank-line block and grows greedily. Each next block is compared with the
   whole discourse built so far; >= threshold -> MERGE (the block joins the
   discourse), < threshold -> SEPARATE (the discourse closes and the block
   starts the next one).
2. Edges (as the GRAFT edge agent): every segment links to its predecessor;
   every non-adjacent pair with cosine >= threshold gets a dependency edge.

Preprocessing (NFC, whitespace) only changes what is embedded: segment text is
always sliced from the original document, so translation sees the original.
"""

from __future__ import annotations

import hashlib
import random
import re
import sys
import time
import unicodedata

import numpy as np

from ..config import RelationSettings, Settings
from ..graph.edge_inference import EdgeInferenceResult, EdgeInferrer
from ..parsing.plaintext import PlainTextParser
from ..schemas import Document, Edge, Segment
from ..segmentation.base import SegmentationResult, Segmenter, make_segment, segment_length_stats
from ..segmentation.sentences import SentenceSplitter

_WS = re.compile(r"\s+")


def preprocess(text: str) -> str:
    """Unicode NFC plus whitespace normalisation. Nothing is removed or translated."""
    return _WS.sub(" ", unicodedata.normalize("NFC", text)).strip()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


class LabseEmbedder:
    """Loads the model once and caches one embedding per distinct (preprocessed) text."""

    def __init__(self, rs: RelationSettings, splitter: SentenceSplitter) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "sentence-transformers is not installed. Run: uv sync --extra labse"
            ) from exc
        random.seed(rs.seed)
        np.random.seed(rs.seed)
        torch.manual_seed(rs.seed)
        self.rs = rs
        self.splitter = splitter
        self.device = rs.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(rs.model_name, device=self.device)
        self.model.max_seq_length = rs.max_seq_length
        dim = self.model.get_sentence_embedding_dimension()
        if dim != rs.embedding_dim:
            raise RuntimeError(f"{rs.model_name} gives {dim}-d embeddings, config says {rs.embedding_dim}")
        self._cache: dict[str, np.ndarray] = {}
        self._n_chunks: dict[str, int] = {}
        print(f"LaBSE loaded: {rs.model_name} on {self.device}", file=sys.stderr)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(preprocess(text).encode("utf-8")).hexdigest()

    def _n_tokens(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=True)["input_ids"])

    def _pack(self, pieces: list[str]) -> list[str]:
        """Greedily join pieces into chunks that fit max_seq_length."""
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            candidate = f"{current} {piece}".strip()
            if current and self._n_tokens(candidate) > self.rs.max_seq_length:
                chunks.append(current)
                current = piece
            else:
                current = candidate
        if current:
            chunks.append(current)
        return chunks

    def chunks_for(self, text: str) -> list[str]:
        """The whole text if it fits; otherwise sentence-aware chunks. Never truncates."""
        whole = preprocess(text)
        if self._n_tokens(whole) <= self.rs.max_seq_length:
            return [whole]
        nfc = unicodedata.normalize("NFC", text)
        sentences = [preprocess(s.text_of(nfc)) for s in self.splitter.split(nfc)]
        pieces: list[str] = []
        for sentence in (s for s in sentences if s):
            if self._n_tokens(sentence) <= self.rs.max_seq_length:
                pieces.append(sentence)
            else:  # one over-long sentence: fall back to word boundaries
                pieces.extend(self._pack(sentence.split(" ")))
        return self._pack(pieces) or [whole]

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        todo: dict[str, list[str]] = {}
        for key, text in zip(keys, texts):
            if key not in self._cache and key not in todo:
                todo[key] = self.chunks_for(text)
        flat = [chunk for chunks in todo.values() for chunk in chunks]
        if flat:
            vectors = self.model.encode(
                flat, batch_size=self.rs.batch_size,
                normalize_embeddings=self.rs.normalize_embeddings,
                convert_to_numpy=True, show_progress_bar=False,
            )
            i = 0
            for key, chunks in todo.items():
                v = vectors[i : i + len(chunks)].mean(axis=0)
                i += len(chunks)
                if self.rs.normalize_embeddings:
                    norm = float(np.linalg.norm(v))
                    v = v / norm if norm else v
                self._cache[key] = v
                self._n_chunks[key] = len(chunks)
        return np.stack([self._cache[k] for k in keys])

    def n_chunks(self, text: str) -> int:
        return self._n_chunks.get(self._key(text), 1)


_EMBEDDERS: dict[tuple, LabseEmbedder] = {}


def get_embedder(settings: Settings) -> LabseEmbedder:
    rs = settings.relation
    key = (rs.model_name, rs.device, rs.max_seq_length, rs.batch_size, rs.normalize_embeddings, rs.seed)
    if key not in _EMBEDDERS:
        _EMBEDDERS[key] = LabseEmbedder(rs, SentenceSplitter(settings.segmentation.sentences))
    return _EMBEDDERS[key]


class LabseSegmenter(Segmenter):
    """GRAFT discourse agent with LaBSE: grow a discourse while
    cosine(discourse so far, next block) >= threshold."""

    name = "labse"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rs = settings.relation

    def segment(self, document: Document) -> SegmentationResult:
        t0 = time.perf_counter()
        if not document.blocks:
            document = PlainTextParser().parse(document.raw_text, document.doc_id, document.source_lang)
        blocks = list(document.blocks)
        base = {"segmenter": self.name, "input_unit": "blank_line",
                "n_input_units": len(blocks), "llm_calls": 0}
        if not blocks:
            return SegmentationResult(segments=[], stats=base)

        embedder = get_embedder(self.settings)
        raw = document.raw_text
        chunked_texts: set[str] = set()
        boundaries = []
        groups: list[list[int]] = [[0]]
        for k in range(1, len(blocks)):
            current = groups[-1]
            # Same inputs as the LLM discourse agent: the discourse built so far
            # (original text from its first to its last block) and the next block.
            discourse = raw[blocks[current[0]].char_start : blocks[current[-1]].char_end]
            next_block = raw[blocks[k].char_start : blocks[k].char_end]
            d_vec, n_vec = embedder.embed([discourse, next_block])
            for text in (discourse, next_block):
                if embedder.n_chunks(text) > 1:
                    chunked_texts.add(text)
            sim = cosine(d_vec, n_vec)
            merge = int(sim >= self.rs.threshold)
            boundaries.append({
                "discourse_block_ids": [blocks[i].block_id for i in current],
                "block_a": blocks[k - 1].block_id,
                "block_b": blocks[k].block_id,
                "cosine": round(sim, 6),
                "decision": merge,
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
            "threshold": self.rs.threshold,
            "comparison": "discourse_so_far_vs_next_block",
            "boundaries": boundaries,
            "n_chunked_blocks": len(chunked_texts),
            "relation_seconds": round(time.perf_counter() - t0, 4),
        })
        return SegmentationResult(segments=segments, stats=stats)


class LabseEdgeInferrer(EdgeInferrer):
    """GRAFT edge agent with LaBSE: continuation edge to the predecessor, plus an
    edge for every non-adjacent segment pair whose cosine >= threshold."""

    name = "labse"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rs = settings.relation

    def infer(self, segments: list[Segment]) -> EdgeInferenceResult:
        t0 = time.perf_counter()
        ordered = sorted(segments, key=lambda s: s.order)
        n = len(ordered)
        edges = [
            Edge(src=ordered[i].seg_id, dst=ordered[i + 1].seg_id,
                 type="continuation", origin="structural", evidence=None)
            for i in range(n - 1)
        ]
        pairs = []
        if n > 2:
            vectors = get_embedder(self.settings).embed([s.text for s in ordered])
            for j in range(n):
                for i in range(j - 1):
                    sim = cosine(vectors[i], vectors[j])
                    connected = sim >= self.rs.threshold
                    pairs.append({"src": ordered[i].seg_id, "dst": ordered[j].seg_id,
                                  "cosine": round(sim, 6), "decision": int(connected)})
                    if connected:
                        edges.append(Edge(src=ordered[i].seg_id, dst=ordered[j].seg_id,
                                          type="graft_dependency", origin="embedding",
                                          evidence=None, confidence=round(sim, 6)))
        if ordered:
            print(f"Edge plan [{ordered[0].doc_id}]: {n} segments, {len(pairs)} LaBSE comparisons.",
                  file=sys.stderr)
        yes = sum(p["decision"] for p in pairs)
        return EdgeInferenceResult(edges=edges, stats={
            "inferrer": self.name,
            "llm_calls": 0,
            "n_planned_calls": 0,
            "n_pairs": len(pairs),
            "decisions_yes": yes,
            "yes_rate": round(yes / len(pairs), 4) if pairs else 0.0,
            "n_predecessor_edges": max(n - 1, 0),
            "threshold": self.rs.threshold,
            "pairs": pairs,
            "relation_seconds": round(time.perf_counter() - t0, 4),
        })