"""Semantic (LaBSE) relationship identification over fixed structural blocks (Experiment S1).

Same DAG as L1-L4 with the lexical score replaced by a dense-embedding score:

  * one structural block = one segment = one DAG node (connected_blocks);
  * each block is encoded ONCE with sentence-transformers/LaBSE (bi-encoder, the
    model's own tokenizer, pooling, dense projection and normalisation layers), from
    the original block text: no NFC, no TF-IDF preprocessing, no translation;
  * embeddings are L2-normalised, so cosine = dot product (N x 768 -> N x N);
  * Si -> Si+1 always (sequential, 1.0); i -> j (i < j) when cosine > threshold
    (strictly greater, fixed 0.60). One edge per node pair: a consecutive pair that
    also passes carries both labels. No top-K, no parent cap, no score ranking.

Long blocks use the model's own truncation (its effective max_seq_length, read from
the loaded model); they are never split into extra nodes or chunk-averaged. The
token count of every block is recorded so truncation can be reported.

Embeddings are cached on disk (SQLite) under a key that covers the block text and the
model identity, revision, effective input length, normalisation, precision and
pooling. A resumed run therefore rebuilds exactly the same graph (the checkpoint
compares edge sets), and the report exports each document's embeddings to .npz.

This is unrelated to `relation/labse.py`, the earlier merged-segmentation LaBSE
experiment; only its model-loading pattern is reused.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Settings
from ..graph.edge_inference import EdgeInferenceResult, EdgeInferrer
from ..schemas import Edge, Segment

SEQUENTIAL = "sequential"
SEMANTIC = "semantic"
SCORE_DECIMALS = 6
PERCENTILES = (25, 50, 75, 90, 95)


# ---- embedding cache ------------------------------------------------------------------

class EmbeddingCache:
    """key (sha256) -> float32 vector. Thread-safe, one SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS embeddings "
                           "(key TEXT PRIMARY KEY, dim INTEGER, vector BLOB, meta TEXT)")
        self._conn.commit()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with self._lock:
            for k in set(keys):
                row = self._conn.execute("SELECT vector FROM embeddings WHERE key = ?", (k,)).fetchone()
                if row is not None:
                    out[k] = np.frombuffer(row[0], dtype=np.float32).copy()
        return out

    def put_many(self, items: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                [(k, int(v.shape[0]), np.asarray(v, dtype=np.float32).tobytes(),
                  json.dumps(meta, sort_keys=True)) for k, v in items.items()])
            self._conn.commit()


# ---- embedder -------------------------------------------------------------------------

class SemanticEmbedder:
    """Loads the bi-encoder once per process and encodes blocks in batches.

    `model` may be injected (tests); otherwise sentence-transformers loads
    `relation.model_name` at the pinned or resolved hub revision.
    """

    def __init__(self, settings: Settings, model: Any = None) -> None:
        rs = settings.relation
        self.rs = rs
        self.model_name = rs.model_name
        self.revision = rs.semantic_model_revision
        self.precision = rs.semantic_precision
        self.batch_size = rs.batch_size
        t0 = time.perf_counter()
        if model is None:
            model = self._load(rs)
        else:
            self.device = getattr(model, "device", "cpu")
        self.model = model
        self.load_s = time.perf_counter() - t0
        self.max_seq_length = int(model.max_seq_length)
        self.dim = int(model.get_sentence_embedding_dimension())
        if self.dim != rs.embedding_dim:
            raise RuntimeError(f"{rs.model_name} gives {self.dim}-d embeddings, "
                               f"config says {rs.embedding_dim}")
        self.pooling = self._describe_pooling(model)
        self.device = str(getattr(model, "device", "cpu"))
        self.cache = EmbeddingCache(rs.semantic_cache_path) if rs.semantic_cache_path else None
        self._memory: dict[str, np.ndarray] = {}
        self.load_reported = False  # the load time is reported once, by the first document

    def _load(self, rs) -> Any:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("sentence-transformers is not installed. "
                               "Run: uv sync --extra labse") from exc
        torch.manual_seed(rs.seed)
        np.random.seed(rs.seed)
        if self.revision is None:  # record the exact hub commit the run used
            try:
                from huggingface_hub import HfApi
                self.revision = HfApi().model_info(rs.model_name).sha
            except Exception:  # offline: the locally cached snapshot is used
                self.revision = None
        device = rs.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = SentenceTransformer(rs.model_name, device=device, revision=self.revision)
        if rs.semantic_max_seq_length is not None:  # None = the model's own effective limit
            model.max_seq_length = rs.semantic_max_seq_length
        if self.precision == "float16":
            if not str(device).startswith("cuda"):
                raise ValueError("semantic_precision float16 needs a CUDA device")
            model = model.half()
        model.eval()
        print(f"Semantic model loaded: {rs.model_name}@{self.revision} on {device} "
              f"(max_seq_length {model.max_seq_length}, {self.precision})", file=sys.stderr)
        return model

    @staticmethod
    def _describe_pooling(model: Any) -> str:
        try:
            return " -> ".join(type(m).__name__ for m in model)
        except TypeError:
            return type(model).__name__

    def config(self) -> dict[str, Any]:
        return {"model": self.model_name, "revision": self.revision, "dim": self.dim,
                "max_seq_length": self.max_seq_length, "normalize": self.rs.normalize_embeddings,
                "precision": self.precision, "pooling": self.pooling}

    def key(self, text: str) -> str:
        """Embedding cache key: text + model identity and inference configuration."""
        return hashlib.sha256(json.dumps({**self.config(), "text": text}, sort_keys=True,
                                         ensure_ascii=False).encode("utf-8")).hexdigest()

    def token_counts(self, texts: list[str]) -> list[int]:
        """Input tokens per text incl. special tokens, before truncation."""
        tok = self.model.tokenizer
        return [len(tok(t, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
                for t in texts]

    def _sync(self) -> None:
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize()

    def embed(self, texts: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
        """One normalised vector per text (each distinct text encoded once)."""
        keys = [self.key(t) for t in texts]
        found = {k: self._memory[k] for k in keys if k in self._memory}
        missing = [k for k in dict.fromkeys(keys) if k not in found]
        if self.cache is not None and missing:
            disk = self.cache.get_many(missing)
            found.update(disk)
            self._memory.update(disk)
        todo = {k: t for k, t in zip(keys, texts) if k not in found}
        embed_s, n_batches = 0.0, 0
        if todo:
            batch = list(todo.values())
            self._sync()
            t0 = time.perf_counter()
            try:
                import torch
                ctx = torch.inference_mode()
            except ImportError:  # injected test model without torch
                import contextlib
                ctx = contextlib.nullcontext()
            with ctx:
                vectors = self.model.encode(batch, batch_size=self.batch_size,
                                            normalize_embeddings=self.rs.normalize_embeddings,
                                            convert_to_numpy=True, show_progress_bar=False)
            self._sync()
            embed_s = time.perf_counter() - t0
            n_batches = math.ceil(len(batch) / self.batch_size)
            new = {k: np.asarray(v, dtype=np.float32) for k, v in zip(todo, vectors)}
            self._memory.update(new)
            found.update(new)
            if self.cache is not None:
                self.cache.put_many(new, self.config())
        matrix = np.stack([found[k] for k in keys]) if keys else np.zeros((0, self.dim), np.float32)
        return matrix, {"keys": keys, "n_encoded": len(todo), "n_cache_hits": len(keys) - len(todo),
                        "n_batches": n_batches, "embedding_s": embed_s}


_EMBEDDERS: dict[tuple, SemanticEmbedder] = {}


def get_embedder(settings: Settings) -> SemanticEmbedder:
    rs = settings.relation
    key = (rs.model_name, rs.semantic_model_revision, rs.device, rs.semantic_max_seq_length,
           rs.batch_size, rs.normalize_embeddings, rs.semantic_precision, rs.semantic_cache_path,
           rs.seed)
    if key not in _EMBEDDERS:
        _EMBEDDERS[key] = SemanticEmbedder(settings)
    return _EMBEDDERS[key]


# ---- similarity statistics and DAG ----------------------------------------------------

def nonsequential_pair_scores(sims: np.ndarray) -> list[float]:
    """Scores of the eligible non-sequential pairs (i < j, j - i >= 2)."""
    n = sims.shape[0]
    return [float(sims[i, j]) for i in range(n) for j in range(i + 2, n)]


def similarity_summary(scores: list[float], threshold: float) -> dict[str, Any]:
    """Descriptive statistics of pair scores (analysis only; never changes the threshold)."""
    if not scores:
        return {"n_pairs": 0, "min": None, "max": None, "mean": None, "median": None, "std": None,
                **{f"p{p}": None for p in PERCENTILES if p != 50},
                "n_above_threshold": 0, "pct_above_threshold": None}
    a = np.asarray(scores, dtype=np.float64)
    pct = np.percentile(a, PERCENTILES)
    r = lambda v: round(float(v), SCORE_DECIMALS)  # noqa: E731
    above = int((np.round(a, SCORE_DECIMALS) > threshold).sum())
    return {"n_pairs": int(a.size), "min": r(a.min()), "max": r(a.max()), "mean": r(a.mean()),
            "median": r(pct[1]), "std": r(a.std(ddof=0)),
            "p25": r(pct[0]), "p75": r(pct[2]), "p90": r(pct[3]), "p95": r(pct[4]),
            "n_above_threshold": above, "pct_above_threshold": round(100 * above / a.size, 4)}


def semantic_edges(segments: list[Segment], sims: np.ndarray, threshold: float) -> list[Edge]:
    """Union of sequential and semantic relationships, one edge per node pair."""
    ordered = sorted(segments, key=lambda s: s.order)
    n = len(ordered)
    edges: list[Edge] = []
    for i in range(n):
        for j in range(i + 1, n):
            score = round(float(sims[i, j]), SCORE_DECIMALS)
            sequential = j == i + 1
            semantic = score > threshold
            if not (sequential or semantic):
                continue
            relations: dict[str, float] = {}
            if sequential:
                relations[SEQUENTIAL] = 1.0
            if semantic:
                relations[SEMANTIC] = score
            edges.append(Edge(
                src=ordered[i].seg_id, dst=ordered[j].seg_id,
                type="continuation" if sequential else "graft_dependency",
                origin="structural" if sequential else "embedding",
                evidence=None, confidence=1.0 if sequential else score,
                relations=relations,
                scores={SEQUENTIAL: 1.0 if sequential else 0.0, SEMANTIC: score},
            ))
    return edges


class SemanticEdgeInferrer(EdgeInferrer):
    """Sequential + LaBSE cosine edges (bi-encoder on GPU when available; no LLM call)."""

    name = "semantic_labse"

    def __init__(self, settings: Settings, embedder: SemanticEmbedder | None = None) -> None:
        self.settings = settings
        self.threshold = settings.relation.semantic_threshold
        self.embedder = embedder or get_embedder(settings)

    def infer(self, segments: list[Segment]) -> EdgeInferenceResult:
        emb = self.embedder
        ordered = sorted(segments, key=lambda s: s.order)
        n = len(ordered)
        texts = [s.text for s in ordered]                    # original block text
        tokens = emb.token_counts(texts)
        vectors, info = emb.embed(texts)
        t0 = time.perf_counter()
        v = vectors.astype(np.float64)
        sims = v @ v.T if n else np.zeros((0, 0))            # cosine (rows are L2-normalised)
        sim_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        edges = semantic_edges(ordered, sims, self.threshold)
        edge_s = time.perf_counter() - t1
        additional = [e for e in edges if SEQUENTIAL not in e.relations]
        truncated = [i for i, t in enumerate(tokens) if t > emb.max_seq_length]
        load_s = 0.0
        if not emb.load_reported:
            load_s, emb.load_reported = emb.load_s, True
        norms = np.linalg.norm(v, axis=1) if n else np.zeros(0)
        return EdgeInferenceResult(edges=edges, stats={
            "inferrer": self.name,
            "llm_calls": 0,
            "n_planned_calls": 0,
            "relation_types": [SEQUENTIAL, SEMANTIC],
            "semantic_model": emb.model_name,
            "semantic_model_revision": emb.revision,
            "semantic_threshold": self.threshold,
            "threshold_rule": "cosine > threshold",
            "architecture": "bi-encoder",
            "pooling_pipeline": emb.pooling,
            "embedding_dim": emb.dim,
            "embedding_matrix_shape": [int(vectors.shape[0]), int(vectors.shape[1])],
            "embedding_normalization": "l2" if self.settings.relation.normalize_embeddings else "none",
            "embedding_norm_min": round(float(norms.min()), 6) if n else None,
            "embedding_norm_max": round(float(norms.max()), 6) if n else None,
            "embedding_device": emb.device,
            "embedding_precision": emb.precision,
            "embedding_batch_size": emb.batch_size,
            "n_embeddings": n,
            "n_blocks_encoded": info["n_encoded"],
            "n_embedding_cache_hits": info["n_cache_hits"],
            "n_embedding_batches": info["n_batches"],
            "embedding_cache_keys": info["keys"],
            "max_seq_length": emb.max_seq_length,
            "block_token_counts": tokens,
            "max_block_tokens": max(tokens, default=0),
            "n_blocks_over_max_seq_length": len(truncated),
            "n_truncated_blocks": len(truncated),
            "pct_truncated_blocks": round(100 * len(truncated) / n, 4) if n else None,
            "truncated_seg_ids": [ordered[i].seg_id for i in truncated],
            "semantic_model_load_s": round(load_s, 6),
            "embedding_s": round(info["embedding_s"], 6),
            "similarity_s": round(sim_s, 6),
            "edge_construction_s": round(edge_s, 6),
            "n_eligible_nonsequential_pairs": (n - 1) * (n - 2) // 2 if n >= 2 else 0,
            "n_sequential_edges": max(n - 1, 0),
            "n_semantic_labelled_edges": sum(1 for e in edges if SEMANTIC in e.relations),
            "n_additional_semantic_edges": len(additional),
            "n_consecutive_pairs_also_semantic": sum(
                1 for e in edges if SEQUENTIAL in e.relations and SEMANTIC in e.relations),
            # Descriptive only (eligible non-sequential pairs); never used to choose edges.
            "nonseq_similarity": similarity_summary(nonsequential_pair_scores(sims), self.threshold),
            # Saved for analysis (row/column order = segment order); not used in prompts.
            "similarity_ids": [s.seg_id for s in ordered],
            "similarity_matrix": [[round(float(x), SCORE_DECIMALS) for x in row] for row in sims],
        })
