"""Semantic (bi-encoder) relationship identification over fixed structural blocks
(Experiments S1 and S2).

Same DAG as L1-L4 with the lexical score replaced by a dense-embedding score:

  * one structural block = one segment = one DAG node (connected_blocks);
  * each block is encoded ONCE, from the original block text (no NFC, no TF-IDF
    preprocessing, no instruction/prefix, no translation), by the model's own
    tokenizer, pooling and normalisation:
      - S1 `semantic_labse`: sentence-transformers/LaBSE via sentence-transformers
        (CLS pooling -> dense projection -> normalise), 768-d;
      - S2 `semantic_bge_m3`: BAAI/bge-m3 via FlagEmbedding's BGEM3FlagModel, DENSE
        vectors only (return_dense=True, return_sparse=False,
        return_colbert_vecs=False; CLS pooling -> L2 normalise), 1024-d;
  * embeddings are L2-normalised, so cosine = dot product (N x dim -> N x N);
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

The two methods share everything except loading and encoding (`SemanticEmbedder`
backends); the similarity statistics, edge construction, stats and cache are common.
LaBSE runs are unchanged by the BGE-M3 backend (same cache keys, same stats).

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

#: relation.method -> embedding backend (library that loads and runs the bi-encoder).
BACKENDS = {"semantic_labse": "sentence_transformers", "semantic_bge_m3": "flagembedding"}
SEMANTIC_METHODS = tuple(BACKENDS)
#: BGE-M3 hub files not needed for PyTorch dense inference (ONNX copy, README images).
M3_IGNORE_PATTERNS = ["onnx/*", "imgs/*", "*.jpg", "*.webp", "*.DS_Store", ".gitattributes"]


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

    `model` may be injected (tests); otherwise the backend of `relation.method` loads
    `relation.model_name` at the pinned or resolved hub revision:
    sentence-transformers (S1, LaBSE) or FlagEmbedding BGEM3FlagModel (S2, BGE-M3).
    """

    def __init__(self, settings: Settings, model: Any = None) -> None:
        rs = settings.relation
        self.rs = rs
        self.backend = BACKENDS.get(rs.method, "sentence_transformers")
        self.model_name = rs.model_name
        self.revision = rs.semantic_model_revision
        self.precision = rs.semantic_precision
        self.batch_size = rs.batch_size
        self.native_max_length: dict[str, Any] = {}
        self.returned_representations: list[str] = []
        t0 = time.perf_counter()
        if model is None:
            model = self._load(rs) if self.backend == "sentence_transformers" else self._load_m3(rs)
        else:
            self.device = getattr(model, "device", "cpu")
        self.model = model
        self.load_s = time.perf_counter() - t0
        if self.backend == "flagembedding":
            self.max_seq_length = self._m3_max_length(model, rs)
            self.dim = int(model.model.model.config.hidden_size)
            self.device = str(model.target_devices[0])
            pool = str(getattr(model, "pooling_method", "cls")).upper()
            self.pooling = (f"{type(model.model.model).__name__} -> {pool} pooling (dense_vecs)"
                            + (" -> L2 normalize" if rs.normalize_embeddings else ""))
        else:
            self.max_seq_length = int(model.max_seq_length)
            self.dim = int(model.get_sentence_embedding_dimension())
            self.pooling = self._describe_pooling(model)
            self.device = str(getattr(model, "device", "cpu"))
        if self.dim != rs.embedding_dim:
            raise RuntimeError(f"{rs.model_name} gives {self.dim}-d embeddings, "
                               f"config says {rs.embedding_dim}")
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

    def _load_m3(self, rs) -> Any:
        """BAAI/bge-m3 via FlagEmbedding (dense only; sparse/ColBERT heads never used)."""
        try:
            import torch
            from FlagEmbedding import BGEM3FlagModel
            from huggingface_hub import snapshot_download
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("FlagEmbedding is not installed. "
                               "Run: uv sync --extra reranker") from exc
        torch.manual_seed(rs.seed)
        np.random.seed(rs.seed)
        if self.revision is None:  # record the exact hub commit the run used
            try:
                from huggingface_hub import HfApi
                self.revision = HfApi().model_info(rs.model_name).sha
            except Exception:  # offline: the locally cached snapshot is used
                self.revision = None
        # FlagEmbedding downloads a hub id without a revision (and with the ONNX copy), so
        # the pinned snapshot is resolved here and its local folder is passed instead.
        path = snapshot_download(rs.model_name, revision=self.revision,
                                 ignore_patterns=M3_IGNORE_PATTERNS)
        device = rs.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.precision == "float16" and not str(device).startswith("cuda"):
            raise ValueError("semantic_precision float16 needs a CUDA device")
        model = BGEM3FlagModel(
            path, normalize_embeddings=rs.normalize_embeddings,
            use_fp16=self.precision == "float16", use_bf16=False,
            devices=device,                      # one device: no multi-process pool
            pooling_method="cls",                # BGE-M3's own dense pooling
            query_instruction_for_retrieval=None,  # no instruction / prefix
            batch_size=rs.batch_size,
            return_dense=True, return_sparse=False, return_colbert_vecs=False)
        model.model.to(device)
        model.model.eval()
        max_len = self._m3_max_length(model, rs)
        print(f"Semantic model loaded: {rs.model_name}@{self.revision} on {device} via "
              f"FlagEmbedding BGEM3FlagModel (dense only, max_length {max_len}, {self.precision})",
              file=sys.stderr)
        return model

    def _m3_max_length(self, model: Any, rs) -> int:
        """Effective input limit: the tokenizer's model_max_length, capped by the position
        embeddings (XLM-RoBERTa reserves padding_idx + 1 positions); verified at load."""
        tok_max = int(model.tokenizer.model_max_length)
        cfg = model.model.model.config
        pos_max = int(cfg.max_position_embeddings) - int(getattr(cfg, "pad_token_id", 1) or 0) - 1
        native = min(tok_max, pos_max)
        self.native_max_length = {"tokenizer_model_max_length": tok_max,
                                  "max_position_embeddings": int(cfg.max_position_embeddings),
                                  "native_max_length": native}
        if rs.semantic_max_seq_length is not None:
            if rs.semantic_max_seq_length > native:
                raise ValueError(f"semantic_max_seq_length {rs.semantic_max_seq_length} exceeds "
                                 f"the model's native limit {native}")
            return int(rs.semantic_max_seq_length)
        return native

    @staticmethod
    def _describe_pooling(model: Any) -> str:
        try:
            return " -> ".join(type(m).__name__ for m in model)
        except TypeError:
            return type(model).__name__

    def config(self) -> dict[str, Any]:
        cfg = {"model": self.model_name, "revision": self.revision, "dim": self.dim,
               "max_seq_length": self.max_seq_length, "normalize": self.rs.normalize_embeddings,
               "precision": self.precision, "pooling": self.pooling}
        if self.backend == "flagembedding":  # LaBSE keys stay exactly as in S1
            cfg.update(library="FlagEmbedding.BGEM3FlagModel", representation="dense",
                       return_sparse=False, return_colbert_vecs=False, instruction=None)
        return cfg

    def extra_stats(self) -> dict[str, Any]:
        """Backend-specific stats (none for LaBSE, so S1 stats are unchanged)."""
        if self.backend != "flagembedding":
            return {}
        return {"embedding_library": "FlagEmbedding.BGEM3FlagModel",
                "embedding_representation": "dense",
                "return_dense": True, "return_sparse": False, "return_colbert_vecs": False,
                "representations_returned": self.returned_representations,
                "padding": "dynamic (per batch, length-sorted)",
                **self.native_max_length}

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
        self.returned_representations = []  # what this call's encode returned ([] if all cached)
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
                if self.backend == "flagembedding":
                    out = self.model.encode(batch, batch_size=self.batch_size,
                                            max_length=self.max_seq_length, return_dense=True,
                                            return_sparse=False, return_colbert_vecs=False)
                    self.returned_representations = sorted(
                        k for k, v in out.items() if v is not None)
                    if self.returned_representations != ["dense_vecs"]:
                        raise RuntimeError(f"BGE-M3 returned {self.returned_representations}, "
                                           "expected dense_vecs only")
                    vectors = np.asarray(out["dense_vecs"], dtype=np.float32)
                    vectors = vectors.reshape(len(batch), -1)
                else:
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
    key = (rs.method, rs.model_name, rs.semantic_model_revision, rs.device,
           rs.semantic_max_seq_length, rs.batch_size, rs.normalize_embeddings,
           rs.semantic_precision, rs.semantic_cache_path, rs.seed)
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
    """Sequential + bi-encoder cosine edges (S1 LaBSE, S2 BGE-M3 dense; no LLM call)."""

    name = "semantic_labse"

    def __init__(self, settings: Settings, embedder: SemanticEmbedder | None = None) -> None:
        self.settings = settings
        if settings.relation.method in BACKENDS:
            self.name = settings.relation.method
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
            **emb.extra_stats(),
        })
