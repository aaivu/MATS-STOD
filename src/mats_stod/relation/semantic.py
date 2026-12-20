"""Semantic relationship identification over fixed structural blocks
(Experiments S1 and S2: bi-encoder cosine; S3: cross-encoder relevance).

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

S3 `semantic_bge_reranker` (BAAI/bge-reranker-v2-m3 via FlagEmbedding's FlagReranker)
replaces the embeddings and cosine with joint pairwise scoring; the rest is shared:

  * every earlier-to-later pair (Si, Sj), i < j, is scored: N(N-1)/2 pairs, consecutive
    and non-consecutive, no self-pairs, one direction only, no pre-filtering;
  * input order [query, passage] = [Sj, Si]: the later block (the one to translate) is
    the query, the earlier block (a candidate context provider) is the passage; the
    edge, if any, is Si -> Sj;
  * FlagReranker is called with normalize=False (raw logit kept); sigmoid is applied
    exactly once here (numerically stable); the 0.60 threshold applies to the sigmoid
    score, strictly (> 0.60). Normalised scores are relevance scores, not calibrated
    probabilities, and are not comparable to cosine values;
  * the library's native truncation is used and recorded per pair (max_length applies
    to the combined pair incl. special tokens; the query is first capped at
    query_max_length = 3/4 max_length, then the passage is cut: 'only_second');
  * the relevance matrix has row = earlier block (passage), column = later block
    (query); only i < j entries exist (no mirroring: the score is not symmetric);
  * raw logits are cached on disk per ORDERED (query, passage) pair under a key that
    covers both texts, their order, the model, revision, lengths, truncation and
    precision; the normalisation is applied after the cache, so it is not in the key.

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
BI_ENCODER_METHODS = tuple(BACKENDS)
#: relation.method -> cross-encoder backend (S3).
CROSS_ENCODERS = {"semantic_bge_reranker": "flagreranker"}
CROSS_ENCODER_METHODS = tuple(CROSS_ENCODERS)
SEMANTIC_METHODS = BI_ENCODER_METHODS + CROSS_ENCODER_METHODS
#: BGE-M3 hub files not needed for PyTorch dense inference (ONNX copy, README images).
M3_IGNORE_PATTERNS = ["onnx/*", "imgs/*", "*.jpg", "*.webp", "*.DS_Store", ".gitattributes"]
#: bge-reranker-v2-m3 hub files not needed for inference (README images).
RERANKER_IGNORE_PATTERNS = ["assets/*", "*.png", "*.DS_Store", ".gitattributes"]
#: FlagReranker's own truncation (recorded, not replaced).
CROSS_TRUNCATION = ("flagembedding_native: query capped at query_max_length (head), then "
                    "passage cut to fit max_length incl. special tokens (only_second, head)")
CROSS_INPUT_ORDER = "query = later block Sj, passage = earlier block Si; edge Si -> Sj"


# ---- embedding cache ------------------------------------------------------------------

class EmbeddingCache:
    """key (sha256) -> float32 vector. Thread-safe, one SQLite file.

    S3 stores one raw logit per ordered pair (a 1-element vector) in its own table.
    """

    def __init__(self, path: str | Path, table: str = "embeddings") -> None:
        if table not in ("embeddings", "pair_scores"):
            raise ValueError(f"unknown cache table {table}")
        self.path = Path(path)
        self.table = table
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(f"CREATE TABLE IF NOT EXISTS {table} "
                           "(key TEXT PRIMARY KEY, dim INTEGER, vector BLOB, meta TEXT)")
        self._conn.commit()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with self._lock:
            for k in set(keys):
                row = self._conn.execute(f"SELECT vector FROM {self.table} WHERE key = ?",
                                         (k,)).fetchone()
                if row is not None:
                    out[k] = np.frombuffer(row[0], dtype=np.float32).copy()
        return out

    def put_many(self, items: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
        with self._lock:
            self._conn.executemany(
                f"INSERT OR REPLACE INTO {self.table} VALUES (?, ?, ?, ?)",
                [(k, int(v.shape[0]), np.asarray(v, dtype=np.float32).tobytes(),
                  json.dumps(meta, sort_keys=True)) for k, v in items.items()])
            self._conn.commit()


def native_max_length(tokenizer: Any, config: Any) -> dict[str, int]:
    """Native input limit of an XLM-RoBERTa model: the tokenizer's model_max_length,
    capped by the position embeddings (padding_idx + 1 positions are reserved)."""
    tok_max = int(tokenizer.model_max_length)
    pos = int(config.max_position_embeddings)
    pos_max = pos - int(getattr(config, "pad_token_id", 1) or 0) - 1
    return {"tokenizer_model_max_length": tok_max, "max_position_embeddings": pos,
            "native_max_length": min(tok_max, pos_max)}


def _resolve_revision(model_name: str, revision: str | None) -> str | None:
    if revision is not None:
        return revision
    try:  # record the exact hub commit the run used
        from huggingface_hub import HfApi
        return HfApi().model_info(model_name).sha
    except Exception:  # offline: the locally cached snapshot is used
        return None


def _cuda_sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def _inference_mode() -> Any:
    try:
        import torch
        return torch.inference_mode()
    except ImportError:  # injected test model without torch
        import contextlib
        return contextlib.nullcontext()


def stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function, element-wise (float64)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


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
        self.native_max_length = native_max_length(model.tokenizer, model.model.model.config)
        native = self.native_max_length["native_max_length"]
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


# ---- cross-encoder (S3) ---------------------------------------------------------------

class CrossEncoderScorer:
    """Loads the cross-encoder once per process and scores ordered (query, passage) pairs
    in batches (raw logits; the caller applies the sigmoid once).

    `model` may be injected (tests); otherwise FlagEmbedding's FlagReranker loads
    `relation.model_name` from the pinned (or resolved) hub snapshot.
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
        self.model = model
        self.load_s = time.perf_counter() - t0
        self.tokenizer = model.tokenizer
        self.native = native_max_length(self.tokenizer, model.model.config)
        native = self.native["native_max_length"]
        if rs.semantic_max_seq_length is not None and rs.semantic_max_seq_length > native:
            raise ValueError(f"semantic_max_seq_length {rs.semantic_max_seq_length} exceeds "
                             f"the model's native limit {native}")
        self.max_length = int(rs.semantic_max_seq_length or native)
        self.query_max_length = self.max_length * 3 // 4   # FlagReranker's own default
        self.n_special = int(self.tokenizer.num_special_tokens_to_add(pair=True))
        self.device = str(model.target_devices[0])
        self.architecture = f"cross-encoder ({type(model.model).__name__})"
        self.cache = (EmbeddingCache(rs.semantic_cache_path, table="pair_scores")
                      if rs.semantic_cache_path else None)
        self._memory: dict[str, float] = {}
        self.load_reported = False

    def _load(self, rs) -> Any:
        try:
            import torch
            from FlagEmbedding import FlagReranker
            from huggingface_hub import snapshot_download
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError("FlagEmbedding is not installed. "
                               "Run: uv sync --extra reranker") from exc
        torch.manual_seed(rs.seed)
        np.random.seed(rs.seed)
        self.revision = _resolve_revision(rs.model_name, self.revision)
        # As for BGE-M3: the pinned snapshot is resolved here and its folder passed on.
        path = snapshot_download(rs.model_name, revision=self.revision,
                                 ignore_patterns=RERANKER_IGNORE_PATTERNS)
        device = rs.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.precision == "float16" and not str(device).startswith("cuda"):
            raise ValueError("semantic_precision float16 needs a CUDA device")
        model = FlagReranker(
            path, use_fp16=self.precision == "float16",
            devices=[device],                       # one device: no multi-process pool
            normalize=False,                        # raw logits; sigmoid applied once here
            query_instruction_for_rerank=None,      # no instruction / prefix
            passage_instruction_for_rerank=None,
            batch_size=rs.batch_size)
        model.model.to(device)
        model.model.eval()
        native = native_max_length(model.tokenizer, model.model.config)["native_max_length"]
        print(f"Semantic model loaded: {rs.model_name}@{self.revision} on {device} via "
              f"FlagEmbedding FlagReranker (cross-encoder, raw logits, max_length "
              f"{rs.semantic_max_seq_length or native}, {self.precision})", file=sys.stderr)
        return model

    def config(self) -> dict[str, Any]:
        return {"model": self.model_name, "revision": self.revision,
                "library": "FlagEmbedding.FlagReranker", "architecture": "cross-encoder",
                "max_length": self.max_length, "query_max_length": self.query_max_length,
                "truncation": CROSS_TRUNCATION, "precision": self.precision,
                "output": "raw_logit", "instruction": None}

    def key(self, query: str, passage: str) -> str:
        """Score cache key: the ORDERED pair (query, passage) + model and inference config."""
        return hashlib.sha256(json.dumps({**self.config(), "query": query, "passage": passage},
                                         sort_keys=True, ensure_ascii=False
                                         ).encode("utf-8")).hexdigest()

    def _n_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False, truncation=False,
                                  verbose=False)["input_ids"])

    def token_stats(self, pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        """Per pair: original query/passage tokens, combined tokens (incl. special tokens)
        before truncation, the tokens the model reads, and which side FlagReranker cuts."""
        lengths: dict[str, int] = {}
        out = []
        for q, p in pairs:
            qn = lengths.setdefault(q, self._n_tokens(q))
            pn = lengths.setdefault(p, self._n_tokens(p))
            q_kept = min(qn, self.query_max_length)
            p_kept = min(pn, self.max_length - q_kept - self.n_special)
            out.append({"query_tokens": qn, "passage_tokens": pn,
                        "combined_tokens": qn + pn + self.n_special,
                        "model_input_tokens": q_kept + p_kept + self.n_special,
                        "truncated_query": q_kept < qn, "truncated_passage": p_kept < pn})
        return out

    def score(self, pairs: list[tuple[str, str]]) -> tuple[np.ndarray, dict[str, Any]]:
        """One raw logit per ordered (query, passage) pair (each distinct pair scored once)."""
        keys = [self.key(q, p) for q, p in pairs]
        found = {k: self._memory[k] for k in keys if k in self._memory}
        missing = [k for k in dict.fromkeys(keys) if k not in found]
        if self.cache is not None and missing:
            disk = {k: float(v[0]) for k, v in self.cache.get_many(missing).items()}
            found.update(disk)
            self._memory.update(disk)
        todo = {k: pq for k, pq in zip(keys, pairs, strict=True) if k not in found}
        score_s, n_batches = 0.0, 0
        if todo:
            batch = [[q, p] for q, p in todo.values()]
            _cuda_sync(self.device)
            t0 = time.perf_counter()
            with _inference_mode():
                raw = self.model.compute_score(batch, batch_size=self.batch_size,
                                               max_length=self.max_length,
                                               query_max_length=self.query_max_length,
                                               normalize=False)
            _cuda_sync(self.device)
            score_s = time.perf_counter() - t0
            raw = np.atleast_1d(np.asarray(raw, dtype=np.float32))
            if raw.shape != (len(batch),) or not np.all(np.isfinite(raw)):
                raise RuntimeError(f"cross-encoder returned {raw.shape} scores "
                                   f"(finite: {bool(np.all(np.isfinite(raw)))}) "
                                   f"for {len(batch)} pairs")
            n_batches = math.ceil(len(batch) / self.batch_size)
            new = {k: float(v) for k, v in zip(todo, raw, strict=True)}
            self._memory.update(new)
            found.update(new)
            if self.cache is not None:
                self.cache.put_many({k: np.array([v], np.float32) for k, v in new.items()},
                                    self.config())
        values = np.array([found[k] for k in keys], dtype=np.float64)
        return values, {"keys": keys, "n_scored": len(todo), "n_cache_hits": len(keys) - len(todo),
                        "n_batches": n_batches, "scoring_s": score_s}


_SCORERS: dict[tuple, CrossEncoderScorer] = {}


def get_scorer(settings: Settings) -> CrossEncoderScorer:
    rs = settings.relation
    key = (rs.method, rs.model_name, rs.semantic_model_revision, rs.device,
           rs.semantic_max_seq_length, rs.batch_size, rs.semantic_precision,
           rs.semantic_cache_path, rs.seed)
    if key not in _SCORERS:
        _SCORERS[key] = CrossEncoderScorer(settings)
    return _SCORERS[key]


# ---- similarity statistics and DAG ----------------------------------------------------

def nonsequential_pair_scores(sims: np.ndarray) -> list[float]:
    """Scores of the eligible non-sequential pairs (i < j, j - i >= 2)."""
    n = sims.shape[0]
    return [float(sims[i, j]) for i in range(n) for j in range(i + 2, n)]


def similarity_summary(scores: list[float], threshold: float | None) -> dict[str, Any]:
    """Descriptive statistics of pair scores (analysis only; never changes the threshold).

    threshold None (S3 raw logits): the threshold fields are left empty.
    """
    if not scores:
        return {"n_pairs": 0, "min": None, "max": None, "mean": None, "median": None, "std": None,
                **{f"p{p}": None for p in PERCENTILES if p != 50},
                "n_above_threshold": 0, "pct_above_threshold": None}
    a = np.asarray(scores, dtype=np.float64)
    pct = np.percentile(a, PERCENTILES)
    r = lambda v: round(float(v), SCORE_DECIMALS)  # noqa: E731
    summary = {"n_pairs": int(a.size), "min": r(a.min()), "max": r(a.max()), "mean": r(a.mean()),
               "median": r(pct[1]), "std": r(a.std(ddof=0)),
               "p25": r(pct[0]), "p75": r(pct[2]), "p90": r(pct[3]), "p95": r(pct[4])}
    if threshold is None:
        return {**summary, "n_above_threshold": None, "pct_above_threshold": None}
    above = int((np.round(a, SCORE_DECIMALS) > threshold).sum())
    return {**summary, "n_above_threshold": above,
            "pct_above_threshold": round(100 * above / a.size, 4)}


def semantic_edges(segments: list[Segment], sims: np.ndarray, threshold: float,
                   origin: str = "embedding", raw: np.ndarray | None = None) -> list[Edge]:
    """Union of sequential and semantic relationships, one edge per node pair.

    Reads sims[i, j] for i < j only. S3 passes the sigmoid relevance matrix, origin
    "reranker" and the raw logits (stored as scores["semantic_raw"], analysis only).
    """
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
                origin="structural" if sequential else origin,
                evidence=None, confidence=1.0 if sequential else score,
                relations=relations,
                scores={SEQUENTIAL: 1.0 if sequential else 0.0, SEMANTIC: score,
                        **({"semantic_raw": round(float(raw[i, j]), SCORE_DECIMALS)}
                           if raw is not None else {})},
            ))
    return edges


class SemanticEdgeInferrer(EdgeInferrer):
    """Sequential + semantic edges: bi-encoder cosine (S1 LaBSE, S2 BGE-M3 dense) or
    cross-encoder relevance (S3 bge-reranker-v2-m3). No LLM call."""

    name = "semantic_labse"

    def __init__(self, settings: Settings, embedder: SemanticEmbedder | None = None,
                 scorer: CrossEncoderScorer | None = None) -> None:
        self.settings = settings
        if settings.relation.method in SEMANTIC_METHODS:
            self.name = settings.relation.method
        self.threshold = settings.relation.semantic_threshold
        self.cross = settings.relation.method in CROSS_ENCODERS
        if self.cross:
            self.embedder = None
            self.scorer = scorer or get_scorer(settings)
        else:
            self.embedder = embedder or get_embedder(settings)

    def infer(self, segments: list[Segment]) -> EdgeInferenceResult:
        if self.cross:
            return self._infer_cross(segments)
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

    def _infer_cross(self, segments: list[Segment]) -> EdgeInferenceResult:
        """S3: score every (query = Sj, passage = Si), i < j, jointly; sigmoid once; edges."""
        sc = self.scorer
        ordered = sorted(segments, key=lambda s: s.order)
        n = len(ordered)
        texts = [s.text for s in ordered]                    # original block text
        t0 = time.perf_counter()
        jobs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        pairs = [(texts[j], texts[i]) for i, j in jobs]      # [query, passage] = [Sj, Si]
        gen_s = time.perf_counter() - t0
        tokens = sc.token_stats(pairs)
        raw, info = sc.score(pairs) if pairs else (np.zeros(0), {
            "keys": [], "n_scored": 0, "n_cache_hits": 0, "n_batches": 0, "scoring_s": 0.0})
        t1 = time.perf_counter()
        norm = stable_sigmoid(raw)                           # applied exactly once
        norm_s = time.perf_counter() - t1
        rel = np.full((n, n), np.nan)                        # row = earlier, column = later
        raw_m = np.full((n, n), np.nan)
        for (i, j), r_, s_ in zip(jobs, raw, norm, strict=True):
            raw_m[i, j], rel[i, j] = r_, s_
        t2 = time.perf_counter()
        edges = semantic_edges(ordered, rel, self.threshold, origin="reranker", raw=raw_m)
        edge_s = time.perf_counter() - t2
        additional = [e for e in edges if SEQUENTIAL not in e.relations]
        truncated = [k for k, t in enumerate(tokens)
                     if t["truncated_query"] or t["truncated_passage"]]
        over = [k for k, t in enumerate(tokens) if t["combined_tokens"] > sc.max_length]
        combined = [t["combined_tokens"] for t in tokens]
        load_s = 0.0
        if not sc.load_reported:
            load_s, sc.load_reported = sc.load_s, True
        nonseq = [k for k, (i, j) in enumerate(jobs) if j - i >= 2]
        ids = [s.seg_id for s in ordered]

        def cell(x: float) -> float | None:
            return None if np.isnan(x) else round(float(x), SCORE_DECIMALS)

        return EdgeInferenceResult(edges=edges, stats={
            "inferrer": self.name,
            "llm_calls": 0,
            "n_planned_calls": 0,
            "relation_types": [SEQUENTIAL, SEMANTIC],
            "semantic_model": sc.model_name,
            "semantic_model_revision": sc.revision,
            "semantic_threshold": self.threshold,
            "threshold_rule": "sigmoid(raw) > threshold",
            "architecture": sc.architecture,
            "crossencoder_library": "FlagEmbedding.FlagReranker",
            "input_ordering": CROSS_INPUT_ORDER,
            "score_normalization": ("sigmoid applied once to raw logits "
                                    "(FlagReranker normalize=False)"),
            "embedding_statistics": ("not applicable (cross-encoder: no block embeddings, "
                                     "no cosine)"),
            "crossencoder_device": sc.device,
            "crossencoder_precision": sc.precision,
            "crossencoder_batch_size": sc.batch_size,
            "max_combined_length": sc.max_length,
            "query_max_length": sc.query_max_length,
            "n_special_tokens_pair": sc.n_special,
            "truncation_strategy": CROSS_TRUNCATION,
            **sc.native,
            "n_candidate_pairs": len(jobs),
            "n_pair_scores": int(raw.size),
            "n_pairs_scored": info["n_scored"],
            "n_pair_cache_hits": info["n_cache_hits"],
            "n_crossencoder_batches": info["n_batches"],
            "pair_cache_keys": info["keys"],
            "max_combined_tokens": max(combined, default=0),
            "mean_combined_tokens": round(float(np.mean(combined)), 2) if combined else None,
            "n_pairs_over_max_length": len(over),
            "n_truncated_pairs": len(truncated),
            "n_truncated_query_side": sum(1 for t in tokens if t["truncated_query"]),
            "n_truncated_passage_side": sum(1 for t in tokens if t["truncated_passage"]),
            "pct_truncated_pairs": round(100 * len(truncated) / len(jobs), 4) if jobs else None,
            "truncated_pairs": [f"{ids[jobs[k][0]]}->{ids[jobs[k][1]]}" for k in truncated],
            "semantic_model_load_s": round(load_s, 6),
            "pair_generation_s": round(gen_s, 6),
            "crossencoder_scoring_s": round(info["scoring_s"], 6),
            "score_normalization_s": round(norm_s, 6),
            "edge_construction_s": round(edge_s, 6),
            "n_eligible_pairs": len(jobs),
            "n_eligible_nonsequential_pairs": (n - 1) * (n - 2) // 2 if n >= 2 else 0,
            "n_sequential_edges": max(n - 1, 0),
            "n_semantic_labelled_edges": sum(1 for e in edges if SEMANTIC in e.relations),
            "n_additional_semantic_edges": len(additional),
            "n_consecutive_pairs_also_semantic": sum(
                1 for e in edges if SEQUENTIAL in e.relations and SEMANTIC in e.relations),
            # Descriptive only (eligible non-sequential pairs); never used to choose edges.
            "nonseq_relevance": similarity_summary([float(norm[k]) for k in nonseq],
                                                   self.threshold),
            "nonseq_relevance_raw": similarity_summary([float(raw[k]) for k in nonseq], None),
            # Every scored pair (query = dst, passage = src); not used in prompts.
            "pairs": [{"src": ids[i], "dst": ids[j], "query_seg_id": ids[j],
                       "passage_seg_id": ids[i], "consecutive": j == i + 1,
                       "raw_score": round(float(raw[k]), SCORE_DECIMALS),
                       "score": round(float(norm[k]), SCORE_DECIMALS),
                       "above_threshold": round(float(norm[k]), SCORE_DECIMALS) > self.threshold,
                       **tokens[k]} for k, (i, j) in enumerate(jobs)],
            # Matrices: row = earlier (passage), column = later (query); None = not evaluated.
            "relevance_ids": ids,
            "relevance_matrix": [[cell(x) for x in row] for row in rel],
            "relevance_raw_matrix": [[cell(x) for x in row] for row in raw_m],
        })
