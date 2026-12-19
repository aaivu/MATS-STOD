"""Lexical (TF-IDF) relationship identification, shared by P0 and Experiments L1-L4.

One implementation for every lexical experiment: the P0 threshold analysis and the
L1-L4 translation runs import the tokenizer, the TF-IDF configuration and the
similarity computation from here, so the scores that chose a threshold are exactly
the scores the translation runs threshold.

  L1  word TF-IDF, (1,1)        L2  char_wb (3,3)
  L3  char_wb (4,4)             L4  char_wb (3,5): 3-, 4- and 5-grams in one vocabulary

TF-IDF is fitted on the blocks of one document only; cosine = dot product of the
L2-normalised rows. NFC and tokenisation apply to the feature input only, never to
the segment text that is translated.

DAG (`LexicalEdgeInferrer`): Si -> Si+1 always (sequential, score 1.0); i -> j
(i < j) when similarity > threshold (strictly greater). One edge per node pair:
a consecutive pair that also passes the threshold carries both labels on the same
edge. `Edge.relations` holds the labels that apply with their scores;
`Edge.scores` holds every computed score of the pair (the lexical similarity of a
sequential-only edge too). No combined weight, no top-K, no parent cap.
"""

from __future__ import annotations

import time
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..config import Settings
from ..graph.edge_inference import EdgeInferenceResult, EdgeInferrer
from ..schemas import Edge, Segment

SEQUENTIAL = "sequential"
LEXICAL = "lexical"
SCORE_DECIMALS = 6

# ---- feature extraction (P0) ----------------------------------------------------------

_JOINERS = {"‌", "‍"}  # ZWNJ / ZWJ: part of Sinhala conjuncts and Tamil spellings
_INNER = {".", "/", "-"}         # kept inside reference IDs and numbers: 2015.10.02, MPA/01/2020


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _word_char(ch: str) -> bool:
    """Letters, combining marks (Sinhala/Tamil vowel signs, virama), digits, ZWJ/ZWNJ."""
    return ch in _JOINERS or unicodedata.category(ch)[0] in "LMN"


def word_tokens(text: str) -> list[str]:
    """Unicode-aware word tokens: no split inside a word at a vowel sign, virama or ZWJ,
    single-character tokens kept, '.', '/', '-' kept between word characters so that
    dates, numbers and reference identifiers stay one token. No lowercasing, no stop words."""
    text = nfc(text)
    tokens, cur, i, n = [], [], 0, len(text)
    while i < n:
        ch = text[i]
        if _word_char(ch):
            cur.append(ch)
        elif ch in _INNER and cur and i + 1 < n and _word_char(text[i + 1]):
            cur.append(ch)
        elif cur:
            tokens.append("".join(cur))
            cur = []
        i += 1
    if cur:
        tokens.append("".join(cur))
    return tokens


#: Settings shared by every lexical representation.
COMMON = {"norm": "l2", "use_idf": True, "smooth_idf": True, "sublinear_tf": False,
          "min_df": 1, "max_df": 1.0, "max_features": None, "lowercase": False,
          "stop_words": None}

#: The four representations of P0 / L1-L4 (key = P0 method id).
METHODS: dict[str, dict[str, Any]] = {
    "L1_word_1_1": {"label": "L1 word (1,1)", "analyzer": "word", "ngram_range": (1, 1)},
    "L2_char_3_3": {"label": "L2 char (3,3)", "analyzer": "char_wb", "ngram_range": (3, 3)},
    "L3_char_4_4": {"label": "L3 char (4,4)", "analyzer": "char_wb", "ngram_range": (4, 4)},
    "L4_char_3_5": {"label": "L4 char (3,5)", "analyzer": "char_wb", "ngram_range": (3, 5)},
}


def make_vectorizer(analyzer: str, ngram_range: tuple[int, int]) -> TfidfVectorizer:
    """`word`: the Unicode-aware tokenizer above (unigrams only; it is the analyzer, so
    scikit-learn's default token pattern is never used). `char_wb`: character n-grams
    within word boundaries over NFC code points."""
    if analyzer == "word":
        if tuple(ngram_range) != (1, 1):
            raise ValueError("word TF-IDF is defined for ngram_range (1, 1) only")
        return TfidfVectorizer(**COMMON, analyzer=word_tokens)
    if analyzer == "char_wb":
        return TfidfVectorizer(**COMMON, analyzer="char_wb", ngram_range=tuple(ngram_range),
                               preprocessor=nfc)
    raise ValueError(f"unknown lexical analyzer: {analyzer!r}")


@dataclass
class SimilarityResult:
    matrix: np.ndarray         # n x n cosine similarity, clipped to [0, 1]
    vocabulary_size: int       # 0 = empty vocabulary (all-zero matrix)
    raw_violation: float       # how far raw scores left [0, 1] before clipping
    vectorization_s: float
    similarity_s: float
    nnz: int = 0               # non-zero entries of the sparse TF-IDF matrix (rows x vocabulary)


def tfidf_feature_stats(n_rows: int, n_cols: int, nnz: int) -> dict[str, Any]:
    """Shape, non-zero count and sparsity of one document's TF-IDF matrix (analysis only).

    sparsity = 1 - nnz / (rows x columns); None for an empty matrix (no rows or an
    empty vocabulary). This is the sparsity of the feature matrix, not of the DAG."""
    total = n_rows * n_cols
    return {"tfidf_matrix_shape": [n_rows, n_cols], "tfidf_vector_dim": n_cols,
            "tfidf_nnz": nnz, "tfidf_sparsity": round(1.0 - nnz / total, 6) if total else None}


def tfidf_similarity(texts: list[str], analyzer: str,
                     ngram_range: tuple[int, int]) -> SimilarityResult:
    """Cosine similarity of one document's segments (TF-IDF fitted on this document).

    A segment without features has a zero row (similarity 0 to everything, also to
    itself); an empty vocabulary gives an all-zero matrix.
    """
    n = len(texts)
    t0 = time.perf_counter()
    if n == 0:
        return SimilarityResult(np.zeros((0, 0)), 0, 0.0, 0.0, 0.0)
    try:
        x = make_vectorizer(analyzer, ngram_range).fit_transform(texts)
    except ValueError:  # empty vocabulary
        t1 = time.perf_counter()
        return SimilarityResult(np.zeros((n, n)), 0, 0.0, t1 - t0, 0.0)
    t1 = time.perf_counter()
    s = (x @ x.T).toarray()  # n x n only; the n x vocabulary matrix x stays sparse
    violation = float(max(0.0, -s.min(), s.max() - 1.0))
    s = np.clip(s, 0.0, 1.0)
    return SimilarityResult(s, x.shape[1], violation, t1 - t0, time.perf_counter() - t1, int(x.nnz))


# ---- DAG (L1-L4) ----------------------------------------------------------------------

def lexical_edges(segments: list[Segment], sims: np.ndarray, threshold: float) -> list[Edge]:
    """Union of sequential and lexical relationships, one edge per node pair."""
    ordered = sorted(segments, key=lambda s: s.order)
    n = len(ordered)
    edges: list[Edge] = []
    for i in range(n):
        for j in range(i + 1, n):
            score = round(float(sims[i, j]), SCORE_DECIMALS)
            sequential = j == i + 1
            lexical = score > threshold
            if not (sequential or lexical):
                continue
            relations: dict[str, float] = {}
            if sequential:
                relations[SEQUENTIAL] = 1.0
            if lexical:
                relations[LEXICAL] = score
            edges.append(Edge(
                src=ordered[i].seg_id, dst=ordered[j].seg_id,
                type="continuation" if sequential else "graft_dependency",
                origin="structural" if sequential else "lexical",
                evidence=None, confidence=1.0 if sequential else score,
                relations=relations,
                scores={SEQUENTIAL: 1.0 if sequential else 0.0, LEXICAL: score},
            ))
    return edges


class LexicalEdgeInferrer(EdgeInferrer):
    """Sequential + TF-IDF lexical edges (CPU only, no model, no LLM call)."""

    name = "lexical_tfidf"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        rel = settings.relation
        self.analyzer = rel.lexical_analyzer
        self.ngram_range = tuple(rel.lexical_ngram_range)
        self.threshold = rel.lexical_threshold
        make_vectorizer(self.analyzer, self.ngram_range)  # fail fast on a bad configuration

    def infer(self, segments: list[Segment]) -> EdgeInferenceResult:
        ordered = sorted(segments, key=lambda s: s.order)
        n = len(ordered)
        sim = tfidf_similarity([s.text for s in ordered], self.analyzer, self.ngram_range)
        t0 = time.perf_counter()
        edges = lexical_edges(ordered, sim.matrix, self.threshold)
        edge_s = time.perf_counter() - t0
        additional = [e for e in edges if SEQUENTIAL not in e.relations]
        return EdgeInferenceResult(edges=edges, stats={
            "inferrer": self.name,
            "llm_calls": 0,
            "n_planned_calls": 0,
            "relation_types": [SEQUENTIAL, LEXICAL],
            "lexical_analyzer": self.analyzer,
            "lexical_ngram_range": list(self.ngram_range),
            "lexical_threshold": self.threshold,
            "threshold_rule": "similarity > threshold",
            "vocabulary_size": sim.vocabulary_size,
            # TF-IDF feature statistics (analysis only; do not affect edges or prompts).
            **tfidf_feature_stats(n, sim.vocabulary_size, sim.nnz),
            "empty_vocabulary": bool(n and sim.vocabulary_size == 0),
            "n_zero_vectors": int(sum(1 for i in range(n) if sim.matrix[i, i] == 0.0)),
            "raw_similarity_violation": sim.raw_violation,
            "n_eligible_nonsequential_pairs": (n - 1) * (n - 2) // 2 if n >= 2 else 0,
            "n_sequential_edges": max(n - 1, 0),
            "n_lexical_labelled_edges": sum(1 for e in edges if LEXICAL in e.relations),
            "n_additional_lexical_edges": len(additional),
            "n_consecutive_pairs_also_lexical": sum(
                1 for e in edges if SEQUENTIAL in e.relations and LEXICAL in e.relations),
            "tfidf_vectorization_s": round(sim.vectorization_s, 6),
            "similarity_s": round(sim.similarity_s, 6),
            "edge_construction_s": round(edge_s, 6),
            # Saved for analysis (row/column order = segment order); not used in prompts.
            "similarity_ids": [s.seg_id for s in ordered],
            "similarity_matrix": [[round(float(v), SCORE_DECIMALS) for v in row]
                                  for row in sim.matrix],
        })
