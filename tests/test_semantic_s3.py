"""Experiment S3: sequential + BGE cross-encoder relevance (semantic_bge_reranker, 0.60).

Same pipeline as S1/S2 (tests/test_semantic_s1.py, tests/test_semantic_s2.py); only the
relationship scorer differs. FlagReranker is replaced by a small deterministic stand-in
with the same interface (no download, no GPU) whose score is deliberately asymmetric,
so these tests check what S3 adds: all N(N-1)/2 earlier-to-later pairs, the
[query, passage] = [later, earlier] order, raw logits + one sigmoid, the threshold on
the sigmoid score, truncation records, ordered pair-score caching, no fallback.
"""

import math
import zlib

import numpy as np
import pytest

from mats_stod.config import load_settings
from mats_stod.io.parallel import DocPair
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger
from mats_stod.pipelines.graph_pipeline import build_document_graph
from mats_stod.relation import semantic
from mats_stod.relation.semantic import (
    CrossEncoderScorer,
    EmbeddingCache,
    semantic_edges,
    similarity_summary,
    stable_sigmoid,
)

S2 = "configs/experiments/S2_sequential_bge_m3_cosine.yaml"
S3 = "configs/experiments/S3_sequential_bge_cross_encoder.yaml"
TEXT = ("ප්‍රාදේශීය ලේකම් කාර්යාලය, කොළඹ.\n\nඅද දින රැස්වීම.\n\nගාස්තු ගෙවන්න.\n\n"
        "ප්‍රාදේශීය ලේකම් කාර්යාලය, කොළඹ 07.")


class StubTokenizer:
    def __init__(self, model_max_length=8192):
        self.model_max_length = model_max_length

    def __call__(self, text, add_special_tokens=True, truncation=False, verbose=False):
        return {"input_ids": list(range(len(text.split()) + (2 if add_special_tokens else 0)))}

    def num_special_tokens_to_add(self, pair=False):
        return 4 if pair else 2          # XLM-R: <s> q </s></s> p </s>


class _Cfg:
    def __init__(self, max_position_embeddings):
        self.max_position_embeddings = max_position_embeddings
        self.pad_token_id = 1


class XLMRobertaForSequenceClassification:  # named like the real model
    def __init__(self, max_position_embeddings):
        self.config = _Cfg(max_position_embeddings)


def _trigrams(t):
    return {t[i:i + 3] for i in range(max(len(t) - 2, 1))}


class StubReranker:
    """FlagReranker stand-in: raw logit from shared character trigrams, plus an
    asymmetric term (longer query than passage scores higher), so order matters."""

    def __init__(self, tokenizer_max=8192, max_position_embeddings=8194, fail=False):
        self.tokenizer = StubTokenizer(tokenizer_max)
        self.model = XLMRobertaForSequenceClassification(max_position_embeddings)
        self.target_devices = ["cpu"]
        self.calls: list[dict] = []
        self.fail = fail

    @staticmethod
    def logit(q, p):
        a, b = _trigrams(q), _trigrams(p)
        return 8.0 * len(a & b) / max(len(a | b), 1) - 2.0 + 0.01 * (len(q) - len(p)) \
            + (zlib.crc32(f"{q}\x00{p}".encode()) % 7) / 100

    def compute_score(self, pairs, batch_size, max_length, query_max_length, normalize):
        if self.fail:
            raise RuntimeError("scoring failed")
        self.calls.append({"pairs": [tuple(x) for x in pairs], "batch_size": batch_size,
                           "max_length": max_length, "query_max_length": query_max_length,
                           "normalize": normalize})
        return [self.logit(q, p) for q, p in pairs]


def _settings(config=S3, **relation):
    return load_settings(overlays=[config], overrides={
        "llm": {"provider": "fake", "use_cache": False},
        "relation": {"semantic_cache_path": None, "semantic_model_revision": "test", **relation}})


def _graph(text, monkeypatch, model=None, **relation):
    s = _settings(**relation)
    sc = CrossEncoderScorer(s, model=model or StubReranker())
    monkeypatch.setattr(semantic, "get_scorer", lambda settings: sc)
    pair = DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text, reference_text=None)
    ledger = CallLedger()
    doc = build_document_graph(pair, s, CachedLLM(FakeLLM(), cache=None, ledger=ledger))
    return doc, ledger, sc


def test_s3_configuration_differs_from_s2_only_in_the_scorer():
    s3 = load_settings(overlays=[S3], overrides={"llm": {"provider": "fake"}})
    s2 = load_settings(overlays=[S2], overrides={"llm": {"provider": "fake"}})
    rel = s3.relation
    assert rel.method == "semantic_bge_reranker" and rel.model_name == "BAAI/bge-reranker-v2-m3"
    assert rel.semantic_threshold == 0.60 and rel.semantic_precision == "float32" and rel.batch_size == 32
    assert rel.semantic_max_seq_length is None                   # verified native limit (8192)
    assert "S3_sequential_bge_cross_encoder" in s3.llm.cache_path
    assert "S3_sequential_bge_cross_encoder" in rel.semantic_cache_path
    a, b = s2.model_dump(), s3.model_dump()
    for k in ("translation", "memory", "segmentation", "terminology", "graph"):
        assert a[k] == b[k], k
    la, lb = dict(a["llm"]), dict(b["llm"])
    la.pop("cache_path"), lb.pop("cache_path")
    assert la == lb                                              # same Gemma settings
    changed = {k for k in a["relation"] if a["relation"][k] != b["relation"][k]}
    # embedding_dim / normalize_embeddings are not used by S3 (no embeddings)
    assert changed <= {"method", "model_name", "embedding_dim", "semantic_model_revision",
                       "semantic_cache_path"}


def test_all_pairs_scored_in_query_later_passage_earlier_order(monkeypatch):
    doc, ledger, sc = _graph(TEXT, monkeypatch)
    g, st = doc.graph, doc.stats
    ordered = sorted(g.segments, key=lambda s: s.order)
    ids, texts = [s.seg_id for s in ordered], [s.text for s in ordered]
    n = len(ids)
    assert n == 4 and st["edge_inferrer"] == "semantic_bge_reranker"
    assert st["inferrer_llm_calls"] == 0 and ledger.n_calls == 0
    call, = sc.model.calls                                       # one batched call per document
    assert call["normalize"] is False                            # raw logits; sigmoid applied here
    assert call["max_length"] == 8192 and call["query_max_length"] == 6144 and call["batch_size"] == 32
    want = [(texts[j], texts[i]) for i in range(n) for j in range(i + 1, n)]  # [query, passage]
    assert call["pairs"] == want and len(want) == n * (n - 1) // 2 == st["inferrer_n_candidate_pairs"]
    for p in st["inferrer_pairs"]:
        i, j = ids.index(p["src"]), ids.index(p["dst"])
        assert i < j and p["query_seg_id"] == p["dst"] and p["passage_seg_id"] == p["src"]
        raw = StubReranker.logit(texts[j], texts[i])
        assert p["raw_score"] == pytest.approx(raw, abs=1e-5)
        assert p["score"] == pytest.approx(1 / (1 + math.exp(-raw)), abs=1e-6)  # one sigmoid
        assert p["above_threshold"] == (p["score"] > 0.60)
    # no embeddings, no cosine
    assert not any(k.startswith(("inferrer_embedding_", "inferrer_similarity_")) for k in st
                   if k != "inferrer_embedding_statistics")
    assert st["inferrer_embedding_statistics"].startswith("not applicable")
    assert st["inferrer_architecture"] == "cross-encoder (XLMRobertaForSequenceClassification)"
    # matrix: row = earlier, column = later, only i < j, not mirrored
    rel = st["inferrer_relevance_matrix"]
    for i in range(n):
        for j in range(n):
            assert (rel[i][j] is None) == (i >= j)
    # edges: sequential always, semantic iff sigmoid > 0.60, raw kept, origin reranker
    by = {(p["src"], p["dst"]): p for p in st["inferrer_pairs"]}
    for e in g.edges:
        p = by[(e.src, e.dst)]
        assert ("semantic" in e.relations) == (p["score"] > 0.60)
        assert e.scores["semantic"] == p["score"] and e.scores["semantic_raw"] == p["raw_score"]
        assert e.origin == ("structural" if ids.index(e.dst) - ids.index(e.src) == 1 else "reranker")
    assert all((ids[k], ids[k + 1]) in {(e.src, e.dst) for e in g.edges} for k in range(n - 1))
    assert {(e.src, e.dst) for e in g.edges if "semantic" in e.relations} == \
        {k for k, p in by.items() if p["score"] > 0.60}
    assert g.parents(ids[3])[-1] == ids[2]                       # document order, each once
    assert st["inferrer_nonseq_relevance"]["n_pairs"] == st["inferrer_n_eligible_nonsequential_pairs"] == 3
    assert st["inferrer_nonseq_relevance_raw"]["n_above_threshold"] is None  # threshold on sigmoid only


def test_threshold_applies_to_the_sigmoid_score_strictly():
    class Seg:
        def __init__(self, i):
            self.seg_id, self.order = f"d-s{i:04d}", i

    segs = [Seg(i) for i in range(3)]
    raw = np.full((3, 3), np.nan)
    raw[0, 2] = 0.45            # raw < 0.60 but sigmoid = 0.6106 > 0.60 -> edge
    raw[0, 1] = math.log(0.6 / 0.4)   # sigmoid exactly 0.60 -> no semantic label (strict)
    raw[1, 2] = 0.30            # sigmoid 0.5744 -> no edge beyond the sequential one
    rel = np.full((3, 3), np.nan)
    rel[~np.isnan(raw)] = stable_sigmoid(raw[~np.isnan(raw)])
    edges = {(e.src, e.dst): e for e in semantic_edges(segs, rel, 0.60, origin="reranker", raw=raw)}
    assert edges[("d-s0000", "d-s0002")].relations == {"semantic": pytest.approx(0.610639, abs=1e-6)}
    assert edges[("d-s0000", "d-s0001")].relations == {"sequential": 1.0}
    assert edges[("d-s0001", "d-s0002")].relations == {"sequential": 1.0}
    assert edges[("d-s0000", "d-s0002")].scores["semantic_raw"] == 0.45


def test_truncation_records_follow_flagreranker(monkeypatch):
    # native limit = min(tokenizer max, positions - 2) = 18; query cap = 13; 4 special tokens
    long_a = " ".join(f"a{k}" for k in range(16))
    long_b = " ".join(f"b{k}" for k in range(9))
    text = f"{long_a}\n\nකෙටි.\n\n{long_b}"
    doc, _, sc = _graph(text, monkeypatch, model=StubReranker(max_position_embeddings=20))
    st = doc.stats
    assert st["inferrer_max_combined_length"] == 18 and st["inferrer_query_max_length"] == 13
    assert sc.model.calls[0]["max_length"] == 18 and sc.model.calls[0]["query_max_length"] == 13
    by = {(p["src"][-1], p["dst"][-1]): p for p in st["inferrer_pairs"]}
    p01 = by[("0", "1")]        # query = short (1), passage = long_a (16): passage cut
    assert (p01["query_tokens"], p01["passage_tokens"], p01["combined_tokens"]) == (1, 16, 21)
    assert p01["model_input_tokens"] == 18 and p01["truncated_passage"] and not p01["truncated_query"]
    p02 = by[("0", "2")]        # query = long_b (9) fits its cap; passage cut to 18 - 9 - 4 = 5
    assert p02["model_input_tokens"] == 18 and p02["truncated_passage"] and not p02["truncated_query"]
    p12 = by[("1", "2")]        # 9 + 1 + 4 = 14 <= 18: nothing cut
    assert p12["combined_tokens"] == 14 and not (p12["truncated_query"] or p12["truncated_passage"])
    assert st["inferrer_n_truncated_pairs"] == st["inferrer_n_pairs_over_max_length"] == 2
    assert st["inferrer_pct_truncated_pairs"] == pytest.approx(66.6667)
    assert len(doc.graph.segments) == 3                          # truncation never splits a block
    with pytest.raises(ValueError, match="native limit"):
        CrossEncoderScorer(_settings(semantic_max_seq_length=9000), model=StubReranker())


def test_pair_cache_is_ordered_and_reused(tmp_path, monkeypatch):
    s = _settings(semantic_cache_path=str(tmp_path / "pairs.sqlite"))
    a = CrossEncoderScorer(s, model=StubReranker())
    assert a.key("x", "y") != a.key("y", "x")                    # order is part of the key
    pairs = [("q one two", "p one"), ("p one", "q one two"), ("q one two", "p one")]
    raw, info = a.score(pairs)
    assert info["n_scored"] == 2 and info["n_cache_hits"] == 1   # each distinct ordered pair once
    assert raw[0] != raw[1] and raw[0] == raw[2]
    b = CrossEncoderScorer(s, model=StubReranker())               # new process: disk cache
    raw_b, info_b = b.score(pairs)
    assert info_b["n_scored"] == 0 and b.model.calls == [] and np.array_equal(raw, raw_b)
    assert a.key("x", "y") != CrossEncoderScorer(_settings(semantic_model_revision="other"),
                                                 model=StubReranker()).key("x", "y")
    assert a.key("x", "y") != CrossEncoderScorer(_settings(semantic_max_seq_length=512),
                                                 model=StubReranker()).key("x", "y")
    # stored in its own table: S1/S2 embedding tables are untouched
    assert EmbeddingCache(tmp_path / "pairs.sqlite").get_many(list(info["keys"])) == {}


def test_scoring_failure_is_not_replaced_by_a_sequential_graph(monkeypatch):
    with pytest.raises(RuntimeError, match="scoring failed"):
        _graph(TEXT, monkeypatch, model=StubReranker(fail=True))


def test_stable_sigmoid_and_bi_encoder_outputs_unchanged():
    with np.errstate(over="raise", invalid="raise"):   # no overflow / NaN at the extremes
        assert stable_sigmoid(np.array([-1000.0, 0.0, 1000.0])).tolist() == [0.0, 0.5, 1.0]

    class Seg:
        def __init__(self, i):
            self.seg_id, self.order = f"d-s{i:04d}", i

    sims = np.array([[1.0, 0.2, 0.7], [0.2, 1.0, 0.1], [0.7, 0.1, 1.0]])
    e = {(x.src, x.dst): x for x in semantic_edges([Seg(i) for i in range(3)], sims, 0.60)}
    assert e[("d-s0000", "d-s0002")].origin == "embedding"       # S1/S2 edges as before
    assert set(e[("d-s0000", "d-s0002")].scores) == {"sequential", "semantic"}
    s = similarity_summary([0.7, 0.1, 0.65], 0.60)
    assert s["n_above_threshold"] == 2 and s["pct_above_threshold"] == pytest.approx(66.6667)
