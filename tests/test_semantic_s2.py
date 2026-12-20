"""Experiment S2: sequential + BGE-M3 dense cosine (semantic_bge_m3, threshold 0.60).

Same pipeline as S1 (tests/test_semantic_s1.py); only the embedding backend differs.
BGEM3FlagModel is replaced by a small deterministic stand-in with the same interface
(no download, no GPU), so these tests check what S2 adds: dense-only encoding, the
verified native max length, BGE-M3 stats, separate cache keys, and that S1 (LaBSE)
cache keys and stats are unchanged by the second backend.
"""

import hashlib
import json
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
from mats_stod.relation.semantic import SemanticEmbedder

S1 = "configs/experiments/S1_sequential_labse_cosine.yaml"
S2 = "configs/experiments/S2_sequential_bge_m3_cosine.yaml"
TEXT = ("ප්‍රාදේශීය ලේකම් කාර්යාලය, කොළඹ.\n\nඅද දින රැස්වීම.\n\nගාස්තු ගෙවන්න.\n\n"
        "ප්‍රාදේශීය ලේකම් කාර්යාලය, කොළඹ 07.")
DIM = 1024


class StubTokenizer:
    def __init__(self, model_max_length=8192):
        self.model_max_length = model_max_length

    def __call__(self, text, add_special_tokens=True, truncation=False, verbose=False):
        return {"input_ids": list(range(len(text.split()) + (2 if add_special_tokens else 0)))}


class _Cfg:
    def __init__(self, max_position_embeddings):
        self.hidden_size = DIM
        self.max_position_embeddings = max_position_embeddings
        self.pad_token_id = 1


class XLMRobertaModel:  # named like the real backbone (pooling description)
    def __init__(self, max_position_embeddings):
        self.config = _Cfg(max_position_embeddings)


class _Inner:
    def __init__(self, max_position_embeddings):
        self.model = XLMRobertaModel(max_position_embeddings)


class StubM3:
    """BGEM3FlagModel stand-in: 1024-d hashed character-trigram dense vectors."""

    pooling_method = "cls"

    def __init__(self, tokenizer_max=8192, max_position_embeddings=8194):
        self.tokenizer = StubTokenizer(tokenizer_max)
        self.model = _Inner(max_position_embeddings)
        self.target_devices = ["cpu"]
        self.encoded: list[str] = []
        self.calls: list[dict] = []

    def encode(self, sentences, batch_size, max_length, return_dense, return_sparse, return_colbert_vecs):
        self.calls.append({"batch_size": batch_size, "max_length": max_length, "return_dense": return_dense,
                           "return_sparse": return_sparse, "return_colbert_vecs": return_colbert_vecs})
        self.encoded += list(sentences)
        out = np.zeros((len(sentences), DIM), dtype=np.float32)
        for r, t in enumerate(sentences):
            for i in range(max(len(t) - 2, 1)):
                out[r, zlib.crc32(t[i:i + 3].encode("utf-8")) % DIM] += 1.0
        out /= np.linalg.norm(out, axis=1, keepdims=True)          # BGE-M3 normalises dense_vecs
        return {"dense_vecs": out if return_dense else None,
                "lexical_weights": [{}] * len(sentences) if return_sparse else None,
                "colbert_vecs": [out] if return_colbert_vecs else None}


def _settings(config=S2, **relation):
    return load_settings(overlays=[config], overrides={
        "llm": {"provider": "fake", "use_cache": False},
        "relation": {"semantic_cache_path": None, "semantic_model_revision": "test", **relation}})


def _graph(text, monkeypatch, model=None, **relation):
    s = _settings(**relation)
    emb = SemanticEmbedder(s, model=model or StubM3())
    monkeypatch.setattr(semantic, "get_embedder", lambda settings: emb)
    pair = DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text, reference_text=None)
    ledger = CallLedger()
    doc = build_document_graph(pair, s, CachedLLM(FakeLLM(), cache=None, ledger=ledger))
    return doc, ledger, emb


def test_s2_configuration_differs_from_s1_only_in_the_model():
    s2 = load_settings(overlays=[S2], overrides={"llm": {"provider": "fake"}})
    s1 = load_settings(overlays=[S1], overrides={"llm": {"provider": "fake"}})
    rel = s2.relation
    assert rel.method == "semantic_bge_m3" and rel.model_name == "BAAI/bge-m3" and rel.embedding_dim == 1024
    assert rel.semantic_threshold == 0.60 and rel.normalize_embeddings
    assert rel.semantic_max_seq_length is None  # the verified native limit (8192)
    assert rel.semantic_precision == "float32" and rel.batch_size == 32
    assert "S2_sequential_bge_m3_cosine" in s2.llm.cache_path
    assert "S2_sequential_bge_m3_cosine" in rel.semantic_cache_path
    assert rel.semantic_cache_path != s1.relation.semantic_cache_path
    a, b = s1.model_dump(), s2.model_dump()
    for k in ("translation", "memory", "segmentation", "terminology", "graph"):
        assert a[k] == b[k], k
    la, lb = dict(a["llm"]), dict(b["llm"])
    la.pop("cache_path"), lb.pop("cache_path")
    assert la == lb                                              # same Gemma settings
    changed = {k for k in a["relation"] if a["relation"][k] != b["relation"][k]}
    assert changed == {"method", "model_name", "embedding_dim", "semantic_model_revision", "semantic_cache_path"}


def test_graph_dense_only_edges_and_stats(monkeypatch):
    doc, ledger, emb = _graph(TEXT, monkeypatch)
    g, st = doc.graph, doc.stats
    ordered = sorted(g.segments, key=lambda s: s.order)
    ids = [s.seg_id for s in ordered]
    n = len(ids)
    assert n == 4                                                # one block = one segment = one node
    assert st["edge_inferrer"] == "semantic_bge_m3"
    assert st["inferrer_llm_calls"] == 0 and ledger.n_calls == 0
    # dense only, native max length, configured batch size, one call for the document
    assert emb.model.calls == [{"batch_size": 32, "max_length": 8192, "return_dense": True,
                                "return_sparse": False, "return_colbert_vecs": False}]
    assert emb.model.encoded == [s.text for s in ordered]       # original text, no prefix
    assert st["inferrer_embedding_library"] == "FlagEmbedding.BGEM3FlagModel"
    assert st["inferrer_embedding_representation"] == "dense"
    assert st["inferrer_representations_returned"] == ["dense_vecs"]
    assert st["inferrer_return_sparse"] is False and st["inferrer_return_colbert_vecs"] is False
    assert st["inferrer_embedding_matrix_shape"] == [n, DIM] and st["inferrer_embedding_dim"] == DIM
    assert abs(st["inferrer_embedding_norm_min"] - 1) < 1e-6 and abs(st["inferrer_embedding_norm_max"] - 1) < 1e-6
    assert st["inferrer_max_seq_length"] == st["inferrer_native_max_length"] == 8192
    assert st["inferrer_pooling_pipeline"] == "XLMRobertaModel -> CLS pooling (dense_vecs) -> L2 normalize"
    m = np.array(st["inferrer_similarity_matrix"])
    assert m.shape == (n, n) and np.allclose(m, m.T) and np.allclose(np.diag(m), 1, atol=1e-6)
    for e in g.edges:
        i, j = ids.index(e.src), ids.index(e.dst)
        assert i < j and set(e.relations) <= {"sequential", "semantic"}
        assert ("semantic" in e.relations) == (m[i, j] > 0.60)
        assert e.origin == ("structural" if j == i + 1 else "embedding")
    assert all((ids[k], ids[k + 1]) in {(e.src, e.dst) for e in g.edges} for k in range(n - 1))
    assert g.parents(ids[3]) == [ids[0], ids[2]]                # document order, each once


def test_native_max_length_and_truncation(monkeypatch):
    # native limit = min(tokenizer model_max_length, positions - padding_idx - 1)
    doc, _, emb = _graph(TEXT, monkeypatch, model=StubM3(tokenizer_max=8192, max_position_embeddings=8))
    st = doc.stats
    assert st["inferrer_native_max_length"] == 6 and st["inferrer_max_seq_length"] == 6
    assert emb.model.calls[0]["max_length"] == 6
    assert st["inferrer_block_token_counts"] == [6, 5, 4, 7]
    assert st["inferrer_n_truncated_blocks"] == 1 and st["inferrer_truncated_seg_ids"] == ["d-s0003"]
    assert len(doc.graph.segments) == 4                         # truncation never splits a block
    # an explicit limit is used if within the native one, refused above it
    doc, _, emb = _graph(TEXT, monkeypatch, semantic_max_seq_length=512)
    assert doc.stats["inferrer_max_seq_length"] == 512 and emb.model.calls[0]["max_length"] == 512
    with pytest.raises(ValueError, match="native limit"):
        SemanticEmbedder(_settings(semantic_max_seq_length=9000), model=StubM3())


def test_non_dense_output_is_refused():
    class Leaky(StubM3):
        def encode(self, sentences, **kw):
            out = super().encode(sentences, **kw)
            out["lexical_weights"] = [{}] * len(sentences)
            return out

    with pytest.raises(RuntimeError, match="dense_vecs only"):
        SemanticEmbedder(_settings(), model=Leaky()).embed(["a b c"])


def test_cache_keys_separate_from_labse_and_fully_cached_documents(tmp_path):
    s = _settings(semantic_cache_path=str(tmp_path / "emb.sqlite"))
    texts = TEXT.split("\n\n")
    a = SemanticEmbedder(s, model=StubM3())
    va, ia = a.embed(texts)
    assert ia["n_encoded"] == 4 and a.returned_representations == ["dense_vecs"]
    b = SemanticEmbedder(s, model=StubM3())                     # resume: disk cache, no encoding
    vb, ib = b.embed(texts)
    assert ib["n_encoded"] == 0 and b.model.calls == [] and np.array_equal(va, vb)
    assert b.returned_representations == []                      # nothing encoded for this document
    k = a.key(texts[0])
    cfg = a.config()
    assert cfg["representation"] == "dense" and cfg["library"] == "FlagEmbedding.BGEM3FlagModel"
    assert cfg["max_seq_length"] == 8192 and cfg["model"] == "BAAI/bge-m3"
    assert k != SemanticEmbedder(_settings(semantic_model_revision="other"), model=StubM3()).key(texts[0])
    assert k != SemanticEmbedder(_settings(semantic_max_seq_length=512), model=StubM3()).key(texts[0])


def test_labse_keys_and_stats_unchanged_by_the_bge_m3_backend():
    from tests.test_semantic_s1 import StubModel
    e = SemanticEmbedder(_settings(config=S1), model=StubModel())
    assert e.backend == "sentence_transformers" and e.extra_stats() == {}
    cfg = {"model": "sentence-transformers/LaBSE", "revision": "test", "dim": 768, "max_seq_length": 6,
           "normalize": True, "precision": "float32", "pooling": "StubModel"}
    assert e.config() == cfg                                     # the S1 key definition
    text = "ප්‍රාදේශීය ලේකම්"
    want = hashlib.sha256(json.dumps({**cfg, "text": text}, sort_keys=True,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()
    assert e.key(text) == want
    assert e.key(text) != SemanticEmbedder(_settings(), model=StubM3()).key(text)  # no LaBSE reuse
