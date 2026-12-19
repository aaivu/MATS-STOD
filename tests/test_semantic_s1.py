"""Experiment S1: sequential + LaBSE cosine (semantic_labse, threshold 0.60).

The bi-encoder is replaced by a small deterministic stand-in (no download, no GPU),
so these tests check the pipeline around the model: one embedding per block from
the original text, cosine = dot product of L2-normalised rows, strict threshold,
edge metadata, truncation counts and the embedding cache.
"""

import unicodedata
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
    SemanticEmbedder,
    nonsequential_pair_scores,
    semantic_edges,
    similarity_summary,
)

S1 = "configs/experiments/S1_sequential_labse_cosine.yaml"
# S1 and S4 share words; S2/S3 do not (the stand-in embeds character trigrams).
TEXT = ("ප්‍රාදේශීය ලේකම් කාර්යාලය, කොළඹ.\n\nඅද දින රැස්වීම.\n\nගාස්තු ගෙවන්න.\n\n"
        "ප්‍රාදේශීය ලේකම් කාර්යාලය, කොළඹ 07.")


class StubTokenizer:
    def __call__(self, text, add_special_tokens=True, truncation=False, verbose=False):
        return {"input_ids": list(range(len(text.split()) + (2 if add_special_tokens else 0)))}


class StubModel:
    """768-d hashed character-trigram vectors; records every encoded text."""

    device = "cpu"

    def __init__(self, max_seq_length=6):
        self.max_seq_length = max_seq_length
        self.tokenizer = StubTokenizer()
        self.encoded: list[str] = []
        self.calls = 0

    def get_sentence_embedding_dimension(self):
        return 768

    def encode(self, texts, batch_size, normalize_embeddings, convert_to_numpy, show_progress_bar):
        self.calls += 1
        self.encoded += list(texts)
        out = np.zeros((len(texts), 768), dtype=np.float32)
        for r, t in enumerate(texts):
            for i in range(max(len(t) - 2, 1)):
                out[r, zlib.crc32(t[i:i + 3].encode("utf-8")) % 768] += 1.0
        if normalize_embeddings:
            out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out


def _settings(**relation):
    return load_settings(overlays=[S1], overrides={
        "llm": {"provider": "fake", "use_cache": False},
        "relation": {"semantic_cache_path": None, "semantic_model_revision": "test", **relation}})


def _graph(text, monkeypatch, model=None):
    s = _settings()
    emb = SemanticEmbedder(s, model=model or StubModel())
    monkeypatch.setattr(semantic, "get_embedder", lambda settings: emb)
    pair = DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text, reference_text=None)
    ledger = CallLedger()
    doc = build_document_graph(pair, s, CachedLLM(FakeLLM(), cache=None, ledger=ledger))
    return doc, ledger, emb


def test_s1_configuration():
    s = load_settings(overlays=[S1], overrides={"llm": {"provider": "fake"}})
    rel = s.relation
    assert rel.method == "semantic_labse"
    assert rel.model_name == "sentence-transformers/LaBSE" and rel.embedding_dim == 768
    assert rel.semantic_threshold == 0.60 and rel.normalize_embeddings
    assert rel.semantic_max_seq_length is None  # the model's own effective input limit
    assert rel.semantic_precision == "float32"
    assert s.translation.condition == "connected_blocks"
    assert s.translation.prompt_version == "translate/v1"
    assert s.memory.prompt_version == "memory/v2_si_ta"
    assert "S1_sequential_labse_cosine" in s.llm.cache_path  # own LLM cache
    assert "S1_sequential_labse_cosine" in rel.semantic_cache_path  # own embedding cache


def test_graph_edges_scores_parents_and_stats(monkeypatch):
    doc, ledger, emb = _graph(TEXT, monkeypatch)
    g, st = doc.graph, doc.stats
    ids = [s.seg_id for s in sorted(g.segments, key=lambda s: s.order)]
    n = len(ids)
    assert n == 4 and len(TEXT.split("\n\n")) == n            # one block = one segment = one node
    assert st["inferrer_llm_calls"] == 0 and ledger.n_calls == 0
    assert st["inferrer_embedding_matrix_shape"] == [n, 768] and st["inferrer_n_embeddings"] == n
    assert abs(st["inferrer_embedding_norm_min"] - 1) < 1e-6 and abs(st["inferrer_embedding_norm_max"] - 1) < 1e-6
    # each block encoded once, from its original text, in one batch
    assert emb.model.encoded == [s.text for s in sorted(g.segments, key=lambda s: s.order)]
    assert emb.model.calls == 1 and st["inferrer_n_embedding_batches"] == 1
    m = np.array(st["inferrer_similarity_matrix"])
    v = emb.model.encode([s.text for s in sorted(g.segments, key=lambda s: s.order)], 32, True, True, False)
    assert np.allclose(m, v.astype(np.float64) @ v.T.astype(np.float64), atol=1e-6)  # cosine = dot
    assert st["inferrer_semantic_threshold"] == 0.60
    for e in g.edges:
        i, j = ids.index(e.src), ids.index(e.dst)
        assert i < j
        assert set(e.relations) <= {"sequential", "semantic"}
        if j - i >= 2:
            assert e.relations["semantic"] > 0.60
        assert ("semantic" in e.relations) == (m[i, j] > 0.60)
        assert abs(e.scores["semantic"] - m[i, j]) < 1e-6      # every edge stores its score
    assert all((ids[k], ids[k + 1]) in {(e.src, e.dst) for e in g.edges} for k in range(n - 1))
    assert (ids[0], ids[3]) in {(e.src, e.dst) for e in g.edges}
    assert g.parents(ids[3]) == [ids[0], ids[2]]               # document order, each once
    summ = st["inferrer_nonseq_similarity"]
    assert summ["n_pairs"] == st["inferrer_n_eligible_nonsequential_pairs"] == 3


def test_embedding_input_is_the_original_text_not_normalised(monkeypatch):
    text = unicodedata.normalize("NFD", "කොටස අංක එක.") + "\n\nදෙවන කොටස."
    doc, _, emb = _graph(text, monkeypatch)
    assert emb.model.encoded[0] == text.split("\n\n")[0]       # NFD kept: no preprocessing
    assert emb.model.encoded[0] != unicodedata.normalize("NFC", emb.model.encoded[0])


def test_truncation_counts_use_the_effective_max_seq_length(monkeypatch):
    doc, _, emb = _graph(TEXT, monkeypatch, model=StubModel(max_seq_length=6))
    st = doc.stats
    assert st["inferrer_block_token_counts"] == [6, 5, 4, 7]  # stand-in: words + 2 special tokens
    assert st["inferrer_max_seq_length"] == 6 and st["inferrer_max_block_tokens"] == 7
    assert st["inferrer_n_truncated_blocks"] == st["inferrer_n_blocks_over_max_seq_length"] == 1
    assert st["inferrer_truncated_seg_ids"] == ["d-s0003"] and st["inferrer_pct_truncated_blocks"] == 25.0
    doc, _, _ = _graph(TEXT, monkeypatch, model=StubModel(max_seq_length=4))
    assert doc.stats["inferrer_n_truncated_blocks"] == 3       # 6, 5, 7 > 4
    # truncation never splits a block: still one node per block
    assert len(doc.graph.segments) == 4


def test_threshold_is_strict():
    class Seg:
        def __init__(self, i):
            self.seg_id, self.order = f"d-s{i:04d}", i

    segs = [Seg(i) for i in range(3)]
    sims = np.array([[1.0, 0.1, 0.60], [0.1, 1.0, 0.1], [0.60, 0.1, 1.0]])
    assert ("d-s0000", "d-s0002") not in {(e.src, e.dst) for e in semantic_edges(segs, sims, 0.60)}
    sims[0, 2] = sims[2, 0] = 0.600001
    edges = semantic_edges(segs, sims, 0.60)
    assert ("d-s0000", "d-s0002") in {(e.src, e.dst) for e in edges}
    # a consecutive pair above the threshold: one edge with both labels
    sims[0, 1] = sims[1, 0] = 0.9
    e01 = [e for e in semantic_edges(segs, sims, 0.60) if (e.src, e.dst) == ("d-s0000", "d-s0001")]
    assert len(e01) == 1 and e01[0].relations == {"sequential": 1.0, "semantic": 0.9}


def test_similarity_summary_matches_numpy():
    sims = np.array([[1, .2, .7, .1], [.2, 1, .3, .65], [.7, .3, 1, .4], [.1, .65, .4, 1]])
    scores = nonsequential_pair_scores(sims)
    assert sorted(scores) == sorted([.7, .1, .65])
    s = similarity_summary(scores, 0.60)
    assert s["n_pairs"] == 3 and s["n_above_threshold"] == 2
    assert s["mean"] == pytest.approx(np.mean(scores)) and s["median"] == pytest.approx(np.median(scores))
    assert s["p90"] == pytest.approx(np.percentile(scores, 90))
    assert similarity_summary([], 0.60)["n_pairs"] == 0


def test_embedding_cache_reuse_and_key(tmp_path):
    s = _settings(semantic_cache_path=str(tmp_path / "emb.sqlite"))
    texts = TEXT.split("\n\n") + [TEXT.split("\n\n")[0]]       # a repeated block
    a = SemanticEmbedder(s, model=StubModel())
    va, ia = a.embed(texts)
    assert ia["n_encoded"] == 4 and ia["n_cache_hits"] == 1    # each distinct text encoded once
    b = SemanticEmbedder(s, model=StubModel())                 # new process: disk cache
    vb, ib = b.embed(texts)
    assert ib["n_encoded"] == 0 and b.model.calls == 0 and np.array_equal(va, vb)
    k = a.key(texts[0])
    assert k != SemanticEmbedder(_settings(semantic_model_revision="other"), model=StubModel()).key(texts[0])
    assert k != SemanticEmbedder(s, model=StubModel(max_seq_length=128)).key(texts[0])
    assert k != a.key(texts[0] + " ")
