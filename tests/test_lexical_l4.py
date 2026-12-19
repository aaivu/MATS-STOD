"""Experiment L4: sequential + character (3-5)-gram TF-IDF (char_wb (3,5), threshold 0.15)."""

import unicodedata

import numpy as np

from mats_stod.config import load_settings
from mats_stod.io.parallel import DocPair
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger
from mats_stod.pipelines.graph_pipeline import build_document_graph
from mats_stod.relation.lexical import (
    METHODS,
    make_vectorizer,
    tfidf_feature_stats,
    tfidf_similarity,
)

L4 = "configs/experiments/L4_sequential_char_3_5gram_tfidf.yaml"
TEXT = ("ප්‍රාදේශීය ලේකම් කාර්යාලය.\n\nඅද දින රැස්වීම.\n\nගාස්තු ගෙවන්න.\n\n"
        "ප්‍රාදේශීය ලේකම්වරයාගේ කාර්යාලයට.")


def _settings():
    return load_settings(overlays=[L4], overrides={"llm": {"provider": "fake", "use_cache": False}})


def _graph(text: str):
    pair = DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text,
                   reference_text=None)
    ledger = CallLedger()
    doc = build_document_graph(pair, _settings(), CachedLLM(FakeLLM(), cache=None, ledger=ledger))
    return doc, ledger


def test_l4_configuration_is_the_p0_char_3_5_method():
    s = _settings()
    rel = s.relation
    assert rel.method == "lexical_tfidf"
    assert (rel.lexical_analyzer, tuple(rel.lexical_ngram_range)) == ("char_wb", (3, 5))
    assert rel.lexical_threshold == 0.15
    p0 = METHODS["L4_char_3_5"]
    assert (p0["analyzer"], p0["ngram_range"]) == (rel.lexical_analyzer, tuple(rel.lexical_ngram_range))
    assert s.memory.prompt_version == "memory/v2_si_ta"
    assert "L4_sequential_char_3_5gram_tfidf" in s.llm.cache_path  # own cache, no reuse from L0-L3


def test_one_vectorizer_one_combined_feature_space():
    texts = TEXT.split("\n\n")
    v = make_vectorizer("char_wb", (3, 5))
    assert v.ngram_range == (3, 5) and v.analyzer == "char_wb"
    combined = set(v.fit(texts).vocabulary_)
    single = {k: set(make_vectorizer("char_wb", (k, k)).fit(texts).vocabulary_) for k in (3, 4, 5)}
    assert combined == single[3] | single[4] | single[5]  # all three lengths, one vocabulary
    assert {len(f) for f in combined} == {3, 4, 5}
    # One combined space is not the average of three per-length similarity matrices.
    sim = tfidf_similarity(texts, "char_wb", (3, 5)).matrix
    avg = np.mean([tfidf_similarity(texts, "char_wb", (k, k)).matrix for k in (3, 4, 5)], axis=0)
    assert not np.allclose(sim, avg, atol=1e-6)


def test_3_to_5_grams_slide_over_the_padded_word_by_code_point():
    word = "ලේකම්"  # 5 code points: ල ේ ක ම ්
    vocab = set(make_vectorizer("char_wb", (3, 5)).fit([word]).vocabulary_)
    padded = f" {word} "  # char_wb pads each word with one space on both sides (7 code points)
    assert vocab == {padded[i:i + k] for k in (3, 4, 5) for i in range(len(padded) - k + 1)}
    assert len(vocab) == 5 + 4 + 3


def test_nfc_applies_to_features_only():
    composed = "කොටස"  # ො U+0DDC
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    sims = tfidf_similarity([composed, decomposed], "char_wb", (3, 5)).matrix
    assert abs(sims[0, 1] - 1.0) < 1e-9


def test_tfidf_feature_statistics_from_the_sparse_matrix():
    texts = TEXT.split("\n\n")
    x = make_vectorizer("char_wb", (3, 5)).fit_transform(texts)
    r = tfidf_similarity(texts, "char_wb", (3, 5))
    assert (r.vocabulary_size, r.nnz) == (x.shape[1], x.nnz)
    st = tfidf_feature_stats(len(texts), r.vocabulary_size, r.nnz)
    assert st["tfidf_matrix_shape"] == [4, x.shape[1]] and st["tfidf_vector_dim"] == x.shape[1]
    assert abs(st["tfidf_sparsity"] - (1 - x.nnz / (4 * x.shape[1]))) < 1e-6
    # empty matrices: no vocabulary, or no rows
    empty = tfidf_similarity([" ", ""], "char_wb", (3, 5))  # no 3-gram at all
    assert (empty.vocabulary_size, empty.nnz) == (0, 0)
    assert tfidf_feature_stats(2, 0, 0) == {"tfidf_matrix_shape": [2, 0], "tfidf_vector_dim": 0,
                                            "tfidf_nnz": 0, "tfidf_sparsity": None}
    assert tfidf_feature_stats(0, 0, 0)["tfidf_sparsity"] is None


def test_l4_graph_threshold_parents_p0_scores_and_feature_stats():
    doc, ledger = _graph(TEXT)
    g = doc.graph
    m = np.array(doc.stats["inferrer_similarity_matrix"])
    texts = [s.text for s in g.segments]
    ref = tfidf_similarity(texts, "char_wb", (3, 5))
    assert np.allclose(m, ref.matrix, atol=1e-6)  # same scores as P0 (L4_char_3_5)
    assert doc.stats["inferrer_lexical_threshold"] == 0.15
    assert doc.stats["inferrer_lexical_ngram_range"] == [3, 5]
    assert ledger.n_calls == 0 and doc.stats["inferrer_llm_calls"] == 0
    assert doc.stats["inferrer_tfidf_matrix_shape"] == [4, ref.vocabulary_size]
    assert doc.stats["inferrer_tfidf_nnz"] == ref.nnz
    for e in g.edges:
        i, j = int(e.src[-4:]), int(e.dst[-4:])
        assert i < j
        if j - i >= 2:
            assert e.relations["lexical"] > 0.15
        assert ("lexical" in e.relations) == (m[i, j] > 0.15)
        assert abs(e.scores["lexical"] - m[i, j]) < 1e-6  # every edge stores its score
    assert ("d-s0000", "d-s0003") in {(e.src, e.dst) for e in g.edges}
    # parents in document order, each once (scores never reorder or rank them)
    assert g.parents("d-s0003")[0] == "d-s0000" and g.parents("d-s0003")[-1] == "d-s0002"


def test_threshold_is_strict_for_l4():
    from mats_stod.relation.lexical import lexical_edges

    class Seg:
        def __init__(self, i):
            self.seg_id = f"d-s{i:04d}"
            self.order = i

    segs = [Seg(i) for i in range(3)]
    sims = np.array([[1.0, 0.0, 0.15], [0.0, 1.0, 0.0], [0.15, 0.0, 1.0]])
    assert ("d-s0000", "d-s0002") not in {(e.src, e.dst) for e in lexical_edges(segs, sims, 0.15)}
    sims[0, 2] = sims[2, 0] = 0.150001
    assert ("d-s0000", "d-s0002") in {(e.src, e.dst) for e in lexical_edges(segs, sims, 0.15)}
