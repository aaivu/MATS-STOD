"""Experiment L3: sequential + character 4-gram TF-IDF (char_wb (4,4), threshold 0.15)."""

import unicodedata

import numpy as np

from mats_stod.config import load_settings
from mats_stod.io.parallel import DocPair
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger
from mats_stod.pipelines.graph_pipeline import build_document_graph
from mats_stod.relation.lexical import METHODS, make_vectorizer, tfidf_similarity

L3 = "configs/experiments/L3_sequential_char_4gram_tfidf.yaml"


def _settings():
    return load_settings(overlays=[L3], overrides={"llm": {"provider": "fake", "use_cache": False}})


def _graph(text: str):
    pair = DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text,
                   reference_text=None)
    ledger = CallLedger()
    doc = build_document_graph(pair, _settings(), CachedLLM(FakeLLM(), cache=None, ledger=ledger))
    return doc, ledger


def test_l3_configuration_is_the_p0_char_4gram_method():
    s = _settings()
    rel = s.relation
    assert rel.method == "lexical_tfidf"
    assert (rel.lexical_analyzer, tuple(rel.lexical_ngram_range)) == ("char_wb", (4, 4))
    assert rel.lexical_threshold == 0.15
    p0 = METHODS["L3_char_4_4"]
    assert (p0["analyzer"], p0["ngram_range"]) == (rel.lexical_analyzer, tuple(rel.lexical_ngram_range))
    assert s.memory.prompt_version == "memory/v2_si_ta"
    assert "L3_sequential_char_4gram_tfidf" in s.llm.cache_path  # own cache, no reuse from L0-L2


def test_4grams_slide_over_the_whole_padded_word_by_code_point():
    word = "ලේකම්"  # 5 code points: ල ේ ක ම ්
    vocab = set(make_vectorizer("char_wb", (4, 4)).fit([word]).vocabulary_)
    padded = f" {word} "  # char_wb pads each word with one space on both sides
    assert vocab == {padded[i:i + 4] for i in range(len(padded) - 3)}
    assert len(vocab) == len(word) - 1  # 7 padded code points -> 4 four-grams


def test_nfc_applies_to_features_only():
    composed = "කොටස"  # ො U+0DDC
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    sims = tfidf_similarity([composed, decomposed], "char_wb", (4, 4)).matrix
    assert abs(sims[0, 1] - 1.0) < 1e-9


def test_l3_graph_threshold_parents_and_p0_scores():
    # Inflected forms share 4-grams: S1 and S4 relate through ලේකම් / ලේකම්වරයා.
    text = ("ප්‍රාදේශීය ලේකම් කාර්යාලය.\n\nඅද දින රැස්වීම.\n\nගාස්තු ගෙවන්න.\n\n"
            "ප්‍රාදේශීය ලේකම්වරයාගේ කාර්යාලයට.")
    doc, ledger = _graph(text)
    g = doc.graph
    m = np.array(doc.stats["inferrer_similarity_matrix"])
    ref = tfidf_similarity([s.text for s in g.segments], "char_wb", (4, 4)).matrix
    assert np.allclose(m, ref, atol=1e-6)  # same scores as P0 (L3_char_4_4)
    assert doc.stats["inferrer_lexical_threshold"] == 0.15
    assert doc.stats["inferrer_lexical_ngram_range"] == [4, 4]
    assert ledger.n_calls == 0 and doc.stats["inferrer_llm_calls"] == 0
    for e in g.edges:
        i, j = int(e.src[-4:]), int(e.dst[-4:])
        assert i < j
        if j - i >= 2:
            assert e.relations["lexical"] > 0.15
        assert ("lexical" in e.relations) == (m[i, j] > 0.15)
        assert abs(e.scores["lexical"] - m[i, j]) < 1e-6  # every edge stores its score
    assert ("d-s0000", "d-s0003") in {(e.src, e.dst) for e in g.edges}
    # parents in document order, each once (scores never reorder or rank them)
    assert g.parents("d-s0003") == ["d-s0000", "d-s0002"]


def test_threshold_is_strict_for_l3():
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
