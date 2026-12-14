"""Experiment L2: sequential + character trigram TF-IDF (char_wb (3,3), threshold 0.20)."""

import unicodedata

import numpy as np

from mats_stod.config import load_settings
from mats_stod.io.parallel import DocPair
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger
from mats_stod.pipelines.graph_pipeline import build_document_graph
from mats_stod.relation.lexical import METHODS, make_vectorizer, tfidf_similarity

L2 = "configs/experiments/L2_sequential_char_trigram_tfidf.yaml"


def _settings():
    return load_settings(overlays=[L2], overrides={"llm": {"provider": "fake", "use_cache": False}})


def _graph(text: str):
    pair = DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text,
                   reference_text=None)
    ledger = CallLedger()
    doc = build_document_graph(pair, _settings(), CachedLLM(FakeLLM(), cache=None, ledger=ledger))
    return doc, ledger


def test_l2_configuration_is_the_p0_char_trigram_method():
    rel = _settings().relation
    assert rel.method == "lexical_tfidf"
    assert (rel.lexical_analyzer, tuple(rel.lexical_ngram_range)) == ("char_wb", (3, 3))
    assert rel.lexical_threshold == 0.20
    p0 = METHODS["L2_char_3_3"]
    assert (p0["analyzer"], p0["ngram_range"]) == (rel.lexical_analyzer, tuple(rel.lexical_ngram_range))


def test_trigrams_slide_over_the_whole_padded_word_by_code_point():
    word = "ලේකම්"  # 5 code points: ල ේ ක ම ්
    vocab = set(make_vectorizer("char_wb", (3, 3)).fit([word]).vocabulary_)
    padded = f" {word} "  # char_wb pads each word with one space on both sides
    assert vocab == {padded[i:i + 3] for i in range(len(padded) - 2)}
    assert len(vocab) == len(word)  # not just the first three characters


def test_nfc_applies_to_features_only():
    composed = "කොටස"  # ො U+0DDC
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed
    sims = tfidf_similarity([composed, decomposed], "char_wb", (3, 3)).matrix
    assert abs(sims[0, 1] - 1.0) < 1e-9


def test_l2_graph_threshold_parents_and_p0_scores():
    # Inflected forms share trigrams: S1 and S4 relate through ලේකම් / ලේකම්වරයා.
    text = ("ප්‍රාදේශීය ලේකම් කාර්යාලය.\n\nඅද දින රැස්වීම.\n\nගාස්තු ගෙවන්න.\n\n"
            "ප්‍රාදේශීය ලේකම්වරයාගේ කාර්යාලයට.")
    doc, ledger = _graph(text)
    g = doc.graph
    m = np.array(doc.stats["inferrer_similarity_matrix"])
    ref = tfidf_similarity([s.text for s in g.segments], "char_wb", (3, 3)).matrix
    assert np.allclose(m, ref, atol=1e-6)  # same scores as P0 (L2_char_3_3)
    assert doc.stats["inferrer_lexical_threshold"] == 0.20
    assert ledger.n_calls == 0 and doc.stats["inferrer_llm_calls"] == 0
    for e in g.edges:
        i, j = int(e.src[-4:]), int(e.dst[-4:])
        assert i < j
        if j - i >= 2:
            assert e.relations["lexical"] > 0.20
        assert ("lexical" in e.relations) == (m[i, j] > 0.20)
    assert ("d-s0000", "d-s0003") in {(e.src, e.dst) for e in g.edges}
    # parents in document order, each once (scores never reorder or rank them)
    assert g.parents("d-s0003") == ["d-s0000", "d-s0002"]
