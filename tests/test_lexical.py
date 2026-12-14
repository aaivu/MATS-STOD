"""Experiment L1 (and L2-L4): sequential + TF-IDF lexical DAG, P0 implementation."""

import numpy as np

from mats_stod.config import load_settings
from mats_stod.io.parallel import DocPair
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger
from mats_stod.pipelines.graph_pipeline import build_document_graph
from mats_stod.relation.lexical import (
    METHODS,
    lexical_edges,
    tfidf_similarity,
    word_tokens,
)
from mats_stod.schemas import Segment

L1 = "configs/experiments/L1_sequential_word_tfidf.yaml"


def _graph(text: str, **relation):
    overrides = {"llm": {"provider": "fake", "use_cache": False}}
    if relation:
        overrides["relation"] = relation
    settings = load_settings(overlays=[L1], overrides=overrides)
    pair = DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text,
                   reference_text=None)
    ledger = CallLedger()
    doc = build_document_graph(pair, settings, CachedLLM(FakeLLM(), cache=None, ledger=ledger))
    return doc, ledger


def test_word_tokens_keep_vowel_signs_zwj_and_reference_ids():
    # ප්‍රාදේශීය contains virama + ZWJ + vowel signs; it must stay one token.
    assert word_tokens("ප්‍රාදේශීය ලේකම්, ADM/TRGEN/03/05 2015.10.02") == [
        "ප්‍රාදේශීය", "ලේකම්", "ADM/TRGEN/03/05", "2015.10.02"]
    assert word_tokens("பிரதேச செயலாளர்.") == ["பிரதேச", "செயலாளர்"]
    assert word_tokens(" , . ") == []


def test_similarity_empty_vocabulary_and_zero_vectors():
    r = tfidf_similarity([",", "."], "word", (1, 1))
    assert r.vocabulary_size == 0 and r.matrix.shape == (2, 2) and not r.matrix.any()
    r = tfidf_similarity(["ලේකම්", ",", "ලේකම්"], "word", (1, 1))
    assert r.matrix[1].sum() == 0.0 and abs(r.matrix[0, 2] - 1.0) < 1e-9
    assert tfidf_similarity([], "word", (1, 1)).matrix.shape == (0, 0)


def _segments(n):
    return [Segment(seg_id=f"d-s{i:04d}", doc_id="d", order=i, text=f"t{i}", char_start=i,
                    char_end=i + 1, block_ids=[f"d-b{i:04d}"]) for i in range(n)]


def test_threshold_is_strict_and_labels_share_one_edge():
    sims = np.array([[1, 0.25, 0.10, 0.18],
                     [0.25, 1, 0.05, 0.0],
                     [0.10, 0.05, 1, 0.32],
                     [0.18, 0.0, 0.32, 1]])
    edges = {(e.src[-1], e.dst[-1]): e for e in lexical_edges(_segments(4), sims, 0.10)}
    assert set(edges) == {("0", "1"), ("1", "2"), ("2", "3"), ("0", "3")}  # 0->2 (= 0.10) excluded
    assert edges[("0", "1")].relations == {"sequential": 1.0, "lexical": 0.25}
    assert edges[("1", "2")].relations == {"sequential": 1.0}
    assert edges[("1", "2")].scores == {"sequential": 1.0, "lexical": 0.05}
    assert edges[("0", "3")].relations == {"lexical": 0.18}
    assert edges[("0", "3")].origin == "lexical"


def test_l1_graph_direct_parents_only_and_no_llm_call():
    # S1 and S4 share words; S2, S3 do not: edges S1->S2->S3->S4 plus S1->S4.
    text = ("ප්‍රාදේශීය ලේකම් කාර්යාලය කෝප්පායි.\n\nඅද දින රැස්වීම.\n\n"
            "ගාස්තු ගෙවන්න.\n\nප්‍රාදේශීය ලේකම් කාර්යාලය පේදුරුතුඩුව.")
    doc, ledger = _graph(text)
    g = doc.graph
    assert len(g.segments) == 4 and all(len(s.block_ids) == 1 for s in g.segments)
    assert g.parents("d-s0003") == ["d-s0000", "d-s0002"]  # not d-s0001 (indirect ancestor)
    assert g.parents("d-s0000") == []
    assert all(e.relations.get("sequential") == 1.0 for e in g.edges
               if int(e.dst[-4:]) - int(e.src[-4:]) == 1)
    assert doc.stats["inferrer_llm_calls"] == 0 and ledger.n_calls == 0
    assert doc.stats["inferrer_lexical_threshold"] == 0.10
    m = np.array(doc.stats["inferrer_similarity_matrix"])
    ref = tfidf_similarity([s.text for s in g.segments], METHODS["L1_word_1_1"]["analyzer"],
                           METHODS["L1_word_1_1"]["ngram_range"]).matrix
    assert np.allclose(m, ref, atol=1e-6)  # same scores as the P0 implementation


def test_single_and_empty_documents():
    doc, _ = _graph("එක් කොටසක් පමණි.")
    assert doc.graph.edges == [] and doc.stats["inferrer_n_eligible_nonsequential_pairs"] == 0
    doc, _ = _graph("   \n\n  ")
    assert doc.graph.segments == [] and doc.graph.edges == []


def test_char_representations_configure_without_code_changes():
    for analyzer, ngram in (("char_wb", [3, 3]), ("char_wb", [4, 4]), ("char_wb", [3, 5])):
        doc, _ = _graph("ලේකම් කාර්යාලය.\n\nරැස්වීම.\n\nලේකම් කාර්යාලය.", lexical_analyzer=analyzer,
                        lexical_ngram_range=ngram, lexical_threshold=0.15)
        assert doc.stats["inferrer_lexical_analyzer"] == analyzer
        assert ("d-s0000", "d-s0002") in {(e.src, e.dst) for e in doc.graph.edges}
