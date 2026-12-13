"""Experiment L0: sequential-only DAG (one block = one segment, Si -> Si+1 only)."""

from mats_stod.config import load_settings
from mats_stod.io.parallel import DocPair
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger
from mats_stod.pipelines.graph_pipeline import build_document_graph

L0 = "configs/experiments/L0_sequential_only.yaml"


def _graph(text: str):
    settings = load_settings(overlays=[L0], overrides={"llm": {"provider": "fake", "use_cache": False}})
    pair = DocPair(doc_id="d", source_lang="si", target_lang="ta", source_text=text,
                   reference_text=None)
    llm = CachedLLM(FakeLLM(), cache=None, ledger=CallLedger())
    return build_document_graph(pair, settings, llm)


def test_one_block_one_segment_and_n_minus_one_sequential_edges():
    text = "පළමු කොටස.\n\nදෙවන කොටස.\nඑම කොටසේම පේළියක්.\n\nතෙවන කොටස."
    doc = _graph(text)
    g = doc.graph
    assert [s.text for s in g.segments] == [
        "පළමු කොටස.", "දෙවන කොටස.\nඑම කොටසේම පේළියක්.", "තෙවන කොටස."]
    assert [len(s.block_ids) for s in g.segments] == [1, 1, 1]
    assert [(e.src, e.dst) for e in g.edges] == [("d-s0000", "d-s0001"), ("d-s0001", "d-s0002")]
    assert all(e.relations == {"sequential": 1.0} for e in g.edges)
    assert g.parents("d-s0000") == []
    assert g.parents("d-s0002") == ["d-s0001"]
    assert doc.stats["inferrer_llm_calls"] == 0
    assert set(doc.stats["timing"]) == {"block_identification_s", "graph_construction_s"}


def test_single_segment_and_empty_documents():
    assert _graph("එක් කොටසක් පමණි.").graph.edges == []
    empty = _graph("   \n\n  ")
    assert empty.graph.segments == [] and empty.graph.edges == []