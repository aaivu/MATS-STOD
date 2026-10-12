"""Direct document translation bypasses agents and retains quality evaluation."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from mats_stod.cli import app
from mats_stod.io.parallel import load_parallel
from mats_stod.llm.base import LLMError
from mats_stod.llm.factory import build_llm
from mats_stod.llm.fake import EchoLLM, FakeLLM
from mats_stod.pipelines.dag_translate import translate_document
from mats_stod.translation.memory import RequestCapacityError


@pytest.mark.parametrize("source,target", [("si", "ta"), ("ta", "si")])
def test_direct_document_bypasses_graph_and_reference(settings, monkeypatch, source, target):
    settings.translation.condition = "single_llm_document"
    settings.terminology.enabled = False
    settings.langs.source, settings.langs.target = source, target
    # The LLM-only control must not read a glossary when terminology is disabled.
    settings.terminology.glossary_path = "missing-glossary.json"
    pair = load_parallel("data/samples", source, target, doc_ids=["circular_01"])[0]
    pair = replace(pair, reference_text="REFERENCE_MUST_NEVER_APPEAR_IN_THE_PROMPT")

    def forbidden(*args, **kwargs):
        raise AssertionError("direct translation must never build a graph")

    monkeypatch.setattr("mats_stod.pipelines.dag_translate.build_document_graph", forbidden)
    provider = EchoLLM()
    llm = build_llm(settings, provider=provider)
    result = translate_document(pair, settings, llm, None)

    assert result.strategy == "single_llm_document" and result.graph is None
    assert len(result.records) == len(result.segments) == provider.call_count == 1
    assert result.segments[0].text == pair.source_text
    assert result.segments[0].char_start == 0
    assert result.segments[0].char_end == len(pair.source_text)
    assert result.output_text == pair.source_text
    assert result.records[0].context_seg_ids == []
    assert result.records[0].metadata["terminology_entry_ids"] == []
    assert not result.memories and not result.terminology
    assert pair.reference_text not in provider.prompts()[0]
    assert "BEGIN CONTEXT" not in provider.prompts()[0]
    assert "BEGIN APPROVED TERMINOLOGY" not in provider.prompts()[0]
    assert llm.ledger.request_purposes == ["translation"]

    # Repeating the same document uses the existing model cache without an agent.
    repeated = translate_document(pair, settings, llm, None)
    assert repeated.output_text == result.output_text
    assert repeated.records[0].cached and provider.call_count == 1


def test_direct_document_rejects_invalid_json_and_discards_cache(settings):
    settings.translation.condition = "single_llm_document"
    settings.terminology.enabled = False
    pair = load_parallel("data/samples", "si", "ta", doc_ids=["notice_02"])[0]
    provider = FakeLLM(default="not a translation JSON object")
    llm = build_llm(settings, provider=provider)
    with pytest.raises(LLMError, match="failed JSON validation"):
        translate_document(pair, settings, llm, None)
    assert provider.call_count == 1 + settings.translation.retry_on_parse_failure
    assert llm.cache.count() == 0


def test_direct_document_rejects_oversized_input_before_calling(settings):
    settings.translation.condition = "single_llm_document"
    settings.terminology.enabled = False
    settings.translation.request_token_limit = 10
    pair = load_parallel("data/samples", "si", "ta", doc_ids=["notice_02"])[0]
    provider = EchoLLM()
    llm = build_llm(settings, provider=provider)
    with pytest.raises(RequestCapacityError, match="No source text was truncated or split"):
        translate_document(pair, settings, llm, None)
    assert provider.call_count == 0


@pytest.mark.parametrize("reason", ["MAX_TOKENS", "length"])
def test_direct_document_rejects_truncation_even_with_valid_json(settings, reason):
    settings.translation.condition = "single_llm_document"
    settings.terminology.enabled = False
    pair = load_parallel("data/samples", "si", "ta", doc_ids=["notice_02"])[0]

    class TruncatedLLM(FakeLLM):
        def complete(self, *args, **kwargs):
            response = super().complete(*args, **kwargs)
            response.raw["finish_reason"] = reason
            return response

    provider = TruncatedLLM(default='{"translation": "a partial document"}')
    llm = build_llm(settings, provider=provider)
    with pytest.raises(LLMError, match="output token limit"):
        translate_document(pair, settings, llm, None)
    assert provider.call_count == 1
    assert llm.cache.count() == 0


def test_direct_document_skips_blank_sources(settings):
    settings.translation.condition = "single_llm_document"
    settings.terminology.enabled = False
    pair = load_parallel("data/samples", "si", "ta", doc_ids=["notice_02"])[0]
    pair = replace(pair, source_text=" \n\n ")
    provider = EchoLLM()
    result = translate_document(pair, settings, build_llm(settings, provider=provider), None)
    assert result.output_text == "" and result.records == []
    assert provider.call_count == 0


@pytest.mark.parametrize("with_terminology", [False, True])
@pytest.mark.parametrize("command", ["translate", "compare"])
@pytest.mark.parametrize("source,target", [("si", "ta"), ("ta", "si")])
def test_direct_cli_writes_quality_scores_without_agent_artifacts(
    settings, tmp_path, command, source, target, with_terminology
):
    config = tmp_path / "config.yaml"
    config.write_text(settings.to_yaml(), encoding="utf-8")
    experiment = "single_llm_document_e1" if with_terminology else "single_llm_document"
    result = CliRunner().invoke(app, [
        command, "--config", str(config),
        "--experiment", f"configs/experiments/{experiment}.yaml",
        "--data", "data/samples", "--portion", "all", "--max-docs", "1",
        "--source", source, "--target", target, "--provider", "fake",
        "--run-id", "direct",
    ])
    assert result.exit_code == 0, result.output
    run = tmp_path / "runs" / "direct"
    if command == "compare":
        comparison = json.loads((run / "comparison.json").read_text())
        assert comparison["conditions"][0]["name"] == "single_llm_document"
        run = run / "conditions" / "single_llm_document"
    results = json.loads((run / "results.json").read_text())
    assert results["corpus"]["n_docs"] == 1
    assert results["corpus"]["chrf"] is not None
    assert results["corpus"]["bleu"] is not None
    assert results["evaluation_status"]["chrf"]["status"] == "completed"
    assert results["evaluation_status"]["bleu"]["status"] == "completed"
    assert results["calls"]["calls"] == 1
    assert set(results["calls"]["by_purpose"]) == {"translation"}
    assert not (run / "checkpoints.sqlite").exists()
    base = next((run / "documents").iterdir())
    assert (base / "translation.txt").exists()
    assert (base / "evaluation_input.json").exists()
    assert len(json.loads((base / "records.json").read_text())) == 1
    assert not any((base / name).exists() for name in (
        "graph.json", "graph.mmd", "graph.graphml", "memories.json",
        "memory_contexts.json",
    ))
    assert (base / "terminology.json").exists() == with_terminology
    assert (run / "glossary_snapshot.json").exists() == with_terminology
    if with_terminology and command == "translate":
        assert results["terminology_method"] == "python_scan"
        assert results["terminology_operational"]["matches"] > 0


@pytest.mark.parametrize("source,target,source_text,target_term", [
    ("si", "ta", "මුදල් අමාත්‍යාංශය", "நிதி அமைச்சு"),
    ("ta", "si", "நிதி அமைச்சு", "මුදල් අමාත්‍යාංශය"),
])
def test_whole_document_e1_only_adds_glossary_to_prompt(
    settings, monkeypatch, source, target, source_text, target_term
):
    settings.translation.condition = "single_llm_document"
    settings.langs.source, settings.langs.target = source, target
    settings.terminology.method = "python_scan"
    settings.terminology.glossary_path = "data/glossaries/imported.si-ta.json"
    pair = load_parallel("data/samples", source, target, doc_ids=["circular_01"])[0]
    pair = replace(pair, source_text=source_text,
                   reference_text="REFERENCE_MUST_NEVER_APPEAR")

    def forbidden(*args, **kwargs):
        raise AssertionError("E1 whole-document translation must bypass graph and memory")

    monkeypatch.setattr("mats_stod.pipelines.dag_translate.build_document_graph", forbidden)
    monkeypatch.setattr("mats_stod.pipelines.dag_translate.MemoryAgent", forbidden)
    provider = EchoLLM()
    llm = build_llm(settings, provider=provider)
    settings.terminology.enabled = False
    control = translate_document(pair, settings, llm, None)
    settings.terminology.enabled = True
    treatment = translate_document(pair, settings, llm, None)
    assert llm.ledger.request_purposes == ["translation", "translation"]
    assert provider.call_count == 2  # Different prompts must not share a cached response.
    assert treatment.graph is None and not treatment.memories
    assert len(treatment.segments) == len(treatment.records) == 1
    assert treatment.segments == control.segments
    assert treatment.stats["n_terminology_matches"] == 1
    assert treatment.glossary_snapshot is not None
    assert treatment.terminology[0].matches[0].entry_id == "gov-002"
    plain, enriched = provider.prompts()
    assert "BEGIN APPROVED TERMINOLOGY" not in plain
    assert "BEGIN APPROVED TERMINOLOGY" in enriched and target_term in enriched
    assert "BEGIN CONTEXT" not in enriched
    assert pair.reference_text not in enriched
    assert plain.split("Source text (")[1] == enriched.split("Source text (")[1]
    # Added glossary content participates in the existing capacity guard.
    settings.translation.request_token_limit = 10
    with pytest.raises(RequestCapacityError):
        translate_document(pair, settings, llm, None)
    assert provider.call_count == 2


def test_whole_document_e1_no_matches_keeps_control_prompt(settings):
    settings.translation.condition = "single_llm_document"
    settings.terminology.method = "python_scan"
    pair = load_parallel("data/samples", "si", "ta", doc_ids=["notice_02"])[0]
    pair = replace(pair, source_text="UNMATCHED_SOURCE_123")
    provider = EchoLLM()
    llm = build_llm(settings, provider=provider)
    settings.terminology.enabled = False
    control = translate_document(pair, settings, llm, None)
    settings.terminology.enabled = True
    treatment = translate_document(pair, settings, llm, None)
    assert treatment.stats["n_terminology_matches"] == 0
    assert treatment.records[0].metadata["prompt"] == control.records[0].metadata["prompt"]
    assert treatment.records[0].cached and provider.call_count == 1
