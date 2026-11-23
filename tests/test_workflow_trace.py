"""Verify the exported audit against real workflow entry points and fake requests."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from typer.testing import CliRunner

from mats_stod import cli
from mats_stod.io.parallel import DocPair
from mats_stod.io.runs import RunDir
from mats_stod.io.workflow_trace import trace_workflow
from mats_stod.llm.base import Message
from mats_stod.llm.client import DryRunExhausted
from mats_stod.llm.factory import build_llm
from mats_stod.llm.fake import EchoLLM, FakeLLM
from mats_stod.pipelines.dag_translate import (
    checkpoint_path,
    translate_document,
    write_document_artifacts,
)
from mats_stod.translation.memory import MemoryExtractionError

runner = CliRunner()


def _read_trace(run: RunDir | Path) -> dict:
    path = run.path if isinstance(run, RunDir) else run
    return json.loads((path / "workflow_trace.json").read_text(encoding="utf-8"))


def _config(settings, tmp_path: Path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(settings.to_yaml(), encoding="utf-8")
    return str(path)


@pytest.fixture
def audit_glossary(settings, tmp_path):
    terms = {
        "si": {"preferred": "නිල නියෝගය", "aliases": ["රාජ නියෝගය"]},
        "ta": {"preferred": "அரசாணை", "aliases": ["அரசு உத்தரவு"]},
    }
    path = tmp_path / "audit.si-ta.json"
    path.write_text(json.dumps({
        "version": "audit-v1", "domain": "government",
        "entries": [{"id": "order", "definition": "Official order", "terms": terms}],
    }, ensure_ascii=False), encoding="utf-8")
    settings.terminology.glossary_path = str(path)
    settings.terminology.enabled = True
    return path, terms


def test_translate_audits_all_request_stages_and_actual_retry_prompts(
    settings, tmp_path, monkeypatch, audit_glossary,
):
    settings.translation.condition = "graft_baseline"
    settings.translation.retry_on_parse_failure = 1
    settings.terminology.method = "hybrid"
    settings.terminology.retry_on_parse_failure = 1
    settings.memory.retry_on_parse_failure = 1
    settings.evaluation.llm_judge_enabled = True
    settings.llm.use_cache = False
    echo = EchoLLM()
    fail_once = {
        "You are a professional translator", "You identify domain-specific terminology",
        "GRAFT local memory extraction:",
    }
    lock = threading.Lock()

    def respond(messages, params):
        prompt = messages[0].content
        with lock:
            first_attempt = next((prefix for prefix in fail_once if prompt.startswith(prefix)),
                                 None)
            if first_attempt is not None:
                fail_once.remove(first_attempt)
                return "{}"
        return echo.complete(messages, **params).text

    provider = FakeLLM(responder=respond, model="audit-fake")
    monkeypatch.setattr(cli, "build_llm", lambda opts, **kw: build_llm(opts, provider, **kw))
    result = runner.invoke(cli.app, [
        "translate", "--config", _config(settings, tmp_path), "--data", "data/samples",
        "--doc-id", "circular_01", "--source", "si", "--target", "ta", "--run-id", "all-stages",
    ])
    assert result.exit_code == 0, result.output
    path = Path(settings.paths.runs) / "all-stages"
    trace = _read_trace(path)
    assert trace["schema_version"] == 1
    invocation, = trace["invocations"]
    assert invocation["document_ids"] == ["circular_01"]
    assert invocation["direction"] == "si-ta"
    assert invocation["condition"] == "graft_baseline"
    assert invocation["status"] == "completed"
    calls = trace["prompt_calls"]
    assert {call["purpose"] for call in calls} == {
        "segmentation", "edge_inference", "terminology_extraction", "translation",
        "memory_extraction", "llm_judge",
    }
    expected = Counter(json.dumps(call, sort_keys=True) for call in provider.calls)
    actual = Counter(json.dumps({
        "messages": call["messages"], "schema": call["response_schema"],
        "params": call["request_parameters"],
    }, sort_keys=True) for call in calls)
    assert actual == expected
    stages = {stage["id"]: stage for stage in trace["stages"]}
    for call in calls:
        assert call["model"] == "audit-fake"
        assert call["doc_id"] == "circular_01"
        assert call["status"] == "provider_response"
        assert stages[call["stage_id"]]["stage"] == call["purpose"]
    retries = {call["purpose"]: call["messages"][0]["content"]
               for call in calls if call["attempt"] == 2}
    assert retries.keys() == {"translation", "terminology_extraction", "memory_extraction"}
    assert "previous answer could not be parsed" in retries["translation"]
    assert "copy every surface" in retries["terminology_extraction"]
    assert "return all five fields" in retries["memory_extraction"]
    assert all("src_seg_id" in call and "dst_seg_id" in call
               for call in calls if call["purpose"] == "edge_inference")
    assert all("candidate_span" in call for call in calls if call["purpose"] == "segmentation")
    assert (path / "prompts" / f"{settings.evaluation.llm_judge_prompt_version}.jinja").is_file()


@pytest.mark.parametrize(("condition", "source", "target", "version", "find_match", "forms"), [
    ("graft_baseline", "si", "ta", "translate/v1", True, ("preferred", "alias")),
    ("single_llm_document", "ta", "si", "translate/v1", True, ("alias",)),
    ("single_llm_document", "si", "ta", "translate/v2_register", True, ("preferred",)),
    ("graft_baseline", "ta", "si", "translate/v3_shorter", True, ()),
    ("single_llm_document", "si", "ta", "translate/v1", False, ()),
])
def test_glossary_provenance_prompt_inclusion_and_target_evidence(
    settings, audit_glossary, condition, source, target, version, find_match, forms,
):
    path, terms = audit_glossary
    settings.translation.condition = condition
    settings.translation.prompt_version = version
    settings.langs.source, settings.langs.target = source, target
    settings.terminology.method = "python_scan"
    settings.llm.use_cache = False
    source_text = terms[source]["aliases"][0] if find_match else "No glossary match"
    target_forms = {"preferred": terms[target]["preferred"], "alias": terms[target]["aliases"][0]}
    translated = " / ".join(target_forms[kind] for kind in forms) or "An alternate rendering"
    pair = DocPair("orders", source, target, source_text, None)
    echo = EchoLLM()

    def respond(messages, params):
        prompt = messages[0].content
        if prompt.startswith(("You are a professional translator", "Translate this")):
            return json.dumps({"translation": translated}, ensure_ascii=False)
        return echo.complete(messages, **params).text

    llm = build_llm(settings, FakeLLM(responder=respond))
    run = RunDir.create(settings, "test", run_id="glossary")
    with trace_workflow(run, llm, "translate", document_ids=[pair.doc_id]) as audit:
        if condition == "graft_baseline":
            with SqliteSaver.from_conn_string(str(checkpoint_path(run))) as saver:
                result = translate_document(pair, settings, llm, saver)
        else:
            result = translate_document(pair, settings, llm, None)
        write_document_artifacts(run, result, audit)

    trace = _read_trace(run)
    glossary, = trace["glossaries"]
    assert glossary["configured_path"] == str(path)
    assert glossary["resolved_path"] == str(path.resolve())
    assert glossary["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert glossary["version"] == "audit-v1"
    term_stage, = [item for item in trace["stages"] if item["stage"] == "terminology_extraction"]
    assert term_stage["extraction_method"] == "python_scan"
    assert term_stage["llm_used"] is False
    assert term_stage["glossary_sha256"] == glossary["sha256"]
    assert len(term_stage["matches"]) == int(find_match)
    assert "terminology_extraction" not in {call["purpose"] for call in trace["prompt_calls"]}
    call, = [item for item in trace["prompt_calls"] if item["purpose"] == "translation"]
    included = find_match and version == "translate/v1"
    assert ("BEGIN APPROVED TERMINOLOGY" in call["messages"][0]["content"]) == included
    assert len(call["glossary_pairs_in_prompt"]) == int(included)
    stage, = [item for item in trace["stages"] if item["stage"] == "translation"]
    assert stage["glossary_pairs_in_prompt"] == call["glossary_pairs_in_prompt"]
    assert len(stage["target_term_evidence"]) == int(find_match)
    if find_match:
        match, = term_stage["matches"]
        assert match["entry_id"] == "order"
        assert match["source_term_kind"] == "alias"
        assert match["resolution_methods"] == ["python_substring"]
        assert source_text[match["char_start"]:match["char_end"]] == match["surface_form"]
        evidence, = stage["target_term_evidence"]
        assert evidence["matched_target_forms"] == [
            {"form": target_forms[kind], "kind": kind} for kind in forms
        ]
    artifacts, = [item["artifacts"] for item in trace["stages"]
                  if item["stage"] == "document_artifacts"]
    assert (run.path / artifacts["translation"]).read_text(encoding="utf-8").strip() == (
        translated
    )
    assert all((run.path / name).is_file() for name in artifacts.values())


@pytest.mark.parametrize("legacy_checkpoint", [False, True])
def test_resume_links_checkpoint_reused_translation_to_its_history(
    settings, audit_glossary, legacy_checkpoint,
):
    settings.translation.condition = "graft_baseline"
    settings.terminology.method = "python_scan"
    settings.memory.retry_on_parse_failure = 0
    settings.llm.use_cache = True
    gloss_path, terms = audit_glossary
    assert gloss_path.is_file()
    pair = DocPair("orders", "si", "ta", terms["si"]["preferred"], None)
    echo = EchoLLM()
    fail = True

    def respond(messages, params):
        if fail and messages[0].content.startswith("GRAFT local memory extraction:"):
            return "{}"
        return echo.complete(messages, **params).text

    provider = FakeLLM(responder=respond)
    llm = build_llm(settings, provider)
    run = RunDir.create(settings, "test", run_id="resume")
    saved = str(checkpoint_path(run))
    with pytest.raises(MemoryExtractionError):
        if legacy_checkpoint:
            with SqliteSaver.from_conn_string(saved) as saver:
                translate_document(pair, settings, llm, saver)
        else:
            with trace_workflow(run, llm, "translate", document_ids=[pair.doc_id]):
                with SqliteSaver.from_conn_string(saved) as saver:
                    translate_document(pair, settings, llm, saver)
    if not legacy_checkpoint:
        before = _read_trace(run)
        assert [call["purpose"] for call in before["prompt_calls"]] == [
            "translation", "memory_extraction",
        ]
        assert before["invocations"][0]["status"] == "failed"
    fail = False
    with trace_workflow(run, llm, "translate", document_ids=[pair.doc_id]) as audit:
        with SqliteSaver.from_conn_string(saved) as saver:
            result = translate_document(pair, settings, llm, saver)
            write_document_artifacts(run, result, audit)
    trace = _read_trace(run)
    latest = trace["invocations"][-1]
    assert latest["previous_history_unavailable"] is legacy_checkpoint
    assert latest["status"] == "completed"
    reused = {stage["stage"]: stage for stage in trace["stages"]
              if stage["status"] == "checkpoint_reused"}
    assert reused.keys() == {"terminology_extraction", "translation"}
    assert reused["translation"]["request_history"] == (
        "unavailable" if legacy_checkpoint else "recorded"
    )
    new_calls = [call for call in trace["prompt_calls"] if call["invocation_id"] == latest["id"]]
    assert [call["purpose"] for call in new_calls] == ["memory_extraction"]
    if not legacy_checkpoint:
        assert trace["prompt_calls"][:-1] == before["prompt_calls"]
        assert reused["translation"]["reused_from_stage_id"] == before["prompt_calls"][0]["stage_id"]


def test_cache_hits_dry_run_misses_and_provider_errors_are_distinct(settings):
    settings.llm.use_cache = True

    def respond(messages, params):
        if messages[0].content == "provider failure":
            raise RuntimeError("simulated provider failure")
        return "response"

    provider = FakeLLM(responder=respond)
    llm = build_llm(settings, provider)
    run = RunDir.create(settings, "test", run_id="outcomes")
    with trace_workflow(run, llm, "translate"):
        llm.complete([Message("user", "repeat")])
        llm.complete([Message("user", "repeat")])
        with pytest.raises(RuntimeError, match="simulated provider failure"):
            llm.complete([Message("user", "provider failure")])
    llm.dry_run = True
    dry_run = RunDir.create(settings, "test", run_id=run.run_id, dry_run=True)
    with pytest.raises(DryRunExhausted):
        with trace_workflow(dry_run, llm, "translate"):
            llm.complete([Message("user", "uncached")])
    trace = _read_trace(run)
    assert [call["status"] for call in trace["prompt_calls"]] == [
        "provider_response", "cache_hit", "provider_error", "dry_run_miss",
    ]
    assert [call["provider_invoked"] for call in trace["prompt_calls"]] == [
        True, False, True, False,
    ]
    assert provider.call_count == 2
    assert trace["invocations"][-1]["dry_run"] is True
    assert trace["invocations"][-1]["status"] == "failed"


@pytest.mark.parametrize("command", ["compare", "segment", "build-graph", "eval"])
def test_standalone_commands_write_the_common_artifact(
    settings, tmp_path, command,
):
    settings.llm.provider = "fake"
    if command == "eval":
        src = tmp_path / "src"
        hyp = tmp_path / "hyp"
        src.mkdir()
        hyp.mkdir()
        (src / "doc.txt").write_text("මූලාශ්‍රය", encoding="utf-8")
        (hyp / "doc.txt").write_text("மொழிபெயர்ப்பு", encoding="utf-8")
        selection = ["--src", str(src), "--hyp", str(hyp)]
    else:
        selection = ["--data", "data/samples", "--portion", "all", "--max-docs", "1"]
    args = [command, "--config", _config(settings, tmp_path), "--run-id", command, *selection]
    if command == "eval":
        result = runner.invoke(cli.app, [*args, "--dry-run"])
        assert result.exit_code == 0, result.output
        assert not Path(settings.paths.runs).exists()
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    path = Path(settings.paths.runs) / command
    trace = _read_trace(path)
    assert trace["invocations"][0]["command"] == command
    assert len(trace["invocations"][0]["document_ids"]) == 1
    assert bool(trace["prompt_calls"]) == (command != "eval")
    for stage in trace["stages"]:
        assert all((path / item).is_file() for item in stage.get("artifacts", {}).values())
    if command == "compare":
        assert list(path.rglob("workflow_trace.json")) == [path / "workflow_trace.json"]
