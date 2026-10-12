from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from mats_stod.cli import app
from mats_stod.config import EvaluationSettings, load_settings
from mats_stod.evaluation.runner import EvaluationDocument, evaluate_documents
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger

runner = CliRunner()

_PROMPT_MARKERS = {
    "judge/v1_holistic": "Score the translation on an integer scale",
    "judge/v2_rubric": "Score four dimensions",
    "judge/v3_error_focused": "strict error-focused evaluator",
}

_GEMBA_PROMPTS = {
    "judge/v4_gemba_template_3": ("human reference on a continuous scale from 0 to 100", 87.5),
    "judge/v6_gemba_template_6": (
        "overall readability",
        91.25,
    ),
}


@pytest.mark.parametrize(("version", "marker"), _PROMPT_MARKERS.items())
def test_judge_prompt_templates_score_source_only_documents(version, marker):
    provider = FakeLLM(responses=['{"score": 4, "rationale": "Accurate and complete."}'])
    llm = CachedLLM(provider, None, CallLedger())
    settings = EvaluationSettings(
        primary_metric="llm_judge",
        chrf_enabled=False,
        bleu_enabled=False,
        llm_judge_enabled=True,
        llm_judge_prompt_version=version,
    )
    result = evaluate_documents(
        [EvaluationDocument("notice_01", "தமிழ் மொழிபெயர்ப்பு", None, "Source text")],
        settings,
        llm=llm,
        source_lang="Sinhala",
        target_lang="Tamil",
    )

    assert result.corpus is None
    assert result.statuses["llm_judge"]["status"] == "completed"
    assert result.statuses["llm_judge"]["mean_score"] == 4
    assert result.judge_assessments["notice_01"].score == 4
    assert provider.call_count == 1
    prompt = provider.prompts()[0]
    assert marker in prompt
    assert "SOURCE (Sinhala)" in prompt
    assert "TRANSLATION TO JUDGE (Tamil)" in prompt
    assert "REFERENCE (Tamil)" not in prompt
    assert provider.calls[0]["schema"]["properties"]["score"]["maximum"] == 5
    assert llm.ledger.request_purposes == ["llm_judge"]
    assert provider.calls[0]["params"]["thinking_budget"] == 0


def test_judge_rejects_missing_source_and_malformed_response():
    settings = EvaluationSettings(
        primary_metric="llm_judge",
        chrf_enabled=False,
        bleu_enabled=False,
        llm_judge_enabled=True,
    )
    provider = FakeLLM(responses=['{"score": 8, "rationale": "out of range"}'])
    llm = CachedLLM(provider, None, CallLedger())

    missing = evaluate_documents(
        [EvaluationDocument("a", "target", None)], settings, llm=llm
    )
    assert missing.statuses["llm_judge"]["status"] == "failed"
    assert "source text" in missing.statuses["llm_judge"]["reason"]
    assert provider.call_count == 0

    malformed = evaluate_documents(
        [EvaluationDocument("a", "target", None, "source")], settings, llm=llm
    )
    assert malformed.statuses["llm_judge"]["status"] == "failed"
    assert "score" in malformed.statuses["llm_judge"]["reason"]
    assert malformed.judge_assessments == {}


def test_eval_command_records_judge_for_saved_source_only_run(settings, tmp_path):
    settings.llm.provider = "fake"
    settings.evaluation.primary_metric = "llm_judge"
    settings.evaluation.chrf_enabled = False
    settings.evaluation.bleu_enabled = False
    settings.evaluation.llm_judge_enabled = True
    config = tmp_path / "settings.yaml"
    config.write_text(settings.to_yaml(), encoding="utf-8")

    saved = tmp_path / "source-only-run"
    document = saved / "documents" / "notice_01"
    document.mkdir(parents=True)
    (document / "translation.txt").write_text("Translated text", encoding="utf-8")
    (document / "evaluation_input.json").write_text(
        json.dumps({"source": "Source text", "reference": None}), encoding="utf-8"
    )
    (saved / "config_used.yaml").write_text(
        yaml.safe_dump({"langs": {"source": "si", "target": "ta"}}), encoding="utf-8"
    )

    result = runner.invoke(
        app,
        ["eval", "--config", str(config), "--run", str(saved), "--run-id", "judge-eval"],
    )
    assert result.exit_code == 0, result.output + str(result.exception)
    output = tmp_path / "runs" / "judge-eval"
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert payload["corpus"] is None
    assert payload["evaluation_status"]["llm_judge"]["mean_score"] == 3
    assert payload["llm_judge_assessments"]["notice_01"]["model"] == "fake"
    assert (output / "prompts" / "judge" / "v3_error_focused.jinja").is_file()
    assert "LLM judge assessments" in (output / "report.md").read_text(encoding="utf-8")


def test_eval_directories_allow_source_without_reference(settings, tmp_path):
    settings.llm.provider = "fake"
    settings.evaluation.primary_metric = "llm_judge"
    settings.evaluation.chrf_enabled = False
    settings.evaluation.bleu_enabled = False
    settings.evaluation.llm_judge_enabled = True
    config = tmp_path / "settings.yaml"
    config.write_text(settings.to_yaml(), encoding="utf-8")
    hypothesis = tmp_path / "hyp"
    source = tmp_path / "src"
    hypothesis.mkdir()
    source.mkdir()
    (hypothesis / "notice_01.txt").write_text("Translated text", encoding="utf-8")
    (source / "notice_01.txt").write_text("Source text", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "eval", "--config", str(config), "--hyp", str(hypothesis),
            "--src", str(source), "--run-id", "judge-directories",
        ],
    )
    assert result.exit_code == 0, result.output + str(result.exception)
    payload = json.loads(
        (tmp_path / "runs" / "judge-directories" / "results.json").read_text(encoding="utf-8")
    )
    assert payload["evaluation_status"]["llm_judge"]["mean_score"] == 3


@pytest.mark.parametrize(
    ("overlay", "version"),
    [
        ("llm_judge_holistic.yaml", "judge/v1_holistic"),
        ("llm_judge_rubric.yaml", "judge/v2_rubric"),
        ("llm_judge_error_focused.yaml", "judge/v3_error_focused"),
        ("llm_judge_gemba_template_3.yaml", "judge/v4_gemba_template_3"),
        ("llm_judge_gemba_template_6.yaml", "judge/v6_gemba_template_6"),
    ],
)
def test_judge_experiment_overlays_select_prompt(overlay, version):
    root = Path(__file__).resolve().parents[1]
    settings = load_settings(overlays=[root / "configs" / "experiments" / overlay])
    assert settings.evaluation.llm_judge_enabled
    assert settings.evaluation.llm_judge_prompt_version == version
    assert settings.evaluation.primary_metric == "llm_judge"


@pytest.mark.parametrize(
    ("version", "marker", "score"),
    [(version, *details) for version, details in _GEMBA_PROMPTS.items()],
)
def test_gemba_prompts_return_continuous_0_to_100_score(version, marker, score):
    provider = FakeLLM(responses=[json.dumps({"score": score})])
    llm = CachedLLM(provider, None, CallLedger())
    settings = EvaluationSettings(
        primary_metric="llm_judge",
        chrf_enabled=False,
        bleu_enabled=False,
        llm_judge_enabled=True,
        llm_judge_prompt_version=version,
    )
    result = evaluate_documents(
        [EvaluationDocument("circular_01", "target text", "reference text", "source text")],
        settings,
        llm=llm,
        source_lang="Sinhala",
        target_lang="Tamil",
    )

    assert result.statuses["llm_judge"]["status"] == "completed"
    assert result.statuses["llm_judge"]["scale"] == "0-100; higher is better"
    assert result.statuses["llm_judge"]["mean_score"] == score
    assert result.judge_assessments["circular_01"].score == score
    assert result.judge_assessments["circular_01"].rationale == ""
    assert provider.calls[0]["schema"]["properties"]["score"] == {
        "type": "number",
        "minimum": 0,
        "maximum": 100,
    }
    prompt = provider.prompts()[0]
    assert marker in prompt
    assert "source: \"source text\"" in prompt
    assert "human reference: reference text" in prompt
    assert "translation: \"target text\"" in prompt


@pytest.mark.parametrize("score", [-0.01, 100.01, float("nan")])
def test_gemba_rejects_scores_outside_continuous_scale(score):
    llm = CachedLLM(
        FakeLLM(responses=[json.dumps({"score": score})]), None, CallLedger()
    )
    settings = EvaluationSettings(
        primary_metric="llm_judge",
        chrf_enabled=False,
        bleu_enabled=False,
        llm_judge_enabled=True,
        llm_judge_prompt_version="judge/v4_gemba_template_3",
    )
    result = evaluate_documents(
        [EvaluationDocument("a", "target", "reference", "source")], settings, llm=llm
    )
    assert result.statuses["llm_judge"]["status"] == "failed"
    assert "from 0 to 100" in result.statuses["llm_judge"]["reason"]


def test_gemba_requires_human_reference():
    provider = FakeLLM(responses=['{"score": 80}'])
    llm = CachedLLM(provider, None, CallLedger())
    settings = EvaluationSettings(
        primary_metric="llm_judge",
        chrf_enabled=False,
        bleu_enabled=False,
        llm_judge_enabled=True,
        llm_judge_prompt_version="judge/v6_gemba_template_6",
    )
    result = evaluate_documents(
        [EvaluationDocument("a", "target", None, "source")], settings, llm=llm
    )
    assert result.statuses["llm_judge"]["status"] == "failed"
    assert "reference text" in result.statuses["llm_judge"]["reason"]
    assert provider.call_count == 0
