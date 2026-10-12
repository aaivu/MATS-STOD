"""Evaluation workflows run offline and never create a translation client for eval."""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

from mats_stod.cli import app
from mats_stod.config import EvaluationSettings
from mats_stod.evaluation.runner import EvaluationDocument, evaluate_documents
from mats_stod.io.parallel import load_parallel

runner = CliRunner()


def invoke(*args, code=0):
    result = runner.invoke(app, [str(arg) for arg in args])
    assert result.exit_code == code, f"{result.output}\n{result.exception}"
    return result


def config_file(settings, tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text(settings.to_yaml())
    return path


@pytest.mark.parametrize("comet,xcomet", [(False, False), (True, False), (False, True), (True, True)])
def test_commands_share_metric_selection_and_scores(settings, tmp_path, monkeypatch, comet, xcomet):
    settings.evaluation.comet_enabled = comet
    settings.evaluation.xcomet_enabled = xcomet
    settings.llm.provider = "fake"
    config = config_file(settings, tmp_path)
    calls = {"comet": 0, "xcomet": 0}

    def score_comet(self, sources, hypotheses, references):
        assert comet, "disabled COMET was executed"
        calls["comet"] += 1
        return [0.61] * len(hypotheses)

    def score_xcomet(self, sources, hypotheses, references):
        assert xcomet, "disabled XCOMET was executed"
        calls["xcomet"] += 1
        return [0.82] * len(hypotheses), [[{"severity": "minor"}] for _ in hypotheses]

    monkeypatch.setattr("mats_stod.evaluation.comet_metric.CometMetric.score", score_comet)
    monkeypatch.setattr("mats_stod.evaluation.xcomet_metric.XCometMetric.score", score_xcomet)
    common = ["--config", config, "--data", "data/samples", "--portion", "all",
              "--source", "si", "--target", "ta", "--max-docs", "1"]
    invoke("translate", *common, "--run-id", "translated")
    invoke("compare", *common, "--run-id", "compared")
    runs = tmp_path / "runs"
    translated = json.loads((runs / "translated/results.json").read_text())
    compared = json.loads((runs / "compared/comparison.json").read_text())["conditions"][0]
    original_bytes = {p: p.read_bytes() for p in (runs / "translated").rglob("*") if p.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("eval must not build a translation client")

    monkeypatch.setattr("mats_stod.cli.build_llm", forbidden)
    invoke("eval", "--config", config, "--run", runs / "translated", "--run-id", "rescored")
    rescored = json.loads((runs / "rescored/results.json").read_text())
    assert translated["corpus"] == rescored["corpus"]
    for name in ("chrf", "bleu"):
        assert compared[name] == translated["corpus"][name]
    for name, enabled in (("comet", comet), ("xcomet", xcomet)):
        assert (name in translated["corpus"]["extra"]) == enabled
        assert rescored["evaluation_status"][name]["status"] == (
            "completed" if enabled else "disabled"
        )
        assert compared[name] == translated["corpus"]["extra"].get(name)
        assert calls[name] == (3 if enabled else 0)
    assert all(p.read_bytes() == value for p, value in original_bytes.items())

    pair = load_parallel("data/samples", "si", "ta", max_docs=1)[0]
    for name, text in (("src", pair.source_text), ("ref", pair.reference_text),
                       ("hyp", (runs / f"translated/documents/{pair.doc_id}/translation.txt")
                        .read_text())):
        directory = tmp_path / name
        directory.mkdir()
        (directory / f"{pair.doc_id}.txt").write_text(text)
    invoke("eval", "--config", config, "--src", tmp_path / "src", "--hyp", tmp_path / "hyp",
           "--ref", tmp_path / "ref", "--run-id", "flat")
    assert json.loads((runs / "flat/results.json").read_text())["corpus"] == translated["corpus"]


def test_skip_evaluation_and_dry_run_never_load_scorers(settings, tmp_path, monkeypatch):
    settings.evaluation.comet_enabled = True
    settings.evaluation.xcomet_enabled = True
    settings.llm.provider = "fake"
    settings.translation.condition = "graft_baseline"
    config = config_file(settings, tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("a skipped scorer was called")

    monkeypatch.setattr("mats_stod.evaluation.runner._learned", forbidden)
    monkeypatch.setattr("mats_stod.evaluation.runner.score_document", forbidden)
    monkeypatch.setattr("mats_stod.pipelines.dag_translate.load_terminology_gold", forbidden)
    invoke("translate", "--config", config, "--data", "data/samples", "--max-docs", "1",
           "--source", "si", "--target", "ta", "--skip-evaluation", "--run-id", "only-text")
    saved = tmp_path / "runs/only-text"
    payload = json.loads((saved / "results.json").read_text())
    assert payload["corpus"] is None
    assert payload["input_summary"]["source_only_documents"] == 0
    assert all(
        status["status"] == "skipped"
        for name, status in payload["evaluation_status"].items()
        if name != "llm_judge"
    )
    assert payload["evaluation_status"]["llm_judge"]["status"] == "disabled"
    assert "no reference files" not in (saved / "report.md").read_text()
    output = invoke("eval", "--config", config, "--run", saved, "--dry-run").output
    assert "Enabled metrics: chrF++, BLEU, COMET, xCOMET" in output
    assert "no models loaded" in output
    assert list((tmp_path / "runs").iterdir()) == [saved]


def test_failed_model_preserves_basic_scores_and_fails_command(settings, tmp_path, monkeypatch):
    settings.evaluation.xcomet_enabled = True
    config = config_file(settings, tmp_path)
    for name in ("hyp", "ref", "src"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "a.txt").write_text("same text")

    def broken(*args, **kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr("mats_stod.evaluation.xcomet_metric.XCometMetric.score", broken)
    invoke("eval", "--config", config, "--src", tmp_path / "src", "--hyp", tmp_path / "hyp",
           "--ref", tmp_path / "ref", "--run-id", "failed", code=1)
    result = json.loads((tmp_path / "runs/failed/results.json").read_text())
    assert result["corpus"]["chrf"] == 100
    assert result["evaluation_status"]["xcomet"]["status"] == "failed"
    assert "model unavailable" in result["evaluation_status"]["xcomet"]["reason"]
    assert "xcomet" not in result["corpus"]["extra"]


def test_missing_sources_and_references_have_explicit_status(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("missing inputs must be detected before model loading")

    monkeypatch.setattr("mats_stod.evaluation.runner._learned", forbidden)
    settings = EvaluationSettings(xcomet_enabled=True)
    result = evaluate_documents([EvaluationDocument("a", "text", "text"),
                                 EvaluationDocument("b", "text", None)], settings)
    assert result.failed
    assert result.corpus.chrf == 100
    assert result.corpus.n_docs == 1
    assert result.statuses["xcomet"]["skipped_documents"] == ["b"]
    assert "Missing source" in result.statuses["xcomet"]["reason"]
    empty = evaluate_documents([EvaluationDocument("b", "text", None)], settings)
    assert empty.corpus is None and not empty.failed
    assert empty.statuses["xcomet"]["status"] == "skipped"


def test_metric_validation_and_disabled_basic_metrics(monkeypatch):
    with pytest.raises(ValueError, match="primary_metric must be enabled"):
        EvaluationSettings(chrf_enabled=False)
    with pytest.raises(ValueError):
        EvaluationSettings(xcomet_batch_size=0)
    settings = EvaluationSettings(primary_metric="bleu", chrf_enabled=False)
    result = evaluate_documents([EvaluationDocument("a", "a b c d", "a b c d")], settings)
    assert result.corpus.chrf is None and result.corpus.bleu == 100
    assert result.statuses["chrf"]["status"] == "disabled"
    disabled = evaluate_documents([EvaluationDocument("a", "text", "text")],
                                  EvaluationSettings(chrf_enabled=False, bleu_enabled=False))
    assert disabled.corpus is None
    assert all(s["status"] == "disabled" for s in disabled.statuses.values())


def test_legacy_run_reads_direction_and_corpus_with_current_evaluation(settings, tmp_path):
    saved = tmp_path / "legacy"
    doc = saved / "documents/circular_01"
    doc.mkdir(parents=True)
    pair = load_parallel("data/samples", "ta", "si", max_docs=1)[0]
    (doc / "translation.txt").write_text(pair.reference_text)
    # Old configs need not pass the current schema to score their artifacts.
    (saved / "config_used.yaml").write_text(yaml.safe_dump({
        "langs": {"source": "ta", "target": "si"},
        "evaluation": {"comet_enabled": True},
    }))
    config = config_file(settings, tmp_path)
    invoke("eval", "--config", config, "--run", saved, "--data", "data/samples",
           "--run-id", "legacy-eval")
    result = json.loads((tmp_path / "runs/legacy-eval/results.json").read_text())
    assert result["direction"] == "ta-si"
    assert result["corpus"]["chrf"] == 100
    assert result["evaluation_status"]["comet"]["status"] == "disabled"
    invoke("eval", "--config", config, "--run", saved, "--data", "data/samples",
           "--source", "si", code=2)
    invoke("eval", "--config", config, "--run", saved, "--data", "data/samples",
           "--run-id", "legacy-eval", code=2)


def test_limit_selects_saved_documents_before_corpus_lookup(settings, tmp_path):
    saved = tmp_path / "saved"
    for name in ("circular_01", "z_missing"):
        doc = saved / "documents" / name
        doc.mkdir(parents=True)
        (doc / "translation.txt").write_text("translated text")
    (saved / "config_used.yaml").write_text(settings.to_yaml())
    config = config_file(settings, tmp_path)
    invoke("eval", "--config", config, "--run", saved, "--data", "data/samples",
           "--max-docs", "1", "--run-id", "limited")
    result = json.loads((tmp_path / "runs/limited/results.json").read_text())
    assert [d["doc_id"] for d in result["documents"]] == ["circular_01"]
    assert "unmatched" not in " ".join(result["notes"])


def test_failure_in_one_learned_metric_does_not_block_another(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("COMET failure")

    monkeypatch.setattr("mats_stod.evaluation.comet_metric.CometMetric.score", broken)
    monkeypatch.setattr("mats_stod.evaluation.xcomet_metric.XCometMetric.score",
                        lambda *args: ([0.7], None))
    result = evaluate_documents([EvaluationDocument("a", "h", "r", "s")],
                                EvaluationSettings(comet_enabled=True, xcomet_enabled=True))
    assert result.failed
    assert result.statuses["comet"]["status"] == "failed"
    assert result.statuses["xcomet"]["status"] == "completed"
    assert result.corpus.extra == {"xcomet": 0.7}
    assert result.error_spans == {}


@pytest.mark.parametrize("scores", [[], [float("nan")], [float("inf")]])
def test_malformed_model_outputs_are_failures(monkeypatch, scores):
    monkeypatch.setattr("mats_stod.evaluation.xcomet_metric.XCometMetric.score",
                        lambda *args: (scores, None))
    result = evaluate_documents([EvaluationDocument("a", "h", "r", "s")],
                                EvaluationSettings(xcomet_enabled=True))
    assert result.failed
    assert "xcomet" not in result.corpus.extra
