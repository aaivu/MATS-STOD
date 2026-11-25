"""Loader, split, metrics and report determinism."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mats_stod.evaluation.metrics import paired_bootstrap, score_corpus, score_document
from mats_stod.evaluation.report import render_report, write_report
from mats_stod.io.parallel import (
    CorpusLayoutError,
    corpus_document_ids,
    discover_translation_inputs,
    load_pair_dir,
    load_parallel,
)
from mats_stod.io.runs import RunDir
from mats_stod.io.split import SplitError, create_split, select

# -- loader ---------------------------------------------------------------


def test_one_pair_directory_yields_both_directions():
    pairs = load_pair_dir(Path("data/samples/circular_01"), [("si", "ta"), ("ta", "si")])
    assert len(pairs) == 2
    forward, backward = pairs
    assert forward.direction == "si-ta" and backward.direction == "ta-si"
    assert forward.source_text == backward.reference_text
    assert forward.reference_text == backward.source_text


def test_pair_key_is_unique_per_direction():
    pairs = load_pair_dir(Path("data/samples/circular_01"), [("si", "ta"), ("ta", "si")])
    assert pairs[0].key != pairs[1].key


def test_loading_is_ordered_so_max_docs_is_stable():
    a = [p.doc_id for p in load_parallel("data/samples", "si", "ta", max_docs=2)]
    b = [p.doc_id for p in load_parallel("data/samples", "si", "ta", max_docs=2)]
    assert a == b == sorted(a)


def test_missing_alignment_is_tolerated():
    pair = load_parallel("data/samples", "si", "ta", doc_ids=["circular_01"])[0]
    assert pair.alignment is None


def test_alignment_is_read_when_present(tmp_path):
    d = tmp_path / "doc_a"
    d.mkdir()
    (d / "doc_a.si").write_text("එකයි. දෙකයි.", encoding="utf-8")
    (d / "doc_a.ta").write_text("ஒன்று. இரண்டு.", encoding="utf-8")
    (d / "alignment.jsonl").write_text(
        json.dumps({"si": "එකයි.", "ta": "ஒன்று."}, ensure_ascii=False) + "\n"
        + json.dumps({"si": "දෙකයි.", "ta": "இரண்டு."}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pair = load_pair_dir(d, [("si", "ta")])[0]
    assert pair.alignment and len(pair.alignment) == 2
    assert pair.alignment[0].source_text == "එකයි."


def test_source_reference_layout_requires_meta(tmp_path):
    d = tmp_path / "doc_b"
    d.mkdir()
    (d / "source.txt").write_text("a", encoding="utf-8")
    (d / "reference.txt").write_text("b", encoding="utf-8")
    with pytest.raises(ValueError, match="meta.json"):
        load_pair_dir(d, [("si", "ta")])


def test_source_reference_layout_with_meta(tmp_path):
    d = tmp_path / "doc_c"
    d.mkdir()
    (d / "source.txt").write_text("a", encoding="utf-8")
    (d / "reference.txt").write_text("b", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"source_lang": "si", "target_lang": "ta"}), encoding="utf-8")
    pair = load_pair_dir(d, [("si", "ta")])[0]
    assert pair.source_text == "a" and pair.reference_text == "b"


def test_translation_discovery_accepts_source_only_and_reports_skips(tmp_path):
    source_only = tmp_path / "a_source_only"
    paired = tmp_path / "b_paired"
    wrong_direction = tmp_path / "c_wrong_direction"
    unrecognized = tmp_path / "d_unrecognized"
    for directory in (source_only, paired, wrong_direction, unrecognized):
        directory.mkdir()

    (source_only / "notice.ta").write_text("ஆவணம்", encoding="utf-8")
    (paired / "notice.ta").write_text("பயணம்", encoding="utf-8")
    (paired / "notice.si").write_text("ගමන", encoding="utf-8")
    (wrong_direction / "notice.si").write_text("සිංහල", encoding="utf-8")
    (unrecognized / "notes.md").write_text("ignored", encoding="utf-8")

    result = discover_translation_inputs(tmp_path, "ta", "si")

    assert result.discovered_count == 4
    assert result.valid_count == 2
    assert [pair.doc_id for pair in result.pairs] == ["a_source_only", "b_paired"]
    assert result.pairs[0].reference_text is None
    assert result.pairs[1].reference_text == "ගමන"
    assert [item.doc_id for item in result.skipped] == ["c_wrong_direction", "d_unrecognized"]


def test_translation_max_docs_counts_valid_folders(tmp_path):
    invalid = tmp_path / "a_invalid"
    first = tmp_path / "b_first"
    second = tmp_path / "c_second"
    for directory in (invalid, first, second):
        directory.mkdir()
    (invalid / "source.si").write_text("වැරදි", encoding="utf-8")
    (first / "source.ta").write_text("ஒன்று", encoding="utf-8")
    (second / "source.ta").write_text("இரண்டு", encoding="utf-8")

    result = discover_translation_inputs(tmp_path, "ta", "si", max_docs=1)

    assert result.valid_count == 2
    assert [pair.doc_id for pair in result.pairs] == ["b_first"]
    assert [item.doc_id for item in result.skipped] == ["a_invalid"]


@pytest.mark.parametrize("limit", [0, -1])
def test_translation_discovery_rejects_nonpositive_limits(tmp_path, limit):
    with pytest.raises(ValueError, match="at least 1"):
        discover_translation_inputs(tmp_path, "si", "ta", max_docs=limit)


def test_language_folders_handle_missing_and_ambiguous_references(tmp_path):
    sinhala = tmp_path / "Sinhala"
    tamil = tmp_path / "Tamil"
    sinhala.mkdir()
    tamil.mkdir()
    (sinhala / "notice.txt").write_text("සිංහල", encoding="utf-8")
    (sinhala / "unpaired.si").write_text("ආයුබෝවන්", encoding="utf-8")
    (tamil / "notice.txt").write_text("தமிழ்", encoding="utf-8")

    assert corpus_document_ids(tmp_path) == ["notice", "unpaired"]
    assert [pair.doc_id for pair in load_parallel(tmp_path, "si", "ta")] == ["notice"]
    pair, = discover_translation_inputs(tmp_path, "si", "ta", doc_ids=["unpaired"]).pairs
    assert pair.doc_id == "unpaired" and not pair.has_reference
    discovery = discover_translation_inputs(tmp_path, "ta", "si")
    assert [item.doc_id for item in discovery.skipped] == ["unpaired"]

    (tamil / "notice(T).ta").write_text("தமிழ்", encoding="utf-8")
    with pytest.raises(CorpusLayoutError, match="ambiguous ta files for 'notice'"):
        discover_translation_inputs(tmp_path, "si", "ta")


# -- split ----------------------------------------------------------------


def test_split_is_reproducible(tmp_path):
    ids = [f"doc{i}" for i in range(10)]
    a = create_split(ids, tmp_path / "s1.json", seed=1)
    b = create_split(ids, tmp_path / "s2.json", seed=1)
    assert a["dev"] == b["dev"] and a["test"] == b["test"]
    assert not set(a["dev"]) & set(a["test"])


def test_split_refuses_to_overwrite(tmp_path):
    p = tmp_path / "s.json"
    create_split(["a", "b"], p)
    with pytest.raises(SplitError, match="already exists"):
        create_split(["a", "b"], p)


def test_select_returns_only_the_requested_portion(tmp_path):
    p = tmp_path / "s.json"
    split = create_split([f"d{i}" for i in range(6)], p)
    assert select([f"d{i}" for i in range(6)], p, "dev") == split["dev"]


def test_select_complains_about_missing_documents(tmp_path):
    p = tmp_path / "s.json"
    create_split(["a", "b", "c", "d"], p)
    with pytest.raises(SplitError, match="missing"):
        select(["a"], p, "dev")


# -- metrics --------------------------------------------------------------


def test_identical_text_scores_perfectly(settings):
    text = "ஒரே உரை இங்கே உள்ளது இன்று"
    s = score_document("d", text, text, settings.evaluation)
    assert s.chrf == 100.0 and s.bleu == 100.0


def test_bleu_is_zero_on_text_shorter_than_four_tokens(settings):
    """A documented limitation, not a defect.

    BLEU needs 4-grams, so with whitespace tokenisation any string under four
    tokens scores 0 even when it is identical to the reference. Sinhala and
    Tamil are morphologically rich, so short segments hit this often. It is
    the concrete reason chrF++ is the primary metric and BLEU is secondary.
    """
    s = score_document("d", "ஒரே உரை", "ஒரே உரை", settings.evaluation)
    assert s.chrf == 100.0
    assert s.bleu == 0.0


def test_unrelated_text_scores_poorly(settings):
    s = score_document("d", "முற்றிலும் வேறு", "ஒரே உரை", settings.evaluation)
    assert s.chrf < 30


def test_metrics_are_deterministic(settings):
    a = score_document("d", "abc def", "abc xyz", settings.evaluation)
    b = score_document("d", "abc def", "abc xyz", settings.evaluation)
    assert a == b


def test_corpus_score_requires_matching_lengths(settings):
    with pytest.raises(ValueError):
        score_corpus(["a"], ["a", "b"], settings.evaluation)


def test_paired_bootstrap_is_seeded_and_reproducible(settings):
    base = ["ஒரு", "இரண்டு", "மூன்று", "நான்கு"]
    better = ["ஒரு உரை", "இரண்டு உரை", "மூன்று உரை", "நான்கு உரை"]
    refs = ["ஒரு உரை", "இரண்டு உரை", "மூன்று உரை", "நான்கு உரை"]
    a = paired_bootstrap(base, better, refs, settings.evaluation)
    b = paired_bootstrap(base, better, refs, settings.evaluation)
    assert a == b
    assert a["delta"] > 0 and a["p_value"] < 0.5


# -- report ---------------------------------------------------------------


def test_report_is_byte_identical_for_identical_input(settings, tmp_path):
    scores = [score_document("d1", "a", "a", settings.evaluation)]
    corpus = score_corpus(["a"], ["a"], settings.evaluation)
    r1 = RunDir.create(settings, "t", run_id="r1")
    r2 = RunDir.create(settings, "t", run_id="r2")
    write_report(r1, settings, scores, corpus, None)
    write_report(r2, settings, scores, corpus, None)
    assert (r1.path / "report.md").read_text() == (r2.path / "report.md").read_text()
    assert (r1.path / "results.json").read_text() == (r2.path / "results.json").read_text()


def test_report_embeds_the_exact_config(settings):
    text = render_report({"run_name": "x"}, settings)
    assert "```yaml" in text
    assert f"source: {settings.langs.source}" in text


def test_run_dir_records_config_and_git(settings):
    run = RunDir.create(settings, "t", run_id="meta1")
    assert (run.path / "config_used.yaml").exists()
    meta = json.loads((run.path / "run_meta.json").read_text())
    assert meta["direction"] == settings.langs.direction


def test_report_names_the_model_actually_called_not_the_configured_one(settings):
    """A report must never attribute numbers to a model it did not call.

    `--provider fake` leaves `llm.model` in the config untouched, so reading
    the model from config printed a Gemini model name on runs that never
    reached Gemini.
    """
    from mats_stod.evaluation.report import build_results
    from mats_stod.llm.ledger import CallLedger

    settings.llm.model = "gemini-2.0-flash-001"
    ledger = CallLedger()
    ledger.record("translation", "fake", 10, 5, cached=False)

    results = build_results(settings, [], None, ledger)
    assert results["model"] == "fake"
    assert results["model_configured"] == "gemini-2.0-flash-001"


def test_report_says_so_when_no_model_was_called(settings):
    from mats_stod.evaluation.report import build_results

    results = build_results(settings, [], None, None)
    assert "no LLM calls" in results["model"]


def test_reusing_run_preserves_provenance_and_rejects_changed_settings(settings):
    from mats_stod.io.runs import RunConfigurationError

    run = RunDir.create(settings, 'test', run_id='fixed')
    original_meta = (run.path / 'run_meta.json').read_bytes()
    original_config = (run.path / 'config_used.yaml').read_bytes()
    RunDir.create(settings, 'test', run_id='fixed')
    assert (run.path / 'run_meta.json').read_bytes() == original_meta
    settings.translation.dag_context_depth += 1
    with pytest.raises(RunConfigurationError, match='fresh --run-id'):
        RunDir.create(settings, 'test', run_id='fixed')
    assert (run.path / 'run_meta.json').read_bytes() == original_meta
    assert (run.path / 'config_used.yaml').read_bytes() == original_config


def test_reusing_run_created_before_segmentation_input_unit(settings):
    import yaml

    from mats_stod.io.runs import RunConfigurationError

    run = RunDir.create(settings, "test", run_id="old-config")
    config = settings.model_dump(mode="json")
    del config["segmentation"]["input_unit"]
    legacy_yaml = yaml.safe_dump(config)
    config_path = run.path / "config_used.yaml"
    config_path.write_text(legacy_yaml)
    RunDir.create(settings, "test", run_id="old-config")
    assert config_path.read_text() == legacy_yaml
    settings.segmentation.input_unit = "blank_line"
    with pytest.raises(RunConfigurationError, match="fresh --run-id"):
        RunDir.create(settings, "test", run_id="old-config")
