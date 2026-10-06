from types import SimpleNamespace as NS

import pytest

from mats_stod.evaluation.xcomet_metric import (
    XCometMetric,
    add_xcomet,
    add_xcomet_if_enabled,
    score_documents_xcomet,
)


class Fake:
    """Scores each unit by hypothesis length; flags a span in units containing 'bad'."""

    def score(self, s, h, r):
        scores = [float(len(x)) / 10 for x in h]
        spans = [
            [{"text": "bad", "severity": "major", "start": 0, "end": 3, "confidence": 0.9}]
            if "bad" in x
            else []
            for x in h
        ]
        return scores, spans


class FakeNoSpans:
    """A model that returns scores only."""

    def score(self, s, h, r):
        return [float(len(x)) / 10 for x in h], None


def test_paragraphs_and_spans():
    res = score_documents_xcomet(Fake(), ["a\n\nb", "c"], ["xx\n\nbad", "z"], ["1\n\n2", "3"])
    assert res[0][0] == round((0.2 + 0.3) / 2, 4)
    assert res[0][1] == [
        {"unit": 1, "text": "bad", "severity": "major", "start": 0, "end": 3, "confidence": 0.9}
    ]
    assert res[1] == (0.1, [])


def test_add_xcomet_stores_scores_and_counts():
    d = [NS(doc_id="a", extra={}), NS(doc_id="b", extra={})]
    c = NS(extra={})
    spans = add_xcomet(d, c, ["s1", "s2"], ["bad", "ok"], ["r1", "r2"], Fake())
    assert d[0].extra["xcomet_major"] == 1 and d[0].extra["xcomet_minor"] == 0
    assert d[1].extra["xcomet_major"] == 0
    assert c.extra["xcomet"] == round((0.3 + 0.2) / 2, 4)
    assert set(spans) == {"a", "b"} and len(spans["a"]) == 1


def test_no_span_information_means_score_only():
    d = [NS(doc_id="a", extra={})]
    c = NS(extra={})
    spans = add_xcomet(d, c, ["s"], ["bad"], ["r"], FakeNoSpans())
    assert d[0].extra == {"xcomet": 0.3}  # no zero counts that would read as "no errors"
    assert spans == {}


def test_disabled_is_a_noop():
    assert add_xcomet_if_enabled(NS(xcomet_enabled=False), [], NS(extra={}), [], [], []) is None
    assert add_xcomet_if_enabled(NS(), [], NS(extra={}), [], [], []) is None


def test_lite_is_detected_from_the_model_name():
    assert XCometMetric("myyycroft/XCOMET-lite").is_lite
    assert not XCometMetric("Unbabel/XCOMET-XL").is_lite


def test_missing_lite_repo_says_how_to_clone(tmp_path):
    metric = XCometMetric("myyycroft/XCOMET-lite", lite_repo=str(tmp_path / "nope"))
    with pytest.raises(RuntimeError, match="git clone"):
        metric._load()


def test_predict_uses_worker_when_comet_sets_multiprocessing_context():
    calls = []

    class Model:
        def predict(self, data, **kwargs):
            calls.append((data, kwargs))
            return NS(scores=[0.75], metadata=NS(error_spans=[[]]))

    metric = XCometMetric()
    metric._model = Model()
    assert metric.score(["source"], ["translation"], ["reference"]) == ([0.75], [[]])
    assert calls == [
        (
            [{"src": "source", "mt": "translation", "ref": "reference"}],
            {"batch_size": 8, "gpus": 0, "num_workers": 1, "progress_bar": False},
        )
    ]
