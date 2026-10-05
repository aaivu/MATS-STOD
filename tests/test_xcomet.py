from types import SimpleNamespace as NS
from mats_stod.evaluation.xcomet_metric import add_xcomet, add_xcomet_if_enabled, score_documents_xcomet

class Fake:
    """Scores each unit by hypothesis length; flags a span in units containing 'bad'."""
    def score(self, s, h, r):
        scores = [float(len(x)) / 10 for x in h]
        spans = [[{"text": "bad", "severity": "major", "start": 0, "end": 3, "confidence": 0.9}] if "bad" in x else [] for x in h]
        return scores, spans

def test_paragraphs_and_spans():
    res = score_documents_xcomet(Fake(), ["a\n\nb", "c"], ["xx\n\nbad", "z"], ["1\n\n2", "3"])
    assert res[0][0] == round((0.2 + 0.3) / 2, 4)
    assert res[0][1] == [{"unit": 1, "text": "bad", "severity": "major", "start": 0, "end": 3, "confidence": 0.9}]
    assert res[1] == (0.1, [])

def test_add_xcomet_stores_scores_and_counts():
    d = [NS(doc_id="a", extra={}), NS(doc_id="b", extra={})]
    c = NS(extra={})
    spans = add_xcomet(d, c, ["s1", "s2"], ["bad", "ok"], ["r1", "r2"], Fake())
    assert d[0].extra["xcomet_major"] == 1 and d[0].extra["xcomet_minor"] == 0
    assert d[1].extra["xcomet_major"] == 0
    assert c.extra["xcomet"] == round((0.3 + 0.2) / 2, 4)
    assert set(spans) == {"a", "b"} and len(spans["a"]) == 1

def test_disabled_is_a_noop():
    ev = NS(xcomet_enabled=False)
    assert add_xcomet_if_enabled(ev, [], NS(extra={}), [], [], []) is None
    assert add_xcomet_if_enabled(NS(), [], NS(extra={}), [], [], []) is None