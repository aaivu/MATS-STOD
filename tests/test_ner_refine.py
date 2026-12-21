"""Hybrid NER: the LLM pass over the tagger's entities."""

from __future__ import annotations

import json

from mats_stod.config import load_settings
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger
from mats_stod.ner.models import Entity, NerRecord
from mats_stod.ner.refine import NerRefiner
from mats_stod.ner.table import EntityIndex
from mats_stod.schemas import Segment

TEXT = "ක. රාජ්‍ය භාෂා දෙපාර්තමේන්තුවේ නිලධාරී චරිත හේරත් මහතා යාපනයට ගියේය."


def _refiner(answer: str, mode: str = "llm"):
    settings = load_settings(overrides={"ner": {"enabled": True, "refine": mode},
                                        "langs": {"source": "si", "target": "ta"}})
    llm = CachedLLM(FakeLLM(default=answer), None, CallLedger())
    index = EntityIndex([("si-ta", {"රාජ්‍ය භාෂා දෙපාර්තමේන්තුව": "அரசகரும் மொழித் திணைக்களம்",
                                    "යාපනය": "யாழ்ப்பாணம்"})])
    return NerRefiner(settings, llm, index), llm


def _record():
    seg = Segment(seg_id="d-s0", doc_id="d", order=0, text=TEXT, char_start=0,
                  char_end=len(TEXT))
    start = TEXT.index("ක")
    tagged = [Entity(text="ක", label="LOC", char_start=start, char_end=start + 1, score=0.6)]
    org = "රාජ්‍ය භාෂා දෙපාර්තමේන්තුවේ"
    s = TEXT.index(org)
    tagged.append(Entity(text=org, label="ORG", char_start=s, char_end=s + len(org), score=0.9))
    return seg, NerRecord(seg_id="d-s0", model_fingerprint="x", entities=tagged)


def test_refiner_drops_noise_adds_names_and_looks_up_base_form():
    answer = json.dumps({"entities": [
        {"text": "රාජ්‍ය භාෂා දෙපාර්තමේන්තුවේ", "type": "ORG",
         "base": "රාජ්‍ය භාෂා දෙපාර්තමේන්තුව"},
        {"text": "චරිත හේරත්", "type": "PER", "base": "චරිත හේරත්"},
        {"text": "යාපනයට", "type": "LOC", "base": "යාපනය"},
        {"text": "කොළඹ", "type": "LOC", "base": "කොළඹ"},  # not in the text: discarded
    ]}, ensure_ascii=False)
    refiner, llm = _refiner(answer)
    seg, record = _record()
    out = refiner.refine(seg, record)

    by_text = {e.text: e for e in out.entities}
    assert "ක" not in by_text and "කොළඹ" not in by_text
    org = by_text["රාජ්‍ය භාෂා දෙපාර්තමේන්තුවේ"]
    assert (org.origin, org.match, org.target) == ("xlmr", "base", "அரசகரும் மொழித் திணைக்களம்")
    assert by_text["චරිත හේරත්"].origin == "llm" and by_text["චරිත හේරත්"].target is None
    assert by_text["යාපනයට"].target == "யாழ்ப்பாணம்"
    assert TEXT[org.char_start:org.char_end] == org.text
    assert out.refine["added"] == 2 and out.refine["dropped"] == 1 and out.refine["invalid"] == 1
    assert llm.ledger.request_purposes == ["ner_refinement"]


def test_add_mode_keeps_tagger_entities_and_only_adds_missed_ones():
    answer = json.dumps({"entities": [
        {"text": "චරිත හේරත්", "type": "PER", "base": "චරිත හේරත්"},
        {"text": "යාපනයට", "type": "LOC", "base": "යාපනය"},
        {"text": "භාෂා", "type": "ORG", "base": "භාෂා"},  # inside a tagger entity: ignored
        {"text": "කොළඹ", "type": "LOC", "base": "කොළඹ"},  # not in the text: discarded
    ]}, ensure_ascii=False)
    refiner, llm = _refiner(answer, mode="add")
    seg, record = _record()
    out = refiner.refine(seg, record)

    texts = [e.text for e in out.entities]
    # The tagger's entities are all still there, unchanged (even the noisy "ක").
    for e in record.entities:
        assert e.text in texts
    assert "චරිත හේරත්" in texts and "යාපනයට" in texts and "භාෂා" not in texts
    added = {e.text: e for e in out.entities if e.origin == "llm"}
    assert added["යාපනයට"].target == "யாழ்ப்பாணம்" and added["යාපනයට"].match == "base"
    assert out.refine["added"] == 2 and out.refine["overlapping"] == 1
    assert out.refine["invalid"] == 1
    assert "Do not repeat them" in llm.provider.calls[0]["messages"][0]["content"]


def test_refiner_keeps_tagger_entities_when_answer_is_not_json():
    refiner, llm = _refiner("sorry, no json here")
    seg, record = _record()
    out = refiner.refine(seg, record)
    assert out.entities == record.entities
    assert out.refine == {"failed": True, "attempts": 2}
    assert len(llm.ledger.request_purposes) == 2
