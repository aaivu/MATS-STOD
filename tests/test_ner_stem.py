"""E6 morphology-aware entity lookup: stem fallback after the exact table lookup."""

from __future__ import annotations

from mats_stod.ner.models import Entity, NerRecord
from mats_stod.ner.table import StemEntityIndex, add_stem_matches

OFFICE = "ප්‍රාදේශීය ලේකම් කාර්යාලය"
OFFICE_TA = "பிரதேச செயலகம்"
INFLECTED = "ප්‍රාදේශීය ලේකම් කාර්යාලයේ"  # "of the divisional secretariat"


def _index(*tables):
    return StemEntityIndex([(f"t{i}", t) for i, t in enumerate(tables)], "si")


def _record(*entities):
    return NerRecord(seg_id="s1", model_fingerprint="m", entities=[
        Entity(text=text, label=label, char_start=0, char_end=len(text), score=1.0,
               target=target, target_source="t0" if target else None)
        for text, label, target in entities])


def test_inflected_org_finds_its_term():
    assert _index({OFFICE: OFFICE_TA}).lookup(INFLECTED, "ORG") == (OFFICE_TA, "t0")


def test_person_names_are_skipped():
    assert _index({OFFICE: OFFICE_TA}).lookup(INFLECTED, "PER") is None


def test_ambiguous_stem_returns_nothing():
    # Two keys with the same stems but different terms: refuse rather than guess.
    index = _index({OFFICE: OFFICE_TA, "ප්‍රාදේශීය ලේකම් කාර්යාල": "OTHER"})
    assert index.lookup(INFLECTED, "ORG") is None


def test_first_table_with_the_stem_decides():
    index = _index({OFFICE: OFFICE_TA}, {OFFICE: "SECOND"})
    assert index.lookup(INFLECTED, "ORG") == (OFFICE_TA, "t0")


def test_short_single_word_stem_is_skipped():
    index = _index({"ගම": "கம"})
    assert index.lookup("ගමේ", "LOC") is None


def test_table_key_ending_like_a_case_ending_is_kept():
    # පළාතොට is a place name, not පළාත + the dative ට: "province" must not match it.
    index = _index({"පළාතොට": "பலாதொட்ட"})
    assert index.lookup("පළාත්", "ORG") is None
    assert index.lookup("පළාතොටට", "LOC") == ("பலாதொட்ட", "t0")


def test_exact_match_is_kept_and_only_unmatched_entities_change():
    index = _index({OFFICE: OFFICE_TA})
    record = _record((OFFICE, "ORG", "EXACT"), (INFLECTED, "ORG", None), ("කොළඹ", "LOC", None))
    out = add_stem_matches(record, index).entities
    assert (out[0].target, out[0].match) == ("EXACT", None)
    assert (out[1].target, out[1].target_source, out[1].match) == (OFFICE_TA, "t0", "stem")
    assert out[2].target is None and out[2].match is None
    assert out[1].model_dump()["text"] == INFLECTED  # the entity text is never changed


def test_entity_with_parts_keeps_its_parts():
    index = _index({OFFICE: OFFICE_TA})
    record = _record((INFLECTED, "ORG", None))
    parts = [{"text": "ලේකම්", "target": "செயலாளர்", "table": "components"}]
    record.entities[0] = record.entities[0].model_copy(update={"parts": parts})
    out = add_stem_matches(record, index).entities[0]
    assert out.target is None and out.match is None and out.parts == parts
