import json

from mats_stod.ner.components import ComponentIndex, add_parts, load_component_index
from mats_stod.ner.models import Entity, NerRecord, parts_with_gaps
from mats_stod.prompts.registry import render

LISTED = {"විශ්වවිද්‍යාලය": "பல்கலைக்கழகம்", "ලේකම්": "செயலாளர்",
          "ලේකම් කාර්යාලය": "செயலகம்", "අධිකාරිය": "அதிகாரசபை",
          "අධිකාරි": "அத்தியட்சகர்"}
INDEX = ComponentIndex(LISTED, {"ගණන් කාර්යාලය": "கணக்கு அலுவலகம்", "නිලධාරි": "பொறுப்பாளர்"},
                       {"මොරටුව": "மொரட்டுவை"}, "si")


def terms(text, label="ORG"):
    return [p["target"] for p in INDEX.parts(text, label)]


def test_place_and_institution_word():
    assert terms("මොරටුව විශ්වවිද්‍යාලයේ") == ["மொரட்டுவை", "பல்கலைக்கழகம்"]


def test_longest_part_wins_with_case_ending():
    assert terms("දිසා ලේකම් කාර්යාලයේ") == ["செயலகம்"]


def test_persons_and_single_words_get_no_parts():
    assert terms("මොරටුව විශ්වවිද්‍යාලය", "PER") == []
    assert terms("මොරටුව") == []


def test_place_only_as_first_part_and_official_only_as_phrase():
    assert terms("නව මොරටුව") == []
    assert terms("නව නිලධාරි") == []
    assert terms("නව ගණන් කාර්යාලය") == []
    assert terms("මොරටුව ගණන් කාර්යාලය") == ["மொரட்டுவை", "கணக்கு அலுவலகம்"]


def test_stem_shared_by_two_terms_needs_exact_form():
    assert terms("මාර්ග අධිකාරිය") == ["அதிகாரசபை"]
    assert terms("මාර්ග අධිකාරියට") == []


def test_phrase_does_not_cross_punctuation():
    assert terms("දිසා ලේකම්, කාර්යාලය") == ["செயலாளர்"]


def test_place_terms_first_spelling_and_same_length(tmp_path):
    def table(name, rows):
        path = tmp_path / name
        path.write_text(json.dumps([{"si": s, "ta": t} for s, t in rows]), encoding="utf-8")
        return str(path)

    index = load_component_index(
        table("c.json", [("සභාව", "சபை")]),
        (table("o.json", [("ගණන් කාර්යාලය", "கணக்கு அலுவலகம்")]),
         table("p.json", [("මොරටුව", "மொரட்டுவை"), ("මොරටුව", "மொறட்டுவ"),
                          ("වී සි පාර", "வீதி")])), "si", "ta")
    assert index.places == {"මොරටුව": "மொரட்டுவை"}


def test_add_parts_only_where_whole_entity_has_no_term():
    def entity(text, target=None):
        return Entity(text=text, label="ORG", char_start=0, char_end=len(text), score=1.0,
                      target=target)

    record = NerRecord(seg_id="s", model_fingerprint="m", entities=[
        entity("මොරටුව විශ්වවිද්‍යාලය"), entity("ලේකම් කාර්යාලය", "செயலகம்"), entity("නව")])
    payload = add_parts(record, INDEX).prompt_payload()
    assert [p["target"] for p in payload[0]["parts"]] == ["மொரட்டுவை", "பல்கலைக்கழகம்"]
    assert payload[1]["target"] == "செயலகம்" and "parts" not in payload[1]
    assert set(payload[2]) == {"text", "type"}


def test_prompt_is_unchanged_without_parts():
    values = dict(source_lang="Sinhala", target_lang="Tamil", segment="x", linebreak_token="<br>",
                  context_block="", ner_block='[{"text": "a", "type": "LOCATION"}]')
    old = render("translate/v4_few_shot_ner", **values)
    assert render("translate/v6_few_shot_ner_parts", **values) == old
    values["ner_block"] = '[{"text": "a", "type": "LOCATION", "parts": []}]'
    assert "together make up the whole entity" in render("translate/v6_few_shot_ner_parts", **values)


def test_words_without_a_term_are_listed_for_the_prompt():
    text = "ජාතික සංවාද අමාත්‍යාංශය,"
    parts = [{"text": "ජාතික", "target": "தேசிய", "table": "components"},
             {"text": "අමාත්‍යාංශය", "target": "அமைச்சு", "table": "components"}]
    assert parts_with_gaps(text, parts) == [
        {"text": "ජාතික", "target": "தேசிய"}, {"text": "සංවාද"},
        {"text": "අමාත්‍යාංශය", "target": "அமைச்சு"}]
