"""Matching rules used by the NET evaluation (scripts/evaluate_net.py)."""

import importlib.util
from pathlib import Path

from mats_stod.ner.normalize import apply_variants, clean, normalized_words, stem
from mats_stod.ner.translit import transliterate

_SPEC = importlib.util.spec_from_file_location(
    "evaluate_net", Path(__file__).resolve().parents[1] / "scripts" / "evaluate_net.py")
net = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(net)


def match(ref, output, variants=(), threshold=70.0, lang="ta", hyp_ents=None):
    return net.match_in_output(ref, output, clean(output).split(),
                               normalized_words(output, variants, lang), variants,
                               threshold, lang, hyp_ents)


def test_clean_removes_invisible_characters_and_punctuation():
    assert clean("ශ්‍රී ලංකාව,") == "ශ්රී ලංකාව"


def test_tamil_case_ending_compares_equal():
    assert stem("திணைக்களம்") == stem("திணைக்களத்திற்கு")


def test_sinhala_case_ending_compares_equal():
    assert stem("දෙපාර්තමේන්තුව") == stem("දෙපාර්තමේන්තුවට")


def test_exact_match():
    assert match("வவுனியா", "வவுனியா மாவட்டம்.")["level"] == "exact"


def test_normalised_match_with_case_ending():
    result = match("அரசகரும மொழிகள் திணைக்களம்",
                   "அரசகரும மொழிகள் திணைக்களத்திற்கு அனுப்பப்பட்டது")
    assert result["level"] == "normalised"


def test_spelling_difference_matches_generated_entity_by_chrf():
    # official-letter-1: reference இராஜகிரிய (tagged MISC), output ராஜகிரிய (tagged LOC).
    result = match("இராஜகிரிய", "புத்கமுவ வீதி,\nராஜகிரிய.",
                   hyp_ents=[{"text": "ராஜகிரிய", "label": "LOC", "pos": 0.04}])
    assert result["level"] == "similarity"
    assert result["via"] == "entity" and result["span"] == "ராஜகிரிய"


def test_similarity_not_blocked_by_different_first_letter():
    result = match("இராஜகிரியா", "ராஜகிரிய.", threshold=50)
    assert result["chrf"] > 50


def test_spelling_variant_counts_as_normalised():
    variants = (("கொழும்பு", "கொழும்பூ"),)
    assert apply_variants("கொழும்பு", variants) == "கொழும்பூ"
    assert match("கொழும்பூ", "கொழும்பு நகரம்", variants)["level"] == "normalised"


def test_unrelated_entity_does_not_match():
    assert match("யாழ்ப்பாணம்", "வவுனியா மாவட்ட செயலகம்")["level"] is None


def test_transliteration_maps_sinhala_to_tamil():
    assert transliterate("ගංකන්ද", "si", "ta") == "கம்கந்த"


def test_alignment_prefers_matching_name_over_distractor():
    src = [{"text": "වවුනියා", "label": "LOC", "pos": 0.1}]
    ref = [{"text": "கொழும்பு", "label": "LOC", "pos": 0.1},
           {"text": "வவுனியா", "label": "LOC", "pos": 0.2}]
    pairs, un_src, un_ref = net.align_source_reference(src, ref, "si", "ta", {}, ())
    assert [(i, j) for i, j, *_ in pairs] == [(0, 1)]
    assert un_src == [] and un_ref == [0]
