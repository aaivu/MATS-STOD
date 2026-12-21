"""Entity lookup over several tables: priority order, provenance and timing."""

from __future__ import annotations

import json

from mats_stod.ner.table import (EntityIndex, entity_table_paths, load_entity_index,
                                 load_entity_table)


def _write(path, rows):
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_first_table_wins_and_keeps_provenance(tmp_path):
    first = _write(tmp_path / "official.json", [{"si": "පාර්ලිමේන්තුව", "ta": "பாராளுமன்றம்"}])
    second = _write(tmp_path / "places.json", [{"si": "පාර්ලිමේන්තුව", "ta": "WRONG"},
                                               {"si": "වවුනියාව", "ta": "வவுனியா"}])
    index = load_entity_index((first, second), "si", "ta")
    assert index.lookup("පාර්ලිමේන්තුව") == ("பாராளுமன்றம்", "official")
    assert index.lookup("වවුනියාව") == ("வவுனியா", "places")
    assert index.lookup("කොළඹ") is None


def test_trailing_punctuation_is_stripped():
    index = EntityIndex([("t", {"රාජගිරිය": "ராஜகிரிய"})])
    assert index.lookup("රාජගිරිය.") == ("ராஜகிரிய", "t")


def test_reverse_direction_uses_other_columns(tmp_path):
    path = _write(tmp_path / "t.json", [{"si": "වවුනියාව", "ta": "வவுனியா"}])
    assert load_entity_table(path, "ta", "si") == {"வவுனியா": "වවුනියාව"}


def test_single_string_config_still_works():
    assert entity_table_paths("data/a.json") == ["data/a.json"]
    assert entity_table_paths(["a.json", "b.json"]) == ["a.json", "b.json"]
    assert entity_table_paths(None) == []
