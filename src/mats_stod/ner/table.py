"""Sinhala-Tamil named-entity table: exact source text -> approved Tamil term.

Accepted formats:
  - JSON list of objects with keys `si` and `ta` (extra keys such as `id` are ignored)
  - CSV with a header row containing columns `si` and `ta`
"""

from __future__ import annotations

import csv
import json
import unicodedata
from functools import lru_cache
from pathlib import Path

from .tagger import NerModelError

#: Punctuation the tagger often includes at the end of an entity, e.g. "රාජගිරිය."
_TRAILING = ".,:;()'\"“”‘’"


def normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def lookup_term(table: dict[str, str], text: str) -> str | None:
    """Exact match on the normalised text, then the same text without trailing punctuation."""
    key = normalize_text(text)
    if key in table:
        return table[key]
    stripped = key.rstrip(_TRAILING).strip()
    return table.get(stripped) if stripped else None


class EntityIndex:
    """Several entity tables merged into one dict. The first table that has a key wins,
    and the name of that table (its file stem) is kept as provenance."""

    def __init__(self, tables: list[tuple[str, dict[str, str]]]) -> None:
        self.terms: dict[str, str] = {}
        self.sources: dict[str, str] = {}
        for name, table in tables:
            for key, term in table.items():
                if key not in self.terms:
                    self.terms[key] = term
                    self.sources[key] = name

    def lookup(self, text: str) -> tuple[str, str] | None:
        """(term, table name), using the same rule as `lookup_term`."""
        key = normalize_text(text)
        if key not in self.terms:
            key = key.rstrip(_TRAILING).strip()
            if not key or key not in self.terms:
                return None
        return self.terms[key], self.sources[key]


def entity_table_paths(value: str | list[str] | None) -> list[str]:
    if not value:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


@lru_cache(maxsize=4)
def load_entity_index(paths: tuple[str, ...], source: str = "si", target: str = "ta") -> EntityIndex:
    return EntityIndex([(Path(p).stem, load_entity_table(p, source, target)) for p in paths])


@lru_cache(maxsize=8)
def load_entity_table(path: str, source: str = "si", target: str = "ta") -> dict[str, str]:
    """Map source-language entity text to its target-language term.

    Each row holds both languages, so one file serves either direction: `source` and
    `target` are the language codes ("si" or "ta") whose columns are used.
    """
    file = Path(path)
    if not file.is_file():
        raise NerModelError(f"NER entity table not found: {file}")
    pairs: list[tuple[str, str]] = []
    if file.suffix.lower() == ".csv":
        with file.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            columns = {name.lower(): name for name in (reader.fieldnames or [])}
            if source not in columns or target not in columns:
                raise NerModelError(f"Entity table needs columns {source} and {target}: {file}")
            for row in reader:
                pairs.append((row[columns[source]], row[columns[target]]))
    else:
        for item in json.loads(file.read_text(encoding="utf-8")):
            pairs.append((str(item[source]), str(item[target])))

    table: dict[str, str] = {}
    for src, tgt in pairs:
        src_key, tgt_value = normalize_text(src), normalize_text(tgt)
        if src_key and tgt_value:
            table.setdefault(src_key, tgt_value)  # first occurrence wins
    if not table:
        raise NerModelError(f"Entity table has no usable rows for {source}->{target}: {file}")
    return table
