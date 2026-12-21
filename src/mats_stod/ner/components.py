"""Component-wise entity lookup: terms for the parts of an entity whose whole is not found.

"University of Moratuwa" is in no table, but "Moratuwa" is in the address table and
"university" in a small checked list. Parts are hints for the translation prompt; they are
never joined here, because the joined form needs case endings.

Sources, longest part first (the checked list wins on equal length):
  - the checked list: any position, case endings ignored
  - the first table (official terms): only phrases of two or more words, and not right after an
    unknown word, which may belong to the phrase ("architecture faculty" / "science faculty")
  - the other tables (places): only the first part of the entity. The first row's term is used
    (as in the whole-entity lookup), only when it has as many words as the key and at least
    half of the key's rows are spellings of it
Persons are skipped: initials and surnames match unrelated place names.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from .models import NerRecord
from .normalize import clean, normalized_words
from .table import load_entity_table

_TOKEN = re.compile(r"[^\s,.;:()/\-'\"“”‘’]+")
#: Two terms this similar (0-1) count as spellings of the same place.
_SAME_PLACE = 0.6


def _visible(term: str) -> str:
    return term.replace("\u200b", "").strip()


class ComponentIndex:
    def __init__(self, components: dict[str, str], official: dict[str, str],
                 places: dict[str, str], lang: str) -> None:
        self.lang = lang
        self.listed = {clean(k): _visible(v) for k, v in components.items()}
        stems: dict[str, set[str]] = defaultdict(set)
        for key, term in self.listed.items():
            stems[self._stem(key)].add(term)
        # A stem shared by different terms (superintendent / authority) is not used.
        self.stems = {k: next(iter(v)) for k, v in stems.items() if len(v) == 1}
        self.official: dict[str, str] = {}
        for key, term in official.items():
            k = clean(key)
            if len(k.split()) > 1 and not set(term) & set(",(") and not set(key) & set(",("):
                self.official.setdefault(k, _visible(term))
        self.places = places

    def _stem(self, text: str) -> str:
        return " ".join(normalized_words(text, (), self.lang))

    def _find(self, phrase: str, first: bool, after_unknown: bool) -> tuple[str, str] | None:
        key = clean(phrase)
        term = self.listed.get(key) or self.stems.get(self._stem(key))
        if term:
            return term, "components"
        if key in self.official and not after_unknown:
            return self.official[key], "official"
        if first and key in self.places:
            return self.places[key], "places"
        return None

    def parts(self, text: str, label: str) -> list[dict[str, str]]:
        """[{"text", "target", "table"}] in order of appearance; empty when nothing is known."""
        if label == "PER":
            return []
        tokens = list(_TOKEN.finditer(text))
        if len(tokens) < 2:
            return []
        found: list[dict[str, str]] = []
        i = 0
        unknown = False  # the word just before position i had no term
        while i < len(tokens):
            for j in range(len(tokens), i, -1):
                # A phrase never runs across a comma, bracket or other punctuation.
                if any(text[a.end():b.start()].strip()
                       for a, b in zip(tokens[i:j], tokens[i + 1:j], strict=False)):
                    continue
                phrase = text[tokens[i].start():tokens[j - 1].end()]
                hit = self._find(phrase, first=i == 0, after_unknown=unknown)
                if hit:
                    found.append({"text": phrase, "target": hit[0], "table": hit[1]})
                    i = j
                    unknown = False
                    break
            else:
                i += 1
                unknown = True
        return found


def add_parts(record: NerRecord, index: ComponentIndex) -> NerRecord:
    """Give every entity without a whole-entity term its parts; nothing else changes."""
    started = time.perf_counter()
    entities = [
        e if e.target is not None
        else e.model_copy(update={"parts": index.parts(e.text, e.label) or None})
        for e in record.entities
    ]
    seconds = time.perf_counter() - started
    return record.model_copy(update={
        "entities": entities, "lookup_latency_s": round(record.lookup_latency_s + seconds, 6)})


def _clear_places(paths: tuple[str, ...], source: str, target: str) -> dict[str, str]:
    terms: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        for row in json.loads(Path(path).read_text(encoding="utf-8")):
            key, term = clean(str(row[source])), _visible(str(row[target]))
            if key and term:
                terms[key].append(term)
    places = {}
    for key, found in terms.items():
        term = found[0]
        if len(key) <= 2 or len(term.split()) != len(key.split()):
            continue
        same = sum(SequenceMatcher(None, term, t).ratio() >= _SAME_PLACE for t in found)
        if same * 2 >= len(found):
            places[key] = term
    return places


@lru_cache(maxsize=4)
def load_component_index(component_table: str, entity_tables: tuple[str, ...],
                         source: str, target: str) -> ComponentIndex:
    """`entity_tables`: the official table first, then the place tables."""
    return ComponentIndex(
        load_entity_table(component_table, source, target),
        load_entity_table(entity_tables[0], source, target) if entity_tables else {},
        _clear_places(entity_tables[1:], source, target), source)
