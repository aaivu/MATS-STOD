"""Entity-string normalisation for Named Entity Translation (NET) evaluation.

Used to compare a reference entity with the generated translation at the
"normalised" matching level: invisible characters, punctuation, accepted
spelling variants and grammatical case endings are neutralised, so that
"திணைக்களம்" and "திணைக்களத்திற்கு" (department / to the department) compare equal.

The suffix lists are deliberately short and cover the common case endings in
official letters; they normalise for comparison only and are not a stemmer.
"""

from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path

#: Zero-width and soft-hyphen characters that vary between typists.
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

#: Surface forms of Tamil case endings as they appear after a stem, longest first.
TAMIL_SUFFIXES = sorted([
    "த்திலிருந்து", "ிலிருந்து", "இலிருந்து", "த்திற்கான", "த்திற்கு", "த்தினால்", "த்துடன்",
    "த்தினது", "த்தின்", "த்தில்", "த்தை", "த்து", "ுக்கான", "க்கான", "ிற்கு", "ற்கு",
    "ுக்கு", "க்கு", "ுடன்", "உடன்", "ிடம்", "இடம்", "ினால்", "ால்", "ில்", "இல்",
    "ின்", "இன்", "ினது", "ாக", "ஆக", "ை", "ஐ",
], key=len, reverse=True)

#: Surface forms of Sinhala case/definiteness endings, longest first.
SINHALA_SUFFIXES = sorted([
    "යන්ගේ", "වලින්", "වලට", "වල", "යෙන්", "යේ", "ගේ", "ින්", "ෙන්", "ට", "හි", "ේ",
], key=len, reverse=True)

_TAMIL_SIGNS = {chr(c) for c in range(0x0BBE, 0x0BCE)}  # vowel signs and virama
_SINHALA_SIGNS = {chr(c) for c in range(0x0DCA, 0x0DE0)} | {"ං", "ඃ"}
_MIN_STEM = 2


def script_of(text: str) -> str | None:
    """'ta', 'si' or None, by the first Tamil or Sinhala letter in the text."""
    for ch in text:
        if "஀" <= ch <= "௿":
            return "ta"
        if "඀" <= ch <= "෿":
            return "si"
    return None


def clean(text: str) -> str:
    """NFC, no invisible characters, punctuation and symbols replaced by spaces, single spaces."""
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    out = []
    for ch in text:
        category = unicodedata.category(ch)
        out.append(" " if category[0] in "PSZ" else ch)
    return " ".join("".join(out).split())


def stem(word: str, lang: str | None = None, case_endings: bool = True) -> str:
    """Strip one case ending, then a final definiteness marker or vowel sign.
    `case_endings=False` keeps case endings: for dictionary forms such as table keys, where a
    place name can end like a case ending (පළාතොට, not පළාත + ට)."""
    lang = lang or script_of(word)
    if lang == "ta":
        suffixes, signs = TAMIL_SUFFIXES, _TAMIL_SIGNS
    elif lang == "si":
        suffixes, signs = SINHALA_SUFFIXES, _SINHALA_SIGNS
    else:
        return word.lower()
    for suffix in suffixes if case_endings else ():
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_STEM:
            word = word[: -len(suffix)]
            break
    if lang == "ta" and word.endswith("ம்") and len(word) - 2 >= _MIN_STEM:
        word = word[:-2]
    if lang == "si" and word[-1:] in ("ය", "ව") and len(word) - 1 >= _MIN_STEM:
        word = word[:-1]
    while len(word) > _MIN_STEM and word[-1] in signs:
        word = word[:-1]
    return word


@lru_cache(maxsize=4)
def load_variants(path: str | None) -> tuple[tuple[str, str], ...]:
    """Accepted spelling variants: JSON {"pairs": [[variant, canonical], ...]}."""
    if not path or not Path(path).is_file():
        return ()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = []
    for variant, canonical in data.get("pairs", []):
        v, c = clean(variant), clean(canonical)
        if v and c and v != c:
            pairs.append((v, c))
    # Longest variant first, so a longer form is not broken by a shorter one inside it.
    return tuple(sorted(pairs, key=lambda p: len(p[0]), reverse=True))


def apply_variants(text: str, variants: tuple[tuple[str, str], ...]) -> str:
    padded = f" {text} "
    for variant, canonical in variants:
        padded = padded.replace(f" {variant} ", f" {canonical} ")
    return padded.strip()


def normalized_words(text: str, variants: tuple[tuple[str, str], ...] = (),
                     lang: str | None = None) -> list[str]:
    """Words of `text` after cleaning, variant mapping and stemming."""
    cleaned = apply_variants(clean(text), variants)
    return [stem(w, lang) for w in cleaned.split()]
