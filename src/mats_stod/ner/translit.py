"""Rough character transliteration between Sinhala and Tamil script.

Used only to compare a source-language entity with a reference entity in the
other script when aligning entities for NET evaluation (e.g. ගංකන්ද vs கங்கந்த).
It is a deterministic letter map, not a translation or a correct romanisation.
"""

from __future__ import annotations

import unicodedata

_SI_TO_TA = {
    # independent vowels
    "අ": "அ", "ආ": "ஆ", "ඇ": "அ", "ඈ": "ஆ", "ඉ": "இ", "ඊ": "ஈ", "උ": "உ", "ඌ": "ஊ",
    "එ": "எ", "ඒ": "ஏ", "ඓ": "ஐ", "ඔ": "ஒ", "ඕ": "ஓ", "ඖ": "ஔ", "ඍ": "இரு",
    # consonants (aspirated and voiced collapse onto the single Tamil letter)
    "ක": "க", "ඛ": "க", "ග": "க", "ඝ": "க", "ඞ": "ங", "ඟ": "ங்க",
    "ච": "ச", "ඡ": "ச", "ජ": "ஜ", "ඣ": "ஜ", "ඤ": "ஞ", "ඥ": "ஞ",
    "ට": "ட", "ඨ": "ட", "ඩ": "ட", "ඪ": "ட", "ණ": "ண", "ඬ": "ண்ட",
    "ත": "த", "ථ": "த", "ද": "த", "ධ": "த", "න": "ந", "ඳ": "ந்த",
    "ප": "ப", "ඵ": "ப", "බ": "ப", "භ": "ப", "ම": "ம", "ඹ": "ம்ப",
    "ය": "ய", "ර": "ர", "ල": "ல", "ව": "வ", "ශ": "ஷ", "ෂ": "ஷ", "ස": "ச", "හ": "ஹ",
    "ළ": "ள", "ෆ": "ப",
    # dependent vowel signs, virama, anusvara, visarga
    "ා": "ா", "ැ": "ெ", "ෑ": "ே", "ි": "ி", "ී": "ீ", "ු": "ு", "ූ": "ூ", "ෘ": "ிரு",
    "ෙ": "ெ", "ේ": "ே", "ෛ": "ை", "ො": "ொ", "ෝ": "ோ", "ෞ": "ௌ", "්": "்",
    "ං": "ம்", "ඃ": "ஃ",
}

_TA_TO_SI = {
    "அ": "අ", "ஆ": "ආ", "இ": "ඉ", "ஈ": "ඊ", "உ": "උ", "ஊ": "ඌ", "எ": "එ", "ஏ": "ඒ",
    "ஐ": "ඓ", "ஒ": "ඔ", "ஓ": "ඕ", "ஔ": "ඖ",
    "க": "ක", "ங": "ඞ", "ச": "ච", "ஞ": "ඤ", "ட": "ට", "ண": "ණ", "த": "ත", "ந": "න",
    "ப": "ප", "ம": "ම", "ய": "ය", "ர": "ර", "ல": "ල", "வ": "ව", "ழ": "ළ", "ள": "ළ",
    "ற": "ර", "ன": "න", "ஜ": "ජ", "ஷ": "ෂ", "ஸ": "ස", "ஹ": "හ", "ஶ": "ශ",
    "ா": "ා", "ி": "ි", "ீ": "ී", "ு": "ු", "ூ": "ූ", "ெ": "ෙ", "ே": "ේ", "ை": "ෛ",
    "ொ": "ො", "ோ": "ෝ", "ௌ": "ෞ", "்": "්", "ஃ": "ඃ",
}

_INVISIBLE = dict.fromkeys(map(ord, "​‌‍﻿"), None)


#: Letters that sound alike and that a letter map cannot tell apart; folded to one
#: letter before comparing a transliteration with a reference entity.
_FOLD = str.maketrans({
    "ன": "ந", "ண": "ந", "ள": "ல", "ழ": "ல", "ற": "ர", "ஷ": "ச", "ஸ": "ச", "ஜ": "ச",
    "ஶ": "ச", "ஹ": "க",
    "ණ": "න", "ළ": "ල", "ශ": "ස", "ෂ": "ස", "ඛ": "ක", "ග": "ක", "ඝ": "ක", "ජ": "ච",
    "ඡ": "ච", "ඨ": "ට", "ඩ": "ට", "ඪ": "ට", "ථ": "ත", "ද": "ත", "ධ": "ත", "ඵ": "ප",
    "බ": "ප", "භ": "ප", "හ": "ක",
})


def fold(text: str) -> str:
    """Collapse similar-sounding letters (for alignment comparisons only)."""
    return text.translate(_FOLD)


def transliterate(text: str, source: str, target: str) -> str:
    """Map Sinhala letters to Tamil or Tamil to Sinhala; other characters pass through."""
    if source == target:
        return text
    if (source, target) == ("si", "ta"):
        table = _SI_TO_TA
    elif (source, target) == ("ta", "si"):
        table = _TA_TO_SI
    else:
        raise ValueError(f"unsupported transliteration {source}->{target}")
    text = unicodedata.normalize("NFC", text).translate(_INVISIBLE)
    return unicodedata.normalize("NFC", "".join(table.get(ch, ch) for ch in text))
