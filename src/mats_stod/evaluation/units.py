"""Shared paragraph preparation and document aggregation for learned metrics."""

from __future__ import annotations

import re
from statistics import mean

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


def paragraph_units(src: str, hyp: str, ref: str) -> tuple[list[str], list[str], list[str]]:
    """Use equally sized paragraph lists, otherwise a single whole-document unit."""
    s, h, r = [[p.strip() for p in _PARAGRAPH_BREAK.split(t.strip()) if p.strip()]
               for t in (src, hyp, ref)]
    if s and len(s) == len(h) == len(r):
        return s, h, r
    return [src.strip()], [hyp.strip()], [ref.strip()]


def prepare_units(
    sources: list[str], hypotheses: list[str], references: list[str],
) -> tuple[list[str], list[str], list[str], list[tuple[int, int]]]:
    sources_out: list[str] = []
    hypotheses_out: list[str] = []
    references_out: list[str] = []
    owners: list[tuple[int, int]] = []
    for i, (s, h, r) in enumerate(zip(sources, hypotheses, references, strict=True)):
        us, uh, ur = paragraph_units(s, h, r)
        sources_out.extend(us)
        hypotheses_out.extend(uh)
        references_out.extend(ur)
        owners.extend((i, j) for j in range(len(us)))
    return sources_out, hypotheses_out, references_out, owners


def document_means(
    scores: list[float], owners: list[tuple[int, int]], n_docs: int,
) -> list[float]:
    grouped: list[list[float]] = [[] for _ in range(n_docs)]
    for (i, _), score in zip(owners, scores, strict=True):
        grouped[i].append(score)
    return [round(mean(values), 4) for values in grouped]
