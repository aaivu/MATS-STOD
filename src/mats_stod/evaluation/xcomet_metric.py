"""xCOMET, an optional explainable learned metric (needs the `comet` extra).

Like COMET it scores source, hypothesis and reference, but it also returns the
error spans it found, each with a severity (minor, major or critical).

Scores one number per document: the mean xCOMET score over paragraphs when the
source, hypothesis and reference have the same number of paragraphs, otherwise
over the whole document as a single unit. Error spans are kept per document,
tagged with the paragraph (unit) they belong to; their offsets refer to that
unit's hypothesis text.

The models are gated on Hugging Face: accept the licence on the model page and
log in with `hf auth login` before the first download.
"""

from __future__ import annotations

from statistics import mean
from typing import Any

from .comet_metric import paragraph_units

_SEVERITIES = ("minor", "major", "critical")


class XCometMetric:
    """Scores units and returns (scores, error_spans) for each unit."""

    name = "xcomet"

    def __init__(
        self,
        model_name: str = "Unbabel/XCOMET-XL",
        batch_size: int = 4,
        gpus: int = 0,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.gpus = gpus  # 0 = CPU
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from comet import download_model, load_from_checkpoint
            except ModuleNotFoundError as exc:
                if exc.name != "comet":
                    raise
                raise RuntimeError(
                    "COMET is not installed. Run: uv sync --dev --extra gemini --extra comet"
                ) from exc
            try:
                path = download_model(self.model_name)
            except Exception as exc:  # noqa: BLE001 - add a hint, then re-raise
                text = str(exc).lower()
                if any(w in text for w in ("401", "403", "gated", "restricted", "log in", "token")):
                    raise RuntimeError(
                        f"{self.model_name} is a gated model. Accept its licence on its "
                        "Hugging Face page, then log in with: hf auth login"
                    ) from exc
                raise
            self._model = load_from_checkpoint(path)
        return self._model

    def score(
        self, sources: list[str], hypotheses: list[str], references: list[str]
    ) -> tuple[list[float], list[list[dict[str, Any]]]]:
        data = [
            {"src": s, "mt": h, "ref": r}
            for s, h, r in zip(sources, hypotheses, references, strict=True)
        ]
        output = self._load().predict(
            data, batch_size=self.batch_size, gpus=self.gpus, progress_bar=False
        )
        scores = [float(x) for x in output.scores]
        raw = getattr(getattr(output, "metadata", None), "error_spans", None) or []
        spans = [[_clean_span(s) for s in unit] for unit in raw]
        while len(spans) < len(scores):  # a unit with no spans may be missing
            spans.append([])
        return scores, spans


def _clean_span(span: dict[str, Any]) -> dict[str, Any]:
    """Plain, JSON-safe copy of one error span."""
    return {
        "text": str(span.get("text", "")),
        "severity": str(span.get("severity", "")).lower(),
        "start": int(span.get("start", 0)),
        "end": int(span.get("end", 0)),
        "confidence": round(float(span.get("confidence", 0.0)), 4),
    }


def score_documents_xcomet(
    metric: Any,
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
) -> list[tuple[float, list[dict[str, Any]]]]:
    """For each document: (mean score, error spans tagged with their unit)."""
    units_s: list[str] = []
    units_h: list[str] = []
    units_r: list[str] = []
    owner: list[tuple[int, int]] = []  # (document index, unit index in document)
    for i, (s, h, r) in enumerate(zip(sources, hypotheses, references, strict=True)):
        us, uh, ur = paragraph_units(s, h, r)
        units_s += us
        units_h += uh
        units_r += ur
        owner += [(i, j) for j in range(len(us))]

    scores, spans = metric.score(units_s, units_h, units_r)
    per_doc_scores: list[list[float]] = [[] for _ in sources]
    per_doc_spans: list[list[dict[str, Any]]] = [[] for _ in sources]
    for (i, j), sc, unit_spans in zip(owner, scores, spans, strict=True):
        per_doc_scores[i].append(sc)
        per_doc_spans[i] += [{"unit": j, **s} for s in unit_spans]
    return [
        (round(mean(sc), 4), sp) for sc, sp in zip(per_doc_scores, per_doc_spans, strict=True)
    ]


def add_xcomet(
    doc_scores: list[Any],
    corpus: Any,
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
    metric: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Store xCOMET numbers in DocScore.extra and CorpusScore.extra.

    Keys: "xcomet" (score) and "xcomet_minor", "xcomet_major", "xcomet_critical"
    (span counts, per document only). Returns the error spans by doc_id.
    """
    results = score_documents_xcomet(metric, sources, hypotheses, references)
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for doc, (score, spans) in zip(doc_scores, results, strict=True):
        doc.extra["xcomet"] = score
        for sev in _SEVERITIES:
            doc.extra[f"xcomet_{sev}"] = sum(1 for s in spans if s["severity"] == sev)
        by_doc[doc.doc_id] = spans
    corpus.extra["xcomet"] = round(mean(score for score, _ in results), 4)
    return by_doc


def add_xcomet_if_enabled(
    evaluation: Any,
    doc_scores: list[Any],
    corpus: Any,
    sources: list[str],
    hypotheses: list[str],
    references: list[str],
) -> dict[str, list[dict[str, Any]]] | None:
    """No-op (returns None) unless evaluation.xcomet_enabled is true."""
    if not getattr(evaluation, "xcomet_enabled", False):
        return None
    metric = XCometMetric(
        evaluation.xcomet_model, evaluation.xcomet_batch_size, evaluation.xcomet_gpus
    )
    return add_xcomet(doc_scores, corpus, sources, hypotheses, references, metric)