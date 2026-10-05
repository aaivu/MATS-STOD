"""xCOMET, an optional explainable learned metric (needs the `comet` extra).

Like COMET it scores source, hypothesis and reference, and it can also return
the error spans it found, each with a severity (minor, major or critical).

Two kinds of model are supported, chosen by the model name:

* xCOMET-lite (a name containing "lite", default `myyycroft/XCOMET-lite`): a small
  distilled model (278M parameters). It is loaded through a class that lives in
  the xCOMET-lite repository, which is not a pip package, so the repository has
  to be cloned once (see `lite_repo`).
* Unbabel/XCOMET-XL or XXL: loaded through comet's own loader. These are gated
  on Hugging Face (accept the licence, then log in) and very large.

Scores one number per document: the mean xCOMET score over paragraphs when the
source, hypothesis and reference have the same number of paragraphs, otherwise
over the whole document as a single unit. Error spans are kept per document,
tagged with the paragraph (unit) they belong to; their offsets refer to that
unit's hypothesis text. If the model returns no span information, only the
score is stored and no error counts are written.
"""

from __future__ import annotations

import sys
from pathlib import Path
from statistics import mean
from typing import Any

from .comet_metric import paragraph_units

_SEVERITIES = ("minor", "major", "critical")
LITE_REPO_URL = "https://github.com/NL2G/xCOMET-lite"


class XCometMetric:
    """Scores units and returns (scores, error_spans) for each unit."""

    name = "xcomet"

    def __init__(
        self,
        model_name: str = "myyycroft/XCOMET-lite",
        batch_size: int = 8,
        gpus: int = 0,
        lite_repo: str = "vendor/xCOMET-lite",
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.gpus = gpus  # 0 = CPU
        self.lite_repo = lite_repo
        self._model: Any = None

    @property
    def is_lite(self) -> bool:
        return "lite" in self.model_name.lower()

    def _load(self) -> Any:
        if self._model is None:
            self._model = self._load_lite() if self.is_lite else self._load_comet()
        return self._model

    @staticmethod
    def _require_comet() -> None:
        try:
            import comet  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name != "comet":
                raise
            raise RuntimeError(
                "COMET is not installed. Run: uv sync --dev --extra gemini --extra comet"
            ) from exc

    def _load_lite(self) -> Any:
        repo = Path(self.lite_repo).expanduser().resolve()
        if not (repo / "xcomet" / "deberta_encoder.py").is_file():
            raise RuntimeError(
                f"xCOMET-lite code not found at {repo}. Clone it from the project root with:\n"
                f"  git clone --depth 1 {LITE_REPO_URL} {self.lite_repo}"
            )
        self._require_comet()
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            from xcomet.deberta_encoder import XCOMETLite
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"Could not import xCOMET-lite from {repo}: missing module {exc.name!r}."
            ) from exc
        return XCOMETLite().from_pretrained(self.model_name)

    def _load_comet(self) -> Any:
        self._require_comet()
        from comet import download_model, load_from_checkpoint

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
        return load_from_checkpoint(path)

    def score(
        self, sources: list[str], hypotheses: list[str], references: list[str]
    ) -> tuple[list[float], list[list[dict[str, Any]]] | None]:
        """Scores per unit, and error spans per unit (None if the model gave none)."""
        data = [
            {"src": s, "mt": h, "ref": r}
            for s, h, r in zip(sources, hypotheses, references, strict=True)
        ]
        output = self._load().predict(
            data, batch_size=self.batch_size, gpus=self.gpus, progress_bar=False
        )
        scores = [float(x) for x in output.scores]
        raw = getattr(getattr(output, "metadata", None), "error_spans", None)
        if raw is None:
            return scores, None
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
) -> list[tuple[float, list[dict[str, Any]] | None]]:
    """For each document: (mean score, error spans tagged with their unit or None)."""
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
    have_spans = spans is not None
    if spans is None:
        spans = [[] for _ in scores]
    per_doc_scores: list[list[float]] = [[] for _ in sources]
    per_doc_spans: list[list[dict[str, Any]]] = [[] for _ in sources]
    for (i, j), sc, unit_spans in zip(owner, scores, spans, strict=True):
        per_doc_scores[i].append(sc)
        per_doc_spans[i] += [{"unit": j, **s} for s in unit_spans]
    return [
        (round(mean(sc), 4), sp if have_spans else None)
        for sc, sp in zip(per_doc_scores, per_doc_spans, strict=True)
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

    Keys: "xcomet" (score) and, when the model returned error spans,
    "xcomet_minor", "xcomet_major", "xcomet_critical" (span counts, per document).
    Returns the error spans by doc_id (empty if the model gave none).
    """
    results = score_documents_xcomet(metric, sources, hypotheses, references)
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for doc, (score, spans) in zip(doc_scores, results, strict=True):
        doc.extra["xcomet"] = score
        if spans is not None:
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
        evaluation.xcomet_model,
        evaluation.xcomet_batch_size,
        evaluation.xcomet_gpus,
        getattr(evaluation, "xcomet_lite_repo", "vendor/xCOMET-lite"),
    )
    return add_xcomet(doc_scores, corpus, sources, hypotheses, references, metric) or None