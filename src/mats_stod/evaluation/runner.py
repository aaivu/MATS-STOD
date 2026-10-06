"""One evaluation entry point shared by translation, comparison and saved runs."""

from __future__ import annotations

import hashlib
import importlib.util
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from ..config import EvaluationSettings
from .comet_metric import CometMetric, score_documents
from .metrics import CorpusScore, DocScore, score_corpus, score_document
from .xcomet_metric import XCometMetric, score_documents_xcomet

METRICS = {"chrf": "chrF++", "bleu": "BLEU", "comet": "COMET", "xcomet": "xCOMET"}


@dataclass(frozen=True)
class EvaluationDocument:
    doc_id: str
    hypothesis: str
    reference: str | None
    source: str | None = None


@dataclass
class MetricResult:
    """Common result for score-only and explainable learned adapters."""

    scores: list[float]
    spans: list[list[dict[str, Any]] | None] | None = None


@dataclass
class EvaluationResult:
    documents: list[DocScore] = field(default_factory=list)
    corpus: CorpusScore | None = None
    statuses: dict[str, dict[str, Any]] = field(default_factory=dict)
    error_spans: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    inputs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(item["status"] == "failed" for item in self.statuses.values())

    def report_extra(self) -> dict[str, Any]:
        return {"evaluation_status": self.statuses, "evaluation_inputs": self.inputs,
                "xcomet_error_spans": self.error_spans or None}


def requirements(settings: EvaluationSettings) -> list[str]:
    """Local checks only: no model imports, initialization or network access."""
    issues = []
    if settings.comet_enabled or settings.xcomet_enabled:
        if importlib.util.find_spec("comet") is None:
            issues.append("Missing comet dependency: uv sync --dev --extra gemini --extra comet")
    if settings.xcomet_enabled and "lite" in settings.xcomet_model.lower():
        if not (Path(settings.xcomet_lite_repo) / "xcomet/deberta_encoder.py").is_file():
            issues.append(f"Missing XCOMET-lite code at {settings.xcomet_lite_repo}")
    return issues


def _learned(
    name: str, docs: list[EvaluationDocument], settings: EvaluationSettings,
) -> MetricResult:
    sources = [d.source for d in docs]
    hyps = [d.hypothesis for d in docs]
    refs = [d.reference for d in docs]
    if name == "comet":
        metric = CometMetric(settings.comet_model, settings.comet_batch_size, settings.comet_gpus)
        return MetricResult(score_documents(metric, sources, hyps, refs))
    metric = XCometMetric(settings.xcomet_model, settings.xcomet_batch_size,
                         settings.xcomet_gpus, settings.xcomet_lite_repo)
    results = score_documents_xcomet(metric, sources, hyps, refs)
    return MetricResult([score for score, _ in results], [spans for _, spans in results])


def evaluate_documents(
    documents: list[EvaluationDocument], settings: EvaluationSettings, *,
    skip: bool = False, dry_run: bool = False,
) -> EvaluationResult:
    """Evaluate enabled metrics independently; retain successful scores on failure."""
    if len({d.doc_id for d in documents}) != len(documents):
        raise ValueError("duplicate evaluation document IDs")
    result = EvaluationResult()
    eligible = [d for d in documents if d.reference is not None]
    for doc in documents:
        hashes = {key: hashlib.sha256(value.encode("utf-8")).hexdigest()
                  if value is not None else None
                  for key, value in {"source": doc.source, "hypothesis": doc.hypothesis,
                                     "reference": doc.reference}.items()}
        result.inputs.append({"doc_id": doc.doc_id, "sha256": hashes,
                              "reference_available": doc.reference is not None})
    active = not skip and not dry_run and any(
        getattr(settings, f"{name}_enabled") for name in METRICS
    )
    if active and eligible:
        result.documents = [DocScore(d.doc_id, None, None, len(d.hypothesis.strip()),
                                     len(d.reference.strip())) for d in eligible]
        result.corpus = CorpusScore(None, None, len(eligible))
    for name in METRICS:
        status = {"status": "disabled", "n_docs": 0,
                  "skipped_documents": [d.doc_id for d in documents if d.reference is None]}
        result.statuses[name] = status
        if not getattr(settings, f"{name}_enabled"):
            continue
        if name in {"comet", "xcomet"}:
            status["model"] = getattr(settings, f"{name}_model")
            status["scoring_units"] = "equal paragraph counts; otherwise whole document"
            status["aggregation"] = "mean of document means"
        else:
            status["scoring_units"] = "whole documents"
            status["aggregation"] = "corpus statistics"
        if skip or dry_run or not eligible:
            status.update(status="skipped", reason=("evaluation explicitly skipped" if skip else
                          "dry run; no scorers executed" if dry_run else "no references"))
            continue
        missing_sources = [d.doc_id for d in eligible if d.source is None]
        if name in {"comet", "xcomet"} and missing_sources:
            status.update(status="failed", reason=f"Missing source text: {missing_sources}")
            continue
        try:
            if name in {"chrf", "bleu"}:
                only = settings.model_copy(update={"chrf_enabled": name == "chrf",
                                                  "bleu_enabled": name == "bleu"})
                scores = [getattr(score_document(d.doc_id, d.hypothesis, d.reference, only), name)
                          for d in eligible]
                corpus = score_corpus([d.hypothesis for d in eligible],
                                      [d.reference for d in eligible], only)
                for doc, score in zip(result.documents, scores, strict=True):
                    setattr(doc, name, score)
                setattr(result.corpus, name, getattr(corpus, name))
            else:
                learned = _learned(name, eligible, settings)
                if len(learned.scores) != len(eligible) or any(
                    not math.isfinite(score) for score in learned.scores
                ):
                    raise ValueError("model returned missing or non-finite scores")
                if learned.spans is not None and len(learned.spans) != len(eligible):
                    raise ValueError("model returned misaligned error spans")
                aligned = zip(result.documents, learned.scores, strict=True)
                for i, (doc, score) in enumerate(aligned):
                    doc.extra[name] = score
                    spans = learned.spans[i] if learned.spans is not None else None
                    if spans is not None:
                        result.error_spans[doc.doc_id] = spans
                        for severity in ("minor", "major", "critical"):
                            doc.extra[f"xcomet_{severity}"] = sum(
                                s["severity"] == severity for s in spans
                            )
                result.corpus.extra[name] = round(mean(learned.scores), 4)
            status.update(status="completed", n_docs=len(eligible))
        except Exception as exc:  # retain other metrics and expose failure to the CLI
            if name in {"comet", "xcomet"}:
                for doc in result.documents:
                    for key in list(doc.extra):
                        if key == name or key.startswith(f"{name}_"):
                            del doc.extra[key]
                result.corpus.extra.pop(name, None)
                if name == "xcomet":
                    result.error_spans.clear()
            status.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    return result
