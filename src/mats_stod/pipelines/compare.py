"""Score and tabulate the configured baseline or raw-context condition."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver

from ..config import Settings
from ..evaluation.report import _table, models_used, write_report
from ..evaluation.runner import EvaluationDocument, evaluate_documents
from ..io.parallel import DocPair
from ..io.runs import RunDir
from ..llm.client import CachedLLM
from ..llm.ledger import CallLedger
from ..prompts.registry import prompt_text
from .dag_translate import (
    checkpoint_path,
    strategy_name,
    translate_document,
    write_document_artifacts,
)


@dataclass
class ConditionResult:
    name: str
    chrf: float | None
    bleu: float | None
    n_docs: int
    calls: int
    cache_hits: int
    tokens_in: int
    tokens_out: int
    latency_s: float
    flagged_segments: int
    comet: float | None = None
    xcomet: float | None = None
    llm_judge: float | None = None
    evaluation_status: dict[str, Any] = field(default_factory=dict)
    logical_requests: int = 0
    provider_calls: int = 0
    calls_by_purpose: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def run_condition(
    pairs: list[DocPair],
    settings: Settings,
    llm: CachedLLM,
    run: RunDir,
) -> ConditionResult:
    """Run the configured condition and score completed documents only."""
    # A fresh ledger slice so this condition's counts are attributed correctly
    # even though it shares the run's cache with anything else in the run.
    before = len(llm.ledger.calls)
    requests_before = len(llm.ledger.request_purposes)
    providers_before = len(llm.ledger.provider_purposes)

    condition = strategy_name(settings)
    sub = run.subdir(f"conditions/{condition}")
    cond_run = RunDir(sub, settings, dry_run=run.dry_run)
    if settings.evaluation.llm_judge_enabled:
        version = settings.evaluation.llm_judge_prompt_version
        cond_run.write_text(f"prompts/{version}.jinja", prompt_text(version))

    documents = []
    flagged = 0

    checkpoint_context = (
        nullcontext(None) if condition == "single_llm_document" else
        SqliteSaver.from_conn_string(str(checkpoint_path(cond_run)))
    )
    with checkpoint_context as checkpointer:
        for pair in pairs:
            try:
                result = translate_document(pair, settings, llm, checkpointer,
                                            evaluate=not run.dry_run)
            except Exception as exc:
                cond_run.log("document_failed", doc_id=pair.doc_id,
                             condition=settings.translation.condition,
                             error_type=type(exc).__name__, error=str(exc))
                raise
            write_document_artifacts(cond_run, result, llm.trace)
            documents.append(EvaluationDocument(pair.doc_id, result.output_text,
                                                pair.reference_text, pair.source_text))
            flagged += int(result.stats.get("n_flagged_segments", 0))

    evaluation = evaluate_documents(
        documents,
        settings.evaluation,
        dry_run=run.dry_run,
        llm=llm,
        source_lang=settings.langs.source_name,
        target_lang=settings.langs.target_name,
        trace=llm.trace,
    )
    corpus = evaluation.corpus
    slice_ledger = CallLedger(calls=llm.ledger.calls[before:])
    write_report(cond_run, settings, evaluation.documents, corpus, slice_ledger,
                 extra=evaluation.report_extra())

    return ConditionResult(
        name=condition,
        chrf=corpus.chrf if corpus else None,
        bleu=corpus.bleu if corpus else None,
        n_docs=len(pairs),
        calls=slice_ledger.n_calls,
        cache_hits=slice_ledger.n_cached,
        tokens_in=slice_ledger.tokens_in_total,
        tokens_out=slice_ledger.tokens_out_total,
        latency_s=round(slice_ledger.latency_s_total, 2),
        flagged_segments=flagged,
        comet=corpus.extra.get("comet") if corpus else None,
        xcomet=corpus.extra.get("xcomet") if corpus else None,
        llm_judge=evaluation.statuses["llm_judge"].get("mean_score"),
        evaluation_status=evaluation.statuses,
        logical_requests=len(llm.ledger.request_purposes) - requests_before,
        provider_calls=len(llm.ledger.provider_purposes) - providers_before,
        calls_by_purpose=slice_ledger.by_purpose(),
        notes=[],
    )


def render_comparison(
    results: list[ConditionResult], settings: Settings, model: str | None = None
) -> str:
    rows = [
        [
            r.name,
            r.chrf,
            r.bleu,
            r.comet if r.comet is not None else "",
            r.xcomet if r.xcomet is not None else "",
            r.llm_judge if r.llm_judge is not None else "",
            r.logical_requests,
            r.cache_hits,
            r.provider_calls,
            r.tokens_in,
            r.tokens_out,
            r.latency_s,
            r.flagged_segments,
        ]
        for r in results
    ]
    body = _table(
        [
            "condition",
            "chrF++",
            "BLEU",
            "COMET",
            "xCOMET",
            "LLM judge (1-5)",
            "logical requests",
            "cached",
            "provider calls",
            "tokens in",
            "tokens out",
            "latency s",
            "flagged",
        ],
        rows,
    )
    lines = [
        f"# Condition results ({settings.langs.direction})\n",
        f"Model: {model or settings.llm.model}. "
        f"Prompt: {settings.translation.prompt_version}. "
        f"Documents: {results[0].n_docs if results else 0}.\n",
        body,
    ]
    lines.append("Provider calls count adapter invocations; internal SDK/adapter retries "
                 "are not counted separately.\n")
    for result in results:
        lines.append("\nEvaluation status:\n")
        lines.append(_table(
            ["metric", "status", "documents", "reason"],
            [[name, status["status"], status["n_docs"], status.get("reason", "")]
             for name, status in result.evaluation_status.items()],
        ))
        lines.append(f"\nCompleted calls by purpose: {result.name}\n")
        lines.append(_table(
            ["purpose", "calls", "cache hits", "tokens in", "tokens out"],
            [[purpose, counts["calls"], counts["cached"],
              counts["tokens_in"], counts["tokens_out"]]
             for purpose, counts in sorted(result.calls_by_purpose.items())],
        ))
    notes = [n for r in results for n in r.notes]
    if notes:
        lines.append("\n## Notes\n")
        lines.extend(f"- {n}" for n in dict.fromkeys(notes))
        lines.append("")
    return "\n".join(lines)


def run_comparison(
    pairs: list[DocPair],
    settings: Settings,
    llm: CachedLLM,
    run: RunDir,
) -> dict[str, Any]:
    results = [run_condition(pairs, settings, llm, run)]
    # The model that was actually called, not the one named in config; with
    # `--provider fake` those differ and the table must not claim otherwise.
    model = models_used(llm.ledger)
    payload = {
        "direction": settings.langs.direction,
        "model": model,
        "model_configured": settings.llm.model,
        "n_docs": len(pairs),
        "conditions": [r.__dict__ for r in results],
    }
    run.write_json("comparison.json", payload)
    run.write_text("comparison.md", render_comparison(results, settings, model))
    return payload
