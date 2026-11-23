"""Command line interface.

Every command takes `--config`, `--max-docs` and `--dry-run`, because the
token budget is a free trial and a command that cannot be limited or costed
before it runs is a command that will eventually spend the budget by accident.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import typer

from .config import Settings, load_settings
from .evaluation.inputs import directory_inputs, saved_run_inputs
from .evaluation.report import write_report
from .evaluation.runner import (
    METRICS,
    EvaluationDocument,
    EvaluationResult,
    evaluate_documents,
    requirements,
)
from .evaluation.terminology import aggregate_terminology_scores
from .io.env import credential_status, load_env_file
from .io.parallel import (
    TranslationDiscovery,
    discover_translation_inputs,
    load_parallel,
)
from .io.runs import RunDir
from .io.split import create_split, select
from .llm.factory import build_llm
from .llm.probes import ProbeMode, resolve_probe

app = typer.Typer(
    add_completion=False,
    help="MATS-STOD: Sinhala-Tamil official document translation research pipeline.",
)

# Credentials come from the environment; a gitignored .env at the repository
# root is loaded once here so they need not be exported in every terminal.
load_env_file()


def _settings(
    config: str | None,
    experiment: list[str] | None,
    source: str | None,
    target: str | None,
    model: str | None = None,
    provider: str | None = None,
) -> Settings:
    overrides: dict[str, Any] = {}
    if source or target:
        overrides["langs"] = {}
        if source:
            overrides["langs"]["source"] = source
        if target:
            overrides["langs"]["target"] = target
    if model:
        overrides.setdefault("llm", {})["model"] = model
    if provider:
        overrides.setdefault("llm", {})["provider"] = provider
    return load_settings(config, overlays=list(experiment or []), overrides=overrides)


def _load_docs(
    settings: Settings,
    data_dir: str | None,
    portion: str,
    max_docs: int | None,
):
    root = data_dir or settings.paths.parallel
    if not Path(root).exists():
        typer.echo(
            f"No data at {root}. Falling back to the committed samples at "
            f"{settings.paths.samples}.",
            err=True,
        )
        root = settings.paths.samples
    doc_ids = None
    split_path = Path(settings.paths.split_file)
    if portion != "all" and split_path.exists():
        available = [p.name for p in sorted(Path(root).iterdir()) if p.is_dir()]
        doc_ids = select(available, split_path, portion)
    pairs = load_parallel(
        root,
        settings.langs.source,
        settings.langs.target,
        doc_ids=doc_ids,
        max_docs=max_docs,
    )
    if not pairs:
        raise typer.BadParameter(
            f"no document pairs for direction {settings.langs.direction} under {root}"
        )
    return pairs


_TRANSLATION_DIRECTIONS = {
    "1": ("si", "ta"),
    "2": ("ta", "si"),
}


def _resolve_translation_direction(
    source: str | None, target: str | None
) -> tuple[str, str]:
    """Resolve explicit flags or ask for one of the two supported directions."""
    if (source is None) != (target is None):
        raise typer.BadParameter("provide both --source and --target, or omit both")
    if source is not None and target is not None:
        if (source, target) not in {("si", "ta"), ("ta", "si")}:
            raise typer.BadParameter(
                "translate supports --source si --target ta or --source ta --target si"
            )
        return source, target

    typer.echo("Select translation direction:\n")
    typer.echo("1. Sinhala → Tamil")
    typer.echo("2. Tamil → Sinhala\n")
    while True:
        choice = typer.prompt("Enter 1 or 2", show_default=False).strip()
        selected = _TRANSLATION_DIRECTIONS.get(choice)
        if selected is not None:
            return selected[0], selected[1]
        typer.echo("Invalid choice. Enter 1 or 2.", err=True)


def _translation_discovery(
    settings: Settings,
    data_dir: str | None,
    portion: str,
    max_docs: int | None,
    doc_id: str | None = None,
) -> TranslationDiscovery:
    """Discover default translation inputs without falling back to samples."""
    if portion not in {"all", "dev", "test"}:
        raise typer.BadParameter("portion must be all, dev or test", param_hint="--portion")
    root = Path(data_dir or settings.paths.parallel)
    if not root.exists():
        raise typer.BadParameter(f"parallel data directory not found: {root}")
    if not root.is_dir():
        raise typer.BadParameter(f"parallel data path is not a directory: {root}")

    doc_ids = None
    if doc_id is not None:
        available = {path.name for path in root.iterdir() if path.is_dir()}
        if doc_id not in available:
            raise typer.BadParameter(
                f"document folder {doc_id!r} not found under {root}", param_hint="--doc-id"
            )
        doc_ids = [doc_id]
    split_path = Path(settings.paths.split_file)
    if portion != "all":
        if not split_path.exists():
            raise typer.BadParameter(
                f"split file not found: {split_path}. Create it with `mats-stod make-split`."
            )
        available = [path.name for path in sorted(root.iterdir()) if path.is_dir()]
        selected_ids = select(available, split_path, portion)
        if doc_id is not None and doc_id not in selected_ids:
            raise typer.BadParameter(
                f"document {doc_id!r} is not in the {portion} split; use --portion all "
                "to select it independently of the split",
                param_hint="--doc-id",
            )
        doc_ids = [doc_id] if doc_id is not None else selected_ids

    discovery = discover_translation_inputs(
        root,
        settings.langs.source,
        settings.langs.target,
        doc_ids=doc_ids,
        max_docs=max_docs,
    )
    if not discovery.pairs:
        reasons = "; ".join(
            f"{item.doc_id}: {item.reason}" for item in discovery.skipped
        )
        detail = f" Skipped folders: {reasons}" if reasons else ""
        raise typer.BadParameter(
            f"no usable {settings.langs.source} source documents under {root}.{detail}"
        )
    return discovery


def _print_translation_discovery(settings: Settings, discovery: TranslationDiscovery) -> None:
    """Print the exact workload before any model client or run is created."""
    typer.echo(
        f"Translation direction: {settings.langs.source_name} → "
        f"{settings.langs.target_name}"
    )
    typer.echo(f"Input directory: {discovery.root}")
    typer.echo(f"Discovered folders: {discovery.discovered_count}")
    typer.echo(f"Valid document folders: {discovery.valid_count}")
    typer.echo(f"Selected for translation: {len(discovery.pairs)}")
    typer.echo(f"Skipped folders: {len(discovery.skipped)}")
    for item in discovery.skipped:
        typer.echo(f"  - {item.doc_id}: {item.reason}", err=True)


# --------------------------------------------------------------------------


@app.command()
def eval(
    hyp: str | None = typer.Option(None, "--hyp", help="Directory of hypothesis .txt files."),
    ref: str | None = typer.Option(
        None, "--ref", help="Optional directory of reference .txt files."
    ),
    src: str | None = typer.Option(None, "--src", help="Directory of source .txt files."),
    saved_run: Path | None = typer.Option(None, "--run", help="Existing translation run."),
    data: str | None = typer.Option(None, "--data", help="Source/reference corpus for --run."),
    config: str | None = typer.Option(None, "--config"),
    experiment: list[str] | None = typer.Option(None, "--experiment"),
    source: str | None = typer.Option(None, "--source"),
    target: str | None = typer.Option(None, "--target"),
    max_docs: int | None = typer.Option(None, "--max-docs", min=1),
    dry_run: bool = typer.Option(False, "--dry-run"),
    run_id: str | None = typer.Option(None, "--run-id"),
) -> None:
    """Run enabled quality metrics on text directories or a saved translation run."""
    if saved_run is not None and any(value is not None for value in (hyp, ref, src)):
        raise typer.BadParameter("--run cannot be combined with --hyp, --ref or --src")
    if saved_run is None and (hyp is None or data is not None):
        raise typer.BadParameter("use --run [--data CORPUS], or --hyp DIR [--ref DIR] [--src DIR]")
    try:
        if saved_run is not None:
            documents, saved_source, saved_target, notes = saved_run_inputs(
                saved_run, data, max_docs
            )
            if (source is not None and source != saved_source) or (
                target is not None and target != saved_target
            ):
                raise ValueError("language flags conflict with the saved run direction")
            source, target = saved_source, saved_target
        else:
            documents, notes = directory_inputs(hyp, ref, src)
        settings = _settings(config, experiment, source, target)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    documents = documents[:max_docs] if max_docs is not None else documents
    typer.echo(f"Selected documents: {len(documents)}")
    typer.echo("Enabled metrics: " + ", ".join(
        label for name, label in METRICS.items()
        if getattr(settings.evaluation, f"{name}_enabled")
    ))
    if dry_run:
        for doc in documents:
            typer.echo(f"  {doc.doc_id}: source={doc.source is not None}, "
                       f"reference={doc.reference is not None}")
        if settings.evaluation.comet_enabled or settings.evaluation.xcomet_enabled:
            missing = [d.doc_id for d in documents if d.reference is not None and d.source is None]
            if missing:
                typer.echo(f"Missing source text for learned metrics: {missing}; supply --src")
        if settings.evaluation.llm_judge_enabled:
            missing = [d.doc_id for d in documents if d.source is None]
            if missing:
                typer.echo(f"Missing source text for LLM judge: {missing}; supply --src")
        for issue in requirements(settings.evaluation):
            typer.echo(issue)
        typer.echo("Dry run: no models loaded, no scores or output files written.")
        return
    # Always create a new evaluation, even for repeated scoring within one second.
    from uuid import uuid4

    from .io.runs import new_run_id

    run_id = run_id or f"{new_run_id('eval')}_{uuid4().hex[:8]}"
    output_path = Path(settings.paths.runs) / run_id
    if output_path.exists():
        raise typer.BadParameter("evaluation output already exists; use a fresh --run-id")
    if saved_run is not None and output_path.resolve().is_relative_to(saved_run.resolve()):
        raise typer.BadParameter("evaluation output must be outside the original run")
    judge_llm = build_llm(settings) if settings.evaluation.llm_judge_enabled else None
    run = RunDir.create(settings, prefix="eval", run_id=run_id)
    if settings.evaluation.llm_judge_enabled:
        version = settings.evaluation.llm_judge_prompt_version
        run.write_text(f"prompts/{version}.jinja", prompt_text(version))
    result = evaluate_documents(
        documents,
        settings.evaluation,
        llm=judge_llm,
        source_lang=settings.langs.source_name,
        target_lang=settings.langs.target_name,
    )
    write_report(run, settings, result.documents, result.corpus,
                 judge_llm.ledger if judge_llm else None, extra={
        **result.report_extra(), "notes": notes,
        "source_run": str(saved_run.resolve()) if saved_run else None,
    })
    _print_evaluation(result)
    typer.echo(f"Report: {run.path / 'report.md'}")
    if result.failed:
        raise typer.Exit(code=1)


def _print_evaluation(result: EvaluationResult) -> None:
    for name, status in result.statuses.items():
        label = METRICS[name]
        if status["status"] == "completed":
            if name == "llm_judge":
                score = status["mean_score"]
            elif name in {"chrf", "bleu"}:
                score = getattr(result.corpus, name)
            else:
                score = result.corpus.extra[name]
            prefix = f"{label} score:" if name in {"comet", "xcomet", "llm_judge"} else label
            typer.echo(f"{prefix} {score}  documents {status['n_docs']}")
        else:
            typer.echo(f"{label}: {status['status']}" +
                       (f" — {status['reason']}" if "reason" in status else ""))


@app.command()
def translate(
    config: str | None = typer.Option(None, "--config"),
    experiment: list[str] | None = typer.Option(None, "--experiment"),
    data: str | None = typer.Option(None, "--data", help="Parallel data directory."),
    doc_id: str | None = typer.Option(
        None, "--doc-id", help="Select one document folder by name within --data."
    ),
    portion: str = typer.Option("all", "--portion", help="dev, test or all."),
    source: str | None = typer.Option(None, "--source"),
    target: str | None = typer.Option(None, "--target"),
    model: str | None = typer.Option(None, "--model"),
    provider: str | None = typer.Option(None, "--provider", help="gemini, openai_compat, fake."),
    max_docs: int | None = typer.Option(None, "--max-docs", min=1),
    dry_run: bool = typer.Option(False, "--dry-run"),
    skip_evaluation: bool = typer.Option(False, "--skip-evaluation",
                                       help="Write translations without running evaluation."),
    run_id: str | None = typer.Option(None, "--run-id"),
) -> None:
    """Run the configured translation condition over folders in data/parallel."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    from .pipelines.dag_translate import (
        checkpoint_path,
        translate_document,
        write_document_artifacts,
    )

    source, target = _resolve_translation_direction(source, target)
    settings = _settings(config, experiment, source, target, model=model, provider=provider)
    if settings.translation.condition in {"fixed_context_translation_only", "fixed_context_e1"}:
        raise typer.BadParameter(
            "Use translate-fixed-context --sentences <existing sentence file> for this "
            "experiment. The translate command runs graph processing."
        )
    discovery = _translation_discovery(settings, data, portion, max_docs, doc_id)
    pairs = discovery.pairs
    _print_translation_discovery(settings, discovery)
    llm = build_llm(settings, dry_run=dry_run)
    direct = settings.translation.condition == "single_llm_document"
    run = RunDir.create(
        settings, prefix="translate-single-llm" if direct else "translate-dag",
        run_id=run_id, dry_run=dry_run,
    )
    if settings.evaluation.llm_judge_enabled:
        version = settings.evaluation.llm_judge_prompt_version
        run.write_text(f"prompts/{version}.jinja", prompt_text(version))
    typer.echo(f"Translation condition: {settings.translation.condition}")

    evaluation_documents = []
    terminology_scores = []
    terminology_operational = {
        "candidates": 0, "matches": 0, "unmatched": 0, "latency_s": 0.0,
        "resolution_methods": {},
        "source_term_kinds": {},
    }
    checkpoint_context = (nullcontext(None) if direct else
                          SqliteSaver.from_conn_string(str(checkpoint_path(run))))
    with checkpoint_context as checkpointer:
        for pair in pairs:
            try:
                result = translate_document(pair, settings, llm, checkpointer,
                                            evaluate=not skip_evaluation and not dry_run)
            except Exception as exc:
                run.log("document_failed", doc_id=pair.doc_id,
                        condition=settings.translation.condition,
                        error_type=type(exc).__name__, error=str(exc))
                raise
            write_document_artifacts(run, result)
            if result.terminology_evaluation is not None:
                terminology_scores.append(result.terminology_evaluation)
            terminology_operational["candidates"] += result.stats.get(
                "n_terminology_candidates", 0
            )
            terminology_operational["matches"] += result.stats.get("n_terminology_matches", 0)
            terminology_operational["unmatched"] += result.stats.get(
                "n_unmatched_terminology_candidates", 0
            )
            terminology_operational["latency_s"] += result.stats.get(
                "terminology_latency_s", 0.0
            )
            for method_name, count in result.stats.get(
                "terminology_resolution_methods", {}
            ).items():
                methods = terminology_operational["resolution_methods"]
                methods[method_name] = methods.get(method_name, 0) + count
            for kind, count in result.stats.get("terminology_source_term_kinds", {}).items():
                kinds = terminology_operational["source_term_kinds"]
                kinds[kind] = kinds.get(kind, 0) + count
            typer.echo(f"Translated: {pair.doc_id}")
            typer.echo(f"Output: {run.path / 'documents' / pair.doc_id / 'translation.txt'}")
            evaluation_documents.append(EvaluationDocument(
                pair.doc_id, result.output_text, result.reference_text, pair.source_text
            ))
            if result.reference_text is None and settings.evaluation.llm_judge_enabled:
                typer.echo(
                    f"Reference-based evaluation: skipped — no "
                    f"{settings.langs.target_name} reference file"
                )
            elif result.reference_text is None:
                typer.echo(
                    f"Evaluation: skipped — no {settings.langs.target_name} reference file"
                )
            run.log(
                "translated", doc_id=pair.doc_id, segments=len(result.segments),
                reference_available=result.reference_text is not None,
                evaluation_pending=not skip_evaluation and (
                    result.reference_text is not None or settings.evaluation.llm_judge_enabled
                ),
            )

    evaluation = evaluate_documents(evaluation_documents, settings.evaluation,
                                    skip=skip_evaluation, dry_run=dry_run, llm=llm,
                                    source_lang=settings.langs.source_name,
                                    target_lang=settings.langs.target_name)
    doc_scores, corpus = evaluation.documents, evaluation.corpus
    flagged = [
        {"doc_id": p.doc_id, "seg_id": r["seg_id"], "flag": flag}
        for p in pairs
        for r in run.read_json(f"documents/{p.doc_id}/records.json")
        for flag in r["flags"]
    ]
    terminology_active = (
        settings.translation.condition in {"graft_baseline", "single_llm_document"}
        and settings.terminology.enabled
    )
    write_report(
        run,
        settings,
        doc_scores,
        corpus,
        llm.ledger,
        extra={
            "flagged_segments": flagged,
            **evaluation.report_extra(),
            "terminology_method": settings.terminology.method if terminology_active else None,
            "terminology_evaluation": (
                aggregate_terminology_scores(terminology_scores) if terminology_active else None
            ),
            "terminology_operational": ({
                **terminology_operational,
                "latency_s": round(terminology_operational["latency_s"], 6),
                "resolution_methods": dict(sorted(
                    terminology_operational["resolution_methods"].items()
                )),
                "source_term_kinds": dict(sorted(
                    terminology_operational["source_term_kinds"].items()
                )),
            } if terminology_active else None),
            "input_summary": {
                "input_directory": str(discovery.root),
                "discovered_folders": discovery.discovered_count,
                "valid_folders": discovery.valid_count,
                "selected_folders": len(pairs),
                "translated_documents": len(pairs),
                "evaluated_documents": len(doc_scores),
                "source_only_documents": sum(p.reference_text is None for p in pairs),
                "skipped_folders": [
                    {"doc_id": item.doc_id, "reason": item.reason}
                    for item in discovery.skipped
                ],
            },
        },
    )
    typer.echo(f"Translated documents: {len(pairs)}")
    typer.echo(f"Evaluated documents: {len(doc_scores)}")
    if corpus is None and all(p.reference_text is None for p in pairs):
        typer.echo("Corpus evaluation: unavailable — no reference files")
    _print_evaluation(evaluation)
    typer.echo(f"Report: {run.path / 'report.md'}")
    if evaluation.failed:
        raise typer.Exit(code=1)


@app.command("translate-fixed-context")
def translate_fixed_context(
    sentences: Path | None = typer.Option(None, "--sentences", exists=True, dir_okay=False,
                                         help="Existing sentence-per-line file or ordered sentence JSON."),
    data: str | None = typer.Option(None, "--data", help="Parallel sentence-level corpus directory."),
    doc_id: str | None = typer.Option(None, "--doc-id", help="Select one document; omit for all."),
    portion: str = typer.Option("all", "--portion", help="all, dev or test."),
    max_docs: int | None = typer.Option(None, "--max-docs", min=1),
    config: str | None = typer.Option(None, "--config"),
    experiment: list[str] | None = typer.Option(None, "--experiment"),
    source: str | None = typer.Option(None, "--source"),
    target: str | None = typer.Option(None, "--target"),
    provider: str | None = typer.Option(None, "--provider"),
    model: str | None = typer.Option(None, "--model"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    skip_evaluation: bool = typer.Option(False, "--skip-evaluation"),
    run_id: str | None = typer.Option(None, "--run-id"),
) -> None:
    """Translate existing sentence lines and score all documents in one report."""
    from .io.text import read_text
    from .pipelines.fixed_context import (
        MODES, assemble_translation, build_terminology_agent, load_sentences, translate_sentences,
    )

    if sentences is not None and data is not None:
        raise typer.BadParameter("Use --data for a corpus or --sentences for one file, not both")
    if doc_id is not None and (doc_id in {".", ".."} or "/" in doc_id or "\\" in doc_id):
        raise typer.BadParameter("doc-id must be a single directory name")
    settings = _settings(config, experiment, source, target, model=model, provider=provider)
    if settings.translation.condition not in MODES:
        raise typer.BadParameter("Use a fixed-context translation-only or E1 experiment configuration")

    discovery = None
    if sentences is not None:
        if doc_id is None:
            raise typer.BadParameter("--doc-id is required with --sentences")
        inputs = [(doc_id, sentences, None, read_text(sentences))]
    else:
        discovery = _translation_discovery(settings, data, portion, max_docs, doc_id)
        _print_translation_discovery(settings, discovery)
        inputs = [(pair.doc_id, pair.source_path, pair.reference_text, pair.source_text)
                  for pair in discovery.pairs]

    # Validate every supplied sentence file before making any model calls.
    prepared = []
    for document_id, path, reference, source_text in inputs:
        try:
            ordered = load_sentences(path, document_id)
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        prepared.append((document_id, path, reference, source_text, ordered))

    llm = build_llm(settings, dry_run=dry_run)
    try:
        terminology_agent = build_terminology_agent(settings, llm)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    run = RunDir.create(settings, prefix="translate-fixed-context", run_id=run_id,
                        dry_run=dry_run)
    if terminology_agent is not None:
        run.write_json("glossary_snapshot.json", terminology_agent.glossary.snapshot())
    term_ops = {"candidates": 0, "matches": 0, "unmatched": 0, "latency_s": 0.0,
                "resolution_methods": {}, "source_term_kinds": {}}
    evaluation_documents = []
    summaries = []
    flagged = []
    for document_id, path, reference, source_text, ordered in prepared:
        base = f"documents/{document_id}"
        records = translate_sentences(ordered, settings, llm, terminology_agent)
        terms = [r.metadata["terminology"] for r in records if "terminology" in r.metadata]
        if terminology_agent is not None:
            run.write_json(f"{base}/terminology.json", terms)
            for term in terms:
                term_ops["candidates"] += len(term["candidates"])
                term_ops["matches"] += len(term["matches"])
                term_ops["unmatched"] += len(term["unmatched_candidates"])
                term_ops["latency_s"] += term["latency_s"]
                for match in term["matches"]:
                    for method in match["resolution_methods"]:
                        counts = term_ops["resolution_methods"]
                        counts[method] = counts.get(method, 0) + 1
                    counts = term_ops["source_term_kinds"]
                    kind = match["source_term_kind"]
                    counts[kind] = counts.get(kind, 0) + 1
        output = assemble_translation(path, ordered, records)
        run.write_json(f"{base}/records.json", records)
        run.write_text(f"{base}/translation.txt", output)
        run.write_json(f"{base}/evaluation_input.json", {
            "source": source_text, "reference": reference,
        })
        evaluation_documents.append(EvaluationDocument(document_id, output, reference, source_text))
        summaries.append({
            "doc_id": document_id, "sentence_file": str(path.resolve()),
            "n_sentences": len(ordered), "n_translations": len(records),
            "reference_available": reference is not None,
            "terminology_matches": sum(len(term["matches"]) for term in terms),
        })
        flagged.extend({"doc_id": document_id, "seg_id": record.seg_id, "flag": flag}
                       for record in records for flag in record.flags)
        run.log("translated", doc_id=document_id, sentences=len(ordered), condition=settings.translation.condition)
        typer.echo(f"Translated {document_id}: {len(records)} sentences; {run.path / base / 'translation.txt'}")

    evaluation = evaluate_documents(evaluation_documents, settings.evaluation,
                                    skip=skip_evaluation, dry_run=dry_run)
    summary = {
        "input_directory": str(discovery.root) if discovery else str(sentences.parent),
        "discovered_folders": discovery.discovered_count if discovery else 1,
        "valid_folders": discovery.valid_count if discovery else 1,
        "selected_folders": len(prepared), "translated_documents": len(prepared),
        "evaluated_documents": len(evaluation.documents),
        "source_only_documents": sum(doc.reference is None for doc in evaluation_documents),
        "skipped_folders": [{"doc_id": item.doc_id, "reason": item.reason}
                            for item in discovery.skipped] if discovery else [],
        "translation_mode": settings.translation.condition,
        "terminology_method": "python_scan" if terminology_agent else None,
        "context_before": settings.translation.context_before,
        "context_after": settings.translation.context_after,
        "documents": summaries,
    }
    run.write_json("input_summary.json", summary)
    write_report(run, settings, evaluation.documents, evaluation.corpus, llm.ledger, extra={
        **evaluation.report_extra(), "input_summary": summary, "flagged_segments": flagged,
        "terminology_method": "python_scan" if terminology_agent else None,
        "terminology_operational": term_ops if terminology_agent else None,
        "notes": [
            f"Fixed original sentence lines: {settings.translation.context_before} previous + "
            f"target + {settings.translation.context_after} following; "
            "no sentence splitting, graph or memory agents.",
            ("E1 python_scan on target sentences only; no terminology LLM calls."
             if terminology_agent else "Terminology disabled for this experiment.")
        ],
    })
    typer.echo(f"Translated documents: {len(prepared)}")
    typer.echo(f"Evaluated documents: {len(evaluation.documents)}")
    _print_evaluation(evaluation)
    typer.echo(f"Report: {run.path / 'report.md'}")
    if evaluation.failed:
        raise typer.Exit(code=1)


@app.command()
def compare(
    config: str | None = typer.Option(None, "--config"),
    experiment: list[str] | None = typer.Option(None, "--experiment"),
    data: str | None = typer.Option(None, "--data"),
    portion: str = typer.Option("dev", "--portion"),
    source: str | None = typer.Option(None, "--source"),
    target: str | None = typer.Option(None, "--target"),
    model: str | None = typer.Option(None, "--model"),
    provider: str | None = typer.Option(None, "--provider"),
    max_docs: int | None = typer.Option(None, "--max-docs"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    run_id: str | None = typer.Option(None, "--run-id"),
) -> None:
    """Score and tabulate the configured translation condition."""
    from .pipelines.compare import run_comparison

    settings = _settings(config, experiment, source, target, model=model, provider=provider)
    pairs = _load_docs(settings, data, portion, max_docs)
    llm = build_llm(settings, dry_run=dry_run)
    run = RunDir.create(settings, prefix="compare", run_id=run_id, dry_run=dry_run)

    payload = run_comparison(pairs, settings, llm, run)
    for cond in payload["conditions"]:
        typer.echo(f"{cond['name']}  calls {cond['calls']}")
        for name, status in cond["evaluation_status"].items():
            if status["status"] == "completed":
                typer.echo(f"{METRICS[name]} {cond[name]}  documents {status['n_docs']}")
            else:
                typer.echo(f"{METRICS[name]}: {status['status']} " + status.get("reason", ""))
    typer.echo(f"Table: {run.path / 'comparison.md'}")
    if any(s["status"] == "failed" for c in payload["conditions"]
           for s in c["evaluation_status"].values()):
        raise typer.Exit(code=1)


@app.command()
def segment(
    config: str | None = typer.Option(None, "--config"),
    experiment: list[str] | None = typer.Option(None, "--experiment"),
    data: str | None = typer.Option(None, "--data"),
    portion: str = typer.Option("dev", "--portion"),
    source: str | None = typer.Option(None, "--source"),
    target: str | None = typer.Option(None, "--target"),
    model: str | None = typer.Option(None, "--model"),
    provider: str | None = typer.Option(None, "--provider"),
    max_docs: int | None = typer.Option(None, "--max-docs"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    run_id: str | None = typer.Option(None, "--run-id"),
) -> None:
    """Segment documents with GRAFT and score against gold when it exists."""
    from .pipelines.segment_pipeline import run_segmentation

    settings = _settings(config, experiment, source, target, model=model, provider=provider)
    pairs = _load_docs(settings, data, portion, max_docs)
    llm = build_llm(settings, dry_run=dry_run)
    run = RunDir.create(settings, prefix="segment-graft", run_id=run_id, dry_run=dry_run)

    extra = run_segmentation(pairs, settings, llm, run)
    write_report(run, settings, [], None, llm.ledger, extra=extra)
    stats = extra["segmentation_stats"]
    typer.echo(
        f"{stats['n_documents']} documents, {stats['n_segments_total']} segments, "
        f"{stats['llm_calls_total']} LLM calls"
    )
    typer.echo(f"Report: {run.path / 'report.md'}")


@app.command("build-graph")
def build_graph(
    config: str | None = typer.Option(None, "--config"),
    experiment: list[str] | None = typer.Option(None, "--experiment"),
    data: str | None = typer.Option(None, "--data"),
    portion: str = typer.Option("dev", "--portion"),
    source: str | None = typer.Option(None, "--source"),
    target: str | None = typer.Option(None, "--target"),
    model: str | None = typer.Option(None, "--model"),
    provider: str | None = typer.Option(None, "--provider"),
    max_docs: int | None = typer.Option(None, "--max-docs"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    run_id: str | None = typer.Option(None, "--run-id"),
) -> None:
    """Build a discourse graph per document with GRAFT and score against gold when it exists."""
    from .pipelines.graph_pipeline import run_graph_build

    settings = _settings(config, experiment, source, target, model=model, provider=provider)
    pairs = _load_docs(settings, data, portion, max_docs)
    llm = build_llm(settings, dry_run=dry_run)
    run = RunDir.create(settings, prefix="graph-graft", run_id=run_id, dry_run=dry_run)

    extra = run_graph_build(pairs, settings, llm, run)
    write_report(run, settings, [], None, llm.ledger, extra=extra)

    stats = extra["graph_stats"]
    typer.echo(
        f"{stats['n_documents']} documents, {stats['n_edges_total']} edges, "
        f"{stats['llm_calls_total']} LLM calls"
    )
    # The number that decides whether a DAG condition can beat a sliding
    # window at all, printed where it cannot be missed.
    typer.echo(
        f"adjacent-only edges {stats['adjacent_only_share']:.1%}  |  "
        f"segments with a non-adjacent parent {stats['share_with_nonadjacent_parent']:.1%}"
    )
    typer.echo(f"Report: {run.path / 'report.md'}")


@app.command("annotate-template")
def annotate_template(
    doc: str = typer.Argument(..., help="Path to a pair directory or a source .txt file."),
    out: str = typer.Option("data/gold/templates", "--out"),
    config: str | None = typer.Option(None, "--config"),
    source: str | None = typer.Option(None, "--source"),
    target: str | None = typer.Option(None, "--target"),
) -> None:
    """Write a human-editable gold annotation template for one document."""
    from .evaluation.annotate import write_template
    from .io.parallel import load_pair_dir
    from .io.text import read_text
    from .parsing.plaintext import PlainTextParser

    settings = _settings(config, None, source, target)
    path = Path(doc)
    if path.is_dir():
        pairs = load_pair_dir(path, [(settings.langs.source, settings.langs.target)])
        if not pairs:
            raise typer.BadParameter(f"no {settings.langs.direction} pair in {path}")
        document = PlainTextParser().parse(
            pairs[0].source_text, pairs[0].doc_id, pairs[0].source_lang
        )
    else:
        document = PlainTextParser().parse(read_text(path), path.stem, settings.langs.source)

    written = write_template(document, settings, out)
    typer.echo(f"Template: {written}")
    typer.echo("Mark segment starts with B in column 2, add edges under EDGES, then run:")
    typer.echo(f"  mats-stod annotate-import {written}")


@app.command("annotate-import")
def annotate_import(
    path: str = typer.Argument(..., help="A filled-in .annot.tsv file."),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Convert a filled-in annotation template into gold JSON files."""
    from .evaluation.annotate import import_annotation

    settings = _settings(config, None, None, None)
    seg_path, edge_path = import_annotation(
        path, settings.paths.gold_segmentation, settings.paths.gold_edges
    )
    typer.echo(f"Gold segmentation: {seg_path}")
    typer.echo(f"Gold edges: {edge_path}")


@app.command("make-split")
def make_split(
    data: str | None = typer.Option(None, "--data"),
    dev_fraction: float = typer.Option(0.5, "--dev-fraction"),
    overwrite: bool = typer.Option(False, "--overwrite"),
    config: str | None = typer.Option(None, "--config"),
) -> None:
    """Create the fixed dev/test split. Never reshuffles an existing one."""
    settings = _settings(config, None, None, None)
    root = Path(data or settings.paths.parallel)
    if not root.exists():
        root = Path(settings.paths.samples)
    doc_ids = [p.name for p in sorted(root.iterdir()) if p.is_dir()]
    split = create_split(
        doc_ids, settings.paths.split_file, dev_fraction, settings.seed, overwrite
    )
    typer.echo(json.dumps(split, ensure_ascii=False, indent=2))


@app.command("compare-terminology")
def compare_terminology(
    runs: list[str] = typer.Argument(..., help="Two or more completed run directories."),
    out: str = typer.Option("terminology-comparison", "--out"),
) -> None:
    """Validate and compare completed terminology runs without rerunning them."""
    from .evaluation.terminology_compare import (
        compare_terminology_runs,
        render_terminology_comparison,
    )

    payload = compare_terminology_runs(runs)
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "comparison.md").write_text(
        render_terminology_comparison(payload), encoding="utf-8"
    )
    typer.echo(f"Comparison: {output / 'comparison.md'}")


@app.command("show-config")
def show_config(
    config: str | None = typer.Option(None, "--config"),
    experiment: list[str] | None = typer.Option(None, "--experiment"),
    source: str | None = typer.Option(None, "--source"),
    target: str | None = typer.Option(None, "--target"),
) -> None:
    """Print the fully resolved configuration."""
    typer.echo(_settings(config, experiment, source, target).to_yaml())


@app.command("check-llm")
def check_llm(
    config: str | None = typer.Option(None, "--config"),
    probe: ProbeMode = typer.Option(
        ProbeMode.auto, "--probe", help="Auto-detect the model or select a diagnostic request.",
    ),
    source: str = typer.Option("en", "--source", help="Translation probe source language."),
    target: str = typer.Option("ta", "--target", help="Translation probe target language."),
    text: str | None = typer.Option(None, "--text", help="Text for a translation probe."),
    max_output_tokens: int | None = typer.Option(
        None, "--max-output-tokens", min=1,
        help="Probe output limit. Defaults to 256 for chat or 128 for TranslateGemma.",
    ),
    send: bool = typer.Option(
        False, "--send", help="Actually send one tiny test call (costs a few tokens)."
    ),
) -> None:
    """Diagnose LLM credentials without spending tokens.

    Run this before any real translation: it reports what is configured, what
    the environment provides, and, with --send, whether one minimal call
    actually succeeds.
    """
    settings = _settings(config, None, None, None)
    typer.echo(f"provider : {settings.llm.provider}")
    typer.echo(f"backend  : {settings.llm.backend}")
    typer.echo(f"model    : {settings.llm.model}")
    mode = resolve_probe(probe, settings.llm.model)
    output_limit = max_output_tokens or (128 if mode == ProbeMode.translategemma else 256)
    typer.echo(f"probe    : {mode.value}")
    typer.echo(f"probe output limit: {output_limit} tokens")
    if mode == ProbeMode.translategemma:
        typer.echo(f"Test: direct translation {source} -> {target} via /completions ({output_limit} tokens).")
        typer.echo("This does not test extraction, JSON output, or the full pipeline.")
    typer.echo("")
    typer.echo("Environment:")
    for name, state in credential_status().items():
        typer.echo(f"  {name:<32} {state}")
    typer.echo("")

    try:
        from .llm.factory import build_provider

        provider = build_provider(settings)
    except Exception as exc:  # noqa: BLE001 - the whole point is to report it
        typer.echo(f"Client could not be created: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"Client created: {provider.provider} / {provider.model}")

    if not send:
        typer.echo("")
        typer.echo("No call was made. Re-run with --send to test a real call.")
        return

    from .llm.base import Message

    try:
        if mode == ProbeMode.translategemma:
            from .llm.base import LLMError
            from .llm.openai_compat import OpenAICompatClient

            if not isinstance(provider, OpenAICompatClient):
                raise LLMError("The TranslateGemma probe requires llm.provider = openai_compat.")
            if source not in settings.langs.names or target not in settings.langs.names:
                raise LLMError("Add source/target language names to langs.names in your config.")
            if text is None and source != "en":
                raise LLMError("Provide --text in the source language when --source is not en.")
            probe_text = text if text is not None else "Please submit your application."
            if not probe_text.strip():
                raise LLMError("Translation probe --text must not be empty.")
            response = provider.check_translation(
                text=probe_text, source=source, target=target,
                source_name=settings.langs.names[source],
                target_name=settings.langs.names[target],
                max_output_tokens=output_limit,
            )
        else:
            response = provider.complete(
                [Message("user", "Reply with the single word: ok")],
                max_output_tokens=output_limit,
                temperature=0.0,
            )
        if not response.text.strip() or response.raw.get("finish_reason") == "length":
            raise ValueError(
                "The probe returned empty or truncated output "
                f"(finish_reason={response.raw.get('finish_reason')!r}, "
                f"output_tokens={response.tokens_out}, limit={output_limit}). "
                "Retry with --max-output-tokens 1024; if it persists, check the server logs."
            )
    except Exception as exc:  # noqa: BLE001
        typer.echo(f"Call failed: {exc}")
        if mode == ProbeMode.translategemma:
            typer.echo(
                "This probe requires /v1/completions support. "
                "Check the served model ID and server logs."
            )
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Call succeeded. Reply: {response.text[:60]!r} "
        f"(tokens in {response.tokens_in}, out {response.tokens_out})"
    )


def main() -> None:  # pragma: no cover
    """Entry point that reports expected conditions without a traceback.

    A dry run finding uncached work, or a missing credential, is a normal
    outcome of a guard doing its job. Printing a stack trace for it makes a
    working safeguard look like a crash.
    """
    from .graph.graft_edges import PairwiseCallBudgetError
    from .io.runs import RunConfigurationError
    from .llm.base import LLMError
    from .llm.client import DryRunExhausted
    from .pipelines.dag_translate import CheckpointCompatibilityError
    from .pipelines.graph_pipeline import BaselineConfigurationError

    # SystemExit rather than typer.Exit: this is outside the Typer callback,
    # where typer.Exit is not translated into an exit code.
    try:
        app()
    except DryRunExhausted as exc:
        typer.echo(f"\nDry run stopped: {exc}", err=True)
        typer.echo(
            "Nothing was sent and nothing was charged. Re-run without --dry-run "
            "to make these calls.",
            err=True,
        )
        raise SystemExit(2) from None
    except (PairwiseCallBudgetError, CheckpointCompatibilityError, RunConfigurationError,
            BaselineConfigurationError) as exc:
        typer.echo(f"\nRun stopped: {exc}", err=True)
        raise SystemExit(2) from None
    except LLMError as exc:
        typer.echo(f"\nLLM call failed: {exc}", err=True)
        raise SystemExit(1) from None


if __name__ == "__main__":  # pragma: no cover
    main()
