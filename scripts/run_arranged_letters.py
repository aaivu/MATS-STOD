"""Translate matched arranged letters sequentially and update one workbook."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from mats_stod.config import REPO_ROOT, Settings, load_settings
from mats_stod.evaluation.report import write_report
from mats_stod.evaluation.runner import EvaluationDocument, evaluate_documents
from mats_stod.evaluation.xcomet_metric import XCometMetric
from mats_stod.io.env import load_env_file
from mats_stod.io.parallel import DocPair, load_source_file
from mats_stod.io.runs import RunDir
from mats_stod.io.workflow_trace import trace_workflow
from mats_stod.llm.factory import build_llm
from mats_stod.pipelines.dag_translate import (
    checkpoint_path,
    translate_document,
    uses_terminology,
    write_document_artifacts,
)
from mats_stod.terminology import GlossaryStore

REQUIRED_SCORES = ("xcomet", "bleu", "chrf")


def arranged_files(folder: Path, language_code: str) -> dict[str, Path]:
    pattern = re.compile(rf"letters\({language_code}\)_(\d+)(?:_arranged)?\.txt", re.I)
    files: dict[str, Path] = {}
    for path in sorted(folder.glob("*.txt")):
        match = pattern.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected letter filename: {path}")
        letter_id = match[1]
        if letter_id in files:
            raise ValueError(f"Duplicate letter number {letter_id} in {folder}")
        files[letter_id] = path
    return files


@dataclass(frozen=True)
class Job:
    letter_id: str
    pair: DocPair

    @property
    def run_id(self) -> str:
        return f"letter-{self.letter_id}-{self.pair.direction}"

    def identity(self, glossary: GlossaryStore | None) -> dict[str, str | None]:
        return {
            "glossary": glossary.content_hash if glossary is not None else None,
            "source": hashlib.sha256(self.pair.source_text.encode()).hexdigest(),
            "reference": hashlib.sha256(self.pair.reference_text.encode()).hexdigest(),
        }


def load_jobs(data: Path, limit: int) -> list[Job]:
    sinhala = arranged_files(data / "Sinhala_Arranged", "s")
    tamil = arranged_files(data / "Tamil_Arranged", "t")
    if sinhala.keys() != tamil.keys():
        raise ValueError(f"Missing Sinhala files: {sorted(tamil.keys() - sinhala.keys())}. "
                         f"Missing Tamil files: {sorted(sinhala.keys() - tamil.keys())}.")
    if not sinhala:
        raise ValueError(f"No matching arranged letters in {data}")
    jobs = []
    for letter_id in sorted(sinhala, key=int)[:limit]:
        si = load_source_file(sinhala[letter_id], "si", "ta")
        ta = load_source_file(tamil[letter_id], "ta", "si")
        for source, reference in ((si, ta), (ta, si)):
            jobs.append(Job(letter_id, replace(source, reference_text=reference.source_text,
                                               reference_path=reference.source_path)))
    return jobs


def save_json(path: Path, value: dict | list) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def run_job(
    job: Job, settings: Settings, glossary: GlossaryStore | None, metric: XCometMetric,
) -> None:
    pair = job.pair
    run = RunDir.create(settings, prefix="arranged", run_id=job.run_id)
    result_file = run.path / "batch_result.json"
    previous = read_json(result_file)
    if previous.get("status") == "Complete":
        return
    save_json(run.path / "batch_inputs.json", job.identity(glossary))

    llm = build_llm(settings)
    with trace_workflow(
        run, llm, "translate-arranged", document_ids=[pair.doc_id],
        segmentation_input_unit=settings.segmentation.effective_input_unit,
        input_file=str(pair.source_path), reference_file=str(pair.reference_path),
        reference_available=pair.has_reference,
    ) as trace:
        translation = previous.get("translation")
        if translation is None:
            with SqliteSaver.from_conn_string(str(checkpoint_path(run))) as checkpointer:
                result = translate_document(pair, settings, llm, checkpointer, evaluate=False)
            translation = result.output_text
            if not translation.strip() or any(not record.target_text.strip()
                                              for record in result.records):
                raise ValueError("The translation contains an empty segment.")
            write_document_artifacts(run, result, trace)
            if any("fell_back_to_raw_text" in record.flags for record in result.records):
                raise ValueError("Translation failed JSON validation. Scoring was skipped.")
            previous = {"status": "Translated", "translation": translation}
            save_json(result_file, previous)

        evaluation = evaluate_documents(
            [EvaluationDocument(pair.doc_id, translation, pair.reference_text, pair.source_text)],
            settings.evaluation, trace=trace, xcomet_metric=metric,
        )
        document = evaluation.documents[0]
        scores = {"xcomet": document.extra.get("xcomet"),
                  "bleu": document.bleu, "chrf": document.chrf}
        missing = [name for name in REQUIRED_SCORES if scores[name] is None]
        write_report(run, settings, evaluation.documents, evaluation.corpus, llm.ledger,
                     extra=evaluation.report_extra())
        outcome = {"status": "Evaluation incomplete" if missing else "Complete",
                   "translation": translation, **scores}
        if missing:
            statuses = evaluation.statuses
            outcome["error"] = "; ".join(
                f"{name}: {statuses[name].get('reason') or statuses[name]['status']}"
                for name in missing
            )
        save_json(result_file, outcome)
        if missing:
            raise RuntimeError(outcome["error"])


def export_workbook(jobs: list[Job], batch: Path, output: Path, *, verify: bool = False) -> None:
    rows = []
    for job in jobs:
        pair = job.pair
        result = read_json(batch / job.run_id / "batch_result.json")
        rows.append({
            "doc_id": pair.doc_id, "direction": pair.direction,
            "status": result.get("status", "Pending"),
            **{metric: result.get(metric) for metric in REQUIRED_SCORES},
        })
    write_workbook(rows, batch, output, verify=verify)


def write_workbook(
    rows: list[dict], batch: Path, output: Path, *, verify: bool, comparison: bool = False,
) -> None:
    manifest = batch / ("comparison_scores.json" if comparison else "workbook_rows.json")
    save_json(manifest, rows)
    command = ["node", str(REPO_ROOT / "scripts" / "export_arranged_results.mjs"),
               str(manifest), str(output)]
    if comparison:
        command.append("--comparison")
    if verify:
        command.append(str(batch / "workbook_preview.png"))
    subprocess.run(command, check=True)


def comparison_baseline(
    jobs: list[Job], baseline: Path, settings: Settings, glossary: GlossaryStore | None,
) -> dict[str, dict]:
    original = read_json(baseline / "batch_config.json")
    if not original or original["segmentation"].get("mode", "graft") != "graft":
        raise ValueError("The comparison requires a completed GRAFT batch as its baseline")
    candidate = settings.model_dump(mode="json")
    for config in (original, candidate):
        config["segmentation"].pop("mode", None)
        config["paths"].pop("runs", None)
    if original != candidate:
        raise ValueError("Baseline and strict runs must match except for segmentation mode")

    results = {}
    for job in jobs:
        path = baseline / job.run_id
        result = read_json(path / "batch_result.json")
        if read_json(path / "batch_inputs.json") != job.identity(glossary):
            raise ValueError(f"Source, reference, or glossary changed for {job.run_id}")
        scores = {metric: result.get(metric) for metric in REQUIRED_SCORES}
        if result.get("status") != "Complete" or None in scores.values():
            raise ValueError(f"Baseline scores are incomplete for {job.run_id}")
        results[job.run_id] = scores
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/parallel"))
    parser.add_argument("--limit", type=int, default=100, help="Maximum number of letter pairs")
    parser.add_argument("--letter-id", help="Translate only this pair and keep all workbook rows")
    parser.add_argument("--batch", type=Path,
                        default=Path("runs/arranged-government-v1-no-terminology"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/arranged-government/translation_results.xlsx"))
    parser.add_argument("--model", help="Override the configured university model ID")
    parser.add_argument("--experiment", type=Path, action="append", default=[])
    parser.add_argument("--direction", choices=("si-ta", "ta-si"))
    parser.add_argument("--compare-baseline", type=Path, help="Write only paired scores to Excel")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.compare_baseline:
        original_output = Path("outputs/arranged-government/translation_results.xlsx")
        if args.batch.resolve() == args.compare_baseline.resolve():
            parser.error("Use a separate batch directory for strict blank-line runs")
        if args.output.resolve() == original_output.resolve():
            parser.error("Set --output to a separate comparison workbook")

    os.chdir(REPO_ROOT)
    load_env_file()
    if not os.environ.get("OPENAI_BASE_URL"):
        parser.error("Set OPENAI_BASE_URL to the university endpoint in .env")
    model = args.model or os.environ.get("OPENAI_MODEL")
    overrides = {"paths": {"runs": str(args.batch)}}
    if model:
        overrides["llm"] = {"model": model}
    base_experiment = REPO_ROOT / "configs/experiments/arranged_government_graph.yaml"
    settings = load_settings(
        REPO_ROOT / "configs/server.yaml",
        overlays=[base_experiment, *args.experiment],
        overrides=overrides,
    )
    glossary = GlossaryStore.from_settings(settings) if uses_terminology(settings) else None
    if not all(getattr(settings.evaluation, f"{name}_enabled") for name in REQUIRED_SCORES):
        parser.error("The batch requires xCOMET-lite, BLEU and chrF++ to be enabled")
    metric = XCometMetric(settings.evaluation.xcomet_model, settings.evaluation.xcomet_batch_size,
                          settings.evaluation.xcomet_gpus, settings.evaluation.xcomet_lite_repo)
    jobs = load_jobs(args.data, args.limit)
    if args.direction:
        jobs = [job for job in jobs if job.pair.direction == args.direction]
    selected = [job for job in jobs if not args.letter_id or job.letter_id == args.letter_id]
    if not selected:
        parser.error(f"Letter {args.letter_id} was not found")
    if args.compare_baseline and settings.segmentation.mode != "blank_line":
        parser.error("Select the strict blank-line experiment to compare with a GRAFT baseline")
    baseline_scores = (comparison_baseline(jobs, args.compare_baseline, settings, glossary)
                       if args.compare_baseline else None)

    def export(*, verify: bool = False) -> None:
        if baseline_scores is None:
            export_workbook(jobs, args.batch, args.output, verify=verify)
            return
        rows = []
        for job in jobs:
            strict = read_json(args.batch / job.run_id / "batch_result.json")
            rows.append({"doc_id": job.pair.doc_id, "direction": job.pair.direction,
                         "graft": baseline_scores[job.run_id],
                         "strict": {metric: strict.get(metric) for metric in REQUIRED_SCORES}})
        write_workbook(rows, args.batch, args.output, verify=verify, comparison=True)

    print(f"Found {len({job.letter_id for job in jobs})} pairs. Processing {len(selected)} runs.",
          flush=True)
    args.batch.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.batch / "batch_lock.sqlite", timeout=0) as lock:
        lock.execute("BEGIN IMMEDIATE")
        batch_config = args.batch / "batch_config.json"
        config = settings.model_dump(mode="json")
        if batch_config.exists():
            previous = read_json(batch_config)
            previous["segmentation"].setdefault("mode", "graft")
            if previous != config:
                raise ValueError("Batch settings changed. Use a new batch directory and output.")
        for job in jobs:
            identity_file = args.batch / job.run_id / "batch_inputs.json"
            if identity_file.exists() and read_json(identity_file) != job.identity(glossary):
                raise ValueError(f"Inputs changed for {job.run_id}. Use a new batch and output.")
        save_json(batch_config, config)
        export()
        failures = 0
        try:
            for index, job in enumerate(selected, 1):
                pair = job.pair
                direction_settings = settings.model_copy(update={
                    "langs": settings.langs.model_copy(update={
                        "source": pair.source_lang, "target": pair.target_lang,
                    }),
                })
                print(f"{index}/{len(selected)} {job.run_id}", flush=True)
                try:
                    run_job(job, direction_settings, glossary, metric)
                except Exception as exc:
                    failures += 1
                    error = f"{type(exc).__name__}: {exc}"
                    result_file = args.batch / job.run_id / "batch_result.json"
                    if result_file.parent.is_dir():
                        result = read_json(result_file)
                        if result.get("status") != "Complete":
                            result.setdefault("status", "Failed")
                            save_json(result_file, {**result, "error": error})
                    print(f"  {error}", flush=True)
                if index % 2 == 0:
                    export()
        finally:
            export(verify=True)
        print(f"Finished {len(selected) - failures}/{len(selected)} directions. {args.output}",
              flush=True)
        return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
