"""Export a finished translation run to an Excel workbook.

Sheet "Documents": one row per document
  Document ID | Source | Reference | Translation | BLEU | chrF++ |
  NER tagging (s) | NER lookup (s) | entities | found in table(s) |
  LLM segmentation (s) | LLM edge decisions (s) | LLM translation (s) | LLM memory extraction (s) |
  LLM calls | cache hits | input tokens | output tokens | Total per document (s)
Sheet "Summary": direction, averages of every number column, and the document count.

Reads only files a run already wrote:
  documents/<doc>/evaluation_input.json  (source and reference)
  documents/<doc>/translation.txt        (model output)
  documents/<doc>/records.json           (per-segment tokens and translation latency)
  documents/<doc>/stats.json             (NER tagging and lookup time)
  documents/<doc>/entity_lookup.json     (which table found each entity)
  .workflow_trace.sqlite                 (every LLM call and stage, opened read-only)

"Total per document" is wall-clock: from the first stage that started to the last one that
finished for that document, in the run invocation that wrote it. It includes NER, lookup,
every LLM call and writing the artifacts. LLM times are 0 when the call came from the cache,
so check the "cache hits" column before comparing times.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\export_run_excel.py --run experiments\\ner_fewshot\\ner_fewshot_si-ta_20docs
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from sacrebleu.metrics import BLEU, CHRF

PURPOSES = [("segmentation", "LLM segmentation (s)"), ("edge_inference", "LLM edge decisions (s)"),
            ("translation", "LLM translation (s)"), ("memory_extraction", "LLM memory extraction (s)"),
            ("ner_refinement", "LLM NER refinement (s)")]

HEADERS = (["Document ID", "Source", "Reference", "Translation", "BLEU", "chrF++",
            "NER tagging (s)", "NER lookup (s)", "entities", "found in table(s)"]
           + [label for _, label in PURPOSES]
           + ["LLM calls", "cache hits", "input tokens", "output tokens", "Total per document (s)"])
WIDTHS = [18, 45, 45, 45, 8, 9, 11, 11, 9, 22, 12, 12, 12, 12, 12, 9, 9, 11, 11, 13]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _time(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def trace_timings(run: Path) -> dict[str, dict]:
    """Per document: LLM seconds by purpose, calls, cache hits, tokens and wall-clock.

    Uses, for each document, the latest invocation that wrote its artifacts.
    """
    path = run / ".workflow_trace.sqlite"
    if not path.exists():
        print(f"Warning: no {path.name}; trace columns are left blank.")
        return {}
    db = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    entries = defaultdict(list)  # (invocation, doc) -> [(kind, payload, outcome)]
    latest: dict[str, int] = {}
    for invocation, kind, payload, outcome in db.execute(
            "select invocation_id, kind, payload, outcome from trace_entries "
            "where kind in ('stage', 'prompt_call')"):
        payload = json.loads(payload)
        doc = payload.get("doc_id")
        if not doc:
            continue
        outcome = json.loads(outcome) if outcome else {}
        entries[(invocation, doc)].append((kind, payload, outcome))
        if kind == "stage" and payload.get("stage") == "document_artifacts":
            latest[doc] = max(latest.get(doc, 0), invocation)
    db.close()

    result: dict[str, dict] = {}
    for doc, invocation in latest.items():
        llm = defaultdict(float)
        calls = hits = tokens_in = tokens_out = 0
        starts, ends = [], []
        for kind, payload, outcome in entries[(invocation, doc)]:
            if (start := _time(payload.get("started_at"))):
                starts.append(start)
            if (end := _time(outcome.get("finished_at"))):
                ends.append(end)
            if kind != "prompt_call":
                continue
            calls += 1
            hits += outcome.get("provider_invoked") is False
            llm[payload.get("purpose")] += float(outcome.get("latency_s") or 0.0)
            tokens_in += int(outcome.get("tokens_in") or 0)
            tokens_out += int(outcome.get("tokens_out") or 0)
        total = (max(ends) - min(starts)).total_seconds() if starts and ends else None
        result[doc] = {"llm": llm, "calls": calls, "hits": hits, "tokens_in": tokens_in,
                       "tokens_out": tokens_out, "total": total}
    return result


def document_row(doc_dir: Path, bleu: BLEU, chrf: CHRF, trace: dict | None) -> list:
    evaluation = read_json(doc_dir / "evaluation_input.json")
    source = (evaluation.get("source") or "").strip()
    reference = (evaluation.get("reference") or "").strip()
    translation_path = doc_dir / "translation.txt"
    hypothesis = translation_path.read_text(encoding="utf-8").strip() if translation_path.exists() else ""

    if reference and hypothesis:
        bleu_score = round(bleu.corpus_score([hypothesis], [[reference]]).score, 2)
        chrf_score = round(chrf.corpus_score([hypothesis], [[reference]]).score, 2)
    else:
        bleu_score = chrf_score = None

    stats = read_json(doc_dir / "stats.json").get("stats", {}) if (doc_dir / "stats.json").exists() else {}
    ner_tag = stats.get("ner_latency_s")
    ner_lookup = stats.get("ner_lookup_latency_s")
    n_entities = stats.get("n_ner_entities")
    by_table = stats.get("n_ner_found_by_table")
    if by_table is None and (doc_dir / "entity_lookup.json").exists():
        found = sum(1 for row in read_json(doc_dir / "entity_lookup.json") if row.get("status") == "found")
        by_table = {"table": found} if found else {}
    found_text = ", ".join(f"{name}: {count}" for name, count in by_table.items()) if by_table else (
        "none" if by_table is not None else "")

    records = read_json(doc_dir / "records.json")
    if trace:
        llm = [round(trace["llm"].get(purpose, 0.0), 3) for purpose, _ in PURPOSES]
        tail = [trace["calls"], trace["hits"], trace["tokens_in"], trace["tokens_out"],
                round(trace["total"], 3) if trace["total"] is not None else None]
    else:  # no trace: translation time and tokens from records.json only
        llm = [None, None, round(sum(float(r.get("latency_s") or 0.0) for r in records), 3), None]
        tail = [None, None, sum(int(r.get("tokens_in") or 0) for r in records),
                sum(int(r.get("tokens_out") or 0) for r in records), None]

    return ([doc_dir.name, source, reference, hypothesis, bleu_score, chrf_score,
             ner_tag, ner_lookup, n_entities, found_text] + llm + tail)


def _table(sheet, headers: list, rows: list, widths: list) -> None:
    sheet.append(headers)
    for cell in sheet[sheet.max_row]:
        cell.font = Font(bold=True)
    for row in rows:
        sheet.append(row)
    for index, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = width


def entities_sheet(wb: Workbook, run: Path) -> None:
    """Every entity XLM-R found in the source, and what the table lookup did with it."""
    rows = []
    for doc_dir in sorted((run / "documents").iterdir()):
        ner_path = doc_dir / "ner.json"
        if not ner_path.exists():
            continue
        outputs = {r["seg_id"]: r.get("target_text") or ""
                   for r in read_json(doc_dir / "records.json")} if (doc_dir / "records.json").exists() else {}
        for record in read_json(ner_path):
            for e in record.get("entities", []):
                term = e.get("target")
                rows.append([
                    doc_dir.name, record["seg_id"], e["text"], e["label"], e.get("score"),
                    "found" if term else "not found", e.get("target_source") or ("table" if term else ""),
                    term or "",
                    ("yes" if term in outputs.get(record["seg_id"], "") else "no") if term else "",
                ])
    sheet = wb.create_sheet("Entities identified")
    _table(sheet, ["Letter ID", "Segment", "Source entity", "Type", "NER score",
                   "Table lookup", "Table", "Table term (sent to LLM)", "Term used in output?"],
           rows, [22, 10, 35, 7, 10, 12, 24, 35, 14])
    sheet.freeze_panes = "A2"
    found = sum(1 for r in rows if r[5] == "found")
    used = sum(1 for r in rows if r[8] == "yes")
    sheet.append([])
    for label, value in [("entities", len(rows)), ("found in a table", found),
                         ("table term used in output", used)]:
        sheet.append([label, value])


def net_sheet(wb: Workbook, net: dict) -> None:
    """Entity translation accuracy (ETA) against the human reference, from net_results.json."""
    sheet = wb.create_sheet("Entity evaluation")
    sheet["A1"] = "Named entity translation evaluation (gold = entities in the human reference)"
    sheet["A1"].font = Font(bold=True, size=12)
    outcomes = net.get("outcomes", {})
    summary = [("documents", net.get("documents")), ("similarity threshold (chrF)", net.get("threshold")),
               ("aligned entities", net.get("aligned")),
               ("ETA exact (%)", net.get("eta_exact")), ("ETA +normalised (%)", net.get("eta_normalised")),
               ("ETA +similarity (%)", net.get("eta_similarity")),
               ("correct", outcomes.get("correct", 0)), ("incorrect", outcomes.get("incorrect", 0)),
               ("missing", outcomes.get("missing", 0))]
    summary += [(f"ETA {t} (%), n={v['aligned']}", v["eta_similarity"])
                for t, v in net.get("by_type", {}).items()]
    summary += [(f"error: {k}", v) for k, v in net.get("errors", {}).items()]
    for label, value in summary:
        sheet.append([label, value])
        sheet.cell(sheet.max_row, 1).font = Font(bold=True)
    sheet.append([])
    headers = net.get("entity_headers")
    if headers:
        drop = headers.index("System")
        _table(sheet, [h for i, h in enumerate(headers) if i != drop],
               [[v for i, v in enumerate(r) if i != drop] for r in net.get("entities", [])],
               [22, 7, 30, 30, 30, 12, 7, 10, 28, 9, 15, 10, 10, 14, 12])
    sheet.column_dimensions["A"].width = 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Run folder, e.g. experiments\\ner_fewshot\\<run_id>.")
    parser.add_argument("--out", help="Excel file to write (default: <run>/<run_name>_report.xlsx).")
    parser.add_argument("--net", action="store_true",
                        help="Run the entity translation evaluation (evaluate_net.py) first and "
                             "add its sheet. Without it, an existing net_results.json is used.")
    parser.add_argument("--threshold", type=float, default=70.0,
                        help="chrF threshold for the NET similarity level (default 70).")
    args = parser.parse_args()

    run = Path(args.run)
    documents = run / "documents"
    if not documents.is_dir():
        raise SystemExit(f"No documents folder in {run}")
    out = Path(args.out) if args.out else run / f"{run.name}_report.xlsx"

    direction = ""
    if (run / "config_used.yaml").exists():
        import yaml
        langs = (yaml.safe_load((run / "config_used.yaml").read_text(encoding="utf-8")) or {}).get("langs", {})
        direction = f"{langs.get('source', '?')} -> {langs.get('target', '?')}"

    timings = trace_timings(run)
    bleu = BLEU(tokenize="none")
    chrf = CHRF(word_order=2, char_order=6, beta=2)
    rows = [document_row(d, bleu, chrf, timings.get(d.name)) for d in sorted(documents.iterdir())
            if d.is_dir() and (d / "records.json").exists()]

    wb = Workbook()
    sheet = wb.active
    sheet.title = "Documents"
    sheet.append(HEADERS)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in rows:
        sheet.append(row)
    for index, width in enumerate(WIDTHS, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    for column in (7, 8):  # NER times are milliseconds or less: show 6 decimals
        for (cell,) in sheet.iter_rows(min_row=2, min_col=column, max_col=column):
            cell.number_format = "0.000000"
    sheet.freeze_panes = "B2"

    summary = wb.create_sheet("Summary")
    summary.append(["Metric", "Average per document"])
    for cell in summary[1]:
        cell.font = Font(bold=True)
    summary.append(["direction", direction])
    last = len(rows) + 1
    for index, label in enumerate(HEADERS, start=1):
        if index <= 4 or label == "found in table(s)":
            continue
        column = get_column_letter(index)
        summary.append([label, f'=IFERROR(AVERAGE(Documents!{column}2:{column}{last}),"")'])
        if label.startswith("NER"):
            summary.cell(summary.max_row, 2).number_format = "0.000000"
    calls, hits = get_column_letter(HEADERS.index("LLM calls") + 1), get_column_letter(HEADERS.index("cache hits") + 1)
    summary.append(["cache-hit share (%)",
                    f'=IFERROR(100*SUM(Documents!{hits}2:{hits}{last})/SUM(Documents!{calls}2:{calls}{last}),"")'])
    summary.append(["documents", len(rows)])
    summary.column_dimensions["A"].width = 26
    summary.column_dimensions["B"].width = 20

    entities_sheet(wb, run)
    if args.net:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "evaluate_net", Path(__file__).with_name("evaluate_net.py"))
        net = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(net)
        net.evaluate(argparse.Namespace(
            direction=direction.replace(" -> ", "-"), run=[str(run)], name=[run.name],
            max_docs=None, threshold=args.threshold, out=str(run / f"{run.name}_net_report.xlsx")))
    if (run / "net_results.json").exists():
        net_sheet(wb, read_json(run / "net_results.json"))

    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(out)
    except PermissionError:
        raise SystemExit(f"Cannot write {out}: close it in Excel, or pass --out")
    print(f"Documents exported: {len(rows)}")
    print(f"Excel written to {out.resolve()}")


if __name__ == "__main__":
    main()
