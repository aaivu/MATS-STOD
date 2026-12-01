"""Export a completed translate run to an Excel sheet for manual review.

One row per document: the source language text, the target-language
reference (when the document had one), and the model's translated output.
Column headers name the actual source/target languages, read from the run's
own `run_meta.json` ("si-ta" or "ta-si"), so this works unchanged in either
direction. A second sheet breaks the same run down by segment/paragraph
(source vs. translated output only -- there is no aligned reference at that
granularity, since the reference is a whole document, not split to match).

Reads only files `translate` already wrote
(`documents/<doc_id>/evaluation_input.json`, `records.json`,
`translation.txt`); makes no LLM or network calls.

Usage:
    uv run python scripts/export_to_excel.py --run runs/<run_id> --out review.xlsx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

FONT = "Arial"
HEADER_FONT = Font(name=FONT, bold=True)
BODY_FONT = Font(name=FONT)
WRAP_TOP = Alignment(wrap_text=True, vertical="top")

LANG_NAMES = {"si": "Sinhala", "ta": "Tamil", "en": "English"}


def _language_names(run_dir: Path) -> tuple[str, str]:
    """Source/target language display names, read from the run's own metadata."""
    meta_path = run_dir / "run_meta.json"
    direction = "si-ta"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        direction = meta.get("direction", direction)
    source, _, target = direction.partition("-")
    return LANG_NAMES.get(source, source), LANG_NAMES.get(target, target)


def _set_column_widths(ws, widths: dict[str, float]) -> None:
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


def _write_header(ws, headers: list[str]) -> None:
    for col_idx, title in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=title)
        cell.font = HEADER_FONT
    ws.freeze_panes = "A2"


def _load_scores(scores_path: Path | None) -> dict[str, dict]:
    """Per-document scores from an `eval` run's results.json, keyed by doc_id."""
    if scores_path is None:
        return {}
    if scores_path.is_dir():
        scores_path = scores_path / "results.json"
    results = json.loads(scores_path.read_text(encoding="utf-8"))
    return {d["doc_id"]: d for d in results.get("documents", [])}


SCORE_COLUMNS = [  # (header, getter)
    ("BLEU", lambda d: d.get("bleu")),
    ("chrF++", lambda d: d.get("chrf")),
    ("xCOMET-lite", lambda d: (d.get("extra") or {}).get("xcomet")),
]


def build_workbook(run_dir: Path, scores_path: Path | None = None) -> Workbook:
    documents_dir = run_dir / "documents"
    if not documents_dir.is_dir():
        raise FileNotFoundError(f"no documents/ folder under {run_dir}; is this a run directory?")

    source_name, target_name = _language_names(run_dir)
    scores = _load_scores(scores_path)

    wb = Workbook()
    docs_ws = wb.active
    docs_ws.title = "Documents"
    doc_headers = ["Document ID", source_name, target_name, f"Translated {target_name}"]
    if scores:
        doc_headers += [header for header, _ in SCORE_COLUMNS]
    _write_header(docs_ws, doc_headers)
    _set_column_widths(docs_ws, {"A": 20, "B": 55, "C": 55, "D": 55, "E": 10, "F": 10, "G": 12})

    seg_ws = wb.create_sheet("Segments")
    seg_headers = ["Document ID", "Segment", source_name, f"Translated {target_name}"]
    _write_header(seg_ws, seg_headers)
    _set_column_widths(seg_ws, {"A": 20, "B": 10, "C": 55, "D": 55})
    seg_ws.cell(
        row=1, column=5,
        value=f"No reference column: the {target_name} reference is one text per document, "
              "not split to match these segments.",
    ).font = Font(name=FONT, italic=True, size=9)

    doc_row = 2
    seg_row = 2
    for doc_dir in sorted(p for p in documents_dir.iterdir() if p.is_dir()):
        doc_id = doc_dir.name
        eval_input_path = doc_dir / "evaluation_input.json"
        translation_path = doc_dir / "translation.txt"
        if not eval_input_path.exists() or not translation_path.exists():
            continue
        eval_input = json.loads(eval_input_path.read_text(encoding="utf-8"))
        translated = translation_path.read_text(encoding="utf-8").rstrip("\n")

        row = [doc_id, eval_input.get("source") or "", eval_input.get("reference") or "",
               translated]
        if scores:
            doc_score = scores.get(doc_id, {})
            row += [get(doc_score) for _, get in SCORE_COLUMNS]
        for col_idx, value in enumerate(row, start=1):
            cell = docs_ws.cell(row=doc_row, column=col_idx, value=value)
            cell.font = BODY_FONT
            cell.alignment = WRAP_TOP
        doc_row += 1

        records_path = doc_dir / "records.json"
        if records_path.exists():
            records = json.loads(records_path.read_text(encoding="utf-8"))
            for record in records:
                for col_idx, value in enumerate(
                    [doc_id, record.get("seg_id", ""), record.get("source_text", ""),
                     record.get("target_text", "")],
                    start=1,
                ):
                    cell = seg_ws.cell(row=seg_row, column=col_idx, value=value)
                    cell.font = BODY_FONT
                    cell.alignment = WRAP_TOP
                seg_row += 1

    if doc_row == 2:
        raise ValueError(
            f"no document artifacts found under {documents_dir}; nothing to export"
        )
    return wb


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="A run directory under runs/.")
    parser.add_argument("--out", required=True, type=Path, help="Output .xlsx path.")
    parser.add_argument(
        "--scores", type=Path, default=None,
        help="Optional `eval` run dir (or its results.json) to add BLEU/chrF++/xCOMET-lite columns.",
    )
    args = parser.parse_args()

    wb = build_workbook(args.run, args.scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"Wrote {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
