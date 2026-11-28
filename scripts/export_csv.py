"""Export a MATS-STOD run to CSV: one row per document.

Columns: source sentence, translated sentence, reference.
Reads runs/<run_id>/documents/<doc_id>/evaluation_input.json and translation.txt.

Usage:
    uv run python scripts/export_csv.py runs/exp1-ner-off-si-ta
    uv run python scripts/export_csv.py runs/exp1-ner-off-si-ta --out results/exp1.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

COLUMNS = ["source sentence", "translated sentence", "reference"]


def export(run_dir: Path, out: Path) -> int:
    documents = run_dir / "documents"
    if not documents.is_dir():
        sys.exit(f"no documents/ folder in {run_dir}")
    rows = []
    for doc in sorted(p for p in documents.iterdir() if p.is_dir()):
        inputs_file = doc / "evaluation_input.json"
        translation_file = doc / "translation.txt"
        if not inputs_file.exists() or not translation_file.exists():
            print(f"skipped {doc.name}: run did not finish this document", file=sys.stderr)
            continue
        inputs = json.loads(inputs_file.read_text(encoding="utf-8"))
        translation = translation_file.read_text(encoding="utf-8").removesuffix("\n")
        rows.append({
            "source sentence": inputs["source"],
            "translated sentence": translation,
            "reference": inputs.get("reference") or "",
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig adds a BOM so Excel shows Sinhala and Tamil correctly.
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="e.g. runs/exp1-ner-off-si-ta")
    parser.add_argument("--out", type=Path, default=None,
                        help="CSV path (default: <run_dir>/translations.csv)")
    args = parser.parse_args()
    out = args.out or args.run_dir / "translations.csv"
    n = export(args.run_dir, out)
    print(f"Wrote {n} rows to {out}")


if __name__ == "__main__":
    main()