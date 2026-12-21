"""Source entities found in the entity tables, per experiment, from saved entity_lookup.json files.

Counts cover the letters every given run translated. No model or server is used.

Usage (from the project folder), one --run and --name per experiment:
  .venv\\Scripts\\python.exe scripts\\table_hits.py --run <run folder> --name "..." --out hits.xlsx
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lookup_coverage import sheet  # noqa: E402
from openpyxl import Workbook  # noqa: E402

TYPES = ["PER", "LOC", "ORG", "All"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--name", action="append", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.run) != len(args.name):
        parser.error("give one --name per --run")
    files = [{p.parent.name: p for p in Path(r).glob("documents/*/entity_lookup.json")
              if (p.parent / "translation.txt").exists()} for r in args.run]
    docs = sorted(set.intersection(*(set(f) for f in files)))

    summary, found, distinct_found, distinct_missing = [], [], [], []
    for name, by_doc in zip(args.name, files, strict=True):
        total, hits, used = Counter(), Counter(), Counter()
        hit_texts, miss_texts = Counter(), Counter()
        for doc in docs:
            for e in json.loads(by_doc[doc].read_text(encoding="utf-8")):
                hit = e["status"] == "found"
                for t in (e["type"], "All"):
                    total[t] += 1
                    hits[t] += hit
                    used[t] += bool(hit and e["term_in_output"])
                if hit:
                    found.append([name, doc, e["type"], e["source_text"], e["target_term"],
                                  e["table"], "LLM" if e.get("origin") == "llm" else "XLM-R",
                                  "yes" if e["term_in_output"] else "no"])
                    hit_texts[(e["type"], e["source_text"], e["target_term"], e["table"])] += 1
                else:
                    miss_texts[(e["type"], e["source_text"])] += 1
        for t in TYPES:
            summary.append([name, t, total[t], hits[t],
                            round(100 * hits[t] / total[t], 1) if total[t] else None,
                            used[t], round(100 * used[t] / hits[t], 1) if hits[t] else None])
        distinct_found += [[name, *k, n] for k, n in hit_texts.most_common()]
        distinct_missing += [[name, *k, n] for k, n in miss_texts.most_common()]

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    sheet(ws, ["Experiment", "Type", "Source entities", "Found in table", "Table hit rate (%)",
               "Table term used in translation", "Used (% of found)"],
          summary, [34, 8, 12, 12, 12, 16, 12])
    ws.append([])
    ws.append([f"Letters: {len(docs)} (translated by every experiment)"])
    sheet(wb.create_sheet("Found entities"),
          ["Experiment", "Letter ID", "Type", "Source entity", "Table term", "Table",
           "Entity detected by", "Exact term in translation"],
          found, [34, 22, 7, 38, 38, 24, 12, 14])
    sheet(wb.create_sheet("Found (distinct)"),
          ["Experiment", "Type", "Source entity", "Table term", "Table", "Times"],
          distinct_found, [34, 7, 38, 38, 24, 8])
    sheet(wb.create_sheet("Not found (distinct)"),
          ["Experiment", "Type", "Source entity", "Times"], distinct_missing, [34, 7, 50, 8])
    for s in wb:
        s.auto_filter.ref = f"A1:{s.cell(row=1, column=s.max_column).coordinate[:-1]}{s.max_row}"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(out)
    except PermissionError:
        raise SystemExit(f"Cannot write {out}: close it in Excel first") from None
    print(f"Letters: {len(docs)}")
    for row in summary:
        print(row)
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
