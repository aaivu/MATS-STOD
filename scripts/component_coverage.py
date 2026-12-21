"""Offline test of component-wise lookup on the entities a finished run saved (ner.json).

For every ORG / LOC / MISC entity not found as a whole, lists the parts found and their terms.
Nothing is translated. Writes an xlsx with a random sample marked for a manual check.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\component_coverage.py --direction si-ta ^
      --run experiments\\ner_table\\ner_hybrid_add_si-ta_390docs
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lookup_coverage import TABLES, sheet  # noqa: E402
from openpyxl import Workbook  # noqa: E402

from mats_stod.ner.components import load_component_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direction", required=True, choices=["si-ta", "ta-si"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--sample", type=int, default=50)
    parser.add_argument("--out")
    args = parser.parse_args()
    data = ROOT / "data" / "named_enities"
    index = load_component_index(str(data / "components-si-ta.json"),
                                 tuple(str(data / t) for t in TABLES),
                                 *args.direction.split("-"))
    run = Path(args.run)
    stats: dict[str, Counter] = defaultdict(Counter)
    distinct: dict[tuple, Counter] = defaultdict(Counter)
    by_part: Counter = Counter()
    for file in sorted(run.glob("documents/*/ner.json")):
        for record in json.loads(file.read_text(encoding="utf-8")):
            for e in record["entities"]:
                if e.get("target"):
                    kind = "Whole entity found"
                else:
                    parts = index.parts(e["text"], e["label"])
                    kind = "Parts found" if parts else "Nothing found"
                    for p in parts:
                        by_part[(p["text"], p["target"], p["table"])] += 1
                    if parts:
                        distinct[(e["label"], e["text"],
                                  " + ".join(f"{p['text']} = {p['target']}" for p in parts),
                                  ", ".join(p["table"] for p in parts))][file.parent.name] += 1
                for key in (e["label"], "All"):
                    stats[key]["Entities"] += 1
                    stats[key][kind] += 1
    heads = ["Entities", "Whole entity found", "Parts found", "Nothing found"]
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    sheet(ws, ["Type", *heads, "Whole found (%)", "Whole or parts found (%)"],
          [[k, *(c[h] for h in heads), round(100 * c[heads[1]] / c["Entities"], 1),
            round(100 * (c[heads[1]] + c[heads[2]]) / c["Entities"], 1)]
           for k, c in sorted(stats.items(), key=lambda kv: kv[0] == "All")],
          [10, 11, 16, 13, 14, 14, 18])
    rows = [[*key, sum(docs.values()), next(iter(docs)), ""] for key, docs in distinct.items()]
    rows.sort(key=lambda r: -r[4])
    headers = ["Type", "Entity", "Parts and terms", "Part tables", "Count", "Example letter",
               "All parts correct? (Y/N)"]
    widths = [7, 44, 80, 26, 8, 22, 14]
    sample = random.Random(12345).sample(rows, min(args.sample, len(rows)))
    sheet(wb.create_sheet("Manual check"), headers, sample, widths)
    sheet(wb.create_sheet("All entities with parts"), headers, rows, widths)
    sheet(wb.create_sheet("Parts used"), ["Part", "Term", "Table", "Count", "Correct? (Y/N)"],
          [[*k, n, ""] for k, n in by_part.most_common()], [40, 40, 14, 8, 14])
    out = Path(args.out) if args.out else run / f"{run.name}_component_coverage.xlsx"
    try:
        wb.save(out)
    except PermissionError:
        raise SystemExit(f"Cannot write {out}: close it in Excel, or pass --out") from None
    for k, c in stats.items():
        print(k, dict(c))
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
