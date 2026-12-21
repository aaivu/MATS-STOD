"""Step 0 of the base-form lookup experiment: how many more entities would a stem match find?

Reads the entities a finished run saved (documents/*/ner.json) and looks each one up in the
entity tables twice:
  exact - the pipeline's current rule (exact text, then without trailing punctuation)
  stem  - fallback: case endings stripped on both sides (mats_stod.ner.normalize.stem),
          used only when the stem points to a single term in the first table that has it
Nothing is translated and the run is not changed. Writes an xlsx for a manual check.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\lookup_coverage.py --direction si-ta ^
      --run experiments\\ner_table\\ner_table_places_si-ta_390docs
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

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from mats_stod.ner.normalize import normalized_words  # noqa: E402
from mats_stod.ner.table import EntityIndex, load_entity_table  # noqa: E402

TABLES = ["si-ta.json", "address-segments-si-ta.json"]
BOLD = Font(bold=True)
HEAD_FILL = PatternFill("solid", fgColor="DDEBF7")


def stem_key(text: str, lang: str) -> str:
    return " ".join(normalized_words(text, (), lang))


class StemIndex:
    """Per table: stem -> term, or None when the stem maps to several different terms."""

    def __init__(self, tables: list[tuple[str, dict[str, str]]], lang: str) -> None:
        self.lang = lang
        self.tables = []
        for name, table in tables:
            terms: dict[str, set[str]] = defaultdict(set)
            keys: dict[str, list[str]] = defaultdict(list)
            for key, term in table.items():
                s = stem_key(key, lang)
                if s:
                    terms[s].add(term)
                    keys[s].append(key)
            self.tables.append((name, terms, keys))

    def lookup(self, text: str):
        """('found', term, table, key) / ('ambiguous', terms, table, keys) / None."""
        s = stem_key(text, self.lang)
        if not s:
            return None
        for name, terms, keys in self.tables:  # first table that has the stem decides
            if s in terms:
                if len(terms[s]) == 1:
                    return "found", next(iter(terms[s])), name, keys[s][0]
                return "ambiguous", sorted(terms[s]), name, keys[s]
        return None


def sheet(ws, headers, rows, widths) -> None:
    for col, value in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col, value=value)
        cell.font, cell.fill = BOLD, HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for row in rows:
        ws.append(row)
    ws.freeze_panes = "A2"
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direction", required=True, choices=["si-ta", "ta-si"])
    parser.add_argument("--run", required=True, help="Finished run folder.")
    parser.add_argument("--sample", type=int, default=50,
                        help="Rows marked for the manual check (random sample).")
    parser.add_argument("--out", help="Output .xlsx (default <run>/<run>_lookup_coverage.xlsx).")
    args = parser.parse_args()
    source, target = args.direction.split("-")
    run = Path(args.run)

    print("Loading entity tables ...")
    tables = [(Path(t).stem, load_entity_table(str(ROOT / "data" / "named_enities" / t),
                                               source, target))
              for t in TABLES if (ROOT / "data" / "named_enities" / t).is_file()]
    exact_index = EntityIndex(tables)
    stem_index = StemIndex(tables, source)
    print("  " + ", ".join(f"{n}: {len(t)} rows" for n, t in tables))

    count = Counter()
    by_type: dict[str, Counter] = defaultdict(Counter)
    by_table = Counter()
    new_rows, ambiguous_rows = [], []
    new_distinct, all_distinct = set(), set()
    for ner_file in sorted(run.glob("documents/*/ner.json")):
        doc = ner_file.parent.name
        for record in json.loads(ner_file.read_text(encoding="utf-8")):
            for e in record.get("entities", []):
                text, label = e["text"], e["label"]
                all_distinct.add(text)
                count["entities"] += 1
                by_type[label]["entities"] += 1
                if exact_index.lookup(text) is not None:
                    count["exact"] += 1
                    by_type[label]["exact"] += 1
                    continue
                hit = stem_index.lookup(text)
                if hit is None:
                    count["not found"] += 1
                    by_type[label]["not found"] += 1
                elif hit[0] == "ambiguous":
                    count["ambiguous"] += 1
                    by_type[label]["ambiguous"] += 1
                    ambiguous_rows.append([doc, label, text, stem_key(text, source), hit[2],
                                           " | ".join(hit[3][:5]), " | ".join(hit[1][:5])])
                else:
                    _, term, table, key = hit
                    count["stem"] += 1
                    by_type[label]["stem"] += 1
                    by_table[table] += 1
                    new_distinct.add(text)
                    new_rows.append([doc, label, text, stem_key(text, source), key, term,
                                     table, ""])

    def pct(a, b):
        return round(100 * a / b, 2) if b else None

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = f"Entity table coverage: exact vs stem lookup - {args.direction} - {run.name}"
    ws["A1"].font = Font(bold=True, size=14)
    header = ["Type", "Entities", "Found exact", "Extra found by stem", "Ambiguous stem",
              "Not found", "Found exact (%)", "Found exact + stem (%)", "Gain (points)"]
    for col, value in enumerate(header, start=1):
        c = ws.cell(row=3, column=col, value=value)
        c.font, c.fill = BOLD, HEAD_FILL
    row = 3
    for label, c in [*sorted(by_type.items()), ("All", count)]:
        row += 1
        values = [label, c["entities"], c["exact"], c["stem"], c["ambiguous"], c["not found"],
                  pct(c["exact"], c["entities"]), pct(c["exact"] + c["stem"], c["entities"]),
                  pct(c["stem"], c["entities"])]
        for col, value in enumerate(values, start=1):
            ws.cell(row=row, column=col, value=value).font = BOLD if label == "All" else Font()
    row += 2
    for k, v in [("Distinct entity texts", len(all_distinct)),
                 ("Distinct texts newly found by stem", len(new_distinct)),
                 *[(f"Stem matches from table {t}", n) for t, n in by_table.items()],
                 ("Rule", "stem match used only when the stem gives one term in the first "
                          "table that has it; otherwise counted as ambiguous")]:
        ws.cell(row=row, column=1, value=k).font = BOLD
        ws.cell(row=row, column=2, value=v)
        row += 1
    for i, w in enumerate([24, 11, 12, 14, 12, 11, 13, 16, 12], start=1):
        ws.column_dimensions[get_column_letter(i)].width = w

    random.Random(12345).shuffle(sample := list(range(len(new_rows))))
    check = set(sample[: args.sample])
    for i, r in enumerate(new_rows):
        r.append("check" if i in check else "")
    sheet(wb.create_sheet("New matches (stem)"),
          ["Letter ID", "Type", "Source entity", "Stem", "Table key matched", "Table term",
           "Table", "Correct? (Y/N)", "In manual sample"],
          new_rows, [22, 7, 34, 28, 34, 34, 22, 12, 12])
    sheet(wb.create_sheet("Ambiguous"),
          ["Letter ID", "Type", "Source entity", "Stem", "Table", "Table keys (up to 5)",
           "Different terms (up to 5)"],
          ambiguous_rows, [22, 7, 34, 28, 22, 50, 50])

    out = Path(args.out) if args.out else run / f"{run.name}_lookup_coverage.xlsx"
    try:
        wb.save(out)
    except PermissionError:
        raise SystemExit(f"Cannot write {out}: close it in Excel, or pass --out") from None
    print(f"Entities: {count['entities']}  exact: {count['exact']}  "
          f"extra by stem: {count['stem']}  ambiguous: {count['ambiguous']}  "
          f"not found: {count['not found']}")
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
