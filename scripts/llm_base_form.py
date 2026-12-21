"""Offline test: can the LLM turn inflected entities into base forms that the tables contain?

LLM only (no rule-based stemming). For a finished run:
  1. collect every distinct entity (documents/*/ner.json) that the exact table lookup misses;
  2. ask the run's LLM, in batches, for the base (dictionary) form of each one, in the same
     language and script;
  3. look the base form up in the entity tables with the pipeline's exact rule;
  4. write an xlsx: coverage gain by type, every LLM answer with a Correct? (Y/N) column, and
     the LLM cost (calls, seconds, tokens).
Nothing is translated and the run is not changed. Needs the LLM server (uni tunnel or VM).
No cache is used, so the times are real.

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\llm_base_form.py --direction si-ta ^
      --run experiments\\ner_table\\ner_table_places_si-ta_390docs --max-entities 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from mats_stod.config import load_settings  # noqa: E402
from mats_stod.io.env import load_env_file  # noqa: E402
from mats_stod.llm.base import parse_json_response, system_user  # noqa: E402
from mats_stod.llm.factory import build_provider  # noqa: E402
from mats_stod.ner.table import EntityIndex, load_entity_table  # noqa: E402

TABLES = ["si-ta.json", "address-segments-si-ta.json"]
LANG = {"si": "Sinhala", "ta": "Tamil"}
BOLD = Font(bold=True)
HEAD_FILL = PatternFill("solid", fgColor="DDEBF7")

SYSTEM = "You are a careful linguist for {lang}. You answer with JSON only."
PROMPT = """Below are named entities (people, organizations, places) taken from {lang} official letters.
Many carry grammatical endings (case, possessive, locative, dative, plural, definiteness)
or stray punctuation.

For each entity give its base form: the dictionary (nominative, singular) form as it would
appear as a heading or in a list of official names.
Rules:
- Same language and same script as the input. Do not translate. Do not transliterate.
- Remove only grammatical endings and punctuation. Keep every word of the name.
- Keep the spelling, except to restore the standard form of the name.
- If the entity is already in its base form, return it unchanged.

Entities:
{items}

Return a JSON object: {{"items": [{{"id": <number>, "base": "<base form>"}}, ...]}} with one item per entity, in the same order."""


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


def ask(provider, lang: str, batch: list[str], retries: int = 1):
    """One LLM call for a batch; returns ({index: base}, seconds, tokens_in, tokens_out)."""
    items = "\n".join(f"{i}. {text}" for i, text in enumerate(batch, start=1))
    messages = system_user(SYSTEM.format(lang=lang), PROMPT.format(lang=lang, items=items))
    seconds = tok_in = tok_out = 0
    for _ in range(retries + 1):
        started = time.perf_counter()
        response = provider.complete(messages, schema={"type": "object"})
        seconds += time.perf_counter() - started
        tok_in += response.tokens_in
        tok_out += response.tokens_out
        try:
            data = parse_json_response(response.text, "items")
            out = {}
            for item in data:
                i = int(item["id"])
                if 1 <= i <= len(batch) and str(item.get("base", "")).strip():
                    out[i - 1] = str(item["base"]).strip()
            return out, seconds, tok_in, tok_out
        except Exception:  # noqa: BLE001 - malformed answer: retry, then give up on the batch
            continue
    return {}, seconds, tok_in, tok_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direction", required=True, choices=["si-ta", "ta-si"])
    parser.add_argument("--run", required=True, help="Finished run folder.")
    parser.add_argument("--config", help="Config for the LLM (default: the run's "
                        "configs/experiments/ner_table_places_<direction>.yaml).")
    parser.add_argument("--batch", type=int, default=20, help="Entities per LLM call.")
    parser.add_argument("--max-entities", type=int,
                        help="Only the N most frequent missed entities (for a quick test).")
    parser.add_argument("--sample", type=int, default=50, help="Rows marked for manual check.")
    parser.add_argument("--out", help="Output .xlsx (default <run>/<run>_llm_base_form.xlsx).")
    args = parser.parse_args()
    source, target = args.direction.split("-")
    run = Path(args.run)
    lang = LANG[source]

    load_env_file()
    config = Path(args.config or ROOT / "configs" / "experiments" /
                  f"ner_table_places_{args.direction}.yaml")
    settings = load_settings(overlays=[config], overrides={"llm": {"use_cache": False}})
    provider = build_provider(settings)
    print(f"LLM: {settings.llm.model} ({settings.llm.provider}), no cache")

    tables = [(Path(t).stem, load_entity_table(str(ROOT / "data" / "named_enities" / t),
                                               source, target))
              for t in TABLES if (ROOT / "data" / "named_enities" / t).is_file()]
    index = EntityIndex(tables)

    occurrences = Counter()
    label_of: dict[str, Counter] = defaultdict(Counter)
    letters: dict[str, set] = defaultdict(set)
    totals = Counter()
    by_type_total = Counter()
    by_type_exact = Counter()
    for ner_file in sorted(run.glob("documents/*/ner.json")):
        for record in json.loads(ner_file.read_text(encoding="utf-8")):
            for e in record.get("entities", []):
                text, label = e["text"], e["label"]
                totals["entities"] += 1
                by_type_total[label] += 1
                if index.lookup(text) is not None:
                    totals["exact"] += 1
                    by_type_exact[label] += 1
                    continue
                # Single letters (initials, "ක" in addresses) are tagging noise, not names.
                if sum(ch.isalpha() for ch in text) < 2:
                    totals["noise"] += 1
                    continue
                occurrences[text] += 1
                label_of[text][label] += 1
                letters[text].add(ner_file.parent.name)

    missed = [t for t, _ in occurrences.most_common()]
    if args.max_entities:
        missed = missed[: args.max_entities]
    print(f"Entities: {totals['entities']}, found exact: {totals['exact']}, "
          f"distinct missed: {len(occurrences)}; asking the LLM about {len(missed)}")

    bases: dict[str, str] = {}
    calls = failed = tok_in = tok_out = 0
    seconds = 0.0
    for start in range(0, len(missed), args.batch):
        batch = missed[start: start + args.batch]
        answer, s, ti, to = ask(provider, lang, batch)
        calls += 1
        seconds += s
        tok_in += ti
        tok_out += to
        failed += len(batch) - len(answer)
        for i, base in answer.items():
            bases[batch[i]] = base
        print(f"  [{start + len(batch)}/{len(missed)}] {s:.1f}s")

    rows = []
    gained = Counter()
    gained_by_type = Counter()
    for text in missed:
        label = label_of[text].most_common(1)[0][0]
        base = bases.get(text)
        hit = index.lookup(base) if base else None
        if hit:
            gained["distinct"] += 1
            gained["occurrences"] += occurrences[text]
            gained_by_type[label] += occurrences[text]
        rows.append([label, text, occurrences[text], sorted(letters[text])[0],
                     base if base is not None else "(no answer)",
                     "no" if base is None or base == text else "yes",
                     "yes" if hit else "no",
                     hit[0] if hit else "", hit[1] if hit else "", ""])

    def pct(a, b):
        return round(100 * a / b, 2) if b else None

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = f"LLM base form before table lookup - {args.direction} - {run.name}"
    ws["A1"].font = Font(bold=True, size=14)
    header = ["Type", "Entities", "Found exact", "Extra found via LLM base form",
              "Found exact (%)", "Found exact + LLM (%)", "Gain (points)"]
    for col, value in enumerate(header, start=1):
        c = ws.cell(row=3, column=col, value=value)
        c.font, c.fill = BOLD, HEAD_FILL
    row = 3
    for label in sorted(by_type_total):
        row += 1
        n, ex, g = by_type_total[label], by_type_exact[label], gained_by_type[label]
        for col, value in enumerate([label, n, ex, g, pct(ex, n), pct(ex + g, n), pct(g, n)],
                                    start=1):
            ws.cell(row=row, column=col, value=value)
    row += 1
    n, ex, g = totals["entities"], totals["exact"], gained["occurrences"]
    for col, value in enumerate(["All", n, ex, g, pct(ex, n), pct(ex + g, n), pct(g, n)],
                                start=1):
        ws.cell(row=row, column=col, value=value).font = BOLD
    row += 2
    info = [
        ("Model", f"{settings.llm.model} (no cache)"),
        ("Single-letter spans skipped (tagging noise, occurrences)", totals["noise"]),
        ("Distinct missed entities sent to the LLM", len(missed)),
        ("Distinct missed entities in the run", len(occurrences)),
        ("Distinct entities found via LLM base form", gained["distinct"]),
        ("LLM changed the entity", sum(1 for r in rows if r[5] == "yes")),
        ("No answer (parse failure)", failed),
        ("LLM calls", calls),
        ("Entities per call", args.batch),
        ("LLM time, total (s)", round(seconds, 2)),
        ("LLM time per call (s)", round(seconds / calls, 2) if calls else None),
        ("Input tokens, total", tok_in),
        ("Output tokens, total", tok_out),
    ]
    if args.max_entities:
        info.insert(0, ("NOTE", f"test on the {args.max_entities} most frequent missed "
                                "entities only; the gain is partial"))
    for k, v in info:
        ws.cell(row=row, column=1, value=k).font = BOLD
        ws.cell(row=row, column=2, value=v)
        row += 1
    for i, w in enumerate([40, 11, 12, 16, 14, 16, 12], start=1):
        ws.column_dimensions[get_column_letter(i)].width = w

    sample = list(range(len(rows)))
    random.Random(12345).shuffle(sample)
    check = set(sample[: args.sample])
    for i, r in enumerate(rows):
        r.append("check" if i in check else "")
    sheet(wb.create_sheet("LLM base forms"),
          ["Type", "Entity (as tagged)", "Occurrences", "Example letter", "LLM base form",
           "Changed?", "Found in table?", "Table term", "Table", "Correct? (Y/N)",
           "In manual sample"],
          rows, [7, 34, 11, 22, 34, 9, 10, 34, 22, 12, 12])

    out = Path(args.out) if args.out else run / f"{run.name}_llm_base_form.xlsx"
    try:
        wb.save(out)
    except PermissionError:
        raise SystemExit(f"Cannot write {out}: close it in Excel, or pass --out") from None
    print(f"Extra found via LLM base form: {gained['occurrences']} occurrences "
          f"({gained['distinct']} distinct) | calls {calls}, {seconds:.1f}s, "
          f"tokens {tok_in}/{tok_out}")
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
