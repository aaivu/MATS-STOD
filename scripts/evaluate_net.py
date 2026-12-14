"""Named Entity Translation (NET) evaluation across translation runs.

Steps (the evaluation plan):
 1. Input: source, reference and generated translation per document.
 2. XLM-R tags PER, LOC, ORG and MISC in all three texts.
 3. Source entities are aligned to reference entities (cross-script: table evidence,
    Sinhala<->Tamil transliteration similarity, entity type and position, Hungarian
    assignment). Each aligned reference entity is then looked for in the output.
 4. Matching levels: exact, normalised (invisible characters, punctuation, spelling
    variants, case endings) and similarity (chrF >= threshold).
 5. Entity Translation Accuracy = matched / aligned entities, overall and per type,
    reported cumulatively per level.
 6. Error analysis: missing, incorrect, near miss, case-ending only, type mismatch,
    unaligned, table term ignored.
 7. System comparison: ETA, chrF++, time per document, LLM calls and tokens.

The gold is the entity as written in the human reference, never the entity table
(the table is only used as evidence for alignment).

Usage (from the project folder; the NER model comes from MATS_STOD_NER_MODEL in .env):
  .venv\\Scripts\\python.exe scripts\\evaluate_net.py --direction si-ta ^
      --run experiments\\ner_fewshot\\ner_fewshot_si-ta_390docs_v2 --name "NER+LLM" ^
      --run experiments\\ner_table\\ner_table_si-ta_360docs --name "NER+table" --max-docs 10
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from sacrebleu.metrics import CHRF  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from mats_stod.ner.normalize import clean, load_variants, normalized_words  # noqa: E402
from mats_stod.ner.translit import fold, transliterate  # noqa: E402

TYPES = ["PER", "LOC", "ORG", "MISC"]
LEVELS = ["exact", "normalised", "similarity"]
_CHRF = CHRF()  # character n-grams only, for entity strings
_CHRF_PP = CHRF(word_order=2)  # chrF++ for whole documents, as in export_run_excel.py
_TRAILING = ".,:;()'\"“”‘’"

#: Alignment thresholds (source <-> reference). An alignment needs real lexical
#: evidence; type and position only break ties between candidates.
MIN_LEXICAL = 35.0
MIN_TOTAL = 45.0
#: Minimum chrF for an unmatched rendering to count as "incorrect" rather than "missing".
MIN_RESEMBLANCE = 30.0


# --------------------------------------------------------------------------- tagging
def load_tagger():
    from mats_stod.config import load_settings
    from mats_stod.io.env import load_env_file
    from mats_stod.ner.tagger import build_tagger

    load_env_file()
    settings = load_settings(overrides={"ner": {"enabled": True, "entity_table": None}})
    return build_tagger(settings)


def tag_text(tagger, text: str) -> list[dict[str, Any]]:
    """Same procedure as NerAgent.extract: line by line, offsets into the text."""
    from mats_stod.ner.tagger import _LINE, _WHITESPACE

    entities = []
    length = max(len(text), 1)
    for line in _LINE.finditer(text):
        if not line.group().strip():
            continue
        for item in tagger.tag(line.group().translate(_WHITESPACE)):
            label = str(item.get("entity_group", "")).removeprefix("B-").removeprefix("I-")
            if label not in TYPES:
                continue
            start = int(item["start"]) + line.start()
            end = int(item["end"]) + line.start()
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            span = text[start:end].strip().rstrip(_TRAILING).strip()
            # Numbers, dates and amounts (e.g. "40", "2014/11/04", "400ක") are tagged MISC
            # by the model but are not named entities; single letters are tagging noise.
            if sum(ch.isalpha() for ch in span) < 2:
                continue
            entities.append({"text": span, "label": label, "start": start,
                             "pos": round(start / length, 4),
                             "score": round(float(item.get("score", 0.0)), 4)})
    return entities


# --------------------------------------------------------------------------- matching
def entity_chrf(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return _CHRF.sentence_score(a, [b]).score


def windows(words: list[str], size: int) -> list[tuple[int, int]]:
    return [(i, i + size) for i in range(0, max(len(words) - size + 1, 0))]


def match_in_output(ref: str, output: str, output_words_raw: list[str],
                    output_norm: list[str], variants, threshold: float,
                    lang: str, hyp_ents: list[dict] | None = None) -> dict[str, Any]:
    """Best match of one reference entity in the generated translation.

    Candidates are, first, the entities XLM-R tagged in the translation (any type: the
    tagger's type labels are noisy), and second, as a fallback for entities the tagger
    missed, every word window of the translation text. Each level takes the first
    candidate that passes; similarity takes the best chrF over all candidates.
    """
    hyp_ents = hyp_ents or []
    ref_clean = clean(ref)
    ref_norm = normalized_words(ref, variants, lang)
    n = len(ref_norm)

    # Level 1: exact.
    for h in hyp_ents:
        if clean(h["text"]) == ref_clean:
            return {"level": "exact", "chrf": 100.0, "span": h["text"], "via": "entity"}
    if ref_clean and f" {ref_clean} " in f" {clean(output)} ":
        return {"level": "exact", "chrf": 100.0, "span": ref.strip(), "via": "text"}

    # Level 2: normalised (invisible characters, punctuation, variants, case endings).
    for h in hyp_ents:
        if normalized_words(h["text"], variants, lang) == ref_norm:
            return {"level": "normalised", "chrf": 100.0, "span": h["text"], "via": "entity"}
    if n and n <= len(output_norm):
        for i, j in windows(output_norm, n):
            if output_norm[i:j] == ref_norm:
                return {"level": "normalised", "chrf": 100.0,
                        "span": " ".join(output_words_raw[i:j]), "via": "text"}

    # Level 3: similarity (best chrF over generated entities and text windows).
    best = {"level": None, "chrf": 0.0, "span": "", "via": ""}
    ref_joined = " ".join(ref_norm)
    for h in hyp_ents:
        score = entity_chrf(" ".join(normalized_words(h["text"], variants, lang)), ref_joined)
        if score > best["chrf"]:
            best = {"level": None, "chrf": round(score, 1), "span": h["text"], "via": "entity"}
    ref_chars = set(ref_joined.replace(" ", ""))
    for size in {max(n - 1, 1), n, n + 1}:
        for i, j in windows(output_norm, size):
            # Cheap filter: skip windows sharing under a third of the entity's letters.
            window_chars = set("".join(output_norm[i:j]))
            if len(ref_chars & window_chars) < len(ref_chars) / 3:
                continue
            score = entity_chrf(" ".join(output_norm[i:j]), ref_joined)
            if score > best["chrf"]:
                best = {"level": None, "chrf": round(score, 1),
                        "span": " ".join(output_words_raw[i:j]), "via": "text"}
    if best["chrf"] >= threshold:
        best["level"] = "similarity"
    return best


# --------------------------------------------------------------------------- alignment
def align_source_reference(src_ents, ref_ents, source, target, table, variants):
    """Hungarian assignment of source to reference entities; returns pairs and leftovers."""
    if not src_ents or not ref_ents:
        return [], list(range(len(src_ents))), list(range(len(ref_ents)))
    total = np.zeros((len(src_ents), len(ref_ents)))
    lexical = np.zeros_like(total)
    evidence = [[""] * len(ref_ents) for _ in src_ents]
    ref_norms = [" ".join(normalized_words(r["text"], variants, target)) for r in ref_ents]
    ref_folded = [fold(r) for r in ref_norms]
    for i, s in enumerate(src_ents):
        term = table.get(clean(s["text"]))
        term_norm = " ".join(normalized_words(term, variants, target)) if term else None
        translit = fold(" ".join(normalized_words(transliterate(s["text"], source, target),
                                                  variants, target)))
        for j, r in enumerate(ref_ents):
            if term_norm and term_norm == ref_norms[j]:
                lex, how = 100.0, "table"
            else:
                lex, how = entity_chrf(translit, ref_folded[j]), "transliteration"
            same_type = s["label"] == r["label"]
            position = max(0.0, 1.0 - abs(s["pos"] - r["pos"]) * 4)
            lexical[i, j] = lex
            total[i, j] = 0.7 * lex + (10 if same_type else 0) + 20 * position
            evidence[i][j] = how
    rows, cols = linear_sum_assignment(-total)
    pairs, used_s, used_r = [], set(), set()
    for i, j in zip(rows, cols):
        if lexical[i, j] >= MIN_LEXICAL and total[i, j] >= MIN_TOTAL:
            pairs.append((i, j, round(float(total[i, j]), 1), evidence[i][j],
                          round(float(lexical[i, j]), 1)))
            used_s.add(i)
            used_r.add(j)
    return (pairs, [i for i in range(len(src_ents)) if i not in used_s],
            [j for j in range(len(ref_ents)) if j not in used_r])


# --------------------------------------------------------------------------- run data
def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_tables(source: str, target: str) -> dict[str, str]:
    from mats_stod.ner.table import load_entity_table

    merged: dict[str, str] = {}
    for name in ("si-ta.json", "address-segments-si-ta.json"):
        path = ROOT / "data" / "named_enities" / name
        if path.is_file():
            for key, value in load_entity_table(str(path), source, target).items():
                merged.setdefault(clean(key), value)
    return merged


def trace_costs(run: Path, doc_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Per document: LLM calls, cache hits, tokens, LLM seconds and wall-clock seconds.

    Uses the invocation that last translated the document, so resumed runs do not add
    the time of earlier, interrupted attempts.
    """
    db = run / ".workflow_trace.sqlite"
    out: dict[str, dict[str, Any]] = {}
    if not db.exists():
        return out
    wanted = set(doc_ids)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT invocation_id, kind, payload, outcome FROM trace_entries "
        "WHERE kind IN ('stage','prompt_call') AND json_extract(payload,'$.doc_id') IS NOT NULL"
    )
    per_doc: dict[str, list] = defaultdict(list)
    for inv, kind, payload, outcome in rows:
        p = json.loads(payload)
        if p.get("doc_id") in wanted:
            per_doc[p["doc_id"]].append((inv, kind, p, json.loads(outcome) if outcome else {}))
    con.close()
    for doc, entries in per_doc.items():
        translated = [e[0] for e in entries if e[1] == "prompt_call"
                      and e[2].get("purpose") == "translation" and e[3].get("status")]
        inv = max(translated) if translated else max(e[0] for e in entries)
        mine = [e for e in entries if e[0] == inv]
        calls = [e for e in mine if e[1] == "prompt_call"]
        starts = [e[2]["started_at"] for e in mine if e[2].get("started_at")]
        ends = [e[3]["finished_at"] for e in mine if e[3].get("finished_at")]
        wall = None
        if starts and ends:
            wall = (datetime.fromisoformat(max(ends)) -
                    datetime.fromisoformat(min(starts))).total_seconds()
        by_purpose: dict[str, float] = defaultdict(float)
        for _, _, p, o in calls:
            by_purpose[p.get("purpose", "?")] += float(o.get("latency_s") or 0.0)
        out[doc] = {
            "llm_calls": len(calls),
            "cache_hits": sum(1 for _, _, _, o in calls if o.get("provider_invoked") is False),
            "tokens_in": sum(int(o.get("tokens_in") or 0) for _, _, _, o in calls),
            "tokens_out": sum(int(o.get("tokens_out") or 0) for _, _, _, o in calls),
            "llm_seconds": round(sum(by_purpose.values()), 3),
            "seconds_by_purpose": {k: round(v, 3) for k, v in by_purpose.items()},
            "wall_seconds": round(wall, 3) if wall is not None else None,
        }
    return out


def table_ignored(run: Path, doc: str) -> list[str]:
    f = run / "documents" / doc / "entity_lookup.json"
    if not f.exists():
        return []
    return [r["source_text"] for r in read_json(f)
            if r.get("status") == "found" and r.get("term_in_output") is False]


# --------------------------------------------------------------------------- evaluation
def evaluate(args) -> None:
    source, target = args.direction.split("-")
    runs = [Path(r) for r in args.run]
    names = args.name or [r.name for r in runs]
    if len(names) != len(runs):
        raise SystemExit("Give one --name per --run (or none).")
    variants = load_variants(str(ROOT / "data" / "named_enities" / "spelling_variants.json"))

    def done(run: Path) -> set[str]:
        return {d.name for d in (run / "documents").iterdir()
                if (d / "translation.txt").exists() and (d / "evaluation_input.json").exists()}

    common = sorted(set.intersection(*(done(r) for r in runs)))
    all_docs = sorted(set.union(*(done(r) for r in runs)))
    docs = common[: args.max_docs] if args.max_docs else common
    print(f"Documents translated by every run: {len(common)}; evaluating {len(docs)}")

    print("Loading NER model and entity tables ...")
    started = time.perf_counter()
    tagger = load_tagger()
    table = load_tables(source, target)
    print(f"  ready in {time.perf_counter() - started:.1f}s ({len(table)} table entries)")

    entity_rows, unaligned_rows, doc_rows, threshold_rows = [], [], [], []
    counts = {n: {"aligned": 0, "by_level": Counter(), "by_type": defaultdict(Counter),
                  "outcomes": Counter(), "errors": Counter(), "doc": {}} for n in names}
    costs = {n: trace_costs(r, docs) for n, r in zip(names, runs)}
    chrf_pp = {n: [] for n in names}

    for k, doc in enumerate(docs, start=1):
        evaluation = read_json(runs[0] / "documents" / doc / "evaluation_input.json")
        src_text, ref_text = evaluation.get("source") or "", evaluation.get("reference") or ""
        src_ents = tag_text(tagger, src_text)
        ref_ents = tag_text(tagger, ref_text)
        pairs, un_src, un_ref = align_source_reference(src_ents, ref_ents, source, target,
                                                      table, variants)
        for i in un_src:
            unaligned_rows.append([doc, "source", src_ents[i]["label"], src_ents[i]["text"]])
        for j in un_ref:
            unaligned_rows.append([doc, "reference", ref_ents[j]["label"], ref_ents[j]["text"]])

        for name, run in zip(names, runs):
            hyp_text = (run / "documents" / doc / "translation.txt").read_text(encoding="utf-8")
            hyp_ents = tag_text(tagger, hyp_text)
            raw_words = clean(hyp_text).split()
            norm_words = normalized_words(hyp_text, variants, target)
            if len(raw_words) != len(norm_words):  # keep raw and normalised aligned
                raw_words = norm_words
            c = counts[name]
            doc_matched = doc_total = 0
            ignored = set(clean(t) for t in table_ignored(run, doc))
            for i, j, align_score, evidence, lexical in pairs:
                s, r = src_ents[i], ref_ents[j]
                m = match_in_output(r["text"], hyp_text, raw_words, norm_words, variants,
                                    args.threshold, target, hyp_ents)
                level = m["level"]
                if level:
                    outcome = "correct"
                else:
                    # "incorrect": the output has a rendering resembling the reference
                    # entity (best generated entity or text window); otherwise "missing".
                    outcome = "incorrect" if m["chrf"] >= MIN_RESEMBLANCE else "missing"
                    if outcome == "missing":
                        m["span"], m["via"] = "", ""
                errors = []
                if outcome != "correct":
                    errors.append(outcome)
                    if m["chrf"] >= args.threshold - 10:
                        errors.append("near miss")
                if level == "normalised":
                    errors.append("case ending / spelling only")
                if s["label"] != r["label"]:
                    errors.append("type mismatch (source vs reference)")
                in_table = clean(s["text"]) in table
                if clean(s["text"]) in ignored:
                    errors.append("table term ignored")
                c["aligned"] += 1
                doc_total += 1
                c["by_type"][r["label"]]["aligned"] += 1
                if level:
                    doc_matched += 1
                    c["by_level"][level] += 1
                    c["by_type"][r["label"]][level] += 1
                c["outcomes"][outcome] += 1
                for e in errors:
                    c["errors"][e] += 1
                entity_rows.append([
                    doc, name, r["label"], s["text"], r["text"], m["span"],
                    level or "-", m["chrf"], outcome, "; ".join(errors),
                    "yes" if in_table else "no", evidence, lexical, align_score,
                    {"entity": "XLM-R entity", "text": "text search"}.get(m.get("via"), ""), "",
                ])
                if args.threshold - 30 <= m["chrf"] < 100:
                    threshold_rows.append([doc, name, r["label"], r["text"], m["span"],
                                           m["chrf"], ""])
            c["errors"]["source entity unaligned"] += len(un_src) if name == names[0] else 0
            c["doc"][doc] = (doc_matched, doc_total)
            chrf_pp[name].append(_CHRF_PP.corpus_score([hyp_text.strip()],
                                                       [[ref_text.strip()]]).score)
        print(f"  [{k}/{len(docs)}] {doc}: {len(src_ents)} source / {len(ref_ents)} reference "
              f"entities, {len(pairs)} aligned")
    for name in names[1:]:  # unaligned source entities are the same for every system
        counts[name]["errors"]["source entity unaligned"] = \
            counts[names[0]]["errors"]["source entity unaligned"]

    write_report(args, names, runs, docs, common, all_docs, counts, costs, chrf_pp,
                 entity_rows, unaligned_rows, threshold_rows)


# --------------------------------------------------------------------------- report
def eta(matched: int, total: int) -> float | None:
    return round(100 * matched / total, 2) if total else None


def bootstrap_diff(base: dict, other: dict, docs: list[str], n: int = 1000) -> tuple:
    rng = random.Random(12345)
    diffs = []
    for _ in range(n):
        sample = [rng.choice(docs) for _ in docs]
        bm = sum(base[d][0] for d in sample); bt = sum(base[d][1] for d in sample)  # noqa: E702
        om = sum(other[d][0] for d in sample); ot = sum(other[d][1] for d in sample)  # noqa: E702
        if bt and ot:
            diffs.append(100 * om / ot - 100 * bm / bt)
    if not diffs:
        return None, None
    diffs.sort()
    return round(diffs[int(0.025 * len(diffs))], 2), round(diffs[int(0.975 * len(diffs)) - 1], 2)


BOLD = Font(bold=True)
TITLE = Font(bold=True, size=14)
HEAD_FILL = PatternFill("solid", fgColor="DDEBF7")


def header(ws, row: int, values: list) -> None:
    for col, value in enumerate(values, start=1):
        cell = ws.cell(row=row, column=col, value=value)
        cell.font = BOLD
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")


def sheet_table(ws, headers: list, rows: list, widths: list) -> None:
    header(ws, 1, headers)
    for row in rows:
        ws.append(row)
    ws.freeze_panes = "B2"
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


ENTITY_HEADERS = ["Letter ID", "System", "Type", "Source entity", "Reference entity (gold)",
                  "Generated (best match)", "Matched level", "chrF", "Outcome", "Errors",
                  "In table?", "Alignment evidence", "Alignment lexical score",
                  "Alignment score", "Generated found by", "Manual check (Y/N)"]


def write_report(args, names, runs, docs, common, all_docs, counts, costs, chrf_pp,
                 entity_rows, unaligned_rows, threshold_rows) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Report"
    ws["A1"] = f"Named Entity Translation (NET) evaluation - {args.direction}"
    ws["A1"].font = TITLE
    info = [
        ("Date", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Documents evaluated", len(docs)),
        ("Documents translated by every run", len(common)),
        ("Documents missing from at least one run", len(all_docs) - len(common)),
        ("Similarity threshold (chrF)", args.threshold),
        ("Gold", "entities in the human reference (the entity table is not used as gold)"),
    ]
    for r, (k, v) in enumerate(info, start=2):
        ws.cell(row=r, column=1, value=k).font = BOLD
        ws.cell(row=r, column=2, value=v)

    row = len(info) + 3
    ws.cell(row=row, column=1, value="Table 1. System comparison").font = BOLD
    row += 1
    header(ws, row, ["System", "Aligned entities", "ETA exact (%)", "ETA +normalised (%)",
                     "ETA +similarity (%)", "Correct", "Incorrect", "Missing", "chrF++ (avg)",
                     "Wall-clock time / doc (s)", "LLM time / doc (s)", "LLM calls / doc",
                     "Input tokens / doc", "Output tokens / doc", "Cache hits (%)",
                     "ETA diff vs first, 95% CI"])
    base = counts[names[0]]["doc"]
    for name in names:
        c = counts[name]
        lv = c["by_level"]
        cost = [costs[name].get(d) for d in docs if costs[name].get(d)]

        def avg(key, cost=cost):
            values = [x[key] for x in cost if x.get(key) is not None]
            return round(sum(values) / len(values), 2) if values else None

        calls = sum(x["llm_calls"] for x in cost)
        hits = sum(x["cache_hits"] for x in cost)
        ci = "-" if name == names[0] else "{} to {}".format(
            *bootstrap_diff(base, c["doc"], docs))
        row += 1
        for col, value in enumerate([
            name, c["aligned"],
            eta(lv["exact"], c["aligned"]),
            eta(lv["exact"] + lv["normalised"], c["aligned"]),
            eta(lv["exact"] + lv["normalised"] + lv["similarity"], c["aligned"]),
            c["outcomes"]["correct"], c["outcomes"]["incorrect"], c["outcomes"]["missing"],
            round(sum(chrf_pp[name]) / len(chrf_pp[name]), 2) if chrf_pp[name] else None,
            avg("wall_seconds"), avg("llm_seconds"), avg("llm_calls"),
            avg("tokens_in"), avg("tokens_out"),
            round(100 * hits / calls, 1) if calls else None, ci,
        ], start=1):
            ws.cell(row=row, column=col, value=value)

    row += 2
    ws.cell(row=row, column=1, value="Table 2. ETA by entity type (+similarity, %)").font = BOLD
    row += 1
    header(ws, row, ["System"] + [f"{t} ETA (%)" for t in TYPES] + [f"{t} n" for t in TYPES])
    for name in names:
        bt = counts[name]["by_type"]
        row += 1
        values = [name]
        for t in TYPES:
            matched = sum(bt[t][lvl] for lvl in LEVELS)
            values.append(eta(matched, bt[t]["aligned"]))
        values += [bt[t]["aligned"] for t in TYPES]
        for col, value in enumerate(values, start=1):
            ws.cell(row=row, column=col, value=value)

    row += 2
    ws.cell(row=row, column=1, value="Table 3. Error analysis (entity counts)").font = BOLD
    row += 1
    categories = ["missing", "incorrect", "near miss", "case ending / spelling only",
                  "type mismatch (source vs reference)", "table term ignored",
                  "source entity unaligned"]
    header(ws, row, ["System"] + categories)
    for name in names:
        row += 1
        for col, value in enumerate([name] + [counts[name]["errors"][e] for e in categories],
                                    start=1):
            ws.cell(row=row, column=col, value=value)

    row += 2
    ws.cell(row=row, column=1, value="Method").font = BOLD
    for line in [
        "1. Input: source, reference and generated translation of each document.",
        "2. XLM-R tags PER, LOC, ORG and MISC entities in all three texts; spans with fewer "
        "than two letters (numbers, dates, amounts) are not named entities and are skipped.",
        "3. Source entities are aligned to reference entities (Hungarian assignment on "
        "table evidence / transliteration chrF, type and position); unaligned ones are excluded.",
        "4. Each aligned reference entity is compared with the entities XLM-R found in the "
        "output (any type), and with the output text as a fallback for tagger misses: exact, "
        "normalised (invisible chars, punctuation, spelling variants, case endings), "
        "similarity (chrF >= threshold).",
        "5. ETA = matched / aligned entities, cumulative per level, overall and per type.",
        "6. Unmatched entities: 'incorrect' if the output has a rendering resembling the "
        "reference entity (chrF >= 30), else 'missing'.",
        "7. Time and tokens come from the run's workflow trace (invocation that produced the "
        "document); cache hits mark timings that are not real model calls.",
    ]:
        row += 1
        ws.cell(row=row, column=1, value=line)
    ws.column_dimensions["A"].width = 30
    for col in range(2, 17):
        ws.column_dimensions[get_column_letter(col)].width = 15
    ws.freeze_panes = "A2"

    sheet_table(wb.create_sheet("Entities"), ENTITY_HEADERS, entity_rows, [22, 16, 7, 32, 32, 32, 12, 7, 10, 30, 9, 15, 10, 10, 14, 12])

    error_rows = [r for r in entity_rows if r[8] != "correct" or r[9]]
    sheet_table(wb.create_sheet("Errors"),
                ["Letter ID", "System", "Type", "Source entity", "Reference entity (gold)",
                 "Generated (best match)", "Matched level", "chrF", "Outcome", "Errors"],
                [r[:10] for r in error_rows], [22, 16, 7, 32, 32, 32, 12, 7, 10, 30])

    sheet_table(wb.create_sheet("Unaligned"),
                ["Letter ID", "Side", "Type", "Entity"], unaligned_rows, [22, 10, 7, 45])

    per_doc = []
    for d in docs:
        line = [d]
        for name in names:
            m, t = counts[name]["doc"].get(d, (0, 0))
            cost = costs[name].get(d, {})
            line += [t, m, eta(m, t), cost.get("wall_seconds"), cost.get("llm_seconds")]
        per_doc.append(line)
    doc_headers = ["Letter ID"]
    for name in names:
        doc_headers += [f"{name}: aligned", f"{name}: matched", f"{name}: ETA (%)",
                        f"{name}: wall-clock (s)", f"{name}: LLM time (s)"]
    sheet_table(wb.create_sheet("Per-doc"), doc_headers, per_doc,
                [22] + [12] * (len(doc_headers) - 1))

    sheet_table(wb.create_sheet("Threshold check"),
                ["Letter ID", "System", "Type", "Reference entity", "Generated (best match)",
                 "chrF", "Same entity? (Y/N)"],
                threshold_rows, [22, 16, 7, 35, 35, 7, 16])

    out = Path(args.out) if args.out else (
        ROOT / "experiments" / "net_eval" /
        f"net_report_{args.direction}_{len(docs)}docs.xlsx")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        wb.save(out)
    except PermissionError:
        raise SystemExit(f"Cannot write {out}: close it in Excel, or pass --out with another "
                         "file name.") from None
    for name, run in zip(names, runs):
        c = counts[name]
        lv = c["by_level"]
        (run / "net_results.json").write_text(json.dumps({
            "direction": args.direction, "documents": len(docs), "threshold": args.threshold,
            "aligned": c["aligned"],
            "eta_exact": eta(lv["exact"], c["aligned"]),
            "eta_normalised": eta(lv["exact"] + lv["normalised"], c["aligned"]),
            "eta_similarity": eta(sum(lv.values()), c["aligned"]),
            "outcomes": dict(c["outcomes"]), "errors": dict(c["errors"]),
            "by_type": {t: {"aligned": c["by_type"][t]["aligned"],
                            "eta_similarity": eta(sum(c["by_type"][t][lvl] for lvl in LEVELS),
                                                  c["by_type"][t]["aligned"])} for t in TYPES},
            "entity_headers": ENTITY_HEADERS,
            "entities": [r for r in entity_rows if r[1] == name],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report written to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direction", required=True, choices=["si-ta", "ta-si"])
    parser.add_argument("--run", action="append", required=True, help="Run folder (repeat).")
    parser.add_argument("--name", action="append", help="Display name per --run (repeat).")
    parser.add_argument("--max-docs", type=int, help="Evaluate only the first N common documents.")
    parser.add_argument("--threshold", type=float, default=70.0,
                        help="chrF threshold for the similarity level (calibrate by manual check).")
    parser.add_argument("--out", help="Output .xlsx (default experiments/net_eval/...).")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
