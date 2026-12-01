"""Benchmark a GPU-served model on Sinhala<->Tamil document translation.

Standalone: reads only benchmark/ (prompts, models.yaml, data/) and writes only
benchmark/outputs/ and benchmark/results/. It never touches runs/, configs/ or
data/ of the main pipeline. From the main package it imports only the metric
code (xCOMET/COMET), so scores are comparable with the rest of the project.

Per run it translates each paired document with the chosen prompt
(zero_shot / few_shot) and direction (si-ta / ta-si), scores it against the
reference, and writes one Excel workbook named after the model:

    benchmark/results/<model>/<model>.xlsx
        sheets: zero_shot_si-ta, zero_shot_ta-si, few_shot_si-ta, few_shot_ta-si
        columns: Document ID | <source> | <target reference> | Translated <target>
                 | chrF++ | BLEU | [xCOMET] | [COMET] | finish_reason | ...
    benchmark/results/<model>/summary.csv   (corpus-level score per sheet)

Re-running a prompt/direction replaces only that sheet; the other sheets are
kept. Translations are cached per document under benchmark/outputs/, so an
interrupted run resumes where it stopped (use --overwrite to redo).

Examples (from the repo root; see benchmark/README.md for more):
    uv run --extra openai python benchmark/run_benchmark.py \
        --model gemma4-12b --prompt zero_shot --direction si-ta --limit 3
    uv run --extra openai python benchmark/run_benchmark.py \
        --model gemma4-12b --prompt few_shot --direction both
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sacrebleu
import yaml
from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
PROMPTS = ("zero_shot", "few_shot")
DIRECTIONS = ("si-ta", "ta-si")
LANG = {"si": "Sinhala", "ta": "Tamil"}
SHEET_ORDER = [f"{p}_{d}" for p in PROMPTS for d in DIRECTIONS]
EXCEL_CELL_LIMIT = 32_000  # Excel's hard limit is 32,767 characters per cell

# Per-request detail columns shown after the scores in every sheet.
DETAIL_COLUMNS = [  # (header, row key)
    ("Status", "status"),
    ("Finish reason", "finish_reason"),
    ("Latency (s)", "latency_s"),
    ("Total time incl. retries (s)", "total_time_s"),
    ("Attempts", "attempts"),
    ("Input tokens", "tokens_in"),
    ("Output tokens", "tokens_out"),
    ("Total tokens", "tokens_total"),
    ("Reasoning tokens", "reasoning_tokens"),
    ("Output tokens/s", "output_tok_per_s"),
    ("Max tokens", "max_tokens"),
    ("Source chars", "src_chars"),
    ("Reference chars", "ref_chars"),
    ("Translation chars", "hyp_chars"),
    ("Length ratio (translation/reference)", "length_ratio"),
    ("Requested at (UTC)", "requested_at_utc"),
    ("From cache", "from_cache"),
]

ROW_FIELDS = ("finish_reason", "latency_s", "total_time_s", "attempts", "tokens_in",
              "tokens_out", "tokens_total", "reasoning_tokens", "output_tok_per_s",
              "max_tokens", "requested_at_utc", "error")


def status_of(rec: dict[str, Any]) -> str:
    if rec.get("error"):
        return "failed"
    if rec.get("finish_reason") == "length":
        return "truncated"
    if not (rec.get("translation") or "").strip():
        return "empty"
    return "ok"

# Same settings as the main pipeline (config.EvaluationSettings): chrF++ with
# word order 2, and BLEU without a tokeniser, since sacrebleu has none for
# Sinhala or Tamil.
CHRF = sacrebleu.metrics.CHRF(char_order=6, word_order=2, beta=2)
BLEU = sacrebleu.metrics.BLEU(tokenize="none")


# --------------------------------------------------------------------- setup

def load_dotenv(path: Path) -> None:
    """Minimal .env reader; existing environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        os.environ.setdefault(key, value.strip().strip('"').strip("'"))


def load_model_config(name: str) -> dict[str, Any]:
    cfg = yaml.safe_load((BENCH_DIR / "models.yaml").read_text(encoding="utf-8"))
    models = cfg.get("models") or {}
    if name not in models:
        sys.exit(f"error: model {name!r} not in benchmark/models.yaml "
                 f"(available: {', '.join(models) or 'none'})")
    merged = {**(cfg.get("defaults") or {}), **models[name]}
    base_url = merged.get("base_url") or os.environ.get(merged.get("base_url_env", ""), "")
    api_key = os.environ.get(merged.get("api_key_env", ""), "") or os.environ.get("LLM_API_KEY", "")
    if not base_url:
        sys.exit(f"error: no endpoint for {name}: set base_url in models.yaml "
                 f"or {merged.get('base_url_env')} in .env")
    if not api_key:
        sys.exit(f"error: API key not set: {merged.get('api_key_env')} (or LLM_API_KEY)")
    merged.update(base_url=base_url, api_key=api_key, key=name)
    return merged


def safe_name(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_") or "model"


# ---------------------------------------------------------------------- data

# Language markers, all case-insensitive, so Sinhala and Tamil names reduce to
# the same key:
#   Letters(T)_1395_aligned  -> letters_1395      "(S)"/"(T)" anywhere
#   DOC-L-545-T_aligned      -> doc-l-545         "-S"/"-T" (or _S/_T) at the end
#   OL-12-7-006t_aligned     -> ol-12-7-006       "s"/"t" right after the final digits
_ALIGNED_SUFFIX = re.compile(r"[-_ .]aligned$")
_LANG_MARKER = re.compile(r"-\([st]\)(?=-)|\([st]\)")
_TRAILING_MARKER = re.compile(r"(?:[-_ ][st]|(?<=\d)[st])$")


def match_key(stem: str) -> str:
    """Reduce a file name to a key shared by its Sinhala and Tamil versions."""
    key = unicodedata.normalize("NFC", stem).casefold().strip()
    key = _ALIGNED_SUFFIX.sub("", key)
    key = _LANG_MARKER.sub("", key)
    return _TRAILING_MARKER.sub("", key).strip(" -_")


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16-le").lstrip("﻿")
    if raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16-be").lstrip("﻿")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-16-le")


def load_pairs(data_dir: Path) -> list[dict[str, str]]:
    """Pair data/sinhala/*.txt with data/tamil/*.txt by normalised filename."""
    si_dir, ta_dir = data_dir / "sinhala", data_dir / "tamil"
    for d in (si_dir, ta_dir):
        if not d.is_dir():
            sys.exit(f"error: missing folder {d}")

    def index(folder: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() != ".txt":
                continue
            key = match_key(p.stem)
            if key in out:
                print(f"warning: duplicate match key {key!r}: {out[key].name}, {p.name} "
                      f"(keeping the first)", file=sys.stderr)
                continue
            out[key] = p
        return out

    si_files, ta_files = index(si_dir), index(ta_dir)
    pairs, empty = [], []
    for key in sorted(si_files):
        if key not in ta_files:
            continue
        si, ta = read_text(si_files[key]).strip(), read_text(ta_files[key]).strip()
        if not si or not ta:
            empty.append(si_files[key].name)
            continue
        doc_id = re.sub(r"[^\w-]+", "_", key).strip("_")
        pairs.append({"doc_id": doc_id, "si": si, "ta": ta})

    si_only = sorted(si_files[k].name for k in si_files.keys() - ta_files.keys())
    ta_only = sorted(ta_files[k].name for k in ta_files.keys() - si_files.keys())
    print(f"Paired documents: {len(pairs)}")
    for label, items in (("Sinhala with no Tamil match", si_only),
                         ("Tamil with no Sinhala match", ta_only),
                         ("Skipped, empty file", empty)):
        if items:
            print(f"{label} (skipped): {len(items)}")
            for name in items[:20]:
                print(f"  {name}")
            if len(items) > 20:
                print(f"  ... and {len(items) - 20} more")
    if not pairs:
        sys.exit("error: no paired documents found")
    return pairs


def load_examples(path: Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    examples = data.get("examples") or []
    if len(examples) != 5 or any(not e.get("si") or not e.get("ta") for e in examples):
        sys.exit(f"error: {path} must hold exactly 5 examples, each with 'si' and 'ta'")
    if any(str(e["si"]).startswith("REPLACE") for e in examples):
        sys.exit(f"error: fill in the real few-shot examples in {path} first")
    return examples


# -------------------------------------------------------------------- prompt

_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def render(template: str, values: dict[str, str]) -> str:
    """Single-pass substitution, so braces inside the document text are left alone."""
    return _PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def build_prompt(template: str, prompt: str, direction: str, source: str,
                 examples: list[dict[str, str]] | None) -> str:
    src, tgt = direction.split("-")
    values = {"src_lang": LANG[src], "tgt_lang": LANG[tgt], "source": source}
    if prompt == "few_shot":
        for i, ex in enumerate(examples or [], start=1):
            values[f"example_src_{i}"] = ex[src].strip()
            values[f"example_tgt_{i}"] = ex[tgt].strip()
    return render(template, values)


def clean_output(text: str, tgt_name: str) -> str:
    """Strip wrappers models sometimes add: code fences and a leading 'Tamil:' label."""
    text = text.strip()
    fence = re.fullmatch(r"```[\w-]*\n(.*?)\n?```", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    return re.sub(rf"^\s*(?:{tgt_name}|{tgt_name} translation)\s*:\s*", "", text,
                  flags=re.I).strip()


# ------------------------------------------------------------------- calling

def make_client(cfg: dict[str, Any]):
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("error: openai not installed; run with: uv run --extra openai python ...")
    return OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"],
                  timeout=cfg.get("timeout_s", 600), max_retries=0)


def translate(client, cfg: dict[str, Any], prompt_text: str, retries: int = 3) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": cfg["model"],
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": cfg.get("temperature", 0.0),
        "max_tokens": cfg.get("max_tokens", 4096),
    }
    if cfg.get("disable_thinking", True):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False},
                                "reasoning_effort": "none"}
    requested_at = datetime.now(UTC).isoformat(timespec="seconds")
    first_start = time.perf_counter()
    meta = {"requested_at_utc": requested_at, "max_tokens": kwargs["max_tokens"],
            "temperature": kwargs["temperature"]}
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            started = time.perf_counter()
            resp = client.chat.completions.create(**kwargs)
            latency = time.perf_counter() - started
            usage = resp.usage
            tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
            tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
            details = getattr(usage, "completion_tokens_details", None)
            return {
                **meta,
                "raw_output": resp.choices[0].message.content or "",
                "finish_reason": resp.choices[0].finish_reason,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "tokens_total": tokens_in + tokens_out,
                # Non-zero means the model still "thought" despite disable_thinking.
                "reasoning_tokens": int(getattr(details, "reasoning_tokens", 0) or 0),
                "latency_s": round(latency, 2),
                "total_time_s": round(time.perf_counter() - first_start, 2),
                "output_tok_per_s": round(tokens_out / latency, 2) if latency > 0 else None,
                "attempts": attempt,
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < retries:
                time.sleep(2 ** attempt)
    return {**meta, "raw_output": "", "finish_reason": "error", "tokens_in": 0,
            "tokens_out": 0, "tokens_total": 0, "reasoning_tokens": 0, "latency_s": None,
            "total_time_s": round(time.perf_counter() - first_start, 2),
            "output_tok_per_s": None, "attempts": retries, "error": str(last)[:500]}


# ------------------------------------------------------------------- scoring

def doc_scores(hyp: str, ref: str) -> dict[str, float | None]:
    if not hyp.strip():
        return {"chrf": 0.0, "bleu": 0.0}
    return {"chrf": round(CHRF.corpus_score([hyp], [[ref]]).score, 2),
            "bleu": round(BLEU.corpus_score([hyp], [[ref]]).score, 2)}


def learned_scores(kind: str, sources, hyps, refs, gpus: int, batch: int) -> list[float]:
    """xCOMET-lite / COMET via the main project's metric code (paragraph-level means)."""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    if kind == "xcomet":
        from mats_stod.evaluation.xcomet_metric import XCometMetric, score_documents_xcomet
        metric = XCometMetric("myyycroft/XCOMET-lite", batch, gpus,
                              str(REPO_ROOT / "vendor" / "xCOMET-lite"))
        return [round(s, 4) for s, _ in score_documents_xcomet(metric, sources, hyps, refs)]
    from mats_stod.evaluation.comet_metric import CometMetric, score_documents
    metric = CometMetric("Unbabel/wmt22-comet-da", batch, gpus)
    return [round(s, 4) for s in score_documents(metric, sources, hyps, refs)]


# --------------------------------------------------------------------- excel

def xl(value: Any) -> Any:
    if isinstance(value, str):
        value = ILLEGAL_CHARACTERS_RE.sub("", value)
        if len(value) > EXCEL_CELL_LIMIT:
            value = value[:EXCEL_CELL_LIMIT] + " …[truncated; full text in benchmark/outputs]"
    return value


def write_sheet(xlsx: Path, sheet: str, direction: str, rows: list[dict[str, Any]],
                learned: list[str]) -> None:
    src, tgt = direction.split("-")
    if xlsx.exists():
        wb = load_workbook(xlsx)
        if sheet in wb.sheetnames:
            del wb[sheet]
    else:
        wb = Workbook()
        wb.remove(wb.active)
    position = sum(1 for s in wb.sheetnames
                   if s in SHEET_ORDER and SHEET_ORDER.index(s) < SHEET_ORDER.index(sheet))
    ws = wb.create_sheet(sheet, index=position)

    columns = (  # (header, row key, width)
        [("Document ID", "doc_id", 22), (LANG[src], "source", 60), (LANG[tgt], "reference", 60),
         (f"Translated {LANG[tgt]}", "translation", 60), ("chrF++", "chrf", 9),
         ("BLEU", "bleu", 9)]
        + [({"xcomet": "xCOMET-lite", "comet": "COMET"}[k], k, 12) for k in learned]
        + [(header, key, 14) for header, key in DETAIL_COLUMNS]
        + [("Error", "error", 40)]
    )
    ws.append([header for header, _, _ in columns])
    for cell in ws[1]:
        cell.font = Font(name="Arial", bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    wrap = Alignment(wrap_text=True, vertical="top")
    for r in rows:
        ws.append([xl(r.get(key)) for _, key, _ in columns])
    for row in ws.iter_rows(min_row=2, max_col=4):
        for cell in row:
            cell.alignment = wrap
    for idx, (_, _, width) in enumerate(columns, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx)


def update_summary(path: Path, sheet: str, record: dict[str, Any]) -> None:
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = {r["sheet"]: r for r in csv.DictReader(f)}
    rows[sheet] = record
    fields = ["sheet", "model", "model_id", "prompt", "direction", "n_docs", "n_ok",
              "n_failed", "n_truncated", "n_empty", "n_from_cache", "corpus_chrf++",
              "corpus_bleu", "mean_chrf++", "mean_xcomet", "mean_comet",
              "total_latency_s", "mean_latency_s", "median_latency_s", "p95_latency_s",
              "max_latency_s", "run_wall_clock_s", "mean_output_tok_per_s",
              "total_tokens_in", "total_tokens_out", "total_tokens", "mean_tokens_in",
              "mean_tokens_out", "total_reasoning_tokens", "total_retries",
              "mean_length_ratio", "workers", "max_tokens", "temperature", "timestamp_utc"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for name in sorted(rows, key=lambda s: SHEET_ORDER.index(s) if s in SHEET_ORDER else 99):
            w.writerow(rows[name])


# ---------------------------------------------------------------------- main

def run_one(args, cfg, client, pairs, prompt: str, direction: str,
            examples, out_root: Path, results_dir: Path) -> None:
    src, tgt = direction.split("-")
    sheet = f"{prompt}_{direction}"
    template = (BENCH_DIR / "prompts" / f"{prompt}.txt").read_text(encoding="utf-8")
    cache_dir = out_root / prompt / direction
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {cfg['key']} | {sheet} | {len(pairs)} docs ===")

    def work(doc: dict[str, str]) -> dict[str, Any]:
        cache = cache_dir / f"{doc['doc_id']}.json"
        prompt_text = build_prompt(template, prompt, direction, doc[src], examples)
        prompt_sha = hashlib.sha256(prompt_text.encode()).hexdigest()[:16]
        cached = None
        if cache.exists() and not args.overwrite:
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved.get("prompt_sha") == prompt_sha:
                cached = saved
        retry = args.retry_truncated and cached is not None and status_of(cached) == "truncated"
        if cached is not None and not retry and (args.retry_truncated or not cached.get("error")):
            return {**cached, "_cached": True}
        if args.score_only or (args.retry_truncated and not retry):
            mode = "--score-only" if args.score_only else "--retry-truncated"
            return {"doc_id": doc["doc_id"], "raw_output": "", "translation": "",
                    "finish_reason": "missing", "error": f"no matching cached output ({mode})"}
        result = translate(client, cfg, prompt_text)
        record = {"doc_id": doc["doc_id"], "model": cfg["key"], "model_id": cfg["model"],
                  "prompt_version": prompt, "direction": direction, "prompt_sha": prompt_sha,
                  "translation": clean_output(result["raw_output"], LANG[tgt]),
                  **result, "prompt": prompt_text}
        if retry and (record["error"] or not record["translation"]):
            return {**cached, "_cached": True,
                    "_retry_error": record["error"] or "model returned empty output"}
        cache.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    results: dict[str, dict[str, Any]] = {}
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1 if args.score_only else args.workers) as pool:
        futures = {pool.submit(work, d): d["doc_id"] for d in pairs}
        for n, fut in enumerate(as_completed(futures), start=1):
            rec = fut.result()
            results[rec["doc_id"]] = rec
            status = "cached" if rec.get("_cached") else (rec["error"] and "FAILED") or "ok"
            if rec.get("finish_reason") == "length":
                status += " (TRUNCATED)"
            if rec.get("_retry_error"):
                status += f" (retry failed: {rec['_retry_error']})"
            print(f"[{n}/{len(pairs)}] {rec['doc_id']}: {status} | "
                  f"{rec.get('latency_s') or 0}s | in {rec.get('tokens_in') or 0} / "
                  f"out {rec.get('tokens_out') or 0} tok", flush=True)
    wall_clock = round(time.perf_counter() - wall_start, 2)

    rows = []
    for doc in pairs:  # keep corpus order, not completion order
        rec = results[doc["doc_id"]]
        hyp = rec.get("translation") or ""
        row = {"doc_id": doc["doc_id"], "source": doc[src], "reference": doc[tgt],
               "translation": hyp, **doc_scores(hyp, doc[tgt]),
               **{k: rec.get(k) for k in ROW_FIELDS},
               "status": status_of(rec), "from_cache": "yes" if rec.get("_cached") else "no",
               "src_chars": len(doc[src]), "ref_chars": len(doc[tgt]), "hyp_chars": len(hyp),
               "length_ratio": round(len(hyp) / len(doc[tgt]), 3) if doc[tgt] else None}
        if row["tokens_total"] is None and row["tokens_in"] is not None:  # older cache files
            row["tokens_total"] = (row["tokens_in"] or 0) + (row["tokens_out"] or 0)
        rows.append(row)

    learned = [k for k in ("xcomet", "comet") if getattr(args, k)]
    for kind in learned:
        print(f"Scoring {kind} on {len(rows)} documents ...")
        scores = learned_scores(kind, [r["source"] for r in rows],
                                [r["translation"] or " " for r in rows],
                                [r["reference"] for r in rows],
                                args.metric_gpus, args.metric_batch_size)
        for r, s in zip(rows, scores, strict=True):
            r[kind] = s

    xlsx = results_dir / f"{safe_name(cfg['key'])}.xlsx"
    write_sheet(xlsx, sheet, direction, rows, learned)

    hyps, refs = [r["translation"] for r in rows], [r["reference"] for r in rows]
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 4) if xs else ""

    def total(key):
        return sum(r.get(key) or 0 for r in rows)

    latencies = sorted(r["latency_s"] for r in rows if r.get("latency_s") is not None)

    def pct(q):
        return latencies[min(int(q * len(latencies)), len(latencies) - 1)] if latencies else ""

    count = {s: sum(1 for r in rows if r["status"] == s)
             for s in ("ok", "failed", "truncated", "empty")}
    summary = {
        "sheet": sheet, "model": cfg["key"], "model_id": cfg["model"], "prompt": prompt,
        "direction": direction, "n_docs": len(rows), "n_ok": count["ok"],
        "n_failed": count["failed"], "n_truncated": count["truncated"],
        "n_empty": count["empty"],
        "n_from_cache": sum(1 for r in rows if r["from_cache"] == "yes"),
        "total_latency_s": round(sum(latencies), 2), "mean_latency_s": mean(latencies),
        "median_latency_s": pct(0.5), "p95_latency_s": pct(0.95),
        "max_latency_s": latencies[-1] if latencies else "",
        "run_wall_clock_s": wall_clock,
        "mean_output_tok_per_s": mean([r.get("output_tok_per_s") for r in rows]),
        "total_tokens": total("tokens_total"),
        "mean_tokens_in": mean([r.get("tokens_in") for r in rows]),
        "mean_tokens_out": mean([r.get("tokens_out") for r in rows]),
        "total_reasoning_tokens": total("reasoning_tokens"),
        "total_retries": sum(max((r.get("attempts") or 1) - 1, 0) for r in rows),
        "mean_length_ratio": mean([r["length_ratio"] for r in rows]),
        "workers": args.workers, "max_tokens": cfg.get("max_tokens"),
        "temperature": cfg.get("temperature"),
        "corpus_chrf++": round(CHRF.corpus_score(hyps, [refs]).score, 2),
        "corpus_bleu": round(BLEU.corpus_score(hyps, [refs]).score, 2),
        "mean_chrf++": mean([r["chrf"] for r in rows]),
        "mean_xcomet": mean([r["xcomet"] for r in rows]) if "xcomet" in learned else "",
        "mean_comet": mean([r["comet"] for r in rows]) if "comet" in learned else "",
        "total_tokens_in": total("tokens_in"),
        "total_tokens_out": total("tokens_out"),
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    update_summary(results_dir / "summary.csv", sheet, summary)
    print(f"--> {sheet}: chrF++ {summary['corpus_chrf++']} | BLEU {summary['corpus_bleu']}"
          + (f" | xCOMET {summary['mean_xcomet']}" if summary["mean_xcomet"] != "" else "")
          + (f" | COMET {summary['mean_comet']}" if summary["mean_comet"] != "" else "")
          + f" | failed {summary['n_failed']} | truncated {summary['n_truncated']}")
    print(f"    time: wall {wall_clock}s, mean {summary['mean_latency_s']}s/doc, "
          f"p95 {summary['p95_latency_s']}s | tokens: {summary['total_tokens_in']} in / "
          f"{summary['total_tokens_out']} out")
    print(f"    sheet '{sheet}' written to {xlsx}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Key from benchmark/models.yaml")
    p.add_argument("--prompt", required=True,
                   help="zero_shot | few_shot | all  (zero-shot / few-shot also accepted)")
    p.add_argument("--direction", default="both", choices=[*DIRECTIONS, "both"])
    p.add_argument("--data-dir", type=Path, default=BENCH_DIR / "data")
    p.add_argument("--limit", type=int, default=None, help="First N documents (smoke test)")
    p.add_argument("--workers", type=int, default=4, help="Parallel requests to the server")
    p.add_argument("--max-tokens", type=int, default=None, help="Override models.yaml max_tokens")
    p.add_argument("--overwrite", action="store_true", help="Ignore cached translations")
    p.add_argument("--retry-truncated", action="store_true",
                   help="Translate only matching cached entries with finish_reason=length")
    p.add_argument("--score-only", action="store_true",
                   help="No LLM calls; rebuild sheets/scores from cached outputs")
    p.add_argument("--xcomet", action="store_true", help="Add xCOMET-lite (needs --extra comet)")
    p.add_argument("--comet", action="store_true", help="Add COMET wmt22 (needs --extra comet)")
    p.add_argument("--metric-gpus", type=int, default=0, help="GPUs for xCOMET/COMET (0 = CPU)")
    p.add_argument("--metric-batch-size", type=int, default=8)
    args = p.parse_args()
    if args.retry_truncated and (args.overwrite or args.score_only):
        p.error("--retry-truncated cannot be combined with --overwrite or --score-only")
    # Windows consoles default to cp1252; doc IDs may hold Sinhala/Tamil characters.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    prompt_arg = args.prompt.strip().lower().replace("-", "_")
    if prompt_arg not in (*PROMPTS, "all"):
        p.error("--prompt must be zero_shot, few_shot or all")
    prompts = list(PROMPTS) if prompt_arg == "all" else [prompt_arg]
    directions = list(DIRECTIONS) if args.direction == "both" else [args.direction]

    load_dotenv(REPO_ROOT / ".env")
    cfg = load_model_config(args.model)
    if args.max_tokens:
        cfg["max_tokens"] = args.max_tokens
    client = None if args.score_only else make_client(cfg)

    pairs = load_pairs(args.data_dir)
    if args.limit:
        pairs = pairs[: args.limit]
    examples = load_examples(args.data_dir / "few_shot_examples.json") \
        if "few_shot" in prompts else None
    if examples:
        leaked = [d["doc_id"] for d in pairs
                  if any(e["si"].strip() in d["si"] or e["ta"].strip() in d["ta"]
                         for e in examples)]
        if leaked:
            print(f"warning: few-shot example text appears inside {len(leaked)} test "
                  f"document(s): {', '.join(leaked[:10])}", file=sys.stderr)

    model_dir = safe_name(cfg["key"])
    out_root = BENCH_DIR / "outputs" / model_dir
    results_dir = BENCH_DIR / "results" / model_dir
    print(f"Model: {cfg['key']} ({cfg['model']}) @ {cfg['base_url']}")
    for prompt in prompts:
        for direction in directions:
            run_one(args, cfg, client, pairs, prompt, direction, examples, out_root, results_dir)
    print(f"\nDone. Workbook: {results_dir / (model_dir + '.xlsx')}")
    print(f"Summary:  {results_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
