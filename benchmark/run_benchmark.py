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

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
PROMPTS = ("zero_shot", "few_shot")
DIRECTIONS = ("si-ta", "ta-si")
LANG = {"si": "Sinhala", "ta": "Tamil"}
SHEET_ORDER = [f"{p}_{d}" for p in PROMPTS for d in DIRECTIONS]
EXCEL_CELL_LIMIT = 32_000  # Excel's hard limit is 32,767 characters per cell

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

_LANG_MARKER = re.compile(r"\([sSTt]\)")


def match_key(stem: str) -> str:
    """'Letters(S)_1161' and 'letters(T)_1161' -> same key (as arrange_parallel_corpus.py)."""
    return _LANG_MARKER.sub("", unicodedata.normalize("NFC", stem)).casefold().strip()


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
    last: Exception | None = None
    for attempt in range(retries):
        try:
            started = time.perf_counter()
            resp = client.chat.completions.create(**kwargs)
            usage = resp.usage
            return {
                "raw_output": resp.choices[0].message.content or "",
                "finish_reason": resp.choices[0].finish_reason,
                "tokens_in": int(getattr(usage, "prompt_tokens", 0) or 0),
                "tokens_out": int(getattr(usage, "completion_tokens", 0) or 0),
                "latency_s": round(time.perf_counter() - started, 2),
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
    return {"raw_output": "", "finish_reason": "error", "tokens_in": 0, "tokens_out": 0,
            "latency_s": 0.0, "error": str(last)[:500]}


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

    headers = (["Document ID", LANG[src], LANG[tgt], f"Translated {LANG[tgt]}", "chrF++", "BLEU"]
               + [{"xcomet": "xCOMET-lite", "comet": "COMET"}[k] for k in learned]
               + ["finish_reason", "tokens_in", "tokens_out", "latency_s", "error"])
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(name="Arial", bold=True)
    ws.freeze_panes = "A2"
    wrap = Alignment(wrap_text=True, vertical="top")
    for r in rows:
        ws.append([xl(v) for v in (
            [r["doc_id"], r["source"], r["reference"], r["translation"], r["chrf"], r["bleu"]]
            + [r.get(k) for k in learned]
            + [r["finish_reason"], r["tokens_in"], r["tokens_out"], r["latency_s"], r["error"]]
        )])
    for row in ws.iter_rows(min_row=2, max_col=4):
        for cell in row:
            cell.alignment = wrap
    for col, width in zip("ABCDEFGHIJKLM", [22, 60, 60, 60, 9, 9, 12, 12, 13, 10, 10, 10, 30],
                          strict=True):
        ws.column_dimensions[col].width = width
    xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx)


def update_summary(path: Path, sheet: str, record: dict[str, Any]) -> None:
    rows: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = {r["sheet"]: r for r in csv.DictReader(f)}
    rows[sheet] = record
    fields = ["sheet", "model", "model_id", "prompt", "direction", "n_docs", "n_failed",
              "n_truncated", "corpus_chrf++", "corpus_bleu", "mean_chrf++", "mean_xcomet",
              "mean_comet", "total_tokens_in", "total_tokens_out", "timestamp_utc"]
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
        if cache.exists() and not args.overwrite:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if not cached.get("error") and cached.get("prompt_sha") == prompt_sha:
                return {**cached, "_cached": True}
        if args.score_only:
            return {"doc_id": doc["doc_id"], "raw_output": "", "translation": "",
                    "finish_reason": "missing", "tokens_in": 0, "tokens_out": 0,
                    "latency_s": 0.0, "error": "no cached output (--score-only)"}
        result = translate(client, cfg, prompt_text)
        record = {"doc_id": doc["doc_id"], "model": cfg["key"], "model_id": cfg["model"],
                  "prompt_version": prompt, "direction": direction, "prompt_sha": prompt_sha,
                  "translation": clean_output(result["raw_output"], LANG[tgt]),
                  **result, "prompt": prompt_text}
        cache.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=1 if args.score_only else args.workers) as pool:
        futures = {pool.submit(work, d): d["doc_id"] for d in pairs}
        for n, fut in enumerate(as_completed(futures), start=1):
            rec = fut.result()
            results[rec["doc_id"]] = rec
            status = "cached" if rec.get("_cached") else (rec["error"] and "FAILED") or "ok"
            if rec.get("finish_reason") == "length":
                status += " (TRUNCATED: raise max_tokens)"
            print(f"[{n}/{len(pairs)}] {rec['doc_id']}: {status} {rec.get('latency_s', 0)}s",
                  flush=True)

    rows = []
    for doc in pairs:  # keep corpus order, not completion order
        rec = results[doc["doc_id"]]
        rows.append({"doc_id": doc["doc_id"], "source": doc[src], "reference": doc[tgt],
                     "translation": rec["translation"],
                     **doc_scores(rec["translation"], doc[tgt]),
                     **{k: rec.get(k) for k in ("finish_reason", "tokens_in", "tokens_out",
                                                "latency_s", "error")}})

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
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else ""  # noqa: E731
    summary = {
        "sheet": sheet, "model": cfg["key"], "model_id": cfg["model"], "prompt": prompt,
        "direction": direction, "n_docs": len(rows),
        "n_failed": sum(1 for r in rows if r["error"]),
        "n_truncated": sum(1 for r in rows if r["finish_reason"] == "length"),
        "corpus_chrf++": round(CHRF.corpus_score(hyps, [refs]).score, 2),
        "corpus_bleu": round(BLEU.corpus_score(hyps, [refs]).score, 2),
        "mean_chrf++": mean([r["chrf"] for r in rows]),
        "mean_xcomet": mean([r["xcomet"] for r in rows]) if "xcomet" in learned else "",
        "mean_comet": mean([r["comet"] for r in rows]) if "comet" in learned else "",
        "total_tokens_in": sum(r["tokens_in"] or 0 for r in rows),
        "total_tokens_out": sum(r["tokens_out"] or 0 for r in rows),
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    update_summary(results_dir / "summary.csv", sheet, summary)
    print(f"--> {sheet}: chrF++ {summary['corpus_chrf++']} | BLEU {summary['corpus_bleu']}"
          + (f" | xCOMET {summary['mean_xcomet']}" if summary["mean_xcomet"] != "" else "")
          + (f" | COMET {summary['mean_comet']}" if summary["mean_comet"] != "" else "")
          + f" | failed {summary['n_failed']} | truncated {summary['n_truncated']}")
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
    p.add_argument("--score-only", action="store_true",
                   help="No LLM calls; rebuild sheets/scores from cached outputs")
    p.add_argument("--xcomet", action="store_true", help="Add xCOMET-lite (needs --extra comet)")
    p.add_argument("--comet", action="store_true", help="Add COMET wmt22 (needs --extra comet)")
    p.add_argument("--metric-gpus", type=int, default=0, help="GPUs for xCOMET/COMET (0 = CPU)")
    p.add_argument("--metric-batch-size", type=int, default=8)
    args = p.parse_args()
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
