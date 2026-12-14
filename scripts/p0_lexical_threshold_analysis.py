# ruff: noqa: E501
"""P0: preliminary lexical similarity and threshold analysis (CPU only, no LLM).

  uv run --with matplotlib python scripts/p0_lexical_threshold_analysis.py \
      --data data/graft_pairs --out outputs/P0_lexical_threshold_analysis

Selects a seeded development set of parallel pairs (stratified by Sinhala block
count into short / medium / long thirds), takes both language sides of each pair,
segments every document exactly as L0 does (one blank-line block = one segment =
one DAG node, via segment_document with the L0 config), and for four TF-IDF
representations computes one cosine-similarity matrix per document. The matrices
are reused for every threshold: sequential edges Si -> Si+1 are always kept, and a
lexical edge i -> j (i < j) is added when similarity > threshold. Consecutive pairs
that also pass the threshold carry both labels but are not counted as additional.

Outputs (only these): dev_split.json (the reserved development pairs, so L0-L4 can be
scored on the remaining pairs), P0_lexical_threshold_analysis.xlsx (5 sheets),
plots/*.png, run_info.json (configuration, validation, timing).
No similarity matrix or DAG is written to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from sklearn.feature_extraction.text import TfidfVectorizer

from mats_stod.config import load_settings
from mats_stod.io.parallel import load_parallel
from mats_stod.llm.client import CachedLLM
from mats_stod.llm.fake import FakeLLM
from mats_stod.llm.ledger import CallLedger
from mats_stod.pipelines.segment_pipeline import segment_document

EXPERIMENT_ID = "P0_lexical_threshold_analysis"
L0_CONFIG = "configs/experiments/L0_sequential_only.yaml"
LANG_NAMES = {"si": "Sinhala", "ta": "Tamil"}
TOL = 1e-6
EXCEL_CELL_LIMIT = 32000


# ---- lexical feature extraction -------------------------------------------------------

_JOINERS = {"‌", "‍"}  # ZWNJ / ZWJ: part of Sinhala conjuncts and Tamil spellings
_INNER = {".", "/", "-"}         # kept inside reference IDs and numbers: 2015.10.02, MPA/01/2020


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _word_char(ch: str) -> bool:
    """Letters, combining marks (Sinhala/Tamil vowel signs, virama), digits, ZWJ/ZWNJ."""
    return ch in _JOINERS or unicodedata.category(ch)[0] in "LMN"


def word_tokens(text: str) -> list[str]:
    """Unicode-aware word tokens: no split inside a word at a vowel sign, virama or ZWJ,
    single-character tokens kept, '.', '/', '-' kept between word characters so that
    dates, numbers and reference identifiers stay one token. No lowercasing, no stop words."""
    text = nfc(text)
    tokens, cur, i, n = [], [], 0, len(text)
    while i < n:
        ch = text[i]
        if _word_char(ch):
            cur.append(ch)
        elif ch in _INNER and cur and i + 1 < n and _word_char(text[i + 1]):
            cur.append(ch)
        elif cur:
            tokens.append("".join(cur))
            cur = []
        i += 1
    if cur:
        tokens.append("".join(cur))
    return tokens


COMMON = {"norm": "l2", "use_idf": True, "smooth_idf": True, "sublinear_tf": False,
          "min_df": 1, "max_df": 1.0, "max_features": None, "lowercase": False,
          "stop_words": None}
METHODS = {
    "L1_word_1_1": {"label": "L1 word (1,1)", "analyzer": word_tokens, "ngram_range": (1, 1)},
    "L2_char_3_3": {"label": "L2 char (3,3)", "analyzer": "char_wb", "ngram_range": (3, 3), "preprocessor": nfc},
    "L3_char_4_4": {"label": "L3 char (4,4)", "analyzer": "char_wb", "ngram_range": (4, 4), "preprocessor": nfc},
    "L4_char_3_5": {"label": "L4 char (3,5)", "analyzer": "char_wb", "ngram_range": (3, 5), "preprocessor": nfc},
}


def similarity_matrix(texts: list[str], method: str) -> tuple[np.ndarray, int, float]:
    """Cosine similarity of the document's segments (TF-IDF fitted on this document only).

    Returns (matrix, vocabulary size, raw min/max violation for validation). Rows are
    L2-normalised, so cosine = dot product. A segment with no features has a zero row and
    similarity 0 to everything; an empty vocabulary gives an all-zero matrix.
    """
    n = len(texts)
    spec = {k: v for k, v in METHODS[method].items() if k != "label"}
    try:
        x = TfidfVectorizer(**COMMON, **spec).fit_transform(texts)
    except ValueError:  # empty vocabulary
        return np.zeros((n, n)), 0, 0.0
    s = (x @ x.T).toarray()
    violation = float(max(0.0, -s.min(), s.max() - 1.0))
    return np.clip(s, 0.0, 1.0), x.shape[1], violation


# ---- data -----------------------------------------------------------------------------

def segment_texts(pairs, settings, llm) -> dict[str, list[dict]]:
    """L0 segmentation: one blank-line block = one segment (no LLM call is made)."""
    out = {}
    for p in pairs:
        seg = segment_document(p, settings, llm)
        out[p.doc_id] = [{"seg_id": s.seg_id, "order": s.order, "text": s.text,
                          "block_ids": list(s.block_ids)} for s in seg.segments]
    return out


def select_dev(si_segments: dict[str, list[dict]], ta_ids: set[str], n_docs: int, seed: int):
    """Stratified seeded selection: thirds of the eligible pairs by Sinhala block count."""
    eligible = sorted((len(v), d) for d, v in si_segments.items() if v and d in ta_ids)
    k = len(eligible)
    groups = {"short": eligible[: k // 3], "medium": eligible[k // 3: 2 * k // 3], "long": eligible[2 * k // 3:]}
    base, extra = divmod(n_docs, 3)
    quota = {"short": base, "medium": base + extra, "long": base}  # 25 -> 8 / 9 / 8
    rng = random.Random(seed)
    chosen = {}
    for cat in ("short", "medium", "long"):
        ids = [d for _, d in groups[cat]]
        for d in sorted(rng.sample(ids, min(quota[cat], len(ids)))):
            chosen[d] = cat
    bounds = {cat: (g[0][0], g[-1][0]) if g else (None, None) for cat, g in groups.items()}
    return chosen, bounds, len(eligible)


# ---- graphs ---------------------------------------------------------------------------

def build_graph(n: int, sims: np.ndarray | None, threshold: float | None):
    """Edges {(i, j): {relation: score}}: Si->Si+1 always; i->j (i<j) when sim > threshold."""
    edges: dict[tuple[int, int], dict[str, float]] = {(i, i + 1): {"sequential": 1.0} for i in range(n - 1)}
    if sims is not None:
        for i in range(n):
            for j in range(i + 1, n):
                if sims[i, j] > threshold:
                    edges.setdefault((i, j), {})["lexical"] = round(float(sims[i, j]), 6)
    return edges


def graph_stats(n: int, edges: dict) -> dict:
    eligible = (n - 1) * (n - 2) // 2 if n >= 2 else 0
    additional = [(i, j) for (i, j), r in edges.items() if "lexical" in r and j - i >= 2]
    parents = defaultdict(int)
    for (_, j) in edges:
        parents[j] += 1
    with_extra = {j for _, j in additional}
    return {
        "n_segments": n,
        "n_eligible_nonsequential_pairs": eligible,
        "n_sequential_edges": sum(1 for r in edges.values() if "sequential" in r),
        "n_additional_lexical_edges": len(additional),
        "n_consecutive_pairs_also_lexical": sum(1 for r in edges.values() if "sequential" in r and "lexical" in r),
        "n_total_edges": len(edges),
        "nonsequential_edge_density": round(len(additional) / eligible, 6) if eligible else None,
        "avg_additional_lexical_parents_per_node": round(len(additional) / n, 6) if n else None,
        "avg_total_direct_parents_per_node": round(len(edges) / n, 6) if n else None,
        "max_direct_parents": max(parents.values(), default=0),
        "pct_nodes_with_additional_lexical_context": round(100 * len(with_extra) / n, 4) if n else None,
    }


def validate_graph(n: int, edges: dict) -> list[str]:
    problems = []
    if any(i >= j for i, j in edges):
        problems.append("edge not earlier->later")
    if any((i, i + 1) not in edges or "sequential" not in edges[(i, i + 1)] for i in range(n - 1)):
        problems.append("sequential edge missing")
    if len(edges) != len(set(edges)):
        problems.append("duplicate edge")
    return problems


# ---- aggregation ----------------------------------------------------------------------

def percentile(values, q):
    return round(float(np.percentile(values, q)), 6) if len(values) else None


def sim_stats(values: list[float], thresholds) -> dict:
    v = np.asarray(values, dtype=float)
    if not len(v):
        return {"n_eligible_pairs": 0}
    out = {
        "n_eligible_pairs": int(len(v)),
        "min": round(float(v.min()), 6), "max": round(float(v.max()), 6),
        "mean": round(float(v.mean()), 6), "median": round(float(np.median(v)), 6),
        "std": round(float(v.std(ddof=0)), 6),
        "pct_zero": round(100 * float((v <= TOL).mean()), 4),
        "p25": percentile(v, 25), "p75": percentile(v, 75), "p80": percentile(v, 80),
        "p90": percentile(v, 90), "p95": percentile(v, 95),
    }
    for t in thresholds:
        out[f"pct_pairs_above_{t:.2f}"] = round(100 * float((v > t).mean()), 4)
    return out


def aggregate(rows: list[dict]) -> dict:
    """Document-level means/maxima (each document weighs equally) and pooled values
    (sums over all nodes / pairs of the group, so long documents weigh more)."""
    def vals(key):
        return [r[key] for r in rows if r[key] is not None]

    def dmean(key):
        v = vals(key)
        return round(statistics.mean(v), 6) if v else None

    def dmax(key):
        v = vals(key)
        return max(v) if v else None

    nodes = sum(r["n_segments"] for r in rows)
    pairs = sum(r["n_eligible_nonsequential_pairs"] for r in rows)
    add = sum(r["n_additional_lexical_edges"] for r in rows)
    total = sum(r["n_total_edges"] for r in rows)
    nodes_extra = sum(round(r["pct_nodes_with_additional_lexical_context"] * r["n_segments"] / 100)
                      for r in rows if r["n_segments"])
    return {
        "n_documents": len(rows),
        "docmean_n_segments": dmean("n_segments"),
        "docmean_additional_lexical_edges": dmean("n_additional_lexical_edges"),
        "docmax_additional_lexical_edges": dmax("n_additional_lexical_edges"),
        "docmean_total_edges": dmean("n_total_edges"),
        "docmean_nonsequential_edge_density": dmean("nonsequential_edge_density"),
        "docmax_nonsequential_edge_density": dmax("nonsequential_edge_density"),
        "docmean_avg_additional_lexical_parents_per_node": dmean("avg_additional_lexical_parents_per_node"),
        "docmax_avg_additional_lexical_parents_per_node": dmax("avg_additional_lexical_parents_per_node"),
        "docmean_avg_total_direct_parents_per_node": dmean("avg_total_direct_parents_per_node"),
        "docmean_max_direct_parents": dmean("max_direct_parents"),
        "max_direct_parents_any_document": dmax("max_direct_parents"),
        "docmean_pct_nodes_with_additional_lexical_context": dmean("pct_nodes_with_additional_lexical_context"),
        "pooled_n_nodes": nodes,
        "pooled_n_eligible_nonsequential_pairs": pairs,
        "pooled_additional_lexical_edges": add,
        "pooled_nonsequential_edge_density": round(add / pairs, 6) if pairs else None,
        "pooled_additional_lexical_parents_per_node": round(add / nodes, 6) if nodes else None,
        "pooled_total_direct_parents_per_node": round(total / nodes, 6) if nodes else None,
        "pooled_pct_nodes_with_additional_lexical_context": round(100 * nodes_extra / nodes, 4) if nodes else None,
    }


# ---- outputs --------------------------------------------------------------------------

def cell(v):
    if isinstance(v, str):
        v = ILLEGAL_CHARACTERS_RE.sub("", v)
        if len(v) > EXCEL_CELL_LIMIT:
            v = v[:EXCEL_CELL_LIMIT] + " …[truncated]"
    if isinstance(v, (list, tuple)):
        v = ", ".join(map(str, v))
    return v


def write_sheet(wb, title, rows: list[dict]):
    ws = wb.create_sheet(title)
    if not rows:
        ws.append(["(no rows)"])
        return
    cols = list(rows[0])
    for r in rows[1:]:
        cols += [k for k in r if k not in cols]
    ws.append(cols)
    for r in rows:
        ws.append([cell(r.get(c)) for c in cols])
    ws.freeze_panes = "B2"


def make_plots(out: Path, sims_by, rows_by, thresholds, langs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = np.linspace(0, 1, 41)
    ymax = 0.0
    hist = {}
    for lang in langs:
        for m in METHODS:
            v = np.asarray(sims_by[(lang, m)])
            h = (np.histogram(v, bins=bins)[0] / max(len(v), 1) * 100) if len(v) else np.zeros(len(bins) - 1)
            hist[(lang, m)] = h
            ymax = max(ymax, h.max())
    pmax = max((r["docmean_avg_additional_lexical_parents_per_node"] or 0)
               for r in rows_by.values()) * 1.1 or 1.0
    paths = []
    for lang in langs:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
        for ax, m in zip(axes.flat, METHODS, strict=True):
            ax.bar(bins[:-1], hist[(lang, m)], width=bins[1] - bins[0], align="edge",
                   color="#4C72B0", edgecolor="white", linewidth=0.4)
            for t in thresholds:
                ax.axvline(t, color="#C44E52", linestyle="--", linewidth=0.8)
            v = sims_by[(lang, m)]
            ax.set_title(f"{METHODS[m]['label']}  (n={len(v)} pairs, "
                         f"{100 * np.mean(np.asarray(v) <= TOL):.1f}% zero)" if len(v) else METHODS[m]["label"], fontsize=10)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, ymax * 1.05)
            ax.grid(axis="y", alpha=0.3)
        for ax in axes[1]:
            ax.set_xlabel("TF-IDF cosine similarity (non-consecutive pairs, i < j)")
        for ax in axes[:, 0]:
            ax.set_ylabel("% of eligible pairs")
        fig.suptitle(f"{LANG_NAMES[lang]}: similarity distributions (dashed = thresholds {', '.join(f'{t:.2f}' for t in thresholds)})")
        fig.tight_layout()
        p = out / "plots" / f"{lang}_similarity_distributions.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        paths.append(p)

        fig, ax = plt.subplots(figsize=(7.5, 5))
        for m in METHODS:
            ys = [rows_by[(lang, m, t)]["docmean_avg_additional_lexical_parents_per_node"] for t in thresholds]
            ax.plot(thresholds, ys, marker="o", label=METHODS[m]["label"])
        ax.axhline(0, color="black", linewidth=1, label="L0 sequential only (0)")
        ax.axhline(1, color="grey", linestyle=":", linewidth=1, label="1 additional parent / node (reference)")
        ax.set_xticks(thresholds)
        ax.set_ylim(-0.05 * pmax, pmax)
        ax.set_xlabel("Threshold (edge if similarity > threshold)")
        ax.set_ylabel("Additional lexical parents per node\n(mean over documents)")
        ax.set_title(f"{LANG_NAMES[lang]}: threshold vs additional lexical parents")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = out / "plots" / f"{lang}_threshold_vs_additional_parents.png"
        fig.savefig(p, dpi=200)
        plt.close(fig)
        paths.append(p)
    return paths


# ---- main -----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/graft_pairs"))
    ap.add_argument("--out", type=Path, default=Path("outputs") / EXPERIMENT_ID)
    ap.add_argument("--n-docs", type=int, default=25, help="pairs per language (both sides of the same pairs)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.25, 0.30])
    ap.add_argument("--samples-per-bin", type=int, default=2)
    args = ap.parse_args()
    t_all = time.perf_counter()
    thresholds = sorted(args.thresholds)
    langs = ["si", "ta"]
    (args.out / "plots").mkdir(parents=True, exist_ok=True)

    # L0 segmentation; the fake client only satisfies the interface: it is never called.
    settings = load_settings(overlays=[L0_CONFIG], overrides={"llm": {"provider": "fake", "use_cache": False}})
    ledger = CallLedger()
    llm = CachedLLM(FakeLLM(), cache=None, ledger=ledger)

    t = time.perf_counter()
    pairs = {lang: load_parallel(args.data, lang, "ta" if lang == "si" else "si") for lang in langs}
    segments = {lang: segment_texts(pairs[lang], settings, llm) for lang in langs}
    load_s = time.perf_counter() - t

    chosen, bounds, n_eligible = select_dev(segments["si"], set(segments["ta"]), args.n_docs, args.seed)
    all_ids = sorted(set(segments["si"]) & set(segments["ta"]))
    split = {"experiment_id": EXPERIMENT_ID, "seed": args.seed, "strategy":
             "stratified by Sinhala block count into thirds of the eligible pairs; both language sides of each dev pair are reserved",
             "length_category_bounds_blocks": bounds, "dev": sorted(chosen),
             "test": [d for d in all_ids if d not in chosen]}
    (args.out / "dev_split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    selected_rows, sims_by, doc_rows, sample_pool = [], defaultdict(list), [], defaultdict(list)
    seg_hash = {}
    method_time = defaultdict(float)
    max_violation = 0.0
    problems: list[str] = []
    vocab_empty = defaultdict(int)
    for lang in langs:
        for d in sorted(chosen):
            segs = segments[lang][d]
            texts = [s["text"] for s in segs]
            n = len(texts)
            source = next(p.source_text for p in pairs[lang] if p.doc_id == d)
            seg_hash[(lang, d)] = hashlib.sha256(json.dumps([(s["seg_id"], s["text"]) for s in segs],
                                                            ensure_ascii=False).encode()).hexdigest()
            if not all(s["text"] in source for s in segs):
                problems.append(f"{lang}/{d}: segment text not found in source")
            selected_rows.append({"doc_id": d, "language": LANG_NAMES[lang], "length_category": chosen[d],
                                  "n_structural_blocks": n, "n_segments": n,
                                  "n_sinhala_blocks_used_for_category": len(segments["si"][d]),
                                  "source_chars": len(source)})
            base = graph_stats(n, build_graph(n, None, None))
            doc_rows.append({"language": LANG_NAMES[lang], "doc_id": d, "length_category": chosen[d],
                             "method": "L0_sequential_only", "threshold": None, **base})
            for m in METHODS:
                t = time.perf_counter()
                sims, vocab, violation = similarity_matrix(texts, m) if n else (np.zeros((0, 0)), 0, 0.0)
                method_time[m] += time.perf_counter() - t
                max_violation = max(max_violation, violation)
                if n and vocab == 0:
                    vocab_empty[m] += 1
                if n and not np.allclose(sims, sims.T, atol=TOL):
                    problems.append(f"{lang}/{d}/{m}: matrix not symmetric")
                for i in range(n):
                    for j in range(i + 2, n):
                        s = float(sims[i, j])
                        sims_by[(lang, m)].append(s)
                        sample_pool[(lang, m)].append((s, d, segs[i], segs[j]))
                previous = None
                for th in thresholds:
                    edges = build_graph(n, sims, th)
                    problems += [f"{lang}/{d}/{m}/{th}: {p}" for p in validate_graph(n, edges)]
                    st = graph_stats(n, edges)
                    if previous is not None and st["n_additional_lexical_edges"] > previous:
                        problems.append(f"{lang}/{d}/{m}: additional edges increase at {th}")
                    previous = st["n_additional_lexical_edges"]
                    doc_rows.append({"language": LANG_NAMES[lang], "doc_id": d, "length_category": chosen[d],
                                     "method": m, "threshold": th, **st, "vocabulary_size": vocab})

    # identical documents and segment boundaries for every method: one segmentation per document
    # is computed once and reused, so this checks the shared input against the stored hash
    for lang in langs:
        for d in chosen:
            segs = segments[lang][d]
            h = hashlib.sha256(json.dumps([(s["seg_id"], s["text"]) for s in segs], ensure_ascii=False).encode()).hexdigest()
            if h != seg_hash[(lang, d)]:
                problems.append(f"{lang}/{d}: segments changed")

    sim_rows = []
    for lang in langs:
        for m in METHODS:
            sim_rows.append({"language": LANG_NAMES[lang], "method": m, "label": METHODS[m]["label"],
                             "n_documents": len(chosen), **sim_stats(sims_by[(lang, m)], thresholds),
                             "documents_with_empty_vocabulary": vocab_empty[m]})

    overall_rows, rows_by = [], {}
    configs = [("L0_sequential_only", None)] + [(m, t) for m in METHODS for t in thresholds]
    for lang in langs:
        for m, th in configs:
            group = [r for r in doc_rows if r["language"] == LANG_NAMES[lang] and r["method"] == m and r["threshold"] == th]
            agg = aggregate(group)
            rows_by[(lang, m, th)] = agg
            overall_rows.append({"language": LANG_NAMES[lang], "method": m, "threshold": th, **agg})
    for m, th in configs:  # combined, supplementary
        group = [r for r in doc_rows if r["method"] == m and r["threshold"] == th]
        overall_rows.append({"language": "Combined (supplementary)", "method": m, "threshold": th, **aggregate(group)})

    rng = random.Random(args.seed)
    sample_rows = []
    k = args.samples_per_bin
    for lang in langs:
        for m in METHODS:
            pool = sample_pool[(lang, m)]
            low = [x for x in pool if TOL < x[0] < 0.10] or [x for x in pool if x[0] < 0.10]
            picks = [("low (< 0.10)", x) for x in rng.sample(low, min(k, len(low)))]
            picks += [("close to 0.20", x) for x in sorted(pool, key=lambda x: abs(x[0] - 0.20))[:k]]
            picks += [("high (top)", x) for x in sorted(pool, key=lambda x: -x[0])[:k]]
            for band, (s, d, a, b) in picks:
                sample_rows.append({"language": LANG_NAMES[lang], "doc_id": d, "method": m, "band": band,
                                    "similarity": round(s, 6),
                                    "included_at_thresholds": [f"{t:.2f}" for t in thresholds if s > t] or "none",
                                    "source_seg_id": a["seg_id"], "destination_seg_id": b["seg_id"],
                                    "segment_distance": b["order"] - a["order"],
                                    "source_text": a["text"], "destination_text": b["text"]})

    xlsx = args.out / f"{EXPERIMENT_ID}.xlsx"
    wb = Workbook()
    wb.remove(wb.active)
    write_sheet(wb, "Selected_Documents", selected_rows)
    write_sheet(wb, "Similarity_Statistics", sim_rows)
    write_sheet(wb, "Document_Level_Results", doc_rows)
    write_sheet(wb, "Overall_Results", overall_rows)
    write_sheet(wb, "Sample_Relationships", sample_rows)
    wb.save(xlsx)

    plots = make_plots(args.out, sims_by, rows_by, thresholds, langs)

    n_per_lang = {lang: sum(1 for r in selected_rows if r["language"] == LANG_NAMES[lang]) for lang in langs}
    checks = {
        f"exactly {args.n_docs} Sinhala and {args.n_docs} Tamil documents": all(v == args.n_docs for v in n_per_lang.values()),
        "identical documents and segment boundaries for all methods": not any("segments changed" in p for p in problems),
        "original source text preserved (every segment is a substring of its source)": not any("not found" in p for p in problems),
        "similarity matrices symmetric": not any("symmetric" in p for p in problems),
        f"raw similarity scores within [0, 1] +/- {TOL}": max_violation <= TOL,
        "all edges earlier -> later": not any("earlier->later" in p for p in problems),
        "sequential edges always retained": not any("sequential edge missing" in p for p in problems),
        "no duplicate edges": not any("duplicate" in p for p in problems),
        "additional lexical edges non-increasing with threshold": not any("increase" in p for p in problems),
        "no LLM inference (call ledger empty)": ledger.n_calls == 0 and not ledger.provider_purposes,
    }
    total_s = time.perf_counter() - t_all
    info = {
        "experiment_id": EXPERIMENT_ID, "seed": args.seed, "n_docs_per_language": args.n_docs,
        "thresholds": thresholds, "data": str(args.data), "segmentation_config": L0_CONFIG,
        "n_eligible_pairs_in_corpus": n_eligible, "length_category_bounds_blocks": bounds,
        "tfidf_common": {k: v for k, v in COMMON.items()},
        "methods": {m: {k: (v if not callable(v) else v.__name__) for k, v in spec.items()} for m, spec in METHODS.items()},
        "unicode_normalization": "NFC (feature input only)",
        "validation": checks, "validation_problems": problems[:50],
        "timing_s": {"load_and_segment_all_documents": round(load_s, 3),
                     **{f"tfidf_and_similarity_{m}": round(v, 3) for m, v in method_time.items()},
                     "total": round(total_s, 3)},
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "platform": platform.platform()},
        "outputs": {"workbook": str(xlsx), "plots": [str(p) for p in plots], "dev_split": str(args.out / "dev_split.json")},
    }
    (args.out / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    print(f"{EXPERIMENT_ID}: {n_per_lang} documents, {len(doc_rows)} document-level rows, total {total_s:.1f} s")
    for name, ok in checks.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    print(f"Wrote {xlsx}, {len(plots)} plots, dev_split.json, run_info.json in {args.out}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
