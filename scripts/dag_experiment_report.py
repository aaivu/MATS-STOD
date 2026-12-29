# ruff: noqa: E501
"""Report, validation and reusable artefacts for the DAG-relationship series (L0-L4, S1-S3, M4).

  uv run python scripts/dag_experiment_report.py --run runs/L0_sequential_only-si-ta \
      --out outputs/L0_sequential_only/L0_sequential_only_si_ta.xlsx --expect sequential_only \
      [--hardware hardware.json] [--timing notebook_timing.json]

Reads only finished artefacts of a `mats-stod translate` run (so it also works on a
run stopped by the time guard), then:

* scores every document with BLEU and chrF++ exactly as the project evaluator does
  (same EvaluationSettings from the run's config_used.yaml: BLEU tokenize none,
  chrF++ word order 2), one document = one segment, plus corpus scores;
* validates the graph and the context for each document (generic checks always;
  `--expect sequential_only` adds the L0 checks: N-1 sequential edges, no other edges;
  `--expect lexical` the L1-L4 checks; `--expect semantic` the S1/S2 checks, plus BGE-M3 dense-only checks for S2, or
  the S3 cross-encoder checks; a connected_blocks_raw_context run (M4) always gets the raw-context checks:
  no memory, context = the direct parent's complete source + this run's translation, verbatim in the prompt);
* for semantic runs, exports each document's embeddings (embeddings.npz: ids, embeddings)
  from the run's embedding cache and checks the saved similarity matrix against them;
* writes, per document, adjacency.json and evaluation.json next to the run artefacts,
  and for the run segments_reusable.jsonl (the exact segments, for L1-L4),
  summary.json and the Excel workbook (documents, overall, segments, validation,
  hardware sheets).

The reference translation is read from evaluation_input.json for scoring only.
Context tokens are estimated with the project estimator (chars / chars_per_token_estimate),
because the Ollama OpenAI endpoint reports tokens per request, not per prompt part.
Translation/generated tokens are the provider's own counts (prompt/completion tokens).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import yaml
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from mats_stod.config import Settings
from mats_stod.evaluation.metrics import score_corpus, score_document
from mats_stod.io.text import estimate_tokens
from mats_stod.parsing.plaintext import PlainTextParser
from mats_stod.relation.lexical import METHODS, make_vectorizer, tfidf_feature_stats, tfidf_similarity
from mats_stod.relation.semantic import (
    BI_ENCODER_METHODS,
    CROSS_ENCODER_METHODS,
    CROSS_INPUT_ORDER,
    SEMANTIC_METHODS,
    EmbeddingCache,
    nonsequential_pair_scores,
    similarity_summary,
    stable_sigmoid,
)

EXCEL_CELL_LIMIT = 32000
SEQUENTIAL = "sequential"
LEXICAL = "lexical"
SEMANTIC = "semantic"
LEAK_MIN_CHARS = 40  # reference paragraphs shorter than this are too generic to test
SESSION_GAP_S = 7200  # longer than any single document attempt: a gap this long is a new session


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cell(value):
    """Excel-safe value: no illegal control characters, within the cell size limit."""
    if isinstance(value, str):
        value = ILLEGAL_CHARACTERS_RE.sub("", value)
        if len(value) > EXCEL_CELL_LIMIT:
            value = value[:EXCEL_CELL_LIMIT] + " …[truncated for Excel; full text in the run JSON]"
    return value


def doc_events(run: Path) -> dict[str, dict]:
    """First `translated` event per document (elapsed_s covers graph + translation).

    A resumed run replays finished documents from their checkpoints and logs them
    again with a near-zero time, so the first event is the real one.
    """
    events: dict[str, dict] = {}
    log = run / "log.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "translated":
                events.setdefault(rec["doc_id"], rec)
    return events


def failure_events(run: Path) -> dict[str, list[dict]]:
    """Every `document_failed` event per document (one per failed attempt), in log order.

    Adds `time_lost_s`: the time from the previous log event to the failure, i.e. the
    time spent on the attempt that failed. The log has no session-start event, so a gap
    longer than SESSION_GAP_S is taken as a session boundary and left empty (None).
    """
    out: dict[str, list[dict]] = {}
    log = run / "log.jsonl"
    if not log.exists():
        return out
    prev_ts = None
    for line in log.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        ts = datetime.fromisoformat(rec["ts"]) if rec.get("ts") else None
        gap = round((ts - prev_ts).total_seconds(), 1) if ts and prev_ts else None
        if rec.get("event") == "document_failed":
            seg = re.search(r"for (\S+-s\d{4})", rec.get("error", ""))
            out.setdefault(rec["doc_id"], []).append({
                "doc_id": rec["doc_id"],
                "attempt": len(out.get(rec["doc_id"], [])) + 1,
                "ts": rec.get("ts"),
                "error_type": rec.get("error_type"),
                "failed_seg_id": seg.group(1) if seg else None,
                "time_lost_s": gap if gap is not None and gap <= SESSION_GAP_S else None,
                "error": rec.get("error", ""),
            })
        if ts:
            prev_ts = ts
    return out


def trace_by_doc(run: Path) -> dict[str, dict]:
    """Per-document LLM call accounting from the workflow trace, over all sessions.

    Reads the incremental journal (.workflow_trace.sqlite), which survives a run that
    was stopped by the time guard; falls back to workflow_trace.json. Per purpose:
    provider calls (newly executed), cache hits, errors, retry calls (attempt > 1) and
    the summed latency of the newly executed calls; plus segments whose stage was
    reused from a checkpoint (a resumed run).
    """
    entries: list[tuple[str, dict]] = []
    journal = run / ".workflow_trace.sqlite"
    if journal.exists():
        con = sqlite3.connect(journal)
        try:
            for kind, payload, outcome in con.execute(
                    "SELECT kind, payload, outcome FROM trace_entries "
                    "WHERE kind IN ('prompt_call', 'stage') ORDER BY id"):
                entries.append((kind, {**json.loads(payload), **json.loads(outcome or "{}")}))
        finally:
            con.close()
    elif (run / "workflow_trace.json").exists():
        t = load(run / "workflow_trace.json")
        entries = [("prompt_call", c) for c in t.get("prompt_calls", [])] + \
                  [("stage", st) for st in t.get("stages", [])]
    out: dict[str, dict] = {}
    for kind, e in entries:
        doc = e.get("doc_id")
        if not doc:
            continue
        acc = out.setdefault(doc, {"checkpoint_reused_stages": 0})
        if kind == "stage":
            if e.get("status") == "checkpoint_reused":
                acc["checkpoint_reused_stages"] += 1
            continue
        p = acc.setdefault(e.get("purpose", "unknown"), {
            "provider_calls": 0, "cache_hits": 0, "errors": 0, "retry_calls": 0, "latency_s": 0.0})
        status = e.get("status")
        if status == "provider_response":
            p["provider_calls"] += 1
            p["latency_s"] += float(e.get("latency_s") or 0.0)
        elif status == "cache_hit":
            p["cache_hits"] += 1
        elif status and "error" in status:
            p["errors"] += 1
        if (e.get("attempt") or 1) > 1:
            p["retry_calls"] += 1
    return out


def split_doc_ids(path: Path | None, portion: str) -> set[str] | None:
    if path is None:
        return None
    return set(load(path)[portion])


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


class Checks:
    def __init__(self, doc_id: str) -> None:
        self.doc_id = doc_id
        self.rows: list[list] = []

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append([self.doc_id, name, bool(ok), detail])

    @property
    def passed(self) -> bool:
        return all(r[2] for r in self.rows)


def analyse_document(d: Path, settings: Settings, expect: str | None, event: dict | None,
                     trace: dict | None = None, expect_threshold: float | None = None,
                     expect_analyzer: str | None = None, expect_ngram: list[int] | None = None,
                     expect_model: str | None = None):
    doc_id = d.name
    ev = load(d / "evaluation_input.json")
    source, reference = ev["source"], ev.get("reference")
    translation = (d / "translation.txt").read_text(encoding="utf-8")
    translation = translation[:-1] if translation.endswith("\n") else translation
    segments = sorted(load(d / "segments.json"), key=lambda s: s["order"])
    records = {r["seg_id"]: r for r in load(d / "records.json")}
    graph = load(d / "graph.json") if (d / "graph.json").exists() else {"segments": [], "edges": []}
    gs = load(d / "stats.json")["graph_stats"]
    memories = {m["seg_id"]: m for m in load(d / "memories.json")} if (d / "memories.json").exists() else {}
    raw_run = settings.translation.uses_raw_parent_context   # M4: raw direct-parent context
    contexts = (load(d / "memory_contexts.json") if (d / "memory_contexts.json").exists()
                else load(d / "raw_contexts.json") if raw_run and (d / "raw_contexts.json").exists() else {})
    doc_stats = load(d / "stats.json").get("stats", {})
    cpt = settings.translation.chars_per_token_estimate

    ids = [s["seg_id"] for s in segments]
    order = {sid: k for k, sid in enumerate(ids)}
    edges = graph["edges"]
    parents = {sid: sorted({e["src"] for e in edges if e["dst"] == sid}, key=order.get) for sid in ids}

    # Adjacency matrix (row = source/earlier, column = destination/later).
    n = len(ids)
    matrix = [[0] * n for _ in range(n)]
    weights = [[0.0] * n for _ in range(n)]
    for e in edges:
        i, j = order[e["src"]], order[e["dst"]]
        matrix[i][j] = 1
        weights[i][j] = e.get("confidence") if e.get("confidence") is not None else 1.0
    dump(d / "adjacency.json", {
        "doc_id": doc_id, "ids": ids, "matrix": matrix, "weights": weights,
        "edges": [{"src": e["src"], "dst": e["dst"], "type": e["type"],
                   "relation_types": sorted(e.get("relations", {})), "relations": e.get("relations", {}),
                   "scores": e.get("scores", {}), "confidence": e.get("confidence")} for e in edges],
    })
    sims = gs.get("inferrer_similarity_matrix")
    semantic_run = settings.relation.method in SEMANTIC_METHODS
    cross_run = settings.relation.method in CROSS_ENCODER_METHODS   # S3
    rel_pairs = (gs.get("inferrer_pairs") or []) if cross_run else []
    if cross_run and gs.get("inferrer_relevance_matrix") is not None:
        dump(d / "relevance.json", {
            "doc_id": doc_id, "ids": gs.get("inferrer_relevance_ids"),
            "measure": "cross-encoder relevance = sigmoid(raw logit); not a cosine similarity",
            "model": gs.get("inferrer_semantic_model"), "revision": gs.get("inferrer_semantic_model_revision"),
            "threshold": gs.get("inferrer_semantic_threshold"), "threshold_rule": gs.get("inferrer_threshold_rule"),
            "input_ordering": gs.get("inferrer_input_ordering"),
            "matrix_convention": "row = earlier segment (passage), column = later segment (query); "
                                 "null = not evaluated (diagonal and later-to-earlier); not mirrored",
            "matrix": gs.get("inferrer_relevance_matrix"), "raw_matrix": gs.get("inferrer_relevance_raw_matrix"),
            "pairs": rel_pairs,
        })
    if sims is not None and semantic_run:
        dump(d / "similarity.json", {
            "doc_id": doc_id, "ids": gs.get("inferrer_similarity_ids"), "measure": "cosine",
            "model": gs.get("inferrer_semantic_model"), "revision": gs.get("inferrer_semantic_model_revision"),
            "threshold": gs.get("inferrer_semantic_threshold"), "matrix": sims,
        })
    elif sims is not None:
        dump(d / "similarity.json", {
            "doc_id": doc_id, "ids": gs.get("inferrer_similarity_ids"),
            "analyzer": gs.get("inferrer_lexical_analyzer"), "ngram_range": gs.get("inferrer_lexical_ngram_range"),
            "threshold": gs.get("inferrer_lexical_threshold"), "matrix": sims,
        })
    # Semantic runs: export the embeddings (N x dim, rows in segment order) from the cache.
    embeddings = None
    if semantic_run and gs.get("inferrer_embedding_cache_keys") is not None and settings.relation.semantic_cache_path:
        cache_file = Path(settings.relation.semantic_cache_path)
        keys = gs["inferrer_embedding_cache_keys"]
        if cache_file.exists():
            found = EmbeddingCache(cache_file).get_many(keys)
            if all(k in found for k in keys) and keys:
                embeddings = np.stack([found[k] for k in keys])
                np.savez_compressed(d / "embeddings.npz", ids=np.array(gs.get("inferrer_similarity_ids")),
                                    embeddings=embeddings, cache_keys=np.array(keys),
                                    model=np.array(gs.get("inferrer_semantic_model") or ""),
                                    revision=np.array(gs.get("inferrer_semantic_model_revision") or ""))

    seq_edges = [e for e in edges if SEQUENTIAL in e.get("relations", {})]
    non_seq = [e for e in edges if SEQUENTIAL not in e.get("relations", {})]
    # P0 definitions: "additional" = non-consecutive edges (j - i >= 2).
    additional = [e for e in edges if order[e["dst"]] - order[e["src"]] >= 2]
    lexical_labelled = [e for e in edges if LEXICAL in e.get("relations", {})]
    semantic_labelled = [e for e in edges if SEMANTIC in e.get("relations", {})]
    eligible = (n - 1) * (n - 2) // 2 if n >= 2 else 0
    n_parents = [len(parents[sid]) for sid in ids]
    with_extra = {e["dst"] for e in additional}
    blocks = PlainTextParser().parse(source, doc_id=doc_id, source_lang=settings.langs.source).blocks

    # ---- validation -------------------------------------------------------------
    c = Checks(doc_id)
    c.add("blocks == segments == nodes", len(blocks) == len(segments) == len(graph["segments"]),
          f"blocks={len(blocks)} segments={len(segments)} nodes={len(graph['segments'])}")
    same_spans = [(b.char_start, b.char_end) for b in blocks] == [(s["char_start"], s["char_end"]) for s in segments]
    one_block = all(len(s["block_ids"]) == 1 for s in segments)
    c.add("no merging / no splitting (1 block -> 1 segment, same spans)", same_spans and one_block)
    c.add("text and order preserved",
          all(s["text"] == source[s["char_start"]:s["char_end"]] for s in segments)
          and [s["order"] for s in segments] == list(range(n))
          and all(segments[k]["char_end"] <= segments[k + 1]["char_start"] for k in range(n - 1)))
    g = nx.DiGraph()
    g.add_nodes_from(ids)
    g.add_edges_from((e["src"], e["dst"]) for e in edges)
    c.add("acyclic", nx.is_directed_acyclic_graph(g))
    c.add("earlier -> later edges only", all(order[e["src"]] < order[e["dst"]] for e in edges))
    pairs = [(e["src"], e["dst"]) for e in edges]
    c.add("one edge per node pair", len(pairs) == len(set(pairs)))
    c.add("no relationship-identification LLM calls", gs.get("inferrer_llm_calls", 0) == 0,
          f"inferrer_llm_calls={gs.get('inferrer_llm_calls', 0)}")
    c.add("every segment translated", set(records) == set(ids), f"{len(records)}/{n}")
    # Context = direct parents only (no indirect ancestors, no multi-hop).
    ctx_ok = all(sorted(records[sid]["context_seg_ids"], key=order.get) == parents[sid]
                 for sid in ids if sid in records)
    if contexts:
        ctx_ok = ctx_ok and all(contexts.get(sid, {}).get("parent_ids", []) == parents[sid] for sid in ids)
    c.add("context = direct parents only", ctx_ok)
    if n:
        c.add("first segment has no parents / no context",
              not parents[ids[0]] and not records.get(ids[0], {}).get("context_seg_ids"))
    c.add("each direct parent used once (several relation labels do not duplicate context)",
          all(len(set(contexts.get(sid, {}).get("parent_ids", []))) == len(contexts.get(sid, {}).get("parent_ids", []))
              for sid in ids)
          and all(len(set(r.get("context_seg_ids", []))) == len(r.get("context_seg_ids", [])) for r in records.values()))
    if memories:
        versions = sorted({m.get("prompt_version") for m in memories.values()})
        c.add(f"memory prompt = {settings.memory.prompt_version}",
              versions == [settings.memory.prompt_version], ", ".join(map(str, versions)))
    if expect == "lexical":
        thr = settings.relation.lexical_threshold
        c.add(f"lexical threshold = configured {thr}" + (f" (expected {expect_threshold})" if expect_threshold is not None else ""),
              gs.get("inferrer_lexical_threshold") == thr and (expect_threshold is None or abs(thr - expect_threshold) < 1e-12),
              f"graph stats {gs.get('inferrer_lexical_threshold')}")
        analyzer = settings.relation.lexical_analyzer
        ngram = list(settings.relation.lexical_ngram_range)
        c.add(f"lexical representation = configured {analyzer} {ngram}"
              + (f" (expected {expect_analyzer} {expect_ngram})" if expect_analyzer or expect_ngram else ""),
              gs.get("inferrer_lexical_analyzer") == analyzer and gs.get("inferrer_lexical_ngram_range") == ngram
              and (expect_analyzer is None or analyzer == expect_analyzer)
              and (expect_ngram is None or ngram == list(expect_ngram)),
              f"graph stats {gs.get('inferrer_lexical_analyzer')} {gs.get('inferrer_lexical_ngram_range')}")
        sm = sims if sims is not None else []
        ok_matrix = (sims is not None and gs.get("inferrer_similarity_ids") == ids and len(sm) == n
                     and all(len(row) == n for row in sm))
        c.add("similarity matrix saved for every segment pair", ok_matrix)
        if ok_matrix:
            c.add("similarity matrix symmetric, scores in [0, 1]",
                  all(abs(sm[i][j] - sm[j][i]) <= 1e-6 and -1e-6 <= sm[i][j] <= 1 + 1e-6
                      for i in range(n) for j in range(n)))
            p0 = next((k for k, v in METHODS.items()
                       if v["analyzer"] == analyzer and list(v["ngram_range"]) == ngram), None)
            again = tfidf_similarity([s_["text"] for s_ in segments], analyzer, tuple(ngram)).matrix
            c.add(f"similarity matrix = P0 implementation ({p0}) recomputed on the segments",
                  p0 is not None and all(abs(sm[i][j] - float(again[i, j])) <= 1e-6
                                         for i in range(n) for j in range(n)))
            by_pair = {(order[e["src"]], order[e["dst"]]): e for e in edges}
            c.add("all sequential edges retained (Si -> Si+1, score 1.0)",
                  all((k, k + 1) in by_pair and by_pair[(k, k + 1)].get("relations", {}).get(SEQUENTIAL) == 1.0
                      for k in range(n - 1)))
            c.add(f"every non-consecutive edge is lexical with similarity > {thr}",
                  all(LEXICAL in e.get("relations", {}) and e["relations"][LEXICAL] > thr for e in additional))
            c.add(f"every lexical label has similarity > {thr} and equals the matrix",
                  all(e["relations"][LEXICAL] > thr
                      and abs(e["relations"][LEXICAL] - sm[order[e["src"]]][order[e["dst"]]]) <= 1e-6
                      for e in lexical_labelled))
            missing = [(i, j) for i in range(n) for j in range(i + 1, n) if sm[i][j] > thr
                       and LEXICAL not in by_pair.get((i, j), {}).get("relations", {})]
            c.add(f"every pair with similarity > {thr} has a lexical edge", not missing, str(missing[:5]))
            c.add("every edge stores its lexical score (also sequential-only edges)",
                  all(abs(e.get("scores", {}).get(LEXICAL, -1) - sm[order[e["src"]]][order[e["dst"]]]) <= 1e-6
                      for e in edges))
        if "inferrer_tfidf_nnz" in gs:  # runs that record TF-IDF feature statistics (L4 onwards)
            texts = [s_["text"] for s_ in segments]
            try:
                x = make_vectorizer(analyzer, tuple(ngram)).fit_transform(texts) if texts else None
            except ValueError:  # empty vocabulary
                x = None
            rows_, cols_, nnz_ = (x.shape[0], x.shape[1], int(x.nnz)) if x is not None else (n, 0, 0)
            want = tfidf_feature_stats(rows_, cols_, nnz_)
            c.add("TF-IDF feature statistics (shape, dimension, non-zeros, sparsity) = recomputed sparse matrix",
                  all(gs.get(f"inferrer_{k}") == v for k, v in want.items())
                  and gs.get("inferrer_vocabulary_size") == cols_,
                  f"saved {gs.get('inferrer_tfidf_matrix_shape')} nnz={gs.get('inferrer_tfidf_nnz')}, "
                  f"recomputed {want['tfidf_matrix_shape']} nnz={nnz_}")
            if analyzer == "char_wb" and ngram[0] < ngram[1] and x is not None:
                # One vectorizer, one feature space: its vocabulary is exactly the union of the
                # single-length vocabularies. (Not their sum: char_wb emits a padded word shorter
                # than n whole, e.g. " කර " is both a 4-gram and a "5-gram".)
                per_len = {}
                for k in range(ngram[0], ngram[1] + 1):
                    try:
                        per_len[k] = set(make_vectorizer("char_wb", (k, k)).fit(texts).vocabulary_)
                    except ValueError:
                        per_len[k] = set()
                combined = set(make_vectorizer(analyzer, tuple(ngram)).fit(texts).vocabulary_)
                c.add(f"one combined feature space: {ngram[0]}..{ngram[1]}-grams in one vocabulary "
                      "(= union of the single-length vocabularies)",
                      combined == set().union(*per_len.values()) and len(combined) == cols_,
                      ", ".join(f"{k}-grams={len(v)}" for k, v in per_len.items()) + f", combined={cols_}")
    if expect == "semantic" and cross_run:   # S3: cross-encoder relevance
        thr = settings.relation.semantic_threshold
        model = settings.relation.model_name
        c.add(f"semantic threshold = configured {thr}" + (f" (expected {expect_threshold})" if expect_threshold is not None else ""),
              gs.get("inferrer_semantic_threshold") == thr and (expect_threshold is None or abs(thr - expect_threshold) < 1e-12),
              f"graph stats {gs.get('inferrer_semantic_threshold')}")
        c.add(f"semantic model = configured {model}" + (f" (expected {expect_model})" if expect_model else ""),
              gs.get("inferrer_semantic_model") == model and (expect_model is None or model == expect_model),
              f"graph stats {gs.get('inferrer_semantic_model')}@{gs.get('inferrer_semantic_model_revision')}")
        c.add("cross-encoder (FlagReranker): no block embeddings, no cosine similarity",
              str(gs.get("inferrer_architecture", "")).startswith("cross-encoder")
              and gs.get("inferrer_crossencoder_library") == "FlagEmbedding.FlagReranker"
              and not any(k in gs for k in ("inferrer_embedding_dim", "inferrer_embedding_cache_keys",
                                            "inferrer_similarity_matrix")),
              f"architecture {gs.get('inferrer_architecture')}")
        want_pairs = {(ids[i], ids[j]) for i in range(n) for j in range(i + 1, n)}
        got_pairs = [(p["src"], p["dst"]) for p in rel_pairs]
        c.add("every earlier-to-later pair scored once: N(N-1)/2 pairs, no self or reverse pairs",
              len(got_pairs) == len(set(got_pairs)) == n * (n - 1) // 2 == len(want_pairs)
              and set(got_pairs) == want_pairs
              and gs.get("inferrer_n_candidate_pairs") == gs.get("inferrer_n_pair_scores") == len(got_pairs)
              == (gs.get("inferrer_n_pairs_scored") or 0) + (gs.get("inferrer_n_pair_cache_hits") or 0),
              f"{len(got_pairs)} pairs for N={n} (scored {gs.get('inferrer_n_pairs_scored')}, "
              f"cache hits {gs.get('inferrer_n_pair_cache_hits')})")
        c.add("input order: query = later block (Sj), passage = earlier block (Si)",
              gs.get("inferrer_input_ordering") == CROSS_INPUT_ORDER
              and all(p["query_seg_id"] == p["dst"] and p["passage_seg_id"] == p["src"]
                      and order[p["src"]] < order[p["dst"]] for p in rel_pairs))
        raws = np.array([p["raw_score"] for p in rel_pairs], dtype=float)
        norms = np.array([p["score"] for p in rel_pairs], dtype=float)
        c.add("sigmoid applied exactly once: score = sigmoid(raw), finite, in [0, 1]",
              bool(np.all(np.isfinite(raws)) and np.all(np.isfinite(norms))
                   and np.all((norms >= 0) & (norms <= 1))
                   and np.all(np.abs(norms - stable_sigmoid(raws)) <= 1e-6)),
              f"raw {raws.min() if raws.size else None}..{raws.max() if raws.size else None}")
        c.add(f"threshold applied to the sigmoid score (> {thr}), not to the raw logit",
              all(p["above_threshold"] == (p["score"] > thr) for p in rel_pairs))
        rm, rr = gs.get("inferrer_relevance_matrix"), gs.get("inferrer_relevance_raw_matrix")
        by_ij = {(order[p["src"]], order[p["dst"]]): p for p in rel_pairs}
        ok_rel = (rm is not None and rr is not None and gs.get("inferrer_relevance_ids") == ids
                  and len(rm) == n and all(len(row) == n for row in rm))
        c.add("relevance matrix: row = earlier, column = later; only i < j evaluated, not mirrored",
              ok_rel and all((rm[i][j] is None and rr[i][j] is None) if i >= j
                             else (rm[i][j] == by_ij[(i, j)]["score"] and rr[i][j] == by_ij[(i, j)]["raw_score"])
                             for i in range(n) for j in range(n)))
        native = gs.get("inferrer_native_max_length")
        msl = gs.get("inferrer_max_combined_length")
        want = settings.relation.semantic_max_seq_length or native
        c.add("max combined input length = verified native limit (min(tokenizer, positions - 2))",
              native is not None and msl == want and gs.get("inferrer_query_max_length") == msl * 3 // 4
              and native == min(gs.get("inferrer_tokenizer_model_max_length") or 0,
                                (gs.get("inferrer_max_position_embeddings") or 0) - 2),
              f"max_length={msl}, query_max_length={gs.get('inferrer_query_max_length')}, native={native}")
        ns = gs.get("inferrer_n_special_tokens_pair") or 0
        tok_ok = msl is not None and all(
            p["combined_tokens"] == p["query_tokens"] + p["passage_tokens"] + ns
            and p["model_input_tokens"] <= msl
            and p["truncated_query"] == (p["query_tokens"] > msl * 3 // 4)
            and p["model_input_tokens"] == min(p["query_tokens"], msl * 3 // 4)
            + min(p["passage_tokens"], msl - min(p["query_tokens"], msl * 3 // 4) - ns) + ns
            for p in rel_pairs)
        n_tr = sum(1 for p in rel_pairs if p["truncated_query"] or p["truncated_passage"])
        c.add("truncation statistics consistent (per pair and totals)",
              tok_ok and gs.get("inferrer_n_truncated_pairs") == n_tr
              and gs.get("inferrer_n_pairs_over_max_length") == sum(1 for p in rel_pairs if p["combined_tokens"] > (msl or 0)),
              f"max combined tokens {gs.get('inferrer_max_combined_tokens')}, truncated {n_tr}")
        if ok_rel:
            by_pair = {(order[e["src"]], order[e["dst"]]): e for e in edges}
            c.add("all sequential edges retained (Si -> Si+1, score 1.0)",
                  all((k, k + 1) in by_pair and by_pair[(k, k + 1)].get("relations", {}).get(SEQUENTIAL) == 1.0
                      for k in range(n - 1)))
            c.add(f"every non-consecutive edge is semantic with relevance > {thr}",
                  all(SEMANTIC in e.get("relations", {}) and e["relations"][SEMANTIC] > thr for e in additional))
            c.add(f"every semantic label has relevance > {thr} and equals the pair score (raw stored too)",
                  all(e["relations"][SEMANTIC] > thr
                      and e["relations"][SEMANTIC] == by_ij[(order[e["src"]], order[e["dst"]])]["score"]
                      and e.get("scores", {}).get("semantic_raw") == by_ij[(order[e["src"]], order[e["dst"]])]["raw_score"]
                      for e in semantic_labelled))
            missing = [(i, j) for (i, j), p in by_ij.items() if p["score"] > thr
                       and SEMANTIC not in by_pair.get((i, j), {}).get("relations", {})]
            c.add(f"every pair with relevance > {thr} has a semantic edge", not missing, str(missing[:5]))
            c.add("every edge stores its relevance score (also sequential-only edges)",
                  all(e.get("scores", {}).get(SEMANTIC) == by_ij[(order[e["src"]], order[e["dst"]])]["score"]
                      for e in edges))
            c.add("no lexical or other relationship labels",
                  all(set(e.get("relations", {})) <= {SEQUENTIAL, SEMANTIC} for e in edges))
    if expect == "semantic" and not cross_run:
        thr = settings.relation.semantic_threshold
        model = settings.relation.model_name
        c.add(f"semantic threshold = configured {thr}" + (f" (expected {expect_threshold})" if expect_threshold is not None else ""),
              gs.get("inferrer_semantic_threshold") == thr and (expect_threshold is None or abs(thr - expect_threshold) < 1e-12),
              f"graph stats {gs.get('inferrer_semantic_threshold')}")
        c.add(f"semantic model = configured {model}" + (f" (expected {expect_model})" if expect_model else ""),
              gs.get("inferrer_semantic_model") == model and (expect_model is None or model == expect_model),
              f"graph stats {gs.get('inferrer_semantic_model')}@{gs.get('inferrer_semantic_model_revision')}")
        dim = settings.relation.embedding_dim
        c.add(f"one embedding per block, matrix shape (N, {dim})",
              gs.get("inferrer_embedding_matrix_shape") == [n, dim] and gs.get("inferrer_n_embeddings") == n
              and gs.get("inferrer_embedding_dim") == dim,
              f"shape {gs.get('inferrer_embedding_matrix_shape')}, N={n}")
        c.add("embeddings L2-normalised (|v| = 1)",
              n == 0 or (abs((gs.get("inferrer_embedding_norm_min") or 0) - 1) <= 1e-3
                         and abs((gs.get("inferrer_embedding_norm_max") or 0) - 1) <= 1e-3),
              f"norms {gs.get('inferrer_embedding_norm_min')}..{gs.get('inferrer_embedding_norm_max')}")
        tok = gs.get("inferrer_block_token_counts") or []
        msl = gs.get("inferrer_max_seq_length")
        c.add("truncation statistics consistent (blocks over max_seq_length = truncated blocks)",
              len(tok) == n and msl is not None
              and gs.get("inferrer_n_truncated_blocks") == sum(1 for t in tok if t > msl)
              == gs.get("inferrer_n_blocks_over_max_seq_length"),
              f"max_seq_length={msl}, max tokens={max(tok, default=0)}, truncated={gs.get('inferrer_n_truncated_blocks')}")
        if settings.relation.method == "semantic_bge_m3":   # S2 only (S1 checks unchanged)
            encoded = gs.get("inferrer_n_blocks_encoded") or 0
            c.add("BGE-M3 dense embeddings only (BGEM3FlagModel; return_sparse=False, return_colbert_vecs=False)",
                  gs.get("inferrer_embedding_library") == "FlagEmbedding.BGEM3FlagModel"
                  and gs.get("inferrer_embedding_representation") == "dense"
                  and gs.get("inferrer_return_dense") is True and gs.get("inferrer_return_sparse") is False
                  and gs.get("inferrer_return_colbert_vecs") is False
                  and gs.get("inferrer_representations_returned") == (["dense_vecs"] if encoded else []),
                  f"returned {gs.get('inferrer_representations_returned')} for {encoded} encoded blocks")
            native = gs.get("inferrer_native_max_length")
            want = settings.relation.semantic_max_seq_length or native
            c.add("max input length = verified native BGE-M3 limit (min(tokenizer, positions - 2))",
                  native is not None and msl == want
                  and native == min(gs.get("inferrer_tokenizer_model_max_length") or 0,
                                    (gs.get("inferrer_max_position_embeddings") or 0) - 2),
                  f"max_length={msl}, native={native}, tokenizer={gs.get('inferrer_tokenizer_model_max_length')}, "
                  f"positions={gs.get('inferrer_max_position_embeddings')}")
        sm = sims if sims is not None else []
        ok_matrix = (sims is not None and gs.get("inferrer_similarity_ids") == ids and len(sm) == n
                     and all(len(row) == n for row in sm))
        c.add("similarity matrix saved for every segment pair", ok_matrix)
        c.add("embeddings exported (embeddings.npz, rows = segment order)",
              n == 0 or (embeddings is not None and embeddings.shape == (n, dim)),
              f"cache {settings.relation.semantic_cache_path}")
        if ok_matrix:
            c.add("similarity matrix symmetric, scores in [-1, 1]",
                  all(abs(sm[i][j] - sm[j][i]) <= 1e-6 and -1 - 1e-6 <= sm[i][j] <= 1 + 1e-6
                      for i in range(n) for j in range(n)))
            if settings.relation.method == "semantic_bge_m3":
                c.add("self-similarity = 1 (normalised non-zero embeddings)",
                      all(abs(sm[i][i] - 1) <= 1e-3 for i in range(n)),
                      f"diagonal {min((sm[i][i] for i in range(n)), default=None)}"
                      f"..{max((sm[i][i] for i in range(n)), default=None)}")
            if embeddings is not None:
                e64 = embeddings.astype(np.float64)
                again = e64 @ e64.T
                c.add("similarity matrix = cosine of the saved embeddings (dot product of L2-normalised rows)",
                      all(abs(sm[i][j] - float(again[i, j])) <= 1e-5 for i in range(n) for j in range(n)))
            by_pair = {(order[e["src"]], order[e["dst"]]): e for e in edges}
            c.add("all sequential edges retained (Si -> Si+1, score 1.0)",
                  all((k, k + 1) in by_pair and by_pair[(k, k + 1)].get("relations", {}).get(SEQUENTIAL) == 1.0
                      for k in range(n - 1)))
            c.add(f"every non-consecutive edge is semantic with cosine > {thr}",
                  all(SEMANTIC in e.get("relations", {}) and e["relations"][SEMANTIC] > thr for e in additional))
            c.add(f"every semantic label has cosine > {thr} and equals the matrix",
                  all(e["relations"][SEMANTIC] > thr
                      and abs(e["relations"][SEMANTIC] - sm[order[e["src"]]][order[e["dst"]]]) <= 1e-6
                      for e in semantic_labelled))
            missing = [(i, j) for i in range(n) for j in range(i + 1, n) if sm[i][j] > thr
                       and SEMANTIC not in by_pair.get((i, j), {}).get("relations", {})]
            c.add(f"every pair with cosine > {thr} has a semantic edge", not missing, str(missing[:5]))
            c.add("every edge stores its semantic score (also sequential-only edges)",
                  all(abs(e.get("scores", {}).get(SEMANTIC, -9) - sm[order[e["src"]]][order[e["dst"]]]) <= 1e-6
                      for e in edges))
            c.add("no lexical or other relationship labels",
                  all(set(e.get("relations", {})) <= {SEQUENTIAL, SEMANTIC} for e in edges))
    if expect == "sequential_only":
        c.add("N-1 sequential edges", len(seq_edges) == max(n - 1, 0) == len(edges),
              f"sequential={len(seq_edges)} edges={len(edges)} N={n}")
        c.add("no non-sequential edges", not non_seq and all(order[e["dst"]] - order[e["src"]] == 1 for e in edges))
        c.add("edge relations == {sequential: 1.0}",
              all(e.get("relations") == {SEQUENTIAL: 1.0} for e in edges))
        c.add("every later segment has exactly its predecessor as parent",
              all(parents[ids[k]] == [ids[k - 1]] for k in range(1, n)))
    if raw_run:
        tr_ = trace or {}
        mem_trace = tr_.get("memory_extraction", {})
        c.add("no structured-memory extraction or merging (no memory files, 0 memory requests)",
              not memories and not (d / "memories.json").exists() and not (d / "memory_contexts.json").exists()
              and not mem_trace.get("provider_calls") and not mem_trace.get("cache_hits"),
              f"memory provider calls={mem_trace.get('provider_calls', 0)} cache hits={mem_trace.get('cache_hits', 0)}")
        c.add("raw context recorded for every segment", set(contexts) == set(ids), f"{len(contexts)}/{n}")
        prompts_ = {sid: records.get(sid, {}).get("metadata", {}).get("prompt", "") for sid in ids}
        if n:
            c.add("first segment: no context in the prompt",
                  "--- BEGIN CONTEXT ---" not in prompts_[ids[0]] and not contexts.get(ids[0], {}).get("prompt_context"))
        by_id = {s["seg_id"]: s for s in segments}

        def expected_context(sid):  # rebuilt independently: complete source + this run's translation
            lines = []
            for pid in parents[sid]:
                lines += [f"[{by_id[pid]['order']}] source: {by_id[pid]['text']}",
                          f"[{by_id[pid]['order']}] translation: {records.get(pid, {}).get('target_text')}"]
            return "\n".join(lines)

        bad = [sid for sid in ids if contexts.get(sid, {}).get("prompt_context", "") != expected_context(sid)]
        c.add("context = complete source + generated translation of the direct parent only "
              "(no earlier block, no summary, no extraction)", not bad, ", ".join(bad[:5]))
        bad = [sid for sid in ids[1:] if f"--- BEGIN CONTEXT ---\n{contexts.get(sid, {}).get('prompt_context')}\n--- END CONTEXT ---"
               not in prompts_[sid]]
        c.add("context sent verbatim in the rendered translation prompt", not bad, ", ".join(bad[:5]))
        c.add("structured-memory instructions not rendered; general context instructions rendered",
              all("The context is structured memory" not in prompts_[sid] for sid in ids)
              and all("Context from earlier parts of the same document" in prompts_[sid] for sid in ids[1:]))
        c.add("no context truncation",
              not any(r.get("metadata", {}).get("context_truncated") for r in records.values())
              and not any(v.get("truncated") for v in contexts.values()))
    # Leakage: no reference paragraph (absent from the model's own output) may reach a prompt input.
    prompt_inputs = "\n".join([s["text"] for s in segments]
                              + [m.get("prompt", "") for m in memories.values()]
                              + [v.get("prompt_context", "") for v in contexts.values()]
                              + ([r.get("metadata", {}).get("prompt", "") for r in records.values()] if raw_run else []))
    leaked = []
    if reference:
        for para in reference.split("\n"):
            p = para.strip()
            if len(p) >= LEAK_MIN_CHARS and p not in translation and p in prompt_inputs:
                leaked.append(p[:60])
    c.add("no reference text in any prompt input", not leaked, "; ".join(leaked[:3]))

    # ---- metrics ------------------------------------------------------------------
    score = (score_document(doc_id, translation, reference, settings.evaluation)
             if reference is not None else None)
    timing = gs.get("timing", {})
    block_s, graph_s = timing.get("block_identification_s"), timing.get("graph_construction_s")
    elapsed = event.get("elapsed_s") if event else None
    translation_s = round(elapsed - (block_s or 0) - (graph_s or 0), 3) if elapsed is not None else None
    llm_latency = round(sum(r.get("latency_s", 0.0) for r in records.values()), 3)
    tr = trace or {}
    t_calls = tr.get("translation", {})
    m_calls = tr.get("memory_extraction", {})
    seg_rows, ctx_tokens = [], []
    for s in segments:
        sid = s["seg_id"]
        rec = records.get(sid, {})
        ctx = contexts.get(sid, {}).get("prompt_context", "")
        tok = estimate_tokens(ctx, cpt) if ctx else 0
        ctx_tokens.append(tok)
        seg_rows.append([doc_id, sid, s["order"], ", ".join(s["block_ids"]), ", ".join(parents[sid]),
                         ", ".join(rec.get("context_seg_ids", [])), tok, rec.get("tokens_in"),
                         rec.get("tokens_out"), rec.get("latency_s"), ", ".join(rec.get("flags", [])),
                         s["text"], rec.get("target_text"), ctx])
    row = {
        "doc_id": doc_id,
        "source": source, "translation": translation, "reference": reference,
        "bleu": score.bleu if score else None, "chrf++": score.chrf if score else None,
        "n_initial_blocks": len(blocks), "n_segments": n, "n_dag_nodes": len(graph["segments"]),
        "n_edges": len(edges), "n_sequential_edges": len(seq_edges), "n_non_sequential_edges": len(non_seq),
        "avg_direct_parents_per_segment": round(len(edges) / n, 4) if n else 0.0,
        "n_eligible_nonsequential_pairs": eligible,
        "n_lexical_labelled_edges": len(lexical_labelled),
        "n_additional_nonsequential_edges": len(additional),
        "nonsequential_edge_density": round(len(additional) / eligible, 6) if eligible else None,
        "avg_additional_parents_per_node": round(len(additional) / n, 6) if n else None,
        "max_direct_parents": max(n_parents, default=0),
        "pct_nodes_with_additional_context": round(100 * len(with_extra) / n, 4) if n else None,
        "block_identification_s": block_s,
        "tfidf_vectorization_s": gs.get("inferrer_tfidf_vectorization_s"),
        "similarity_s": gs.get("inferrer_similarity_s"),
        "edge_construction_s": gs.get("inferrer_edge_construction_s"),
        "graph_construction_s": graph_s,
        "translation_s": translation_s, "translation_llm_latency_s": llm_latency,
        "document_processing_s": elapsed,
        # Partial when part of the document was translated in an earlier (interrupted) session.
        "timing_partial": bool(translation_s is not None and llm_latency > translation_s + 1e-6),
        "relationship_llm_calls": gs.get("inferrer_llm_calls", 0),
        "translation_llm_calls": len(records),
        "memory_llm_calls": len(memories),
        # Segments whose memory JSON was invalid at least once and succeeded on a retry.
        "memory_segments_retried": sum(1 for m in memories.values() if m.get("parse_failures")),
        "translation_tokens_in": sum(r.get("tokens_in", 0) for r in records.values()),
        "translation_tokens_out": sum(r.get("tokens_out", 0) for r in records.values()),
        "memory_tokens_in": sum(m.get("tokens_in", 0) for m in memories.values()),
        "memory_tokens_out": sum(m.get("tokens_out", 0) for m in memories.values()),
        # Workflow trace, all sessions: newly executed provider calls vs cache hits / retries.
        "memory_extraction_llm_latency_s": round(m_calls.get("latency_s", 0.0), 3) if trace else None,
        "translation_provider_calls": t_calls.get("provider_calls") if trace else None,
        "translation_cache_hits": t_calls.get("cache_hits") if trace else None,
        "translation_retry_calls": t_calls.get("retry_calls") if trace else None,
        "memory_provider_calls": m_calls.get("provider_calls") if trace else None,
        "memory_cache_hits": m_calls.get("cache_hits") if trace else None,
        "memory_retry_calls": m_calls.get("retry_calls") if trace else None,
        "checkpoint_reused_stages": tr.get("checkpoint_reused_stages") if trace else None,
        "context_tokens_total_est": sum(ctx_tokens),
        "context_tokens_avg_per_segment_est": round(sum(ctx_tokens) / n, 2) if n else 0.0,
        "n_flagged_segments": sum(1 for r in records.values() if r.get("flags")),
        "validation_passed": c.passed,
        # TF-IDF feature statistics (lexical runs from L4 onwards; None for earlier runs).
        "tfidf_vocabulary_size": gs.get("inferrer_vocabulary_size"),
        "tfidf_vector_dim": gs.get("inferrer_tfidf_vector_dim"),
        "tfidf_matrix_shape": ("x".join(map(str, gs["inferrer_tfidf_matrix_shape"]))
                               if gs.get("inferrer_tfidf_matrix_shape") else None),
        "tfidf_nnz": gs.get("inferrer_tfidf_nnz"),
        "tfidf_matrix_sparsity": gs.get("inferrer_tfidf_sparsity"),
        # Semantic (S1) statistics; None for other runs.
        "n_semantic_labelled_edges": len(semantic_labelled),
        "semantic_model_load_s": gs.get("inferrer_semantic_model_load_s"),
        "embedding_s": gs.get("inferrer_embedding_s"),
        "graph_construction_excl_model_load_s": (round(graph_s - (gs.get("inferrer_semantic_model_load_s") or 0), 6)
                                                 if graph_s is not None and semantic_run else None),
        "n_embeddings": gs.get("inferrer_n_embeddings"),
        "embedding_matrix_shape": ("x".join(map(str, gs["inferrer_embedding_matrix_shape"]))
                                   if gs.get("inferrer_embedding_matrix_shape") else None),
        "n_blocks_encoded": gs.get("inferrer_n_blocks_encoded"),
        "n_embedding_cache_hits": gs.get("inferrer_n_embedding_cache_hits"),
        "n_embedding_batches": gs.get("inferrer_n_embedding_batches"),
        "max_seq_length": gs.get("inferrer_max_seq_length"),
        "max_block_tokens": gs.get("inferrer_max_block_tokens"),
        "n_truncated_blocks": gs.get("inferrer_n_truncated_blocks"),
        "pct_truncated_blocks": gs.get("inferrer_pct_truncated_blocks"),
        "truncated_seg_ids": ", ".join(gs.get("inferrer_truncated_seg_ids") or []) if semantic_run else None,
        **{f"nonseq_sim_{k}": v for k, v in (gs.get("inferrer_nonseq_similarity") or {}).items()},
        "_nonseq_scores": nonsequential_pair_scores(np.array(sims)) if semantic_run and sims else [],
        "_token_counts": gs.get("inferrer_block_token_counts") or [],
        "_revision": gs.get("inferrer_semantic_model_revision"),
        "_device": gs.get("inferrer_embedding_device"),
        **({  # S3 cross-encoder statistics (not added to other runs)
            "n_candidate_pairs": gs.get("inferrer_n_candidate_pairs"),
            "n_pair_scores": gs.get("inferrer_n_pair_scores"),
            "n_pairs_scored": gs.get("inferrer_n_pairs_scored"),
            "n_pair_cache_hits": gs.get("inferrer_n_pair_cache_hits"),
            "n_crossencoder_batches": gs.get("inferrer_n_crossencoder_batches"),
            "pair_generation_s": gs.get("inferrer_pair_generation_s"),
            "crossencoder_scoring_s": gs.get("inferrer_crossencoder_scoring_s"),
            "score_normalization_s": gs.get("inferrer_score_normalization_s"),
            "avg_scoring_s_per_pair": (round(gs["inferrer_crossencoder_scoring_s"] / gs["inferrer_n_pairs_scored"], 6)
                                       if gs.get("inferrer_n_pairs_scored") else None),
            "max_combined_length": gs.get("inferrer_max_combined_length"),
            "query_max_length": gs.get("inferrer_query_max_length"),
            "max_combined_tokens": gs.get("inferrer_max_combined_tokens"),
            "mean_combined_tokens": gs.get("inferrer_mean_combined_tokens"),
            "n_pairs_over_max_length": gs.get("inferrer_n_pairs_over_max_length"),
            "n_truncated_pairs": gs.get("inferrer_n_truncated_pairs"),
            "n_truncated_query_side": gs.get("inferrer_n_truncated_query_side"),
            "n_truncated_passage_side": gs.get("inferrer_n_truncated_passage_side"),
            "pct_truncated_pairs": gs.get("inferrer_pct_truncated_pairs"),
            "truncated_pairs": ", ".join(gs.get("inferrer_truncated_pairs") or []),
            **{f"nonseq_rel_{k}": v for k, v in (gs.get("inferrer_nonseq_relevance") or {}).items()},
            **{f"nonseq_rel_raw_{k}": v for k, v in (gs.get("inferrer_nonseq_relevance_raw") or {}).items()
               if k not in ("n_above_threshold", "pct_above_threshold")},
            "_nonseq_rel": [p["score"] for p in rel_pairs if order[p["dst"]] - order[p["src"]] >= 2],
            "_nonseq_rel_raw": [p["raw_score"] for p in rel_pairs if order[p["dst"]] - order[p["src"]] >= 2],
            "_combined_tokens": [p["combined_tokens"] for p in rel_pairs],
            "_ce": {k: gs.get(f"inferrer_{k}") for k in (
                "architecture", "crossencoder_library", "input_ordering", "score_normalization",
                "threshold_rule", "truncation_strategy", "crossencoder_device", "crossencoder_precision",
                "crossencoder_batch_size", "max_combined_length", "query_max_length", "n_special_tokens_pair",
                "tokenizer_model_max_length", "max_position_embeddings", "native_max_length",
                "embedding_statistics")},
        } if cross_run else {}),
        **({  # M4 raw-context statistics (not added to other runs)
            "context_source_tokens_est": sum(v.get("source_context_tokens_est", 0) for v in contexts.values()),
            "context_target_tokens_est": sum(v.get("target_context_tokens_est", 0) for v in contexts.values()),
            "max_context_tokens_est": max(ctx_tokens, default=0),
            "n_segments_empty_context": sum(1 for t in ctx_tokens if not t),
            "n_segments_nonempty_context": sum(1 for t in ctx_tokens if t),
            "n_context_truncations": sum(1 for v in contexts.values() if v.get("truncated"))
                                     + sum(1 for r in records.values() if r.get("metadata", {}).get("context_truncated")),
            "avg_translation_prompt_tokens": (round(sum(r.get("tokens_in", 0) for r in records.values()) / len(records), 2)
                                              if records else None),
            "raw_context_construction_s": round(sum(v.get("context_construction_s", 0.0) for v in contexts.values()), 6),
            "document_reconstruction_s": doc_stats.get("document_reconstruction_s"),
        } if raw_run else {}),
        "_m3": {k: gs.get(f"inferrer_{k}") for k in (
            "embedding_library", "embedding_representation", "return_dense", "return_sparse",
            "return_colbert_vecs", "padding", "tokenizer_model_max_length", "max_position_embeddings",
            "native_max_length") if gs.get(f"inferrer_{k}") is not None},
    }
    dump(d / "evaluation.json", {k: v for k, v in row.items()
                                 if k not in ("source", "translation", "reference") and not k.startswith("_")})
    reusable = {"doc_id": doc_id, "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "segmenter": gs.get("segmenter"), "input_unit": gs.get("input_unit"), "segments": segments}
    return row, seg_rows, c.rows, reusable


DOC_COLUMNS = [
    "doc_id", "source", "translation", "reference", "bleu", "chrf++",
    "n_initial_blocks", "n_segments", "n_dag_nodes", "n_edges", "n_sequential_edges", "n_non_sequential_edges",
    "avg_direct_parents_per_segment", "n_eligible_nonsequential_pairs", "n_lexical_labelled_edges",
    "n_additional_nonsequential_edges", "nonsequential_edge_density", "avg_additional_parents_per_node",
    "max_direct_parents", "pct_nodes_with_additional_context",
    "block_identification_s", "tfidf_vectorization_s", "similarity_s", "edge_construction_s",
    "graph_construction_s", "translation_s",
    "translation_llm_latency_s", "memory_extraction_llm_latency_s", "document_processing_s", "timing_partial",
    "relationship_llm_calls", "translation_llm_calls", "memory_llm_calls", "memory_segments_retried",
    "translation_provider_calls", "translation_cache_hits", "translation_retry_calls",
    "memory_provider_calls", "memory_cache_hits", "memory_retry_calls", "checkpoint_reused_stages",
    "translation_tokens_in", "translation_tokens_out",
    "memory_tokens_in", "memory_tokens_out", "context_tokens_total_est", "context_tokens_avg_per_segment_est",
    "n_flagged_segments", "validation_passed",
    "tfidf_vocabulary_size", "tfidf_vector_dim", "tfidf_matrix_shape", "tfidf_nnz", "tfidf_matrix_sparsity",
]
SIM_STATS = ["n_pairs", "min", "max", "mean", "median", "std", "p25", "p75", "p90", "p95",
             "n_above_threshold", "pct_above_threshold"]
LEXICAL_ONLY = {"n_lexical_labelled_edges", "tfidf_vectorization_s", "tfidf_vocabulary_size", "tfidf_vector_dim",
                "tfidf_matrix_shape", "tfidf_nnz", "tfidf_matrix_sparsity"}


CE_COLUMNS = ["n_candidate_pairs", "n_pair_scores", "n_pairs_scored", "n_pair_cache_hits",
              "n_crossencoder_batches", "avg_scoring_s_per_pair", "max_combined_length", "query_max_length",
              "max_combined_tokens", "mean_combined_tokens", "n_pairs_over_max_length", "n_truncated_pairs",
              "n_truncated_query_side", "n_truncated_passage_side", "pct_truncated_pairs", "truncated_pairs"]


RAW_COLUMNS = ["context_source_tokens_est", "context_target_tokens_est", "max_context_tokens_est",
               "n_segments_empty_context", "n_segments_nonempty_context", "n_context_truncations",
               "avg_translation_prompt_tokens", "raw_context_construction_s", "document_reconstruction_s"]


def doc_columns(method: str, raw: bool = False) -> list[str]:
    """L0-L4 keep DOC_COLUMNS exactly; S1/S2 replace the lexical columns with semantic ones;
    S3 replaces the embedding/cosine columns with cross-encoder ones (no embeddings in S3);
    M4 (raw direct-parent context, sequential DAG) adds the raw-context columns to L0's."""
    if raw:
        return DOC_COLUMNS + RAW_COLUMNS
    if method in CROSS_ENCODER_METHODS:
        cols = []
        for c_ in DOC_COLUMNS:
            if c_ in LEXICAL_ONLY or c_ == "similarity_s":
                continue
            cols.append(c_)
            if c_ == "n_eligible_nonsequential_pairs":
                cols.append("n_semantic_labelled_edges")
            if c_ == "block_identification_s":
                cols += ["semantic_model_load_s", "pair_generation_s", "crossencoder_scoring_s",
                         "score_normalization_s"]
            if c_ == "graph_construction_s":
                cols.append("graph_construction_excl_model_load_s")
        return (cols + CE_COLUMNS + [f"nonseq_rel_{k}" for k in SIM_STATS]
                + [f"nonseq_rel_raw_{k}" for k in SIM_STATS if k not in ("n_above_threshold", "pct_above_threshold")])
    if method not in SEMANTIC_METHODS:
        return DOC_COLUMNS
    cols = []
    for c_ in DOC_COLUMNS:
        if c_ in LEXICAL_ONLY:
            continue
        cols.append(c_)
        if c_ == "n_eligible_nonsequential_pairs":
            cols.append("n_semantic_labelled_edges")
        if c_ == "block_identification_s":
            cols += ["semantic_model_load_s", "embedding_s"]
        if c_ == "graph_construction_s":
            cols.append("graph_construction_excl_model_load_s")
    return cols + ["n_embeddings", "embedding_matrix_shape", "n_blocks_encoded", "n_embedding_cache_hits",
                   "n_embedding_batches", "max_seq_length", "max_block_tokens", "n_truncated_blocks",
                   "pct_truncated_blocks", "truncated_seg_ids"] + [f"nonseq_sim_{k}" for k in SIM_STATS]


SEG_COLUMNS = ["doc_id", "seg_id", "order", "block_ids", "direct_parent_ids", "context_seg_ids",
               "context_tokens_est", "translation_tokens_in", "translation_tokens_out", "latency_s",
               "flags", "source_text", "translation", "context_text"]


def crossencoder_overall(rows: list[dict], settings: Settings) -> dict:
    """S3 overall: cross-encoder configuration, pairwise inference, truncation and pooled
    relevance statistics (sigmoid and raw). No embedding statistics (not applicable)."""
    rs = settings.relation
    ce = next((r["_ce"] for r in rows if r.get("_ce")), {})
    combined = [t for r in rows for t in r["_combined_tokens"]]
    n_pairs = sum(r["n_candidate_pairs"] or 0 for r in rows)
    n_trunc = sum(r["n_truncated_pairs"] or 0 for r in rows)
    scored = sum(r["n_pairs_scored"] or 0 for r in rows)
    score_s = sum(r["crossencoder_scoring_s"] or 0 for r in rows)
    pooled = similarity_summary([x for r in rows for x in r["_nonseq_rel"]], rs.semantic_threshold)
    pooled_raw = similarity_summary([x for r in rows for x in r["_nonseq_rel_raw"]], None)
    per_doc = [r["n_candidate_pairs"] or 0 for r in rows]
    return {
        "semantic_model": rs.model_name,
        "semantic_model_revision": next((r.get("_revision") for r in rows if r.get("_revision")), None),
        "semantic_threshold": rs.semantic_threshold,
        "semantic_threshold_rule": "sigmoid(raw cross-encoder logit) > threshold (fixed; no S0 threshold analysis)",
        "semantic_score_type": "cross-encoder relevance (sigmoid of raw logit); not cosine, not a calibrated probability",
        "crossencoder_architecture": ce.get("architecture"),
        "crossencoder_library": ce.get("crossencoder_library"),
        "crossencoder_input_ordering": ce.get("input_ordering"),
        "crossencoder_score_normalization": ce.get("score_normalization"),
        "crossencoder_truncation_strategy": ce.get("truncation_strategy"),
        "crossencoder_device": ce.get("crossencoder_device"),
        "crossencoder_precision": ce.get("crossencoder_precision"),
        "crossencoder_batch_size": ce.get("crossencoder_batch_size"),
        "max_combined_length": ce.get("max_combined_length"),
        "query_max_length": ce.get("query_max_length"),
        "n_special_tokens_pair": ce.get("n_special_tokens_pair"),
        "tokenizer_model_max_length": ce.get("tokenizer_model_max_length"),
        "max_position_embeddings": ce.get("max_position_embeddings"),
        "native_max_length": ce.get("native_max_length"),
        "embedding_statistics": ce.get("embedding_statistics"),
        "n_semantic_labelled_edges_total": sum(r["n_semantic_labelled_edges"] for r in rows),
        "n_candidate_pairs_total": n_pairs,
        "n_pair_scores_total": sum(r["n_pair_scores"] or 0 for r in rows),
        "n_pairs_scored_total": scored,
        "n_pair_cache_hits_total": sum(r["n_pair_cache_hits"] or 0 for r in rows),
        "n_crossencoder_batches_total": sum(r["n_crossencoder_batches"] or 0 for r in rows),
        "avg_candidate_pairs_per_document": mean(per_doc),
        "max_candidate_pairs_per_document": max(per_doc, default=None),
        "semantic_model_load_s_total": round(sum(r["semantic_model_load_s"] or 0 for r in rows), 3),
        "pair_generation_s_total": round(sum(r["pair_generation_s"] or 0 for r in rows), 3),
        "crossencoder_scoring_s_total": round(score_s, 3),
        "score_normalization_s_total": round(sum(r["score_normalization_s"] or 0 for r in rows), 4),
        "avg_scoring_s_per_pair": round(score_s / scored, 6) if scored else None,
        "graph_construction_excl_model_load_s_total": round(
            sum(r["graph_construction_excl_model_load_s"] or 0 for r in rows), 3),
        "combined_tokens_max": max(combined, default=None),
        "combined_tokens_mean": round(statistics.mean(combined), 2) if combined else None,
        "n_pairs_over_max_length_total": sum(r["n_pairs_over_max_length"] or 0 for r in rows),
        "n_truncated_pairs_total": n_trunc,
        "n_truncated_query_side_total": sum(r["n_truncated_query_side"] or 0 for r in rows),
        "n_truncated_passage_side_total": sum(r["n_truncated_passage_side"] or 0 for r in rows),
        "pct_truncated_pairs": round(100 * n_trunc / n_pairs, 4) if n_pairs else None,
        "n_documents_with_truncated_pairs": sum(1 for r in rows if r["n_truncated_pairs"]),
        **{f"pooled_nonseq_rel_{k}": v for k, v in pooled.items()},
        **{f"pooled_nonseq_rel_raw_{k}": v for k, v in pooled_raw.items()
           if k not in ("n_above_threshold", "pct_above_threshold")},
        **{f"docmean_nonseq_rel_{k}": mean([r.get(f"nonseq_rel_{k}") for r in rows])
           for k in ("mean", "median", "max", "pct_above_threshold")},
        **{f"docmean_nonseq_rel_raw_{k}": mean([r.get(f"nonseq_rel_raw_{k}") for r in rows])
           for k in ("mean", "median", "max")},
    }


def raw_context_overall(rows: list[dict], settings: Settings) -> dict:
    """M4 overall: what the context was and how large it was (estimates as in L0)."""
    calls = sum(r["translation_llm_calls"] for r in rows)
    return {
        "context_representation": ("raw bilingual: complete original source text and this run's generated "
                                   "translation of the direct parent (B(i-1)); no structured memory"),
        "context_format": "[k] source: <source text>\n[k] translation: <generated translation> (k = 0-based block position)",
        "context_mode": settings.translation.condition,
        "context_token_estimate": f"chars / {settings.translation.chars_per_token_estimate} (as in L0-S3)",
        "context_source_tokens_total_est": sum(r["context_source_tokens_est"] for r in rows),
        "context_target_tokens_total_est": sum(r["context_target_tokens_est"] for r in rows),
        "max_context_tokens_est": max((r["max_context_tokens_est"] for r in rows), default=None),
        "n_segments_empty_context_total": sum(r["n_segments_empty_context"] for r in rows),
        "n_segments_nonempty_context_total": sum(r["n_segments_nonempty_context"] for r in rows),
        "n_context_truncations_total": sum(r["n_context_truncations"] for r in rows),
        "avg_translation_prompt_tokens": (round(sum(r["translation_tokens_in"] for r in rows) / calls, 2)
                                          if calls else None),
        "avg_context_tokens_per_nonempty_segment_est": (
            round(sum(r["context_tokens_total_est"] for r in rows)
                  / sum(r["n_segments_nonempty_context"] for r in rows), 2)
            if sum(r["n_segments_nonempty_context"] for r in rows) else None),
        "raw_context_construction_s_total": round(sum(r["raw_context_construction_s"] or 0 for r in rows), 4),
        "document_reconstruction_s_total": round(sum(r["document_reconstruction_s"] or 0 for r in rows), 4),
        "memory_extraction_requests_total": sum(r["memory_llm_calls"] for r in rows),
    }


def semantic_overall(rows: list[dict], settings: Settings) -> dict:
    """S1 overall: model, embedding, truncation and pooled similarity statistics."""
    rs = settings.relation
    tokens = [t for r in rows for t in r["_token_counts"]]
    n_trunc = sum(r["n_truncated_blocks"] or 0 for r in rows)
    pooled = similarity_summary([x for r in rows for x in r["_nonseq_scores"]], rs.semantic_threshold)
    return {
        "semantic_model": rs.model_name,
        "semantic_model_revision": next((r.get("_revision") for r in rows if r.get("_revision")), None),
        "semantic_threshold": rs.semantic_threshold,
        "semantic_threshold_rule": "cosine > threshold (fixed; no S0 threshold analysis)",
        "embedding_dim": rs.embedding_dim,
        "embedding_normalization": "l2" if rs.normalize_embeddings else "none",
        "embedding_precision": rs.semantic_precision,
        "embedding_batch_size": rs.batch_size,
        "embedding_device": next((r.get("_device") for r in rows if r.get("_device")), None),
        "max_seq_length": next((r["max_seq_length"] for r in rows if r["max_seq_length"]), None),
        "n_semantic_labelled_edges_total": sum(r["n_semantic_labelled_edges"] for r in rows),
        "n_embeddings_total": sum(r["n_embeddings"] or 0 for r in rows),
        "n_blocks_encoded_total": sum(r["n_blocks_encoded"] or 0 for r in rows),
        "n_embedding_cache_hits_total": sum(r["n_embedding_cache_hits"] or 0 for r in rows),
        "n_embedding_batches_total": sum(r["n_embedding_batches"] or 0 for r in rows),
        "semantic_model_load_s_total": round(sum(r["semantic_model_load_s"] or 0 for r in rows), 3),
        "embedding_s_total": round(sum(r["embedding_s"] or 0 for r in rows), 3),
        "graph_construction_excl_model_load_s_total": round(
            sum(r["graph_construction_excl_model_load_s"] or 0 for r in rows), 3),
        "block_tokens_max": max(tokens, default=None),
        "block_tokens_mean": round(statistics.mean(tokens), 2) if tokens else None,
        "n_blocks_truncated_total": n_trunc,
        "pct_blocks_truncated": round(100 * n_trunc / len(tokens), 4) if tokens else None,
        "n_documents_with_truncated_blocks": sum(1 for r in rows if r["n_truncated_blocks"]),
        **{f"pooled_nonseq_sim_{k}": v for k, v in pooled.items()},
        **{f"docmean_nonseq_sim_{k}": mean([r.get(f"nonseq_sim_{k}") for r in rows])
           for k in ("mean", "median", "max", "pct_above_threshold")},
        # S2 (BGE-M3) configuration; empty for S1, so S1 reports are unchanged
        **next((r["_m3"] for r in rows if r.get("_m3")), {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--experiment-id", default=None)
    ap.add_argument("--expect", choices=["sequential_only", "lexical", "semantic"], default=None)
    ap.add_argument("--expect-threshold", type=float, default=None,
                    help="with --expect lexical: the lexical threshold the run must have used")
    ap.add_argument("--expect-analyzer", choices=["word", "char_wb"], default=None,
                    help="with --expect lexical: the analyzer the run must have used")
    ap.add_argument("--expect-ngram", type=int, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="with --expect lexical: the n-gram range the run must have used")
    ap.add_argument("--expect-model", default=None,
                    help="with --expect semantic: the embedding model the run must have used")
    ap.add_argument("--split", type=Path, default=None,
                    help="split JSON (e.g. configs/splits/P0_dev_split.json): report only its --portion")
    ap.add_argument("--portion", choices=["dev", "test"], default="test")
    ap.add_argument("--hardware", type=Path, default=None, help="hardware.json written by the notebook")
    ap.add_argument("--timing", type=Path, default=None, help="notebook timing JSON (model load, wall times)")
    args = ap.parse_args()

    t_eval = time.perf_counter()
    cfg = yaml.safe_load((args.run / "config_used.yaml").read_text(encoding="utf-8"))
    settings = Settings.model_validate(cfg)
    exp_id = args.experiment_id or settings.run_name
    events = doc_events(args.run)
    keep = split_doc_ids(args.split, args.portion)
    docs = sorted(p for p in (args.run / "documents").iterdir()
                  if (p / "stats.json").exists() and (p / "translation.txt").exists()
                  and (keep is None or p.name in keep))
    traces = trace_by_doc(args.run)

    rows, seg_rows, val_rows, reusable = [], [], [], []
    for d in docs:
        row, segs, checks, reuse = analyse_document(d, settings, args.expect, events.get(d.name),
                                                    traces.get(d.name), args.expect_threshold,
                                                    args.expect_analyzer, args.expect_ngram, args.expect_model)
        rows.append(row)
        seg_rows += segs
        val_rows += checks
        reusable.append(reuse)
    with (args.run / "segments_reusable.jsonl").open("w", encoding="utf-8") as fh:
        for item in reusable:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    scored = [r for r in rows if r["reference"] is not None]
    corpus = (score_corpus([r["translation"] for r in scored], [r["reference"] for r in scored],
                           settings.evaluation) if scored else None)
    failures = failure_events(args.run)
    if keep is not None:
        failures = {k: v for k, v in failures.items() if k in keep}
    done = {r["doc_id"] for r in rows}
    failed_docs = sorted(set(failures) - done)         # still failed at the end
    recovered = sorted(set(failures) & done)           # failed once, translated on a later attempt
    fail_rows = [{**f, "recovered": f["doc_id"] in done} for doc in sorted(failures) for f in failures[doc]]
    n_attempted = len(rows) + len(failed_docs)
    results = load(args.run / "results.json") if (args.run / "results.json").exists() else {}
    calls = results.get("calls") or {}
    hardware = load(args.hardware) if args.hardware and args.hardware.exists() else {}
    nb_timing = load(args.timing) if args.timing and args.timing.exists() else {}

    def total(key):
        return round(sum(r[key] or 0 for r in rows), 4)

    n_docs = len(rows)
    n_segments = total("n_segments")
    dims = [r["tfidf_vector_dim"] for r in rows if r["tfidf_vector_dim"] is not None]
    feat_rows = [r for r in rows if r["tfidf_vector_dim"] is not None]
    tfidf_entries = sum(r["n_segments"] * r["tfidf_vector_dim"] for r in feat_rows)
    overall = {
        "experiment_id": exp_id,
        "direction": settings.langs.direction,
        "translation_model": settings.llm.model,
        "relation_method": settings.relation.method,
        "translation_condition": settings.translation.condition,
        "translation_prompt": settings.translation.prompt_version,
        "memory_prompt": ("not applicable (M4: no memory extraction)" if settings.translation.uses_raw_parent_context
                          else settings.memory.prompt_version),
        "lexical_analyzer": settings.relation.lexical_analyzer if settings.relation.method == "lexical_tfidf" else None,
        "lexical_ngram_range": (str(list(settings.relation.lexical_ngram_range))
                                if settings.relation.method == "lexical_tfidf" else None),
        "lexical_threshold": settings.relation.lexical_threshold if settings.relation.method == "lexical_tfidf" else None,
        "document_selection": f"{args.split} [{args.portion}]" if args.split else "all documents in the run",
        "n_documents_translated": n_docs,
        "n_documents_failed": len(failed_docs),
        "failed_doc_ids": ", ".join(failed_docs),
        "n_documents_attempted": n_attempted,
        "document_failure_rate": round(len(failed_docs) / n_attempted, 4) if n_attempted else None,
        "n_failed_attempts_total": len(fail_rows),
        "n_documents_recovered_on_retry": len(recovered),
        "recovered_doc_ids": ", ".join(recovered),
        "failures_by_error_type": json.dumps(Counter(f["error_type"] for f in fail_rows), sort_keys=True),
        "failed_attempts_time_lost_s": round(sum(f["time_lost_s"] or 0 for f in fail_rows), 1),
        "n_documents_scored": len(scored),
        "n_documents_validation_passed": sum(r["validation_passed"] for r in rows),
        "corpus_bleu": corpus.bleu if corpus else None,
        "corpus_chrf++": corpus.chrf if corpus else None,
        "mean_doc_bleu": mean([r["bleu"] for r in scored]),
        "mean_doc_chrf++": mean([r["chrf++"] for r in scored]),
        "bleu_tokenize": settings.evaluation.bleu_tokenize,
        "n_initial_blocks_total": total("n_initial_blocks"),
        "n_segments_total": n_segments,
        "n_dag_nodes_total": total("n_dag_nodes"),
        "n_sequential_edges_total": total("n_sequential_edges"),
        "n_non_sequential_edges_total": total("n_non_sequential_edges"),
        "n_eligible_nonsequential_pairs_total": total("n_eligible_nonsequential_pairs"),
        "n_lexical_labelled_edges_total": total("n_lexical_labelled_edges"),
        "n_additional_nonsequential_edges_total": total("n_additional_nonsequential_edges"),
        "docmean_nonsequential_edge_density": mean([r["nonsequential_edge_density"] for r in rows]),
        "pooled_nonsequential_edge_density": (round(total("n_additional_nonsequential_edges")
                                                    / total("n_eligible_nonsequential_pairs"), 6)
                                              if total("n_eligible_nonsequential_pairs") else None),
        "docmean_avg_additional_parents_per_node": mean([r["avg_additional_parents_per_node"] for r in rows]),
        "pooled_additional_parents_per_node": (round(total("n_additional_nonsequential_edges") / n_segments, 6)
                                               if n_segments else None),
        "docmean_avg_direct_parents_per_segment": mean([r["avg_direct_parents_per_segment"] for r in rows]),
        "max_direct_parents": max((r["max_direct_parents"] for r in rows), default=None),
        "docmean_max_direct_parents": mean([r["max_direct_parents"] for r in rows]),
        "docmean_pct_nodes_with_additional_context": mean([r["pct_nodes_with_additional_context"] for r in rows]),
        "n_edges_total": total("n_edges"),
        "avg_segments_per_document": round(n_segments / n_docs, 4) if n_docs else None,
        "avg_edges_per_document": round(total("n_edges") / n_docs, 4) if n_docs else None,
        "avg_direct_parents_per_segment": round(total("n_edges") / n_segments, 4) if n_segments else None,
        "block_identification_s_total": total("block_identification_s"),
        "tfidf_vectorization_s_total": total("tfidf_vectorization_s"),
        "similarity_s_total": total("similarity_s"),
        "edge_construction_s_total": total("edge_construction_s"),
        "graph_construction_s_total": total("graph_construction_s"),
        "translation_s_total": total("translation_s"),
        "translation_llm_latency_s_total": total("translation_llm_latency_s"),
        "memory_extraction_llm_latency_s_total": total("memory_extraction_llm_latency_s"),
        "translation_provider_calls_total": total("translation_provider_calls"),
        "translation_cache_hits_total": total("translation_cache_hits"),
        "translation_retry_calls_total": total("translation_retry_calls"),
        "memory_provider_calls_total": total("memory_provider_calls"),
        "memory_cache_hits_total": total("memory_cache_hits"),
        "memory_retry_calls_total": total("memory_retry_calls"),
        "checkpoint_reused_stages_total": total("checkpoint_reused_stages"),
        "document_processing_s_total": total("document_processing_s"),
        "avg_document_processing_s": mean([r["document_processing_s"] for r in rows]),
        "n_documents_timing_partial": sum(r["timing_partial"] for r in rows),
        "relationship_llm_calls_total": total("relationship_llm_calls"),
        "translation_llm_calls_total": total("translation_llm_calls"),
        "memory_llm_calls_total": total("memory_llm_calls"),
        "memory_segments_retried_total": total("memory_segments_retried"),
        "memory_retry_rate": (round(total("memory_segments_retried") / total("memory_llm_calls"), 4)
                              if total("memory_llm_calls") else None),
        "provider_calls_by_purpose": json.dumps(calls.get("by_purpose", {}), ensure_ascii=False),
        "translation_tokens_in_total": total("translation_tokens_in"),
        "translation_tokens_out_total": total("translation_tokens_out"),
        "memory_tokens_in_total": total("memory_tokens_in"),
        "memory_tokens_out_total": total("memory_tokens_out"),
        "context_tokens_total_est": total("context_tokens_total_est"),
        "avg_context_tokens_per_segment_est": round(total("context_tokens_total_est") / n_segments, 2) if n_segments else None,
        "avg_context_tokens_per_document_est": round(total("context_tokens_total_est") / n_docs, 2) if n_docs else None,
        # TF-IDF feature statistics (feature matrix, not the DAG); None when the run has none.
        "tfidf_vector_dim_avg": mean(dims) if dims else None,
        "tfidf_vector_dim_min": min(dims, default=None),
        "tfidf_vector_dim_max": max(dims, default=None),
        "tfidf_nnz_total": sum(r["tfidf_nnz"] for r in feat_rows) if feat_rows else None,
        "docmean_tfidf_matrix_sparsity": (mean([r["tfidf_matrix_sparsity"] for r in feat_rows])
                                          if feat_rows else None),
        "pooled_tfidf_matrix_sparsity": (round(1 - sum(r["tfidf_nnz"] for r in feat_rows) / tfidf_entries, 6)
                                         if tfidf_entries else None),
        "n_documents_empty_tfidf_vocabulary": (sum(1 for r in feat_rows if r["tfidf_vector_dim"] == 0)
                                               if feat_rows else None),
        **(semantic_overall(rows, settings) if settings.relation.method in BI_ENCODER_METHODS
           else crossencoder_overall(rows, settings) if settings.relation.method in CROSS_ENCODER_METHODS
           else {}),
        **(raw_context_overall(rows, settings) if settings.translation.uses_raw_parent_context else {}),
        # per-session lists (resumed runs) are written as JSON text
        **{f"notebook_{k}": json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in nb_timing.items()},
    }
    if settings.relation.method in SEMANTIC_METHODS:  # lexical-only keys do not apply
        for k in [k for k in overall if k.startswith(("lexical_", "tfidf_", "docmean_tfidf", "pooled_tfidf"))
                  or k in ("n_lexical_labelled_edges_total", "n_documents_empty_tfidf_vocabulary")]:
            del overall[k]
    if settings.relation.method in CROSS_ENCODER_METHODS:  # no cosine step in S3
        del overall["similarity_s_total"]
    overall["evaluation_s"] = round(time.perf_counter() - t_eval, 3)
    if "notebook_model_load_s" in overall:
        overall["total_pipeline_s"] = round(
            overall["document_processing_s_total"] + (overall.get("notebook_model_load_s") or 0)
            + overall["evaluation_s"], 3)
    if settings.translation.uses_raw_parent_context:
        # M4 primary metrics first (comparable with the L0 values of the same names).
        lexical_keys = [k for k in overall if k.startswith(("lexical_", "tfidf_", "docmean_tfidf", "pooled_tfidf"))
                        or k in ("n_lexical_labelled_edges_total", "n_documents_empty_tfidf_vocabulary")]
        for k in lexical_keys:
            del overall[k]
        primary = {
            "primary_bleu": overall["corpus_bleu"],
            "primary_chrf++": overall["corpus_chrf++"],
            "primary_xcomet_xl": None,  # not computed in this experiment (not part of the L0 evaluation)
            "primary_avg_context_tokens_per_segment_est": overall["avg_context_tokens_per_segment_est"],
            "primary_avg_graph_time_s": mean([(r["block_identification_s"] or 0) + (r["graph_construction_s"] or 0)
                                              for r in rows]),
            "primary_avg_translation_time_s": mean([r["translation_s"] for r in rows]),
            "primary_avg_processing_time_s": overall["avg_document_processing_s"],
            "primary_failed_documents": overall["n_documents_failed"],
        }
        head = {k: overall[k] for k in ("experiment_id", "direction", "translation_model", "relation_method",
                                        "translation_condition")}
        overall = {**head, **primary,
                   "successful_doc_ids": ", ".join(r["doc_id"] for r in rows),
                   **{k: v for k, v in overall.items() if k not in head}}

    summary = {"overall": overall, "hardware": hardware, "failures": fail_rows,
               "validation_failures": [r for r in val_rows if not r[2]]}
    dump(args.run / "summary.json", summary)

    wb = Workbook()
    ws = wb.active
    ws.title = "documents"
    columns = doc_columns(settings.relation.method, raw=settings.translation.uses_raw_parent_context)
    ws.append(columns)
    for r in rows:
        ws.append([cell(r.get(k)) for k in columns])
    ws = wb.create_sheet("overall")
    ws.append(["metric", "value"])
    for k, v in overall.items():
        ws.append([k, cell(v)])
    ws = wb.create_sheet("segments")
    ws.append(SEG_COLUMNS)
    for r in seg_rows:
        ws.append([cell(v) for v in r])
    ws = wb.create_sheet("failures")
    fail_cols = ["doc_id", "attempt", "ts", "error_type", "failed_seg_id", "time_lost_s", "recovered", "error"]
    ws.append(fail_cols)
    for f in fail_rows:
        ws.append([cell(f[k]) for k in fail_cols])
    ws = wb.create_sheet("validation")
    ws.append(["doc_id", "check", "passed", "detail"])
    for r in val_rows:
        ws.append([cell(v) for v in r])
    ws = wb.create_sheet("hardware")
    ws.append(["key", "value"])
    for k, v in hardware.items():
        ws.append([k, cell(v if isinstance(v, (str, int, float, bool)) or v is None else json.dumps(v))])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)

    n_fail = sum(1 for r in val_rows if not r[2])
    print(f"{exp_id}: {n_docs} documents ({len(failed_docs)} failed of {n_attempted}, "
          f"{len(recovered)} recovered on retry), corpus BLEU "
          f"{overall['corpus_bleu']}, chrF++ {overall['corpus_chrf++']}")
    print(f"Validation: {len(val_rows) - n_fail}/{len(val_rows)} checks passed")
    for r in val_rows:
        if not r[2]:
            print(f"  FAILED {r[0]}: {r[1]} {r[3]}")
    print(f"Wrote {args.out} and {args.run / 'summary.json'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
