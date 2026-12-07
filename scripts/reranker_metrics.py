# ruff: noqa: E501
"""Metrics for Experiment 3 (BGE Reranker v2 m3), compared with the LLM and LaBSE runs.

  uv run python scripts/reranker_metrics.py --reranker-run runs/bge-reranker-graft-si-ta \
      --llm-run runs/two-models-graft-si-ta --labse-run runs/labse-graft-si-ta \
      --out outputs/bge_reranker/bge_reranker_metrics_si_ta.xlsx

All methods make one decision per block boundary with the same inputs (the
discourse built so far vs the next block). Label: 1 = MERGE, 0 = SEPARATE.
The other runs' labels are rebuilt from their segments.json; a document is
compared only when both runs translated it and their blank-line blocks match.
--labse-run is optional.
"""
import argparse
import json
import statistics
from pathlib import Path

from openpyxl import Workbook
from sklearn.metrics import cohen_kappa_score


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def boundary_labels(segments: list[dict]) -> tuple[list[str], list[int]]:
    blocks: list[str] = []
    labels: list[int] = []
    for seg in sorted(segments, key=lambda s: s["order"]):
        ids = seg["block_ids"]
        if blocks:
            labels.append(0)
        labels.extend([1] * (len(ids) - 1))
        blocks.extend(ids)
    return blocks, labels


def doc_times(run: Path) -> dict[str, float]:
    times: dict[str, float] = {}
    log = run / "log.jsonl"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "translated" and "elapsed_s" in rec:
                times[rec["doc_id"]] = max(times.get(rec["doc_id"], 0.0), rec["elapsed_s"])
    return times


def describe(values: list[float]) -> tuple:
    if not values:
        return (None,) * 4
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return (statistics.mean(values), min(values), max(values), sd)


def other_labels(run: Path | None, doc_id: str, blocks: list[str]):
    if run is None:
        return None, "not given"
    path = run / "documents" / doc_id / "segments.json"
    if not path.exists():
        return None, "no result"
    other_blocks, labels = boundary_labels(load(path))
    if other_blocks != blocks:
        return None, "block mismatch"
    return labels, "compared"


def agreement(a: list[int], b: list[int]):
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a) * 100 if a else None


def kappa(a: list[int], b: list[int]):
    if not a:
        return None
    if len(set(a) | set(b)) < 2:
        return "undefined (only one class present)"
    return cohen_kappa_score(a, b)


def pct(part, whole):
    return part / whole * 100 if whole else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reranker-run", required=True, type=Path)
    ap.add_argument("--llm-run", required=True, type=Path)
    ap.add_argument("--labse-run", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    times = doc_times(args.reranker_run)
    scores, raws, decisions = [], [], []
    edge_scores, edge_decisions, adj_scores, adj_above = [], [], [], []
    cmp = {"llm": ([], []), "labse": ([], [])}
    n_segments, n_blocks, relation_secs, total_secs = [], [], [], []
    seg_trunc = edge_trunc = 0
    merge_thr = edge_thr = None
    doc_rows, boundary_rows, edge_rows, trunc_rows = [], [], [], []

    docs = sorted(p for p in (args.reranker_run / "documents").iterdir() if (p / "stats.json").exists())
    for d in docs:
        doc_id = d.name
        gs = load(d / "stats.json")["graph_stats"]
        segs = load(d / "segments.json")
        blocks, _ = boundary_labels(segs)
        bnds = gs.get("segmentation_boundaries") or []
        lab = [b["decision"] for b in bnds]
        scores += [b["score"] for b in bnds]
        raws += [b["raw_score"] for b in bnds]
        decisions += lab
        merge_thr = gs.get("segmentation_merge_threshold", merge_thr)
        edge_thr = gs.get("inferrer_threshold", edge_thr)

        for p in gs.get("inferrer_pairs") or []:
            if p["adjacent"]:
                adj_scores.append(p["score"])
                adj_above.append(p["above_threshold"])
            else:
                edge_scores.append(p["score"])
                edge_decisions.append(p["decision"])
            edge_rows.append([doc_id, p["src"], p["dst"],
                              "adjacent (record only)" if p["adjacent"] else "non-adjacent",
                              p["raw_score"], p["score"], p["above_threshold"], p["decision"],
                              p["truncated"]])

        seg_t = gs.get("segmentation_truncated_pairs") or []
        edge_t = gs.get("inferrer_truncated_pairs") or []
        seg_trunc += len(seg_t)
        edge_trunc += len(edge_t)
        for t in seg_t + edge_t:
            trunc_rows.append([doc_id, t["stage"], t["query"], t["passage"], t["query_tokens"],
                               t["passage_tokens"], t["query_kept"], t["passage_kept"], t["strategy"]])

        n_segments.append(len(segs))
        n_blocks.append(len(blocks))
        rel = (gs.get("segmentation_relation_seconds") or 0) + (gs.get("inferrer_relation_seconds") or 0)
        relation_secs.append(rel)
        if doc_id in times:
            total_secs.append(times[doc_id])

        other = {}
        for name, run in (("llm", args.llm_run), ("labse", args.labse_run)):
            labels, status = other_labels(run, doc_id, blocks)
            other[name] = (labels, status)
            if labels is not None:
                cmp[name][0].extend(lab)
                cmp[name][1].extend(labels)
        llm_l, labse_l = other["llm"][0], other["labse"][0]

        doc_rows.append([
            doc_id, len(blocks), len(segs), len(lab), sum(lab), len(lab) - sum(lab),
            round(statistics.mean([b["score"] for b in bnds]), 4) if bnds else None,
            round(agreement(lab, llm_l), 2) if lab and llm_l else None,
            round(agreement(lab, labse_l), 2) if lab and labse_l else None,
            len(seg_t) + len(edge_t), round(rel, 4), times.get(doc_id),
            other["llm"][1], other["labse"][1],
        ])
        for k, b in enumerate(bnds):
            boundary_rows.append([
                doc_id, k + 1, " + ".join(b["discourse_block_ids"]), b["block_b"],
                b["raw_score"], b["score"], b["decision"],
                llm_l[k] if llm_l else None, labse_l[k] if labse_l else None, b["truncated"],
            ])

    mean, lo, hi, sd = describe(scores)
    r_mean, r_lo, r_hi, r_sd = describe(raws)
    e_mean, e_lo, e_hi, e_sd = describe(edge_scores)
    n_pairs = len(decisions)
    labse_given = args.labse_run is not None

    wb = Workbook()
    ws = wb.active
    ws.title = "summary"
    ws.append(["metric", "value"])
    rows = [
        ("Documents", len(docs)),
        ("Merge threshold (initial choice, not tuned)", merge_thr),
        ("Edge threshold (initial choice, not tuned)", edge_thr),
        ("Block boundaries (merge/separate decisions)", n_pairs),
        ("Average normalised relevance score", mean),
        ("Minimum normalised relevance score", lo),
        ("Maximum normalised relevance score", hi),
        ("Std. deviation of normalised score (sample)", sd),
        ("Average raw logit", r_mean),
        ("Minimum raw logit", r_lo),
        ("Maximum raw logit", r_hi),
        ("Std. deviation of raw logit (sample)", r_sd),
        ("Merged block pairs (%)", pct(sum(decisions), n_pairs)),
        ("Separated block pairs (%)", pct(n_pairs - sum(decisions), n_pairs)),
        ("Average segments per document", statistics.mean(n_segments) if n_segments else None),
        ("Average blocks per segment (all blocks / all segments)",
         sum(n_blocks) / sum(n_segments) if n_segments else None),
        ("Block boundaries compared with LLM", len(cmp["llm"][0])),
        ("Agreement with LLM predictions (%)", agreement(*cmp["llm"])),
        ("Cohen's Kappa (reranker vs LLM)", kappa(*cmp["llm"])),
        ("Block boundaries compared with LaBSE", len(cmp["labse"][0]) if labse_given else "not given"),
        ("Agreement with LaBSE predictions (%)", agreement(*cmp["labse"]) if labse_given else "not given"),
        ("Cohen's Kappa (reranker vs LaBSE)", kappa(*cmp["labse"]) if labse_given else "not given"),
        ("Truncated pairs: segmentation", seg_trunc),
        ("Truncated pairs: edges (incl. adjacent)", edge_trunc),
        ("Average reranker relation time per document (s)",
         statistics.mean(relation_secs) if relation_secs else None),
        ("Average total time per document incl. translation (s)",
         statistics.mean(total_secs) if total_secs else None),
        ("Non-adjacent segment pairs (edge decisions)", len(edge_scores)),
        ("Edge pairs: average score", e_mean),
        ("Edge pairs: min score", e_lo),
        ("Edge pairs: max score", e_hi),
        ("Edge pairs: std. deviation (sample)", e_sd),
        ("Edge pairs connected (%)", pct(sum(edge_decisions), len(edge_decisions))),
        ("Adjacent pairs scored (record only; continuation edges are unconditional)", len(adj_scores)),
        ("Adjacent pairs: average score", statistics.mean(adj_scores) if adj_scores else None),
        ("Adjacent pairs at or above threshold (%)", pct(sum(adj_above), len(adj_above))),
    ]
    for name, value in rows:
        ws.append([name, round(value, 4) if isinstance(value, float) else value])

    ws = wb.create_sheet("per_document")
    ws.append(["doc_id", "blocks", "segments", "block_boundaries", "merged", "separated",
               "avg_score", "agreement_with_llm_%", "agreement_with_labse_%", "truncated_pairs",
               "reranker_relation_s", "total_s", "llm_comparison", "labse_comparison"])
    for r in doc_rows:
        ws.append(r)

    ws = wb.create_sheet("block_pairs")
    ws.append(["doc_id", "decision_no", "passage: discourse_so_far (blocks)", "query: next_block",
               "raw_logit", "score", "reranker_decision", "llm_decision", "labse_decision", "truncated"])
    for r in boundary_rows:
        ws.append(r)

    ws = wb.create_sheet("edge_pairs")
    ws.append(["doc_id", "src (passage)", "dst (query)", "kind", "raw_logit", "score",
               "above_threshold", "decision", "truncated"])
    for r in edge_rows:
        ws.append(r)

    ws = wb.create_sheet("truncated_pairs")
    ws.append(["doc_id", "stage", "query", "passage", "query_tokens", "passage_tokens",
               "query_kept", "passage_kept", "strategy"])
    for r in trunc_rows:
        ws.append(r)

    ws = wb.create_sheet("notes")
    for line in [
        "Model: BAAI/bge-reranker-v2-m3 (FlagEmbedding cross-encoder), pretrained, no fine-tuning.",
        "Score = sigmoid(raw logit), applied once. Scores are relevance scores, not calibrated probabilities.",
        "Thresholds (0.60) are initial experimental choices, not research-validated optimal values.",
        "Segmentation: query = next block, passage = discourse built so far (same procedure as LLM and LaBSE).",
        "Edges: continuation to predecessor always; non-adjacent Si->Sj with query = Sj, passage = Si.",
        "Token budget: max_seq_length 1024 incl. special tokens, split evenly between query and passage "
        "(unused share goes to the other text); a shortened text keeps its head and tail. "
        "Full original texts are used for translation.",
        "Agreement/Kappa are computed only on documents present in both runs with identical blank-line blocks.",
    ]:
        ws.append([line])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"Wrote {args.out} ({len(docs)} documents, {n_pairs} block boundaries, "
          f"{len(cmp['llm'][0])} compared with LLM, {len(cmp['labse'][0])} with LaBSE)")


if __name__ == "__main__":
    main()