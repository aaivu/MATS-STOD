# ruff: noqa: E501
"""Metrics for Experiment 5 (zero-shot NLI), compared with the LLM, LaBSE and reranker runs.

  uv run python scripts/nli_metrics.py --nli-run runs/nli-graft-si-ta \
      --llm-run runs/two-models-graft-si-ta --labse-run runs/labse-graft-si-ta \
      --reranker-run runs/bge-reranker-graft-si-ta --out outputs/nli/nli_metrics_si_ta.xlsx

One MERGE(1)/SEPARATE(0) decision per block boundary. NLI decides each boundary
statically (premise = Bi + B(i+1)); the LLM, LaBSE and reranker runs decided it
greedily (discourse so far vs next block). Both give one label per boundary, so
agreement and kappa are per boundary, but the procedures differ (stated in the
notes sheet). Other runs' labels are rebuilt from their segments.json; a document
is compared only when both runs have it with identical blank-line blocks.
--labse-run and --reranker-run are optional.
"""
import argparse
import json
import statistics
from pathlib import Path

from openpyxl import Workbook
from sklearn.metrics import cohen_kappa_score

LABELS = ("entailment", "neutral", "contradiction")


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


def mean_or_none(values: list[float]):
    return statistics.mean(values) if values else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli-run", required=True, type=Path)
    ap.add_argument("--llm-run", required=True, type=Path)
    ap.add_argument("--labse-run", type=Path, default=None)
    ap.add_argument("--reranker-run", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    others = {"LLM": args.llm_run, "LaBSE": args.labse_run, "Reranker": args.reranker_run}

    times = doc_times(args.nli_run)
    ent, neu, con, decisions = [], [], [], []
    edge_ent, edge_dec = [], []
    cmp = {name: ([], []) for name in others}
    n_segments, n_blocks, relation_secs, total_secs = [], [], [], []
    seg_trunc = edge_trunc = 0
    meta = {"merge_thr": None, "edge_thr": None, "merge_hyp": None, "edge_hyp": None, "labels": None}
    doc_rows, boundary_rows, edge_rows, trunc_rows = [], [], [], []

    docs = sorted(p for p in (args.nli_run / "documents").iterdir() if (p / "stats.json").exists())
    for d in docs:
        doc_id = d.name
        gs = load(d / "stats.json")["graph_stats"]
        segs = load(d / "segments.json")
        blocks, _ = boundary_labels(segs)
        bnds = gs.get("segmentation_boundaries") or []
        lab = [b["decision"] for b in bnds]
        decisions += lab
        doc_ent = [b["probs"]["entailment"] for b in bnds]
        ent += doc_ent
        neu += [b["probs"]["neutral"] for b in bnds]
        con += [b["probs"]["contradiction"] for b in bnds]
        meta["merge_thr"] = gs.get("segmentation_merge_threshold", meta["merge_thr"])
        meta["merge_hyp"] = gs.get("segmentation_hypothesis", meta["merge_hyp"])
        meta["labels"] = gs.get("segmentation_label_index", meta["labels"])
        meta["edge_thr"] = gs.get("inferrer_threshold", meta["edge_thr"])
        meta["edge_hyp"] = gs.get("inferrer_hypothesis", meta["edge_hyp"])

        for p in gs.get("inferrer_pairs") or []:
            edge_ent.append(p["score"])
            edge_dec.append(p["decision"])
            edge_rows.append([doc_id, p["src"], p["dst"],
                              *[p["logits"][k] for k in LABELS], *[p["probs"][k] for k in LABELS],
                              p["decision"], p["truncated"]])

        seg_t = gs.get("segmentation_truncated_pairs") or []
        edge_t = gs.get("inferrer_truncated_pairs") or []
        seg_trunc += len(seg_t)
        edge_trunc += len(edge_t)
        for t in seg_t + edge_t:
            trunc_rows.append([doc_id, t["stage"], t["earlier"], t["later"], t["hypothesis_tokens"],
                               t["earlier_tokens"], t["later_tokens"], t["earlier_kept"],
                               t["later_kept"], t["strategy"]])

        n_segments.append(len(segs))
        n_blocks.append(len(blocks))
        rel = (gs.get("segmentation_relation_seconds") or 0) + (gs.get("inferrer_relation_seconds") or 0)
        relation_secs.append(rel)
        if doc_id in times:
            total_secs.append(times[doc_id])

        labels_by, status_by = {}, {}
        for name, run in others.items():
            labels, status = other_labels(run, doc_id, blocks)
            labels_by[name], status_by[name] = labels, status
            if labels is not None:
                cmp[name][0].extend(lab)
                cmp[name][1].extend(labels)

        doc_rows.append([
            doc_id, len(blocks), len(segs), len(lab), sum(lab), len(lab) - sum(lab),
            round(statistics.mean(doc_ent), 4) if doc_ent else None,
            *[round(agreement(lab, labels_by[n]), 2) if lab and labels_by[n] else None for n in others],
            len(seg_t) + len(edge_t), round(rel, 4), times.get(doc_id),
            *[status_by[n] for n in others],
        ])
        for k, b in enumerate(bnds):
            boundary_rows.append([
                doc_id, k + 1, b["block_a"], b["block_b"],
                *[b["logits"][x] for x in LABELS], *[b["probs"][x] for x in LABELS],
                b["decision"], *[labels_by[n][k] if labels_by[n] else None for n in others],
                b["truncated"],
            ])

    mean, lo, hi, sd = describe(ent)
    e_mean, e_lo, e_hi, e_sd = describe(edge_ent)
    n_pairs = len(decisions)

    wb = Workbook()
    ws = wb.active
    ws.title = "summary"
    ws.append(["metric", "value"])
    rows = [
        ("Documents", len(docs)),
        ("Model", "joeddav/xlm-roberta-large-xnli (pretrained, no fine-tuning)"),
        ("Label indices read from checkpoint", json.dumps(meta["labels"])),
        ("Merge hypothesis", meta["merge_hyp"]),
        ("Edge hypothesis", meta["edge_hyp"]),
        ("Merge threshold (initial choice, not tuned)", meta["merge_thr"]),
        ("Edge threshold (initial choice, not tuned)", meta["edge_thr"]),
        ("Block boundaries (merge/separate decisions)", n_pairs),
        ("Average entailment score", mean),
        ("Minimum entailment score", lo),
        ("Maximum entailment score", hi),
        ("Std. deviation of entailment score (sample)", sd),
        ("Average neutral score", mean_or_none(neu)),
        ("Average contradiction score", mean_or_none(con)),
        ("Merged block pairs (%)", pct(sum(decisions), n_pairs)),
        ("Separated block pairs (%)", pct(n_pairs - sum(decisions), n_pairs)),
        ("Average segments per document", mean_or_none(n_segments)),
        ("Average blocks per segment (all blocks / all segments)",
         sum(n_blocks) / sum(n_segments) if n_segments else None),
    ]
    for name, run in others.items():
        given = run is not None
        rows += [
            (f"Block boundaries compared with {name}", len(cmp[name][0]) if given else "not given"),
            (f"Agreement with {name} predictions (%)", agreement(*cmp[name]) if given else "not given"),
            (f"Cohen's Kappa (NLI vs {name})", kappa(*cmp[name]) if given else "not given"),
        ]
    rows += [
        ("Truncated pairs: segmentation", seg_trunc),
        ("Truncated pairs: edges", edge_trunc),
        ("Average NLI relation time per document (s)", mean_or_none(relation_secs)),
        ("Average total time per document incl. translation (s)", mean_or_none(total_secs)),
        ("Non-adjacent segment pairs (edge decisions)", len(edge_ent)),
        ("Edge pairs: average entailment", e_mean),
        ("Edge pairs: min entailment", e_lo),
        ("Edge pairs: max entailment", e_hi),
        ("Edge pairs: std. deviation (sample)", e_sd),
        ("Edge pairs connected (%)", pct(sum(edge_dec), len(edge_dec))),
    ]
    for name, value in rows:
        ws.append([name, round(value, 4) if isinstance(value, float) else value])

    ws = wb.create_sheet("per_document")
    ws.append(["doc_id", "blocks", "segments", "block_boundaries", "merged", "separated",
               "avg_entailment", *[f"agreement_with_{n}_%" for n in others], "truncated_pairs",
               "nli_relation_s", "total_s", *[f"{n}_comparison" for n in others]])
    for r in doc_rows:
        ws.append(r)

    ws = wb.create_sheet("block_pairs")
    ws.append(["doc_id", "decision_no", "earlier_block", "later_block",
               *[f"logit_{x}" for x in LABELS], *[f"p_{x}" for x in LABELS],
               "nli_decision", *[f"{n}_decision" for n in others], "truncated"])
    for r in boundary_rows:
        ws.append(r)

    ws = wb.create_sheet("edge_pairs")
    ws.append(["doc_id", "earlier_segment", "later_segment",
               *[f"logit_{x}" for x in LABELS], *[f"p_{x}" for x in LABELS],
               "decision", "truncated"])
    for r in edge_rows:
        ws.append(r)

    ws = wb.create_sheet("truncated_pairs")
    ws.append(["doc_id", "stage", "earlier", "later", "hypothesis_tokens", "earlier_tokens",
               "later_tokens", "earlier_kept", "later_kept", "strategy"])
    for r in trunc_rows:
        ws.append(r)

    ws = wb.create_sheet("notes")
    for line in [
        "Score = softmax over all three NLI logits; relationship score = P(entailment). No sigmoid.",
        "Entailment scores are not calibrated probabilities of contextual dependency or translation usefulness.",
        "Thresholds (0.60) are initial experimental choices, not research-validated optimal values.",
        "Segmentation is static pairwise (premise = Bi + B(i+1)); merged segments are not re-scored.",
        "LLM, LaBSE and reranker decided boundaries greedily (discourse so far vs next block); "
        "agreement/kappa compare one decision per boundary despite the different procedures.",
        "A SEPARATE decision means insufficient entailment evidence at the threshold, not proof of unrelatedness.",
        "Edges: continuation to predecessor always; non-adjacent Si->Sj scored with the edge hypothesis.",
        "Token budget: 512 incl. special tokens; hypothesis and premise labels kept whole; "
        "remaining budget split between the two texts (head + tail kept). Translation uses full texts.",
    ]:
        ws.append([line])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"Wrote {args.out} ({len(docs)} documents, {n_pairs} block boundaries; compared: "
          + ", ".join(f"{n} {len(cmp[n][0])}" for n in others) + ")")


if __name__ == "__main__":
    main()