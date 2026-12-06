"""Metrics for the LaBSE relationship experiment, compared with the LLM run.

  uv run python scripts/labse_metrics.py --labse-run runs/labse-graft-si-ta \
      --llm-run runs/two-models-graft-si-ta --out outputs/labse/labse_metrics_si_ta.xlsx

Both methods make one decision per block boundary with the same inputs (the
discourse built so far vs the next block). Label: 1 = MERGE, 0 = SEPARATE.
LLM labels are read from the LLM run's segments.json, so both runs are compared
on exactly the same blank-line blocks.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labse-run", required=True, type=Path)
    ap.add_argument("--llm-run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    times = doc_times(args.labse_run)
    sims, decisions, edge_sims = [], [], []
    labse_cmp, llm_cmp = [], []
    n_segments, n_blocks, relation_secs, total_secs = [], [], [], []
    doc_rows, boundary_rows = [], []

    docs = sorted(p for p in (args.labse_run / "documents").iterdir() if (p / "stats.json").exists())
    for d in docs:
        doc_id = d.name
        gs = load(d / "stats.json")["graph_stats"]
        segs = load(d / "segments.json")
        blocks, _ = boundary_labels(segs)
        bnds = gs.get("segmentation_boundaries") or []
        lab = [b["decision"] for b in bnds]
        sims += [b["cosine"] for b in bnds]
        decisions += lab
        edge_sims += [p["cosine"] for p in gs.get("inferrer_pairs") or []]
        n_segments.append(len(segs))
        n_blocks.append(len(blocks))
        rel = (gs.get("segmentation_relation_seconds") or 0) + (gs.get("inferrer_relation_seconds") or 0)
        relation_secs.append(rel)
        if doc_id in times:
            total_secs.append(times[doc_id])

        llm_lab = None
        llm_path = args.llm_run / "documents" / doc_id / "segments.json"
        if not llm_path.exists():
            status = "no LLM result"
        else:
            llm_blocks, llm_lab = boundary_labels(load(llm_path))
            if llm_blocks != blocks:
                status, llm_lab = "block mismatch", None
            else:
                status = "compared"
                labse_cmp += lab
                llm_cmp += llm_lab
        agree = (sum(a == b for a, b in zip(lab, llm_lab)) / len(lab) * 100) if llm_lab and lab else None
        doc_rows.append([doc_id, len(blocks), len(segs), len(lab), sum(lab), len(lab) - sum(lab),
                         round(statistics.mean([b["cosine"] for b in bnds]), 4) if bnds else None,
                         round(agree, 2) if agree is not None else None,
                         round(rel, 4), times.get(doc_id), status])
        for k, b in enumerate(bnds):
            boundary_rows.append([doc_id, k + 1, " + ".join(b.get("discourse_block_ids", [b["block_a"]])),
                                  b["block_b"], b["cosine"], b["decision"],
                                  llm_lab[k] if llm_lab else None])

    mean, lo, hi, sd = describe(sims)
    e_mean, e_lo, e_hi, e_sd = describe(edge_sims)
    n_pairs = len(decisions)
    agreement = (sum(a == b for a, b in zip(labse_cmp, llm_cmp)) / len(labse_cmp) * 100) if labse_cmp else None
    if labse_cmp and len(set(labse_cmp) | set(llm_cmp)) > 1:
        kappa = cohen_kappa_score(labse_cmp, llm_cmp)
    else:
        kappa = "undefined (only one class present)"

    wb = Workbook()
    ws = wb.active
    ws.title = "summary"
    ws.append(["metric", "value"])
    for row in [
        ("Documents", len(docs)),
        ("Block boundaries (merge/separate decisions)", n_pairs),
        ("Average cosine similarity", mean),
        ("Minimum cosine similarity", lo),
        ("Maximum cosine similarity", hi),
        ("Std. deviation of cosine similarity (sample)", sd),
        ("Merged block pairs (%)", sum(decisions) / n_pairs * 100 if n_pairs else None),
        ("Separated block pairs (%)", (n_pairs - sum(decisions)) / n_pairs * 100 if n_pairs else None),
        ("Average segments per document", statistics.mean(n_segments) if n_segments else None),
        ("Average blocks per segment (all blocks / all segments)",
         sum(n_blocks) / sum(n_segments) if n_segments else None),
        ("Block boundaries compared with LLM", len(labse_cmp)),
        ("Agreement with LLM predictions (%)", agreement),
        ("Cohen's Kappa (LaBSE vs LLM)", kappa),
        ("Average LaBSE relation time per document (s)",
         statistics.mean(relation_secs) if relation_secs else None),
        ("Average total time per document incl. translation (s)",
         statistics.mean(total_secs) if total_secs else None),
        ("Non-adjacent segment pairs (edges)", len(edge_sims)),
        ("Edge pairs: average cosine", e_mean),
        ("Edge pairs: min cosine", e_lo),
        ("Edge pairs: max cosine", e_hi),
        ("Edge pairs: std. deviation (sample)", e_sd),
        ("Edge pairs connected (%)",
         sum(1 for s in edge_sims if s >= 0.60) / len(edge_sims) * 100 if edge_sims else None),
    ]:
        ws.append([row[0], round(row[1], 4) if isinstance(row[1], float) else row[1]])

    ws = wb.create_sheet("per_document")
    ws.append(["doc_id", "blocks", "segments", "block_boundaries", "merged", "separated",
               "avg_cosine", "agreement_with_llm_%", "labse_relation_s", "total_s", "llm_comparison"])
    for r in doc_rows:
        ws.append(r)

    ws = wb.create_sheet("block_pairs")
    ws.append(["doc_id", "decision_no", "discourse_so_far (blocks)", "next_block", "cosine",
               "labse_decision", "llm_decision"])
    for r in boundary_rows:
        ws.append(r)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"Wrote {args.out} ({len(docs)} documents, {n_pairs} block boundaries, "
          f"{len(labse_cmp)} compared with LLM)")


if __name__ == "__main__":
    main()