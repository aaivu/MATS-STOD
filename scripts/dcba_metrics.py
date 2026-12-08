# ruff: noqa: E501
"""Metrics for Experiment E4: LaBSE + Document-Level Contextualized Block Attention (DCBA).

  uv run python scripts/dcba_metrics.py --dcba-run runs/labse-dcba-graft-si-ta \
      --llm-run runs/two-models-graft-si-ta --labse-run runs/labse-graft-si-ta \
      --out outputs/labse_dcba/labse_dcba_metrics_si_ta.xlsx

Stage 1 is static pairwise on R_block. Within the same run the original LaBSE
cosine M_block[i, i+1] with the same threshold gives the static original decision,
so the effect of contextualisation is measured on identical blocks and embeddings.
The LLM and LaBSE runs decided boundaries greedily (discourse so far vs next block);
agreement/kappa with them compare one label per boundary despite the different
procedure. A document is compared only when both runs have it with identical
blank-line blocks. --labse-run is optional.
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


def mean_or_none(values):
    return statistics.mean(values) if values else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dcba-run", required=True, type=Path)
    ap.add_argument("--llm-run", required=True, type=Path)
    ap.add_argument("--labse-run", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    others = {"LLM": args.llm_run, "LaBSE run": args.labse_run}

    times = doc_times(args.dcba_run)
    enh, orig, change, dec, orig_dec = [], [], [], [], []
    e_enh, e_orig, e_change, e_dec, e_orig_dec = [], [], [], [], []
    adj_enh = []
    max_att = []
    cmp = {n: ([], []) for n in others}
    n_segments, n_blocks, relation_secs, total_secs = [], [], [], []
    params = {"T": None, "alpha": None, "merge_thr": None, "edge_thr": None}
    doc_rows, boundary_rows, edge_rows = [], [], []

    docs = sorted(p for p in (args.dcba_run / "documents").iterdir() if (p / "stats.json").exists())
    for d in docs:
        doc_id = d.name
        gs = load(d / "stats.json")["graph_stats"]
        segs = load(d / "segments.json")
        blocks, _ = boundary_labels(segs)
        bnds = gs.get("segmentation_boundaries") or []
        lab = [b["decision"] for b in bnds]
        olab = [b["original_decision"] for b in bnds]
        enh += [b["enhanced"] for b in bnds]
        orig += [b["original"] for b in bnds]
        change += [b["score_change"] for b in bnds]
        dec += lab
        orig_dec += olab
        block_dcba = gs.get("segmentation_dcba") or {}
        att = block_dcba.get("A") or []
        if len(att) > 1:
            max_att += [max(v for v in row if v is not None) for row in att]
        params["T"] = block_dcba.get("temperature", params["T"])
        params["alpha"] = block_dcba.get("alpha", params["alpha"])
        params["merge_thr"] = gs.get("segmentation_merge_threshold", params["merge_thr"])
        params["edge_thr"] = gs.get("inferrer_threshold", params["edge_thr"])

        for p in gs.get("inferrer_pairs") or []:
            if p["adjacent"]:
                adj_enh.append(p["enhanced"])
            else:
                e_enh.append(p["enhanced"])
                e_orig.append(p["original"])
                e_change.append(p["score_change"])
                e_dec.append(p["decision"])
                e_orig_dec.append(p["original_above_threshold"])
            edge_rows.append([doc_id, p["src"], p["dst"],
                              "adjacent (continuation; record only)" if p["adjacent"] else "non-adjacent",
                              p["original"], p["enhanced"], p["score_change"],
                              p["original_above_threshold"], p["decision"]])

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
            doc_id, len(blocks), len(segs), len(lab), sum(lab), sum(olab),
            sum(a != b for a, b in zip(lab, olab, strict=True)),
            round(statistics.mean([b["original"] for b in bnds]), 4) if bnds else None,
            round(statistics.mean([b["enhanced"] for b in bnds]), 4) if bnds else None,
            *[round(agreement(lab, labels_by[n]), 2) if lab and labels_by[n] else None for n in others],
            round(rel, 4), times.get(doc_id), *[status_by[n] for n in others],
        ])
        for k, b in enumerate(bnds):
            boundary_rows.append([
                doc_id, k + 1, b["block_a"], b["block_b"], b["original"], b["enhanced"],
                b["score_change"], b["original_decision"], b["decision"], b["decision_changed"],
                *[labels_by[n][k] if labels_by[n] else None for n in others],
            ])

    n_pairs = len(dec)
    o_mean, o_lo, o_hi, o_sd = describe(orig)
    h_mean, h_lo, h_hi, h_sd = describe(enh)
    c_mean, c_lo, c_hi, c_sd = describe(change)
    eo_mean, _, _, _ = describe(e_orig)
    eh_mean, eh_lo, eh_hi, eh_sd = describe(e_enh)
    flipped_merge = sum(1 for a, b in zip(dec, orig_dec, strict=True) if a == 1 and b == 0)
    flipped_sep = sum(1 for a, b in zip(dec, orig_dec, strict=True) if a == 0 and b == 1)

    wb = Workbook()
    ws = wb.active
    ws.title = "summary"
    ws.append(["metric", "value"])
    rows = [
        ("Documents", len(docs)),
        ("Temperature T (proposed choice, not tuned)", params["T"]),
        ("Contextual contribution alpha (proposed choice, not tuned)", params["alpha"]),
        ("Merge threshold (proposed choice, not tuned)", params["merge_thr"]),
        ("Edge threshold (proposed choice, not tuned)", params["edge_thr"]),
        ("Block boundaries (consecutive pairs)", n_pairs),
        ("Original LaBSE cosine: average", o_mean),
        ("Original LaBSE cosine: min", o_lo),
        ("Original LaBSE cosine: max", o_hi),
        ("Original LaBSE cosine: std (sample)", o_sd),
        ("Enhanced (DCBA) cosine: average", h_mean),
        ("Enhanced (DCBA) cosine: min", h_lo),
        ("Enhanced (DCBA) cosine: max", h_hi),
        ("Enhanced (DCBA) cosine: std (sample)", h_sd),
        ("Score change (enhanced - original): average", c_mean),
        ("Score change: min", c_lo),
        ("Score change: max", c_hi),
        ("Score change: std (sample)", c_sd),
        ("Merged block pairs - DCBA (%)", pct(sum(dec), n_pairs)),
        ("Separated block pairs - DCBA (%)", pct(n_pairs - sum(dec), n_pairs)),
        ("Merged block pairs - original LaBSE, static, same threshold (%)", pct(sum(orig_dec), n_pairs)),
        ("Decisions changed by contextualisation", flipped_merge + flipped_sep),
        ("Decisions changed (%)", pct(flipped_merge + flipped_sep, n_pairs)),
        ("  changed SEPARATE -> MERGE", flipped_merge),
        ("  changed MERGE -> SEPARATE", flipped_sep),
        ("Agreement DCBA vs original LaBSE static (%)", agreement(dec, orig_dec)),
        ("Cohen's Kappa (DCBA vs original LaBSE static)", kappa(dec, orig_dec)),
        ("Average segments per document", mean_or_none(n_segments)),
        ("Average blocks per segment (all blocks / all segments)",
         sum(n_blocks) / sum(n_segments) if n_segments else None),
        ("Average maximum attention weight per block", mean_or_none(max_att)),
    ]
    for name, run in others.items():
        given = run is not None
        rows += [
            (f"Block boundaries compared with {name}", len(cmp[name][0]) if given else "not given"),
            (f"Agreement with {name} predictions (%)", agreement(*cmp[name]) if given else "not given"),
            (f"Cohen's Kappa (DCBA vs {name})", kappa(*cmp[name]) if given else "not given"),
        ]
    rows += [
        ("Average DCBA relation time per document (s)", mean_or_none(relation_secs)),
        ("Average total time per document incl. translation (s)", mean_or_none(total_secs)),
        ("Non-adjacent segment pairs (edge decisions)", len(e_enh)),
        ("Edge pairs: average original cosine", eo_mean),
        ("Edge pairs: average enhanced cosine", eh_mean),
        ("Edge pairs: min enhanced", eh_lo),
        ("Edge pairs: max enhanced", eh_hi),
        ("Edge pairs: std enhanced (sample)", eh_sd),
        ("Edge pairs: average score change", mean_or_none(e_change)),
        ("Edge pairs connected - DCBA (%)", pct(sum(e_dec), len(e_dec))),
        ("Edge pairs connected - original LaBSE, same threshold (%)", pct(sum(e_orig_dec), len(e_orig_dec))),
        ("Adjacent segment pairs (continuation; record only)", len(adj_enh)),
        ("Adjacent pairs: average enhanced cosine", mean_or_none(adj_enh)),
    ]
    for name, value in rows:
        ws.append([name, round(value, 4) if isinstance(value, float) else value])

    ws = wb.create_sheet("per_document")
    ws.append(["doc_id", "blocks", "segments", "block_boundaries", "merged_dcba", "merged_original",
               "decisions_changed", "avg_original_cosine", "avg_enhanced_cosine",
               *[f"agreement_with_{n}_%" for n in others], "dcba_relation_s", "total_s",
               *[f"{n}_comparison" for n in others]])
    for r in doc_rows:
        ws.append(r)

    ws = wb.create_sheet("block_pairs")
    ws.append(["doc_id", "decision_no", "block_i", "block_i+1", "original_cosine", "enhanced_cosine",
               "score_change", "original_decision", "dcba_decision", "decision_changed",
               *[f"{n}_decision" for n in others]])
    for r in boundary_rows:
        ws.append(r)

    ws = wb.create_sheet("edge_pairs")
    ws.append(["doc_id", "src (earlier)", "dst (later)", "kind", "original_cosine", "enhanced_cosine",
               "score_change", "original_above_threshold", "decision"])
    for r in edge_rows:
        ws.append(r)

    ws = wb.create_sheet("notes")
    for line in [
        "DCBA: E = L2Norm(LaBSE(B)); M = E E^T; L = M/T with diagonal -inf; A = RowSoftmax(L); C = A E; "
        "H = L2Norm((1-alpha) E + alpha C); R = H H^T. Training-free, Q = K = V = E, one layer.",
        "Embeddings use the exact LaBSE experiment procedure (model, preprocessing, chunking, normalisation).",
        "Stage 1 is static pairwise on R_block; the LaBSE run was greedy (discourse so far vs next block).",
        "R is symmetric; DAG edge direction comes from document order, not from the attention mechanism.",
        "Si -> Si+1 continuation edges are unconditional; adjacent scores are recorded only.",
        "T, alpha and thresholds are proposed experimental choices, not research-validated optimal values.",
        "Attention weights and cosine scores are not calibrated probabilities of contextual relationships.",
        "Matrices M, L (null = masked -inf), A and R per document are in stats.json (segmentation_dcba, inferrer_dcba).",
    ]:
        ws.append([line])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"Wrote {args.out} ({len(docs)} documents, {n_pairs} block boundaries; compared: "
          + ", ".join(f"{n} {len(cmp[n][0])}" for n in others) + ")")


if __name__ == "__main__":
    main()