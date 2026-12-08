"""Zero-shot NLI relationship identification (Experiment 5), one fixed configuration.

Model: joeddav/xlm-roberta-large-xnli via AutoTokenizer and
AutoModelForSequenceClassification; pretrained weights, evaluation mode. Each
decision is one premise-hypothesis pair:

  premise    = "Earlier block:\\n<Bi>\\n\\nLater block:\\n<Bi+1>" (original Sinhala/Tamil
               text after NFC + whitespace normalisation; never translated)
  hypothesis = one fixed English sentence for merging, another for edges

The three logits are softmaxed together; label indices come from the checkpoint's
id2label (never assumed). Relationship score = P(entailment | premise, hypothesis).
All three logits and probabilities are saved. No sigmoid, no binary softmax, no
zero-shot pipeline. Scores are not calibrated probabilities of contextual
dependency; 0.60 is an initial experimental threshold, not a tuned one.

1. Segmentation (static pairwise): every consecutive pair Bi, B(i+1) is scored
   once; >= threshold -> MERGE (1), else SEPARATE (0). Runs of merged pairs form
   the segments. A merged segment is never re-scored against the next block.
2. Edges: each segment links to its predecessor (continuation, as in the other
   experiments); every non-adjacent pair Si -> Sj (i < j-1) is scored with the
   edge hypothesis (premise = "Earlier segment: Si / Later segment: Sj");
   >= edge threshold -> dependency edge, weight = entailment score.

Token budget: a pair may use max_seq_length tokens including special tokens.
The hypothesis and the premise labels are never shortened. The rest of the
budget is split evenly between the earlier and the later text; a text that needs
less than its half keeps all of it and the other text gets the rest. A shortened
text keeps its head and tail and at least one token, so neither text is removed.
Every shortened pair is recorded. Translation always uses the full original texts.
"""

from __future__ import annotations

import hashlib
import random
import sys
import time

import numpy as np

from ..config import RelationSettings, Settings
from ..graph.edge_inference import EdgeInferenceResult, EdgeInferrer
from ..parsing.plaintext import PlainTextParser
from ..schemas import Document, Edge, Segment
from ..segmentation.base import SegmentationResult, Segmenter, make_segment, segment_length_stats
from .labse import preprocess  # NFC + whitespace only; no LaBSE model is loaded

LABELS = ("entailment", "neutral", "contradiction")
BLOCK_LABELS = ("Earlier block:", "Later block:")
SEGMENT_LABELS = ("Earlier segment:", "Later segment:")
TRUNCATION_STRATEGY = "full_hypothesis_balanced_premise_head_tail"


def build_premise(labels: tuple[str, str], earlier: str, later: str) -> str:
    return f"{labels[0]}\n{earlier}\n\n{labels[1]}\n{later}"


class NliScorer:
    """Loads the NLI model once; caches one result per (labels, earlier, later, hypothesis)."""

    def __init__(self, rs: RelationSettings) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "transformers/torch are not installed. Run: uv sync --extra nli"
            ) from exc
        random.seed(rs.seed)
        np.random.seed(rs.seed)
        torch.manual_seed(rs.seed)
        self.torch = torch
        self.rs = rs
        self.device = rs.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.fp16 = rs.use_fp16 and self.device.startswith("cuda")
        self.tokenizer = AutoTokenizer.from_pretrained(rs.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(rs.model_name)
        if self.fp16:
            model = model.half()
        self.model = model.to(self.device).eval()
        id2label = {int(i): str(name).lower() for i, name in model.config.id2label.items()}
        label2id = {name: i for i, name in id2label.items()}
        if len(id2label) != 3 or any(name not in label2id for name in LABELS):
            raise RuntimeError(f"{rs.model_name} labels are {id2label}; expected {LABELS}")
        self.label_index = {name: label2id[name] for name in LABELS}
        self.n_special = self.tokenizer.num_special_tokens_to_add(pair=True)
        self._cache: dict[str, dict] = {}
        print(f"NLI loaded: {rs.model_name} on {self.device} (fp16={self.fp16}, "
              f"max_seq_length={rs.max_seq_length}, labels={self.label_index})",
              file=sys.stderr)

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]

    def _length(self, premise: str, hypothesis: str) -> int:
        return len(self._ids(premise)) + len(self._ids(hypothesis)) + self.n_special

    def _head_tail(self, ids: list[int], keep: int) -> str:
        keep = max(keep, 1)  # never remove a text completely
        tail = keep // 2
        kept = ids[: keep - tail] + (ids[len(ids) - tail:] if tail else [])
        return self.tokenizer.decode(
            kept, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()

    def fit(self, labels: tuple[str, str], earlier: str, later: str,
            hypothesis: str) -> tuple[str, dict | None]:
        """Build the premise; shorten only the two texts if the pair is too long."""
        limit = self.rs.max_seq_length
        premise = build_premise(labels, earlier, later)
        if self._length(premise, hypothesis) <= limit:
            return premise, None
        e_ids, l_ids = self._ids(earlier), self._ids(later)
        budget = limit - self._length(build_premise(labels, "", ""), hypothesis)
        if budget < 2:
            raise RuntimeError("the hypothesis and premise labels leave no room for the texts")
        half = budget // 2
        if len(e_ids) <= half:
            e_keep = len(e_ids)
        elif len(l_ids) <= budget - half:
            e_keep = budget - len(l_ids)
        else:
            e_keep = half
        l_keep = budget - e_keep
        for _ in range(50):
            e_text = earlier if e_keep >= len(e_ids) else self._head_tail(e_ids, e_keep)
            l_text = later if l_keep >= len(l_ids) else self._head_tail(l_ids, l_keep)
            premise = build_premise(labels, e_text, l_text)
            over = self._length(premise, hypothesis) - limit
            if over <= 0:
                break
            # Decoding and re-tokenising can add a token or two: take them off a shortened side.
            e_cut, l_cut = e_keep < len(e_ids), l_keep < len(l_ids)
            if e_cut and (not l_cut or e_keep >= l_keep):
                e_keep = max(1, e_keep - over)
            else:
                l_keep = max(1, l_keep - over)
        else:
            raise RuntimeError("could not fit a premise-hypothesis pair into the token budget")
        return premise, {
            "strategy": TRUNCATION_STRATEGY,
            "max_seq_length": limit,
            "special_tokens": self.n_special,
            "hypothesis_tokens": len(self._ids(hypothesis)),
            "earlier_tokens": len(e_ids),
            "later_tokens": len(l_ids),
            "earlier_kept": len(self._ids(e_text)),
            "later_kept": len(self._ids(l_text)),
        }

    def score(self, items: list[tuple[tuple[str, str], str, str, str]]) -> list[dict]:
        """items: (premise labels, earlier text, later text, hypothesis)."""
        keys: list[str] = []
        todo: dict[str, tuple[str, str, dict | None]] = {}
        for labels, earlier, later, hypothesis in items:
            ear, lat = preprocess(earlier), preprocess(later)
            key = hashlib.sha256("\x00".join((*labels, ear, lat, hypothesis)).encode()).hexdigest()
            keys.append(key)
            if key not in self._cache and key not in todo:
                premise, info = self.fit(labels, ear, lat, hypothesis)
                todo[key] = (premise, hypothesis, info)

        entries = list(todo.items())
        for start in range(0, len(entries), self.rs.batch_size):
            chunk = entries[start : start + self.rs.batch_size]
            enc = self.tokenizer(
                [premise for _, (premise, _, _) in chunk],
                [hyp for _, (_, hyp, _) in chunk],
                padding=True, truncation=False, return_tensors="pt",
            )
            if enc["input_ids"].shape[1] > self.rs.max_seq_length:
                raise RuntimeError("a premise-hypothesis pair exceeds max_seq_length")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self.torch.inference_mode():
                logits = self.model(**enc).logits.float()
            probs = self.torch.softmax(logits, dim=-1).cpu().tolist()
            for (key, (_, _, info)), lg, pr in zip(chunk, logits.cpu().tolist(), probs,
                                                   strict=True):
                self._cache[key] = {
                    "logits": {name: lg[i] for name, i in self.label_index.items()},
                    "probs": {name: pr[i] for name, i in self.label_index.items()},
                    "score": pr[self.label_index["entailment"]],
                    "truncation": info,
                }
        return [self._cache[k] for k in keys]


_SCORERS: dict[tuple, NliScorer] = {}


def get_scorer(settings: Settings) -> NliScorer:
    rs = settings.relation
    key = (rs.model_name, rs.device, rs.max_seq_length, rs.batch_size, rs.use_fp16, rs.seed)
    if key not in _SCORERS:
        _SCORERS[key] = NliScorer(rs)
    return _SCORERS[key]


def _edge_threshold(rs: RelationSettings) -> float:
    return rs.edge_threshold if rs.edge_threshold is not None else rs.threshold


class NliSegmenter(Segmenter):
    """Static pairwise merging: score each consecutive block pair once with the
    merge hypothesis; entailment >= threshold merges the pair."""

    name = "nli"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rs = settings.relation

    def segment(self, document: Document) -> SegmentationResult:
        t0 = time.perf_counter()
        if not document.blocks:
            document = PlainTextParser().parse(
                document.raw_text, document.doc_id, document.source_lang)
        blocks = list(document.blocks)
        base = {"segmenter": self.name, "input_unit": "blank_line",
                "n_input_units": len(blocks), "llm_calls": 0}
        if not blocks:
            return SegmentationResult(segments=[], stats=base)

        scorer = get_scorer(self.settings)
        raw = document.raw_text
        texts = [raw[b.char_start : b.char_end] for b in blocks]
        hyp = self.rs.nli_merge_hypothesis
        results = scorer.score(
            [(BLOCK_LABELS, texts[k - 1], texts[k], hyp) for k in range(1, len(blocks))])

        boundaries: list[dict] = []
        truncated: list[dict] = []
        groups: list[list[int]] = [[0]]
        for k, res in enumerate(results, start=1):
            merge = int(res["score"] >= self.rs.threshold)
            a, b = blocks[k - 1].block_id, blocks[k].block_id
            if res["truncation"]:
                truncated.append({"stage": "segmentation", "earlier": a, "later": b,
                                  **res["truncation"]})
            boundaries.append({
                "discourse_block_ids": [a],
                "block_a": a,
                "block_b": b,
                "logits": res["logits"],
                "probs": res["probs"],
                "score": res["score"],
                "decision": merge,
                "truncated": res["truncation"] is not None,
            })
            if merge:
                groups[-1].append(k)
            else:
                groups.append([k])

        segments = [
            make_segment(
                document, order,
                blocks[g[0]].char_start, blocks[g[-1]].char_end,
                [blocks[i].block_id for i in g],
                seg_type=blocks[g[0]].type,
                metadata={"segmenter": self.name, "n_sections": len(g)},
            )
            for order, g in enumerate(groups)
        ]
        stats = segment_length_stats(segments)
        stats.update({
            **base,
            "model": self.rs.model_name,
            "merge_threshold": self.rs.threshold,
            "comparison": "static_pairwise: premise = B(i) + B(i+1), fixed hypothesis",
            "hypothesis": hyp,
            "label_index": scorer.label_index,
            "boundaries": boundaries,
            "truncated_pairs": truncated,
            "n_truncated_pairs": len(truncated),
            "relation_seconds": round(time.perf_counter() - t0, 4),
        })
        return SegmentationResult(segments=segments, stats=stats)


class NliEdgeInferrer(EdgeInferrer):
    """Continuation edge to the predecessor, plus an edge Si -> Sj for every
    non-adjacent pair whose entailment score (edge hypothesis) >= threshold."""

    name = "nli"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.rs = settings.relation

    def infer(self, segments: list[Segment]) -> EdgeInferenceResult:
        t0 = time.perf_counter()
        threshold = _edge_threshold(self.rs)
        hyp = self.rs.nli_edge_hypothesis
        ordered = sorted(segments, key=lambda s: s.order)
        n = len(ordered)
        edges = [
            Edge(src=ordered[i].seg_id, dst=ordered[i + 1].seg_id,
                 type="continuation", origin="structural", evidence=None)
            for i in range(n - 1)
        ]
        jobs = [(i, j) for j in range(n) for i in range(j - 1)]
        results = (get_scorer(self.settings).score(
            [(SEGMENT_LABELS, ordered[i].text, ordered[j].text, hyp) for i, j in jobs])
            if jobs else [])

        pairs: list[dict] = []
        truncated: list[dict] = []
        for (i, j), res in zip(jobs, results, strict=True):
            src, dst = ordered[i].seg_id, ordered[j].seg_id
            connected = int(res["score"] >= threshold)
            pairs.append({"src": src, "dst": dst, "logits": res["logits"],
                          "probs": res["probs"], "score": res["score"],
                          "decision": connected, "truncated": res["truncation"] is not None})
            if res["truncation"]:
                truncated.append({"stage": "edge", "earlier": src, "later": dst,
                                  **res["truncation"]})
            if connected:
                edges.append(Edge(src=src, dst=dst, type="graft_dependency", origin="nli",
                                  evidence=None, confidence=round(res["score"], 6)))

        if ordered:
            print(f"Edge plan [{ordered[0].doc_id}]: {n} segments, {len(pairs)} NLI decisions.",
                  file=sys.stderr)
        yes = sum(p["decision"] for p in pairs)
        return EdgeInferenceResult(edges=edges, stats={
            "inferrer": self.name,
            "llm_calls": 0,
            "n_planned_calls": 0,
            "n_pairs": len(pairs),
            "decisions_yes": yes,
            "yes_rate": round(yes / len(pairs), 4) if pairs else 0.0,
            "n_predecessor_edges": max(n - 1, 0),
            "threshold": threshold,
            "hypothesis": hyp,
            "pairs": pairs,
            "truncated_pairs": truncated,
            "n_truncated_pairs": len(truncated),
            "relation_seconds": round(time.perf_counter() - t0, 4),
        })