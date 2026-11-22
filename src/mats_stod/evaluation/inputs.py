"""Load evaluation inputs without constructing a translation client."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ..io.parallel import discover_translation_inputs, load_text_dir
from ..io.text import read_text
from .runner import EvaluationDocument


def directory_inputs(
    hyp: str, ref: str | None, src: str | None,
) -> tuple[list[EvaluationDocument], list[str]]:
    hyps = load_text_dir(hyp)
    refs = load_text_dir(ref) if ref else {}
    sources = load_text_dir(src) if src else {}
    if not hyps:
        raise ValueError("no hypothesis .txt files found")
    docs = [EvaluationDocument(key, text, refs.get(key), sources.get(key))
            for key, text in sorted(hyps.items())]
    notes = [f"Hypotheses: {hyp}; references: {ref or 'not supplied'}; "
             f"sources: {src or 'not supplied'}"]
    unmatched = sorted((set(refs) | set(sources)) - set(hyps))
    if unmatched:
        notes.append(f"Ignored files without hypotheses: {unmatched}")
    return docs, notes


def saved_run_inputs(
    run_path: Path, data: str | None, max_docs: int | None = None,
) -> tuple[list[EvaluationDocument], str, str, list[str]]:
    config_path = run_path / "config_used.yaml"
    if not config_path.is_file():
        raise ValueError(f"missing saved run configuration: {config_path}")
    original: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(original, dict) or not isinstance(original.get("langs"), dict):
        raise ValueError(f"saved configuration has no language direction: {config_path}")
    source, target = original["langs"].get("source"), original["langs"].get("target")
    if not isinstance(source, str) or not isinstance(target, str):
        raise ValueError(f"saved configuration has no language direction: {config_path}")
    paths = sorted((run_path / "documents").glob("*/translation.txt"))
    if not paths:
        raise ValueError(f"no saved translations in {run_path / 'documents'}")
    paths = paths[:max_docs] if max_docs is not None else paths
    doc_ids = [p.parent.name for p in paths]
    # New runs snapshot exactly what translation saw. Legacy runs use the corpus.
    use_corpus = data is not None or any(not (p.parent / "evaluation_input.json").exists()
                                         for p in paths)
    pairs = {}
    root = data or original.get("paths", {}).get("parallel", "data/parallel")
    if use_corpus:
        if not Path(root).is_dir():
            raise ValueError(f"source corpus not found: {root}; supply --data")
        discovery = discover_translation_inputs(root, source, target, doc_ids=doc_ids)
        pairs = {p.doc_id: p for p in discovery.pairs}
    docs = []
    for path in paths:
        key = path.parent.name
        snapshot = path.parent / "evaluation_input.json"
        if data is None and snapshot.is_file():
            payload = json.loads(snapshot.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("source"), str):
                raise ValueError(f"invalid source text snapshot: {snapshot}")
            if "reference" not in payload or not (
                payload["reference"] is None or isinstance(payload["reference"], str)
            ):
                raise ValueError(f"invalid reference text snapshot: {snapshot}")
            src, ref = payload["source"], payload["reference"]
        else:
            pair = pairs.get(key)
            if pair is None:
                raise ValueError(f"cannot find source for saved document {key!r} under {root}")
            src, ref = pair.source_text, pair.reference_text
        docs.append(EvaluationDocument(key, read_text(path), ref, src))
    notes = [f"Scoring saved translations from {run_path.resolve()}."]
    if use_corpus:
        notes.append(f"Source/reference texts loaded from {root}; hashes recorded in results.")
    else:
        notes.append("Source/reference texts loaded from the original run's input snapshots.")
    return docs, source, target, notes
