"""Run the fine-tuned XLM-R NER model on sample text files and write a readable report.

For every non-empty line it writes two views:
  1. tokens:   each word-piece the tokenizer produced, its predicted BIO tag and its probability
  2. entities: the spans that the BIO tags form, as the NER code in src/mats_stod/ner would keep them

Usage (from the project folder):
  .venv\\Scripts\\python.exe scripts\\ner_inspect.py --model C:\\Users\\PC\\Desktop\\FYP\\xlm-roberta
  .venv\\Scripts\\python.exe scripts\\ner_inspect.py --model ... --input data\\samples --out ner_output\\ner_samples.txt

The model folder can also come from the MATS_STOD_NER_MODEL environment variable.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

MAX_LEN = 512  # XLM-R's context limit, including the <s> and </s> special tokens.


def word_start(line: str, start: int) -> int | None:
    """Return the character index where a word begins, or None if this token continues a word."""
    pos = start
    while pos < len(line) and line[pos].isspace():
        pos += 1
    if pos >= len(line):
        return None
    if pos == 0 or line[pos - 1].isspace():
        return pos
    return None


def group_entities(line: str, tokens: list[dict]) -> list[dict]:
    """Join word-level BIO tags into spans, the same way a 'first sub-token' pipeline does.

    Only the first sub-token of a word decides the tag. The remaining pieces of that word
    extend the open entity, so the span reaches the end of its last word.
    """
    entities: list[dict] = []
    current: dict | None = None
    for tok in tokens:
        if not tok["word"]:  # continuation piece of the previous word
            if current is not None:
                current["end"] = tok["end"]
            continue
        tag = tok["tag"]
        if tag == "O":
            current = None
            continue
        prefix, _, kind = tag.partition("-")
        if prefix == "B" or current is None or current["type"] != kind:
            current = {"type": kind, "start": tok["start"], "end": tok["end"],
                       "scores": [tok["prob"]]}
            entities.append(current)
        else:  # I- tag continuing the current entity
            current["end"] = tok["end"]
            current["scores"].append(tok["prob"])
    for ent in entities:
        ent["text"] = line[ent["start"]:ent["end"]]
        ent["score"] = sum(ent["scores"]) / len(ent["scores"])
    return entities


def tag_line(line: str, tok, model, id2label) -> tuple[list[dict], list[dict], bool]:
    full = tok(line)
    truncated = len(full["input_ids"]) > MAX_LEN
    enc = tok(line, return_offsets_mapping=True, truncation=True, max_length=MAX_LEN,
              return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        logits = model(**enc).logits[0]
    probs = logits.softmax(dim=-1)
    best = probs.argmax(dim=-1).tolist()
    best_prob = probs.max(dim=-1).values.tolist()

    tokens: list[dict] = []
    for i, (s, e) in enumerate(offsets):
        if s == e:  # special tokens <s> and </s> have empty offsets
            continue
        ws = word_start(line, s)
        tokens.append({"piece": line[s:e], "tag": id2label[best[i]], "prob": best_prob[i],
                       "start": s if ws is None else ws, "end": e, "word": ws is not None})
    return tokens, group_entities(line, tokens), truncated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=os.environ.get("MATS_STOD_NER_MODEL"),
                        help="Folder with config.json, the tokenizer and the weights.")
    parser.add_argument("--input", default="data/samples", help="Folder to scan for text files.")
    parser.add_argument("--exts", default=".si,.ta,.txt", help="Comma-separated file extensions.")
    parser.add_argument("--out", default="ner_output/ner_samples.txt", help="Report file to write.")
    args = parser.parse_args()

    if not args.model:
        raise SystemExit("Give --model or set MATS_STOD_NER_MODEL.")
    model_dir = Path(args.model)
    if not (model_dir / "config.json").is_file():
        raise SystemExit(f"No config.json in {model_dir}")

    print(f"Loading model from {model_dir} ...")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
    id2label = model.config.id2label
    print(f"Labels: {', '.join(id2label[i] for i in sorted(id2label))}")

    exts = {e.strip() for e in args.exts.split(",") if e.strip()}
    files = sorted(f for f in Path(args.input).rglob("*") if f.is_file() and f.suffix in exts)
    if not files:
        raise SystemExit(f"No files with extensions {sorted(exts)} under {args.input}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_path = out.with_name(out.stem + "_entities.txt")
    csv_path = out.with_name(out.stem + "_entities.csv")
    n_lines = 0
    n_entities = 0
    rows: list[list[str]] = []
    with out.open("w", encoding="utf-8") as fh, \
            summary_path.open("w", encoding="utf-8") as sh:
        fh.write(f"Model: {model_dir}\nLabels: {id2label}\n")
        sh.write(f"Model: {model_dir}\nEntities only (one line per source line).\n")
        for file in files:
            print(f"Tagging {file} ...")
            header = f"\n{'=' * 70}\nFILE: {file.as_posix()}\n{'=' * 70}\n"
            fh.write(header)
            sh.write(header)
            text = file.read_text(encoding="utf-8")
            for number, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue
                n_lines += 1
                tokens, entities, truncated = tag_line(line, tok, model, id2label)
                n_entities += len(entities)
                fh.write(f"\n--- line {number} ---\n{line}\n")
                if truncated:
                    fh.write(f"WARNING: line longer than {MAX_LEN} tokens, the end was not tagged.\n")
                fh.write("tokens (piece, tag, probability):\n")
                for t in tokens:
                    fh.write(f"  {t['piece']!r:<24} {t['tag']:<8} {t['prob']:.3f}\n")
                fh.write("entities (text, type, mean probability):\n")
                if not entities:
                    fh.write("  (none)\n")
                for ent in entities:
                    fh.write(f"  {ent['text']!r:<40} {ent['type']:<6} {ent['score']:.3f}\n")

                # Entity-only view: the line, then its entities on one line each.
                sh.write(f"\nline {number}: {line}\n")
                if not entities:
                    sh.write("   (no entities)\n")
                for ent in entities:
                    sh.write(f"   [{ent['type']}] {ent['text']}  (p={ent['score']:.2f})\n")
                    rows.append([file.as_posix(), str(number), ent["text"], ent["type"],
                                 f"{ent['score']:.4f}"])

    # utf-8-sig adds a byte-order mark so Excel reads Sinhala and Tamil correctly.
    with csv_path.open("w", encoding="utf-8-sig", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["file", "line", "entity_text", "type", "score"])
        writer.writerows(rows)

    print(f"Done: {len(files)} files, {n_lines} lines, {n_entities} entities.")
    print(f"Full report:      {out.resolve()}")
    print(f"Entities only:    {summary_path.resolve()}")
    print(f"CSV for Excel:    {csv_path.resolve()}")


if __name__ == "__main__":
    main()
