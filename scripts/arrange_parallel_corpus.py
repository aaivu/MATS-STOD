"""Reshape two flat per-language folders into the corpus layout `translate` expects.

Input:  Sinhala_Arranged/<name>.txt  and  Tamil_Arranged/<name>.txt
Output: data/parallel/<doc_id>/<doc_id>.si  and  data/parallel/<doc_id>/<doc_id>.ta

Matches files across the two input folders by filename stem with the
single-letter language marker removed and case folded, e.g.
"Letters(s)_1000_arranged" and "Letters(T)_1000_arranged" both normalize to
"letters_1000_arranged" and are paired, as do "Letters(S)_1161" and
"letters(T)_1161" despite the differing word case. A Sinhala file with no
Tamil match is still copied, as a source-only document (translation runs;
reference-based scoring is skipped for it). A Tamil file with no Sinhala
match cannot be translated from and is reported, not copied. No LLM or
network calls; makes no judgement about translation quality or alignment
correctness.

Usage:
    uv run python scripts/arrange_parallel_corpus.py \
        --si-dir path/to/Sinhala_Arranged \
        --ta-dir path/to/Tamil_Arranged \
        --out data/parallel

Existing output document folders are left untouched and reported as skipped,
so re-running after adding a few new files does not overwrite what is
already there. Delete a specific `data/parallel/<doc_id>/` folder yourself
first if you need to re-import it.
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path


def sanitize_doc_id(stem: str) -> str:
    """Make a filename stem safe as a directory/file name across platforms."""
    normalized = unicodedata.normalize("NFC", stem).strip()
    return re.sub(r"[^\w-]+", "_", normalized).strip("_") or "document"


#: A single-letter Sinhala/Tamil marker in parentheses, e.g. "(s)", "(S)", "(T)".
_LANG_MARKER = re.compile(r"\([sSTt]\)")


def match_key(stem: str) -> str:
    """Normalize a filename stem for pairing across the two language folders.

    Strips the single-letter language marker and case-folds the rest, so
    "Letters(s)_1000_arranged" and "Letters(T)_1000_arranged" compare equal,
    as do "Letters(S)_1161" and "letters(T)_1161" despite differing word case.
    """
    return _LANG_MARKER.sub("", stem).casefold()


def read_text(path):
    raw = path.read_bytes()

    # Detect Unicode BOM
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16-le")

    if raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16-be")

    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")

    # Default UTF-8
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        # Fallback for UTF-16 LE files without BOM
        return raw.decode("utf-16-le")

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--si-dir", required=True, type=Path)
    parser.add_argument("--ta-dir", required=True, type=Path)
    parser.add_argument("--out", default=Path("data/parallel"), type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would happen; write nothing.")
    args = parser.parse_args()

    if not args.si_dir.is_dir():
        print(f"error: not a directory: {args.si_dir}", file=sys.stderr)
        return 1
    if not args.ta_dir.is_dir():
        print(f"error: not a directory: {args.ta_dir}", file=sys.stderr)
        return 1

    si_candidates = [p for p in sorted(args.si_dir.iterdir()) if p.suffix.lower() == ".txt"]
    ta_candidates = [p for p in sorted(args.ta_dir.iterdir()) if p.suffix.lower() == ".txt"]

    si_files: dict[str, Path] = {}
    si_ambiguous: dict[str, list[Path]] = {}
    for p in si_candidates:
        key = match_key(p.stem)
        if key in si_ambiguous:
            si_ambiguous[key].append(p)
        elif key in si_files:
            si_ambiguous[key] = [si_files.pop(key), p]
        else:
            si_files[key] = p

    ta_files: dict[str, Path] = {}
    ta_ambiguous: dict[str, list[Path]] = {}
    for p in ta_candidates:
        key = match_key(p.stem)
        if key in ta_ambiguous:
            ta_ambiguous[key].append(p)
        elif key in ta_files:
            ta_ambiguous[key] = [ta_files.pop(key), p]
        else:
            ta_files[key] = p

    paired, si_only, skipped_existing, empty = [], [], [], []
    for key, si_path in si_files.items():
        doc_id = sanitize_doc_id(si_path.stem)
        out_dir = args.out / doc_id
        if out_dir.exists():
            skipped_existing.append(doc_id)
            continue
        si_text = read_text(si_path)
        if not si_text.strip():
            empty.append(si_path.stem)
            continue
        ta_path = ta_files.get(key)
        if ta_path is not None:
            paired.append((doc_id, si_path, si_text, ta_path, read_text(ta_path)))
        else:
            si_only.append((doc_id, si_path, si_text))

    ta_unmatched = sorted(p.stem for key, p in ta_files.items() if key not in si_files)

    if not args.dry_run:
        for doc_id, _, si_text, _, ta_text in paired:
            out_dir = args.out / doc_id
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{doc_id}.si").write_text(si_text, encoding="utf-8")
            (out_dir / f"{doc_id}.ta").write_text(ta_text, encoding="utf-8")
        for doc_id, _, si_text in si_only:
            out_dir = args.out / doc_id
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{doc_id}.si").write_text(si_text, encoding="utf-8")

    print(f"Paired (si+ta written): {len(paired)}")
    print(f"Source-only, no Tamil match (si written, no reference): {len(si_only)}")
    for doc_id, si_path, _ in si_only:
        print(f"  {doc_id}  <-  {si_path.name}")
    if ta_unmatched:
        print(f"Tamil files with no Sinhala match, not copied: {len(ta_unmatched)}")
        for stem in ta_unmatched:
            print(f"  {stem}")
    if empty:
        print(f"Skipped, blank Sinhala file: {len(empty)}")
        for stem in empty:
            print(f"  {stem}")
    if skipped_existing:
        print(f"Skipped, output folder already exists: {len(skipped_existing)}")
        for doc_id in skipped_existing:
            print(f"  {doc_id}")
    if si_ambiguous:
        print(f"Skipped, ambiguous Sinhala filename match: {len(si_ambiguous)} key(s)")
        for key, paths in si_ambiguous.items():
            print(f"  {key}: {', '.join(p.name for p in paths)}")
    if ta_ambiguous:
        print(f"Skipped, ambiguous Tamil filename match: {len(ta_ambiguous)} key(s)")
        for key, paths in ta_ambiguous.items():
            print(f"  {key}: {', '.join(p.name for p in paths)}")
    if args.dry_run:
        print("Dry run: nothing was written.")
    else:
        print(f"Output: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
