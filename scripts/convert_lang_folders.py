"""Convert data/Parallel/{Sinhala,Tamil}/S###.txt,T###.txt into one folder per letter.

Output: data/parallel_pairs/doc_000/doc_000.si and doc_000.ta, ...
Every file is re-encoded to UTF-8 (some sources are UTF-16).
The original folders are only read, never modified.

Usage:
    uv run python scripts/convert_lang_folders.py
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path("data/Parallel")
OUT = Path("data/parallel_pairs")


def read_any(path: Path) -> str:
    """Decode UTF-16 (with BOM) or UTF-8 (with or without BOM)."""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def main() -> None:
    si = {p.stem[1:]: p for p in (SRC / "Sinhala").glob("S*.txt")}
    ta = {p.stem[1:]: p for p in (SRC / "Tamil").glob("T*.txt")}
    missing = sorted(set(si) ^ set(ta))
    if missing:
        sys.exit(f"unpaired numbers (present in only one language): {missing}")
    if OUT.exists():
        sys.exit(f"{OUT} already exists; delete it first if you want to rebuild it")
    converted = 0
    for number in sorted(si):
        doc_id = f"doc_{number}"
        folder = OUT / doc_id
        folder.mkdir(parents=True)
        for src_path, suffix in ((si[number], "si"), (ta[number], "ta")):
            if src_path.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff"):
                converted += 1
            text = read_any(src_path)
            (folder / f"{doc_id}.{suffix}").write_text(text, encoding="utf-8", newline="")
    print(f"Wrote {len(si)} letter folders to {OUT} ({converted} files converted from UTF-16)")


if __name__ == "__main__":
    main()