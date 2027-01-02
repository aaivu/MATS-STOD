"""Write the government-only glossary from the full imported dictionary.

Entries are chosen only by the subject file named in their definition, never by
looking at the test letters. The full dictionary is not changed.

    .venv\\Scripts\\python.exe scripts\\make_gov_glossary.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from mats_stod.terminology.glossary import GlossaryStore

SOURCE = Path("data/glossaries/imported.si-ta.json")
OUT = Path("data/glossaries/government.si-ta.json")
SUBJECTS = ("FinancialRegulations", "PublicAdministration", "LandAdministration", "SriLankaPolice")


def subject(entry: dict) -> str | None:
    found = re.search(r"from (\w+)\.si\b", entry["definition"])
    return found.group(1) if found else None


def main() -> None:
    full = json.loads(SOURCE.read_text(encoding="utf-8"))
    entries = [entry for entry in full["entries"] if subject(entry) in SUBJECTS]
    counts = Counter(subject(entry) for entry in entries)
    missing = [name for name in SUBJECTS if not counts[name]]
    if missing:
        raise SystemExit(f"No entries found for {missing} in {SOURCE}. Nothing was written.")
    OUT.write_text(json.dumps({
        "version": f"government-from-{full['version']}",
        "domain": "government",
        "notice": f"Subset of {SOURCE.name}: subjects {', '.join(SUBJECTS)}. "
                  + (full.get("notice") or ""),
        "entries": entries,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    GlossaryStore.load(OUT.resolve())
    for name in SUBJECTS:
        print(f"{counts[name]:6d}  {name}")
    print(f"{len(entries):6d}  total -> {OUT} (loads correctly)")


if __name__ == "__main__":
    main()
