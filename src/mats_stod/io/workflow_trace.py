"""Durable run audit with a single, readable JSON export."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import indent
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..llm.client import CachedLLM
    from .runs import RunDir


_SCHEMA = """
CREATE TABLE IF NOT EXISTS trace_entries (
    id INTEGER PRIMARY KEY,
    invocation_id INTEGER,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    outcome TEXT
);
CREATE INDEX IF NOT EXISTS trace_by_kind ON trace_entries(kind, id);
CREATE INDEX IF NOT EXISTS trace_completed_stages ON trace_entries(
    json_extract(payload, '$.stage'), json_extract(payload, '$.doc_id'),
    json_extract(payload, '$.seg_id'), invocation_id
) WHERE kind = 'stage' AND json_extract(outcome, '$.status') = 'completed';
"""
_GROUPS = {
    "invocation": "invocations", "stage": "stages", "prompt_call": "prompt_calls",
    "glossary": "glossaries",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class WorkflowTrace:
    """Journal steps and logical model requests before exporting them in order."""

    def __init__(self, run: RunDir, command: str, **selection: Any) -> None:
        self.run = run
        self.condition = run.settings.translation.condition
        self.relative_root = Path("conditions", self.condition) if command == "compare" else Path()
        self._lock = threading.Lock()
        self._stage_id: ContextVar[int | None] = ContextVar("workflow_stage_id", default=None)
        journal = run.path / ".workflow_trace.sqlite"
        previous_history_unavailable = not journal.exists() and any(
            (run.path / name).exists() for name in ("checkpoints.sqlite", "documents", "conditions",
                                                  "log.jsonl", "results.json")
        )
        os.close(os.open(journal, os.O_CREAT | os.O_WRONLY, 0o600))
        self._conn = sqlite3.connect(journal, check_same_thread=False, timeout=30)
        self.invocation_id: int | None = None
        try:
            self._conn.executescript(_SCHEMA)
            self.invocation_id = self._insert("invocation", {
                "command": command, "direction": run.settings.langs.direction,
                "condition": self.condition if command in {"translate", "compare"} else None,
                "dry_run": run.dry_run, "status": "started",
                "previous_history_unavailable": previous_history_unavailable, **selection,
            })
        except BaseException:
            self.close()
            raise

    def _insert(self, kind: str, payload: dict[str, Any]) -> int:
        data = json.dumps({"started_at": _now(), **payload}, ensure_ascii=False)
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO trace_entries(invocation_id, kind, payload) VALUES (?, ?, ?)",
                (self.invocation_id, kind, data),
            )
            assert cursor.lastrowid is not None
            return cursor.lastrowid

    def _finish(self, item_id: int, status: str, **details: Any) -> None:
        outcome = json.dumps({"status": status, "finished_at": _now(), **details},
                             ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute("UPDATE trace_entries SET outcome = ? WHERE id = ?",
                               (outcome, item_id))

    def artifact(self, name: str) -> str:
        """Return an artifact path relative to the audit's directory."""
        return (self.relative_root / name).as_posix()

    @contextmanager
    def stage(self, name: str, **context: Any) -> Iterator[dict[str, Any]]:
        stage_id = self.record_stage(name, "started", **context)
        token = self._stage_id.set(stage_id)
        details: dict[str, Any] = {}
        try:
            yield details
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            try:
                self._finish(stage_id, status, **details, error_type=type(exc).__name__)
            except (OSError, sqlite3.Error) as trace_error:
                exc.add_note(f"Could not record workflow stage outcome: {trace_error}")
            raise
        else:
            self._finish(stage_id, "completed", **details)
        finally:
            self._stage_id.reset(token)

    def record_stage(self, name: str, status: str, **context: Any) -> int:
        return self._insert("stage", {"stage": name, "status": status,
                                     "parent_stage_id": self._stage_id.get(), **context})

    def reuse_stage(self, name: str, doc_id: str, seg_id: str) -> None:
        with self._lock:
            row = self._conn.execute(
                """SELECT id FROM trace_entries WHERE kind = 'stage'
                   AND json_extract(payload, '$.stage') = ?
                   AND json_extract(payload, '$.doc_id') = ?
                   AND json_extract(payload, '$.seg_id') = ?
                   AND json_extract(outcome, '$.status') = 'completed'
                   AND invocation_id < ? ORDER BY id DESC LIMIT 1""",
                (name, doc_id, seg_id, self.invocation_id),
            ).fetchone()
        self.record_stage(name, "checkpoint_reused", doc_id=doc_id, seg_id=seg_id,
                          reused_from_stage_id=row[0] if row else None,
                          request_history="recorded" if row else "unavailable")

    def record_glossary(self, **provenance: Any) -> None:
        self._insert("glossary", provenance)

    def start_call(self, **request: Any) -> int:
        return self._insert("prompt_call", {"stage_id": self._stage_id.get(),
                                           "status": "started", **request})

    def finish_call(self, call_id: int, status: str, **outcome: Any) -> None:
        self._finish(call_id, status, **outcome)

    def finish(self, status: str, **details: Any) -> None:
        assert self.invocation_id is not None
        self._finish(self.invocation_id, status, **details)
        self.export()

    def export(self) -> None:
        """Stream a consistent snapshot, then atomically replace the public file."""
        target = self.run.path / "workflow_trace.json"
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                        prefix=f".{target.name}.", delete=False)
            temporary = Path(stream.name)
            try:
                with stream:
                    stream.write('{\n  "schema_version": 1,\n  "run_id": ')
                    stream.write(json.dumps(self.run.run_id, ensure_ascii=False))
                    for kind, key in _GROUPS.items():
                        stream.write(f',\n  "{key}": [')
                        rows = self._conn.execute(
                            "SELECT id, invocation_id, payload, outcome FROM trace_entries "
                            "WHERE kind = ? ORDER BY id", (kind,),
                        )
                        separator = "\n"
                        for item_id, invocation_id, payload, outcome in rows:
                            record = {"id": item_id, **json.loads(payload)}
                            if invocation_id is not None:
                                record["invocation_id"] = invocation_id
                            if outcome is not None:
                                record.update(json.loads(outcome))
                            stream.write(separator)
                            stream.write(indent(json.dumps(record, ensure_ascii=False, indent=2),
                                                "    "))
                            separator = ",\n"
                        stream.write("\n  ]" if separator == ",\n" else "]")
                    stream.write("\n}\n")
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)

    def close(self) -> None:
        self._conn.close()


@contextmanager
def trace_workflow(
    run: RunDir, llm: CachedLLM | None, command: str, **selection: Any,
) -> Iterator[WorkflowTrace]:
    selection.setdefault("segmentation_mode", run.settings.segmentation.mode)
    selection.setdefault("translation_condition", run.settings.translation.condition)
    trace = WorkflowTrace(run, command, **selection)
    previous_trace = llm.trace if llm is not None else None
    if llm is not None:
        llm.trace = trace
    try:
        yield trace
    except BaseException as exc:
        try:
            trace.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                         error_type=type(exc).__name__)
        except (OSError, sqlite3.Error) as trace_error:
            exc.add_note(f"Could not finalize workflow_trace.json: {trace_error}")
        raise
    else:
        trace.finish("completed")
    finally:
        if llm is not None:
            llm.trace = previous_trace
        trace.close()
