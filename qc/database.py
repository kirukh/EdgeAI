"""SQLite database of every inspected part – the permanent record behind the parts overview.

Why SQLite: it is a single file (``storage.database``, default ``data/qc.sqlite``), part of Python
(no server, nothing to install, also on the Raspberry Pi), safe against power loss (transactions)
and can be opened with any SQL tool (DB Browser for SQLite, Python, Excel via ODBC). The CSV logs
and the ZIP archives stay as before; the database adds what they cannot do: filtering and listing
across all batches ("all parts of part type X", "all unsure parts of last week").

Tables::

    batches(id, name, started, finished, archive)       one row per batch
                                                        ("Finish batch" closes it)
    parts(id, batch_id, time, model, model_version,     one row per inspected part
          status, unsure, margin, reason, defects,
          methods, shots, duration_ms, marked, original,
          ground_truth, feedback, image_id)

``marked`` / ``original`` are image paths relative to the results folder. After "Finish batch" the
images are inside the batch's ZIP file (``batches.archive``) under ``results/<path>`` and are read
from there.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    name      TEXT NOT NULL DEFAULT '',
    started   TEXT NOT NULL,
    finished  TEXT,
    archive   TEXT
);
CREATE TABLE IF NOT EXISTS parts (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id      INTEGER NOT NULL REFERENCES batches(id),
    time          TEXT NOT NULL,
    model         TEXT NOT NULL,
    model_version INTEGER,
    status        TEXT NOT NULL,          -- OK, NOK, NO_PART, NOT_INSPECTED
    unsure        INTEGER NOT NULL DEFAULT 0,
    margin        REAL,                   -- highest score / its decision level (1 = at the limit)
    reason        TEXT NOT NULL DEFAULT '',
    defects       TEXT NOT NULL DEFAULT '[]',
    methods       TEXT NOT NULL DEFAULT '[]',
    shots         TEXT NOT NULL DEFAULT '',
    duration_ms   REAL,
    marked        TEXT,
    original      TEXT,
    ground_truth  TEXT,
    feedback      TEXT,
    image_id      TEXT,
    mm_per_px     REAL                    -- scale of the measurements (NULL = pixels only)
);
CREATE INDEX IF NOT EXISTS parts_model ON parts(model);
CREATE INDEX IF NOT EXISTS parts_batch ON parts(batch_id);
CREATE INDEX IF NOT EXISTS parts_status ON parts(status, unsure);
"""

STATUS_FILTERS = {
    "all": "",
    "OK": "status = 'OK' AND unsure = 0",
    "NOK": "status = 'NOK' AND unsure = 0",
    "UNSURE": "unsure = 1",
    "NO_PART": "status IN ('NO_PART', 'NOT_INSPECTED')",
}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    """Thread-safe access to the parts database (one connection, one lock)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute("PRAGMA journal_mode=WAL")  # readers do not block the inspection
            self._db.executescript(SCHEMA)
            have = {r["name"] for r in self._db.execute("PRAGMA table_info(parts)")}
            # databases created by an earlier version get the new columns
            for column, kind in MIGRATIONS:
                if column not in have:
                    self._db.execute(f"ALTER TABLE parts ADD COLUMN {column} {kind}")

    def close(self) -> None:
        """Closes the database file."""
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ batches
    def current_batch(self) -> int:
        """Id of the open batch (a new one is started if there is none)."""
        with self._lock, self._db:
            row = self._db.execute(
                "SELECT id FROM batches WHERE finished IS NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row is not None:
                return int(row["id"])
            return int(
                self._db.execute("INSERT INTO batches(started) VALUES (?)", (_now(),)).lastrowid
                or 0
            )

    def finish_batch(self, name: str, archive: str | None) -> int:
        """Closes the open batch ("Finish batch").

        The open batch gets its name and archive file; the next part starts a new one.
        """
        batch = self.current_batch()
        with self._lock, self._db:
            self._db.execute(
                "UPDATE batches SET name = ?, finished = ?, archive = ? WHERE id = ?",
                (name, _now(), archive, batch),
            )
        return batch

    def batches(self) -> list[dict[str, Any]]:
        """All batches, newest first, with their part counts."""
        with self._lock:
            rows = self._db.execute(
                "SELECT b.*, COUNT(p.id) AS parts, SUM(p.status = 'NOK') AS nok, SUM(p.unsure) AS "
                "unsure FROM batches b LEFT JOIN parts p ON p.batch_id = b.id GROUP BY b.id ORDER "
                "BY b.id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ parts
    def add_part(self, record: dict[str, Any]) -> int:
        """Stores one inspected part; returns its id (the part number shown in the overview)."""
        rec = dict(record)
        rec.setdefault("batch_id", self.current_batch())
        for key in ("defects", "methods"):
            if not isinstance(rec.get(key, "[]"), str):
                rec[key] = json.dumps(rec[key], ensure_ascii=False)
        cols = [c for c in rec if c in PART_COLUMNS]
        sql = f"INSERT INTO parts({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
        with self._lock, self._db:
            return int(self._db.execute(sql, [rec[c] for c in cols]).lastrowid or 0)

    def set_feedback(self, part_id: int, outcome: str) -> None:
        """Supervisor decision on a part ("Result wrong?")."""
        with self._lock, self._db:
            self._db.execute("UPDATE parts SET feedback = ? WHERE id = ?", (outcome, part_id))

    def part(self, part_id: int) -> dict[str, Any] | None:
        """One part with its batch's archive file."""
        with self._lock:
            row = self._db.execute(
                "SELECT p.*, b.archive FROM parts p JOIN batches b ON b.id = p.batch_id WHERE "
                "p.id = ?",
                (part_id,),
            ).fetchone()
        return _decode(row) if row else None

    def parts(
        self,
        model: str = "",
        status: str = "all",
        batch: str = "all",
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Filtered list for the overview, newest first, and the counts of the whole filter."""
        clause, args = self._where(model, status, batch)
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM parts {clause} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*args, int(limit), int(offset)],
            ).fetchall()
            counts = self._db.execute(
                "SELECT COUNT(*) AS total, SUM(status = 'OK' AND unsure = 0) AS ok, SUM(status = "
                f"'NOK' AND unsure = 0) AS nok, SUM(unsure) AS unsure FROM parts {clause}",
                args,
            ).fetchone()
        return {
            "parts": [_decode(r) for r in rows],
            "counts": {k: int(counts[k] or 0) for k in ("total", "ok", "nok", "unsure")},
        }

    def _where(
        self, model: str = "", status: str = "all", batch: str = "all"
    ) -> tuple[str, list[Any]]:
        """SQL WHERE clause and its arguments for the overview filters."""
        where: list[str] = []
        args: list[Any] = []
        if model:
            where.append("model = ?")
            args.append(model)
        if STATUS_FILTERS.get(status):
            where.append(STATUS_FILTERS[status])
        if batch == "current":
            where.append("batch_id = ?")
            args.append(self.current_batch())
        elif batch.isdigit():
            where.append("batch_id = ?")
            args.append(int(batch))
        return (f"WHERE {' AND '.join(where)}" if where else ""), args

    def stats(self, model: str = "", batch: str = "all") -> dict[str, Any]:
        """Figures for the charts.

        Results per part type and how often each defect type occurred (a part counts once per
        defect type).
        """
        clause, args = self._where(model, "all", batch)
        with self._lock:
            by_model = self._db.execute(
                "SELECT model, SUM(status = 'OK' AND unsure = 0) AS ok, SUM(status = 'NOK' AND "
                "unsure = 0) AS nok, SUM(unsure) AS unsure, SUM(status IN ('NO_PART', "
                f"'NOT_INSPECTED')) AS no_part, COUNT(*) AS total FROM parts {clause} GROUP BY "
                "model ORDER BY total DESC",
                args,
            ).fetchall()
            defect_rows = self._db.execute(f"SELECT defects FROM parts {clause}", args).fetchall()
        defects: dict[str, int] = {}
        for r in defect_rows:
            try:
                labels = {d.get("label", "?") for d in json.loads(r["defects"] or "[]")}
            except ValueError:
                continue
            for label in labels:
                defects[label] = defects.get(label, 0) + 1
        return {
            "by_model": [
                # sqlite3.Row iterates over values, so the column names come from keys()
                {k: (r[k] or 0) if k != "model" else r[k] for k in r.keys()}  # noqa: SIM118
                for r in by_model
            ],
            "defects": sorted(
                ({"label": k, "parts": v} for k, v in defects.items()), key=lambda d: -d["parts"]
            ),
        }

    def export_csv(self, batch_id: int) -> str:
        """The parts of a batch as CSV (for the batch's ZIP archive)."""
        import csv
        import io

        cols = [
            "id",
            "time",
            "model",
            "model_version",
            "status",
            "unsure",
            "margin",
            "reason",
            "shots",
            "duration_ms",
            "feedback",
            "ground_truth",
            "marked",
            "original",
        ]
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join(cols)} FROM parts WHERE batch_id = ? ORDER BY id", (batch_id,)
            ).fetchall()
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["part", *cols[1:]])
        for r in rows:
            w.writerow([r[c] for c in cols])
        return out.getvalue()

    def models(self) -> list[dict[str, Any]]:
        """Every part type that has been inspected, with counts.

        For the drop-down of the overview.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT model, COUNT(*) AS parts, SUM(status = 'NOK') AS nok, SUM(unsure) AS "
                "unsure, MAX(time) AS last FROM parts GROUP BY model ORDER BY last DESC"
            ).fetchall()
        return [dict(r) for r in rows]


# (column, type) added after the first version of the database
MIGRATIONS = [("mm_per_px", "REAL")]

PART_COLUMNS = {
    "batch_id",
    "time",
    "model",
    "model_version",
    "status",
    "unsure",
    "margin",
    "reason",
    "defects",
    "methods",
    "shots",
    "duration_ms",
    "marked",
    "original",
    "ground_truth",
    "feedback",
    "image_id",
    "mm_per_px",
}


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in ("defects", "methods"):
        try:
            d[key] = json.loads(d.get(key) or "[]")
        except ValueError:
            d[key] = []
    d["unsure"] = bool(d.get("unsure"))
    return d
