"""SQLite persistence: SqliteGradeStore implements GradeStore from interfaces.py.

* Submissions are upserted (a new fetch replaces files and commit).
* Attempts and decisions are append-only and ordered by insertion sequence
  (AUTOINCREMENT rowid), never by timestamp, so "latest" is unambiguous even
  when two rows share a created_at.
* Review status is never stored; GradeRecord derives it.
* Each attempt also records a fingerprint of the files it graded, so a grade
  can be flagged when the student's code changed after grading.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Iterable, Optional

from ta_agent.models import (
    GradeAttempt,
    GradeRecord,
    ReviewDecision,
    ReviewStatus,
    Submission,
    utcnow,
)

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    id            TEXT PRIMARY KEY,
    assignment_id TEXT NOT NULL,
    student_id    TEXT NOT NULL,
    fingerprint   TEXT NOT NULL,
    data          TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_submissions_assignment ON submissions (assignment_id, student_id);

CREATE TABLE IF NOT EXISTS attempts (
    seq                INTEGER PRIMARY KEY AUTOINCREMENT,
    id                 TEXT NOT NULL UNIQUE,
    submission_id      TEXT NOT NULL REFERENCES submissions (id),
    graded_fingerprint TEXT NOT NULL,
    data               TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_attempts_submission ON attempts (submission_id, seq);

CREATE TABLE IF NOT EXISTS decisions (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    id         TEXT NOT NULL UNIQUE,
    attempt_id TEXT NOT NULL REFERENCES attempts (id),
    data       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_decisions_attempt ON decisions (attempt_id, seq);
"""


def files_fingerprint(submission: Submission) -> str:
    """Hash of (path, sha256) for every file; changes iff the submitted files change."""
    h = hashlib.sha256()
    for f in sorted(submission.files, key=lambda item: item.path):
        h.update(f.path.encode("utf-8"))
        h.update(b"\0")
        h.update(f.sha256.encode("ascii", errors="replace"))
        h.update(b"\n")
    return h.hexdigest()


class SqliteGradeStore:
    """`GradeStore` backed by a single SQLite file (or ":memory:")."""

    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    # ----- lifecycle ---------------------------------------------------------- #

    def _init_schema(self) -> None:
        (version,) = self._conn.execute("PRAGMA user_version").fetchone()
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path} was created by a newer ta-agent (schema {version}); upgrade ta-agent"
            )
        self._conn.executescript(_SCHEMA)
        self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SqliteGradeStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ----- submissions -------------------------------------------------------- #

    def upsert_submission(self, submission: Submission) -> None:
        expected = Submission.make_id(submission.assignment_id, submission.student_id)
        if submission.id != expected:
            raise ValueError(f"submission id {submission.id!r} should be {expected!r}")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO submissions (id, assignment_id, student_id, fingerprint, data, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    assignment_id = excluded.assignment_id,
                    student_id    = excluded.student_id,
                    fingerprint   = excluded.fingerprint,
                    data          = excluded.data,
                    updated_at    = excluded.updated_at
                """,
                (
                    submission.id,
                    submission.assignment_id,
                    submission.student_id,
                    files_fingerprint(submission),
                    submission.model_dump_json(),
                    utcnow().isoformat(),
                ),
            )

    def get_submission(self, submission_id: str) -> Submission:
        row = self._conn.execute(
            "SELECT data FROM submissions WHERE id = ?", (submission_id,)
        ).fetchone()
        if row is None:
            raise KeyError(submission_id)
        return Submission.model_validate_json(row[0])

    # ----- attempts ----------------------------------------------------------- #

    def add_attempt(self, attempt: GradeAttempt) -> None:
        row = self._conn.execute(
            "SELECT fingerprint FROM submissions WHERE id = ?", (attempt.submission_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown submission {attempt.submission_id!r}")
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO attempts (id, submission_id, graded_fingerprint, data) "
                    "VALUES (?, ?, ?, ?)",
                    (attempt.id, attempt.submission_id, row[0], attempt.model_dump_json()),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"attempt {attempt.id} is already stored") from exc

    def list_attempts(self, submission_id: str) -> list[GradeAttempt]:
        rows = self._conn.execute(
            "SELECT data FROM attempts WHERE submission_id = ? ORDER BY seq", (submission_id,)
        ).fetchall()
        return [GradeAttempt.model_validate_json(r[0]) for r in rows]

    # ----- decisions ---------------------------------------------------------- #

    def add_decision(self, decision: ReviewDecision) -> None:
        exists = self._conn.execute(
            "SELECT 1 FROM attempts WHERE id = ?", (decision.attempt_id,)
        ).fetchone()
        if exists is None:
            raise KeyError(f"unknown attempt {decision.attempt_id!r}")
        try:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO decisions (id, attempt_id, data) VALUES (?, ?, ?)",
                    (decision.id, decision.attempt_id, decision.model_dump_json()),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"decision {decision.id} is already stored") from exc

    def list_decisions(self, attempt_id: str) -> list[ReviewDecision]:
        rows = self._conn.execute(
            "SELECT data FROM decisions WHERE attempt_id = ? ORDER BY seq", (attempt_id,)
        ).fetchall()
        return [ReviewDecision.model_validate_json(r[0]) for r in rows]

    # ----- derived records ---------------------------------------------------- #

    def _record(self, submission: Submission) -> GradeRecord:
        row = self._conn.execute(
            "SELECT id, data FROM attempts WHERE submission_id = ? ORDER BY seq DESC LIMIT 1",
            (submission.id,),
        ).fetchone()
        attempt: Optional[GradeAttempt] = None
        decision: Optional[ReviewDecision] = None
        if row is not None:
            attempt = GradeAttempt.model_validate_json(row[1])
            drow = self._conn.execute(
                "SELECT data FROM decisions WHERE attempt_id = ? ORDER BY seq DESC LIMIT 1",
                (row[0],),
            ).fetchone()
            if drow is not None:
                decision = ReviewDecision.model_validate_json(drow[0])
        return GradeRecord(submission=submission, latest_attempt=attempt, latest_decision=decision)

    def get_record(self, submission_id: str) -> GradeRecord:
        return self._record(self.get_submission(submission_id))

    def list_records(
        self,
        assignment_id: str,
        statuses: Optional[Iterable[ReviewStatus]] = None,
    ) -> list[GradeRecord]:
        wanted = set(statuses) if statuses is not None else None
        rows = self._conn.execute(
            "SELECT data FROM submissions WHERE assignment_id = ? ORDER BY student_id",
            (assignment_id,),
        ).fetchall()
        records = [self._record(Submission.model_validate_json(r[0])) for r in rows]
        if not wanted:
            return records
        return [r for r in records if r.status in wanted]

    # ----- staleness (not part of the GradeStore protocol) -------------------- #

    def is_stale(self, record: GradeRecord) -> bool:
        """True if the student's files changed since the latest attempt was graded."""
        attempt = record.latest_attempt
        if attempt is None:
            return False
        row = self._conn.execute(
            "SELECT graded_fingerprint FROM attempts WHERE id = ?", (attempt.id,)
        ).fetchone()
        return row is not None and row[0] != files_fingerprint(record.submission)
