"""End-to-end: mock course repo -> MonorepoSource -> LLMGrader (scripted LLM)
-> ReviewService (approve / refute / regrade / override) -> compute_metrics.

Uses an in-memory store; once the real store exists, consider running this
test against it as well.
"""

from __future__ import annotations

import copy
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Optional

import pytest

from ta_agent.grader import LLMGrader
from ta_agent.metrics import compute_metrics
from ta_agent.models import GradeAttempt, GradeRecord, ReviewDecision, ReviewStatus, Submission
from ta_agent.review import ReviewService, needs_grading
from ta_agent.rubric_loader import parse_rubric
from ta_agent.sources import FileFilter, MonorepoSource

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

RUBRIC = """\
id: hw1-sorting
version: 1
title: Sorting
criteria:
  - id: correctness
    name: Correctness
    description: Sorts any list of integers.
    max_points: 60
    levels:
      - {label: Excellent, points: 60, descriptor: Correct on all inputs.}
      - {label: Partial, points: 30, descriptor: Correct on some inputs.}
      - {label: Missing, points: 0, descriptor: Missing or wrong.}
  - id: testing
    name: Testing
    description: Has meaningful tests.
    max_points: 40
    granularity: 1
"""


# --------------------------------------------------------------------------- #
# mock repo
# --------------------------------------------------------------------------- #


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _commit(path: Path, files: dict[str, bytes], message: str) -> None:
    for rel, data in files.items():
        p = path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", message)


def _make_repo(path: Path, files: dict[str, bytes]) -> str:
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    _git(path, "checkout", "-q", "-b", "main")
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "Test")
    _commit(path, files, "init")
    return path.as_uri()


COURSE_REPO = {
    "README.md": b"HW1: implement sort()",
    "submissions/alice/sort.py": b"def sort(x):\n    return sorted(x)  # quality: good\n",
    "submissions/alice/test_sort.py": (
        b"from sort import sort\n"
        b"def test_sort():\n"
        b"    assert sort([3, 1, 2]) == [1, 2, 3]\n"
    ),
    "submissions/bob/sort.py": b"def sort(x):\n    return x  # quality: partial\n",
    "submissions/bob/notes.md": b"ran out of time",
    "submissions/carol/notes.md": b"I could not get it working",
}


# --------------------------------------------------------------------------- #
# scripted LLM + in-memory store
# --------------------------------------------------------------------------- #


def _score(cid: str, points: float, label: Optional[str], evidence: list[str], why: str) -> dict:
    return {"criterion_id": cid, "justification": why, "evidence": evidence,
            "level_label": label, "points": points}


REPLIES: dict[str, dict] = {
    "good": {
        "scores": [
            _score("correctness", 60, "Excellent", ["sort.py:1-2"], "Uses sorted(); correct."),
            _score("testing", 30, None, ["test_sort.py:1-3"], "One meaningful test."),
        ],
        "overall_feedback": "Solid work; add edge-case tests.",
    },
    "partial": {
        "scores": [
            _score("correctness", 30, "Partial", ["sort.py:1-2"], "Returns input unchanged."),
            _score("testing", 0, None, [], "No tests were submitted."),
        ],
        "overall_feedback": "Implement the sort and add tests.",
    },
    "empty": {
        "scores": [
            _score("correctness", 0, "Missing", [], "No code files were submitted."),
            _score("testing", 0, None, [], "No code files were submitted."),
        ],
        "overall_feedback": "Nothing gradable was submitted.",
    },
}


class ScriptedLLM:
    model = "scripted"

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete_json(self, system: str, user: str, schema: dict) -> Any:
        self.prompts.append(user)
        if "quality: good" in user:
            key = "good"
        elif "quality: partial" in user:
            key = "partial"
        elif "contains no files" in user:
            key = "empty"
        else:
            raise AssertionError("unexpected prompt")
        return copy.deepcopy(REPLIES[key])


class InMemoryStore:
    def __init__(self) -> None:
        self.subs: dict[str, Submission] = {}
        self.attempts: dict[str, list[GradeAttempt]] = {}
        self.decisions: dict[str, list[ReviewDecision]] = {}

    def upsert_submission(self, submission: Submission) -> None:
        self.subs[submission.id] = submission

    def get_submission(self, submission_id: str) -> Submission:
        return self.subs[submission_id]

    def add_attempt(self, attempt: GradeAttempt) -> None:
        self.attempts.setdefault(attempt.submission_id, []).append(attempt)

    def list_attempts(self, submission_id: str) -> list[GradeAttempt]:
        return list(self.attempts.get(submission_id, []))

    def add_decision(self, decision: ReviewDecision) -> None:
        self.decisions.setdefault(decision.attempt_id, []).append(decision)

    def list_decisions(self, attempt_id: str) -> list[ReviewDecision]:
        return list(self.decisions.get(attempt_id, []))

    def get_record(self, submission_id: str) -> GradeRecord:
        sub = self.subs[submission_id]
        attempts = self.attempts.get(submission_id, [])
        latest = attempts[-1] if attempts else None
        decs = self.decisions.get(latest.id, []) if latest else []
        return GradeRecord(
            submission=sub, latest_attempt=latest, latest_decision=decs[-1] if decs else None
        )

    def list_records(
        self, assignment_id: str, statuses: Optional[Iterable[ReviewStatus]] = None
    ) -> list[GradeRecord]:
        wanted = set(statuses) if statuses else None
        out = [self.get_record(s) for s, sub in self.subs.items() if sub.assignment_id == assignment_id]
        return [r for r in out if wanted is None or r.status in wanted]


# --------------------------------------------------------------------------- #
# the pipeline
# --------------------------------------------------------------------------- #


def test_fetch_grade_review_metrics(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    url = _make_repo(upstream, COURSE_REPO)
    source = MonorepoSource(
        url,
        workdir=tmp_path / "cache",
        file_filter=FileFilter(include=("**/*.py",)),
        branch="main",
        submissions_dir="submissions",
    )
    rubric = parse_rubric(RUBRIC, source="pipeline.yaml")
    store = InMemoryStore()
    llm = ScriptedLLM()
    svc = ReviewService(store, LLMGrader(llm), rubric)

    # 1. ingest
    for sub in source.list_submissions("hw1"):
        store.upsert_submission(sub)
    records = store.list_records("hw1")
    assert [r.submission.id for r in records] == ["hw1:alice", "hw1:bob", "hw1:carol"]
    assert all(r.status == ReviewStatus.UNGRADED for r in records)
    assert store.get_submission("hw1:carol").files == []

    # 2. grade everything that needs it
    for r in records:
        if needs_grading(r):
            svc.regrade(r.submission.id, rubric)
    assert len(llm.prompts) == 3
    assert all(r.status == ReviewStatus.PENDING_REVIEW for r in store.list_records("hw1"))
    assert all("alice" not in p and "bob" not in p and "carol" not in p for p in llm.prompts)
    assert store.get_record("hw1:alice").provisional_score == 90

    # 3. professor approves alice
    alice = svc.approve("hw1:alice", "prof", "Agree")
    assert alice.status == ReviewStatus.APPROVED and alice.final_score == 90

    # 4. professor refutes bob, regrades with guidance, then overrides
    guidance = "Too generous: check edge cases such as empty lists."
    svc.refute("hw1:bob", "prof", guidance)
    assert needs_grading(store.get_record("hw1:bob"))
    bob = svc.regrade("hw1:bob", rubric)
    assert guidance in llm.prompts[-1]
    assert bob.latest_attempt.regrade_guidance == guidance
    bob = svc.refute_with_overrides(
        "hw1:bob", "prof", "Partial tests in spirit; giving 10.", {"testing": "10"},
        attempt_id=bob.latest_attempt.id,
    )
    assert bob.status == ReviewStatus.OVERRIDDEN and bob.final_score == 40
    assert len(svc.history("hw1:bob")) == 2

    # 5. metrics: final grades only (carol still pending)
    m = compute_metrics(store.list_records("hw1"), rubric.total_points)
    assert (m.count, m.excluded_count) == (2, 1)
    assert m.lowest == 40 and m.lowest_submission_ids == ["hw1:bob"]
    assert m.highest == 90 and m.highest_submission_ids == ["hw1:alice"]
    assert m.average == pytest.approx(65)
    assert m.max_possible == 100

    # 6. metrics including provisional AI scores
    m = compute_metrics(store.list_records("hw1"), rubric.total_points, include_pending=True)
    assert m.count == 3
    assert m.lowest == 0 and m.lowest_submission_ids == ["hw1:carol"]
    assert m.average == pytest.approx(130 / 3)

    # 7. a late submission: re-fetch keeps existing grades, only the new one needs grading
    _commit(upstream, {"submissions/dave/sort.py": b"def sort(x):\n    return sorted(x)\n"}, "dave")
    for sub in source.list_submissions("hw1"):
        store.upsert_submission(sub)
    to_grade = [r.submission.id for r in store.list_records("hw1") if needs_grading(r)]
    assert to_grade == ["hw1:dave"]
    # Documents current behaviour: the approval survives a new commit, because
    # GradeAttempt does not record commit_sha (see the approval builder's notes).
    assert store.get_record("hw1:alice").status == ReviewStatus.APPROVED
