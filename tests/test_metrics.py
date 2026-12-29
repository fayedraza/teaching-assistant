from __future__ import annotations

from typing import Optional

import pytest

from ta_agent.metrics import compute_metrics, percent, scored_submissions
from ta_agent.models import (
    CriterionScore,
    GradeAttempt,
    GradeRecord,
    ReviewDecision,
    ReviewStatus,
    Submission,
    SubmissionOrigin,
)

MAX = 100.0


def _sub(student: str) -> Submission:
    return Submission(
        id=f"hw1:{student}",
        assignment_id="hw1",
        student_id=student,
        origin=SubmissionOrigin(repo_url="https://github.com/c/r", commit_sha="a" * 40),
    )


def _attempt(student: str, points: list[float], error: Optional[str] = None) -> GradeAttempt:
    return GradeAttempt(
        submission_id=f"hw1:{student}",
        rubric_id="hw1",
        rubric_version=1,
        scores=[] if error else [
            CriterionScore(criterion_id=f"c{i}", points=p) for i, p in enumerate(points)
        ],
        max_points=MAX,
        model="fake",
        prompt_version="fake",
        error=error,
    )


def ungraded(student: str) -> GradeRecord:
    return GradeRecord(submission=_sub(student))


def pending(student: str, *points: float) -> GradeRecord:
    return GradeRecord(submission=_sub(student), latest_attempt=_attempt(student, list(points)))


def pending_error(student: str) -> GradeRecord:
    return GradeRecord(submission=_sub(student), latest_attempt=_attempt(student, [], error="bad"))


def approved(student: str, *points: float) -> GradeRecord:
    a = _attempt(student, list(points))
    d = ReviewDecision(attempt_id=a.id, decision="approved", reviewer="prof")
    return GradeRecord(submission=_sub(student), latest_attempt=a, latest_decision=d)


def overridden(student: str, ai: list[float], override: list[float]) -> GradeRecord:
    a = _attempt(student, ai)
    d = ReviewDecision(
        attempt_id=a.id,
        decision="refuted",
        reviewer="prof",
        comment="adjusted",
        override_scores=[
            CriterionScore(criterion_id=f"c{i}", points=p) for i, p in enumerate(override)
        ],
    )
    return GradeRecord(submission=_sub(student), latest_attempt=a, latest_decision=d)


def refuted(student: str, *points: float) -> GradeRecord:
    a = _attempt(student, list(points))
    d = ReviewDecision(attempt_id=a.id, decision="refuted", reviewer="prof", comment="redo")
    return GradeRecord(submission=_sub(student), latest_attempt=a, latest_decision=d)


def test_empty() -> None:
    m = compute_metrics([], MAX)
    assert m.count == 0 and m.excluded_count == 0
    assert m.lowest is None and m.highest is None and m.average is None
    assert m.lowest_submission_ids == [] and m.highest_submission_ids == []
    assert m.max_possible == MAX


def test_final_scores_only_by_default() -> None:
    records = [
        approved("alice", 40, 40),      # 80
        overridden("bob", [30, 20], [40, 20]),  # override 60, AI 50 ignored
        approved("carol", 50, 40),      # 90
        pending("dave", 10, 0),         # excluded
        refuted("erin", 5, 5),          # excluded
        ungraded("frank"),              # excluded
        pending_error("gina"),          # excluded
    ]
    m = compute_metrics(records, MAX)
    assert m.count == 3
    assert m.excluded_count == 4
    assert m.lowest == 60 and m.lowest_submission_ids == ["hw1:bob"]
    assert m.highest == 90 and m.highest_submission_ids == ["hw1:carol"]
    assert m.average == pytest.approx(230 / 3)
    assert m.included_statuses == [ReviewStatus.APPROVED, ReviewStatus.OVERRIDDEN]


def test_include_pending_adds_provisional_scores() -> None:
    records = [
        approved("alice", 40, 40),   # 80
        pending("dave", 10, 0),      # 10, provisional
        pending_error("gina"),       # still excluded: no score
        refuted("erin", 5, 5),       # still excluded
        ungraded("frank"),           # still excluded
    ]
    m = compute_metrics(records, MAX, include_pending=True)
    assert m.count == 2 and m.excluded_count == 3
    assert m.lowest == 10 and m.lowest_submission_ids == ["hw1:dave"]
    assert m.highest == 80
    assert m.average == pytest.approx(45)
    assert ReviewStatus.PENDING_REVIEW in m.included_statuses


def test_ties_report_every_submission() -> None:
    records = [
        approved("bob", 0.1, 0.2),   # 0.30000000000000004
        approved("alice", 0.3),
        approved("carol", 1.0),
        approved("dave", 0.5, 0.5),
    ]
    m = compute_metrics(records, MAX)
    assert m.lowest_submission_ids == ["hw1:alice", "hw1:bob"]
    assert m.highest_submission_ids == ["hw1:carol", "hw1:dave"]


def test_single_submission_is_lowest_and_highest() -> None:
    m = compute_metrics([approved("alice", 70)], MAX)
    assert m.lowest == m.highest == m.average == 70
    assert m.lowest_submission_ids == m.highest_submission_ids == ["hw1:alice"]


def test_decision_on_older_attempt_counts_as_pending() -> None:
    old = approved("alice", 90)
    new_attempt = _attempt("alice", [20])
    rec = GradeRecord(
        submission=old.submission, latest_attempt=new_attempt, latest_decision=old.latest_decision
    )
    assert compute_metrics([rec], MAX).count == 0
    m = compute_metrics([rec], MAX, include_pending=True)
    assert m.count == 1 and m.average == 20


def test_only_excluded_records() -> None:
    m = compute_metrics([pending("a", 10), ungraded("b")], MAX)
    assert m.count == 0 and m.excluded_count == 2 and m.average is None


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_invalid_max_possible(bad: float) -> None:
    with pytest.raises(ValueError):
        compute_metrics([], bad)


def test_scored_submissions_lists_contributors() -> None:
    records = [approved("alice", 80), pending("bob", 50), overridden("carol", [10], [30])]
    assert scored_submissions(records) == [("hw1:alice", 80), ("hw1:carol", 30)]
    assert scored_submissions(records, include_pending=True) == [
        ("hw1:alice", 80),
        ("hw1:bob", 50),
        ("hw1:carol", 30),
    ]


def test_percent() -> None:
    assert percent(75, 100) == 75
    assert percent(None, 100) is None
    assert percent(10, 0) is None
