"""Edge cases for metrics.py, beyond tests/test_metrics.py."""

from __future__ import annotations

import math
from typing import Optional

import pytest

from ta_agent.metrics import compute_metrics, percent, scored_submissions
from ta_agent.models import (
    CriterionScore,
    GradeAttempt,
    GradeRecord,
    ReviewDecision,
    Submission,
    SubmissionOrigin,
)

MAX = 100.0


def _sub(student: str) -> Submission:
    return Submission(
        id=f"hw1:{student}", assignment_id="hw1", student_id=student,
        origin=SubmissionOrigin(repo_url="https://github.com/c/r", commit_sha="a" * 40),
    )


def _attempt(student: str, points: list[float], error: Optional[str] = None) -> GradeAttempt:
    return GradeAttempt(
        submission_id=f"hw1:{student}", rubric_id="hw1", rubric_version=1,
        scores=[] if error else [
            CriterionScore(criterion_id=f"c{i}", points=p) for i, p in enumerate(points)
        ],
        max_points=MAX, model="fake", prompt_version="fake", error=error,
    )


def approved(student: str, *points: float) -> GradeRecord:
    a = _attempt(student, list(points))
    d = ReviewDecision(attempt_id=a.id, decision="approved", reviewer="prof")
    return GradeRecord(submission=_sub(student), latest_attempt=a, latest_decision=d)


def overridden(student: str, ai: list[float], override: list[float]) -> GradeRecord:
    a = _attempt(student, ai)
    d = ReviewDecision(
        attempt_id=a.id, decision="refuted", reviewer="prof", comment="adjusted",
        override_scores=[CriterionScore(criterion_id=f"c{i}", points=p) for i, p in enumerate(override)],
    )
    return GradeRecord(submission=_sub(student), latest_attempt=a, latest_decision=d)


def pending(student: str, *points: float) -> GradeRecord:
    return GradeRecord(submission=_sub(student), latest_attempt=_attempt(student, list(points)))


def ungraded(student: str) -> GradeRecord:
    return GradeRecord(submission=_sub(student))


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_invalid_max_possible(bad: float) -> None:
    with pytest.raises(ValueError):
        compute_metrics([approved("alice", 50)], bad)


def test_zero_max_possible_accepted() -> None:
    m = compute_metrics([approved("alice", 0)], 0)
    assert m.max_possible == 0
    assert percent(m.average, m.max_possible) is None


def test_percent() -> None:
    assert percent(76.5, 100) == pytest.approx(76.5)
    assert percent(15, 20) == pytest.approx(75)
    assert percent(None, 100) is None


def test_approved_zero_still_counts() -> None:
    m = compute_metrics([approved("alice", 0), approved("bob", 80)], MAX)
    assert m.count == 2
    assert m.lowest == 0 and m.lowest_submission_ids == ["hw1:alice"]
    assert m.average == 40


def test_average_is_exact_with_fractional_scores() -> None:
    records = [approved(f"s{i}", 0.1) for i in range(10)]
    assert compute_metrics(records, MAX).average == 0.1

    m = compute_metrics([approved("a", 10.5), approved("b", 20.5), approved("c", 30.5)], MAX)
    assert m.average == 20.5


def test_override_below_ai_score_is_used() -> None:
    m = compute_metrics([overridden("alice", [90], [35])], MAX)
    assert m.lowest == m.highest == 35


def test_all_records_excluded() -> None:
    m = compute_metrics([pending("a", 10), ungraded("b")], MAX)
    assert m.count == 0 and m.excluded_count == 2
    assert m.lowest is None and m.highest is None and m.average is None


def test_scored_submissions_order_and_pending_flag() -> None:
    records = [approved("zed", 70), pending("amy", 20), overridden("bob", [10], [15])]
    assert scored_submissions(records) == [("hw1:zed", 70), ("hw1:bob", 15)]
    assert scored_submissions(records, include_pending=True) == [
        ("hw1:zed", 70), ("hw1:amy", 20), ("hw1:bob", 15)
    ]
