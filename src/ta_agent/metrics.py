"""Lowest / highest / average score across graded submissions.

Pure functions over GradeRecord: no store, grader or LLM needed.

By default only *final* scores count, i.e. submissions the professor has
APPROVED (AI total) or OVERRIDDEN (professor's override total). With
include_pending=True, provisional AI totals of PENDING_REVIEW submissions
(valid attempts only) are included as a preview. REFUTED and UNGRADED
submissions, and attempts that failed grading, never contribute a score.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

from ta_agent.models import GradeRecord, Metrics, ReviewStatus

_EPS = 1e-9

FINAL_STATUSES: tuple[ReviewStatus, ...] = (ReviewStatus.APPROVED, ReviewStatus.OVERRIDDEN)


def included_statuses(include_pending: bool = False) -> list[ReviewStatus]:
    """Statuses whose scores are eligible for metrics."""
    statuses = list(FINAL_STATUSES)
    if include_pending:
        statuses.append(ReviewStatus.PENDING_REVIEW)
    return statuses


def score_for_metrics(record: GradeRecord, include_pending: bool = False) -> Optional[float]:
    """The score this record contributes to metrics, or None if it is excluded."""
    status = record.status
    if status in FINAL_STATUSES:
        return record.final_score
    if include_pending and status == ReviewStatus.PENDING_REVIEW:
        return record.provisional_score  # None for an attempt that failed grading
    return None


def scored_submissions(
    records: Iterable[GradeRecord], include_pending: bool = False
) -> list[tuple[str, float]]:
    """(submission_id, score) for every record that contributes to metrics, in input order."""
    out: list[tuple[str, float]] = []
    for record in records:
        score = score_for_metrics(record, include_pending)
        if score is not None:
            out.append((record.submission.id, score))
    return out


def compute_metrics(
    records: list[GradeRecord],
    max_possible: float,
    include_pending: bool = False,
) -> Metrics:
    """Lowest, highest and average score; see the module docstring for what is included.

    `max_possible` is normally `rubric.total_points`; it is echoed in the result
    so callers can show percentages next to raw points.
    """
    if not math.isfinite(max_possible) or max_possible < 0:
        raise ValueError(f"max_possible must be a non-negative number, got {max_possible!r}")

    records = list(records)
    scored = scored_submissions(records, include_pending)
    statuses = included_statuses(include_pending)
    excluded = len(records) - len(scored)

    if not scored:
        return Metrics(
            count=0,
            excluded_count=excluded,
            max_possible=max_possible,
            included_statuses=statuses,
        )

    values = [score for _, score in scored]
    lowest = min(values)
    highest = max(values)
    average = math.fsum(values) / len(values)

    return Metrics(
        count=len(scored),
        excluded_count=excluded,
        max_possible=max_possible,
        lowest=lowest,
        highest=highest,
        average=average,
        lowest_submission_ids=sorted(sid for sid, s in scored if abs(s - lowest) <= _EPS),
        highest_submission_ids=sorted(sid for sid, s in scored if abs(s - highest) <= _EPS),
        included_statuses=statuses,
    )


def percent(value: Optional[float], max_possible: float) -> Optional[float]:
    """value as a percentage of max_possible (None if either is unusable)."""
    if value is None or max_possible <= 0:
        return None
    return 100.0 * value / max_possible
