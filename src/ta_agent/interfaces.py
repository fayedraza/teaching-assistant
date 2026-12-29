"""Component interfaces. Implementations live in sources/, llm/, grader.py,
store.py, review.py and metrics.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, Protocol

from ta_agent.models import (
    CriterionScore,
    GradeAttempt,
    GradeRecord,
    Metrics,
    ReviewDecision,
    ReviewStatus,
    Rubric,
    Submission,
)


class SubmissionSource(Protocol):
    """Discovers and loads submissions from GitHub (monorepo or classroom layout)."""

    def list_submissions(self, assignment_id: str) -> list[Submission]:
        """Fetch/pull latest code and return one Submission per student,
        with files filtered by include/exclude globs and size limits."""
        ...


class RubricLoader(Protocol):
    def load(self, path: Path) -> Rubric:
        """Parse and validate a rubric YAML file. Raises ValueError on invalid rubric."""
        ...


class LLMClient(Protocol):
    model: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return a JSON object conforming to `schema`. May raise on transport errors."""
        ...


class Grader(Protocol):
    prompt_version: str

    def grade(
        self,
        submission: Submission,
        rubric: Rubric,
        guidance: Optional[str] = None,
    ) -> GradeAttempt:
        """Grade one submission. Validates every criterion score against the rubric,
        retries once on invalid output, and returns an attempt with `error` set
        if it still fails. Never raises for bad LLM output."""
        ...


class GradeStore(Protocol):
    def upsert_submission(self, submission: Submission) -> None: ...
    def get_submission(self, submission_id: str) -> Submission: ...

    def add_attempt(self, attempt: GradeAttempt) -> None: ...
    def list_attempts(self, submission_id: str) -> list[GradeAttempt]: ...

    def add_decision(self, decision: ReviewDecision) -> None: ...
    def list_decisions(self, attempt_id: str) -> list[ReviewDecision]: ...

    def get_record(self, submission_id: str) -> GradeRecord: ...
    def list_records(
        self,
        assignment_id: str,
        statuses: Optional[Iterable[ReviewStatus]] = None,
    ) -> list[GradeRecord]: ...


class ReviewService(Protocol):
    def approve(self, submission_id: str, reviewer: str, comment: str = "") -> GradeRecord:
        """Approve the latest valid attempt. Errors if there is none."""
        ...

    def refute(
        self,
        submission_id: str,
        reviewer: str,
        comment: str,
        override_scores: Optional[list[CriterionScore]] = None,
    ) -> GradeRecord:
        """Refute the latest attempt. With override_scores (validated against the
        rubric, all criteria required) the submission becomes OVERRIDDEN;
        otherwise it becomes REFUTED and is eligible for regrade."""
        ...

    def regrade(self, submission_id: str, rubric: Rubric) -> GradeRecord:
        """Create a new attempt, passing the last refutation comment as guidance."""
        ...


class MetricsFn(Protocol):
    def __call__(
        self,
        records: list[GradeRecord],
        max_possible: float,
        include_pending: bool = False,
    ) -> Metrics:
        """Lowest/highest/average over final scores (APPROVED, OVERRIDDEN);
        with include_pending, PENDING_REVIEW provisional scores are included too."""
        ...
