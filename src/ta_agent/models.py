"""Core data model for the TA grading agent.

Grades are stored as immutable attempts; professor reviews are separate
decisions attached to an attempt. Review status is derived, never stored.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid4().hex


# --------------------------------------------------------------------------- #
# Rubric
# --------------------------------------------------------------------------- #


class RubricLevel(BaseModel):
    label: str
    points: float = Field(ge=0)
    descriptor: str


class Criterion(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_\-]+$")
    name: str
    description: str
    max_points: float = Field(gt=0)
    levels: list[RubricLevel] = Field(default_factory=list)
    granularity: float = Field(default=0.5, gt=0)

    @model_validator(mode="after")
    def _levels_within_max(self) -> "Criterion":
        for level in self.levels:
            if level.points > self.max_points:
                raise ValueError(
                    f"criterion '{self.id}': level '{level.label}' has {level.points} "
                    f"points, above max_points {self.max_points}"
                )
        return self

    def is_valid_score(self, points: float) -> bool:
        if points < 0 or points > self.max_points:
            return False
        if self.levels:
            return any(abs(points - lvl.points) < 1e-9 for lvl in self.levels)
        steps = points / self.granularity
        return abs(steps - round(steps)) < 1e-9


class Rubric(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_\-]+$")
    version: int = Field(ge=1)
    title: str
    description: str = ""
    grading_instructions: str = ""
    criteria: list[Criterion] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_criterion_ids(self) -> "Rubric":
        ids = [c.id for c in self.criteria]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate criterion ids: {sorted(dupes)}")
        return self

    @property
    def total_points(self) -> float:
        return sum(c.max_points for c in self.criteria)

    def criterion(self, criterion_id: str) -> Criterion:
        for c in self.criteria:
            if c.id == criterion_id:
                return c
        raise KeyError(criterion_id)


# --------------------------------------------------------------------------- #
# Submission
# --------------------------------------------------------------------------- #


class SubmissionFile(BaseModel):
    path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    content: Optional[str] = None  # None for skipped/binary files
    truncated: bool = False


class SubmissionOrigin(BaseModel):
    repo_url: str
    commit_sha: str
    path: str = ""  # sub-directory within the repo ("" = repo root)


class Submission(BaseModel):
    id: str  # "<assignment_id>:<student_id>"
    assignment_id: str
    student_id: str
    student_name: Optional[str] = None
    origin: SubmissionOrigin
    files: list[SubmissionFile] = Field(default_factory=list)
    fetched_at: datetime = Field(default_factory=utcnow)

    @staticmethod
    def make_id(assignment_id: str, student_id: str) -> str:
        return f"{assignment_id}:{student_id}"


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #


class CriterionScore(BaseModel):
    criterion_id: str
    points: float = Field(ge=0)
    level_label: Optional[str] = None
    justification: str = ""
    evidence: list[str] = Field(default_factory=list)  # e.g. "src/main.py:10-24"


class GradeAttempt(BaseModel):
    id: str = Field(default_factory=new_id)
    submission_id: str
    rubric_id: str
    rubric_version: int
    scores: list[CriterionScore] = Field(default_factory=list)
    max_points: float
    overall_feedback: str = ""
    model: str
    prompt_version: str
    regrade_guidance: Optional[str] = None  # professor comment fed into a regrade
    error: Optional[str] = None  # set when the LLM output failed validation
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def total_points(self) -> float:
        return sum(s.points for s in self.scores)

    @property
    def is_valid(self) -> bool:
        return self.error is None


# --------------------------------------------------------------------------- #
# Review
# --------------------------------------------------------------------------- #


class ReviewStatus(str, Enum):
    UNGRADED = "ungraded"
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REFUTED = "refuted"
    OVERRIDDEN = "overridden"


class ReviewDecision(BaseModel):
    id: str = Field(default_factory=new_id)
    attempt_id: str
    decision: Literal["approved", "refuted"]
    reviewer: str
    comment: str = ""
    override_scores: Optional[list[CriterionScore]] = None
    created_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _override_only_on_refute(self) -> "ReviewDecision":
        if self.override_scores is not None and self.decision != "refuted":
            raise ValueError("override_scores are only allowed on a refuted decision")
        return self


class GradeRecord(BaseModel):
    """Derived view: one submission with its latest attempt and decision."""

    submission: Submission
    latest_attempt: Optional[GradeAttempt] = None
    latest_decision: Optional[ReviewDecision] = None

    @property
    def status(self) -> ReviewStatus:
        if self.latest_attempt is None:
            return ReviewStatus.UNGRADED
        d = self.latest_decision
        if d is None or d.attempt_id != self.latest_attempt.id:
            return ReviewStatus.PENDING_REVIEW
        if d.decision == "approved":
            return ReviewStatus.APPROVED
        if d.override_scores is not None:
            return ReviewStatus.OVERRIDDEN
        return ReviewStatus.REFUTED

    @property
    def provisional_score(self) -> Optional[float]:
        a = self.latest_attempt
        return a.total_points if a is not None and a.is_valid else None

    @property
    def final_score(self) -> Optional[float]:
        status = self.status
        if status == ReviewStatus.APPROVED:
            return self.latest_attempt.total_points  # type: ignore[union-attr]
        if status == ReviewStatus.OVERRIDDEN:
            return sum(s.points for s in self.latest_decision.override_scores)  # type: ignore[union-attr]
        return None


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


class Metrics(BaseModel):
    count: int
    excluded_count: int
    max_possible: float
    lowest: Optional[float] = None
    highest: Optional[float] = None
    average: Optional[float] = None
    lowest_submission_ids: list[str] = Field(default_factory=list)
    highest_submission_ids: list[str] = Field(default_factory=list)
    included_statuses: list[ReviewStatus] = Field(default_factory=list)
