"""Professor review workflow: approve, refute (optionally overriding scores), regrade.

All state changes are append-only: approving or refuting adds a ReviewDecision
to the latest GradeAttempt, and regrading adds a new GradeAttempt. The review
status is always derived by GradeRecord.status, never stored.

Rules enforced here:
* Only a valid (non-error) attempt can be approved; approving twice is rejected.
* Every refutation needs a comment; it is the guidance for the next regrade.
* Override scores follow the same rubric rules as AI scores and must cover
  every criterion; `build_override_scores` fills untouched criteria from the
  AI attempt so the CLI can accept partial `crit=points` overrides.
* Overrides are validated against the rubric version the attempt was graded with.
* Regrading a final (APPROVED / OVERRIDDEN) or valid pending grade requires force.
* Passing `attempt_id` guards against deciding on an attempt the professor never saw.
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Optional, Union

from ta_agent.interfaces import Grader, GradeStore
from ta_agent.models import (
    Criterion,
    CriterionScore,
    GradeAttempt,
    GradeRecord,
    ReviewDecision,
    ReviewStatus,
    Rubric,
)

_EPS = 1e-9

OverrideValue = Union[float, int, str]


class ReviewError(ValueError):
    """A review action is not allowed or its input is invalid. Safe to show to the user."""


class StaleAttemptError(ReviewError):
    """The attempt the reviewer decided on is no longer the latest one."""


def _fmt(value: float) -> str:
    return f"{value:g}"


# --------------------------------------------------------------------------- #
# Override helpers
# --------------------------------------------------------------------------- #


def _allowed_message(crit: Criterion, points: float) -> str:
    if crit.levels:
        options = ", ".join(f"{lvl.label}={_fmt(lvl.points)}" for lvl in crit.levels)
        return (
            f"criterion {crit.id!r}: {_fmt(points)} points is not allowed; "
            f"choose one of the levels: {options}"
        )
    return (
        f"criterion {crit.id!r}: {_fmt(points)} points is not allowed; use a value from 0 to "
        f"{_fmt(crit.max_points)} in steps of {_fmt(crit.granularity)}"
    )


def _level_label_for(crit: Criterion, points: float) -> Optional[str]:
    for level in crit.levels:
        if abs(level.points - points) < _EPS:
            return level.label
    return None


def resolve_override_value(crit: Criterion, value: OverrideValue) -> tuple[float, Optional[str]]:
    """Turn a number, numeric string or level label into (points, level_label)."""
    if isinstance(value, bool):
        raise ReviewError(f"criterion {crit.id!r}: {value!r} is not a score")
    if isinstance(value, (int, float)):
        points = float(value)
    else:
        text = str(value).strip()
        try:
            points = float(text)
        except ValueError:
            if crit.levels:
                for level in crit.levels:
                    if level.label.casefold() == text.casefold():
                        return float(level.points), level.label
                labels = [lvl.label for lvl in crit.levels]
                raise ReviewError(
                    f"criterion {crit.id!r}: {text!r} is neither a number nor one of the "
                    f"levels {labels}"
                ) from None
            raise ReviewError(f"criterion {crit.id!r}: {text!r} is not a number") from None
    if not math.isfinite(points) or not crit.is_valid_score(points):
        raise ReviewError(_allowed_message(crit, points))
    label = _level_label_for(crit, points) if crit.levels else None
    return points, label


def validate_override_scores(rubric: Rubric, scores: list[CriterionScore]) -> list[CriterionScore]:
    """Check a complete override list against the rubric; return it normalized, in rubric order."""
    problems: list[str] = []
    valid_ids = [c.id for c in rubric.criteria]
    by_id: dict[str, CriterionScore] = {}

    for score in scores:
        cid = score.criterion_id
        if cid not in valid_ids:
            problems.append(f"unknown criterion id {cid!r}; valid ids are {valid_ids}")
            continue
        if cid in by_id:
            problems.append(f"criterion {cid!r} is overridden more than once")
            continue
        crit = rubric.criterion(cid)
        label = (score.level_label or "").strip() or None
        try:
            if crit.levels and label is not None:
                level = next(
                    (lvl for lvl in crit.levels if lvl.label.casefold() == label.casefold()), None
                )
                if level is None:
                    labels = [lvl.label for lvl in crit.levels]
                    raise ReviewError(
                        f"criterion {cid!r}: level {label!r} is not one of {labels}"
                    )
                if abs(level.points - score.points) > _EPS:
                    raise ReviewError(
                        f"criterion {cid!r}: level {level.label!r} is worth "
                        f"{_fmt(level.points)} points, but points={_fmt(score.points)}"
                    )
                points, label = float(level.points), level.label
            else:
                points, label = resolve_override_value(crit, score.points)
        except ReviewError as exc:
            problems.append(str(exc))
            continue
        by_id[cid] = score.model_copy(update={"points": points, "level_label": label})

    missing = [cid for cid in valid_ids if cid not in by_id and cid not in _ids(scores)]
    if missing:
        problems.append(f"missing override scores for criteria {missing}")
    if problems:
        raise ReviewError("invalid override scores:\n" + "\n".join(f"  - {p}" for p in problems))
    return [by_id[cid] for cid in valid_ids]


def _ids(scores: list[CriterionScore]) -> set[str]:
    return {s.criterion_id for s in scores}


def _check_same_rubric(attempt: GradeAttempt, rubric: Rubric) -> None:
    if attempt.rubric_id != rubric.id or attempt.rubric_version != rubric.version:
        raise ReviewError(
            f"attempt {attempt.id} was graded with rubric {attempt.rubric_id!r} "
            f"v{attempt.rubric_version}, but the loaded rubric is {rubric.id!r} "
            f"v{rubric.version}; regrade it with the current rubric before overriding"
        )


def build_override_scores(
    rubric: Rubric,
    attempt: GradeAttempt,
    overrides: Mapping[str, OverrideValue],
) -> list[CriterionScore]:
    """Full override list from a partial {criterion_id: points-or-level-label} mapping.

    Criteria not in `overrides` keep the AI's score. If the attempt has no valid
    scores (grading error), every criterion must be overridden.
    """
    _check_same_rubric(attempt, rubric)
    if not overrides:
        raise ReviewError("no override scores given")
    valid_ids = [c.id for c in rubric.criteria]
    unknown = [cid for cid in overrides if cid not in valid_ids]
    if unknown:
        raise ReviewError(f"unknown criterion ids {unknown}; valid ids are {valid_ids}")

    ai = {s.criterion_id: s for s in attempt.scores} if attempt.is_valid else {}
    out: list[CriterionScore] = []
    missing: list[str] = []
    for crit in rubric.criteria:
        if crit.id in overrides:
            points, label = resolve_override_value(crit, overrides[crit.id])
            prev = ai.get(crit.id)
            before = f"AI awarded {_fmt(prev.points)}" if prev else "no valid AI score"
            out.append(
                CriterionScore(
                    criterion_id=crit.id,
                    points=points,
                    level_label=label,
                    justification=f"Professor override ({before}; now {_fmt(points)}).",
                    evidence=list(prev.evidence) if prev else [],
                )
            )
        elif crit.id in ai:
            out.append(ai[crit.id].model_copy(deep=True))
        else:
            missing.append(crit.id)
    if missing:
        raise ReviewError(
            f"the AI attempt has no valid score for criteria {missing}; "
            "give an override for each of them"
        )
    return out


def parse_override_args(args: Iterable[str]) -> dict[str, str]:
    """Parse CLI `crit=value` pairs (value: points or level label)."""
    result: dict[str, str] = {}
    for arg in args:
        key, sep, value = arg.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise ReviewError(f"invalid override {arg!r}; expected criterion=points or criterion=Level")
        if key in result:
            raise ReviewError(f"criterion {key!r} is overridden more than once")
        result[key] = value
    return result


def needs_grading(record: GradeRecord) -> bool:
    """True if `ta grade` should (re)grade this record without --force."""
    status = record.status
    if status in (ReviewStatus.UNGRADED, ReviewStatus.REFUTED):
        return True
    attempt = record.latest_attempt
    return status == ReviewStatus.PENDING_REVIEW and attempt is not None and not attempt.is_valid


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class ReviewService:
    """Implements the `ReviewService` protocol from interfaces.py."""

    def __init__(self, store: GradeStore, grader: Grader, rubric: Rubric) -> None:
        self.store = store
        self.grader = grader
        self.rubric = rubric

    # ----- read helpers ------------------------------------------------------ #

    def record(self, submission_id: str) -> GradeRecord:
        return self.store.get_record(submission_id)

    def history(self, submission_id: str) -> list[tuple[GradeAttempt, list[ReviewDecision]]]:
        """Every attempt (oldest first) with the decisions made on it."""
        return [
            (attempt, self.store.list_decisions(attempt.id))
            for attempt in self.store.list_attempts(submission_id)
        ]

    # ----- decisions --------------------------------------------------------- #

    def approve(
        self,
        submission_id: str,
        reviewer: str,
        comment: str = "",
        *,
        attempt_id: Optional[str] = None,
    ) -> GradeRecord:
        reviewer = _require_reviewer(reviewer)
        record = self.store.get_record(submission_id)
        attempt = _require_attempt(record, attempt_id)
        if not attempt.is_valid:
            raise ReviewError(
                f"{submission_id}: the latest attempt failed grading ({attempt.error}); "
                "regrade it, or refute it with override scores for every criterion"
            )
        if record.status == ReviewStatus.APPROVED:
            raise ReviewError(f"{submission_id}: the latest attempt is already approved")
        self.store.add_decision(
            ReviewDecision(
                attempt_id=attempt.id,
                decision="approved",
                reviewer=reviewer,
                comment=(comment or "").strip(),
            )
        )
        return self.store.get_record(submission_id)

    def refute(
        self,
        submission_id: str,
        reviewer: str,
        comment: str,
        override_scores: Optional[list[CriterionScore]] = None,
        *,
        attempt_id: Optional[str] = None,
    ) -> GradeRecord:
        reviewer = _require_reviewer(reviewer)
        comment = (comment or "").strip()
        if not comment:
            raise ReviewError(
                "a comment is required to refute a grade; it explains the decision and "
                "guides the regrade"
            )
        record = self.store.get_record(submission_id)
        attempt = _require_attempt(record, attempt_id)
        normalized: Optional[list[CriterionScore]] = None
        if override_scores is not None:
            _check_same_rubric(attempt, self.rubric)
            normalized = validate_override_scores(self.rubric, override_scores)
        self.store.add_decision(
            ReviewDecision(
                attempt_id=attempt.id,
                decision="refuted",
                reviewer=reviewer,
                comment=comment,
                override_scores=normalized,
            )
        )
        return self.store.get_record(submission_id)

    def refute_with_overrides(
        self,
        submission_id: str,
        reviewer: str,
        comment: str,
        overrides: Mapping[str, OverrideValue],
        *,
        attempt_id: Optional[str] = None,
    ) -> GradeRecord:
        """Refute with partial overrides; untouched criteria keep the AI's score."""
        record = self.store.get_record(submission_id)
        attempt = _require_attempt(record, attempt_id)
        scores = build_override_scores(self.rubric, attempt, overrides)
        return self.refute(
            submission_id, reviewer, comment, override_scores=scores, attempt_id=attempt.id
        )

    # ----- regrade ----------------------------------------------------------- #

    def regrade(self, submission_id: str, rubric: Rubric, *, force: bool = False) -> GradeRecord:
        """Create a new attempt (back to PENDING_REVIEW).

        Guidance passed to the grader:
        * REFUTED: the refutation comment;
        * pending error attempt: that attempt's guidance (so a failed regrade
          does not lose the professor's comment);
        * OVERRIDDEN with force: the refutation comment.
        Transport errors from the grader propagate; nothing is stored then.
        """
        record = self.store.get_record(submission_id)
        status = record.status
        attempt = record.latest_attempt
        decision = record.latest_decision
        guidance: Optional[str] = None

        if attempt is None:
            guidance = None
        elif status == ReviewStatus.REFUTED:
            guidance = decision.comment if decision else None
        elif status == ReviewStatus.PENDING_REVIEW and not attempt.is_valid:
            guidance = attempt.regrade_guidance
        elif not force:
            raise ReviewError(
                f"{submission_id} is {status.value}; regrading would replace it with a new "
                "pending grade. Use force to regrade anyway"
            )
        elif status == ReviewStatus.OVERRIDDEN:
            guidance = decision.comment if decision else None

        submission = self.store.get_submission(submission_id)
        new_attempt = self.grader.grade(submission, rubric, guidance or None)
        self.store.add_attempt(new_attempt)
        return self.store.get_record(submission_id)


def _require_reviewer(reviewer: str) -> str:
    reviewer = (reviewer or "").strip()
    if not reviewer:
        raise ReviewError("reviewer is required")
    return reviewer


def _require_attempt(record: GradeRecord, attempt_id: Optional[str]) -> GradeAttempt:
    attempt = record.latest_attempt
    if attempt is None:
        raise ReviewError(f"{record.submission.id} has not been graded yet")
    if attempt_id is not None and attempt_id != attempt.id:
        raise StaleAttemptError(
            f"{record.submission.id}: attempt {attempt_id} is no longer the latest "
            f"(latest is {attempt.id}); review the latest attempt first"
        )
    return attempt
