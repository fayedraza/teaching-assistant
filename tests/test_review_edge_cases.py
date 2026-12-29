"""Edge cases for the approval workflow (review.py), beyond tests/test_review.py."""

from __future__ import annotations

from typing import Iterable, Optional

import pytest

from ta_agent.models import (
    Criterion,
    CriterionScore,
    GradeAttempt,
    GradeRecord,
    ReviewDecision,
    ReviewStatus,
    Rubric,
    RubricLevel,
    Submission,
    SubmissionOrigin,
)
from ta_agent.review import (
    ReviewError,
    ReviewService,
    StaleAttemptError,
    needs_grading,
    validate_override_scores,
)

SID = "hw1:alice"


class FakeStore:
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


def make_attempt(
    rubric: Rubric, error: Optional[str] = None, guidance: Optional[str] = None
) -> GradeAttempt:
    scores = [] if error else [
        CriterionScore(criterion_id="correctness", points=40, level_label="Excellent",
                       justification="ok", evidence=["sort.py:1-3"]),
        CriterionScore(criterion_id="testing", points=4, justification="few tests",
                       evidence=["test_sort.py:2"]),
    ]
    return GradeAttempt(
        submission_id=SID, rubric_id=rubric.id, rubric_version=rubric.version, scores=scores,
        max_points=rubric.total_points, model="fake", prompt_version="fake",
        regrade_guidance=guidance, error=error,
    )


class FakeGrader:
    prompt_version = "fake"

    def __init__(self) -> None:
        self.calls: list[Optional[str]] = []
        self.fail = False
        self.raise_exc: Optional[Exception] = None

    def grade(self, submission: Submission, rubric: Rubric, guidance: Optional[str] = None):
        self.calls.append(guidance)
        if self.raise_exc is not None:
            raise self.raise_exc
        return make_attempt(rubric, error="bad output" if self.fail else None, guidance=guidance)


@pytest.fixture
def rubric() -> Rubric:
    return Rubric(
        id="hw1", version=1, title="Sorting",
        criteria=[
            Criterion(id="correctness", name="Correctness", description="d", max_points=40,
                      levels=[RubricLevel(label="Excellent", points=40, descriptor="a"),
                              RubricLevel(label="Partial", points=15, descriptor="b"),
                              RubricLevel(label="Missing", points=0, descriptor="c")]),
            Criterion(id="testing", name="Testing", description="d", max_points=20, granularity=1),
        ],
    )


@pytest.fixture
def store(rubric: Rubric) -> FakeStore:
    s = FakeStore()
    s.upsert_submission(Submission(
        id=SID, assignment_id="hw1", student_id="alice",
        origin=SubmissionOrigin(repo_url="https://github.com/c/r", commit_sha="a" * 40),
    ))
    s.add_attempt(make_attempt(rubric))
    return s


@pytest.fixture
def grader() -> FakeGrader:
    return FakeGrader()


@pytest.fixture
def svc(store: FakeStore, grader: FakeGrader, rubric: Rubric) -> ReviewService:
    return ReviewService(store, grader, rubric)


# ----- regrade ------------------------------------------------------------- #

def test_first_grade_of_ungraded_has_no_guidance(store, svc, grader, rubric) -> None:
    store.attempts.clear()
    rec = svc.regrade(SID, rubric)
    assert grader.calls == [None]
    assert rec.status == ReviewStatus.PENDING_REVIEW
    assert rec.latest_attempt.regrade_guidance is None


def test_transport_error_during_regrade_stores_nothing(store, svc, grader, rubric) -> None:
    svc.refute(SID, "prof", "redo")
    grader.raise_exc = ConnectionError("LLM down")
    with pytest.raises(ConnectionError):
        svc.regrade(SID, rubric)
    assert len(store.list_attempts(SID)) == 1
    assert svc.record(SID).status == ReviewStatus.REFUTED


def test_refuted_error_attempt_regrade_uses_comment(store, svc, grader, rubric) -> None:
    store.add_attempt(make_attempt(rubric, error="bad"))
    rec = svc.refute(SID, "prof", "Grade the README analysis too")
    assert rec.status == ReviewStatus.REFUTED
    svc.regrade(SID, rubric)
    assert grader.calls == ["Grade the README analysis too"]


def test_force_on_refuted_still_passes_comment(svc, grader, rubric) -> None:
    svc.refute(SID, "prof", "Be stricter")
    svc.regrade(SID, rubric, force=True)
    assert grader.calls == ["Be stricter"]


def test_approval_does_not_carry_over_to_forced_regrade(svc, rubric) -> None:
    old_id = svc.approve(SID, "prof").latest_attempt.id
    rec = svc.regrade(SID, rubric, force=True)
    assert rec.status == ReviewStatus.PENDING_REVIEW
    assert rec.final_score is None
    with pytest.raises(StaleAttemptError):
        svc.approve(SID, "prof", attempt_id=old_id)
    assert svc.approve(SID, "prof", attempt_id=rec.latest_attempt.id).status == ReviewStatus.APPROVED


def test_history_is_append_only(svc, rubric) -> None:
    svc.approve(SID, "prof")
    svc.regrade(SID, rubric, force=True)
    history = svc.history(SID)
    assert len(history) == 2
    assert [d.decision for d in history[0][1]] == ["approved"]
    assert history[1][1] == []


# ----- refute / approve input handling ------------------------------------ #

def test_refute_stale_attempt_id(svc) -> None:
    with pytest.raises(StaleAttemptError):
        svc.refute(SID, "prof", "c", attempt_id="old")
    with pytest.raises(StaleAttemptError):
        svc.refute_with_overrides(SID, "prof", "c", {"testing": 5}, attempt_id="old")


def test_comment_and_reviewer_are_trimmed(svc) -> None:
    rec = svc.refute(SID, "  prof  ", "  Too generous  ")
    assert rec.latest_decision.comment == "Too generous"
    assert rec.latest_decision.reviewer == "prof"
    rec = svc.approve(SID, "prof", "  fine  ")
    assert rec.latest_decision.comment == "fine"


# ----- overrides ----------------------------------------------------------- #

def test_level_override_by_numeric_string(svc) -> None:
    rec = svc.refute_with_overrides(SID, "prof", "Edge cases fail", {"correctness": "15"})
    assert rec.latest_decision.override_scores[0].level_label == "Partial"
    assert rec.final_score == 19


@pytest.mark.parametrize(
    "value,fragment",
    [(True, "not a score"), (float("nan"), "not allowed"), (-1, "from 0 to 20")],
)
def test_odd_override_values_rejected(svc, value, fragment) -> None:
    with pytest.raises(ReviewError, match=fragment):
        svc.refute_with_overrides(SID, "prof", "c", {"testing": value})


def test_direct_override_reordered_and_labelled(svc) -> None:
    rec = svc.refute(SID, "prof", "c", override_scores=[
        CriterionScore(criterion_id="testing", points=5),
        CriterionScore(criterion_id="correctness", points=15),
    ])
    scores = rec.latest_decision.override_scores
    assert [s.criterion_id for s in scores] == ["correctness", "testing"]
    assert scores[0].level_label == "Partial"
    assert rec.final_score == 20


def test_validate_override_duplicates_and_unknown(rubric) -> None:
    with pytest.raises(ReviewError) as excinfo:
        validate_override_scores(rubric, [
            CriterionScore(criterion_id="testing", points=5),
            CriterionScore(criterion_id="testing", points=6),
            CriterionScore(criterion_id="correctness", points=0),
            CriterionScore(criterion_id="style", points=1),
        ])
    message = str(excinfo.value)
    assert "more than once" in message and "unknown criterion id 'style'" in message


def test_hand_grade_error_attempt_with_full_list(store, svc, rubric) -> None:
    store.add_attempt(make_attempt(rubric, error="bad"))
    rec = svc.refute(SID, "prof", "graded by hand", override_scores=[
        CriterionScore(criterion_id="correctness", points=40),
        CriterionScore(criterion_id="testing", points=12),
    ])
    assert rec.status == ReviewStatus.OVERRIDDEN and rec.final_score == 52


# ----- needs_grading -------------------------------------------------------- #

def test_needs_grading_by_status(svc) -> None:
    assert not needs_grading(svc.approve(SID, "prof"))
    assert not needs_grading(svc.refute_with_overrides(SID, "prof", "c", {"testing": 6}))
    assert needs_grading(svc.refute(SID, "prof", "redo"))
