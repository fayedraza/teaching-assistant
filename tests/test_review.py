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
    build_override_scores,
    needs_grading,
    parse_override_args,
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
    rubric: Rubric,
    points: tuple[float, float] = (40, 4),
    error: Optional[str] = None,
    guidance: Optional[str] = None,
) -> GradeAttempt:
    labels = {40: "Excellent", 15: "Partial", 0: "Missing"}
    scores = [] if error else [
        CriterionScore(criterion_id="correctness", points=points[0],
                       level_label=labels[points[0]], justification="ok",
                       evidence=["sort.py:1-3"]),
        CriterionScore(criterion_id="testing", points=points[1], justification="few tests",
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

    def grade(self, submission: Submission, rubric: Rubric, guidance: Optional[str] = None):
        self.calls.append(guidance)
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


# ----- approve ------------------------------------------------------------- #

def test_approve_pending(svc: ReviewService) -> None:
    rec = svc.approve(SID, "prof", "looks right")
    assert rec.status == ReviewStatus.APPROVED
    assert rec.final_score == 44


def test_approve_twice_rejected(svc: ReviewService) -> None:
    svc.approve(SID, "prof")
    with pytest.raises(ReviewError, match="already approved"):
        svc.approve(SID, "prof")


def test_approve_ungraded_rejected(store: FakeStore, svc: ReviewService) -> None:
    store.attempts.clear()
    with pytest.raises(ReviewError, match="not been graded"):
        svc.approve(SID, "prof")


def test_approve_error_attempt_rejected(store: FakeStore, svc: ReviewService, rubric) -> None:
    store.add_attempt(make_attempt(rubric, error="bad"))
    with pytest.raises(ReviewError, match="failed grading"):
        svc.approve(SID, "prof")


def test_stale_attempt_id(svc: ReviewService) -> None:
    with pytest.raises(StaleAttemptError):
        svc.approve(SID, "prof", attempt_id="not-the-latest")


def test_reviewer_required(svc: ReviewService) -> None:
    with pytest.raises(ReviewError, match="reviewer"):
        svc.approve(SID, "  ")


# ----- refute -------------------------------------------------------------- #

def test_refute_requires_comment(svc: ReviewService) -> None:
    with pytest.raises(ReviewError, match="comment is required"):
        svc.refute(SID, "prof", "  ")


def test_refute_without_override(svc: ReviewService) -> None:
    rec = svc.refute(SID, "prof", "Testing is too generous")
    assert rec.status == ReviewStatus.REFUTED
    assert rec.final_score is None
    assert needs_grading(rec)


def test_partial_override_keeps_ai_scores(svc: ReviewService) -> None:
    rec = svc.refute_with_overrides(SID, "prof", "Tests are better than that", {"testing": "10"})
    assert rec.status == ReviewStatus.OVERRIDDEN
    assert rec.final_score == 50
    scores = rec.latest_decision.override_scores
    assert scores[0].criterion_id == "correctness" and scores[0].points == 40
    assert scores[0].justification == "ok"
    assert scores[1].points == 10
    assert "AI awarded 4" in scores[1].justification
    assert scores[1].evidence == ["test_sort.py:2"]


def test_override_by_level_label(svc: ReviewService) -> None:
    rec = svc.refute_with_overrides(SID, "prof", "Edge cases fail", {"correctness": "partial"})
    assert rec.latest_decision.override_scores[0].level_label == "Partial"
    assert rec.final_score == 19


@pytest.mark.parametrize(
    "overrides,fragment",
    [
        ({"correctness": 30}, "choose one of the levels"),
        ({"correctness": "Great"}, "neither a number"),
        ({"testing": 4.5}, "steps of 1"),
        ({"testing": 25}, "from 0 to 20"),
        ({"testing": "lots"}, "not a number"),
        ({"style": 3}, "unknown criterion"),
        ({}, "no override"),
    ],
)
def test_invalid_overrides(svc: ReviewService, overrides, fragment: str) -> None:
    with pytest.raises(ReviewError, match=fragment):
        svc.refute_with_overrides(SID, "prof", "c", overrides)


def test_direct_override_must_be_complete(svc: ReviewService) -> None:
    with pytest.raises(ReviewError, match="missing override"):
        svc.refute(SID, "prof", "c", override_scores=[CriterionScore(criterion_id="testing", points=5)])


def test_direct_override_label_mismatch(svc: ReviewService) -> None:
    scores = [
        CriterionScore(criterion_id="correctness", points=15, level_label="Excellent"),
        CriterionScore(criterion_id="testing", points=5),
    ]
    with pytest.raises(ReviewError, match="worth 40 points"):
        svc.refute(SID, "prof", "c", override_scores=scores)


def test_override_error_attempt_needs_every_criterion(
    store: FakeStore, svc: ReviewService, rubric: Rubric
) -> None:
    store.add_attempt(make_attempt(rubric, error="bad"))
    with pytest.raises(ReviewError, match="correctness"):
        svc.refute_with_overrides(SID, "prof", "graded by hand", {"testing": 5})
    rec = svc.refute_with_overrides(
        SID, "prof", "graded by hand", {"testing": 5, "correctness": "Missing"}
    )
    assert rec.status == ReviewStatus.OVERRIDDEN and rec.final_score == 5


def test_override_rejects_other_rubric_version(store: FakeStore, grader, rubric: Rubric) -> None:
    svc = ReviewService(store, grader, rubric.model_copy(update={"version": 2}))
    with pytest.raises(ReviewError, match="v1"):
        svc.refute_with_overrides(SID, "prof", "c", {"testing": 5})


def test_decisions_can_change(svc: ReviewService) -> None:
    svc.approve(SID, "prof")
    assert svc.refute_with_overrides(SID, "prof", "On reflection", {"testing": 8}).final_score == 48
    rec = svc.approve(SID, "prof", "AI was right after all")
    assert rec.status == ReviewStatus.APPROVED and rec.final_score == 44
    attempts = svc.history(SID)
    assert len(attempts) == 1 and len(attempts[0][1]) == 3


# ----- regrade ------------------------------------------------------------- #

def test_regrade_after_refute_uses_comment(svc: ReviewService, grader: FakeGrader, rubric) -> None:
    svc.refute(SID, "prof", "Count the README complexity analysis")
    rec = svc.regrade(SID, rubric)
    assert grader.calls == ["Count the README complexity analysis"]
    assert rec.status == ReviewStatus.PENDING_REVIEW
    assert rec.latest_attempt.regrade_guidance == "Count the README complexity analysis"


@pytest.mark.parametrize("action", ["pending", "approved", "overridden"])
def test_regrade_final_or_pending_needs_force(svc: ReviewService, grader, rubric, action) -> None:
    if action == "approved":
        svc.approve(SID, "prof")
    elif action == "overridden":
        svc.refute_with_overrides(SID, "prof", "Tests deserve 10", {"testing": 10})
    with pytest.raises(ReviewError, match="force"):
        svc.regrade(SID, rubric)
    rec = svc.regrade(SID, rubric, force=True)
    assert rec.status == ReviewStatus.PENDING_REVIEW
    assert grader.calls[-1] == ("Tests deserve 10" if action == "overridden" else None)


def test_failed_regrade_keeps_guidance(svc: ReviewService, grader: FakeGrader, rubric) -> None:
    svc.refute(SID, "prof", "Be stricter on tests")
    grader.fail = True
    rec = svc.regrade(SID, rubric)
    assert rec.status == ReviewStatus.PENDING_REVIEW and not rec.latest_attempt.is_valid
    assert needs_grading(rec)
    grader.fail = False
    svc.regrade(SID, rubric)
    assert grader.calls == ["Be stricter on tests", "Be stricter on tests"]


def test_needs_grading(store: FakeStore, svc: ReviewService) -> None:
    assert not needs_grading(svc.record(SID))
    store.attempts.clear()
    assert needs_grading(svc.record(SID))


# ----- helpers ------------------------------------------------------------- #

def test_parse_override_args() -> None:
    assert parse_override_args(["testing=8", " correctness = Good "]) == {
        "testing": "8",
        "correctness": "Good",
    }
    with pytest.raises(ReviewError):
        parse_override_args(["testing"])
    with pytest.raises(ReviewError):
        parse_override_args(["testing=1", "testing=2"])


def test_build_override_scores_does_not_mutate_attempt(rubric: Rubric) -> None:
    attempt = make_attempt(rubric)
    build_override_scores(rubric, attempt, {"testing": 9})
    assert attempt.scores[1].points == 4
