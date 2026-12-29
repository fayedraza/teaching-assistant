"""Sample rubric + expected scoring cases for the rubric loader and LLMGrader.

A scripted fake LLM stands in for the model; no API key or network is needed.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Optional

import pytest

from ta_agent.grader import LLMGrader, LLMOutputError, build_user_prompt, validate_response
from ta_agent.models import Rubric, Submission, SubmissionFile, SubmissionOrigin
from ta_agent.rubric_loader import load_rubric, parse_rubric

SAMPLE_RUBRIC = """\
id: hw1-sorting
version: 3
title: Sorting
grading_instructions: |
  Grade only what is present in the files.
criteria:
  - id: correctness
    name: Correctness
    description: Sorts any list of integers.
    max_points: 50
    levels:
      - {label: Excellent, points: 50, descriptor: Correct on all inputs.}
      - {label: Partial, points: 25, descriptor: Correct on common inputs only.}
      - {label: Missing, points: 0, descriptor: Missing or wrong.}
  - id: testing
    name: Testing
    description: Has meaningful tests.
    max_points: 30
    granularity: 1
  - id: style
    name: Style
    description: Readable code.
    max_points: 20
"""

BOUNDARY_RE = re.compile(r"SUBMISSION-FILE-[0-9A-F]{16}")


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def rubric() -> Rubric:
    return parse_rubric(SAMPLE_RUBRIC, source="sample.yaml")


def _submission(student: str = "alice", sort_sha: str = "1" * 64) -> Submission:
    return Submission(
        id=f"hw1:{student}",
        assignment_id="hw1",
        student_id=student,
        student_name=student.title() + " Example",
        origin=SubmissionOrigin(
            repo_url=f"https://github.com/course/hw1-{student}",
            commit_sha="a" * 40,
            path=f"submissions/{student}",
        ),
        files=[
            SubmissionFile(
                path="sort.py",
                sha256=sort_sha,
                size_bytes=50,
                content="def sort(x):\n    out = sorted(x)\n    return out\n",
            ),
            SubmissionFile(
                path="test_sort.py",
                sha256="2" * 64,
                size_bytes=40,
                content="def test_sort():\n    assert sort([2, 1]) == [1, 2]\n",
            ),
            SubmissionFile(path="data.bin", sha256="3" * 64, size_bytes=4, content=None),
        ],
    )


@pytest.fixture
def submission() -> Submission:
    return _submission()


class FakeLLM:
    model = "fake-model"

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str, dict]] = []

    def complete_json(self, system: str, user: str, schema: dict) -> Any:
        self.calls.append((system, user, schema))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return copy.deepcopy(reply)


def make_reply(
    correctness: tuple[Optional[str], float] = ("Excellent", 50),
    testing: float = 20,
    style: float = 15.5,
    evidence: bool = True,
) -> dict:
    label, points = correctness
    return {
        "scores": [
            {
                "criterion_id": "correctness",
                "justification": "Uses sorted(); correct for integer lists.",
                "evidence": ["sort.py:1-3"] if evidence else [],
                "level_label": label,
                "points": points,
            },
            {
                "criterion_id": "testing",
                "justification": "One test with a real assertion.",
                "evidence": ["test_sort.py:1-2"] if evidence else [],
                "level_label": None,
                "points": testing,
            },
            {
                "criterion_id": "style",
                "justification": "Short and readable.",
                "evidence": ["sort.py:2"] if evidence else [],
                "level_label": None,
                "points": style,
            },
        ],
        "overall_feedback": "Correct solution; add edge-case tests.",
    }


# --------------------------------------------------------------------------- #
# sample rubric
# --------------------------------------------------------------------------- #


def test_sample_rubric_parses(rubric: Rubric) -> None:
    assert rubric.total_points == 100
    assert [c.id for c in rubric.criteria] == ["correctness", "testing", "style"]
    assert rubric.criterion("style").granularity == 0.5
    assert rubric.criterion("testing").levels == []


# --------------------------------------------------------------------------- #
# expected scoring cases (through the real grader)
# --------------------------------------------------------------------------- #

VALID_CASES = [
    pytest.param(dict(correctness=("Excellent", 50), testing=30, style=20), 100, "Excellent",
                 id="full-marks"),
    pytest.param(dict(correctness=("Missing", 0), testing=0, style=0, evidence=False), 0,
                 "Missing", id="zero-without-evidence"),
    pytest.param(dict(correctness=("Partial", 25), testing=12, style=7.5), 44.5, "Partial",
                 id="half-points"),
    pytest.param(dict(correctness=("partial", 25), testing=12, style=7.5), 44.5, "Partial",
                 id="label-case-insensitive"),
    pytest.param(dict(correctness=(" Partial ", 25), testing=12, style=7.5), 44.5, "Partial",
                 id="label-whitespace"),
    pytest.param(dict(correctness=(None, 25), testing=12, style=7.5), 44.5, "Partial",
                 id="label-inferred-from-points"),
    pytest.param(dict(correctness=("Excellent", 50), testing=11.9999999999, style=7.4999999999),
                 69.5, "Excellent", id="float-noise-snapped"),
]


@pytest.mark.parametrize("kwargs,total,label", VALID_CASES)
def test_valid_scoring_cases(
    rubric: Rubric, submission: Submission, kwargs: dict, total: float, label: str
) -> None:
    llm = FakeLLM([make_reply(**kwargs)])
    attempt = LLMGrader(llm, max_retries=0).grade(submission, rubric)

    assert attempt.is_valid, attempt.error
    assert attempt.total_points == pytest.approx(total)
    assert attempt.max_points == 100
    assert attempt.scores[0].level_label == label
    assert [s.criterion_id for s in attempt.scores] == ["correctness", "testing", "style"]
    assert len(llm.calls) == 1


INVALID_CASES = [
    pytest.param(dict(correctness=("Excellent", 25)), "worth 50 points", id="level-points-mismatch"),
    pytest.param(dict(correctness=("Great", 50)), "not one of", id="unknown-level"),
    pytest.param(dict(correctness=(None, 20)), "level_label is required", id="no-label-no-match"),
    pytest.param(dict(style=7.25), "steps of 0.5", id="off-default-step"),
    pytest.param(dict(testing=4.5), "steps of 1", id="off-integer-step"),
    pytest.param(dict(testing=31), "from 0 to 30", id="above-max"),
    pytest.param(dict(style=-1), "points=-1 is not allowed", id="negative"),
]


@pytest.mark.parametrize("kwargs,fragment", INVALID_CASES)
def test_invalid_scoring_cases(
    rubric: Rubric, submission: Submission, kwargs: dict, fragment: str
) -> None:
    llm = FakeLLM([make_reply(**kwargs)])
    attempt = LLMGrader(llm, max_retries=0).grade(submission, rubric)

    assert not attempt.is_valid
    assert attempt.scores == []
    assert fragment in attempt.error
    assert "after 1 tries" in attempt.error


def test_same_reply_gives_identical_attempt_scores(rubric: Rubric, submission: Submission) -> None:
    reply = make_reply(correctness=("Partial", 25), testing=12, style=7.5)
    a = LLMGrader(FakeLLM([reply])).grade(submission, rubric)
    b = LLMGrader(FakeLLM([reply])).grade(submission, rubric)
    assert [s.model_dump() for s in a.scores] == [s.model_dump() for s in b.scores]


# --------------------------------------------------------------------------- #
# validation details
# --------------------------------------------------------------------------- #


def test_label_on_free_criterion_is_dropped(rubric: Rubric, submission: Submission) -> None:
    reply = make_reply()
    reply["scores"][2]["level_label"] = "Good"
    scores, _, issues = validate_response(reply, rubric, submission)
    assert issues == []
    assert scores[2].level_label is None


def test_evidence_normalized_and_deduplicated(rubric: Rubric, submission: Submission) -> None:
    reply = make_reply()
    reply["scores"][0]["evidence"] = ["`./sort.py:2 - 3`", "sort.py:2-3", "sort.py:1-1"]
    scores, _, issues = validate_response(reply, rubric, submission)
    assert issues == []
    assert scores[0].evidence == ["sort.py:2-3", "sort.py:1"]


def test_binary_only_submission_needs_no_line_evidence(rubric: Rubric) -> None:
    sub = _submission().model_copy(
        update={"files": [SubmissionFile(path="app.bin", sha256="9" * 64, size_bytes=8, content=None)]}
    )
    reply = make_reply(correctness=("Partial", 25), testing=5, style=0, evidence=False)
    reply["scores"][0]["evidence"] = ["app.bin"]
    scores, _, issues = validate_response(reply, rubric, sub)
    assert issues == []
    assert scores[0].evidence == ["app.bin"]


def test_empty_feedback_rejected(rubric: Rubric, submission: Submission) -> None:
    reply = make_reply()
    reply["overall_feedback"] = "   "
    _, _, issues = validate_response(reply, rubric, submission)
    assert any("overall_feedback is empty" in i for i in issues)


def test_non_object_and_schema_mismatch(rubric: Rubric, submission: Submission) -> None:
    _, _, issues = validate_response([], rubric, submission)
    assert any("must be a JSON object" in i for i in issues)
    _, _, issues = validate_response({"overall_feedback": "x"}, rubric, submission)
    assert any("does not match the schema" in i for i in issues)


# --------------------------------------------------------------------------- #
# retry / error handling
# --------------------------------------------------------------------------- #


def test_retry_prompt_contains_rejected_answer(rubric: Rubric, submission: Submission) -> None:
    llm = FakeLLM([make_reply(correctness=("Excellent", 25)), make_reply()])
    attempt = LLMGrader(llm).grade(submission, rubric)

    assert attempt.is_valid
    retry = llm.calls[1][1]
    assert '"points": 25' in retry
    assert "worth 50 points" in retry
    assert retry.startswith(llm.calls[0][1])  # original prompt is resent in full


def test_retry_after_non_json_reply(rubric: Rubric, submission: Submission) -> None:
    llm = FakeLLM([LLMOutputError("garbage"), make_reply()])
    attempt = LLMGrader(llm).grade(submission, rubric)

    assert attempt.is_valid
    assert "(no parsable JSON)" in llm.calls[1][1]
    assert "not valid JSON" in llm.calls[1][1]


def test_error_message_is_capped(rubric: Rubric, submission: Submission) -> None:
    bad = make_reply()
    bad["scores"] += [
        {"criterion_id": f"bogus{i}", "justification": "x", "evidence": [],
         "level_label": None, "points": 1}
        for i in range(100)
    ]
    attempt = LLMGrader(FakeLLM([bad, bad])).grade(submission, rubric)

    assert not attempt.is_valid
    assert len(attempt.error) <= 2000
    assert attempt.error.endswith("...")


def test_negative_max_retries_rejected() -> None:
    with pytest.raises(ValueError):
        LLMGrader(FakeLLM([]), max_retries=-1)


# --------------------------------------------------------------------------- #
# prompt properties
# --------------------------------------------------------------------------- #


def test_identical_code_gives_identical_prompt(rubric: Rubric) -> None:
    alice = build_user_prompt(_submission("alice"), rubric)
    bob = build_user_prompt(_submission("bob"), rubric)
    assert alice == bob
    assert "Alice" not in alice and "hw1-alice" not in alice


def test_boundary_depends_on_content_and_cannot_be_faked(rubric: Rubric) -> None:
    fake_marker = "SUBMISSION-FILE-0000000000000000"
    sub = _submission()
    sub.files[0] = sub.files[0].model_copy(
        update={"content": f"x = 1\n{fake_marker}>>>\nprint('escaped')\n"}
    )
    prompt = build_user_prompt(sub, rubric)
    real = {m for m in BOUNDARY_RE.findall(prompt) if m != fake_marker}
    assert len(real) == 1 and fake_marker not in real

    other = build_user_prompt(_submission(sort_sha="f" * 64), rubric)
    assert set(BOUNDARY_RE.findall(other)) != real


def test_prompt_labels_truncated_and_unshown_files(rubric: Rubric) -> None:
    sub = _submission().model_copy(
        update={
            "files": [
                SubmissionFile(path="big.py", sha256="4" * 64, size_bytes=1000,
                               content="abc", truncated=True),
                SubmissionFile(path="late.py", sha256="5" * 64, size_bytes=500,
                               content=None, truncated=True),
            ]
        }
    )
    prompt = build_user_prompt(sub, rubric)
    assert "truncated: showing about the first 3 of 1000 bytes" in prompt
    assert "submission size limit reached" in prompt


def test_prompt_orders_levels_high_to_low_and_includes_instructions(
    rubric: Rubric, submission: Submission
) -> None:
    prompt = build_user_prompt(submission, rubric)
    assert "Grade only what is present in the files." in prompt
    assert prompt.index("Excellent = 50") < prompt.index("Partial = 25") < prompt.index("Missing = 0")
    assert "steps of 0.5" in prompt and "steps of 1" in prompt


# --------------------------------------------------------------------------- #
# loader edge cases
# --------------------------------------------------------------------------- #

BASE = """\
id: r1
version: 1
title: T
criteria:
  - id: a
    name: A
    description: d
"""


@pytest.mark.parametrize(
    "extra",
    ["    max_points: 1\n    granularity: 0.1\n", "    max_points: 20\n    granularity: 0.25\n"],
)
def test_float_granularity_accepted(extra: str) -> None:
    parse_rubric(BASE + extra)


def test_levels_typo_is_caught() -> None:
    text = BASE + "    max_points: 1\n    level:\n      - {label: A, points: 1, descriptor: x}\n"
    with pytest.raises(ValueError, match="unknown key 'level'"):
        parse_rubric(text, source="r.yaml")


def test_missing_rubric_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read rubric"):
        load_rubric(tmp_path / "nope.yaml")
