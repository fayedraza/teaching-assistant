from __future__ import annotations

from pathlib import Path

import pytest

from ta_agent.rubric_loader import load_rubric, parse_rubric

EXAMPLE = Path(__file__).resolve().parents[1] / "rubrics" / "example.yaml"


def test_example_rubric_loads() -> None:
    rubric = load_rubric(EXAMPLE)
    assert rubric.id == "hw1-sorting"
    assert [c.id for c in rubric.criteria] == ["correctness", "complexity", "testing", "code_quality"]
    assert rubric.total_points == 100
    assert rubric.criterion("correctness").levels[0].label == "Excellent"


VALID = """
id: r1
version: 1
title: T
criteria:
  - id: a
    name: A
    description: d
    max_points: 10
"""


def test_minimal_rubric_defaults() -> None:
    rubric = parse_rubric(VALID)
    assert rubric.criteria[0].granularity == 0.5
    assert rubric.criteria[0].levels == []


@pytest.mark.parametrize(
    "text,fragment",
    [
        ("- just a list", "mapping"),
        ("id: r1\nversion: 1\ntitle: T\ncriteria: []\n", "criteria"),
        (VALID + "    granularty: 1\n", "unknown key 'granularty'"),
        (VALID.replace("title: T", "title: T\ntitel: X"), "unknown top-level key 'titel'"),
        (
            VALID + "  - id: a\n    name: B\n    description: d\n    max_points: 5\n",
            "duplicate criterion ids",
        ),
        (VALID.replace("max_points: 10", "max_points: 10\n    granularity: 3"), "multiple"),
        (
            VALID
            + "    levels:\n"
            + "      - {label: Good, points: 10, descriptor: x}\n"
            + "      - {label: good, points: 5, descriptor: y}\n",
            "duplicate level label",
        ),
        (
            VALID + "    levels:\n      - {label: Over, points: 11, descriptor: x}\n",
            "above max_points",
        ),
        ("id: [unclosed", "invalid YAML"),
    ],
)
def test_invalid_rubrics(text: str, fragment: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        parse_rubric(text, source="r.yaml")
    assert fragment in str(excinfo.value)
    assert "r.yaml" in str(excinfo.value)
