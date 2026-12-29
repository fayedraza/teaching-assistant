"""Load rubric YAML files into validated `Rubric` models.

Beyond the validators in models.py (unique criterion ids, at least one
criterion, level points <= max_points) this loader rejects:

* unknown keys (typos such as ``level:`` would otherwise be silently ignored),
* duplicate level labels within a criterion (case-insensitive),
* free-scored criteria whose max_points is not a multiple of granularity.

All problems are raised as ValueError with the source path in the message.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ta_agent.models import Criterion, Rubric, RubricLevel

_EPS = 1e-9

_RUBRIC_KEYS = frozenset(Rubric.model_fields)
_CRITERION_KEYS = frozenset(Criterion.model_fields)
_LEVEL_KEYS = frozenset(RubricLevel.model_fields)


class YamlRubricLoader:
    """`RubricLoader` implementation for YAML rubric files."""

    def load(self, path: Path) -> Rubric:
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"cannot read rubric {path}: {exc}") from exc
        return parse_rubric(text, source=str(path))


def load_rubric(path: Path | str) -> Rubric:
    return YamlRubricLoader().load(Path(path))


def parse_rubric(text: str, source: str = "<string>") -> Rubric:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{source}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{source}: a rubric must be a mapping at the top level")

    problems = _unknown_key_problems(data)
    if problems:
        raise ValueError(f"{source}: invalid rubric:\n" + "\n".join(f"  - {p}" for p in problems))

    try:
        rubric = Rubric.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"{source}: invalid rubric:\n{_format_validation_error(exc)}") from exc

    problems = _semantic_problems(rubric)
    if problems:
        raise ValueError(f"{source}: invalid rubric:\n" + "\n".join(f"  - {p}" for p in problems))
    return rubric


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #


def _unknown_key_problems(data: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for key in data:
        if key not in _RUBRIC_KEYS:
            problems.append(f"unknown top-level key {key!r} (allowed: {sorted(_RUBRIC_KEYS)})")

    criteria = data.get("criteria")
    if not isinstance(criteria, list):
        return problems  # pydantic reports the type error
    for i, crit in enumerate(criteria):
        if not isinstance(crit, dict):
            continue
        label = crit.get("id", f"#{i}")
        for key in crit:
            if key not in _CRITERION_KEYS:
                problems.append(
                    f"criterion {label!r}: unknown key {key!r} (allowed: {sorted(_CRITERION_KEYS)})"
                )
        levels = crit.get("levels")
        if isinstance(levels, list):
            for j, level in enumerate(levels):
                if not isinstance(level, dict):
                    continue
                for key in level:
                    if key not in _LEVEL_KEYS:
                        problems.append(
                            f"criterion {label!r}, level #{j}: unknown key {key!r} "
                            f"(allowed: {sorted(_LEVEL_KEYS)})"
                        )
    return problems


def _semantic_problems(rubric: Rubric) -> list[str]:
    problems: list[str] = []
    for crit in rubric.criteria:
        if crit.levels:
            seen: dict[str, str] = {}
            for level in crit.levels:
                key = level.label.strip().casefold()
                if not key:
                    problems.append(f"criterion {crit.id!r}: a level has an empty label")
                elif key in seen:
                    problems.append(
                        f"criterion {crit.id!r}: duplicate level label {level.label!r}"
                    )
                seen[key] = level.label
        else:
            steps = crit.max_points / crit.granularity
            if abs(steps - round(steps)) > 1e-6:
                problems.append(
                    f"criterion {crit.id!r}: max_points {crit.max_points:g} is not a multiple "
                    f"of granularity {crit.granularity:g}, so full marks are unreachable"
                )
    return problems


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "(root)"
        lines.append(f"  - {loc}: {err.get('msg', 'invalid value')}")
    return "\n".join(lines)
