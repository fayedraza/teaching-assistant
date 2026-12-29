"""Submission sources: read student submissions from GitHub.

Two layouts are supported (selected by `source.type` in config.yaml):

* ``monorepo``  - one repo, one directory per student under ``submissions_dir``
* ``classroom`` - one repo per student in a GitHub org, matched by ``repo_prefix``
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from ta_agent.interfaces import SubmissionSource
from ta_agent.sources.classroom import ClassroomSource
from ta_agent.sources.common import FileFilter, GitClient, GitError, collect_files
from ta_agent.sources.monorepo import MonorepoSource

__all__ = [
    "ClassroomSource",
    "FileFilter",
    "GitClient",
    "GitError",
    "MonorepoSource",
    "build_source",
    "collect_files",
]


def build_source(
    source_cfg: Mapping[str, Any],
    files_cfg: Optional[Mapping[str, Any]] = None,
) -> SubmissionSource:
    """Build a SubmissionSource from the `source:` and `files:` config sections."""
    source_type = source_cfg.get("type")
    if source_type == "monorepo":
        return MonorepoSource.from_config(source_cfg, files_cfg)
    if source_type == "classroom":
        return ClassroomSource.from_config(source_cfg, files_cfg)
    raise ValueError(
        f"unknown source.type {source_type!r}; expected 'monorepo' or 'classroom'"
    )
