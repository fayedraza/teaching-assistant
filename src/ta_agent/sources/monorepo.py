"""MonorepoSource: one repository, one directory per student.

    <repo>/<submissions_dir>/<student_id>/...
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Optional

from ta_agent.models import Submission, SubmissionOrigin
from ta_agent.sources.common import (
    DEFAULT_TOKEN_ENV,
    DEFAULT_WORKDIR,
    FileFilter,
    GitClient,
    _strip_credentials,
    collect_files,
    resolve_token,
)

log = logging.getLogger(__name__)


def _checkout_dir_name(repo_url: str) -> str:
    """Stable, filesystem-safe folder name for a repo URL, e.g. 'course__hw1-a1b2c3d4'."""
    parts = [p for p in re.split(r"[/:]", repo_url.rstrip("/")) if p]
    tail = "__".join(parts[-2:]) if len(parts) >= 2 else (parts[-1] if parts else "repo")
    tail = re.sub(r"\.git$", "", tail)
    tail = re.sub(r"[^A-Za-z0-9._-]", "_", tail)
    digest = hashlib.sha256(repo_url.encode()).hexdigest()[:8]
    return f"{tail}-{digest}"


class MonorepoSource:
    def __init__(
        self,
        repo_url: str,
        *,
        workdir: Path | str = DEFAULT_WORKDIR,
        file_filter: Optional[FileFilter] = None,
        branch: Optional[str] = "main",
        submissions_dir: str = "submissions",
        token: Optional[str] = None,
        git: Optional[GitClient] = None,
    ) -> None:
        self.repo_url = _strip_credentials(repo_url)
        self.workdir = Path(workdir)
        self.file_filter = file_filter or FileFilter()
        self.branch = branch
        self.submissions_dir = submissions_dir.strip("/")
        self.git = git or GitClient(token=token)

    @classmethod
    def from_config(
        cls, source: Mapping[str, Any], files: Optional[Mapping[str, Any]] = None
    ) -> "MonorepoSource":
        if not source.get("repo_url"):
            raise ValueError("source.repo_url is required for type 'monorepo'")
        return cls(
            source["repo_url"],
            workdir=source.get("workdir", DEFAULT_WORKDIR),
            file_filter=FileFilter.from_mapping(files),
            branch=source.get("branch", "main"),
            submissions_dir=source.get("submissions_dir", "submissions"),
            token=resolve_token(source.get("token_env", DEFAULT_TOKEN_ENV)),
        )

    def list_submissions(self, assignment_id: str) -> list[Submission]:
        checkout = (self.workdir / _checkout_dir_name(self.repo_url)).resolve()
        commit_sha = self.git.sync(self.repo_url, self.branch, checkout)

        base = checkout if self.submissions_dir in ("", ".") else checkout / self.submissions_dir
        base = base.resolve()
        if not base.is_relative_to(checkout):
            raise ValueError(f"submissions_dir {self.submissions_dir!r} escapes the repository")
        if not base.is_dir():
            raise ValueError(
                f"submissions_dir {self.submissions_dir!r} not found in {self.repo_url}"
            )

        submissions: list[Submission] = []
        for student_dir in sorted(base.iterdir(), key=lambda p: p.name):
            if (
                not student_dir.is_dir()
                or student_dir.is_symlink()
                or student_dir.name.startswith(".")
            ):
                continue
            student_id = student_dir.name
            files = collect_files(student_dir, self.file_filter)
            if not files:
                log.warning("student %s has no files matching the include patterns", student_id)
            rel_path = PurePosixPath(student_dir.relative_to(checkout).as_posix()).as_posix()
            submissions.append(
                Submission(
                    id=Submission.make_id(assignment_id, student_id),
                    assignment_id=assignment_id,
                    student_id=student_id,
                    origin=SubmissionOrigin(
                        repo_url=self.repo_url, commit_sha=commit_sha, path=rel_path
                    ),
                    files=files,
                )
            )

        log.info("monorepo %s@%s: %d submissions", self.repo_url, commit_sha[:8], len(submissions))
        return submissions
