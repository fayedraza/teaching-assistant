"""ClassroomSource: one repository per student in a GitHub org (GitHub Classroom style).

Repos are matched by name prefix; the remainder of the name is the student id,
e.g. prefix 'hw1-' + repo 'hw1-alice' -> student 'alice'.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional

from ta_agent.models import Submission, SubmissionOrigin
from ta_agent.sources.common import (
    DEFAULT_TOKEN_ENV,
    DEFAULT_WORKDIR,
    FileFilter,
    GitClient,
    GitError,
    collect_files,
    resolve_token,
)

log = logging.getLogger(__name__)


class ClassroomSource:
    def __init__(
        self,
        org: str,
        repo_prefix: str,
        *,
        token: Optional[str],
        workdir: Path | str = DEFAULT_WORKDIR,
        file_filter: Optional[FileFilter] = None,
        branch: Optional[str] = None,
        exclude_repos: Iterable[str] = (),
        include_archived: bool = False,
        github: Any = None,
        git: Optional[GitClient] = None,
    ) -> None:
        if not repo_prefix:
            raise ValueError("repo_prefix must not be empty (it would match every org repo)")
        if github is None and not token:
            raise ValueError(
                "a GitHub token is required for the classroom source "
                "(set the env var named by source.token_env)"
            )
        self.org = org
        self.repo_prefix = repo_prefix
        self.token = token
        self.workdir = Path(workdir)
        self.file_filter = file_filter or FileFilter()
        self.branch = branch  # None -> each repo's default branch
        self.exclude_repos = set(exclude_repos)
        self.include_archived = include_archived
        self._github = github
        self.git = git or GitClient(token=token)
        self.failures: dict[str, str] = {}  # student_id -> error, from the last run

    @classmethod
    def from_config(
        cls, source: Mapping[str, Any], files: Optional[Mapping[str, Any]] = None
    ) -> "ClassroomSource":
        for key in ("org", "repo_prefix"):
            if not source.get(key):
                raise ValueError(f"source.{key} is required for type 'classroom'")
        return cls(
            source["org"],
            source["repo_prefix"],
            token=resolve_token(source.get("token_env", DEFAULT_TOKEN_ENV)),
            workdir=source.get("workdir", DEFAULT_WORKDIR),
            file_filter=FileFilter.from_mapping(files),
            branch=source.get("branch"),
            exclude_repos=source.get("exclude_repos") or (),
            include_archived=bool(source.get("include_archived", False)),
        )

    def _client(self) -> Any:
        if self._github is None:
            from github import Auth, Github  # PyGithub >= 2.1

            self._github = Github(auth=Auth.Token(self.token))
        return self._github

    def _matching_repos(self) -> Iterator[Any]:
        org = self._client().get_organization(self.org)
        for repo in org.get_repos(type="all"):
            name = repo.name
            if not name.startswith(self.repo_prefix) or name == self.repo_prefix:
                continue
            if name in self.exclude_repos:
                continue
            if getattr(repo, "archived", False) and not self.include_archived:
                continue
            yield repo

    def list_submissions(self, assignment_id: str) -> list[Submission]:
        self.failures = {}
        submissions: list[Submission] = []

        for repo in sorted(self._matching_repos(), key=lambda r: r.name):
            student_id = repo.name[len(self.repo_prefix):]
            branch = self.branch or repo.default_branch
            dest = (self.workdir / self.org / repo.name).resolve()
            try:
                commit_sha = self.git.sync(repo.clone_url, branch, dest)
            except GitError as exc:
                # Typical cause: empty repo (student never pushed) or missing branch.
                log.error("could not fetch %s: %s", repo.name, exc)
                self.failures[student_id] = str(exc)
                continue

            files = collect_files(dest, self.file_filter)
            if not files:
                log.warning("student %s has no files matching the include patterns", student_id)
            submissions.append(
                Submission(
                    id=Submission.make_id(assignment_id, student_id),
                    assignment_id=assignment_id,
                    student_id=student_id,
                    origin=SubmissionOrigin(
                        repo_url=repo.html_url, commit_sha=commit_sha, path=""
                    ),
                    files=files,
                )
            )

        log.info(
            "classroom %s/%s*: %d submissions, %d failed",
            self.org,
            self.repo_prefix,
            len(submissions),
            len(self.failures),
        )
        return submissions
