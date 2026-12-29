from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ta_agent.sources import ClassroomSource, FileFilter, MonorepoSource, collect_files
from ta_agent.sources.common import glob_match

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


# --------------------------------------------------------------------------- #
# glob / collection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "path,pattern,expected",
    [
        ("main.py", "**/*.py", True),
        ("pkg/sub/main.py", "**/*.py", True),
        ("main.pyc", "**/*.py", False),
        ("pkg/main.py", "*.py", False),
        (".git/config", "**/.git/**", True),
        ("a/__pycache__/x.pyc", "**/__pycache__/**", True),
        ("a/__pycache__/", "**/__pycache__/**", True),
    ],
)
def test_glob_match(path: str, pattern: str, expected: bool) -> None:
    assert glob_match(path, pattern) is expected


def _write(root: Path, rel: str, data: bytes) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def test_collect_files_filters_binary_and_truncation(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", b"x" * 10)
    _write(tmp_path, "big.py", b"y" * 50)
    _write(tmp_path, "blob.py", b"\x00\x01\x02")
    _write(tmp_path, "notes.md", b"ignored")
    _write(tmp_path, "__pycache__/a.py", b"cache")
    flt = FileFilter(
        include=("**/*.py",),
        exclude=("**/__pycache__/**",),
        max_file_bytes=20,
        max_total_bytes=1000,
    )

    files = {f.path: f for f in collect_files(tmp_path, flt)}

    assert set(files) == {"a.py", "big.py", "blob.py"}
    assert files["a.py"].content == "x" * 10 and not files["a.py"].truncated
    assert files["big.py"].content == "y" * 20 and files["big.py"].truncated
    assert files["big.py"].size_bytes == 50
    assert files["blob.py"].content is None


def test_collect_files_total_budget(tmp_path: Path) -> None:
    for name in ("a.py", "b.py", "c.py"):
        _write(tmp_path, name, b"z" * 10)
    flt = FileFilter(include=("**/*.py",), max_file_bytes=100, max_total_bytes=15)

    files = collect_files(tmp_path, flt)

    assert [f.path for f in files] == ["a.py", "b.py", "c.py"]
    assert files[0].content == "z" * 10 and not files[0].truncated
    assert files[1].content == "z" * 5 and files[1].truncated
    assert files[2].content is None and files[2].truncated


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_collect_files_skips_symlinks(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "leak.txt").symlink_to(secret)
    (sub / "ok.txt").write_text("fine")

    files = collect_files(sub, FileFilter())

    assert [f.path for f in files] == ["ok.txt"]


# --------------------------------------------------------------------------- #
# git-backed sources
# --------------------------------------------------------------------------- #


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _make_repo(path: Path, files: dict[str, bytes]) -> str:
    path.mkdir(parents=True)
    _git(path, "init", "-q")
    _git(path, "checkout", "-q", "-b", "main")
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "Test")
    _commit(path, files, "init")
    return path.as_uri()


def _commit(path: Path, files: dict[str, bytes], message: str) -> None:
    for rel, data in files.items():
        _write(path, rel, data)
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", message)


@needs_git
def test_monorepo_source_lists_students_and_pulls_updates(tmp_path: Path) -> None:
    upstream = tmp_path / "upstream"
    url = _make_repo(
        upstream,
        {
            "README.md": b"course repo",
            "submissions/alice/sort.py": b"def sort(x): return sorted(x)\n",
            "submissions/bob/main.py": b"print('hi')\n",
            "submissions/bob/notes.bin": b"\x00\x00",
        },
    )
    source = MonorepoSource(
        url,
        workdir=tmp_path / "cache",
        file_filter=FileFilter(include=("**/*.py",)),
        branch="main",
        submissions_dir="submissions",
    )

    subs = source.list_submissions("hw1")

    assert [s.id for s in subs] == ["hw1:alice", "hw1:bob"]
    alice, bob = subs
    assert [f.path for f in alice.files] == ["sort.py"]
    assert [f.path for f in bob.files] == ["main.py"]
    assert alice.origin.path == "submissions/alice"
    assert len(alice.origin.commit_sha) == 40
    first_sha = alice.origin.commit_sha

    _commit(upstream, {"submissions/carol/a.py": b"pass\n"}, "carol submits")
    subs2 = source.list_submissions("hw1")

    assert [s.student_id for s in subs2] == ["alice", "bob", "carol"]
    assert subs2[0].origin.commit_sha != first_sha


class _FakeRepo:
    def __init__(self, name: str, clone_url: str, archived: bool = False) -> None:
        self.name = name
        self.clone_url = clone_url
        self.html_url = f"https://github.com/course/{name}"
        self.default_branch = "main"
        self.archived = archived


class _FakeOrg:
    def __init__(self, repos: list[_FakeRepo]) -> None:
        self._repos = repos

    def get_repos(self, type: str = "all") -> list[_FakeRepo]:  # noqa: A002
        return list(self._repos)


class _FakeGithub:
    def __init__(self, org: _FakeOrg) -> None:
        self._org = org

    def get_organization(self, name: str) -> _FakeOrg:
        return self._org


@needs_git
def test_classroom_source_matches_prefix_and_records_failures(tmp_path: Path) -> None:
    alice = _make_repo(tmp_path / "up" / "hw1-alice", {"main.py": b"print(1)\n"})
    starter = _make_repo(tmp_path / "up" / "hw1-starter", {"main.py": b"# TODO\n"})
    other = _make_repo(tmp_path / "up" / "hw2-alice", {"main.py": b"x\n"})
    repos = [
        _FakeRepo("hw1-alice", alice),
        _FakeRepo("hw1-starter", starter),
        _FakeRepo("hw2-alice", other),
        _FakeRepo("hw1-old", alice, archived=True),
        _FakeRepo("hw1-carol", (tmp_path / "missing").as_uri()),
    ]
    source = ClassroomSource(
        "course",
        "hw1-",
        token=None,
        workdir=tmp_path / "cache",
        file_filter=FileFilter(include=("**/*.py",)),
        exclude_repos=["hw1-starter"],
        github=_FakeGithub(_FakeOrg(repos)),
    )

    subs = source.list_submissions("hw1")

    assert [s.id for s in subs] == ["hw1:alice"]
    assert subs[0].origin.repo_url == "https://github.com/course/hw1-alice"
    assert [f.path for f in subs[0].files] == ["main.py"]
    assert set(source.failures) == {"carol"}
