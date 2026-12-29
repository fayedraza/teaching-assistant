"""Shared helpers for submission sources: file filtering, file collection, git."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import urlsplit

from ta_agent.models import SubmissionFile

log = logging.getLogger(__name__)

DEFAULT_INCLUDE: tuple[str, ...] = ("**/*",)
DEFAULT_EXCLUDE: tuple[str, ...] = ("**/.git/**",)
DEFAULT_MAX_FILE_BYTES = 100_000
DEFAULT_MAX_TOTAL_BYTES = 400_000
DEFAULT_WORKDIR = ".ta_cache/repos"
DEFAULT_TOKEN_ENV = "GITHUB_TOKEN"

_BINARY_SNIFF_BYTES = 8192
_CHUNK = 64 * 1024


# --------------------------------------------------------------------------- #
# Glob matching
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=512)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a path glob to a regex.

    ``**/`` matches zero or more directories, ``**`` matches anything,
    ``*`` matches within one path segment, ``?`` matches one non-slash char.
    So ``**/*.py`` matches both ``main.py`` and ``pkg/main.py``.
    """
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern.startswith("**", i):
                i += 2
                if i < n and pattern[i] == "/":
                    i += 1
                    out.append("(?:.*/)?")
                else:
                    out.append(".*")
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("".join(out))


def glob_match(path: str, pattern: str) -> bool:
    return _glob_regex(pattern).fullmatch(path) is not None


def matches_any(path: str, patterns: Iterable[str]) -> bool:
    return any(glob_match(path, p) for p in patterns)


# --------------------------------------------------------------------------- #
# File filter / collection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FileFilter:
    include: tuple[str, ...] = DEFAULT_INCLUDE
    exclude: tuple[str, ...] = DEFAULT_EXCLUDE
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES

    def __post_init__(self) -> None:
        if self.max_file_bytes <= 0 or self.max_total_bytes <= 0:
            raise ValueError("max_file_bytes and max_total_bytes must be positive")

    @classmethod
    def from_mapping(cls, data: Optional[Mapping[str, Any]]) -> "FileFilter":
        data = dict(data or {})
        return cls(
            include=tuple(data.get("include") or DEFAULT_INCLUDE),
            exclude=tuple(data.get("exclude") or DEFAULT_EXCLUDE),
            max_file_bytes=int(data.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES)),
            max_total_bytes=int(data.get("max_total_bytes", DEFAULT_MAX_TOTAL_BYTES)),
        )

    def is_selected(self, rel_path: str) -> bool:
        return matches_any(rel_path, self.include) and not matches_any(rel_path, self.exclude)

    def is_dir_excluded(self, rel_dir_with_slash: str) -> bool:
        """`rel_dir_with_slash` like 'pkg/__pycache__/' - lets us prune whole trees."""
        return matches_any(rel_dir_with_slash, self.exclude)


def _hash_and_head(path: Path, head_limit: int) -> tuple[str, bytes]:
    """Stream the file: full sha256, plus at most `head_limit + 1` leading bytes."""
    digest = hashlib.sha256()
    head = bytearray()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
            if len(head) <= head_limit:
                head.extend(chunk[: head_limit + 1 - len(head)])
    return digest.hexdigest(), bytes(head)


def collect_files(root: Path, flt: FileFilter) -> list[SubmissionFile]:
    """Collect files under `root` as SubmissionFiles (paths relative to root, posix).

    * Symlinks are never followed or read (a student could link to host files).
    * Binary files (NUL byte in the first 8 KB) are listed with content=None.
    * Content is cut at max_file_bytes per file and max_total_bytes per submission;
      cut files are marked truncated=True. sha256/size always describe the full file.
    * Output is sorted by path, so results are deterministic.
    """
    root = root.resolve()
    candidates: list[tuple[str, Path]] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"

        dirnames[:] = sorted(
            d
            for d in dirnames
            if d != ".git"
            and not (current / d).is_symlink()
            and not flt.is_dir_excluded(f"{prefix}{d}/")
        )
        for name in filenames:
            path = current / name
            rel = prefix + name
            if path.is_symlink():
                log.debug("skipping symlink %s", rel)
                continue
            if not path.is_file():
                continue
            if flt.is_selected(rel):
                candidates.append((rel, path))

    candidates.sort(key=lambda item: item[0])

    files: list[SubmissionFile] = []
    remaining = flt.max_total_bytes
    for rel, path in candidates:
        try:
            size = path.stat().st_size
            sha, head = _hash_and_head(path, flt.max_file_bytes)
        except OSError as exc:
            log.warning("could not read %s: %s", path, exc)
            continue

        if b"\0" in head[:_BINARY_SNIFF_BYTES]:
            files.append(SubmissionFile(path=rel, sha256=sha, size_bytes=size, content=None))
            continue

        limit = min(flt.max_file_bytes, remaining)
        if limit <= 0:
            files.append(
                SubmissionFile(
                    path=rel, sha256=sha, size_bytes=size, content=None, truncated=True
                )
            )
            continue

        body = head[:limit]
        truncated = size > len(body)
        remaining -= len(body)
        # errors="replace" keeps non-UTF-8 text readable and absorbs a multibyte
        # character split at the truncation point.
        text = body.decode("utf-8", errors="replace")
        files.append(
            SubmissionFile(
                path=rel, sha256=sha, size_bytes=size, content=text, truncated=truncated
            )
        )

    return files


# --------------------------------------------------------------------------- #
# Git
# --------------------------------------------------------------------------- #


class GitError(RuntimeError):
    pass


def resolve_token(token_env: Optional[str]) -> Optional[str]:
    if not token_env:
        return None
    value = os.environ.get(token_env, "").strip()
    return value or None


def _strip_credentials(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme in ("http", "https") and "@" in parts.netloc:
        return parts._replace(netloc=parts.netloc.rsplit("@", 1)[1]).geturl()
    return url


@dataclass
class GitClient:
    """Thin wrapper around the git CLI.

    The token is passed as an HTTP Authorization header through git's
    GIT_CONFIG_* environment variables (git >= 2.31), scoped to the repo host.
    It never lands in a URL, .git/config, argv, or error messages.
    """

    token: Optional[str] = None
    git_bin: str = "git"
    timeout_s: int = 600

    def _env(self, url: Optional[str]) -> dict[str, str]:
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        env.pop("GIT_CONFIG_COUNT", None)
        if self.token and url:
            parts = urlsplit(url)
            if parts.scheme in ("http", "https"):
                host = parts.netloc.rsplit("@", 1)[-1]
                basic = base64.b64encode(f"x-access-token:{self.token}".encode()).decode()
                env["GIT_CONFIG_COUNT"] = "1"
                env["GIT_CONFIG_KEY_0"] = f"http.{parts.scheme}://{host}/.extraheader"
                env["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: basic {basic}"
        return env

    def run(self, args: list[str], cwd: Optional[Path] = None, url: Optional[str] = None) -> str:
        try:
            proc = subprocess.run(
                [self.git_bin, *args],
                cwd=cwd,
                env=self._env(url),
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except FileNotFoundError as exc:
            raise GitError(f"git executable not found: {self.git_bin}") from exc
        except subprocess.TimeoutExpired as exc:
            raise GitError(f"git {args[0]} timed out after {self.timeout_s}s") from exc
        if proc.returncode != 0:
            raise GitError(f"git {args[0]} failed ({proc.returncode}): {proc.stderr.strip()}")
        return proc.stdout

    def sync(self, url: str, branch: Optional[str], dest: Path) -> str:
        """Make `dest` an exact shallow checkout of `url`@`branch`; return HEAD sha.

        `branch=None` means the remote's default branch.
        """
        url = _strip_credentials(url)
        if (dest / ".git").is_dir():
            current = self.run(["remote", "get-url", "origin"], cwd=dest).strip()
            if _strip_credentials(current) != url:
                raise GitError(
                    f"{dest} is a checkout of {current!r}, not {url!r}; remove it or "
                    "change source.workdir"
                )
            self.run(["fetch", "--depth", "1", "origin", branch or "HEAD"], cwd=dest, url=url)
            self.run(["checkout", "--force", "--detach", "FETCH_HEAD"], cwd=dest)
            self.run(["clean", "-ffdx"], cwd=dest)
        else:
            if dest.exists() and any(dest.iterdir()):
                raise GitError(f"{dest} exists and is not a git checkout")
            dest.parent.mkdir(parents=True, exist_ok=True)
            args = ["clone", "--depth", "1", "--single-branch"]
            if branch:
                args += ["--branch", branch]
            self.run([*args, "--", url, str(dest)], url=url)
        return self.run(["rev-parse", "HEAD"], cwd=dest).strip()
