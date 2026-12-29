"""Load and validate config.yaml (the format of config.example.yaml).

Relative paths (rubric, store.path, source.workdir) are resolved against the
directory containing the config file, so `ta` works from any directory.
Secrets are never stored here: the config only names the environment
variables that hold the GitHub token and the LLM API key.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

DEFAULT_CONFIG_PATH = Path("config.yaml")
DEFAULT_API_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


class ConfigError(ValueError):
    """The config file is missing or invalid. Safe to show to the user."""


class _Strict(BaseModel):
    # Unknown keys are errors, so typos like `max_file_byte:` are not silently ignored.
    model_config = ConfigDict(extra="forbid")


class SourceConfig(_Strict):
    type: Literal["monorepo", "classroom"]
    # monorepo
    repo_url: Optional[str] = None
    submissions_dir: str = "submissions"
    # classroom
    org: Optional[str] = None
    repo_prefix: Optional[str] = None
    exclude_repos: list[str] = Field(default_factory=list)
    include_archived: bool = False
    # both
    branch: Optional[str] = None  # monorepo: defaults to "main"; classroom: each repo's default
    token_env: Optional[str] = "GITHUB_TOKEN"
    workdir: Path = Path(".ta_cache/repos")

    @model_validator(mode="after")
    def _required_for_type(self) -> "SourceConfig":
        if self.type == "monorepo" and not self.repo_url:
            raise ValueError("source.repo_url is required when source.type is 'monorepo'")
        if self.type == "classroom":
            missing = [k for k in ("org", "repo_prefix") if not getattr(self, k)]
            if missing:
                raise ValueError(
                    f"source.{' and source.'.join(missing)} required when source.type is "
                    "'classroom'"
                )
        return self


class FilesConfig(_Strict):
    include: list[str] = Field(default_factory=lambda: ["**/*"])
    exclude: list[str] = Field(default_factory=lambda: ["**/.git/**"])
    max_file_bytes: int = Field(default=100_000, gt=0)
    max_total_bytes: int = Field(default=400_000, gt=0)


class LLMConfig(_Strict):
    provider: Literal["anthropic", "openai"]
    model: str = Field(min_length=1)
    api_key_env: Optional[str] = None  # defaults per provider, see DEFAULT_API_KEY_ENV
    temperature: Optional[float] = Field(default=0.0, ge=0, le=2)  # null = provider default
    max_tokens: int = Field(default=4096, gt=0)

    @property
    def resolved_api_key_env(self) -> str:
        return self.api_key_env or DEFAULT_API_KEY_ENV[self.provider]


class StoreConfig(_Strict):
    path: Path = Path(".ta_cache/grades.sqlite")


class Config(_Strict):
    # ':' separates assignment and student in submission ids, so it is not allowed here.
    assignment_id: str = Field(pattern=r"^[^:\s]+$")
    rubric: Path
    source: SourceConfig
    files: FilesConfig = Field(default_factory=FilesConfig)
    llm: LLMConfig
    store: StoreConfig = Field(default_factory=StoreConfig)
    reviewer: str = Field(default="professor", min_length=1)

    def source_mapping(self) -> dict[str, Any]:
        """The `source:` section as a plain mapping for `ta_agent.sources.build_source`.

        None values are dropped so the sources' own defaults apply (e.g. branch).
        """
        return self.source.model_dump(exclude_none=True)

    def files_mapping(self) -> dict[str, Any]:
        return self.files.model_dump()


def _resolve(path: Path, base_dir: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else (base_dir / path)


def parse_config(
    text: str, base_dir: Optional[Path] = None, source: str = "<string>"
) -> Config:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{source}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{source}: the config must be a mapping at the top level")

    try:
        cfg = Config.model_validate(data)
    except ValidationError as exc:
        lines = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ())) or "(root)"
            lines.append(f"  - {loc}: {err.get('msg', 'invalid value')}")
        raise ConfigError(f"{source}: invalid config:\n" + "\n".join(lines)) from exc

    base = base_dir or Path.cwd()
    return cfg.model_copy(
        update={
            "rubric": _resolve(cfg.rubric, base),
            "store": cfg.store.model_copy(update={"path": _resolve(cfg.store.path, base)}),
            "source": cfg.source.model_copy(
                update={"workdir": _resolve(cfg.source.workdir, base)}
            ),
        }
    )


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(
            f"config file {path} not found; copy config.example.yaml to {path} and edit it"
        ) from None
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    return parse_config(text, base_dir=path.resolve().parent, source=str(path))
