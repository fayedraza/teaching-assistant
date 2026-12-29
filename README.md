# ta-agent: AI teaching assistant for grading

`ta-agent` grades student submissions from GitHub against your rubric with an LLM.
You then approve or refute each grade, and it reports the lowest, highest and average score.

**No grade is final until you approve it or override it.** AI grades are always
"pending review".

## Setup

Requirements:

- Python 3.11+
- git 2.31+

```bash
pip install -e ".[anthropic]"      # or ".[openai]"; add ",dev" for tests
cp config.example.yaml config.yaml # then edit it
```

Set the secrets as environment variables. Their names are configured in `config.yaml`, and the values are never stored, logged or printed.

```bash
export GITHUB_TOKEN=...        # needed for private repos / the classroom layout
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY, per llm.api_key_env
```

**GitHub token permissions:**

- A classic token needs the `repo` scope for private repos.
- A fine-grained token needs read access to Contents and Metadata.

## Configuration (`config.yaml`)

- **`assignment_id` and `rubric`.** The assignment name, and the path to the rubric YAML. See `rubrics/example.yaml` for the format.
- **`source.type`:**
  - `monorepo` means one repo with `submissions/<student>/` folders.
  - `classroom` means one repo per student in an org, matched by `repo_prefix`.
  - For classroom you can also set `exclude_repos: [hw1-starter]` and `include_archived: false`.
- **`files`.** Which files are read, and size limits that keep prompts bounded.
- **`llm`:**
  - `provider` (`anthropic` or `openai`), `model`, `api_key_env` and `temperature` (0 for consistency).
  - Optionally `max_tokens` (default 4096). Raise it for reasoning models. Set `temperature: null` for models that reject it.
- **`store.path`.** The SQLite file holding all grades and review history.
- **`reviewer`.** The name recorded on your decisions.

Relative paths are resolved from the folder containing `config.yaml`. Use `-c path/to/config.yaml` (or `TA_CONFIG`) to pick another config.

## Workflow

```bash
ta fetch                                  # clone/pull submissions
ta grade                                  # AI-grade everything ungraded, refuted or failed
ta review list --status pending           # what needs your review
ta review show alice                      # scores, justifications, evidence (path:lines)
ta review approve alice --attempt <id>    # accept the AI grade -> final
ta review refute alice -m "Tests exist in tests/; re-check testing"
ta review regrade alice                   # regrade using your comment as guidance
ta review refute bob -m "Partial credit" --override testing=12 --override correctness=Good
ta metrics                                # lowest / highest / average of final grades
ta metrics --include-pending              # preview including unapproved AI scores
ta export grades.csv                      # final grades only
```

### Review rules

- **Approving.** Approval makes the AI total final.
- **Refuting.** Refuting always needs a comment.
  - **Without overrides**, the grade is not final. Your comment guides the next `ta review regrade` or `ta grade`.
  - **With `--override`**, your scores become final. Criteria you don't override keep the AI's score. A level criterion accepts points or a level name.
- **Stale views.** Pass `--attempt <id>` from `ta review show`, so a regrade in between can't make you approve something you didn't see.
- **Failed attempts.** An attempt whose AI output failed validation can't be approved. Retry it with `ta grade`, or grade it by hand with `--override` on every criterion.
- **Replacing a final grade.** `ta grade --force` and `ta review regrade --force` replace final grades with new pending ones. They ask before doing so.
- **Changed code.** If a student's files change after grading, `ta fetch`, `ta review list` and `ta review show` flag it ("code changed since grading"). The grade's status doesn't change by itself.

## Notes

- **What the AI is shown.** Student identity is withheld from the AI. Every score must cite file and line evidence, and is re-checked against the rubric.
- **History.** It is kept: every attempt and decision is stored and visible via `ta review show <student> --history`.
- **Tests.** Run `pytest`. The tests need no network or API key.
