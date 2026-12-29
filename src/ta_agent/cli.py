"""`ta`: command-line interface for the AI teaching-assistant grader.

Grades created by `ta grade` and `ta review regrade` are always provisional
(PENDING_REVIEW). A grade becomes final only through `ta review approve` or
`ta review refute --override ...`, both explicit per-submission professor actions.
"""

from __future__ import annotations

import csv
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Iterator, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ta_agent.config import Config, load_config
from ta_agent.grader import PROMPT_VERSION, LLMGrader
from ta_agent.interfaces import Grader
from ta_agent.llm import LLMConfigError, build_llm_client
from ta_agent.metrics import compute_metrics
from ta_agent.models import (
    CriterionScore,
    GradeRecord,
    ReviewStatus,
    Rubric,
    Submission,
)
from ta_agent.review import ReviewError, ReviewService, needs_grading, parse_override_args
from ta_agent.rubric_loader import load_rubric
from ta_agent.sources import GitError, build_source
from ta_agent.store import SqliteGradeStore

app = typer.Typer(
    help="AI teaching assistant: grade GitHub submissions against a rubric, with professor review.",
    no_args_is_help=True,
    add_completion=False,
)
review_app = typer.Typer(
    help="Review AI grades: list, show, approve, refute, regrade.", no_args_is_help=True
)
app.add_typer(review_app, name="review")

console = Console()
err_console = Console(stderr=True)

_FINAL = (ReviewStatus.APPROVED, ReviewStatus.OVERRIDDEN)
_STATUS_STYLE = {
    ReviewStatus.UNGRADED: "dim",
    ReviewStatus.PENDING_REVIEW: "yellow",
    ReviewStatus.APPROVED: "green",
    ReviewStatus.OVERRIDDEN: "cyan",
    ReviewStatus.REFUTED: "red",
}


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


class _GraderUnavailable:
    """Placeholder for commands that never grade (approve/refute/show)."""

    prompt_version = PROMPT_VERSION

    def grade(self, submission, rubric, guidance=None):  # noqa: ANN001
        raise RuntimeError("internal error: this command does not grade submissions")


class Env:
    """Lazily loaded config, store and rubric for one CLI invocation."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self._config: Optional[Config] = None
        self._store: Optional[SqliteGradeStore] = None
        self._rubric: Optional[Rubric] = None

    @property
    def config(self) -> Config:
        if self._config is None:
            self._config = load_config(self.config_path)
        return self._config

    @property
    def store(self) -> SqliteGradeStore:
        if self._store is None:
            self._store = SqliteGradeStore(self.config.store.path)
        return self._store

    @property
    def rubric(self) -> Rubric:
        if self._rubric is None:
            self._rubric = load_rubric(self.config.rubric)
        return self._rubric

    def grader(self) -> LLMGrader:
        return LLMGrader(build_llm_client(self.config.llm))

    def service(self, grader: Optional[Grader] = None) -> ReviewService:
        return ReviewService(self.store, grader or _GraderUnavailable(), self.rubric)

    def close(self) -> None:
        if self._store is not None:
            self._store.close()


def _env(ctx: typer.Context) -> Env:
    return ctx.obj


def _fail(message: str) -> None:
    err_console.print(f"[red]error:[/] {escape(message)}")
    raise typer.Exit(1)


@contextmanager
def _user_errors() -> Iterator[None]:
    """Show expected errors (bad config, invalid review action, missing key) without a traceback."""
    try:
        yield
    except (ValueError, LLMConfigError, GitError) as exc:
        _fail(str(exc))


def _submission_id(env: Env, raw: str) -> str:
    raw = raw.strip()
    sid = raw if ":" in raw else Submission.make_id(env.config.assignment_id, raw)
    try:
        env.store.get_submission(sid)
    except KeyError:
        _fail(f"no submission {sid!r}; run `ta fetch` first or check `ta review list`")
    return sid


def _fmt(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:g}"


def _status_text(status: ReviewStatus) -> str:
    return f"[{_STATUS_STYLE[status]}]{status.value}[/]"


def _parse_statuses(values: Optional[list[str]]) -> Optional[list[ReviewStatus]]:
    if not values:
        return None
    out: list[ReviewStatus] = []
    for value in values:
        key = value.strip().lower().replace("-", "_")
        if key == "pending":
            key = ReviewStatus.PENDING_REVIEW.value
        try:
            out.append(ReviewStatus(key))
        except ValueError:
            options = ", ".join(s.value for s in ReviewStatus)
            _fail(f"unknown status {value!r}; choose from: pending, {options}")
    return out


def _scores_table(title: str, scores: list[CriterionScore], rubric: Optional[Rubric]) -> Table:
    table = Table(title=title, show_lines=True)
    table.add_column("Criterion")
    table.add_column("Level")
    table.add_column("Points", justify="right")
    table.add_column("Justification")
    table.add_column("Evidence")
    for score in scores:
        name, max_points = score.criterion_id, None
        if rubric is not None:
            try:
                crit = rubric.criterion(score.criterion_id)
                name, max_points = f"{crit.name} ({crit.id})", crit.max_points
            except KeyError:
                pass
        table.add_row(
            escape(name),
            escape(score.level_label or "—"),
            f"{_fmt(score.points)}/{_fmt(max_points)}" if max_points is not None else _fmt(score.points),
            escape(score.justification),
            escape("\n".join(score.evidence) or "—"),
        )
    return table


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path,
        typer.Option("--config", "-c", envvar="TA_CONFIG", help="Path to config.yaml."),
    ] = Path("config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="More logging.")] = False,
) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    env = Env(config)
    ctx.obj = env
    ctx.call_on_close(env.close)


# --------------------------------------------------------------------------- #
# fetch
# --------------------------------------------------------------------------- #


@app.command()
def fetch(ctx: typer.Context) -> None:
    """Clone or pull student submissions from GitHub and store them."""
    env = _env(ctx)
    with _user_errors():
        cfg = env.config
        source = build_source(cfg.source_mapping(), cfg.files_mapping())
        known = {r.submission.id for r in env.store.list_records(cfg.assignment_id)}
        try:
            with console.status("Fetching submissions from GitHub..."):
                submissions = source.list_submissions(cfg.assignment_id)
        except (ValueError, GitError):
            raise
        except Exception as exc:  # e.g. PyGithub errors (bad token, unknown org)
            _fail(f"fetch failed: {type(exc).__name__}: {exc}")

        table = Table(title=f"Fetched {len(submissions)} submission(s) for {cfg.assignment_id}")
        table.add_column("Student")
        table.add_column("Commit")
        table.add_column("Files", justify="right")
        table.add_column("Readable", justify="right")
        table.add_column("Note")
        for sub in submissions:
            env.store.upsert_submission(sub)
            notes: list[str] = []
            if sub.id not in known:
                notes.append("new")
            if not sub.files:
                notes.append("[yellow]no gradable files[/]")
            if env.store.is_stale(env.store.get_record(sub.id)):
                notes.append("[yellow]code changed since last grade[/]")
            table.add_row(
                escape(sub.student_id),
                sub.origin.commit_sha[:12],
                str(len(sub.files)),
                str(sum(1 for f in sub.files if f.content)),
                ", ".join(notes),
            )
        console.print(table)

        failures: dict[str, str] = dict(getattr(source, "failures", {}) or {})
        if failures:
            ftable = Table(title=f"[red]{len(failures)} student(s) could not be fetched[/]")
            ftable.add_column("Student")
            ftable.add_column("Error")
            for student_id, error in sorted(failures.items()):
                ftable.add_row(escape(student_id), escape(error))
            console.print(ftable)

        fetched = {s.id for s in submissions}
        failed = {Submission.make_id(cfg.assignment_id, s) for s in failures}
        missing = sorted(known - fetched - failed)
        if missing:
            console.print(
                "[yellow]Previously stored but not found in this fetch:[/] "
                + escape(", ".join(missing))
            )
    console.print("Next: [bold]ta grade[/]")


# --------------------------------------------------------------------------- #
# grade
# --------------------------------------------------------------------------- #


@app.command()
def grade(
    ctx: typer.Context,
    student: Annotated[
        Optional[list[str]],
        typer.Option("--student", "-s", help="Grade only this student (repeatable)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Also regrade submissions that already have a pending or final grade."),
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Don't ask before replacing final grades.")
    ] = False,
) -> None:
    """Grade ungraded, refuted and failed submissions with the AI. New grades are pending review."""
    env = _env(ctx)
    with _user_errors():
        cfg = env.config
        rubric = env.rubric
        if student:
            records = [env.store.get_record(_submission_id(env, s)) for s in student]
        else:
            records = env.store.list_records(cfg.assignment_id)
        if not records:
            _fail("no submissions stored yet; run `ta fetch` first")
        todo = [r for r in records if force or needs_grading(r)]
        if not todo:
            console.print(
                "Nothing to grade: every submission is pending review or final. "
                "Use --force to regrade anyway."
            )
            return
        finals = [r for r in todo if r.status in _FINAL]
        if finals and not yes:
            typer.confirm(
                f"{len(finals)} submission(s) already have a final grade. Regrading replaces it "
                "with a new pending AI grade that you must review again. Continue?",
                abort=True,
            )
        service = env.service(env.grader())  # fails fast if the API key is missing

    graded = failed = skipped = 0
    for i, record in enumerate(todo, start=1):
        sid = record.submission.id
        console.print(f"{escape(f'[{i}/{len(todo)}]')} grading {escape(sid)} ...")
        try:
            result = service.regrade(sid, rubric, force=force)
        except ReviewError as exc:
            skipped += 1
            console.print(f"  [yellow]skipped:[/] {escape(str(exc))}")
            continue
        except Exception as exc:  # transport/auth/rate-limit errors: stop the whole run
            _fail(
                f"grading stopped at {sid}: {type(exc).__name__}: {exc}. "
                f"{graded + failed} attempt(s) before it were saved; rerun `ta grade` to continue."
            )
        attempt = result.latest_attempt
        if attempt is not None and attempt.is_valid:
            graded += 1
            console.print(
                f"  {_fmt(attempt.total_points)}/{_fmt(attempt.max_points)} "
                f"{_status_text(result.status)}"
            )
        else:
            failed += 1
            error = attempt.error if attempt is not None else "no attempt stored"
            console.print(f"  [red]grading failed:[/] {escape(error or '')}")

    console.print(
        f"\nDone: {graded} graded, {failed} failed, {skipped} skipped. "
        "New grades are [yellow]pending review[/]; nothing is final until you approve or "
        "override it. Next: [bold]ta review list --status pending[/]"
    )
    if failed:
        console.print(
            "Failed attempts can be retried with `ta grade`, or graded by hand with "
            "`ta review refute <student> -m ... --override crit=points ...`."
        )


# --------------------------------------------------------------------------- #
# review
# --------------------------------------------------------------------------- #


@review_app.command("list")
def list_cmd(
    ctx: typer.Context,
    status: Annotated[
        Optional[list[str]],
        typer.Option("--status", help="Filter by status (repeatable): pending, approved, refuted, overridden, ungraded."),
    ] = None,
) -> None:
    """Table of students with AI score, final score and review status."""
    env = _env(ctx)
    with _user_errors():
        statuses = _parse_statuses(status)
        records = env.store.list_records(env.config.assignment_id, statuses=statuses)
        rubric_max = env.rubric.total_points

    table = Table(title=f"{env.config.assignment_id}: {len(records)} submission(s)")
    table.add_column("Student")
    table.add_column("Status")
    table.add_column("AI score", justify="right")
    table.add_column("Final", justify="right")
    table.add_column("Note")
    counts: dict[ReviewStatus, int] = {}
    for record in records:
        st = record.status
        counts[st] = counts.get(st, 0) + 1
        attempt = record.latest_attempt
        max_points = attempt.max_points if attempt else rubric_max
        notes: list[str] = []
        if attempt is not None and not attempt.is_valid:
            ai = "[red]error[/]"
            notes.append("grading failed")
        else:
            ai = f"{_fmt(record.provisional_score)}/{_fmt(max_points)}" if attempt else "—"
        if env.store.is_stale(record):
            notes.append("[yellow]code changed since grading[/]")
        final = record.final_score
        table.add_row(
            escape(record.submission.student_id),
            _status_text(st),
            ai,
            f"{_fmt(final)}/{_fmt(max_points)}" if final is not None else "—",
            ", ".join(notes),
        )
    console.print(table)
    if counts:
        console.print(
            "  ".join(f"{_status_text(s)}: {n}" for s, n in sorted(counts.items(), key=lambda kv: kv[0].value))
        )


@review_app.command("show")
def show(
    ctx: typer.Context,
    submission: Annotated[str, typer.Argument(help="Student id (or full submission id).")],
    history: Annotated[
        bool, typer.Option("--history", help="Also list earlier attempts and decisions.")
    ] = False,
) -> None:
    """Per-criterion scores, justifications, evidence and the review decision."""
    env = _env(ctx)
    with _user_errors():
        sid = _submission_id(env, submission)
        record = env.store.get_record(sid)
        rubric = env.rubric

    sub = record.submission
    attempt = record.latest_attempt
    max_points = attempt.max_points if attempt else rubric.total_points
    console.rule(f"{escape(sub.student_id)}  ({escape(sub.id)})")
    final = record.final_score
    console.print(
        f"Status: {_status_text(record.status)}    Final score: "
        + (f"{_fmt(final)}/{_fmt(max_points)}" if final is not None else "— (not final)")
    )
    console.print(
        f"Source: {escape(sub.origin.repo_url)} @ {sub.origin.commit_sha[:12]}"
        + (f"  {escape(sub.origin.path)}" if sub.origin.path else "")
        + f"  ({len(sub.files)} file(s))"
    )
    if attempt is None:
        console.print("Not graded yet. Run [bold]ta grade[/].")
        return
    if env.store.is_stale(record):
        console.print(
            "[yellow]The student's files changed since this attempt was graded.[/] "
            f"Consider `ta review regrade {escape(sub.student_id)} --force`."
        )

    console.print(
        f"Attempt [bold]{attempt.id}[/], graded {attempt.created_at:%Y-%m-%d %H:%M} UTC by "
        f"{escape(attempt.model)} ({escape(attempt.prompt_version)}), rubric "
        f"{escape(attempt.rubric_id)} v{attempt.rubric_version}"
    )
    same_rubric = (attempt.rubric_id, attempt.rubric_version) == (rubric.id, rubric.version)
    if not same_rubric:
        console.print(
            f"[yellow]Graded with a different rubric than the loaded one "
            f"({escape(rubric.id)} v{rubric.version}).[/]"
        )
    if attempt.regrade_guidance:
        console.print(f"Regrade guidance: {escape(attempt.regrade_guidance)}")

    if not attempt.is_valid:
        console.print(f"[red]Grading failed:[/] {escape(attempt.error or '')}")
    else:
        console.print(_scores_table("AI scores", attempt.scores, rubric if same_rubric else None))
        label = "final" if record.status == ReviewStatus.APPROVED else "provisional"
        console.print(
            f"AI total: [bold]{_fmt(attempt.total_points)}/{_fmt(attempt.max_points)}[/] ({label})"
        )
        if attempt.overall_feedback:
            console.print(f"\nFeedback for the student:\n{escape(attempt.overall_feedback)}")

    decision = record.latest_decision
    if decision is not None and decision.attempt_id == attempt.id:
        console.print(
            f"\nDecision: [bold]{decision.decision}[/] by {escape(decision.reviewer)} on "
            f"{decision.created_at:%Y-%m-%d %H:%M} UTC"
            + (f": {escape(decision.comment)}" if decision.comment else "")
        )
        if decision.override_scores:
            console.print(
                _scores_table("Professor override (final)", decision.override_scores, rubric if same_rubric else None)
            )

    sid_arg = escape(sub.student_id)
    if record.status == ReviewStatus.PENDING_REVIEW:
        if attempt.is_valid:
            console.print(f"\nApprove:  ta review approve {sid_arg} --attempt {attempt.id}")
        console.print(
            f"Refute:   ta review refute {sid_arg} --attempt {attempt.id} -m \"why\" "
            "[--override crit=points ...]"
        )
    elif record.status == ReviewStatus.REFUTED:
        console.print(f"\nRegrade with your comment as guidance:  ta review regrade {sid_arg}")

    if history:
        console.rule("History")
        for past, decisions in env.service().history(sid):
            total = f"{_fmt(past.total_points)}/{_fmt(past.max_points)}" if past.is_valid else "error"
            console.print(f"{past.created_at:%Y-%m-%d %H:%M}  attempt {past.id}  {total}")
            for d in decisions:
                extra = " (with overrides)" if d.override_scores else ""
                console.print(
                    f"    {d.created_at:%Y-%m-%d %H:%M}  {d.decision}{extra} by "
                    f"{escape(d.reviewer)}" + (f": {escape(d.comment)}" if d.comment else "")
                )


@review_app.command()
def approve(
    ctx: typer.Context,
    submission: Annotated[str, typer.Argument(help="Student id (or full submission id).")],
    message: Annotated[Optional[str], typer.Option("--message", "-m", help="Optional comment.")] = None,
    attempt: Annotated[
        Optional[str],
        typer.Option("--attempt", help="Attempt id you reviewed (refuses if a newer attempt exists)."),
    ] = None,
    reviewer: Annotated[Optional[str], typer.Option("--reviewer", help="Defaults to `reviewer` in config.")] = None,
) -> None:
    """Approve the latest AI grade; its total becomes the final score."""
    env = _env(ctx)
    with _user_errors():
        sid = _submission_id(env, submission)
        record = env.service().approve(
            sid, reviewer or env.config.reviewer, message or "", attempt_id=attempt
        )
    max_points = record.latest_attempt.max_points if record.latest_attempt else None
    console.print(
        f"[green]Approved[/] {escape(sid)}: final score "
        f"{_fmt(record.final_score)}/{_fmt(max_points)}"
    )


@review_app.command()
def refute(
    ctx: typer.Context,
    submission: Annotated[str, typer.Argument(help="Student id (or full submission id).")],
    message: Annotated[
        str, typer.Option("--message", "-m", help="Required: why; also guides the regrade.")
    ],
    override: Annotated[
        Optional[list[str]],
        typer.Option(
            "--override",
            "-o",
            help="criterion=points or criterion=Level (repeatable). Makes your scores final.",
        ),
    ] = None,
    attempt: Annotated[
        Optional[str],
        typer.Option("--attempt", help="Attempt id you reviewed (refuses if a newer attempt exists)."),
    ] = None,
    reviewer: Annotated[Optional[str], typer.Option("--reviewer", help="Defaults to `reviewer` in config.")] = None,
) -> None:
    """Refute the latest AI grade, optionally overriding criterion scores."""
    env = _env(ctx)
    with _user_errors():
        sid = _submission_id(env, submission)
        service = env.service()
        who = reviewer or env.config.reviewer
        if override:
            record = service.refute_with_overrides(
                sid, who, message, parse_override_args(override), attempt_id=attempt
            )
        else:
            record = service.refute(sid, who, message, attempt_id=attempt)

    max_points = record.latest_attempt.max_points if record.latest_attempt else None
    if record.status == ReviewStatus.OVERRIDDEN:
        console.print(
            f"[cyan]Overridden[/] {escape(sid)}: final score "
            f"{_fmt(record.final_score)}/{_fmt(max_points)}"
        )
    else:
        console.print(
            f"[red]Refuted[/] {escape(sid)}. Run `ta review regrade "
            f"{escape(record.submission.student_id)}` (your comment guides the regrade) or "
            "`ta grade` to regrade all refuted submissions."
        )


@review_app.command()
def regrade(
    ctx: typer.Context,
    submission: Annotated[str, typer.Argument(help="Student id (or full submission id).")],
    force: Annotated[
        bool, typer.Option("--force", help="Regrade even if the grade is pending or final.")
    ] = False,
) -> None:
    """Regrade one submission with the AI. The new grade is pending review."""
    env = _env(ctx)
    with _user_errors():
        sid = _submission_id(env, submission)
        service = env.service(env.grader())
        rubric = env.rubric
        try:
            record = service.regrade(sid, rubric, force=force)
        except ReviewError:
            raise
        except Exception as exc:  # transport/auth/rate-limit errors
            _fail(f"regrade failed: {type(exc).__name__}: {exc}")
    attempt = record.latest_attempt
    if attempt is not None and attempt.is_valid:
        console.print(
            f"Regraded {escape(sid)}: {_fmt(attempt.total_points)}/{_fmt(attempt.max_points)} "
            f"{_status_text(record.status)}. Review with `ta review show "
            f"{escape(record.submission.student_id)}`."
        )
    else:
        console.print(
            f"[red]Grading failed[/] for {escape(sid)}: "
            f"{escape(attempt.error if attempt and attempt.error else 'unknown error')}"
        )


# --------------------------------------------------------------------------- #
# metrics / export
# --------------------------------------------------------------------------- #


@app.command()
def metrics(
    ctx: typer.Context,
    include_pending: Annotated[
        bool,
        typer.Option("--include-pending", help="Also include provisional AI scores (preview only)."),
    ] = False,
) -> None:
    """Lowest, highest and average score (final grades only, by default)."""
    env = _env(ctx)
    with _user_errors():
        rubric = env.rubric
        records = env.store.list_records(env.config.assignment_id)
        result = compute_metrics(records, rubric.total_points, include_pending=include_pending)

    if result.count == 0:
        what = "graded" if include_pending else "approved or overridden"
        console.print(f"No scores to summarize: {len(records)} submission(s) stored, none {what}.")
        if not include_pending:
            console.print(
                "Approve or override grades with `ta review`, or preview with "
                "`ta metrics --include-pending`."
            )
        return

    names = {r.submission.id: r.submission.student_id for r in records}

    def pct(value: Optional[float]) -> str:
        if value is None or result.max_possible <= 0:
            return "—"
        return f"{100 * value / result.max_possible:.1f}%"

    title = "Final grades" if not include_pending else "Final grades + provisional AI scores (preview)"
    table = Table(title=title)
    table.add_column("Metric")
    table.add_column("Score", justify="right")
    table.add_column("Percent", justify="right")
    table.add_column("Students")
    table.add_row(
        "Lowest", _fmt(result.lowest), pct(result.lowest),
        escape(", ".join(names.get(i, i) for i in result.lowest_submission_ids)),
    )
    table.add_row(
        "Highest", _fmt(result.highest), pct(result.highest),
        escape(", ".join(names.get(i, i) for i in result.highest_submission_ids)),
    )
    table.add_row(
        "Average", f"{result.average:.2f}" if result.average is not None else "—",
        pct(result.average), "",
    )
    console.print(table)
    console.print(
        f"Included {result.count} submission(s) "
        f"({', '.join(s.value for s in result.included_statuses)}); excluded "
        f"{result.excluded_count}. Maximum possible: {_fmt(result.max_possible)} points."
    )
    if include_pending:
        console.print("[yellow]Includes provisional AI scores that you have not approved yet.[/]")

    included = set(result.included_statuses)
    mismatched = [
        r.submission.student_id
        for r in records
        if r.status in included
        and r.latest_attempt is not None
        and (r.latest_attempt.rubric_id, r.latest_attempt.rubric_version) != (rubric.id, rubric.version)
    ]
    if mismatched:
        console.print(
            f"[yellow]Graded with a different rubric version than {escape(rubric.id)} "
            f"v{rubric.version}:[/] {escape(', '.join(mismatched))}"
        )


@app.command()
def export(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(help="CSV file to write.")] = Path("grades.csv"),
) -> None:
    """Write grades to CSV. Only approved or overridden grades get a final score."""
    env = _env(ctx)
    with _user_errors():
        rubric = env.rubric
        records: list[GradeRecord] = env.store.list_records(env.config.assignment_id)

    path.parent.mkdir(parents=True, exist_ok=True)
    final_count = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "student_id", "student_name", "submission_id", "status", "final_score",
                "max_points", "percent", "reviewer", "decided_at", "commit_sha",
            ]
        )
        for record in records:
            attempt = record.latest_attempt
            decision = record.latest_decision
            final = record.final_score
            max_points = attempt.max_points if attempt else rubric.total_points
            is_final = final is not None
            final_count += is_final
            writer.writerow(
                [
                    record.submission.student_id,
                    record.submission.student_name or "",
                    record.submission.id,
                    record.status.value,
                    f"{final:g}" if is_final else "",
                    f"{max_points:g}",
                    f"{100 * final / max_points:.1f}" if is_final and max_points else "",
                    decision.reviewer if is_final and decision else "",
                    decision.created_at.isoformat() if is_final and decision else "",
                    record.submission.origin.commit_sha,
                ]
            )
    console.print(
        f"Wrote {len(records)} row(s) to {escape(str(path))}: {final_count} with a final grade, "
        f"{len(records) - final_count} without (pending, refuted or ungraded)."
    )
