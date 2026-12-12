"""Workflow rehearsal: run the GitHub workflows over past weeks of 2026, locally.

    uv run python scripts/rehearse.py --from 2026-06-01 --to 2026-06-28 \\
        --work-dir /tmp/rehearsal --force-retrain 2026-06-08T05:30:00-04:00 \\
        --dry-run-morning 2026-06-10T09:30:00-04:00 --rerun-days 2026-06-14,2026-06-28,2026-06-29

GitHub only dispatches workflows from the default branch, and the rehearsal
must not touch GitHub, so it plays the workflows here, as the runner would:

- the schedule: every cron entry of morning.yml, lineup.yml, night.yml and
  retrain.yml (read from the YAML) fires at its UTC instants over the New
  York days `--from`..`--to` (plus the night and retrain runs of the day
  after, which record the last day's results), in time order;
- each run executes the shared job's steps (`.github/workflows/pipeline.yml`)
  with bash as the runner does: "Run the pipeline" (the very script of the
  YAML, with the inputs the caller workflow passes: mode, expect-et-hour,
  check-hour, force; `now` = the cron instant, as a dispatch with `now`
  would), "Show data changes", then "Commit data" (git add/commit, then
  `git pull --rebase && git push` to a local bare repository); what a run
  leaves uncommitted is thrown away, as with a runner's workspace;
- `uv` is a stand-in that runs this checkout's `mlb-predictor` with
  `--replay-store <data dir>` added to `run` commands: the live API cannot
  tell what it said on a past day, so the games of the repository's data/
  are served as they were known at `--now` (`simulation.StoreReplaySource`:
  scheduled before first pitch, lineups 3 h before, results and box scores
  from 04:00 ET the day after);
- the repository the workflows commit to starts as a copy of data/ cut to
  what was known before `--from` (games, lineups and box scores before that
  day; predictions, model versions and feature vectors made before then).
  It lives in `--work-dir`, never in this checkout.

Optional manual dispatches: `--force-retrain AT` (retrain.yml with force,
check_hour off, now=AT, committed) and `--dry-run-morning AT` (morning.yml
with dry_run, check_hour off: shows the changes, commits nothing, and the
workspace is thrown away as on a runner). `--rerun-days` runs every event of
those New York days twice in a row (a re-run of the workflow).

Then it checks the outcome (`verify`) and renders the app's pages over the
rehearsal's data with Streamlit's AppTest, and writes `summary.json` in the
work dir.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from mlb_predictor.cli import parse_et_hours
from mlb_predictor.clock import ET, to_et
from mlb_predictor.source import ELIGIBLE_GAME_TYPES
from mlb_predictor.store import Store

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
APP = ROOT / "app" / "streamlit_app.py"
# Caller workflows, in the order they run when two fire at the same instant.
CALLERS = ("night.yml", "retrain.yml", "morning.yml", "lineup.yml")
GUARD_MESSAGE = "not the expected hour"

# Tables cut at the rehearsal start: column, and whether it is a day or an instant.
_CUT = {
    "games": ("official_date", "day"),
    "lineups": ("official_date", "day"),
    "pitcher_appearances": ("official_date", "day"),
    "batter_games": ("official_date", "day"),
    "predictions": ("made_at", "instant"),
    "models": ("trained_at", "instant"),
    "features": ("as_of", "instant"),
}


@dataclass(frozen=True)
class Schedule:
    workflow: str
    mode: str
    expect_et_hour: str
    crons: tuple[str, ...]


@dataclass(frozen=True)
class Event:
    at: datetime  # UTC
    workflow: str
    mode: str
    expect_et_hour: str
    check_hour: bool = True
    force: bool = False
    dry_run: bool = False
    dispatch: bool = False  # a manual dispatch, not a scheduled run
    rerun: bool = False

    @property
    def day(self) -> date:
        return to_et(self.at).date()


@dataclass
class Outcome:
    event: Event
    exit_code: int
    guarded: bool  # stopped by the ET hour guard
    committed: bool
    seconds: float
    output: str
    changed_predictions: list[str] = field(default_factory=list)


# --- the workflows ---------------------------------------------------------


def _triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on` as True


def schedules(workflows: Path = WORKFLOWS) -> list[Schedule]:
    """The scheduled runs of the caller workflows, as their YAML defines them."""
    found = []
    for name in CALLERS:
        workflow = yaml.safe_load((workflows / name).read_text())
        (job,) = workflow["jobs"].values()
        crons = tuple(entry["cron"] for entry in _triggers(workflow)["schedule"])
        found.append(Schedule(name, job["with"]["mode"], job["with"]["expect-et-hour"], crons))
    return found


def job_steps(workflows: Path = WORKFLOWS) -> dict[str, str]:
    """The shell scripts of the shared job's steps, by step name."""
    pipeline = yaml.safe_load((workflows / "pipeline.yml").read_text())
    (job,) = pipeline["jobs"].values()
    return {step["name"]: step["run"] for step in job["steps"] if "run" in step}


def _field(text: str, top: int) -> list[int]:
    values: set[int] = set()
    for part in text.split(","):
        if part == "*":
            values |= set(range(top))
        else:
            first, _, last = part.partition("-")
            values |= set(range(int(first), int(last or first) + 1))
    return sorted(values)


def fire_times(cron: str, start: datetime, end: datetime) -> list[datetime]:
    """UTC instants in [start, end) at which a daily cron entry fires."""
    minute, hour, day, month, weekday = cron.split()
    if (day, month, weekday) != ("*", "*", "*"):
        raise ValueError(f"only daily crons are rehearsed, got {cron!r}")
    instants = []
    midnight = start.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    while midnight < end:
        for h in _field(hour, 24):
            for m in _field(minute, 60):
                at = midnight.replace(hour=h, minute=m)
                if start <= at < end:
                    instants.append(at)
        midnight += timedelta(days=1)
    return instants


def window(first: date, last: date) -> tuple[datetime, datetime]:
    """From midnight ET of `first` to 07:00 ET of the day after `last`: the
    night and retrain runs of that morning record `last`'s results."""
    start = datetime.combine(first, datetime.min.time(), ET)
    end = datetime.combine(last + timedelta(days=1), datetime.min.time(), ET) + timedelta(hours=7)
    return start.astimezone(UTC), end.astimezone(UTC)


def timeline(plans: Iterable[Schedule], first: date, last: date) -> list[Event]:
    """Every scheduled run of the workflows over New York days `first`..`last`."""
    start, end = window(first, last)
    events = [
        Event(at, plan.workflow, plan.mode, plan.expect_et_hour)
        for plan in plans
        for cron in plan.crons
        for at in fire_times(cron, start, end)
    ]
    return sorted(events, key=lambda e: (e.at, CALLERS.index(e.workflow)))


# --- the repository the workflows commit to ---------------------------------


def truncated_copy(truth: Path, dest: Path, first: date) -> None:
    """Copy data dir `truth` to `dest`, keeping only what was known before
    midnight ET of `first`."""
    instant = datetime.combine(first, datetime.min.time(), ET)
    for file in sorted(truth.rglob("*.parquet")):
        target = dest / file.relative_to(truth)
        cut = _CUT.get(file.parent.name)
        if cut is None:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
            continue
        column, kind = cut
        table = pq.read_table(file)
        bound = first if kind == "day" else instant
        kept = table.filter(pc.less(table[column], pa.scalar(bound, type=table[column].type)))
        if kept.num_rows:
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(kept, target, compression="zstd")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def make_repository(truth: Path, work: Path, first: date) -> Path:
    """`work`/repo (data/ cut at `first`, committed) with `work`/remote.git as origin."""
    work.mkdir(parents=True)
    remote, repo = work / "remote.git", work / "repo"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "rehearsal")
    _git(repo, "config", "user.email", "rehearsal@localhost")
    truncated_copy(truth, repo / "data", first)
    _git(repo, "add", "-A", "data")
    _git(repo, "commit", "-q", "-m", f"data known before {first}")
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "push", "-q", "-u", "origin", "main")
    return repo


UV_STAND_IN = """\
#!/usr/bin/env bash
# Rehearsal stand-in for `uv run mlb-predictor ...`: this checkout's CLI, with
# past games served from a data dir as known at --now instead of the live API.
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$1" != run ] || [ "$2" != mlb-predictor ]; then
  echo "rehearsal: unexpected 'uv $*'" >&2
  exit 2
fi
shift 2
extra=()
if [ "$1" = run ]; then extra=(--replay-store "$REHEARSAL_TRUTH"); fi
exec "$REHEARSAL_CLI" "$@" "${extra[@]}"
"""


def _stand_in(work: Path) -> Path:
    bin_dir = work / "bin"
    bin_dir.mkdir(exist_ok=True)
    uv = bin_dir / "uv"
    uv.write_text(UV_STAND_IN)
    uv.chmod(0o755)
    return bin_dir


# --- running the workflows --------------------------------------------------


class Rehearsal:
    def __init__(self, truth: Path, work: Path, first: date) -> None:
        self.truth = truth
        self.repo = make_repository(truth, work, first)
        self.bin = _stand_in(work)
        self.steps = job_steps()
        self.cli = Path(sys.executable).parent / "mlb-predictor"
        self.predictions = self._predictions()

    def execute(self, event: Event) -> Outcome:
        """One run of the shared job for `event`, step by step as on a runner."""
        started = time.monotonic()
        head = _git(self.repo, "rev-parse", "HEAD")
        inputs = {
            "MODE": event.mode,
            "EXPECT_ET_HOUR": event.expect_et_hour,
            "CHECK_HOUR": str(event.check_hour).lower(),
            "NOW": event.at.isoformat(),
            "FORCE": str(event.force).lower(),
        }
        run = self._step("Run the pipeline", inputs)
        output = run.stdout + run.stderr
        show = self._step("Show data changes", {})
        output += f"\n$ git status --short -- data\n{show.stdout}"
        if not event.dry_run:
            commit = self._step("Commit data", {"MODE": event.mode, "NOW": event.at.isoformat()})
            output += commit.stdout + commit.stderr
            if commit.returncode:
                raise RuntimeError(f"commit step failed for {event}:\n{output}")
        # The runner's workspace is thrown away: what was not committed is lost (a dry
        # run; a lineup run that only refreshed game states).
        _git(self.repo, "reset", "-q", "--", "data")
        _git(self.repo, "checkout", "--", "data")
        _git(self.repo, "clean", "-fdq", "--", "data")
        before, self.predictions = self.predictions, self._predictions()
        changed = [
            f"{pk} {kind}"
            for (pk, kind), row in before.items()
            if self.predictions.get((pk, kind)) != row
        ]
        return Outcome(
            event=event,
            exit_code=run.returncode,
            guarded=GUARD_MESSAGE in run.stdout,
            committed=_git(self.repo, "rev-parse", "HEAD") != head,
            seconds=time.monotonic() - started,
            output=output,
            changed_predictions=changed,
        )

    def _step(self, name: str, inputs: dict[str, str]) -> subprocess.CompletedProcess:
        env = {
            **os.environ,
            **inputs,
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "REHEARSAL_TRUTH": str(self.truth),
            "REHEARSAL_CLI": str(self.cli),
        }
        return subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", self.steps[name]],
            cwd=self.repo,
            env=env,
            capture_output=True,
            text=True,
        )

    def _predictions(self) -> dict[tuple[int, str], tuple]:
        files = sorted((self.repo / "data" / "predictions").glob("*.parquet"))
        rows = [r for f in files for r in pq.read_table(f).to_pylist()]
        return {(r["game_pk"], r["kind"]): tuple(sorted(r.items(), key=str)) for r in rows}


def rehearse(
    truth: Path,
    work: Path,
    first: date,
    last: date,
    *,
    dispatches: Sequence[Event] = (),
    rerun_days: Iterable[date] = (),
    workflows: Iterable[str] = CALLERS,
    progress: bool = False,
    log: Path | None = None,
) -> tuple[Rehearsal, list[Outcome]]:
    """Play the scheduled runs (and `dispatches`) over `first`..`last`."""
    plans = [s for s in schedules() if s.workflow in set(workflows)]
    events = sorted(
        [*timeline(plans, first, last), *dispatches],
        key=lambda e: (e.at, CALLERS.index(e.workflow)),
    )
    rerun = set(rerun_days)
    rehearsal = Rehearsal(truth, work, first)
    outcomes = []
    for event in events:
        runs = [event, Event(**{**asdict(event), "rerun": True})] if event.day in rerun else [event]
        for e in runs:
            outcome = rehearsal.execute(e)
            outcomes.append(outcome)
            if log is not None:
                with log.open("a") as out:
                    out.write(json.dumps({**asdict(outcome), "line": _describe(outcome)},
                                         default=str) + "\n")  # fmt: skip
            if progress and not outcome.guarded:
                print(_describe(outcome), flush=True)
    return rehearsal, outcomes


def _describe(outcome: Outcome) -> str:
    e = outcome.event
    tags = [t for t, on in (("dispatch", e.dispatch), ("rerun", e.rerun), ("dry run", e.dry_run),
                            ("force", e.force)) if on]  # fmt: skip
    last = [line for line in outcome.output.splitlines() if line.strip()][:3]
    head = f"{to_et(e.at):%Y-%m-%d %H:%M} ET {e.workflow:12}"
    flags = f" [{', '.join(tags)}]" if tags else ""
    return (
        f"{head}{flags} exit {outcome.exit_code}, "
        f"{'commit' if outcome.committed else 'no commit'}, {outcome.seconds:.1f}s: "
        + " | ".join(last[1:2] or last)
    )


# --- checks -----------------------------------------------------------------


def verify(rehearsal: Rehearsal, outcomes: Sequence[Outcome], first: date, last: date) -> dict:
    """What the rehearsal did, and every rule it broke (`problems`)."""
    problems: list[str] = []
    truth, store = Store(rehearsal.truth), Store(rehearsal.repo / "data")
    scheduled = [o for o in outcomes if not o.event.dispatch and not o.event.rerun]

    # Runs, the guard, commits.
    runs: dict[str, Counter] = defaultdict(Counter)
    for o in outcomes:
        kind = "rerun" if o.event.rerun else "dispatch" if o.event.dispatch else "scheduled"
        r = runs[o.event.workflow]
        r[f"{kind} runs"] += 1
        r["guarded"] += o.guarded
        r["commits"] += o.committed
        r["failed runs"] += o.exit_code != 0
        r["seconds"] += round(o.seconds)
        if o.exit_code:
            problems.append(f"{_describe(o)}: exit {o.exit_code}")
        if o.guarded and o.committed:
            problems.append(f"{_describe(o)}: a run stopped by the guard committed")
        if o.event.rerun and o.committed:
            problems.append(f"{_describe(o)}: a re-run committed changes")
        if o.event.dry_run and o.committed:
            problems.append(f"{_describe(o)}: a dry run committed")
        if o.changed_predictions:
            problems.append(f"{_describe(o)}: rewrote predictions {o.changed_predictions[:5]}")
    guard_days: dict[str, Counter] = defaultdict(Counter)
    plans = {s.workflow: s for s in schedules()}
    for o in scheduled:
        if first <= o.event.day <= last:
            guard_days[o.event.workflow][(o.event.day, o.guarded)] += 1
    for workflow, counts in guard_days.items():
        hours = parse_et_hours(plans[workflow].expect_et_hour)
        for day in _days(first, last):
            ran, stopped = counts[(day, False)], counts[(day, True)]
            fired = sum(len(fire_times(c, *window(day, day))) for c in plans[workflow].crons) - len(
                _next_morning_fires(plans[workflow], day)
            )
            if ran != len(hours) or ran + stopped != fired:
                problems.append(
                    f"{workflow} on {day}: {ran} runs past the guard (want {len(hours)}), "
                    f"{stopped} stopped, {fired} fired"
                )

    # Predictions.
    games = {
        r["game_pk"]: r
        for r in truth.query(
            "SELECT * FROM games WHERE official_date BETWEEN ? AND ? ORDER BY game_pk",
            [first, last],
        )
    }
    eligible = {
        pk
        for pk, g in games.items()
        if g["game_type"] in ELIGIBLE_GAME_TYPES and g["status_code"] not in ("D", "C")
    }
    start = datetime.combine(first, datetime.min.time(), ET)
    made = store.query(
        "SELECT * FROM predictions WHERE made_at >= ? ORDER BY game_pk, kind", [start]
    )
    keys = Counter((p["game_pk"], p["kind"]) for p in made)
    duplicated = [k for k, n in keys.items() if n > 1]
    if duplicated:
        problems.append(f"duplicated predictions: {duplicated[:5]}")
    morning = {p["game_pk"]: p for p in made if p["kind"] == "morning"}
    final = {p["game_pk"]: p for p in made if p["kind"] == "final"}
    if set(morning) != eligible:
        problems.append(
            f"morning predictions: {len(eligible - set(morning))} eligible games without one "
            f"{sorted(eligible - set(morning))[:5]}, {len(set(morning) - eligible)} for "
            f"other games {sorted(set(morning) - eligible)[:5]}"
        )
    for pk, p in morning.items():
        local = to_et(p["made_at"])
        g = games.get(pk)
        if g and (local.date() != g["official_date"] or local.hour != 10):
            problems.append(f"morning prediction of {pk} made at {local}")
    for pk, p in final.items():
        g = games.get(pk)
        if pk not in eligible or g is None:
            problems.append(f"final prediction of {pk}, not an eligible game of the span")
        elif not p["made_at"] < g["start_time"] or to_et(p["made_at"]).hour not in range(11, 23):
            problems.append(f"final prediction of {pk} made at {to_et(p['made_at'])}")
    no_final = sorted(eligible - set(final))

    # Results and box scores recorded by the night runs.
    stored = {
        r["game_pk"]: r
        for r in store.query(
            "SELECT * FROM games WHERE official_date BETWEEN ? AND ?", [first, last]
        )
    }
    with_results = [pk for pk, g in games.items() if g["home_win"] is not None]
    wrong = [
        pk
        for pk in with_results
        if pk not in stored
        or any(
            stored[pk][c] != games[pk][c]
            for c in ("status", "away_score", "home_score", "home_win")
        )
    ]
    if wrong:
        problems.append(f"results not recorded as they ended: {len(wrong)} games {wrong[:5]}")
    boxed_truth = _boxscores(truth, first, last)
    boxed = _boxscores(store, first, last)
    if boxed != boxed_truth:
        problems.append(
            f"box scores: {len(boxed_truth - boxed)} missing {sorted(boxed_truth - boxed)[:5]}"
        )
    other_rows = [pk for pk, g in stored.items() if pk in games and _row(g) != _row(games[pk])]

    # Against the season simulation (same games, data/ predictions made by simulate).
    simulated = {
        (r["game_pk"], r["kind"]): r
        for r in truth.query("SELECT * FROM predictions WHERE made_at >= ?", [start])
    }
    diffs = {
        kind: [
            abs(p["p_home"] - simulated[(p["game_pk"], kind)]["p_home"])
            for p in made
            if p["kind"] == kind and (p["game_pk"], kind) in simulated
        ]
        for kind in ("morning", "final")
    }

    return {
        "span": [first.isoformat(), last.isoformat()],
        "runs": {w: dict(c) for w, c in sorted(runs.items())},
        "commits": int(_git(rehearsal.repo, "rev-list", "--count", "HEAD")) - 1,
        "games": len(games),
        "eligible_games": len(eligible),
        "morning_predictions": len(morning),
        "final_predictions": len(final),
        "games_without_final": no_final,
        "low_confidence": sum(bool(p["low_confidence"]) for p in made),
        "model_versions": dict(Counter(p["model_version"] for p in made)),
        "results_recorded": len(with_results) - len(wrong),
        "games_with_results": len(with_results),
        "boxscores_loaded": len(boxed),
        "games_rows_differing_from_data": len(other_rows),
        "vs_simulation": {
            kind: {
                "games": len(d),
                "mean_abs_diff": sum(d) / len(d) if d else None,
                "max_abs_diff": max(d) if d else None,
                "identical": sum(x < 1e-12 for x in d),
            }
            for kind, d in diffs.items()
        },
        "metrics": _metrics(made, games),
        "problems": problems,
    }


def _row(game: dict) -> tuple:
    return tuple(game[c] for c in sorted(game) if c not in ("season_2020", "rules_2023"))


def _boxscores(store: Store, first: date, last: date) -> set[int]:
    return {
        r["game_pk"]
        for r in store.query(
            "SELECT DISTINCT game_pk FROM pitcher_appearances WHERE official_date BETWEEN ? AND ?",
            [first, last],
        )
    }


def _metrics(made: list[dict], games: dict[int, dict]) -> dict:
    from mlb_predictor.metrics import score

    out = {}
    for kind in ("morning", "final"):
        judged = [
            (p["p_home"], games[p["game_pk"]]["home_win"])
            for p in made
            if p["kind"] == kind and games.get(p["game_pk"], {}).get("home_win") is not None
        ]
        if judged:
            m = score([p for p, _ in judged], [w for _, w in judged])
            out[kind] = {
                "n_games": m.n_games,
                "log_loss": m.log_loss,
                "brier": m.brier,
                "accuracy": m.accuracy,
            }
    return out


def _days(first: date, last: date) -> list[date]:
    return [first + timedelta(days=n) for n in range((last - first).days + 1)]


def _next_morning_fires(plan: Schedule, day: date) -> list[datetime]:
    """Fires in `window(day, day)` that fall on the next New York day."""
    start, end = window(day, day)
    return [at for c in plan.crons for at in fire_times(c, start, end) if to_et(at).date() != day]


# --- the app ----------------------------------------------------------------


def check_app(data_dir: Path, day: date) -> dict[str, Any]:
    """Render each page over `data_dir` with AppTest: Hoje on `day`, Histórico,
    Modelo and the detail of `day`'s first game."""
    from streamlit.testing.v1 import AppTest

    games = Store(data_dir).query(
        "SELECT game_pk FROM predictions WHERE official_date = ? ORDER BY game_pk", [day]
    )
    pk = games[0]["game_pk"] if games else None
    pages: dict[str, Any] = {}

    def render(name: str, page: str | None, params: dict[str, str]) -> None:
        app = AppTest.from_file(str(APP), default_timeout=120)
        for key, value in params.items():
            app.query_params[key] = value
        app.run()
        if page:
            app.switch_page(page).run()
        texts = [*app.markdown, *app.caption, *app.info, *app.warning, *app.title,
                 *app.subheader, *app.metric]  # fmt: skip
        pages[name] = {
            "exception": [str(e.value) for e in app.exception],
            "errors": [str(e.value) for e in app.error],
            "elements": len(texts),
            "detail_links": sum(link.label == "Detalhe do jogo" for link in app.get("page_link")),
            "sample": [str(getattr(t, "value", ""))[:80] for t in texts[:4]],
        }

    before = os.environ.get("MLB_PREDICTOR_DATA_DIR")
    os.environ["MLB_PREDICTOR_DATA_DIR"] = str(data_dir)
    try:
        render(f"Hoje ({day})", None, {"data": day.isoformat()})
        render("Histórico", "views/historico.py", {})
        render("Modelo", "views/modelo.py", {})
        render(f"Detalhe do jogo ({pk})", "views/detalhe.py", {"jogo": str(pk)})
    finally:
        if before is None:
            os.environ.pop("MLB_PREDICTOR_DATA_DIR")
        else:
            os.environ["MLB_PREDICTOR_DATA_DIR"] = before
    return pages


# --- command line -----------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--from", dest="first", type=date.fromisoformat, required=True)
    parser.add_argument("--to", dest="last", type=date.fromisoformat, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="the known games")
    parser.add_argument("--work-dir", type=Path, required=True, help="must not exist")
    parser.add_argument("--force-retrain", type=datetime.fromisoformat, metavar="AT")
    parser.add_argument("--dry-run-morning", type=datetime.fromisoformat, metavar="AT")
    parser.add_argument("--rerun-days", default="", metavar="D,D")
    parser.add_argument("--app-day", type=date.fromisoformat, help="default: --to")
    args = parser.parse_args(argv)

    dispatches = []
    if args.force_retrain:
        at = args.force_retrain.astimezone(UTC)
        dispatches.append(
            Event(at, "retrain.yml", "retrain", "5", check_hour=False, force=True, dispatch=True)
        )
    if args.dry_run_morning:
        at = args.dry_run_morning.astimezone(UTC)
        dispatches.append(
            Event(at, "morning.yml", "morning", "10", check_hour=False, dry_run=True,
                  dispatch=True)
        )  # fmt: skip
    rerun = [date.fromisoformat(d) for d in args.rerun_days.split(",") if d]
    started = time.monotonic()
    rehearsal, outcomes = rehearse(
        args.data_dir.resolve(), args.work_dir.resolve(), args.first, args.last,
        dispatches=dispatches, rerun_days=rerun, progress=True,
        log=args.work_dir.resolve().parent / f"{args.work_dir.name}-runs.jsonl",
    )  # fmt: skip
    summary = verify(rehearsal, outcomes, args.first, args.last)
    summary["minutes"] = round((time.monotonic() - started) / 60, 1)
    try:
        summary["app"] = check_app(rehearsal.repo / "data", args.app_day or args.last)
    except Exception as error:  # still write the rest of the summary
        summary["app"] = {"check": {"exception": [repr(error)]}}
    summary["dispatch_outputs"] = [
        {"event": _describe(o), "output": o.output} for o in outcomes if o.event.dispatch
    ]
    summary["sample_outputs"] = [
        _describe(o) for o in outcomes if o.event.day == args.first and not o.event.rerun
    ]
    (args.work_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(textwrap.indent(json.dumps({k: v for k, v in summary.items()
                                      if k not in ("dispatch_outputs",)}, indent=2,
                                     default=str), "  "))  # fmt: skip
    return 1 if summary["problems"] or any(p["exception"] for p in summary["app"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
