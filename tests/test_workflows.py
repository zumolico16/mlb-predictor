"""The pipeline workflows' UTC crons, filtered by `--expect-et-hour`, give one run per
intended New York hour every day, in summer (EDT) and winter (EST) alike."""

import os
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from mlb_predictor.cli import parse_et_hours
from mlb_predictor.clock import to_et

WORKFLOWS = Path(__file__).parent.parent / ".github" / "workflows"

# workflow file -> (pipeline mode, New York hours it must run at), from the spec
EXPECTED = {
    "morning.yml": ("morning", {10}),
    "lineup.yml": ("lineup", set(range(11, 23))),
    "night.yml": ("night", {4}),
    "retrain.yml": ("retrain", {5}),
}


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True))  # YAML 1.1 reads a bare `on` as True


def _pipeline_job(workflow: dict) -> dict:
    (job,) = workflow["jobs"].values()
    return job


def _field(text: str, top: int) -> set[int]:
    values: set[int] = set()
    for part in text.split(","):
        if part == "*":
            values |= set(range(top))
        else:
            first, _, last = part.partition("-")
            values |= set(range(int(first), int(last or first) + 1))
    return values


def _fires(cron: str, at: datetime) -> bool:
    minute, hour, day, month, weekday = cron.split()
    assert (day, month, weekday) == ("*", "*", "*"), cron
    return at.minute in _field(minute, 60) and at.hour in _field(hour, 24)


def _guarded_runs(name: str, first: date, last: date) -> dict[date, list[int]]:
    """New York day -> New York hours of the runs that pass the guard, over [first, last]."""
    workflow = _load(name)
    crons = [entry["cron"] for entry in _triggers(workflow)["schedule"]]
    guard = parse_et_hours(_pipeline_job(workflow)["with"]["expect-et-hour"])
    runs: dict[date, list[int]] = {}
    at = datetime(first.year, first.month, first.day, tzinfo=UTC) - timedelta(days=1)
    while at < datetime(last.year, last.month, last.day, tzinfo=UTC) + timedelta(days=2):
        for minute in range(60):
            instant = at + timedelta(minutes=minute)
            local = to_et(instant)
            if any(_fires(c, instant) for c in crons) and local.hour in guard:
                runs.setdefault(local.date(), []).append(local.hour)
        at += timedelta(hours=1)
    return {d: hours for d, hours in runs.items() if first <= d <= last}


@pytest.mark.parametrize(
    ("first", "last"),
    [
        (date(2026, 7, 13), date(2026, 7, 19)),  # summer: EDT, UTC-4
        (date(2026, 11, 2), date(2026, 11, 8)),  # World Series week: EST, UTC-5
        (date(2027, 3, 13), date(2027, 3, 15)),  # clocks go forward on 2027-03-14
        (date(2026, 10, 31), date(2026, 11, 2)),  # clocks go back on 2026-11-01
    ],
)
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_workflow_runs_once_per_intended_new_york_hour(name, first, last):
    _, hours = EXPECTED[name]
    runs = _guarded_runs(name, first, last)

    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    assert {d: sorted(runs.get(d, [])) for d in days} == {d: sorted(hours) for d in days}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_workflow_runs_its_mode_through_the_shared_pipeline_job(name):
    mode, _ = EXPECTED[name]
    job = _pipeline_job(_load(name))

    assert job["uses"] == "./.github/workflows/pipeline.yml"
    assert job["with"]["mode"] == mode


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_scheduled_runs_stay_off_until_the_repository_variable_turns_them_on(name):
    job = _pipeline_job(_load(name))

    assert job["if"] == "github.event_name != 'schedule' || vars.PIPELINE_ENABLED == 'true'"


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_each_workflow_can_be_dispatched_by_hand_at_a_simulated_instant(name):
    workflow = _load(name)
    inputs = _triggers(workflow)["workflow_dispatch"]["inputs"]
    job = _pipeline_job(workflow)

    assert {"now", "dry_run", "check_hour"} <= set(inputs)
    assert inputs["dry_run"]["default"] is True
    assert job["with"]["now"] == "${{ inputs.now }}"
    assert job["with"]["dry-run"] == "${{ inputs.dry_run == true }}"


def test_the_pipeline_job_runs_the_command_and_commits_data_even_after_a_failure():
    pipeline = _load("pipeline.yml")
    (job,) = pipeline["jobs"].values()
    steps = {step.get("name"): step for step in job["steps"]}

    assert 'uv run mlb-predictor "${args[@]}"' in steps["Run the pipeline"]["run"]
    commit = steps["Commit data"]
    assert commit["if"].startswith("always()")
    assert "git pull --rebase" in commit["run"]
    assert pipeline["permissions"] == {"contents": "write"} or job["permissions"] == {
        "contents": "write"
    }


def test_the_retrain_workflow_can_be_forced_by_hand():
    workflow = _load("retrain.yml")
    inputs = _triggers(workflow)["workflow_dispatch"]["inputs"]

    assert inputs["force"] == {
        "description": inputs["force"]["description"],
        "type": "boolean",
        "default": False,
    }
    assert _pipeline_job(workflow)["with"]["force"] == "${{ inputs.force == true }}"


def _command_line(tmp_path: Path, **env: str) -> list[str]:
    """The arguments the pipeline job's run step gives `uv`, with these inputs."""
    (job,) = _load("pipeline.yml")["jobs"].values()
    (step,) = [s for s in job["steps"] if s.get("name") == "Run the pipeline"]
    fake = tmp_path / "bin"
    fake.mkdir(exist_ok=True)
    (fake / "uv").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$UV_ARGS"\n')
    (fake / "uv").chmod(0o755)
    record = tmp_path / "args"
    environ = {"PATH": f"{fake}:{os.environ['PATH']}", "UV_ARGS": str(record), **env}
    subprocess.run(["bash", "-e", "-c", step["run"]], env=environ, check=True, capture_output=True)
    return record.read_text().splitlines()


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        (
            {"MODE": "morning", "EXPECT_ET_HOUR": "10", "CHECK_HOUR": "true", "NOW": ""},
            ["run", "mlb-predictor", "run", "--mode", "morning", "--expect-et-hour", "10"],
        ),
        (
            {"MODE": "lineup", "EXPECT_ET_HOUR": "11-22", "CHECK_HOUR": "false",
             "NOW": "2026-07-18T14:00:00-04:00"},
            ["run", "mlb-predictor", "run", "--mode", "lineup",
             "--now", "2026-07-18T14:00:00-04:00"],
        ),
        (
            {"MODE": "retrain", "EXPECT_ET_HOUR": "5", "CHECK_HOUR": "true", "NOW": "",
             "FORCE": "false"},
            ["run", "mlb-predictor", "retrain", "--expect-et-hour", "5"],
        ),
        (
            {"MODE": "retrain", "EXPECT_ET_HOUR": "5", "CHECK_HOUR": "false",
             "NOW": "2027-01-02T05:00:00-05:00", "FORCE": "true"},
            ["run", "mlb-predictor", "retrain", "--force", "--now", "2027-01-02T05:00:00-05:00"],
        ),
    ],
)  # fmt: skip
def test_the_pipeline_job_runs_the_mode_with_the_inputs_given(tmp_path, inputs, expected):
    assert _command_line(tmp_path, **inputs) == expected


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return done.stdout


def _commit_step(repo: Path, mode: str) -> None:
    """The pipeline job's commit step, run in `repo` for a run of `mode`."""
    (job,) = _load("pipeline.yml")["jobs"].values()
    (step,) = [s for s in job["steps"] if s.get("name") == "Commit data"]
    env = {**os.environ, "MODE": mode, "NOW": "2026-07-18T15:05:00+00:00"}
    subprocess.run(["bash", "-e", "-c", step["run"]], cwd=repo, env=env, check=True)


@pytest.fixture
def repo(tmp_path):
    """A clone with data/games committed and pushed to a local bare origin."""
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(tmp_path / "origin")],
                   check=True)  # fmt: skip
    repo = tmp_path / "repo"
    subprocess.run(["git", "clone", "-q", str(tmp_path / "origin"), str(repo)], check=True)
    (repo / "data" / "games").mkdir(parents=True)
    (repo / "data" / "games" / "season=2026.parquet").write_text("Preview")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "start")
    _git(repo, "push", "-q", "origin", "HEAD:main")
    _git(repo, "branch", "-q", "--set-upstream-to=origin/main")
    return repo


def test_a_lineup_run_that_only_refreshed_game_states_commits_nothing(repo):
    (repo / "data" / "games" / "season=2026.parquet").write_text("Live")

    _commit_step(repo, "lineup")

    assert _git(repo, "log", "--format=%s").splitlines() == ["start"]


def test_a_lineup_run_with_new_final_predictions_commits_them(repo):
    (repo / "data" / "games" / "season=2026.parquet").write_text("Live")
    (repo / "data" / "predictions").mkdir()
    (repo / "data" / "predictions" / "season=2026.parquet").write_text("final")

    _commit_step(repo, "lineup")

    assert _git(repo, "log", "--format=%s").splitlines()[0].startswith("data: lineup run")
    assert _git(repo, "status", "--short") == ""
    assert _git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", "origin/main")


def test_the_night_run_commits_the_game_states(repo):
    (repo / "data" / "games" / "season=2026.parquet").write_text("Final")

    _commit_step(repo, "night")

    assert _git(repo, "log", "--format=%s").splitlines()[0].startswith("data: night run")
