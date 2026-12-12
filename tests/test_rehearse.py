"""The workflow rehearsal (scripts/rehearse.py): the workflows' scheduled runs
played over past days against a store replay, and its checks."""

import importlib.util
import subprocess
import sys
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mlb_predictor.clock import ET, FixedClock, to_et
from mlb_predictor.elo import Elo
from mlb_predictor.ingest import ingest_game_stats, ingest_range
from mlb_predictor.model import History, load_games
from mlb_predictor.registry import save_model, train
from mlb_predictor.source import StatsApiSource
from mlb_predictor.store import Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"
SCRIPT = Path(__file__).parent.parent / "scripts" / "rehearse.py"

spec = importlib.util.spec_from_file_location("rehearse", SCRIPT)
rehearse = importlib.util.module_from_spec(spec)
sys.modules["rehearse"] = rehearse
spec.loader.exec_module(rehearse)


def test_the_timeline_fires_every_cron_entry_and_the_guard_keeps_one_per_intended_hour():
    events = rehearse.timeline(rehearse.schedules(), date(2026, 6, 1), date(2026, 6, 1))

    fired = Counter(e.workflow for e in events if e.day == date(2026, 6, 1))
    # Summer (EDT): each workflow fires once more than it should run that day.
    assert fired == {"morning.yml": 2, "lineup.yml": 13, "night.yml": 2, "retrain.yml": 2}
    next_morning = [(e.workflow, to_et(e.at).hour) for e in events if e.day == date(2026, 6, 2)]
    assert next_morning == [("night.yml", 4), ("night.yml", 5), ("retrain.yml", 5),
                            ("retrain.yml", 6)]  # fmt: skip
    assert events[0].at == datetime(2026, 6, 1, 8, 5, tzinfo=UTC)
    assert [e.at for e in events] == sorted(e.at for e in events)


@pytest.fixture(scope="module")
def truth(tmp_path_factory):
    """2026-07-17 and 07-18 as they ended, with their box scores, and an Elo
    version trained at noon ET on 07-17 (no result known yet)."""
    store = Store(tmp_path_factory.mktemp("truth") / "data")
    api = StatsApiSource.replay(FIXTURES)
    ingest_range(date(2026, 7, 17), date(2026, 7, 18), api, store)
    ingest_game_stats(date(2026, 7, 17), date(2026, 7, 18), api, store)
    at = datetime(2026, 7, 17, 12, tzinfo=ET)
    save_model(store, train(Elo(), History(load_games(store)).until(at), FixedClock(at)))
    return store


def test_the_rehearsal_store_only_holds_what_was_known_before_the_start(truth, tmp_path):
    rehearse.truncated_copy(truth.data_dir, tmp_path / "data", date(2026, 7, 18))

    copy = Store(tmp_path / "data")
    days = copy.query("SELECT DISTINCT official_date AS d FROM games")
    assert days == [{"d": date(2026, 7, 17)}]
    assert copy.query("SELECT count(*) AS n FROM models") == [{"n": 1}]
    rehearse.truncated_copy(truth.data_dir, tmp_path / "early", date(2026, 7, 17))
    assert not (tmp_path / "early" / "games").exists()
    assert Store(tmp_path / "early").query("SELECT count(*) AS n FROM models") == [{"n": 0}]


def test_a_rehearsed_day_predicts_records_results_and_commits_only_real_changes(truth, tmp_path):
    day = date(2026, 7, 18)
    rehearsal, outcomes = rehearse.rehearse(
        truth.data_dir, tmp_path / "work", day, day,
        workflows=("night.yml", "morning.yml", "lineup.yml"), rerun_days=[day],
    )  # fmt: skip
    summary = rehearse.verify(rehearsal, outcomes, day, day)

    assert summary["problems"] == []
    assert summary["eligible_games"] == 15
    assert summary["morning_predictions"] == 15
    assert summary["final_predictions"] == 15
    assert summary["results_recorded"] == summary["games_with_results"] == 15
    assert summary["boxscores_loaded"] == 15
    runs = summary["runs"]
    assert runs["lineup.yml"]["guarded"] == 2  # 23:05 ET, first run and its re-run
    assert runs["morning.yml"]["commits"] == 1
    assert all(r["failed runs"] == 0 for r in runs.values())
    log = subprocess.run(
        ["git", "-C", str(rehearsal.repo), "log", "--format=%s"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    assert "data: morning run 2026-07-18T14:05:00+00:00" in log

    pages = rehearse.check_app(rehearsal.repo / "data", day)
    assert [name for name, page in pages.items() if page["exception"] or page["errors"]] == []
    assert pages["Hoje (2026-07-18)"]["detail_links"] == 15
