"""Season simulation: the pipeline replayed day by day over the games already
in the store, with a historical replay source that only tells what was known
at each simulated instant."""

import shutil
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mlb_predictor.clock import ET, FixedClock
from mlb_predictor.elo import Elo
from mlb_predictor.evaluation import save_report, walk_forward
from mlb_predictor.ingest import ingest_game_stats, ingest_range
from mlb_predictor.model import load_games
from mlb_predictor.simulation import StoreReplaySource, simulate
from mlb_predictor.source import StatsApiSource
from mlb_predictor.store import Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"


@pytest.fixture(scope="module")
def truth(tmp_path_factory):
    """A store with 2026-07-17 and 2026-07-18 as they ended (real recordings)."""
    store = Store(tmp_path_factory.mktemp("truth") / "data")
    ingest_range(date(2026, 7, 17), date(2026, 7, 18), StatsApiSource.replay(FIXTURES), store)
    return store


def _at(day, hour, minute=0):
    return FixedClock(
        datetime.combine(day, datetime.min.time(), ET).replace(hour=hour, minute=minute)
    )


def _games(truth, clock, day=date(2026, 7, 18)):
    return {g.game_pk: g for g in StoreReplaySource(truth, clock).games_between(day, day)}


def test_in_the_morning_the_days_games_are_scheduled_with_their_starters_and_no_result(truth):
    games = _games(truth, _at(date(2026, 7, 18), 10))

    assert len(games) == 15
    first = games[824414]  # Pirates @ Guardians, doubleheader game 1, 13:10 ET
    assert (first.status, first.status_code, first.detailed_state) == (
        "Preview",
        "S",
        "Scheduled",
    )
    assert (first.away_score, first.home_score, first.home_win) == (None, None, None)
    assert first.away_starter.full_name == "Jared Jones"
    assert first.away_team.name == "Pittsburgh Pirates"
    assert (first.double_header, first.game_number) == ("S", 1)


def test_a_lineup_is_published_three_hours_before_first_pitch(truth):
    # Game 1 starts at 13:10 ET, game 2 of the doubleheader at 19:10 ET.
    before = _games(truth, _at(date(2026, 7, 18), 10, 9))
    after = _games(truth, _at(date(2026, 7, 18), 10, 10))

    assert before[824414].away_lineup is None
    assert before[824414].home_lineup is None
    assert len(after[824414].away_lineup) == 9
    assert len(after[824414].home_lineup) == 9
    assert after[824412].away_lineup is None


def test_after_first_pitch_a_game_is_in_progress_without_a_score(truth):
    games = _games(truth, _at(date(2026, 7, 18), 14))

    assert (games[824414].status, games[824414].away_score) == ("Live", None)
    assert games[824412].status == "Preview"


def test_the_result_is_only_revealed_when_the_night_run_records_it(truth):
    late = _games(truth, _at(date(2026, 7, 19), 3, 59))
    night = _games(truth, _at(date(2026, 7, 19), 4))

    assert late[824414].home_win is None
    final = night[824414]
    assert (final.status, final.away_score, final.home_score, final.home_win) == (
        "Final",
        7,
        1,
        False,
    )


def test_a_box_score_is_served_once_the_result_is_known_as_the_api_gave_it(tmp_path):
    truth = Store(tmp_path / "data")
    api = StatsApiSource.replay(FIXTURES)
    ingest_range(date(2026, 7, 17), date(2026, 7, 17), api, truth)
    ingest_game_stats(date(2026, 7, 17), date(2026, 7, 17), api, truth)
    pk = 824009  # 2026-07-17, result known at 04:00 ET on the 18th

    with pytest.raises(LookupError):
        StoreReplaySource(truth, _at(date(2026, 7, 18), 3, 59)).boxscore(pk)
    served = StoreReplaySource(truth, _at(date(2026, 7, 18), 4)).boxscore(pk)

    recorded = api.boxscore(pk)
    assert served.game_pk == pk
    assert sorted(served.pitchers, key=repr) == sorted(recorded.pitchers, key=repr)
    assert sorted(served.batters, key=repr) == sorted(recorded.batters, key=repr)


@pytest.fixture
def store(truth, tmp_path):
    """A fresh copy of `truth` that a simulation may write to."""
    copy = Store(tmp_path / "data")
    shutil.copytree(truth.data_dir, copy.data_dir)
    return copy


def _simulate(store, tmp_path, start, end, **kwargs):
    return simulate(store, start, end, work_dir=tmp_path / "work", model_kind="elo", **kwargs)


def _predictions(store):
    return {
        (r["game_pk"], r["kind"]): r
        for r in store.query("SELECT * FROM predictions ORDER BY game_pk, kind")
    }


def test_a_simulated_day_gets_morning_and_final_predictions_made_at_their_run_times(
    store, tmp_path
):
    result = _simulate(store, tmp_path, date(2026, 7, 18), date(2026, 7, 19))

    predictions = _predictions(store)
    assert len(predictions) == 30  # 15 games (a doubleheader counts twice), morning + final
    morning = predictions[(824414, "morning")]
    assert morning["made_at"] == datetime(2026, 7, 18, 10, tzinfo=ET)
    # Trained at 05:00 ET on the first simulated day, after that night's results.
    assert morning["model_version"] == "elo-20260718T090000Z"
    # 13:10 ET game: lineups out at 10:10, so the 11:00 lineup run makes its final.
    assert predictions[(824414, "final")]["made_at"] == datetime(2026, 7, 18, 11, tzinfo=ET)
    # 22:07 ET game in Anaheim: lineups out at 19:07, final at the 20:00 run.
    assert predictions[(824008, "final")]["made_at"] == datetime(2026, 7, 18, 20, tzinfo=ET)
    assert (result.days, result.in_season_days, result.predictions) == (2, 1, 30)


def test_the_simulation_leaves_the_stored_games_as_they_were(store, tmp_path):
    games = sorted((store.data_dir / "games").glob("*.parquet"))
    before = {f: f.read_bytes() for f in games}

    _simulate(store, tmp_path, date(2026, 7, 18), date(2026, 7, 19))

    assert {f: f.read_bytes() for f in games} == before


def test_weekly_retraining_saves_a_version_per_retrain_day_trained_before_its_predictions(
    store, tmp_path
):
    _simulate(store, tmp_path, date(2026, 7, 17), date(2026, 7, 18), retrain_days=1)

    versions = [r["version"] for r in store.query("SELECT version FROM models ORDER BY 1")]
    assert versions == ["elo-20260717T090000Z", "elo-20260718T090000Z"]
    used = {r["model_version"] for r in store.query("SELECT * FROM predictions")}
    by_day = {
        r["official_date"]: r["model_version"]
        for r in store.query("SELECT official_date, model_version FROM predictions")
    }
    assert by_day == {
        date(2026, 7, 17): "elo-20260717T090000Z",
        date(2026, 7, 18): "elo-20260718T090000Z",
    }
    assert used == set(versions)


def test_predictions_already_in_the_store_are_never_rewritten(store, tmp_path):
    _simulate(store, tmp_path, date(2026, 7, 18), date(2026, 7, 18))
    before = _predictions(store)

    _simulate(store, tmp_path / "again", date(2026, 7, 18), date(2026, 7, 18), params={"k": 20})

    assert _predictions(store) == before


def _versions(store):
    return [r["version"] for r in store.query("SELECT version FROM models ORDER BY 1")]


def test_without_retrain_days_the_simulation_retrains_at_each_period_of_the_chosen_cadence(
    store, tmp_path
):
    # No cadence backtest: the default cadence (weekly) retrains on Sunday 07-19 and
    # again on Monday 07-20, the first day of a new ISO week.
    _simulate(store, tmp_path / "weekly", date(2026, 7, 19), date(2026, 7, 20))
    assert _versions(store) == ["elo-20260719T090000Z", "elo-20260720T090000Z"]


def test_with_a_season_cadence_backtest_the_simulation_trains_once(store, tmp_path):
    clock = FixedClock(datetime(2026, 12, 1, tzinfo=UTC))
    save_report(store, walk_forward(load_games(store), Elo, 2026, 2026, clock))

    _simulate(store, tmp_path, date(2026, 7, 19), date(2026, 7, 20))

    assert _versions(store) == ["elo-20260719T090000Z"]
