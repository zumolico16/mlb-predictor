"""Retraining: a new version when the chosen cadence says one is due."""

import random
from datetime import date, datetime, timedelta

import pytest

from mlb_predictor.cli import main
from mlb_predictor.clock import ET, FixedClock
from mlb_predictor.elo import Elo
from mlb_predictor.evaluation import save_report, walk_forward
from mlb_predictor.features import build_features
from mlb_predictor.model import load_games
from mlb_predictor.registry import active_model
from mlb_predictor.retrain import retrain
from mlb_predictor.store import GAMES, Store


def league(store: Store, seasons=(2025, 2026), days=30, seed=1) -> Store:
    """Two games a day (Apr 1 + days) between four teams."""
    rng = random.Random(seed)
    rows, pk = [], 0
    for season in seasons:
        for i in range(days):
            day = date(season, 4, 1) + timedelta(days=i)
            teams = rng.sample(range(1, 5), 4)
            for home, away in zip(teams[::2], teams[1::2], strict=True):
                pk += 1
                home_win = rng.random() < 0.5 + (away - home) / 10
                rows.append(
                    {
                        "game_pk": pk,
                        "season": season,
                        "game_type": "R",
                        "official_date": day,
                        "start_time": datetime.combine(day, datetime.min.time(), ET)
                        + timedelta(hours=19),
                        "status_code": "F",
                        "away_team_id": away,
                        "home_team_id": home,
                        "home_score": 5 if home_win else 2,
                        "away_score": 2 if home_win else 5,
                        "home_win": home_win,
                        "venue_id": home * 100,
                        "day_night": "night",
                    }
                )
    store.upsert(GAMES, rows)
    return store


def at(day: date, hour: int = 5) -> FixedClock:
    return FixedClock(datetime.combine(day, datetime.min.time(), ET) + timedelta(hours=hour))


def test_a_first_retrain_makes_an_active_version_with_its_metadata(tmp_path):
    store = league(Store(tmp_path))
    clock = at(date(2026, 12, 12))

    result = retrain(store, clock, kind="elo", cadence="season")

    assert result.trained
    active = active_model(store, clock.now())
    assert active.version == result.version == "elo-20261212T100000Z"
    assert active.trained_at == clock.now()
    assert active.training_seasons == [2025, 2026]
    assert active.params["k"] == 5
    assert active.metrics["cadence"] == "season"
    assert active.metrics["season"] == 2026
    assert active.metrics["n_games"] == 60
    assert 0 < active.metrics["log_loss"] < 1


TRAINED = at(date(2026, 4, 13))  # a Monday, 05:00 ET: results through Apr 12 known


@pytest.mark.parametrize(
    ("cadence", "not_due", "due"),
    [
        ("daily", at(date(2026, 4, 13), 23), at(date(2026, 4, 14))),
        ("weekly", at(date(2026, 4, 19), 23), at(date(2026, 4, 20))),
        ("monthly", at(date(2026, 4, 28)), at(date(2026, 5, 1))),
        ("season", at(date(2026, 12, 31), 23), at(date(2027, 1, 1))),
    ],
)
def test_a_retrain_is_due_once_a_period_with_new_results_has_ended(tmp_path, cadence, not_due, due):
    store = league(Store(tmp_path))
    first = retrain(store, TRAINED, kind="elo", cadence=cadence)

    waiting = retrain(store, not_due, kind="elo", cadence=cadence)
    again = retrain(store, due, kind="elo", cadence=cadence)

    assert first.trained
    assert not waiting.trained
    assert waiting.version == first.version
    assert again.trained
    assert active_model(store, due.now()).version == again.version


def test_retraining_twice_in_the_same_period_trains_once(tmp_path):
    store = league(Store(tmp_path))

    first = retrain(store, at(date(2026, 4, 20)), kind="elo", cadence="weekly")
    second = retrain(store, at(date(2026, 4, 20), 6), kind="elo", cadence="weekly")

    assert first.trained
    assert not second.trained
    assert len(store.query("SELECT version FROM models")) == 1


def test_the_season_cadence_learns_the_whole_last_season_before_the_next_one(tmp_path):
    store = league(Store(tmp_path), seasons=(2025, 2026, 2027))
    retrain(store, at(date(2026, 12, 12)), kind="elo", cadence="season")

    in_season = retrain(store, at(date(2027, 4, 20)), kind="elo", cadence="season")
    new_year = retrain(store, at(date(2028, 1, 2)), kind="elo", cadence="season")

    assert not in_season.trained
    assert new_year.trained
    assert active_model(store, at(date(2028, 1, 2)).now()).training_seasons == [2025, 2026, 2027]


def test_the_off_season_with_nothing_new_is_a_no_op(tmp_path):
    store = league(Store(tmp_path))
    retrain(store, at(date(2026, 12, 12)), kind="elo", cadence="daily")

    result = retrain(store, at(date(2027, 1, 15)), kind="elo", cadence="daily")

    assert not result.trained
    assert "up to date" in result.reason


def test_force_retrains_even_when_nothing_is_due(tmp_path):
    store = league(Store(tmp_path))
    retrain(store, at(date(2026, 12, 12)), kind="elo", cadence="season")

    result = retrain(store, at(date(2026, 12, 13)), kind="elo", cadence="season", force=True)

    assert result.trained
    assert result.version == "elo-20261213T100000Z"
    assert active_model(store, at(date(2026, 12, 13)).now()).version == result.version


def test_the_cadence_is_the_one_the_stored_backtest_chose(tmp_path):
    store = league(Store(tmp_path))
    games = load_games(store)
    for cadence in ("season", "weekly"):
        save_report(store, walk_forward(games, Elo, 2026, 2026, TRAINED, cadence=cadence))

    result = retrain(store, at(date(2026, 12, 12)), kind="elo")

    assert result.cadence == "season"  # Elo: no cadence beats another
    assert active_model(store, at(date(2026, 12, 12)).now()).metrics["cadence"] == "season"


def test_without_a_backtest_the_cadence_is_weekly(tmp_path):
    result = retrain(league(Store(tmp_path)), at(date(2026, 12, 12)), kind="elo")

    assert result.cadence == "weekly"


SMALL = {"min_data_in_leaf": 10, "num_leaves": 4, "max_rounds": 30}


def test_a_lightgbm_retrain_stores_the_missing_feature_vectors_first(tmp_path):
    store = league(Store(tmp_path))
    build_features(store, 2025, 2025)  # 2026 is new since the last features run

    result = retrain(store, at(date(2026, 12, 12)), kind="lightgbm", params=SMALL)

    assert result.trained
    vectors = store.query("SELECT season, count(*) AS n FROM features GROUP BY season ORDER BY 1")
    assert vectors == [{"season": 2025, "n": 60}, {"season": 2026, "n": 60}]
    assert active_model(store, at(date(2026, 12, 12)).now()).kind == "lightgbm"


def test_the_retrain_command_trains_when_due_and_then_does_nothing(tmp_path, capsys):
    store = league(Store(tmp_path))
    argv = ["retrain", "--model", "elo", "--data-dir", str(tmp_path)]

    assert main([*argv, "--now", "2026-12-12T10:00:00+00:00"]) == 0
    assert main([*argv, "--now", "2026-12-13T10:00:00+00:00"]) == 0
    assert main([*argv, "--now", "2026-12-13T11:00:00+00:00", "--force"]) == 0

    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("weekly: model elo-20261212T100000Z trained on 2025-2026")
    assert out[1].startswith("weekly: nothing to do (elo-20261212T100000Z is up to date")
    assert out[2].startswith("weekly: model elo-20261213T110000Z trained on 2025-2026 (forced)")
    assert [r["version"] for r in store.query("SELECT version FROM models ORDER BY 1")] == [
        "elo-20261212T100000Z",
        "elo-20261213T110000Z",
    ]


def test_the_retrain_command_does_nothing_outside_the_expected_new_york_hour(tmp_path, capsys):
    # The retrain workflow's cron fires at 09:05 and 10:05 UTC to hit 05:05 ET in
    # summer (EDT) and in winter (EST); the other run must not touch anything.
    data = tmp_path / "data"
    argv = ["retrain", "--model", "elo", "--data-dir", str(data), "--expect-et-hour", "5"]

    assert main([*argv, "--now", "2026-07-18T10:05:00+00:00", "--force"]) == 0
    assert not data.exists()
    assert "06:05 ET, not the expected hour (5): nothing done" in capsys.readouterr().out

    league(Store(data))
    assert main([*argv, "--now", "2026-12-12T10:05:00+00:00"]) == 0
    assert capsys.readouterr().out.startswith("weekly: model elo-20261212T100500Z trained")
