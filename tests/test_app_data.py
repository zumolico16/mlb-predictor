"""The app's read-only query layer over the store (sample store: conftest.py)."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mlb_predictor.app_data import DayState, day_state, games_on
from mlb_predictor.ingest import ingest_range
from mlb_predictor.source import StatsApiSource
from mlb_predictor.store import Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"


def _by_pk(store, day):
    return {g.game_pk: g for g in games_on(store, day)}


def test_the_days_games_come_with_teams_starters_and_the_latest_prediction(sample_store):
    games = games_on(sample_store, date(2026, 7, 18))

    assert len(games) == 15  # the doubleheader counts as two games
    assert [g.start_time for g in games] == sorted(g.start_time for g in games)
    first = games[0]
    assert first.game_pk == 824414
    assert first.start_time == datetime(2026, 7, 18, 17, 10, tzinfo=UTC)
    assert (first.away.name, first.home.name) == ("Pittsburgh Pirates", "Cleveland Guardians")
    assert first.away.starter == "Jared Jones"
    assert first.prediction_kind == "final"  # the final replaces the morning prediction
    assert first.away.p_win == pytest.approx(0.43)
    assert first.home.p_win == pytest.approx(0.57)
    assert (first.double_header, first.game_number) == ("S", 1)


def test_a_finished_game_says_whether_the_favourite_won(sample_store):
    games = _by_pk(sample_store, date(2026, 7, 18))

    assert games[824414].hit is False  # Guardians favoured (57%), lost 7-1
    assert (games[824414].away.score, games[824414].home.score) == (7, 1)
    assert games[824412].hit is True  # Guardians favoured (58%, morning), won 5-3
    assert games[824412].prediction_kind == "morning"
    assert games[824657].favourite == "away"
    assert games[824657].hit is False  # Twins favoured, Cubs won 6-2


def test_a_game_without_prediction_has_no_probabilities_and_no_verdict(sample_store):
    game = _by_pk(sample_store, date(2026, 7, 18))[824899]  # Rangers @ Braves, not predicted

    assert (game.prediction_kind, game.away.p_win, game.home.p_win) == (None, None, None)
    assert game.hit is None


def test_low_confidence_and_cancelled_games_are_flagged(sample_store):
    yesterday = _by_pk(sample_store, date(2026, 7, 17))
    assert yesterday[824766].low_confidence is True
    assert yesterday[824737].low_confidence is False

    rained_out = _by_pk(sample_store, date(2026, 9, 27))[823490]
    assert rained_out.cancelled is True
    assert rained_out.postponed is False


def test_a_day_with_games_is_in_season(sample_store):
    assert day_state(sample_store, date(2026, 7, 18)) == DayState(
        date(2026, 7, 18), in_season=True, next_game_day=None, opening_day=None
    )


def test_an_off_day_in_season_points_to_the_next_game_day(sample_store):
    state = day_state(sample_store, date(2026, 7, 20))

    assert state.in_season is True
    assert state.next_game_day == date(2026, 9, 27)


def test_after_the_season_the_opening_day_comes_from_the_known_schedule(sample_store):
    state = day_state(sample_store, date(2026, 12, 12))

    assert state.in_season is False
    assert state.opening_day == date(2027, 3, 25)  # not in the store: the announced date


def test_off_season_the_opening_day_is_the_first_stored_game_of_next_season(tmp_path):
    store = Store(tmp_path / "data")
    source = StatsApiSource.replay(FIXTURES)
    ingest_range(date(2026, 10, 24), date(2026, 10, 28), source, store)  # the World Series

    after_the_series = day_state(store, date(2026, 10, 30), known_opening_days={})
    assert (after_the_series.in_season, after_the_series.opening_day) == (False, None)

    ingest_range(date(2027, 3, 25), date(2027, 3, 25), source, store)  # 2027 Opening Day
    assert day_state(store, date(2026, 10, 30), known_opening_days={}) == DayState(
        date(2026, 10, 30), in_season=False, next_game_day=None, opening_day=date(2027, 3, 25)
    )
    assert day_state(store, date(2027, 1, 15), known_opening_days={}).opening_day == date(
        2027, 3, 25
    )
