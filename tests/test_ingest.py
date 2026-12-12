"""Ingestion of a game day, end to end: replayed MLB Stats API -> Parquet store.

Fixtures in tests/fixtures/statsapi are real answers recorded from the API.
2026-07-17: Rays @ Red Sox split doubleheader (game 1 is the makeup of a 9 May
rainout) and Pirates @ Guardians postponed to 2026-07-18.
"""

from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mlb_predictor.clock import FixedClock
from mlb_predictor.ingest import Update, ingest_day, ingest_range, load_seasons, update
from mlb_predictor.source import StatsApiSource
from mlb_predictor.store import GAMES, Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"


@pytest.fixture
def source():
    return StatsApiSource.replay(FIXTURES)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


def _games(store):
    return {row["game_pk"]: row for row in store.query("SELECT * FROM games")}


def test_ingesting_a_day_stores_its_games_with_teams_status_and_result(source, store):
    ingest_day(date(2026, 7, 17), source, store)

    games = _games(store)
    assert len(games) == 14
    makeup = games[824766]
    assert makeup == {
        "game_pk": 824766,
        "season": 2026,
        "game_type": "R",
        "official_date": date(2026, 7, 17),
        "start_time": datetime(2026, 7, 17, 17, 35, tzinfo=UTC),
        "status": "Final",
        "status_code": "F",
        "detailed_state": "Final",
        "status_reason": None,
        "away_team_id": 139,
        "home_team_id": 111,
        "away_score": 0,
        "home_score": 10,
        "home_win": True,
        "venue_id": 3,
        "venue_name": "Fenway Park",
        "double_header": "S",
        "game_number": 1,
        "day_night": "day",
        "scheduled_innings": 9,
        "away_starter_id": 643377,
        "home_starter_id": 687562,
        "rescheduled_from_date": date(2026, 5, 9),
        "resumed_on": None,
        "season_2020": False,
        "rules_2023": True,
    }
    assert games[824737]["game_number"] == 2


def test_ingesting_a_day_stores_its_teams(source, store):
    ingest_day(date(2026, 7, 17), source, store)

    teams = {r["team_id"]: r["name"] for r in store.query("SELECT * FROM teams")}
    assert len(teams) == 26  # 13 match-ups: the doubleheader pair plays twice
    assert teams[111] == "Boston Red Sox"
    assert teams[139] == "Tampa Bay Rays"


def test_ingesting_twice_does_not_duplicate_rows(source, store):
    ingest_day(date(2026, 7, 17), source, store)
    ingest_day(date(2026, 7, 17), source, store)

    assert store.query("SELECT count(*) AS n FROM games") == [{"n": 14}]
    assert store.query("SELECT count(*) AS n FROM teams") == [{"n": 26}]


def test_a_postponed_game_is_kept_on_the_day_it_is_actually_played(source, store):
    ingest_day(date(2026, 7, 18), source, store)
    ingest_day(date(2026, 7, 17), source, store)  # its listing still shows the rainout

    game = _games(store)[824414]
    assert game["official_date"] == date(2026, 7, 18)
    assert game["status"] == "Final"


@pytest.mark.parametrize(
    "day",
    [
        pytest.param(date(2026, 3, 24), id="spring-training-and-exhibition"),
        pytest.param(date(2026, 7, 14), id="all-star-game"),
        pytest.param(date(2025, 3, 24), id="exhibition-without-a-venue"),
    ],
)
def test_spring_training_exhibition_and_all_star_games_are_not_ingested(source, store, day):
    assert ingest_day(day, source, store) == 0
    assert store.query("SELECT count(*) AS n FROM games") == [{"n": 0}]


def test_postseason_games_are_ingested(source, store):
    assert ingest_day(date(2026, 10, 28), source, store) == 1
    (game,) = store.query("SELECT game_type FROM games")
    assert game == {"game_type": "W"}


def test_later_days_add_to_earlier_ones(source, store):
    ingest_day(date(2026, 7, 17), source, store)
    ingest_day(date(2026, 10, 28), source, store)

    assert store.query("SELECT count(*) AS n FROM games") == [{"n": 15}]


def test_a_date_range_is_ingested_with_one_schedule_request(source, store):
    assert ingest_range(date(2026, 7, 17), date(2026, 7, 18), source, store) == 29

    games = _games(store)
    assert len(games) == 29
    assert games[824414]["official_date"] == date(2026, 7, 18)  # rainout of 07-17, played 07-18


def test_starting_pitchers_are_stored_with_their_names(source, store):
    ingest_day(date(2026, 10, 28), source, store)

    (game,) = store.query("SELECT away_starter_id, home_starter_id FROM games")
    assert game == {"away_starter_id": 694819, "home_starter_id": 656876}
    players = {r["player_id"]: r["full_name"] for r in store.query("SELECT * FROM players")}
    assert players[694819] == "Jacob Misiorowski"
    assert players[656876] == "Drew Rasmussen"


def test_a_cancelled_game_is_stored_as_cancelled_with_its_reason(source, store):
    ingest_day(date(2026, 9, 27), source, store)

    game = _games(store)[823490]
    assert (game["status_code"], game["detailed_state"], game["status_reason"]) == (
        "C",
        "Cancelled",
        "Rain",
    )
    assert game["home_win"] is None


def test_a_suspended_game_is_one_game_on_its_original_day_with_the_resumption_day(source, store):
    # Rangers @ White Sox, suspended on 2024-08-27 and finished the next day:
    # the API lists it on both days under the same gamePk.
    ingest_range(date(2024, 8, 27), date(2024, 8, 28), source, store)

    game = _games(store)[746755]
    assert game["official_date"] == date(2024, 8, 27)
    assert game["start_time"] == datetime(2024, 8, 28, 0, 10, tzinfo=UTC)
    assert game["resumed_on"] == date(2024, 8, 28)
    assert (game["status_code"], game["away_score"], game["home_score"]) == ("F", 3, 1)


def test_ingesting_the_resumption_day_records_the_result_of_a_game_suspended_earlier(source, store):
    # Orioles @ Nationals, suspended on 2020-08-09 and completed on 2020-08-14.
    ingest_day(date(2020, 8, 14), source, store)

    game = _games(store)[630882]
    assert game["official_date"] == date(2020, 8, 9)
    assert game["start_time"] == datetime(2020, 8, 9, 16, 35, tzinfo=UTC)
    assert game["resumed_on"] == date(2020, 8, 14)
    assert (game["status"], game["away_score"], game["home_score"]) == ("Final", 6, 2)


@pytest.mark.parametrize(
    ("start", "end", "season_2020", "rules_2023"),
    [
        pytest.param(date(2020, 8, 14), date(2020, 8, 14), True, False, id="2020"),
        pytest.param(date(2024, 8, 27), date(2024, 8, 28), False, True, id="2024"),
    ],
)
def test_games_flag_the_2020_season_and_the_post_2023_rules(
    source, store, start, end, season_2020, rules_2023
):
    ingest_range(start, end, source, store)

    flags = store.query("SELECT DISTINCT season_2020, rules_2023 FROM games")
    assert flags == [{"season_2020": season_2020, "rules_2023": rules_2023}]


# 2026-07-18, 04:00 in New York: the nightly run after the 07-17 games.
NIGHT_OF_JULY_17 = FixedClock(datetime(2026, 7, 18, 8, 0, tzinfo=UTC))


def test_the_daily_update_ingests_yesterday_and_today(source, store):
    first = update(NIGHT_OF_JULY_17, source, store, lookback_days=1)
    again = update(NIGHT_OF_JULY_17, source, store, lookback_days=1)

    assert first == again == Update(date(2026, 7, 17), date(2026, 7, 18), games=29)

    assert store.query("SELECT count(*) AS n FROM games") == [{"n": 29}]


def test_the_daily_update_catches_up_on_days_missed_since_the_last_day_in_the_store(source, store):
    ingest_day(date(2026, 10, 24), source, store)  # World Series game 2; runs then stopped

    update(FixedClock(datetime(2026, 10, 28, 8, 0, tzinfo=UTC)), source, store, lookback_days=1)

    days = [r["d"] for r in store.query("SELECT official_date AS d FROM games ORDER BY d")]
    assert days == [date(2026, 10, d) for d in (24, 26, 27, 28)]


def test_the_daily_update_goes_back_to_games_it_saw_before_they_finished(source, store):
    ingest_range(date(2026, 7, 17), date(2026, 7, 18), source, store)
    makeup = _games(store)[824766]  # played 07-17; pretend we last saw it before first pitch
    store.upsert(GAMES, [{**makeup, "status": "Preview", "status_code": "S", "home_win": None}])

    update(FixedClock(datetime(2026, 7, 18, 14, 0, tzinfo=UTC)), source, store, lookback_days=0)

    assert _games(store)[824766]["status"] == "Final"


class _SeasonsSource:
    """Serves recorded games as if each season held them; logs the requests."""

    def __init__(self, recorded):
        self._games = recorded.games_between(date(2026, 7, 17), date(2026, 7, 18))
        self.requests = []

    def games_between(self, start, end):
        self.requests.append((start, end))
        return [replace(g, season=start.year, game_pk=g.game_pk + start.year) for g in self._games]


def test_the_historical_load_asks_once_per_season_for_the_whole_year(source, store):
    seasons = _SeasonsSource(source)

    assert load_seasons(2019, 2020, seasons, store) == {2019: 29, 2020: 29}

    assert seasons.requests == [
        (date(2019, 1, 1), date(2019, 12, 31)),
        (date(2020, 1, 1), date(2020, 12, 31)),
    ]
    counts = store.query("SELECT season, count(*) AS n FROM games GROUP BY season ORDER BY season")
    assert counts == [{"season": 2019, "n": 29}, {"season": 2020, "n": 29}]


def test_confirmed_lineups_are_stored_with_batting_slot_and_position(source, store):
    ingest_day(date(2026, 10, 28), source, store)  # World Series game 7, Brewers @ Rays

    lineups = store.query(
        "SELECT side, team_id, slot, player_id, position FROM lineups "
        "WHERE game_pk = 849799 ORDER BY side, slot"
    )
    assert len(lineups) == 18
    assert lineups[0] == {
        "side": "away", "team_id": 158, "slot": 1, "player_id": 694192, "position": "LF"
    }  # fmt: skip
    assert lineups[-1] == {
        "side": "home", "team_id": 139, "slot": 9, "player_id": 670764, "position": "SS"
    }  # fmt: skip
    (row,) = store.query("SELECT season, official_date FROM lineups GROUP BY ALL")
    assert row == {"season": 2026, "official_date": date(2026, 10, 28)}
    names = {r["player_id"]: r["full_name"] for r in store.query("SELECT * FROM players")}
    assert names[592885] == "Christian Yelich"


def test_games_whose_lineups_are_not_out_yet_have_none_stored(source, store):
    # Opening Day 2027, recorded in December 2026: probable pitchers at most.
    assert ingest_day(date(2027, 3, 25), source, store) > 0

    assert store.query("SELECT count(*) AS n FROM lineups") == [{"n": 0}]
    assert store.query("SELECT DISTINCT status FROM games") == [{"status": "Preview"}]
