"""Ingestion of a game day, end to end: replayed MLB Stats API -> Parquet store.

Fixtures in tests/fixtures/statsapi are real answers recorded from the API.
2026-07-17: Rays @ Red Sox split doubleheader (game 1 is the makeup of a 9 May
rainout) and Pirates @ Guardians postponed to 2026-07-18.
"""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from mlb_predictor.ingest import ingest_day
from mlb_predictor.source import StatsApiSource
from mlb_predictor.store import Store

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
