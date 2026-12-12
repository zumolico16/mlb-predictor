"""Per-game pitcher and batter stats from boxscores, and bullpen usage.

Fixtures are boxscores recorded from the Stats API. 2026-10-28: World Series
game 7, Brewers @ Rays. 2026-07-17: 14 games, among them the Rays @ Red Sox
split doubleheader.
"""

from datetime import date
from pathlib import Path

import pytest

from mlb_predictor.bullpen import bullpen_usage, reliever_usage
from mlb_predictor.ingest import games_missing_stats, ingest_day, ingest_game_stats
from mlb_predictor.source import StatsApiSource
from mlb_predictor.store import Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"
WORLD_SERIES_GAME_7 = 849799


@pytest.fixture
def source():
    return StatsApiSource.replay(FIXTURES)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


@pytest.fixture
def game_7(source, store):
    ingest_day(date(2026, 10, 28), source, store)
    ingest_game_stats(date(2026, 10, 28), date(2026, 10, 28), source, store)
    return store


def test_pitcher_appearances_are_stored_in_order_with_the_starter_first(game_7):
    rows = game_7.query(
        "SELECT side, sequence, player_id, is_starter FROM pitcher_appearances "
        "WHERE game_pk = ? ORDER BY side, sequence",
        [WORLD_SERIES_GAME_7],
    )

    assert [(r["side"], r["player_id"], r["is_starter"]) for r in rows] == [
        ("away", 694819, True), ("away", 668941, False), ("away", 682842, False),
        ("away", 656730, False),
        ("home", 656876, True), ("home", 687330, False), ("home", 664076, False),
        ("home", 669330, False), ("home", 571927, False), ("home", 641329, False),
        ("home", 693855, False),
    ]  # fmt: skip
    assert [r["sequence"] for r in rows if r["side"] == "away"] == [1, 2, 3, 4]


def test_a_pitcher_appearance_has_his_line_and_decision(game_7):
    (misiorowski,) = game_7.query(
        "SELECT * EXCLUDE (game_pk, sequence, is_starter) FROM pitcher_appearances "
        "WHERE player_id = 694819"
    )

    assert misiorowski == {
        "season": 2026, "official_date": date(2026, 10, 28), "side": "away", "team_id": 158,
        "player_id": 694819, "outs": 17, "batters_faced": 21, "pitches": 86, "strikes": 58,
        "hits": 2, "runs": 0, "earned_runs": 0, "walks": 1, "intentional_walks": 0,
        "strikeouts": 2, "home_runs": 0, "hit_by_pitch": 1, "inherited_runners": 0,
        "inherited_runners_scored": 0, "win": True, "loss": False, "save": False,
        "hold": False, "blown_save": False,
    }  # fmt: skip
    (wells,) = game_7.query(
        "SELECT inherited_runners, inherited_runners_scored, loss FROM pitcher_appearances "
        "WHERE player_id = 669330"
    )
    assert wells == {"inherited_runners": 2, "inherited_runners_scored": 1, "loss": False}


def test_batters_are_stored_with_batting_order_position_and_line(game_7):
    rows = game_7.query(
        "SELECT player_id, batting_order, is_starter, position, plate_appearances "
        "FROM batter_games WHERE game_pk = ? AND side = 'home' ORDER BY batting_order",
        [WORLD_SERIES_GAME_7],
    )

    assert [(r["player_id"], r["batting_order"], r["is_starter"], r["position"]) for r in rows] == [
        (650490, 100, True, "DH"), (666018, 200, True, "1B"), (691406, 300, True, "3B"),
        (689414, 400, True, "C"), (676356, 500, True, "CF"), (802415, 600, True, "LF"),
        (810938, 700, True, "2B"), (680700, 701, False, "PH"), (668723, 800, True, "RF"),
        (683748, 801, False, "PH"), (670764, 900, True, "SS"),
    ]  # fmt: skip
    (simpson,) = game_7.query(
        "SELECT plate_appearances, at_bats, hits, home_runs, team_id FROM batter_games "
        "WHERE player_id = 802415"
    )
    assert simpson == {"plate_appearances": 4, "at_bats": 4, "hits": 2, "home_runs": 0,
                       "team_id": 139}  # fmt: skip


def test_pitchers_who_did_not_bat_have_no_batting_line(game_7):
    rows = game_7.query("SELECT count(*) AS n FROM batter_games WHERE player_id = 694819")

    assert rows == [{"n": 0}]


def test_players_from_the_boxscore_are_stored_with_their_names(game_7):
    names = {r["player_id"]: r["full_name"] for r in game_7.query("SELECT * FROM players")}

    assert names[680700] == "Richie Palacios"
    assert names[693855] == "Ian Seymour"


class _CountingSource:
    def __init__(self, inner):
        self._inner = inner
        self.boxscores = []

    def games_between(self, start, end):
        return self._inner.games_between(start, end)

    def boxscore(self, game_pk):
        self.boxscores.append(game_pk)
        return self._inner.boxscore(game_pk)


def test_loading_stats_again_skips_games_already_loaded(game_7, source):
    counting = _CountingSource(source)

    assert ingest_game_stats(date(2026, 10, 28), date(2026, 10, 28), counting, game_7) == 0

    assert counting.boxscores == []
    assert game_7.query("SELECT count(*) AS n FROM pitcher_appearances") == [{"n": 11}]


def test_games_not_played_yet_have_no_stats_to_load(source, store):
    ingest_day(date(2027, 3, 25), source, store)  # Opening Day 2027, still ahead
    counting = _CountingSource(source)

    assert ingest_game_stats(date(2027, 3, 25), date(2027, 3, 25), counting, store) == 0
    assert counting.boxscores == []


@pytest.fixture
def july_17(source, store):
    ingest_day(date(2026, 7, 17), source, store)
    assert ingest_game_stats(date(2026, 7, 17), date(2026, 7, 17), source, store, workers=4) == 14
    return store


def test_bullpen_usage_per_team_and_day_adds_up_a_doubleheader(july_17):
    rays = bullpen_usage(july_17, date(2026, 7, 17), date(2026, 7, 17), team_id=139)

    # Game 1: Roycroft 39 pitches / 6 outs, Williamson (an infielder) 16 / 3.
    # Game 2: Kimbrel 20 / 3, Sulser 15 / 3, Booser 8 / 3.
    assert rays == [
        {"team_id": 139, "official_date": date(2026, 7, 17), "games": 2, "relievers": 5,
         "pitches": 98, "outs": 18},
    ]  # fmt: skip


def test_bullpen_usage_covers_every_team_that_played(july_17):
    rows = bullpen_usage(july_17, date(2026, 7, 17), date(2026, 7, 17))

    assert len(rows) == 26  # 13 match-ups, the doubleheader pair counted once each


def test_reliever_usage_lists_each_reliever_per_day(july_17):
    rows = reliever_usage(july_17, date(2026, 7, 17), date(2026, 7, 17), team_id=139)

    assert [r["player_id"] for r in rows] == [518886, 592155, 642121, 688297, 810938]
    assert rows[3] == {
        "team_id": 139, "player_id": 688297, "official_date": date(2026, 7, 17), "games": 1,
        "pitches": 39, "outs": 6, "batters_faced": 11,
    }  # fmt: skip


class _FailingSource(_CountingSource):
    def __init__(self, inner, failing):
        super().__init__(inner)
        self._failing = failing

    def boxscore(self, game_pk):
        if game_pk == self._failing:
            raise TimeoutError("the API did not answer")
        return super().boxscore(game_pk)


def test_a_boxscore_that_fails_does_not_stop_the_others_and_is_retried_later(source, store):
    ingest_day(date(2026, 7, 17), source, store)
    day = date(2026, 7, 17)

    assert ingest_game_stats(day, day, _FailingSource(source, 824766), store) == 13
    assert games_missing_stats(day, day, store) == [824766]

    retry = _CountingSource(source)
    assert ingest_game_stats(day, day, retry, store) == 1
    assert retry.boxscores == [824766]


def test_lineups_do_not_overwrite_the_full_names_from_the_boxscore(july_17, source):
    # Lineup listings drop suffixes and accents ("Bobby Witt", "Vladimir Guerrero").
    ingest_day(date(2026, 7, 17), source, july_17)

    names = {r["player_id"]: r["full_name"] for r in july_17.query("SELECT * FROM players")}
    assert names[677951] == "Bobby Witt Jr."
    assert names[665489] == "Vladimir Guerrero Jr."
