"""Features (test point: the features module): a game and a reference time in,
the feature vector out, using only what was known at that time.

Stores here are small synthetic leagues written through `Store.upsert`, so
every expected value can be worked out by hand.
"""

from datetime import date, datetime, timedelta

import pytest

from mlb_predictor.cli import main
from mlb_predictor.clock import ET
from mlb_predictor.evaluation import reference_time
from mlb_predictor.feature_catalog import FEATURE_NAMES, GAME_FEATURES, TEAM_FEATURES
from mlb_predictor.features import FeatureRequest, build_features, compute_features
from mlb_predictor.model import load_games
from mlb_predictor.store import (
    BATTER_GAMES,
    FEATURES,
    GAMES,
    LINEUPS,
    PITCHER_APPEARANCES,
    Store,
)

PITCHING_COUNTS = (
    "outs", "batters_faced", "pitches", "strikes", "hits", "runs", "earned_runs", "walks",
    "intentional_walks", "strikeouts", "home_runs", "hit_by_pitch", "inherited_runners",
    "inherited_runners_scored",
)  # fmt: skip
BATTING_COUNTS = (
    "plate_appearances", "at_bats", "runs", "hits", "doubles", "triples", "home_runs", "rbi",
    "walks", "intentional_walks", "strikeouts", "hit_by_pitch", "stolen_bases",
    "caught_stealing", "sac_flies", "sac_bunts", "grounded_into_double_play", "left_on_base",
)  # fmt: skip


def et(day: date, hour: int = 10, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ET)


class League:
    """Writes games and their box lines to a store."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.games: dict[int, dict] = {}
        self.pitching: list[dict] = []
        self.batting: list[dict] = []
        self.lineup_rows: list[dict] = []

    def game(
        self,
        pk,
        day,
        home,
        away,
        home_score=None,
        away_score=None,
        *,
        hour=19,
        venue=None,
        starters=(None, None),
        game_type="R",
        status_code=None,
        resumed_on=None,
    ):
        played = home_score is not None
        self.games[pk] = {
            "game_pk": pk,
            "season": day.year,
            "game_type": game_type,
            "official_date": day,
            "start_time": et(day, hour, 5),
            "status": "Final" if played else "Preview",
            "status_code": status_code or ("F" if played else "S"),
            "detailed_state": "Final" if played else "Scheduled",
            "away_team_id": away,
            "home_team_id": home,
            "away_score": away_score,
            "home_score": home_score,
            "home_win": None if not played or home_score == away_score else home_score > away_score,
            "venue_id": venue if venue is not None else home * 100,
            "venue_name": "Park",
            "double_header": "N",
            "game_number": 1,
            "day_night": "night" if hour >= 17 else "day",
            "scheduled_innings": 9,
            "away_starter_id": starters[1],
            "home_starter_id": starters[0],
            "resumed_on": resumed_on,
            "season_2020": day.year == 2020,
            "rules_2023": day.year >= 2023,
        }
        return self

    def _side(self, pk, team):
        g = self.games[pk]
        side = "home" if g["home_team_id"] == team else "away"
        return {
            "game_pk": pk,
            "season": g["season"],
            "official_date": g["official_date"],
            "side": side,
            "team_id": team,
        }

    def pitch(self, pk, team, player, sequence=1, **counts):
        row = self._side(pk, team) | {"player_id": player, "sequence": sequence}
        row |= {"is_starter": sequence == 1}
        row |= {c: counts.get(c, 0) for c in PITCHING_COUNTS}
        row |= dict.fromkeys(("win", "loss", "save", "hold", "blown_save"), False)
        self.pitching.append(row)
        return self

    def bat(self, pk, team, player, order=100, position="CF", **counts):
        row = self._side(pk, team) | {"player_id": player, "batting_order": order}
        row |= {"is_starter": order % 100 == 0, "position": position}
        row |= {c: counts.get(c, 0) for c in BATTING_COUNTS}
        self.batting.append(row)
        return self

    def lineup(self, pk, team, players):
        for slot, player in enumerate(players, start=1):
            row = self._side(pk, team) | {"slot": slot, "player_id": player, "position": "CF"}
            self.lineup_rows.append(row)
        return self

    def save(self) -> Store:
        self.store.upsert(GAMES, self.games.values())
        self.store.upsert(PITCHER_APPEARANCES, self.pitching)
        self.store.upsert(BATTER_GAMES, self.batting)
        self.store.upsert(LINEUPS, self.lineup_rows)
        return self.store


@pytest.fixture
def league(tmp_path):
    return League(Store(tmp_path / "data"))


def features(store, game_pk, as_of, **kwargs):
    (row,) = compute_features(store, [FeatureRequest(game_pk, as_of, **kwargs)]).to_pylist()
    return row


D1, D2, D3, D4 = (date(2026, 4, d) for d in (1, 2, 3, 4))


def test_team_form_counts_only_results_known_at_the_reference_time(league):
    store = (
        league.game(1, D1, home=1, away=2, home_score=5, away_score=3)
        .game(2, D2, home=3, away=1, home_score=2, away_score=1)
        # Doubleheader on D3: game 1 is not known before game 2 (results land at 04:00 ET).
        .game(3, D3, home=1, away=3, home_score=7, away_score=0, hour=13)
        .game(4, D3, home=1, away=3, home_score=1, away_score=9, hour=19)
        .game(5, D4, home=3, away=1, home_score=0, away_score=4)
        .save()
    )

    row = features(store, 4, et(D3, 10))

    assert row["home_form_season_games"] == 2
    assert row["home_form_season_win_pct"] == pytest.approx(0.5)
    assert row["home_off_season_rpg"] == pytest.approx(3.0)  # (5 + 1) / 2
    assert row["home_def_season_rapg"] == pytest.approx(2.5)  # (3 + 2) / 2
    assert row["home_form_last10_run_diff"] == pytest.approx(0.5)  # (+2 - 1) / 2
    assert row["away_form_season_games"] == 1
    assert row["away_form_season_win_pct"] == pytest.approx(1.0)
    assert row["away_off_season_rpg"] == pytest.approx(2.0)


def test_a_result_is_unknown_until_4am_et_the_next_day(league):
    store = (
        league.game(1, D1, home=1, away=2, home_score=5, away_score=3)
        .game(2, D2, home=1, away=2)
        .save()
    )

    before = features(store, 2, et(D2, 3, 59))
    after = features(store, 2, et(D2, 4, 0))

    assert before["home_form_season_games"] is None
    assert before["home_form_season_win_pct"] is None
    assert after["home_form_season_games"] == 1


def test_starter_quality_and_workload_come_from_his_past_appearances(league):
    last_year = date(2025, 9, 20)
    store = (
        league.game(1, last_year, home=1, away=2, home_score=3, away_score=0)
        .pitch(1, 1, 10, outs=27, batters_faced=30, strikeouts=9, pitches=110)
        .game(2, D1, home=1, away=2, home_score=2, away_score=3)
        .pitch(
            2,
            1,
            10,
            outs=18,
            batters_faced=25,
            runs=3,
            walks=2,
            hit_by_pitch=1,
            strikeouts=6,
            home_runs=1,
            pitches=95,
        )
        .pitch(2, 1, 11, sequence=2, outs=9, batters_faced=12, runs=0)
        .game(3, date(2026, 4, 3), home=3, away=1, home_score=1, away_score=4)
        .pitch(3, 1, 10, outs=15, batters_faced=20, runs=1, walks=1, strikeouts=4, pitches=88)
        .game(4, date(2026, 4, 8), home=1, away=2, starters=(10, 20))
        .save()
    )

    row = features(store, 4, et(date(2026, 4, 8)))

    assert row["home_sp_known"] == 1
    assert row["home_sp_season_ip"] == pytest.approx(11.0)
    assert row["home_sp_season_ra9"] == pytest.approx(4 * 9 / 11)
    # FIP = (13 HR + 3 (BB + HBP) - 2 K) / IP + 3.10
    assert row["home_sp_season_fip"] == pytest.approx((13 + 3 * 4 - 2 * 10) / 11 + 3.10)
    assert row["home_sp_season_k_bb_pct"] == pytest.approx((10 - 3) / 45)
    assert row["home_sp_prev_ip"] == pytest.approx(9.0)
    assert row["home_sp_prev_ra9"] == pytest.approx(0.0)
    assert row["home_sp_prev_fip"] == pytest.approx(-18 / 9 + 3.10)
    assert row["home_sp_prev_k_bb_pct"] == pytest.approx(0.3)
    # The last five appearances reach back into last season.
    assert row["home_sp_last5_ip_per_app"] == pytest.approx(60 / 3 / 3)
    assert row["home_sp_last5_ra9"] == pytest.approx(4 * 9 / 20)
    assert row["home_sp_last5_fip"] == pytest.approx((13 + 12 - 38) / 20 + 3.10)
    assert row["home_sp_rest_days"] == 5
    assert row["home_sp_last_pitches"] == 88
    # A starter with no past appearances: known, but nothing to say about him.
    assert row["away_sp_known"] == 1
    assert row["away_sp_season_ip"] is None
    assert row["away_sp_prev_fip"] is None
    assert row["away_sp_rest_days"] is None


def test_an_unannounced_starter_gives_nulls(league):
    store = league.game(1, D1, home=1, away=2, starters=(None, 20)).save()

    row = features(store, 1, et(D1))

    assert row["home_sp_known"] == 0
    assert row["home_sp_season_fip"] is None
    assert row["away_sp_known"] == 1


def test_bullpen_quality_to_date_and_fatigue_over_the_last_days(league):
    d5 = date(2026, 4, 5)
    store = (
        league.game(1, D1, home=1, away=2, home_score=4, away_score=3)
        .pitch(1, 1, 10, outs=15, runs=1, pitches=90)
        .pitch(1, 1, 11, sequence=2, outs=6, runs=2, walks=1, strikeouts=3, home_runs=1, pitches=30)
        .pitch(1, 1, 12, sequence=3, outs=3, strikeouts=1, pitches=15)
        .game(2, D3, home=3, away=1, home_score=1, away_score=2)
        .pitch(2, 1, 14, outs=24, pitches=100)
        .pitch(2, 1, 11, sequence=2, outs=3, strikeouts=2, pitches=20)
        .game(3, D4, home=1, away=3, home_score=5, away_score=6)
        .pitch(3, 1, 15, outs=21, runs=5, pitches=100)
        .pitch(3, 1, 13, sequence=2, outs=6, runs=1, pitches=40)
        .game(4, d5, home=1, away=2)
        .save()
    )

    row = features(store, 4, et(d5))

    assert row["home_bp_season_ip"] == pytest.approx(6.0)
    assert row["home_bp_season_ra9"] == pytest.approx(3 * 27 / 18)
    assert row["home_bp_season_fip"] == pytest.approx((13 + 3 - 2 * 6) / 6 + 3.10)
    assert row["home_bp_pitches_1d"] == 40  # yesterday's game
    assert row["home_bp_pitches_3d"] == 60  # the games of the last three days
    assert row["away_bp_season_ip"] is None
    assert row["away_bp_pitches_1d"] == 0  # no games lately: a rested bullpen


WOBA_BB, WOBA_HBP, WOBA_1B, WOBA_2B, WOBA_HR = 0.69, 0.72, 0.89, 1.27, 2.10


@pytest.fixture
def batting_league(league):
    return (
        league.game(1, date(2025, 4, 1), home=1, away=2, home_score=1, away_score=0)
        .bat(1, 1, 21, plate_appearances=1, at_bats=1, hits=1, home_runs=1)
        .game(2, D1, home=1, away=2, home_score=3, away_score=3)
        .bat(2, 1, 21, plate_appearances=5, at_bats=4, hits=2, home_runs=1, walks=1)
        .bat(2, 1, 22, 200, plate_appearances=4, at_bats=3, hits=1, doubles=1, hit_by_pitch=1)
        .game(3, D2, home=2, away=1, home_score=2, away_score=0)
        .bat(3, 1, 21, plate_appearances=4, at_bats=4)
        .game(4, D3, home=1, away=2)
        .lineup(4, 1, [21, 23])  # 23: a debut, never batted
    )


def test_team_offence_uses_a_woba_of_its_batter_lines(batting_league):
    store = batting_league.save()

    row = features(store, 4, et(D3))

    this_season = WOBA_BB + WOBA_HR + WOBA_1B + WOBA_HBP + WOBA_2B
    assert row["home_off_season_woba"] == pytest.approx(this_season / 13)
    # The last ten games reach back to last season's homer.
    assert row["home_off_last10_woba"] == pytest.approx((this_season + WOBA_HR) / 14)
    assert row["home_lineup_woba"] is None  # lineups only on request


def test_a_published_lineup_gives_its_batters_woba_over_the_last_year(batting_league):
    store = batting_league.save()

    row = features(store, 4, et(D3), with_lineups=True)

    # Only 21 has batted, and his homer of 2025-04-01 is more than a year old.
    assert row["home_lineup_woba"] == pytest.approx((WOBA_BB + WOBA_1B + WOBA_HR) / 9)
    assert row["home_lineup_pa"] == 9
    assert row["home_lineup_batters_with_pa"] == 1
    assert row["away_lineup_woba"] is None  # not published
    assert row["away_lineup_pa"] is None


def test_rest_travel_and_schedule_context(league):
    store = (
        league.game(1, date(2026, 3, 20), home=1, away=3, home_score=1, away_score=0)
        .game(2, D1, home=1, away=2, home_score=1, away_score=0)
        .game(3, D2, home=3, away=1, home_score=1, away_score=0)
        .game(4, D4, home=1, away=2)
        .save()
    )

    row = features(store, 4, et(D4))

    assert row["season"] == 2026
    assert row["is_postseason"] == 0
    assert row["is_night"] == 1
    assert row["home_rest_days"] == 2
    assert row["home_venue_change"] == 1  # last played at team 3's park
    assert row["home_games_last_7d"] == 2
    assert row["away_rest_days"] == 3
    assert row["away_venue_change"] == 0
    assert row["away_games_last_7d"] == 1


def test_park_factor_compares_the_venue_with_the_league_over_the_three_prior_seasons(league):
    target = date(2026, 4, 10)
    store = (
        league.game(1, date(2022, 6, 1), home=1, away=2, home_score=20, away_score=10)
        .game(2, date(2024, 6, 1), home=1, away=2, home_score=5, away_score=3)
        .game(3, date(2024, 6, 2), home=2, away=1, home_score=3, away_score=3)
        .game(4, date(2025, 6, 1), home=1, away=3, home_score=6, away_score=4)
        .game(5, date(2025, 6, 2), home=3, away=1, home_score=2, away_score=2)
        .game(6, date(2026, 4, 1), home=1, away=3, home_score=15, away_score=5)
        .game(7, target, home=1, away=2)
        .game(8, target, home=3, away=2, venue=999)  # a neutral site, never used before
        .save()
    )

    row = features(store, 7, et(target))
    neutral = features(store, 8, et(target))

    assert row["park_factor"] == pytest.approx(9 / 7)  # venue 18 runs / 2, league 28 / 4
    assert row["park_games"] == 2
    assert row["home_venue_games_365d"] == 2  # 2025-06-01 and 2026-04-01
    assert neutral["park_factor"] is None
    assert neutral["park_games"] == 0
    assert neutral["home_venue_games_365d"] == 0


def test_elo_ratings_as_known_at_the_reference_time(league):
    store = (
        league.game(1, D1, home=1, away=2, home_score=5, away_score=3)
        .game(2, D2, home=2, away=1, home_score=1, away_score=0, hour=13)
        .game(3, D2, home=2, away=1)
        .save()
    )

    row = features(store, 3, et(D2))

    # Default Elo (k 5, home advantage 24): only game 1 is known.
    change = 5 * (1 - 1 / (1 + 10 ** (-24 / 400)))
    assert row["home_elo"] == pytest.approx(1500 - change)
    assert row["away_elo"] == pytest.approx(1500 + change)
    assert row["elo_home_prob"] == pytest.approx(1 / (1 + 10 ** (-(24 - 2 * change) / 400)))


def random_league(store, seed, *, cutoff=None, future_seed=None, seasons=(2025, 2026)):
    """Six teams, three games a day for 30 days a season, random box lines.
    Games from `cutoff` on (results not known before it) draw from
    `future_seed`, and so do the days after it; the cutoff day's schedule
    stays the same."""
    import random

    league = League(store)
    past, future = random.Random(seed), random.Random(future_seed)
    pk = 0
    for season in seasons:
        for i in range(30):
            day = date(season, 4, 1) + timedelta(days=i)
            is_future = cutoff is not None and day >= cutoff
            schedule = future if cutoff is not None and day > cutoff else past
            rng = future if is_future else past
            teams = schedule.sample(range(1, 7), 6)
            for home, away in zip(teams[::2], teams[1::2], strict=True):
                pk += 1
                starters = (home * 100 + i % 5, away * 100 + i % 5)
                if schedule.random() < 0.1:
                    starters = (None, starters[1])  # not announced
                hs, as_ = rng.randint(0, 9), rng.randint(0, 9)
                league.game(
                    pk,
                    day,
                    home,
                    away,
                    hs,
                    as_,
                    hour=schedule.choice([13, 19]),
                    starters=starters,
                    venue=schedule.choice([home * 100, 999]),
                )
                for team, starter in ((home, starters[0]), (away, starters[1])):
                    league.pitch(pk, team, starter or team * 100 + 9, **_pitching(rng))
                    for k in range(rng.randint(1, 4)):
                        league.pitch(
                            pk,
                            team,
                            team * 100 + 10 + rng.randint(0, 6),
                            sequence=2 + k,
                            **_pitching(rng, reliever=True),
                        )
                    batters = [team * 100 + 50 + schedule.randint(0, 12) for _ in range(9)]
                    batters = list(dict.fromkeys(batters))
                    for slot, batter in enumerate(batters, start=1):
                        league.bat(pk, team, batter, slot * 100, **_batting(rng))
                    league.lineup(pk, team, batters)
    return league.save()


def _pitching(rng, reliever=False):
    outs = rng.randint(1, 6) if reliever else rng.randint(6, 21)
    return {
        "outs": outs,
        "batters_faced": outs + rng.randint(0, 8),
        "pitches": outs * 5 + rng.randint(0, 20),
        "runs": rng.randint(0, 4),
        "walks": rng.randint(0, 3),
        "hit_by_pitch": rng.randint(0, 1),
        "strikeouts": rng.randint(0, 8),
        "home_runs": rng.randint(0, 2),
    }


def _batting(rng):
    hits = rng.randint(0, 3)
    return {
        "plate_appearances": 4 + rng.randint(0, 1),
        "at_bats": 4,
        "hits": hits,
        "doubles": min(hits, rng.randint(0, 1)),
        "home_runs": rng.randint(0, 1) if hits > 1 else 0,
        "walks": rng.randint(0, 1),
    }


def _same(a, b):
    assert a.keys() == b.keys()
    assert {k: v for k, v in a.items() if v != b[k]} == {}


def test_changing_data_not_known_at_the_reference_time_changes_no_feature(tmp_path):
    cutoff = date(2026, 4, 20)
    as_of = et(cutoff)
    stores = [
        random_league(Store(tmp_path / str(s)), 7, cutoff=cutoff, future_seed=s) for s in (1, 2)
    ]
    day_games = [
        r["game_pk"]
        for r in stores[0].query("SELECT game_pk FROM games WHERE official_date = ?", [cutoff])
    ]
    other_scores = stores[1].query(
        "SELECT game_pk, home_score FROM games WHERE official_date >= ?", [cutoff]
    )
    assert other_scores != stores[0].query(
        "SELECT game_pk, home_score FROM games WHERE official_date >= ?", [cutoff]
    )  # the future really differs
    requests = [FeatureRequest(pk, as_of, with_lineups=True) for pk in day_games]

    first, second = (compute_features(s, requests).to_pylist() for s in stores)

    assert len(first) == 3
    for a, b in zip(first, second, strict=True):
        _same(a, b)
    assert first[0]["home_form_season_games"] > 0  # the past was used


def test_one_game_at_a_time_gives_the_same_features_as_the_batch(tmp_path):
    store = random_league(Store(tmp_path / "data"), 3)
    games = load_games(store)
    requests = [FeatureRequest(g.game_pk, reference_time(g), with_lineups=True) for g in games]

    batch = compute_features(store, requests).to_pylist()

    for i in range(0, len(requests), 17):
        _same(features(store, requests[i].game_pk, requests[i].as_of, with_lineups=True), batch[i])


def test_every_feature_is_documented_and_the_columns_never_change(league, tmp_path):
    empty = league.game(1, D1, home=1, away=2).save()
    full = random_league(Store(tmp_path / "full"), 5)

    tables = [
        compute_features(empty, [FeatureRequest(1, et(D1))]),
        compute_features(full, [FeatureRequest(1, et(D1)), FeatureRequest(150, et(D1))]),
        compute_features(full, []),
    ]

    meta = ["game_pk", "as_of", "with_lineups"]
    assert tables[0].column_names == [*meta, *FEATURE_NAMES]
    for table in tables:
        assert table.schema == FEATURES.schema
    for name, doc in (GAME_FEATURES | TEAM_FEATURES).items():
        assert len(doc) > 20, name


def test_built_features_are_stored_per_game_at_its_reference_time(tmp_path):
    store = random_league(Store(tmp_path / "data"), 11)

    count = build_features(store, 2026, 2026)

    games = [g for g in load_games(store) if g.season == 2026]
    assert count == len(games) == 90
    stored = store.query("SELECT * FROM features WHERE game_pk = ?", [games[40].game_pk])
    expected = features(store, games[40].game_pk, reference_time(games[40]), with_lineups=True)
    assert len(stored) == 1
    _same(stored[0], expected)
    assert store.query("SELECT DISTINCT season FROM features") == [{"season": 2026}]


def test_features_command_builds_and_stores_the_seasons(tmp_path, capsys):
    store = random_league(Store(tmp_path / "data"), 11)

    assert main(["features", "--data-dir", str(store.data_dir), "--first", "2025"]) == 0

    assert "2025-2026: features of 180 games stored" in capsys.readouterr().out
    assert store.query("SELECT count(*) AS n FROM features") == [{"n": 180}]
