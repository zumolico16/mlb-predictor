"""The prediction pipeline, end to end: simulated time + replayed MLB Stats API
in, rows in the store out (spec, "Ponto de teste 1").

Fixtures in tests/fixtures/statsapi are real answers recorded from the API.
2026-07-18: 15 games, including a split doubleheader (824414 / 824412).
2026-09-27: one game cancelled by rain (823490). 2026-07-14: All-Star Game
only. 2026-03-24: exhibitions only. 2027-03-25: Opening Day as listed in
December 2026, probable starters all TBD. 2026-12-11, 2027-01-15: off-season.
"""

import copy
import random
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest

from mlb_predictor.clock import ET, FixedClock
from mlb_predictor.elo import Elo
from mlb_predictor.ingest import ingest_range
from mlb_predictor.lightgbm_model import FINAL_FEATURES, LightGbm
from mlb_predictor.model import History, load_games
from mlb_predictor.pipeline import NoActiveModel, append_predictions, predictions_with_results, run
from mlb_predictor.registry import active_model, save_model, train
from mlb_predictor.source import StatsApiSource
from mlb_predictor.statsapi import ReplayTransport
from mlb_predictor.store import GAMES, Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"


@pytest.fixture
def source():
    return StatsApiSource.replay(FIXTURES)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


def _with_elo_trained_on(store, source, start, end, trained_at):
    """Ingest `start`..`end` and save an Elo version trained on what was known
    at `trained_at`."""
    ingest_range(start, end, source, store)
    history = History(load_games(store)).until(trained_at)
    version = train(Elo(), history, FixedClock(trained_at))
    save_model(store, version)
    return version


def _morning(day):
    return FixedClock(datetime.combine(day, datetime.min.time(), ET) + timedelta(hours=10))


def _predictions(store):
    return {
        (r["game_pk"], r["kind"]): r
        for r in store.query("SELECT * FROM predictions ORDER BY game_pk")
    }


def test_morning_writes_one_prediction_per_game_of_the_day_with_the_full_contract(source, store):
    trained_at = datetime(2026, 7, 18, 5, 0, tzinfo=ET)
    version = _with_elo_trained_on(store, source, date(2026, 7, 17), date(2026, 7, 17), trained_at)

    run("morning", _morning(date(2026, 7, 18)), source, store)

    predictions = _predictions(store)
    assert len(predictions) == 15  # the doubleheader gets two
    assert {kind for _, kind in predictions} == {"morning"}
    first = predictions[(824414, "morning")]
    assert first["made_at"] == datetime(2026, 7, 18, 14, 0, tzinfo=UTC)
    assert first["model_version"] == version.version
    assert first["official_date"] == date(2026, 7, 18)
    assert first["away_pitcher_id"] == 683003
    assert first["home_pitcher_id"] == 668909
    assert first["low_confidence"] is False
    assert first["top_shap"] is None  # Elo has no SHAP values
    assert 0.0 < first["p_home"] < 1.0
    assert first["p_home"] + first["p_away"] == pytest.approx(1.0)
    assert (824412, "morning") in predictions


def test_rerunning_the_morning_neither_duplicates_nor_alters_predictions(source, store):
    _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 5, tzinfo=ET)
    )
    run("morning", _morning(date(2026, 7, 18)), source, store)
    before = _predictions(store)
    # A newer model version appears and the run is repeated later that day.
    later = datetime(2026, 7, 18, 11, tzinfo=ET)
    save_model(store, train(Elo(k=20), History(load_games(store)).until(later), FixedClock(later)))

    result = run("morning", FixedClock(datetime(2026, 7, 18, 12, tzinfo=ET)), source, store)

    assert _predictions(store) == before
    assert result.written == ()
    assert len(result.skipped) == 15


@pytest.mark.parametrize(
    "day",
    [
        date(2026, 12, 11),  # off-season
        date(2027, 1, 15),  # off-season
        date(2026, 3, 24),  # Spring Training: exhibitions only
        date(2026, 7, 14),  # All-Star Game only
    ],
)
def test_a_day_without_eligible_games_writes_nothing(source, store, day):
    _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 5, tzinfo=ET)
    )
    before = _snapshot(store)

    result = run("morning", _morning(day), source, store)

    assert result.in_season is False
    assert _snapshot(store) == before


def _snapshot(store):
    return {
        f: (f.stat().st_mtime_ns, f.read_bytes()) for f in store.data_dir.rglob("*") if f.is_file()
    }


def test_cancelled_games_get_no_prediction(source, store):
    _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 5, tzinfo=ET)
    )

    result = run("morning", _morning(date(2026, 9, 27)), source, store)

    predicted = {pk for pk, _ in _predictions(store)}
    assert len(predicted) == 14
    assert 823490 not in predicted  # rained out, coded C
    assert 823490 in result.skipped


# --- LightGBM versions: predictions explained by their top SHAP values ---


def _with_lightgbm_trained_on_a_past_season(store, source, trained_at):
    """Ingest 2026-07-17, add a synthetic 2025 season between the same
    teams (results only, the stronger team usually winning) and save a
    LightGBM version trained on what was known at `trained_at`."""
    ingest_range(date(2026, 7, 17), date(2026, 7, 17), source, store)
    teams = sorted({t for g in load_games(store) for t in (g.home_team_id, g.away_team_id)})
    rng = random.Random(7)
    strength = {t: rng.random() for t in teams}
    rows = []
    for i in range(120):
        day = date(2025, 4, 1) + timedelta(days=i)
        order = rng.sample(teams, len(teams))
        for home, away in zip(order[::2], order[1::2], strict=True):
            home_win = rng.random() < 0.54 + 0.4 * (strength[home] - strength[away])
            rows.append(
                {
                    "game_pk": 9_000_000 + len(rows),
                    "season": 2025,
                    "game_type": "R",
                    "official_date": day,
                    "start_time": datetime.combine(day, time(19, 5), ET),
                    "status": "Final",
                    "status_code": "F",
                    "away_team_id": away,
                    "home_team_id": home,
                    "home_score": 5 if home_win else 2,
                    "away_score": 2 if home_win else 5,
                    "home_win": home_win,
                    "venue_id": home,
                    "day_night": "night",
                }
            )
    store.upsert(GAMES, rows)
    model = LightGbm(store, min_data_in_leaf=20, max_rounds=60)
    version = train(model, History(load_games(store)).until(trained_at), FixedClock(trained_at))
    save_model(store, version)
    return version


def _assert_explained(prediction, version):
    shap = prediction["top_shap"]
    assert prediction["model_version"] == version.version
    assert 0 < len(shap) <= 8
    assert {s["feature"] for s in shap} <= set(FINAL_FEATURES)
    sizes = [abs(s["value"]) for s in shap]
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] > 0


def test_a_lightgbm_version_records_its_version_and_top_shap_values(source, store):
    _with_elo_trained_on(  # an older Elo version: not the active one any more
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 4, tzinfo=ET)
    )
    lgbm = _with_lightgbm_trained_on_a_past_season(
        store, source, datetime(2026, 7, 18, 5, tzinfo=ET)
    )

    run("morning", _morning(date(2026, 7, 18)), source, store)
    run("lineup", _at(14), StatsApiSource(_BeforeTheGames(AT_2PM, started={824414})), store)

    predictions = _predictions(store)
    assert len(predictions) == 16  # 15 mornings, 1 final
    for prediction in predictions.values():
        _assert_explained(prediction, lgbm)  # the active version: the latest trained
    morning, final = predictions[(824657, "morning")], predictions[(824657, "final")]
    assert any(s["feature"] == "elo_home_prob" for s in morning["top_shap"])
    assert 0.0 < final["p_home"] < 1.0


def test_tbd_starters_give_low_confidence_predictions(source, store):
    _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 5, tzinfo=ET)
    )

    run("morning", _morning(date(2027, 3, 25)), source, store)

    predictions = _predictions(store).values()
    assert len(predictions) == 14
    assert all(p["low_confidence"] for p in predictions)
    assert all(p["away_pitcher_id"] is None and p["home_pitcher_id"] is None for p in predictions)


class _FailsOn:
    """An Elo that breaks on one game, standing in for any per-game error
    (e.g. a feature that cannot be computed)."""

    kind = "elo"

    def __init__(self, inner, game_pk):
        self.inner, self.game_pk = inner, game_pk

    def predict(self, games, history):
        if any(g.game_pk == self.game_pk for g in games):
            raise RuntimeError("boom")
        return self.inner.predict(games, history)


def test_a_failing_game_does_not_stop_the_others_and_is_retried_next_run(source, store):
    good = _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 5, tzinfo=ET)
    )
    broken = replace(good, model=_FailsOn(good.model, 824412))

    result = run("morning", _morning(date(2026, 7, 18)), source, store, version=broken)

    assert result.failed == (824412,)
    assert len(result.written) == 14
    assert (824412, "morning") not in _predictions(store)

    retry = run("morning", FixedClock(datetime(2026, 7, 18, 11, tzinfo=ET)), source, store)

    assert retry.written == (824412,)
    assert len(_predictions(store)) == 15


def test_predictions_use_the_latest_version_trained_by_the_run_time(source, store):
    by_then = _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 5, tzinfo=ET)
    )
    _with_elo_trained_on(  # trained after the simulated run: must not be used
        store, source, date(2026, 7, 17), date(2026, 7, 18), datetime(2026, 7, 19, 5, tzinfo=ET)
    )

    run("morning", _morning(date(2026, 7, 18)), source, store)

    assert {p["model_version"] for p in _predictions(store).values()} == {by_then.version}


def test_without_a_model_version_the_run_fails_and_predicts_nothing(source, store):
    with pytest.raises(NoActiveModel):
        run("morning", _morning(date(2026, 7, 18)), source, store)

    assert _predictions(store) == {}


def test_todays_results_in_the_replayed_answers_do_not_leak_into_predictions(source, store):
    # The recorded 2026-07-18 answers already hold that day's final scores.
    version = _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 18), datetime(2026, 7, 18, 5, tzinfo=ET)
    )
    only_the_past = History(
        g for g in load_games(store) if g.official_date < date(2026, 7, 18)
    ).until(datetime(2026, 7, 18, 10, tzinfo=ET))
    game = next(g for g in load_games(store) if g.game_pk == 824657)
    expected = version.model.predict([replace(game, home_win=None)], only_the_past)[0]

    run("morning", _morning(date(2026, 7, 18)), source, store)

    assert _predictions(store)[(824657, "morning")]["p_home"] == pytest.approx(expected)


# --- night (04:00 ET): the previous game day's results and boxscore stats ---


def _night_after(day):
    """04:00 ET of the next day."""
    return FixedClock(datetime.combine(day + timedelta(days=1), time(4), ET))


def _predicted_on_the_morning_of_july_17(source, store):
    """Morning predictions for 2026-07-17 (14 games; 824414 was postponed),
    with an Elo that knew no result yet."""
    _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 17, 5, tzinfo=ET)
    )
    run("morning", _morning(date(2026, 7, 17)), source, store)


def test_night_records_the_previous_days_results_linked_to_the_predictions(source, store):
    _predicted_on_the_morning_of_july_17(source, store)

    result = run("night", _night_after(date(2026, 7, 17)), source, store)

    assert result.day == date(2026, 7, 17)
    assert result.in_season is True
    linked = {r["game_pk"]: r for r in predictions_with_results(store)}
    assert len(linked) == 14
    dodgers_yankees = linked[823524]  # Dodgers 2 @ Yankees 1
    assert dodgers_yankees["kind"] == "morning"
    assert (dodgers_yankees["away_score"], dodgers_yankees["home_score"]) == (2, 1)
    assert dodgers_yankees["home_win"] is False
    assert all(r["home_win"] is not None for r in linked.values())


def test_night_loads_the_box_score_stats_of_every_game_played(source, store):
    _predicted_on_the_morning_of_july_17(source, store)

    result = run("night", _night_after(date(2026, 7, 17)), source, store)

    assert len(result.written) == 14
    assert 824414 not in result.written  # postponed: listed (and played) the next day
    with_stats = store.query("SELECT DISTINCT game_pk FROM pitcher_appearances")
    assert {r["game_pk"] for r in with_stats} == set(result.written)


def test_rerunning_the_night_duplicates_nothing_and_leaves_predictions_alone(source, store):
    _predicted_on_the_morning_of_july_17(source, store)
    run("night", _night_after(date(2026, 7, 17)), source, store)
    tables = ("games", "pitcher_appearances", "batter_games", "predictions")
    before = {t: store.query(f"SELECT * FROM {t} ORDER BY ALL") for t in tables}

    again = run("night", _night_after(date(2026, 7, 17)), source, store)

    assert {t: store.query(f"SELECT * FROM {t} ORDER BY ALL") for t in tables} == before
    assert again.written == ()
    assert len(again.skipped) == 14


class _BoxscoreFailsFor:
    """The replayed API, but one game's box score cannot be fetched."""

    def __init__(self, inner, game_pk):
        self.inner, self.game_pk = inner, game_pk

    def games_between(self, start, end):
        return self.inner.games_between(start, end)

    def boxscore(self, game_pk):
        if game_pk == self.game_pk:
            raise ConnectionError("statsapi.mlb.com unreachable")
        return self.inner.boxscore(game_pk)


def test_a_box_score_that_fails_does_not_stop_the_others_and_is_retried(source, store):
    _predicted_on_the_morning_of_july_17(source, store)

    result = run("night", _night_after(date(2026, 7, 17)), _BoxscoreFailsFor(source, 823524), store)

    assert result.failed == (823524,)
    assert len(result.written) == 13
    # Its result is recorded all the same: it comes with the schedule.
    linked = {r["game_pk"]: r for r in predictions_with_results(store)}
    assert linked[823524]["home_win"] is False

    retry = run("night", _night_after(date(2026, 7, 17)), source, store)

    assert retry.written == (823524,)
    assert retry.failed == ()


@pytest.mark.parametrize(
    "day",
    [
        date(2026, 12, 11),  # off-season
        date(2026, 7, 14),  # All-Star Game only
        date(2026, 3, 24),  # Spring Training: exhibitions only
    ],
)
def test_a_night_after_a_day_without_eligible_games_writes_nothing(source, store, day):
    _predicted_on_the_morning_of_july_17(source, store)
    before = _snapshot(store)

    result = run("night", _night_after(day), source, store)

    assert result.in_season is False
    assert _snapshot(store) == before


# --- lineup (hourly, 11:00-22:00 ET): final predictions once both lineups are out ---
#
# Recorded answers for past days are all post-game (every lineup out, every
# game final), and in December no game is upcoming. So the pre-game answers
# below are derived from the real 2026-07-18 recording: statuses set back to
# Scheduled (or In Progress), scores and winners removed, and only the chosen
# sides' lineups kept (the API omits a side's key until it is published).


class _BeforeTheGames:
    """The replayed API as it would have answered during 2026-07-18."""

    def __init__(self, lineups, started=()):
        self.inner = ReplayTransport(FIXTURES)
        self.lineups, self.started = lineups, set(started)

    def get(self, path, params):
        payload = copy.deepcopy(self.inner.get(path, params))
        if path == "/v1/schedule":
            for listing in payload.get("dates", []):
                for raw in listing["games"]:
                    self._rewind(raw)
        return payload

    def _rewind(self, raw):
        if raw["status"]["codedGameState"] in ("D", "C"):
            return
        if raw["gamePk"] in self.started:
            raw["status"] = {"abstractGameState": "Live", "codedGameState": "I",
                             "detailedState": "In Progress"}  # fmt: skip
        else:
            raw["status"] = {"abstractGameState": "Preview", "codedGameState": "S",
                             "detailedState": "Scheduled"}  # fmt: skip
        for side in ("away", "home"):
            raw["teams"][side].pop("isWinner", None)
            if raw["gamePk"] not in self.started:
                raw["teams"][side].pop("score", None)
        published = self.lineups.get(raw["gamePk"], ())
        kept = {f"{s}Players": raw["lineups"][f"{s}Players"] for s in published}
        if kept:
            raw["lineups"] = kept
        else:
            raw.pop("lineups", None)


# At 14:00 ET: game 1 of the doubleheader (824414, 17:10Z) is under way;
# 824657 (18:20Z) has both lineups; 823441 (19:05Z) only the home one.
AT_2PM = {824414: ("away", "home"), 824657: ("away", "home"), 823441: ("home",)}
# At 16:00 ET: 823441 and the doubleheader's game 2 (824412, 23:10Z) have both.
AT_4PM = {**AT_2PM, 823441: ("away", "home"), 824412: ("away", "home")}


def _at(hour):
    return FixedClock(datetime(2026, 7, 18, hour, tzinfo=ET))


def _lineup_ready(store, source):
    """A store with the 2026-07-18 morning predictions made."""
    _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 5, tzinfo=ET)
    )
    run("morning", _morning(date(2026, 7, 18)), source, store)


def test_lineup_writes_a_final_prediction_only_once_both_lineups_are_confirmed(source, store):
    _lineup_ready(store, source)
    at_2pm = StatsApiSource(_BeforeTheGames(AT_2PM, started={824414}))

    result = run("lineup", _at(14), at_2pm, store)

    assert result.written == (824657,)
    finals = {pk: p for (pk, kind), p in _predictions(store).items() if kind == "final"}
    assert set(finals) == {824657}
    final, morning = finals[824657], _predictions(store)[(824657, "morning")]
    assert final["made_at"] == datetime(2026, 7, 18, 18, 0, tzinfo=UTC)
    assert final["model_version"] == morning["model_version"]
    assert (final["away_pitcher_id"], final["home_pitcher_id"]) == (
        morning["away_pitcher_id"],
        morning["home_pitcher_id"],
    )
    assert final["p_home"] + final["p_away"] == pytest.approx(1.0)
    assert 823441 not in result.written  # only the home lineup is out


def test_each_game_gets_one_final_prediction_however_many_hourly_runs(source, store):
    _lineup_ready(store, source)
    at_2pm = StatsApiSource(_BeforeTheGames(AT_2PM, started={824414}))
    at_4pm = StatsApiSource(_BeforeTheGames(AT_4PM, started={824414, 824657}))
    run("lineup", _at(14), at_2pm, store)
    first_final = _predictions(store)[(824657, "final")]

    later = run("lineup", _at(16), at_4pm, store)
    again = run("lineup", _at(17), at_4pm, store)

    assert set(later.written) == {823441, 824412}
    assert again.written == ()
    finals = {pk: p for (pk, kind), p in _predictions(store).items() if kind == "final"}
    assert set(finals) == {824657, 823441, 824412}
    assert finals[824657] == first_final  # untouched by the later runs
    assert finals[823441]["made_at"] == datetime(2026, 7, 18, 20, 0, tzinfo=UTC)
    assert len([kind for _, kind in _predictions(store) if kind == "morning"]) == 15


def test_a_game_already_under_way_gets_no_final_prediction(source, store):
    _lineup_ready(store, source)
    at_2pm = StatsApiSource(_BeforeTheGames(AT_2PM, started={824414}))

    result = run("lineup", _at(14), at_2pm, store)

    assert 824414 in result.skipped  # both lineups are out, but it started at 13:10
    assert (824414, "final") not in _predictions(store)


def test_without_confirmed_lineups_no_final_prediction_is_written(source, store):
    _lineup_ready(store, source)
    before = _predictions(store)

    result = run("lineup", _at(11), StatsApiSource(_BeforeTheGames({})), store)

    assert result.written == ()
    assert len(result.skipped) == 15
    assert _predictions(store) == before


def test_a_lineup_run_on_a_day_without_eligible_games_writes_nothing(source, store):
    _lineup_ready(store, source)
    before = _snapshot(store)

    result = run("lineup", FixedClock(datetime(2026, 12, 11, 15, tzinfo=ET)), source, store)

    assert result.in_season is False
    assert _snapshot(store) == before


def test_a_failing_final_prediction_does_not_stop_the_others_and_is_retried(source, store):
    _lineup_ready(store, source)
    good = active_model(store, datetime(2026, 7, 18, 16, tzinfo=ET))
    at_4pm = StatsApiSource(_BeforeTheGames(AT_4PM))
    broken = replace(good, model=_FailsOn(good.model, 823441))

    result = run("lineup", _at(16), at_4pm, store, version=broken)

    assert result.failed == (823441,)
    assert set(result.written) == {824414, 824657, 824412}

    retry = run("lineup", _at(17), at_4pm, store)

    assert retry.written == (823441,)


class _LineupAware:
    """A feature-based model's `predict`: takes `with_lineups`."""

    kind = "spy"

    def __init__(self):
        self.calls = []

    def predict(self, games, history, *, with_lineups=False):
        self.calls.append(with_lineups)
        return [0.5 for _ in games]


def test_final_predictions_ask_feature_models_for_the_lineup_features(source, store):
    elo = _with_elo_trained_on(
        store, source, date(2026, 7, 17), date(2026, 7, 17), datetime(2026, 7, 18, 5, tzinfo=ET)
    )
    spy = _LineupAware()
    version = replace(elo, model=spy)

    run("morning", _morning(date(2026, 7, 18)), source, store, version=version)
    assert set(spy.calls) == {False}
    spy.calls.clear()
    run("lineup", _at(14), StatsApiSource(_BeforeTheGames(AT_2PM)), store, version=version)

    assert spy.calls == [True, True]  # 824414 and 824657


def _row(game_pk, kind, p_home):
    day = date(2026, 7, 18)
    return {
        "game_pk": game_pk, "kind": kind, "season": 2026, "official_date": day,
        "made_at": datetime.combine(day, time(10), ET), "model_version": "elo-20260718T090000Z",
        "p_home": p_home, "p_away": 1 - p_home, "away_pitcher_id": None,
        "home_pitcher_id": None, "low_confidence": False, "top_shap": None,
    }  # fmt: skip


def test_appending_predictions_adds_new_keys_and_never_rewrites_a_stored_one(store):
    assert append_predictions(store, [_row(1, "morning", 0.6)]) == [_row(1, "morning", 0.6)]

    written = append_predictions(
        store, [_row(1, "morning", 0.4), _row(1, "final", 0.7), _row(2, "morning", 0.5)]
    )

    assert [(r["game_pk"], r["kind"]) for r in written] == [(1, "final"), (2, "morning")]
    stored = {key: r["p_home"] for key, r in _predictions(store).items()}
    assert stored == {(1, "morning"): 0.6, (1, "final"): 0.7, (2, "morning"): 0.5}
