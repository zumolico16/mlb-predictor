"""LightGBM (test point 2: Elo and LightGBM run through the same interface).

The stores here are small synthetic leagues of games only (no box lines):
team strengths are fixed, so team form and Elo features carry a real signal
and the other features are NULL, which LightGBM must take as they are.
"""

import random
import shutil
from datetime import UTC, date, datetime, timedelta

import pytest

from mlb_predictor.cli import main
from mlb_predictor.clock import ET, FixedClock
from mlb_predictor.elo import Elo
from mlb_predictor.evaluation import reference_time, walk_forward
from mlb_predictor.features import build_features
from mlb_predictor.lightgbm_model import MODEL_FEATURES, LightGbm
from mlb_predictor.model import History, load_games
from mlb_predictor.registry import latest_model, load_model, make_model, save_model, train
from mlb_predictor.store import GAMES, Store

NOW = FixedClock(datetime(2026, 12, 11, 12, 0, tzinfo=UTC))
STRENGTH = {1: 0.9, 2: 0.7, 3: 0.55, 4: 0.45, 5: 0.3, 6: 0.1}
# Small data: let trees split on few games.
SMALL = {"min_data_in_leaf": 10, "num_leaves": 4, "max_rounds": 60}


def league(store: Store, seasons=(2024, 2025, 2026), days=80, seed=1) -> Store:
    """Three games a day between six teams; the stronger team usually wins."""
    rng = random.Random(seed)
    rows, pk = [], 0
    for season in seasons:
        for i in range(days):
            day = date(season, 4, 1) + timedelta(days=i)
            teams = rng.sample(range(1, 7), 6)
            for home, away in zip(teams[::2], teams[1::2], strict=True):
                pk += 1
                p_home = 0.5 + 0.9 * (STRENGTH[home] - STRENGTH[away]) / 2 + 0.04
                home_win = rng.random() < p_home
                rows.append(
                    {
                        "game_pk": pk,
                        "season": season,
                        "game_type": "R",
                        "official_date": day,
                        "start_time": datetime(season, 4, 1, 19, 5, tzinfo=ET) + timedelta(days=i),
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
    build_features(store, seasons[0], seasons[-1])
    return store


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return league(Store(tmp_path_factory.mktemp("league")))


def test_elo_and_lightgbm_run_through_the_same_interface(store):
    games = load_games(store)

    reports = [
        walk_forward(games, make, 2025, 2026, NOW)
        for make in (Elo, lambda: LightGbm(store=store, **SMALL))
    ]

    elo, lgbm = reports
    assert [r.model_kind for r in reports] == ["elo", "lightgbm"]
    assert [s.season for s in lgbm.seasons] == [2025, 2026]
    assert [s.metrics.n_games for s in lgbm.seasons] == [s.metrics.n_games for s in elo.seasons]
    assert [s.training_seasons for s in lgbm.seasons] == [[2024], [2024, 2025]]
    # Learned the strengths (coin flip: 0.693), as well as Elo does (Elo is
    # near the best possible here: the strengths are fixed and Elo-shaped).
    assert lgbm.seasons[-1].metrics.log_loss < 0.67
    assert lgbm.seasons[-1].metrics.log_loss < elo.seasons[-1].metrics.log_loss + 0.01


def test_a_saved_lightgbm_version_predicts_exactly_like_the_trained_one(store):
    games = load_games(store)
    training = History(g for g in games if g.season < 2026)
    day = [g for g in games if g.official_date == date(2026, 5, 1)]
    as_of = reference_time(day[0])

    trained = train(make_model("lightgbm", SMALL, store=store), training, NOW)
    save_model(store, trained)
    restored = load_model(store, trained.version)

    assert restored.kind == "lightgbm"
    assert restored.params == trained.params == LightGbm(**SMALL).params()
    assert restored.training_seasons == [2024, 2025]
    expected = trained.model.predict(day, History(games).until(as_of))
    assert restored.model.predict(day, History(games).until(as_of)) == expected
    assert len(set(expected)) > 1


def test_the_train_command_saves_a_lightgbm_version(store, capsys):
    params = [arg for name, value in SMALL.items() for arg in ("--param", f"{name}={value}")]
    argv = ["train", "--model", "lightgbm", "--data-dir", str(store.data_dir), *params]

    assert main([*argv, "--now", "2026-12-12T09:00:00+00:00"]) == 0

    version = latest_model(store, "lightgbm")
    assert version.version == "lightgbm-20261212T090000Z"
    assert version.training_seasons == [2024, 2025, 2026]
    assert version.params["num_leaves"] == 4
    assert version.metrics["season"] == 2026
    assert "lightgbm-20261212T090000Z trained on 2024-2026" in capsys.readouterr().out


def test_a_vector_missing_from_the_features_table_is_computed_the_same(store, tmp_path):
    bare = Store(tmp_path / "bare")
    shutil.copytree(store.data_dir / "games", bare.data_dir / "games")
    games = load_games(store)
    model = LightGbm(store, **SMALL)
    model.fit(History(g for g in games if g.season < 2026))
    day = [g for g in games if g.official_date == date(2026, 6, 1)]
    history = History(games).until(reference_time(day[0]))

    expected = model.predict(day, history)

    assert LightGbm.load(model.params(), model.dump_state(), bare).predict(day, history) == (
        pytest.approx(expected, abs=1e-9)
    )


def test_a_history_older_than_what_the_model_learned_is_refused(store):
    games = load_games(store)
    model = LightGbm(store, **SMALL)
    model.fit(History(games))
    target = [g for g in games if g.official_date == date(2026, 6, 1)]

    with pytest.raises(ValueError, match="already learned"):
        model.predict(target, History(games).until(reference_time(target[0])))


def test_the_final_calibration_is_platt_or_isotonic(store):
    model = LightGbm(store, **SMALL)

    model.fit(History(g for g in load_games(store) if g.season < 2026))

    assert model.calibration in ("platt", "isotonic")


def test_explanations_add_up_to_the_prediction_in_log_odds(store):
    games = load_games(store)
    model = LightGbm(store, **SMALL)
    model.fit(History(g for g in games if g.season < 2026))
    day = [g for g in games if g.official_date == date(2026, 6, 1)]
    history = History(games).until(reference_time(day[0]))

    explanations = model.explain(day, history)
    p_home = model.predict(day, history)

    assert len(explanations) == len(day)
    for explanation in explanations:
        names = [name for name, _ in explanation.contributions]
        sizes = [abs(value) for _, value in explanation.contributions]
        assert "elo_home_prob" in names  # Elo's baseline, the trees' starting point
        assert set(names) <= set(MODEL_FEATURES)
        assert sizes == sorted(sizes, reverse=True)
    # The calibration is monotone: more log-odds, more P(home win).
    log_odds = [e.log_odds for e in explanations]
    ranked = [p for _, p in sorted(zip(log_odds, p_home, strict=True))]
    assert ranked == sorted(ranked)
    assert len(set(log_odds)) > 1


def test_lineup_predictions_accept_the_lineup_flag(store):
    games = load_games(store)
    model = LightGbm(store, **SMALL)
    model.fit(History(g for g in games if g.season < 2026))
    day = [g for g in games if g.official_date == date(2026, 6, 1)]
    history = History(games).until(reference_time(day[0]))

    morning = model.predict(day, history)
    final = model.predict(day, history, with_lineups=True)

    # The league has no lineups: the lineup-aware booster sees them missing.
    assert final == pytest.approx(morning, abs=0.05)
    restored = LightGbm.load(model.params(), model.dump_state(), store)
    assert restored.predict(day, history, with_lineups=True) == final
