"""Trained models are versioned with metadata and restored from the store."""

from datetime import UTC, date, datetime, timedelta

import pytest

from mlb_predictor.clock import FixedClock
from mlb_predictor.elo import Elo
from mlb_predictor.model import Game, History
from mlb_predictor.registry import (
    active_model,
    kind_of,
    latest_model,
    load_model,
    save_model,
    train,
)
from mlb_predictor.store import Store

CLOCK = FixedClock(datetime(2026, 12, 11, 15, 30, tzinfo=UTC))


def _game(pk, day, home, away, home_win):
    return Game(
        pk,
        day.year,
        "R",
        day,
        datetime(day.year, day.month, day.day, 23, tzinfo=UTC),
        home,
        away,
        home_win,
    )


GAMES = [
    _game(1, date(2025, 5, 1), 147, 111, True),
    _game(2, date(2025, 5, 2), 111, 139, False),
    _game(3, date(2026, 5, 1), 139, 147, True),
]


def test_training_records_version_time_seasons_params_and_metrics():
    version = train(Elo(k=5), History(GAMES), CLOCK, metrics={"log_loss": 0.68})

    assert version.version == "elo-20261211T153000Z"
    assert version.kind == "elo"
    assert version.trained_at == CLOCK.now()
    assert version.training_seasons == [2025, 2026]
    assert version.params["k"] == 5
    assert version.metrics == {"log_loss": 0.68}


def test_a_saved_model_predicts_exactly_like_the_trained_one(tmp_path):

    store = Store(tmp_path)
    trained = train(Elo(k=5), History(GAMES), CLOCK)
    save_model(store, trained)
    target = _game(4, date(2026, 5, 3), 147, 139, None)
    as_of = datetime(2026, 5, 3, 14, tzinfo=UTC)

    restored = load_model(store, trained.version)

    assert restored.version == trained.version
    assert restored.metrics == {}
    expected = trained.model.predict([target], History(GAMES).until(as_of))
    assert restored.model.predict([target], History(GAMES).until(as_of)) == pytest.approx(expected)


def test_the_latest_version_of_a_kind_is_the_most_recently_trained(tmp_path):

    store = Store(tmp_path)
    older = train(Elo(), History(GAMES[:2]), FixedClock(datetime(2026, 1, 1, tzinfo=UTC)))
    newer = train(Elo(), History(GAMES), CLOCK)
    save_model(store, newer)
    save_model(store, older)

    assert latest_model(store, "elo").version == newer.version
    assert latest_model(store, "lightgbm") is None


def test_an_unknown_version_is_an_error(tmp_path):

    with pytest.raises(KeyError, match="nope"):
        load_model(Store(tmp_path), "nope")


def test_the_kind_of_a_version_is_read_from_its_id():
    assert kind_of(train(Elo(k=5), History(GAMES), CLOCK).version) == "elo"
    assert kind_of("lightgbm-20260325T090000Z") == "lightgbm"


def test_the_active_model_is_the_newest_version_of_any_kind_trained_by_then(tmp_path):
    store = Store(tmp_path)
    first = datetime(2026, 3, 1, 9, tzinfo=UTC)
    save_model(store, train(Elo(k=5), History(GAMES), FixedClock(first)))
    save_model(store, train(Elo(k=6), History(GAMES), FixedClock(first + timedelta(days=7))))

    assert active_model(store, first + timedelta(days=3)).version == "elo-20260301T090000Z"
    assert active_model(store, first + timedelta(days=7)).params["k"] == 6
    assert active_model(store, first - timedelta(seconds=1)) is None
