"""Walk-forward evaluation (test point 2): a season range and a model config in,
a per-season metrics report out, saved in the store."""

from datetime import UTC, date, datetime, timedelta

import pytest

from mlb_predictor.clock import FixedClock
from mlb_predictor.elo import Elo
from mlb_predictor.evaluation import load_report, save_report, walk_forward
from mlb_predictor.metrics import CalibrationBin
from mlb_predictor.model import Game
from mlb_predictor.store import Store

NOW = FixedClock(datetime(2026, 12, 11, 12, 0, tzinfo=UTC))


def season_games(season, n_days=6, first_pk=None):
    """Two games a day between three teams; home wins on even days. One tie
    and one cancelled game at the end, which nobody can be scored on."""
    first_pk = first_pk or season * 1000
    start = date(season, 4, 1)
    games = []
    for i in range(n_days):
        day = start + timedelta(days=i)
        for j, (home, away) in enumerate([(1, 2), (3, 1)]):
            games.append(
                _game(first_pk + 2 * i + j, season, day, home, away, i % 2 == 0, 17 + 6 * j)
            )
    last = start + timedelta(days=n_days)
    games.append(_game(first_pk + 900, season, last, 1, 2, None, 23))  # tie
    games.append(_game(first_pk + 901, season, last, 2, 3, None, 23))  # cancelled
    return games


def _game(pk, season, day, home, away, home_win, hour):
    return Game(
        game_pk=pk,
        season=season,
        game_type="R",
        official_date=day,
        start_time=datetime(day.year, day.month, day.day, hour, 5, tzinfo=UTC),
        home_team_id=home,
        away_team_id=away,
        home_win=home_win,
    )


class Spy:
    """A WinModel that predicts a constant and records what it was shown."""

    kind = "spy"
    log: list

    def __init__(self, p=0.6):
        self.p = p
        self.log = Spy.log

    def params(self):
        return {"p": self.p}

    def fit(self, history):
        self.log.append(("fit", [g.season for g in history.games], history.as_of))

    def predict(self, games, history):
        self.log.append(("predict", list(games), history))
        return [self.p] * len(games)

    def dump_state(self):
        return ""

    @classmethod
    def load(cls, params, state):
        return cls(**params)


@pytest.fixture
def spy_log():
    Spy.log = []
    return Spy.log


ALL_GAMES = season_games(2014) + season_games(2015) + season_games(2016) + season_games(2017)


def test_training_never_includes_the_test_season_or_later(spy_log):
    walk_forward(ALL_GAMES, Spy, first=2015, last=2016, clock=NOW)

    fits = [(seasons, as_of) for kind, seasons, as_of in spy_log if kind == "fit"]
    assert [set(seasons) for seasons, _ in fits] == [{2014}, {2014, 2015}]


def test_each_prediction_only_sees_results_known_before_the_game(spy_log):
    walk_forward(ALL_GAMES, Spy, first=2015, last=2016, clock=NOW)

    predictions = [entry for entry in spy_log if entry[0] == "predict"]
    assert predictions
    for _, games, history in predictions:
        for target in games:
            assert history.as_of <= target.start_time
            assert all(g.season <= target.season for g in history.games)
            assert all(g.result_known_at <= history.as_of for g in history.games)
            assert all(g.official_date < target.official_date for g in history.games)


def test_only_games_with_a_result_in_the_test_seasons_are_scored(spy_log):
    report = walk_forward(ALL_GAMES, Spy, first=2015, last=2016, clock=NOW)

    assert [s.season for s in report.seasons] == [2015, 2016]
    assert [s.metrics.n_games for s in report.seasons] == [12, 12]
    assert [s.training_seasons for s in report.seasons] == [[2014], [2014, 2015]]


def test_metrics_of_a_constant_model_on_a_known_season(spy_log):
    report = walk_forward(ALL_GAMES, Spy, first=2017, last=2017, clock=NOW)

    # p = 0.6 always; home wins on days 0, 2, 4: 6 of the 12 games
    metrics = report.seasons[0].metrics
    assert metrics.log_loss == pytest.approx(0.713558, abs=1e-6)  # (0.51083 + 0.91629) / 2
    assert metrics.brier == pytest.approx(0.26)  # (0.16 + 0.36) / 2
    assert metrics.accuracy == 0.5
    assert metrics.calibration == [
        CalibrationBin(lower=0.6, upper=0.7, n_games=12, mean_predicted=0.6, observed=0.5)
    ]


def test_the_report_records_model_config_and_creation_time(spy_log):
    report = walk_forward(ALL_GAMES, lambda: Spy(p=0.55), first=2016, last=2017, clock=NOW)

    assert report.model_kind == "spy"
    assert report.params == {"p": 0.55}
    assert report.created_at == NOW.now()
    assert report.first_season == 2016
    assert report.last_season == 2017


def test_a_saved_report_reads_back_the_same(tmp_path):
    store = Store(tmp_path)
    report = walk_forward(ALL_GAMES, Elo, first=2015, last=2017, clock=NOW)

    save_report(store, report)

    assert load_report(store, report.report_id) == report


def test_saving_the_same_evaluation_twice_keeps_one_report(tmp_path):
    store = Store(tmp_path)
    report = walk_forward(ALL_GAMES, Elo, first=2015, last=2017, clock=NOW)

    save_report(store, report)
    save_report(store, report)

    rows = store.query("SELECT season FROM evaluation_reports ORDER BY season")
    assert [r["season"] for r in rows] == [2015, 2016, 2017]


def test_changing_later_results_does_not_change_earlier_predictions():
    altered = [
        g
        if not (g.season == 2016 and g.official_date >= date(2016, 4, 4))
        else Game(**{**g.__dict__, "home_win": not g.home_win if g.home_win is not None else None})
        for g in ALL_GAMES
    ]
    early = date(2016, 4, 4)

    def early_predictions(games):
        Spy.log = []
        recorder = Recorder()
        walk_forward(games, lambda: recorder, first=2016, last=2016, clock=NOW)
        early_ones = {pk: p for pk, day, p in recorder.seen if day < early}
        assert len(early_ones) == 6
        return early_ones

    assert early_predictions(ALL_GAMES) == early_predictions(altered)


class Recorder(Elo):
    def __init__(self):
        super().__init__()
        self.seen = []

    def predict(self, games, history):
        probabilities = super().predict(games, history)
        self.seen += [
            (g.game_pk, g.official_date, p) for g, p in zip(games, probabilities, strict=True)
        ]
        return probabilities


def test_the_report_keeps_every_scored_game_prediction(spy_log):
    report = walk_forward(ALL_GAMES, Spy, first=2017, last=2017, clock=NOW)

    predictions = report.seasons[0].predictions
    assert len(predictions) == 12
    assert {p.game_pk for p in predictions} == {
        g.game_pk for g in ALL_GAMES if g.season == 2017 and g.home_win is not None
    }
    first = min(predictions, key=lambda p: p.game_pk)
    assert (first.game_pk, first.p_home, first.home_win) == (2017000, 0.6, True)
