"""Walk-forward evaluation (test point 2): a season range and a model config in,
a per-season metrics report out, saved in the store."""

from datetime import UTC, date, datetime, timedelta

import pytest

from mlb_predictor.clock import ET, FixedClock
from mlb_predictor.elo import Elo
from mlb_predictor.evaluation import (
    CADENCES,
    DEFAULT_CADENCE,
    MIN_LOG_LOSS_GAIN,
    EvaluationReport,
    GamePrediction,
    SeasonReport,
    cadence_of,
    cadence_reports,
    choose_cadence,
    load_report,
    reference_time,
    save_report,
    walk_forward,
)
from mlb_predictor.metrics import CalibrationBin, score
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


# Retrain cadences: within a test season, the model is refit at each cadence
# boundary on every result known then, and predicts until the next boundary.


def fits_and_predictions(log):
    """[(fit history, [games predicted with that fit])] in order."""
    out = []
    for entry in log:
        if entry[0] == "fit":
            out.append((entry[2], entry[3], []))
        elif entry[0] == "predict":
            out[-1][2].extend(entry[1])
    return out


class FitSpy(Spy):
    def fit(self, history):
        self.log.append(("fit", None, history.as_of, list(history.games)))


LONG_2016 = season_games(2015) + season_games(2016, n_days=40)  # 2016-04-01 (Fri) .. 05-10


def morning(day):
    return datetime(day.year, day.month, day.day, 10, tzinfo=ET)


@pytest.mark.parametrize(
    ("cadence", "fit_days"),
    [
        ("season", [date(2016, 4, 1)]),
        ("monthly", [date(2016, 4, 1), date(2016, 5, 1)]),
        (
            "weekly",
            [date(2016, 4, d) for d in (1, 4, 11, 18, 25)] + [date(2016, 5, 2), date(2016, 5, 9)],
        ),
        ("daily", [date(2016, 4, 1) + timedelta(days=i) for i in range(40)]),
    ],
)
def test_the_model_is_refit_at_each_cadence_boundary(spy_log, cadence, fit_days):
    walk_forward(LONG_2016, FitSpy, first=2016, last=2016, clock=NOW, cadence=cadence)

    fits = fits_and_predictions(spy_log)
    assert [as_of for as_of, _, _ in fits] == [morning(d) for d in fit_days]
    predicted = [g.official_date for _, _, games in fits for g in games]
    assert len(predicted) == 80
    for i, (as_of, _, games) in enumerate(fits):
        until = fits[i + 1][0] if i + 1 < len(fits) else None
        assert games
        assert all(as_of <= reference_time(g) for g in games)
        assert all(until is None or reference_time(g) < until for g in games)


@pytest.mark.parametrize("cadence", CADENCES)
def test_no_fit_uses_a_result_known_after_its_boundary(spy_log, cadence):
    walk_forward(LONG_2016, FitSpy, first=2016, last=2016, clock=NOW, cadence=cadence)

    for as_of, history, _ in fits_and_predictions(spy_log):
        assert all(g.result_known_at <= as_of for g in history)
        # ... and every result known by then is used: last season and this one so far
        known = [g for g in LONG_2016 if g.home_win is not None and g.result_known_at <= as_of]
        assert len(history) == len(known)


class HomeRate:
    """Predicts the home-win rate of its training set: learns only in fit."""

    kind = "home-rate"

    def params(self):
        return {}

    def fit(self, history):
        self.p = sum(bool(g.home_win) for g in history.games) / len(history.games)

    def predict(self, games, history):
        return [self.p] * len(games)


def test_changing_later_results_does_not_change_predictions_before_them():
    change_from = date(2016, 4, 11)
    altered = [
        Game(**{**g.__dict__, "home_win": True})
        if g.season == 2016 and g.official_date >= change_from
        else g
        for g in LONG_2016
    ]

    def predictions(games):
        report = walk_forward(games, HomeRate, first=2016, last=2016, clock=NOW, cadence="weekly")
        days = {g.game_pk: g.official_date for g in games}
        return report.seasons[0].predictions, days

    original, days = predictions(LONG_2016)
    changed, _ = predictions(altered)
    before = [(p.game_pk, p.p_home) for p in original if days[p.game_pk] < change_from]
    assert before == [(p.game_pk, p.p_home) for p in changed if days[p.game_pk] < change_from]
    # the refits do learn from the season's results: later weeks see the change
    week_after = date(2016, 4, 18)
    assert [p.p_home for p in original if days[p.game_pk] >= week_after] != [
        p.p_home for p in changed if days[p.game_pk] >= week_after
    ]


def test_the_cadence_is_part_of_the_report_and_its_id(tmp_path):
    store = Store(tmp_path)
    season = walk_forward(LONG_2016, Elo, first=2016, last=2016, clock=NOW)
    weekly = walk_forward(LONG_2016, Elo, first=2016, last=2016, clock=NOW, cadence="weekly")

    save_report(store, season)
    save_report(store, weekly)

    assert (season.cadence, weekly.cadence) == ("season", "weekly")
    assert weekly.report_id == season.report_id + "-weekly"
    assert load_report(store, weekly.report_id) == weekly
    assert load_report(store, season.report_id).cadence == "season"
    assert (cadence_of(season.report_id), cadence_of(weekly.report_id)) == ("season", "weekly")


def test_an_unknown_cadence_is_refused():
    with pytest.raises(ValueError, match="hourly"):
        walk_forward(LONG_2016, Elo, first=2016, last=2016, clock=NOW, cadence="hourly")


def cadence_report(cadence, probabilities, outcomes, season=2024):
    predictions = tuple(
        GamePrediction(pk, p, won)
        for pk, (p, won) in enumerate(zip(probabilities, outcomes, strict=True))
    )
    return EvaluationReport(
        report_id=f"m-{season}-{season}-0-{cadence}",
        created_at=NOW.now(),
        model_kind="m",
        params={},
        first_season=season,
        last_season=season,
        seasons=[SeasonReport(season, [season - 1], score(probabilities, outcomes), predictions)],
        cadence=cadence,
    )


OUTCOMES = [True, False] * 10
COIN = [0.5] * 20  # log-loss ln 2 = 0.6931
SHARP = [0.6 if won else 0.4 for won in OUTCOMES]  # log-loss 0.5108 on every game


def test_the_fastest_cadence_with_a_measurable_gain_is_chosen():
    reports = [
        cadence_report("season", COIN, OUTCOMES),
        cadence_report("monthly", COIN, OUTCOMES),  # no gain over season
        cadence_report("weekly", SHARP, OUTCOMES),  # 0.1823 better than season, on every game
        cadence_report("daily", [p + 0.0001 if p > 0.5 else p for p in SHARP], OUTCOMES),
    ]

    choice = choose_cadence(reports)

    assert choice.cadence == "weekly"
    steps = {c.cadence: c for c in choice.comparisons}
    assert (steps["monthly"].against, steps["monthly"].measurable) == ("season", False)
    assert steps["weekly"].against == "season"  # the choice so far, not monthly's
    assert steps["weekly"].log_loss_gain == pytest.approx(0.182322, abs=1e-6)
    assert steps["weekly"].measurable
    assert steps["daily"].against == "weekly"
    assert 0 < steps["daily"].log_loss_gain < MIN_LOG_LOSS_GAIN
    assert not steps["daily"].measurable


def test_a_gain_within_the_noise_is_not_measurable():
    # right with 0.6 on 12 games, wrong with 0.6 on 8: +0.02 per game on average,
    # but the per-game differences swing by +-0.2 (standard error ~0.045)
    outcomes = [True] * 12 + [False] * 8
    reports = [
        cadence_report("season", [0.5] * 20, outcomes),
        cadence_report("weekly", [0.6] * 20, outcomes),
    ]

    choice = choose_cadence(reports)

    assert choice.cadence == "season"
    (step,) = choice.comparisons
    assert step.log_loss_gain == pytest.approx(0.02, abs=0.001)
    assert step.standard_error == pytest.approx(0.045, abs=0.005)
    assert not step.measurable


def test_cadences_are_compared_on_the_games_both_predicted():
    long = cadence_report("season", COIN * 2, OUTCOMES * 2)  # games 0..39
    short = cadence_report("weekly", SHARP, OUTCOMES)  # games 0..19

    (step,) = choose_cadence([long, short]).comparisons

    assert step.n_games == 20


def test_without_any_backtest_the_default_cadence_is_weekly():
    assert choose_cadence([]).cadence == DEFAULT_CADENCE == "weekly"


def test_the_stored_backtest_of_each_cadence_is_found_for_a_model_config(tmp_path):
    store = Store(tmp_path)
    for cadence, first in [("season", 2015), ("weekly", 2016), ("weekly", 2015), ("daily", 2016)]:
        save_report(
            store, walk_forward(LONG_2016, Elo, first=first, last=2016, clock=NOW, cadence=cadence)
        )
    other = walk_forward(LONG_2016, lambda: Elo(k=9), first=2015, last=2016, clock=NOW)
    save_report(store, other)

    found = cadence_reports(store, "elo", Elo().params())

    # one per cadence, the one with the most games when there are several
    assert sorted((r.cadence, r.first_season) for r in found) == [
        ("daily", 2016),
        ("season", 2015),
        ("weekly", 2015),
    ]
