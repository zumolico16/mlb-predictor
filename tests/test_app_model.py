"""The Modelo page's read-only queries: backtest, comparison, cadence, active version."""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mlb_predictor.app_model import (
    CadenceBacktest,
    active_version,
    backtest,
    cadence_backtest,
    explain_cadence,
    last_result_day,
)
from mlb_predictor.clock import FixedClock
from mlb_predictor.elo import Elo
from mlb_predictor.evaluation import (
    CadenceChoice,
    CadenceComparison,
    EvaluationReport,
    GamePrediction,
    SeasonReport,
    save_report,
)
from mlb_predictor.metrics import score
from mlb_predictor.model import Game, History
from mlb_predictor.registry import save_model, train
from mlb_predictor.store import Store

CREATED = datetime(2026, 12, 1, 12, tzinfo=UTC)
LGBM_PARAMS = {"num_leaves": 4, "seed": 13}
ELO_PARAMS = {"k": 5.0}

# Ten games per season, the home team winning the first six.
OUTCOMES = [True] * 6 + [False] * 4


def _season(season, probabilities, first_pk):
    predictions = tuple(
        GamePrediction(first_pk + i, p, won)
        for i, (p, won) in enumerate(zip(probabilities, OUTCOMES, strict=True))
    )
    return SeasonReport(season, [season - 1], score(probabilities, OUTCOMES), predictions)


def _report(kind, params, seasons, cadence="season", digest="0"):
    """`seasons`: {season: probabilities of its ten games} (game_pk = season * 100 + i)."""
    first, last = min(seasons), max(seasons)
    suffix = "" if cadence == "season" else f"-{cadence}"
    return EvaluationReport(
        report_id=f"{kind}-{first}-{last}-{digest}{suffix}",
        created_at=CREATED,
        model_kind=kind,
        params=params,
        first_season=first,
        last_season=last,
        seasons=[_season(s, ps, s * 100) for s, ps in sorted(seasons.items())],
        cadence=cadence,
    )


SHARP = [0.7] * 6 + [0.3] * 4  # right on every game: log-loss 0.3567
COIN = [0.5] * 10  # log-loss ln 2 = 0.6931
WRONG = [0.4] * 6 + [0.6] * 4  # wrong on every game: log-loss 0.9163


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "data")
    save_report(store, _report("lightgbm", LGBM_PARAMS, {2024: SHARP, 2025: COIN}))
    save_report(store, _report("elo", ELO_PARAMS, {2023: COIN, 2024: COIN, 2025: WRONG}))
    return store


def test_the_backtest_compares_lightgbm_and_elo_season_by_season(store):
    seasons = backtest(store).seasons()

    assert [s.season for s in seasons] == [2023, 2024, 2025]
    assert seasons[0].lightgbm is None  # Elo only
    assert seasons[1].lightgbm.log_loss == pytest.approx(0.356675, abs=1e-6)
    assert seasons[1].elo.log_loss == pytest.approx(0.693147, abs=1e-6)
    assert seasons[1].lightgbm.accuracy == 1.0
    assert seasons[2].elo.accuracy == 0.0
    assert [s.winner for s in seasons] == [None, "lightgbm", "lightgbm"]


def test_overall_metrics_pool_every_game_of_the_backtest(store):
    overall = backtest(store).overall("lightgbm")

    assert overall.n_games == 20
    assert overall.log_loss == pytest.approx((0.356675 + 0.693147) / 2, abs=1e-6)
    assert overall.accuracy == pytest.approx(0.8)  # 10 right, then 6 of 10 at p = 0.5
    # calibration pooled per bin: [0.3, 0.4) 4 games, [0.5, 0.6) 10, [0.7, 0.8) 6
    bins = {(b.lower, b.n_games): b for b in overall.calibration}
    assert set(bins) == {(0.3, 4), (0.5, 10), (0.7, 6)}
    assert bins[0.5, 10].observed == pytest.approx(0.6)
    assert bins[0.7, 6].mean_predicted == pytest.approx(0.7)


def test_a_missing_report_gives_no_overall_metrics(tmp_path):
    assert backtest(Store(tmp_path)).overall("elo") is None


def test_the_backtest_is_the_once_per_season_retraining_with_the_most_games(store):
    save_report(store, _report("lightgbm", LGBM_PARAMS, {2025: WRONG}, digest="1"))  # fewer games
    save_report(
        store,
        _report("lightgbm", LGBM_PARAMS, {2023: WRONG, 2024: WRONG, 2025: WRONG}, "weekly"),
    )

    report = backtest(store).lightgbm

    assert report.report_id == "lightgbm-2024-2025-0"


def test_the_cadence_backtest_lists_each_cadence_against_season_retraining_on_its_games(store):
    save_report(store, _report("lightgbm", LGBM_PARAMS, {2025: COIN}, "monthly"))
    save_report(store, _report("lightgbm", LGBM_PARAMS, {2025: WRONG}, "weekly"))
    save_report(store, _report("lightgbm", {"seed": 1}, {2025: SHARP}, "daily"))  # other config

    result = cadence_backtest(store, backtest(store).lightgbm)

    rows = {r.cadence: r for r in result.rows}
    assert list(rows) == ["season", "monthly", "weekly"]
    assert (rows["season"].first_season, rows["season"].last_season) == (2024, 2025)
    assert rows["weekly"].metrics.n_games == 10
    assert rows["weekly"].metrics.log_loss == pytest.approx(0.916291, abs=1e-6)
    assert rows["weekly"].season_log_loss == pytest.approx(0.693147, abs=1e-6)  # 2025 only
    assert result.choice.cadence == "season"
    assert [c.cadence for c in result.choice.comparisons] == ["monthly", "weekly"]


def _explained(*comparisons, chosen):
    return explain_cadence(CadenceBacktest([], CadenceChoice(chosen, comparisons)))


def test_the_cadence_choice_is_explained_in_portuguese():
    worse = CadenceComparison("monthly", "season", 20706, -0.00052, 0.00026, measurable=False)
    small = CadenceComparison("weekly", "season", 20706, 0.0003, 0.0001, measurable=False)
    noisy = CadenceComparison("daily", "season", 7418, 0.0008, 0.0006, measurable=False)

    lines = _explained(worse, small, noisy, chosen="season")

    text = "\n".join(lines)
    assert "Mensal" in text
    assert "piora o log-loss em 0,00052 por jogo" in text
    assert "20 706 jogos" in text
    assert "abaixo do mínimo de 0,0005" in text  # weekly
    assert "dentro do ruído" in text  # daily: gain < 2 standard errors
    assert "Cadência escolhida: **por época**" in lines[-1]


def test_a_measurable_gain_moves_the_choice_to_the_finer_cadence():
    better = CadenceComparison("weekly", "season", 5000, 0.002, 0.0005, measurable=True)

    lines = _explained(better, chosen="weekly")

    assert "melhora o log-loss em 0,00200 por jogo" in lines[0]
    assert "Cadência escolhida: **semanal**" in lines[-1]


def test_without_a_cadence_backtest_the_default_is_explained():
    (line,) = _explained(chosen="weekly")

    assert "Ainda não há backtest de cadência" in line
    assert "semanal" in line


def _played(pk, day):
    start = datetime(day.year, day.month, day.day, 23, tzinfo=UTC)
    return Game(pk, day.year, "R", day, start, 147, 111, home_win=pk % 2 == 0)


def test_the_active_version_is_the_newest_one_trained_by_then(store):
    games = History([_played(1, date(2025, 5, 1)), _played(2, date(2026, 5, 1))])
    first = datetime(2026, 3, 1, 9, tzinfo=UTC)
    for trained_at in (first, first + timedelta(days=7)):
        save_model(store, train(Elo(k=5), games, FixedClock(trained_at), {"season": 2025}))

    active = active_version(store, first + timedelta(days=3))

    assert active.version == "elo-20260301T090000Z"
    assert active.trained_at == first
    assert active.training_seasons == [2025, 2026]
    assert active.params["k"] == 5
    assert active.metrics == {"season": 2025}
    assert active_version(store, first - timedelta(seconds=1)) is None


def test_the_last_result_day_is_the_latest_game_with_a_result(sample_store):
    assert last_result_day(sample_store) == date(2026, 9, 27)


def test_an_empty_store_has_no_last_result_day(tmp_path):
    assert last_result_day(Store(tmp_path)) is None


APP = Path(__file__).parent.parent / "app" / "streamlit_app.py"


def _page(data_dir, monkeypatch):
    monkeypatch.setenv("MLB_PREDICTOR_DATA_DIR", str(data_dir))
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    app.switch_page("pages/modelo.py").run()
    assert not app.exception
    parts = [*app.markdown, *app.caption, *app.info, *app.warning, *app.success, *app.title,
             *app.subheader, *app.metric]  # fmt: skip
    return "\n".join(str(p.value) for p in parts), app


def test_the_model_page_shows_backtest_comparison_cadence_and_active_version(store, monkeypatch):
    games = History([_played(1, date(2025, 5, 1))])
    save_model(store, train(Elo(), games, FixedClock(datetime(2026, 3, 1, 9, tzinfo=UTC))))
    save_report(store, _report("lightgbm", LGBM_PARAMS, {2025: WRONG}, "weekly"))

    text, app = _page(store.data_dir, monkeypatch)

    assert "elo-20260301T090000Z" in text  # active version
    assert "Treinado a 1 de março de 2026, 09:00 UTC" in text
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Épocas de treino"] == "2025"
    assert "0,5249" in text  # LightGBM log-loss over both seasons
    assert "2 de 2" in text  # seasons won by LightGBM
    assert "piora o log-loss" in text  # weekly vs season
    assert "Cadência escolhida: **por época**" in text
    tables = [t.value for t in app.dataframe]
    assert "Log-loss LightGBM" in tables[0].columns  # per season
    assert list(tables[0]["Época"]) == ["2023", "2024", "2025"]


def test_the_model_page_without_models_or_reports_says_so(tmp_path, monkeypatch):
    text, _ = _page(tmp_path, monkeypatch)

    assert "Ainda não há nenhuma versão treinada" in text
    assert "Ainda não há relatórios de backtest" in text
