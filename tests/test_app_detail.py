"""The game detail page's queries (app_detail) over a small store of real
recorded games: 2026-07-17 with boxscores, 2026-07-18 without, plus hand-made
predictions and earlier starts of the Cubs' starter."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mlb_predictor.app_detail import (
    bullpen_report,
    feature_label,
    feature_sheet,
    game_detail,
    pitcher_stats,
)
from mlb_predictor.clock import ET
from mlb_predictor.feature_catalog import FEATURE_NAMES
from mlb_predictor.features import FeatureRequest, compute_features
from mlb_predictor.ingest import ingest_game_stats, ingest_range
from mlb_predictor.source import StatsApiSource
from mlb_predictor.store import FEATURES, PREDICTIONS, Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"
TWINS_CUBS = 824657  # 2026-07-18, Twins 2 @ Cubs 6, Wrigley Field
MORNING = datetime(2026, 7, 18, 10, tzinfo=ET)
COLIN_REA = 607067  # Cubs, started 824655 (Twins @ Cubs) on 2026-07-17
CUBS = 112
VERSION = "lightgbm-20260713T090000Z"
SHAP_MORNING = [
    {"feature": "elo_home_prob", "value": 0.12},
    {"feature": "diff_sp_season_fip", "value": -0.03},
    {"feature": "away_off_season_woba", "value": -0.01},
]
SHAP_FINAL = [
    {"feature": "elo_home_prob", "value": 0.11},
    {"feature": "diff_lineup_woba", "value": 0.02},
]


def _prediction(kind, hour, p_home, top_shap):
    return {
        "game_pk": TWINS_CUBS,
        "kind": kind,
        "season": 2026,
        "official_date": date(2026, 7, 18),
        "made_at": datetime(2026, 7, 18, hour, tzinfo=ET),
        "model_version": VERSION,
        "p_home": p_home,
        "p_away": 1 - p_home,
        "away_pitcher_id": None,
        "home_pitcher_id": None,
        "low_confidence": False,
        "top_shap": top_shap,
    }


@pytest.fixture(scope="module")
def detail_store(tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("detail") / "data")
    source = StatsApiSource.replay(FIXTURES)
    for day in (date(2026, 7, 17), date(2026, 7, 18)):
        ingest_range(day, day, source, store)
    ingest_game_stats(date(2026, 7, 17), date(2026, 7, 17), source, store)
    store.upsert(
        PREDICTIONS,
        [
            _prediction("morning", 10, 0.60, SHAP_MORNING),
            _prediction("final", 16, 0.62, SHAP_FINAL),
        ],
    )
    # The vector at the prediction's reference time, and a later one (after the game).
    vectors = compute_features(
        store,
        [
            FeatureRequest(TWINS_CUBS, MORNING, with_lineups=True),
            FeatureRequest(TWINS_CUBS, datetime(2026, 7, 20, 10, tzinfo=ET), with_lineups=True),
        ],
    )
    store.upsert(FEATURES, vectors.to_pylist())
    return store


def test_a_game_comes_with_its_teams_venue_result_and_both_predictions(detail_store):
    game = game_detail(detail_store, TWINS_CUBS)

    assert (game.away.name, game.home.name) == ("Minnesota Twins", "Chicago Cubs")
    assert game.venue == "Wrigley Field"
    assert (game.away.score, game.home.score, game.home_win) == (2, 6, True)
    assert game.start_time.tzinfo is not None
    morning, final = game.predictions
    assert (morning.kind, final.kind) == ("morning", "final")
    assert morning.p_home == pytest.approx(0.60)
    assert final.p_home == pytest.approx(0.62)
    assert final.made_at == datetime(2026, 7, 18, 20, tzinfo=UTC)
    assert final.model_version == VERSION
    assert morning.top_shap[1] == ("diff_sp_season_fip", pytest.approx(-0.03))


def test_an_unknown_game_has_no_detail(detail_store):
    assert game_detail(detail_store, 1) is None


def test_the_features_are_the_stored_vector_at_the_predictions_reference_time(detail_store):
    sheet = feature_sheet(detail_store, TWINS_CUBS)

    assert sheet.as_of == MORNING
    assert sheet.game["park_factor"] == pytest.approx(1.0)  # no prior seasons stored
    assert set(sheet.home) == set(sheet.away)
    assert "sp_season_fip" in sheet.home
    # Only the 07-17 games are known at 10:00 on 07-18 (the later vector counts two).
    assert (sheet.away["form_season_games"], sheet.home["form_season_games"]) == (1, 1)


def test_a_game_without_stored_features_has_no_sheet(detail_store):
    assert feature_sheet(detail_store, 824414) is None


def test_a_pitchers_recent_outings_are_those_before_the_game(detail_store):
    game = game_detail(detail_store, TWINS_CUBS)

    stats = pitcher_stats(detail_store, COLIN_REA, before=game.start_time, season=2026)

    (outing,) = stats.outings
    assert outing.official_date == date(2026, 7, 17)
    assert (outing.opponent, outing.at_home, outing.is_starter) == ("Minnesota Twins", True, True)
    assert (outing.outs, outing.hits, outing.earned_runs) == (18, 5, 3)
    assert (outing.walks, outing.strikeouts, outing.pitches) == (1, 6, 91)
    assert (stats.season.games, stats.season.starts, stats.season.outs) == (1, 1, 18)
    assert stats.season.era == pytest.approx(4.5)  # 3 ER in 6 IP
    assert stats.season.whip == pytest.approx(1.0)  # 5 H + 1 BB in 6 IP


def test_an_outing_in_progress_or_later_is_not_recent(detail_store):
    before = datetime(2026, 7, 18, 0, 5, tzinfo=UTC)  # 824655's first pitch

    stats = pitcher_stats(detail_store, COLIN_REA, before=before, season=2026)

    assert stats.outings == ()
    assert (stats.season.games, stats.season.era) == (0, None)


def test_the_bullpen_report_covers_each_of_the_last_days_and_its_busiest_relievers(detail_store):
    report = bullpen_report(detail_store, CUBS, date(2026, 7, 18), days=3)

    assert [d.official_date for d in report.days] == [
        date(2026, 7, 15), date(2026, 7, 16), date(2026, 7, 17)
    ]  # fmt: skip
    assert [(d.games, d.relievers, d.pitches) for d in report.days] == [
        (0, 0, 0), (0, 0, 0), (1, 4, 51)
    ]  # fmt: skip
    assert [(r.name, r.pitches) for r in report.relievers] == [
        ("Drew Pomeranz", 21), ("Ryan Rolison", 15), ("Gavin Hollowell", 8), ("Tyler Ferguson", 7)
    ]  # fmt: skip
    assert report.relievers[0].last_day == date(2026, 7, 17)


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("park_factor", "Park factor do estádio"),
        ("home_sp_season_fip", "FIP do lançador (época) · casa"),
        ("away_off_season_woba", "wOBA do ataque (época) · fora"),
        ("diff_lineup_woba", "wOBA do lineup · casa \u2212 fora"),
        ("mystery_column", "mystery_column"),
    ],
)
def test_features_have_portuguese_labels(name, label):
    assert feature_label(name) == label


def test_every_catalog_feature_has_a_label():
    unlabelled = [n for n in FEATURE_NAMES if feature_label(n) == n]
    assert unlabelled == []


# The page itself (AppTest smoke tests over the same store).

APP = Path(__file__).parent.parent / "app" / "streamlit_app.py"


@pytest.fixture
def app(detail_store, monkeypatch):
    monkeypatch.setenv("MLB_PREDICTOR_DATA_DIR", str(detail_store.data_dir))
    return AppTest.from_file(str(APP), default_timeout=30)


def _text(at):
    parts = [*at.markdown, *at.caption, *at.info, *at.warning, *at.title, *at.subheader]
    tables = [str(t.value) for t in at.table] + [str(t.value) for t in at.dataframe]
    return "\n".join([*(str(p.value) for p in parts), *tables])


def test_the_detail_page_shows_a_game_chosen_by_link(app):
    app.query_params["jogo"] = str(TWINS_CUBS)
    app.run()
    app.switch_page("views/detalhe.py").run()

    assert not app.exception
    text = _text(app)
    assert "Minnesota Twins" in text
    assert "Chicago Cubs" in text
    assert "Wrigley Field" in text
    assert "60%" in text  # morning
    assert "62%" in text  # final
    assert VERSION in text
    assert "FIP do lançador (época)" in text  # features side by side
    assert "Drew Pomeranz" in text  # Cubs bullpen, 07-17
    assert "Park factor" in text


def test_without_a_game_the_page_offers_the_days_games(app):
    app.query_params["data"] = "2026-07-18"
    app.run()
    app.switch_page("views/detalhe.py").run()

    assert not app.exception
    picker = app.selectbox(key="jogo")
    assert len(picker.options) == 15
    picker.select_index(1).run()  # 824657 starts second
    assert not app.exception
    assert "Wrigley Field" in _text(app)
