"""Smoke tests of the Streamlit app over the sample store (conftest.py)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parent.parent / "app" / "streamlit_app.py"


@pytest.fixture
def app(sample_store, monkeypatch):
    monkeypatch.setenv("MLB_PREDICTOR_DATA_DIR", str(sample_store.data_dir))
    return AppTest.from_file(str(APP), default_timeout=30)


def _text(at):
    parts = [*at.markdown, *at.caption, *at.info, *at.warning, *at.title, *at.subheader]
    return "\n".join(str(p.value) for p in parts)


def test_today_shows_the_days_games_with_predictions_and_yesterdays_results(app):
    app.query_params["data"] = "2026-07-18"
    app.run()

    assert not app.exception
    text = _text(app)
    assert "Pittsburgh Pirates" in text
    assert "Jared Jones" in text  # starter
    assert "57%" in text  # Guardians, final prediction
    assert "Previsão final" in text
    assert "Previsão da manhã" in text
    assert "18:10" in text  # 13:10 ET first pitch, in Lisbon (default time zone)
    assert "Jogo 1" in text  # the doubleheader
    assert "Jogo 2" in text
    assert "Resultados de ontem" in text
    assert "Baixa confiança" in text  # 824766 yesterday
    assert "Acertou" in text
    assert "Falhou" in text


def test_every_game_card_links_to_its_detail(app):
    app.query_params["data"] = "2026-07-18"
    app.run()

    links = [link for link in app.get("page_link") if link.label == "Detalhe do jogo"]
    assert len(links) == 15
    assert "jogo=824414" in str(links[0].proto)


def test_today_flags_a_cancelled_game(app):
    app.query_params["data"] = "2026-09-27"
    app.run()

    assert not app.exception
    assert "Cancelado" in _text(app)


def test_the_time_zone_can_be_changed(app):
    app.query_params["data"] = "2026-07-18"
    app.run()
    app.sidebar.selectbox(key="timezone").set_value("America/New_York").run()

    assert not app.exception
    assert "13:10" in _text(app)


def test_off_season_shows_the_next_opening_day_and_links_to_history_and_model(app):
    app.query_params["data"] = "2026-12-12"
    app.run()

    assert not app.exception
    assert "25 de março de 2027" in _text(app)
    links = {link.label for link in app.get("page_link")}
    assert {"Histórico", "Modelo"} <= links


@pytest.mark.parametrize("page", ["detalhe.py", "historico.py", "modelo.py"])
def test_the_other_pages_render(app, page):
    app.run()
    app.switch_page(f"views/{page}").run()

    assert not app.exception


def _history(app):
    app.run()
    app.switch_page("views/historico.py").run()
    assert not app.exception
    return app


def test_history_shows_predictions_beside_results_and_the_metrics(app):
    _history(app)

    text = _text(app)
    assert "geradas por simulação" in text  # 2026 is labelled simulated
    assert "retreinou o modelo todas as semanas" in text
    assert "Calibração" in text
    assert "Baixa confiança" in text
    assert "Manhã" in text
    assert "Final" in text
    table = app.dataframe[-1].value
    assert len(table) == 3 + 2 + 14  # 07-18: 3 morning + 2 final; 07-17: 14 morning
    assert "Cleveland Guardians" in set(table["Casa"])
    metrics = {m.label: m.value for m in app.metric}
    assert "Acerto" in " ".join(metrics)


def test_history_filters_by_team_and_prediction_kind(app):
    _history(app)
    app.multiselect(key="history_teams").select(114).run()  # Guardians
    app.radio(key="history_kind").set_value("final").run()

    assert not app.exception
    table = app.dataframe[-1].value
    assert list(table["Casa"]) == ["Cleveland Guardians"]  # 824414: the only Guardians final
    assert list(table["Previsão"]) == ["Final"]


def test_history_without_predictions_says_so(app, monkeypatch, tmp_path):
    monkeypatch.setenv("MLB_PREDICTOR_DATA_DIR", str(tmp_path))
    _history(app)

    assert "Ainda não há previsões" in _text(app)
