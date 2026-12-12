"""Modelo: walk-forward backtest, LightGBM vs Elo, calibration, retrain cadence, active version."""

from datetime import date

import altair as alt
import pandas as pd
import streamlit as st
from common import DASH, MODEL_NAMES, as_of, clock, game_day, short_date, store

from mlb_predictor.app_model import (
    CADENCE_NAMES,
    backtest,
    cadence_backtest,
    explain_cadence,
    last_result_day,
)
from mlb_predictor.clock import today_et
from mlb_predictor.formatting import decimal, integer, percent
from mlb_predictor.metrics import Metrics
from mlb_predictor.registry import active_model
from mlb_predictor.store import Store

# Categorical slots 1 and 2 of the reference palette, stepped per theme.
COLORS = {
    "light": {"LightGBM": "#257de0", "Elo": "#f47230", "reference": "#666666"},
    "dark": {"LightGBM": "#338ced", "Elo": "#e76624", "reference": "#9c9c9c"},
}


def _colors() -> dict[str, str]:
    return COLORS["dark" if st.context.theme.type == "dark" else "light"]


def _series_scale() -> alt.Scale:
    colors = _colors()
    return alt.Scale(domain=["LightGBM", "Elo"], range=[colors["LightGBM"], colors["Elo"]])


def _seasons_range(seasons: list[int]) -> str:
    if not seasons:  # a version trained before any result was known
        return DASH
    return f"{min(seasons)}{DASH}{max(seasons)}" if len(seasons) > 1 else str(seasons[0])


def _active(data: Store, day: date) -> None:
    st.subheader("Versão ativa")
    version = active_model(data, as_of(day))
    if day < today_et(clock()):
        st.caption(f"A versão que estava ativa no fim de {short_date(day)} (`?data=`).")
    if version is None:
        st.warning("Ainda não há nenhuma versão treinada do modelo.")
        return
    st.markdown(f"Versão `{version.version}`")
    cols = st.columns(3)
    cols[0].metric("Modelo", MODEL_NAMES.get(version.kind, version.kind))
    cols[1].metric("Último treino", f"{version.trained_at:%d/%m/%Y}")
    cols[2].metric("Épocas de treino", _seasons_range(version.training_seasons))
    last = last_result_day(data)
    trained = short_date(version.trained_at.date())
    notes = [f"Treinado a {trained}, {version.trained_at:%H:%M} UTC."]
    if last is not None:
        notes.append(f"Último resultado guardado: {short_date(last)}.")
    st.caption(" ".join(notes))
    if last is not None and version.trained_at.date() <= last:
        st.warning("Há resultados guardados posteriores ao último treino.")
    else:
        st.success("A versão ativa já inclui todos os resultados guardados.")
    with st.expander("Metadados da versão"):
        st.markdown("**Parâmetros**")
        st.json(version.params)
        if version.metrics:
            st.markdown("**Métricas registadas no treino** (walk-forward da última época)")
            st.json(version.metrics)


def _comparison(result) -> None:
    st.subheader("Backtest walk-forward por época")
    st.markdown(
        "Para cada época, o modelo é treinado só com as épocas anteriores e prevê os jogos "
        "dessa época com a informação disponível às 10:00 ET do dia de jogo. Postseason "
        "incluída. Todas as épocas, incluindo 2026, usam resultados reais; as previsões "
        "ao vivo de 2026 (simuladas) estão no Histórico."
    )
    lgbm, elo = result.overall("lightgbm"), result.overall("elo")
    if lgbm is None and elo is None:
        st.info("Ainda não há relatórios de backtest guardados.")
        return
    seasons = result.seasons()
    both = [s for s in seasons if s.winner is not None]
    cols = st.columns(4)
    if lgbm:
        cols[0].metric("Log-loss LightGBM", decimal(lgbm.log_loss, 4))
    if elo:
        cols[1].metric("Log-loss Elo (baseline)", decimal(elo.log_loss, 4))
    if lgbm and elo:
        gain = elo.log_loss - lgbm.log_loss
        cols[2].metric(
            "Ganho do LightGBM",
            decimal(gain, 4),
            help="Log-loss da Elo menos o do LightGBM: positivo = LightGBM melhor.",
        )
        won = sum(s.winner == "lightgbm" for s in both)
        cols[3].metric("Épocas ganhas pelo LightGBM", f"{won} de {len(both)}")
        st.markdown(_verdict(lgbm, elo))
    st.caption(
        "Log-loss: quanto menor, melhor (0,6931 = atirar uma moeda ao ar). "
        f"{integer((lgbm or elo).n_games)} jogos."
    )
    _log_loss_chart(seasons)
    st.dataframe(
        _season_table(seasons), hide_index=True, width="stretch", height=_fit(len(seasons))
    )


def _fit(rows: int) -> int:
    """A dataframe height that shows every row without scrolling."""
    return 35 * (rows + 1) + 3


def _verdict(lgbm: Metrics, elo: Metrics) -> str:
    gain = elo.log_loss - lgbm.log_loss
    if gain <= 0:
        return "**A complexidade não compensa:** a Elo prevê tão bem ou melhor que o LightGBM."
    return (
        f"**O LightGBM bate a Elo, por pouco:** menos {decimal(gain, 4)} de log-loss por jogo "
        f"e acerto de {percent(lgbm.accuracy)} contra {percent(elo.accuracy)}. As features "
        "além da Elo (lançadores, bullpen, ataque) acrescentam pouco."
    )


def _log_loss_chart(seasons) -> None:
    rows = [
        {
            "Época": str(s.season),
            "Modelo": MODEL_NAMES[kind],
            "Log-loss": m.log_loss,
            "Jogos": m.n_games,
        }
        for s in seasons
        for kind, m in (("lightgbm", s.lightgbm), ("elo", s.elo))
        if m is not None
    ]
    data = pd.DataFrame(rows)
    hover = alt.selection_point(fields=["Época"], on="pointerover", nearest=True, empty=False)
    base = alt.Chart(data).encode(
        x=alt.X("Época:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(
            "Log-loss:Q",
            scale=alt.Scale(zero=False),
            axis=alt.Axis(labelExpr="replace(format(datum.value, '.3f'), '.', ',')"),
        ),
        color=alt.Color(
            "Modelo:N", scale=_series_scale(), legend=alt.Legend(orient="top", title=None)
        ),
    )
    lines = base.mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round")
    points = base.mark_point(filled=True, size=64, opacity=1).encode(
        tooltip=[
            "Época",
            "Modelo",
            alt.Tooltip("Log-loss:Q", format=".4f"),
            alt.Tooltip("Jogos:Q", format=","),
        ]
    )
    rule = (
        alt.Chart(data)
        .mark_rule(color=_colors()["reference"], strokeWidth=1)
        .encode(x="Época:O", opacity=alt.condition(hover, alt.value(0.5), alt.value(0)))
        .add_params(hover)
    )
    st.markdown("**Log-loss por época** (menor é melhor)")
    st.altair_chart((rule + lines + points).properties(height=300), width="stretch")


def _season_table(seasons) -> pd.DataFrame:
    def cell(m: Metrics | None, field: str, places: int = 4) -> str:
        if m is None:
            return "—"
        value = getattr(m, field)
        return percent(value) if field == "accuracy" else decimal(value, places)

    return pd.DataFrame(
        [
            {
                "Época": str(s.season),
                "Jogos": integer((s.lightgbm or s.elo).n_games),
                "Log-loss LightGBM": cell(s.lightgbm, "log_loss"),
                "Log-loss Elo": cell(s.elo, "log_loss"),
                "Melhor": MODEL_NAMES.get(s.winner, "—"),
                "Acerto LightGBM": cell(s.lightgbm, "accuracy"),
                "Acerto Elo": cell(s.elo, "accuracy"),
                "Brier LightGBM": cell(s.lightgbm, "brier"),
                "Brier Elo": cell(s.elo, "brier"),
            }
            for s in seasons
        ]
    )


def _calibration(result) -> None:
    st.subheader("Calibração")
    st.markdown(
        "Os jogos do backtest agrupados pela probabilidade prevista (de 10 em 10 pontos "
        "percentuais): num modelo bem calibrado, a equipa da casa ganha tantas vezes quanto "
        "a probabilidade diz, e os pontos ficam sobre a diagonal."
    )
    rows = []
    errors = []
    for kind in ("lightgbm", "elo"):
        metrics = result.overall(kind)
        if metrics is None:
            continue
        error = sum(b.n_games * abs(b.mean_predicted - b.observed) for b in metrics.calibration)
        errors.append(f"{MODEL_NAMES[kind]} {decimal(error / metrics.n_games, 4)}")
        rows += [
            {
                "Modelo": MODEL_NAMES[kind],
                "Prevista": b.mean_predicted,
                "Observada": b.observed,
                "Jogos": b.n_games,
                "Intervalo": f"{b.lower:.0%}{DASH}{b.upper:.0%}",
            }
            for b in metrics.calibration
        ]
    if not rows:
        return
    data = pd.DataFrame(rows)
    axis = alt.Axis(format=".0%", tickCount=8)
    domain = [
        min(data["Prevista"].min(), data["Observada"].min()) - 0.02,
        max(data["Prevista"].max(), data["Observada"].max()) + 0.02,
    ]
    scale = alt.Scale(domain=domain)
    diagonal = (
        alt.Chart(pd.DataFrame({"x": domain, "y": domain}))
        .mark_line(color=_colors()["reference"], strokeWidth=1.5, strokeDash=[6, 4])
        .encode(x=alt.X("x:Q", scale=scale), y=alt.Y("y:Q", scale=scale))
    )
    base = alt.Chart(data).encode(
        x=alt.X("Prevista:Q", title="Probabilidade prevista (casa)", scale=scale, axis=axis),
        y=alt.Y("Observada:Q", title="Vitórias da casa observadas", scale=scale, axis=axis),
        color=alt.Color(
            "Modelo:N", scale=_series_scale(), legend=alt.Legend(orient="top", title=None)
        ),
    )
    points = base.mark_point(filled=True, opacity=1, stroke=None).encode(
        size=alt.Size("Jogos:Q", scale=alt.Scale(range=[40, 400]), legend=None),
        tooltip=[
            "Modelo",
            "Intervalo",
            alt.Tooltip("Prevista:Q", format=".1%"),
            alt.Tooltip("Observada:Q", format=".1%"),
            alt.Tooltip("Jogos:Q", format=","),
        ],
    )
    st.altair_chart((diagonal + points).properties(height=380), width="stretch")
    st.caption(
        "Tamanho do ponto = número de jogos (os extremos têm poucos jogos e são ruidosos). "
        "Diagonal tracejada = calibração perfeita. "
        f"Erro de calibração médio (ECE): {', '.join(errors)}."
    )
    with st.expander("Tabela de calibração"):
        table = data.assign(
            Prevista=data["Prevista"].map(percent),
            Observada=data["Observada"].map(percent),
            Jogos=data["Jogos"].map(integer),
        )[["Modelo", "Intervalo", "Prevista", "Observada", "Jogos"]]
        st.dataframe(table, hide_index=True, width="stretch", height=_fit(len(table)))


def _cadence(data: Store, result) -> None:
    st.subheader("Cadência de retreino")
    st.markdown(
        "Com que frequência vale a pena retreinar o LightGBM durante a época? O mesmo "
        "backtest walk-forward foi repetido com retreino diário, semanal, mensal e por "
        "época, e as cadências comparadas nos mesmos jogos."
    )
    if result.lightgbm is None:
        st.info("Sem backtest do LightGBM, não há backtest de cadência.")
        return
    cadences = cadence_backtest(data, result.lightgbm)
    if cadences.rows:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Cadência": CADENCE_NAMES[r.cadence].capitalize(),
                        "Épocas": f"{r.first_season}{DASH}{r.last_season}",
                        "Jogos": integer(r.metrics.n_games),
                        "Log-loss": decimal(r.metrics.log_loss, 4),
                        "Log-loss por época, mesmos jogos": (
                            "—" if r.season_log_loss is None else decimal(r.season_log_loss, 4)
                        ),
                        "Brier": decimal(r.metrics.brier, 4),
                        "Acerto": percent(r.metrics.accuracy),
                    }
                    for r in cadences.rows
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    lines = explain_cadence(cadences)
    for line in lines[:-1]:
        st.markdown(f"- {line}")
    st.success(lines[-1])
    if cadences.choice.cadence == "season" and cadences.choice.comparisons:
        st.caption(
            "Porque é que retreinar mais vezes não ajuda? Uma explicação provável: cada "
            "retreino reserva os 15% de jogos mais recentes (já da época corrente) para "
            "decidir quando parar o treino e para calibrar as probabilidades; a meio da época "
            "essa amostra é mais ruidosa do que uma época inteira. As features já usam os "
            "resultados mais recentes, por isso o modelo não fica desatualizado entre treinos."
        )


st.title("Modelo")
data = store()
result = backtest(data)
_active(data, game_day())
_comparison(result)
_calibration(result)
_cadence(data, result)
