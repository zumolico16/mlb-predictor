"""Histórico: every past prediction beside its result, and how well the model scored."""

import math

import altair as alt
import pandas as pd
import streamlit as st
from common import (
    DASH,
    MODEL_NAMES,
    MONTHS,
    PREDICTION_LABELS,
    short_date,
    simulation_notice,
    store,
)

from mlb_predictor.app_data import SIMULATED_SEASONS
from mlb_predictor.app_history import (
    PastPrediction,
    by_confidence,
    cumulative,
    evaluate,
    filter_predictions,
    months_of,
    paired,
    past_predictions,
    teams_of,
    versions_of,
)
from mlb_predictor.formatting import decimal, percent
from mlb_predictor.metrics import Metrics
from mlb_predictor.store import Store

KIND_COLORS = {"Manhã": "#257de0", "Final": "#f47230"}  # categorical slots 1 and 2
REFERENCE = "#8c8c8c"
# A coin flip (p = 0.5 every game) scores these: the line to beat.
COIN_FLIP = {"Acerto": 0.5, "Log-loss": 0.6931, "Brier": 0.25}
WARM_UP = 50  # judged games before the cumulative curves start
VIEWS = {"both": "Manhã e final", "morning": "Só manhã", "final": "Só final"}


@st.cache_data(ttl=300, show_spinner=False)
def _load(data_dir: str) -> list[PastPrediction]:
    return past_predictions(Store(data_dir))


def _month(ym: tuple[int, int]) -> str:
    return f"{MONTHS[ym[1] - 1]} de {ym[0]}"


def _filters(rows: list[PastPrediction]) -> tuple[list[PastPrediction], str]:
    teams = teams_of(rows)
    versions = versions_of(rows)
    month_col, team_col, model_col, kind_col = st.columns([3, 3, 3, 2])
    months = month_col.multiselect(
        "Mês", months_of(rows), format_func=_month, placeholder="Todos", key="history_months"
    )
    chosen_teams = team_col.multiselect(
        "Equipa", list(teams), format_func=teams.get, placeholder="Todas", key="history_teams"
    )
    model_kinds = model_col.multiselect(
        "Modelo",
        list(versions),
        placeholder="Todos",
        format_func=lambda kind: MODEL_NAMES.get(kind, kind),
        key="history_model_kinds",
        help="Cada modelo tem várias versões (uma por retreino); escolha versões abaixo.",
    )
    view = kind_col.radio(
        "Previsão",
        list(VIEWS),
        format_func=VIEWS.get,
        key="history_kind",
        help="A final é feita com o lineup confirmado; a da manhã às 10:00 ET.",
    )
    available = [v for k in (model_kinds or versions) for v in versions[k]]
    with st.expander(f"Versões do modelo ({len(available)})"):
        chosen_versions = st.multiselect(
            "Versões",
            available,
            placeholder="Todas",
            key="history_versions",
            label_visibility="collapsed",
        )
    filtered = filter_predictions(
        rows,
        months=months or None,
        teams=chosen_teams or None,
        model_kinds=model_kinds or None,
        versions=chosen_versions or None,
        kinds=None if view == "both" else [view],
    )
    return filtered, view


def _scoreboard(rows: list[PastPrediction], view: str) -> list[PastPrediction]:
    """Headline metrics per prediction kind. Both kinds are compared on the
    games that have both; returns the rows the charts use."""
    compared = paired(rows) if view == "both" else rows
    kinds = ["morning", "final"] if view == "both" else [view]
    scores = {k: evaluate(filter_predictions(compared, kinds=[k])) for k in kinds}
    if view == "both":
        n = scores["morning"].n_games if scores["morning"] else 0
        st.caption(
            f"Manhã contra final nos mesmos **{n}** jogos com as duas previsões e resultado. "
            "As diferenças da final medem o valor do lineup confirmado."
        )
    for kind in kinds:
        m = scores[kind]
        if m is None:
            continue
        base = scores.get("morning") if kind == "final" and view == "both" else None
        st.markdown(f"**{PREDICTION_LABELS[kind]}**")
        cols = st.columns(4)
        cols[0].metric("Jogos avaliados", f"{m.n_games}")
        cols[1].metric(
            "Acerto (favorito ganhou)",
            percent(m.accuracy),
            delta=f"{_signed((m.accuracy - base.accuracy) * 100, 1)} pp" if base else None,
        )
        cols[2].metric(
            "Log-loss",
            decimal(m.log_loss, 4),
            delta_color="inverse",
            delta=_signed(m.log_loss - base.log_loss, 4) if base else None,
        )
        cols[3].metric(
            "Brier",
            decimal(m.brier, 4),
            delta_color="inverse",
            delta=_signed(m.brier - base.brier, 4) if base else None,
        )
    st.caption(
        "Log-loss e Brier: quanto mais baixo, melhor. Atirar uma moeda ao ar dá acerto 50%, "
        "log-loss 0,693 e Brier 0,250."
    )
    return compared


def _signed(x: float, places: int) -> str:
    return ("+" if x >= 0 else "") + decimal(x, places)


def _kinds_in(rows: list[PastPrediction]) -> list[str]:
    return [k for k in PREDICTION_LABELS if any(r.kind == k for r in rows)]


def _color(kinds: list[str]) -> alt.Color:
    labels = [PREDICTION_LABELS[k] for k in kinds]
    return alt.Color(
        "Previsão:N",
        scale=alt.Scale(domain=labels, range=[KIND_COLORS[x] for x in labels]),
        legend=alt.Legend(orient="top", title=None) if len(labels) > 1 else None,
    )


def _over_time(rows: list[PastPrediction]) -> None:
    st.subheader("Ao longo do tempo")
    st.caption(
        "Métricas acumuladas desde a primeira previsão do filtro, dia a dia (a partir de "
        f"{WARM_UP} jogos avaliados: antes disso são só ruído)."
    )
    kinds = _kinds_in(rows)
    points = {k: cumulative(filter_predictions(rows, kinds=[k])) for k in kinds}
    records = [
        {
            "Dia": pt.day,
            "Previsão": PREDICTION_LABELS[k],
            "Jogos": pt.n_games,
            "Acerto": pt.accuracy,
            "Log-loss": pt.log_loss,
            "Brier": pt.brier,
        }
        for k in kinds
        for pt in points[k]
        if pt.n_games >= min(WARM_UP, points[k][-1].n_games)
    ]
    if not records:
        st.caption("Sem jogos avaliados.")
        return
    frame = pd.DataFrame(records)
    for col, measure in zip(st.columns(3), ("Acerto", "Log-loss", "Brier"), strict=True):
        fmt = ".1%" if measure == "Acerto" else ".4f"
        base = alt.Chart(frame).encode(
            x=alt.X("Dia:T", title=None, axis=alt.Axis(format="%b", grid=False)),
            y=alt.Y(
                f"{measure}:Q",
                title=measure,
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format=fmt, tickCount=5),
            ),
            color=_color(kinds),
        )
        hover = alt.selection_point(
            fields=["Dia"], nearest=True, on="pointerover", empty=False, clear="pointerout"
        )
        tooltip = [
            alt.Tooltip("Dia:T", format="%d/%m/%Y"),
            "Previsão:N",
            alt.Tooltip(f"{measure}:Q", format=fmt),
            alt.Tooltip("Jogos:Q", title="Jogos avaliados"),
        ]
        coin = (
            alt.Chart(pd.DataFrame({"y": [COIN_FLIP[measure]]}))
            .mark_rule(color=REFERENCE, strokeDash=[4, 4], strokeWidth=1)
            .encode(y="y:Q")
        )
        chart = alt.layer(
            coin,
            base.mark_line(strokeWidth=2),
            base.mark_point(size=80, filled=True, opacity=0)
            .encode(tooltip=tooltip)
            .add_params(hover),
            base.mark_point(size=64, filled=True, stroke="white", strokeWidth=2).transform_filter(
                hover
            ),
            alt.Chart(frame)
            .mark_rule(color=REFERENCE, strokeWidth=1)
            .encode(x="Dia:T")
            .transform_filter(hover),
        ).properties(height=240)
        col.altair_chart(chart, width="stretch")
    st.caption("Linha tracejada: o que daria atirar uma moeda ao ar.")


def _calibration(rows: list[PastPrediction]) -> None:
    st.subheader("Calibração")
    st.caption(
        "Agrupa as previsões por probabilidade de vitória da equipa da casa (intervalos de 10%) "
        "e compara com a percentagem de vezes que a casa ganhou mesmo. Um modelo bem calibrado "
        "fica sobre a diagonal: quando diz 60%, a equipa ganha cerca de 60% das vezes."
    )
    kinds = _kinds_in(rows)
    records = []
    for k in kinds:
        m = evaluate(filter_predictions(rows, kinds=[k]))
        for b in m.calibration if m else []:
            records.append(
                {
                    "Previsão": PREDICTION_LABELS[k],
                    "Intervalo": f"{b.lower:.0%}{DASH}{b.upper:.0%}",
                    "Prevista": b.mean_predicted,
                    "Observada": b.observed,
                    "Jogos": b.n_games,
                }
            )
    if not records:
        st.caption("Sem jogos avaliados.")
        return
    frame = pd.DataFrame(records)
    # Zoom on the bins in use (MLB predictions rarely leave 30%-80%).
    low = math.floor(min(frame["Prevista"].min(), frame["Observada"].min()) * 10) / 10
    high = math.ceil(max(frame["Prevista"].max(), frame["Observada"].max()) * 10) / 10
    axis = {
        "format": ".0%",
        "values": [i / 10 for i in range(round(low * 10), round(high * 10) + 1)],
    }
    domain = alt.Scale(domain=[low, high], zero=False, nice=False)
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [low, high], "y": [low, high]}))
        .mark_line(color=REFERENCE, strokeDash=[4, 4], strokeWidth=1)
        .encode(x=alt.X("x:Q", scale=domain), y=alt.Y("y:Q", scale=domain))
    )
    base = alt.Chart(frame).encode(
        x=alt.X(
            "Prevista:Q", title="Probabilidade prevista (casa)", scale=domain, axis=alt.Axis(**axis)
        ),
        y=alt.Y(
            "Observada:Q", title="Vitórias da casa observadas", scale=domain, axis=alt.Axis(**axis)
        ),
        color=_color(kinds),
    )
    points = base.mark_point(filled=True, opacity=1, stroke="white", strokeWidth=2).encode(
        size=alt.Size("Jogos:Q", legend=None, scale=alt.Scale(range=[64, 400])),
        tooltip=[
            "Previsão:N",
            "Intervalo:N",
            alt.Tooltip("Prevista:Q", format=".1%"),
            alt.Tooltip("Observada:Q", format=".1%"),
            "Jogos:Q",
        ],
    )
    chart, table = st.columns([1, 1])
    chart.altair_chart(
        alt.layer(diagonal, base.mark_line(strokeWidth=2), points).properties(height=380),
        width="stretch",
    )
    chart.caption("O tamanho de cada ponto é o número de jogos no intervalo.")
    table.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Prevista": st.column_config.NumberColumn(format="percent"),
            "Observada": st.column_config.NumberColumn(format="percent"),
        },
    )


def _low_confidence(rows: list[PastPrediction]) -> None:
    st.subheader("Baixa confiança")
    st.caption(
        "Previsões marcadas com baixa confiança (lançador titular por anunciar), avaliadas à "
        "parte das restantes, para ver se a marca se justifica."
    )
    records = []
    for k in _kinds_in(rows):
        groups = by_confidence(filter_predictions(rows, kinds=[k]))
        for group, label in (("low", "Baixa confiança"), ("normal", "Restantes")):
            m: Metrics | None = groups.get(group)
            if m:
                records.append(
                    {
                        "Previsão": PREDICTION_LABELS[k],
                        "Grupo": label,
                        "Jogos": m.n_games,
                        "Acerto": m.accuracy,
                        "Log-loss": m.log_loss,
                        "Brier": m.brier,
                    }
                )
    low = [r for r in records if r["Grupo"] == "Baixa confiança"]
    if not low:
        st.caption("Nenhuma previsão de baixa confiança com resultado neste filtro.")
        return
    st.dataframe(
        pd.DataFrame(records),
        hide_index=True,
        width="stretch",
        column_config={
            "Acerto": st.column_config.NumberColumn(format="percent"),
            "Log-loss": st.column_config.NumberColumn(format="%.4f"),
            "Brier": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    if max(r["Jogos"] for r in low) < 30:
        st.caption(
            f":orange[Só {max(r['Jogos'] for r in low)} jogos de baixa confiança: "
            "amostra pequena demais para conclusões.]"
        )


def _verdict(r: PastPrediction) -> str:
    if r.hit is None:
        return r.detailed_state or "Por jogar"
    return "Acertou" if r.hit else "Falhou"


def _table(rows: list[PastPrediction]) -> None:
    st.subheader("Previsões e resultados")
    st.caption(f"{len(rows)} previsões, da mais recente para a mais antiga.")
    frame = pd.DataFrame(
        [
            {
                "Data": r.official_date,
                "Visitante": r.away_team,
                "Casa": r.home_team,
                "Previsão": PREDICTION_LABELS[r.kind],
                "P(casa)": r.p_home,
                "Favorito": r.home_team if r.favourite == "home" else r.away_team,
                "Resultado": "—"
                if r.away_score is None
                else f"{r.away_score} {DASH} {r.home_score}",
                "": _verdict(r),
                "Baixa confiança": r.low_confidence,
                "Versão": r.model_version,
            }
            for r in sorted(rows, key=lambda r: (r.official_date, r.game_pk), reverse=True)
        ]
    )
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Data": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "P(casa)": st.column_config.NumberColumn(
                format="percent", help="Probabilidade de vitória da equipa da casa"
            ),
        },
    )


st.title("Histórico")
all_rows = _load(str(store().data_dir))
if not all_rows:
    st.info("Ainda não há previsões guardadas.")
    st.page_link("views/hoje.py", label="Voltar a Hoje")
    st.stop()

seasons = sorted({r.official_date.year for r in all_rows})
simulated = [s for s in seasons if s in SIMULATED_SEASONS]
if simulated:
    first, last = all_rows[0].official_date, all_rows[-1].official_date
    notices = " ".join(simulation_notice(season) for season in simulated)
    st.info(f"{notices} Previsões guardadas de {short_date(first)} a {short_date(last)}.")

rows, view = _filters(all_rows)
if not rows:
    st.warning("Nenhuma previsão corresponde a estes filtros.")
    st.stop()
compared = _scoreboard(rows, view)
_over_time(compared)
_calibration(compared)
_low_confidence(rows)
_table(rows)
