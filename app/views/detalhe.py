"""Detalhe do jogo: why the model predicted what it did for one game."""

import altair as alt
import pandas as pd
import streamlit as st
from common import game_day, long_date, store

from mlb_predictor.app_data import SIMULATED_SEASONS, games_on
from mlb_predictor.app_detail import (
    TEAM_LABELS,
    GameDetail,
    PredictionView,
    bullpen_report,
    feature_label,
    feature_sheet,
    game_detail,
    pitcher_stats,
)
from mlb_predictor.clock import ET

DASH = "\u2013"
KINDS = {"morning": "Manhã", "final": "Final (lineup confirmado)"}
ROUNDS = {"F": "Wild Card", "D": "Division Series", "L": "Championship Series",
          "W": "World Series"}  # fmt: skip
BULLPEN_DAYS = 3
# Diverging pair (dataviz reference palette): toward the home team / the away team.
HOME_COLOR, AWAY_COLOR = "#257de0", "#ec4647"

# The team features shown side by side, with how each is written.
MAIN_FEATURES = [
    ("elo", "{:.0f}"),
    ("form_season_win_pct", "{:.1%}"),
    ("form_last10_win_pct", "{:.0%}"),
    ("form_last10_run_diff", "{:+.2f}"),
    ("sp_season_ip", "ip"),
    ("sp_season_fip", "{:.2f}"),
    ("sp_season_ra9", "{:.2f}"),
    ("sp_season_k_bb_pct", "{:.1%}"),
    ("sp_last5_ra9", "{:.2f}"),
    ("sp_rest_days", "{:.0f}"),
    ("off_season_rpg", "{:.2f}"),
    ("off_season_woba", "{:.3f}"),
    ("off_last10_woba", "{:.3f}"),
    ("lineup_woba", "{:.3f}"),
    ("def_season_rapg", "{:.2f}"),
    ("bp_season_fip", "{:.2f}"),
    ("bp_pitches_3d", "{:.0f}"),
    ("rest_days", "{:.0f}"),
]


def _ip(outs: int) -> str:
    return f"{outs // 3}.{outs % 3}"


def _format(template: str, value: float | None) -> str:
    if value is None:
        return "—"
    return _ip(round(value * 3)) if template == "ip" else template.format(value)


def _select_game() -> GameDetail | None:
    """The game in `?jogo=<game_pk>` (from Hoje), else one picked by day."""
    data = store()
    chosen = None
    raw = st.query_params.get("jogo")
    if raw:
        chosen = game_detail(data, int(raw)) if raw.isdigit() else None
        if chosen is None:
            st.warning(f"Jogo desconhecido: {raw!r}.")
    day = st.sidebar.date_input(
        "Dia (hora de Nova Iorque)",
        value=chosen.official_date if chosen else game_day(),
        format="DD/MM/YYYY",
        key="dia",
    )
    cards = {c.game_pk: c for c in games_on(data, day)}
    if not cards:
        st.info(f"Não há jogos a {long_date(day)}. Escolha outro dia na barra lateral.")
        return None
    pks = list(cards)
    pk = st.sidebar.selectbox(
        "Jogo",
        pks,
        index=pks.index(chosen.game_pk) if chosen and chosen.game_pk in cards else 0,
        format_func=lambda k: (
            f"{cards[k].start_time.astimezone(ET):%H:%M} · {cards[k].away.name} @ "
            f"{cards[k].home.name}"
        ),
        key="jogo",
    )
    st.query_params["jogo"] = str(pk)
    st.query_params["data"] = str(day)
    return chosen if chosen and chosen.game_pk == pk else game_detail(data, pk)


def _header(game: GameDetail) -> None:
    st.subheader(f"{game.away.name} @ {game.home.name}")
    tags = [long_date(game.official_date).capitalize(),
            f"{game.start_time.astimezone(ET):%H:%M} (Nova Iorque)", game.venue]  # fmt: skip
    if game.double_header in ("S", "Y"):
        tags.append(f"Jogo {game.game_number} (doubleheader)")
    if game.game_type in ROUNDS:
        tags.append(f"Postseason: {ROUNDS[game.game_type]}")
    st.caption(" · ".join(tags))
    if game.home_win is not None:
        winner = game.home if game.home_win else game.away
        st.markdown(
            f"Resultado final: **{game.away.score} {DASH} {game.home.score}** "
            f"(ganharam os {winner.name})"
        )
    elif game.status_code in ("D", "C"):
        st.markdown(f":red[**{'Adiado' if game.status_code == 'D' else 'Cancelado'}**]")
    else:
        st.caption(game.detailed_state)
    if game.official_date.year in SIMULATED_SEASONS:
        st.info(
            f"As previsões de {game.official_date.year} foram geradas por simulação: o "
            "pipeline foi corrido dia a dia, só com o que se sabia em cada momento."
        )


def _predictions(game: GameDetail) -> None:
    shown = game.shown
    if shown is None:
        st.info("Este jogo não tem previsão.")
        return
    away, home = st.columns(2)
    away.metric(f"{game.away.name} (fora)", f"{shown.p_away:.0%}")
    home.metric(f"{game.home.name} (casa)", f"{shown.p_home:.0%}")
    st.caption(f"Previsão mostrada: {KINDS[shown.kind].lower()}.")
    if shown.low_confidence:
        st.warning("Baixa confiança: um lançador titular estava por anunciar.")

    st.subheader("Manhã contra final")
    rows = [
        f"| {KINDS[p.kind]} | {p.made_at.astimezone(ET):%d/%m %H:%M} | {p.p_away:.0%} | "
        f"{p.p_home:.0%} | `{p.model_version}` |"
        for p in game.predictions
    ]
    st.markdown(
        "\n".join(
            [
                f"| Previsão | Feita (Nova Iorque) | {game.away.name} | {game.home.name} | "
                "Versão do modelo |",
                "|---|---|---|---|---|",
                *rows,
            ]
        )
    )
    if len(game.predictions) == 2:
        morning, final = game.predictions
        change = (final.p_home - morning.p_home) * 100
        st.caption(
            f"Com o lineup confirmado, a probabilidade dos {game.home.name} mudou "
            f"{change:+.1f} pontos percentuais."
        )
    else:
        st.caption("Ainda não há previsão final (feita quando os lineups são publicados).")


def _shap(game: GameDetail) -> None:
    st.subheader("Fatores da previsão (SHAP)")
    explained = [p for p in game.predictions if p.top_shap]
    if not explained:
        st.caption("Sem valores SHAP para este jogo (o modelo não os calcula, p.ex. Elo).")
        return
    prediction: PredictionView = explained[-1]
    if len(explained) == 2:
        kind = st.radio(
            "Previsão", [p.kind for p in explained], index=1, horizontal=True,
            format_func=KINDS.get, key="shap_kind",
        )  # fmt: skip
        prediction = next(p for p in explained if p.kind == kind)
    frame = pd.DataFrame(
        [
            {
                "Fator": feature_label(name),
                "SHAP": value,
                "Empurra para": game.home.name if value >= 0 else game.away.name,
                "Etiqueta": f"{value:+.3f}",
            }
            for name, value in prediction.top_shap
        ]
    )
    order = list(frame["Fator"])
    bars = (
        alt.Chart(frame)
        .mark_bar(size=18, cornerRadiusEnd=4)
        .encode(
            x=alt.X("SHAP:Q", title=f"← {game.away.name}   ·   {game.home.name} →"),
            y=alt.Y("Fator:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color(
                "Empurra para:N",
                scale=alt.Scale(
                    domain=[game.home.name, game.away.name], range=[HOME_COLOR, AWAY_COLOR]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Fator", "Empurra para", alt.Tooltip("SHAP:Q", format="+.3f")],
        )
    )
    labels = [
        bars.mark_text(align=align, dx=dx, fontSize=11)
        .encode(text="Etiqueta:N", color=alt.value("gray"))
        .transform_filter(test)
        for align, dx, test in (("left", 4, "datum.SHAP >= 0"), ("right", -4, "datum.SHAP < 0"))
    ]
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="gray").encode(x="x:Q")
    st.altair_chart(
        alt.layer(bars, *labels, zero).properties(height=34 * len(frame) + 40),
        width="stretch",
    )
    st.caption(
        "Os maiores valores SHAP da previsão, em log-odds de vitória da casa (antes da "
        "calibração): positivos empurram para a equipa da casa, negativos para a de fora. "
        '"casa \u2212 fora" compara as duas equipas; a entrada Elo inclui o rating Elo de base.'
    )
    with st.expander("Ver como tabela"):
        st.table(frame[["Fator", "SHAP", "Empurra para"]])


def _features(game: GameDetail) -> None:
    st.subheader("Features principais")
    sheet = feature_sheet(store(), game.game_pk)
    if sheet is None:
        st.caption("Não há features guardadas para este jogo.")
        return
    rows = [
        f"| {TEAM_LABELS[name]} | {_format(fmt, sheet.away[name])} | "
        f"{_format(fmt, sheet.home[name])} |"
        for name, fmt in MAIN_FEATURES
    ]
    st.markdown("\n".join([f"| | {game.away.name} | {game.home.name} |", "|---|---:|---:|", *rows]))
    st.caption(
        f"Valores conhecidos a {sheet.as_of.astimezone(ET):%d/%m às %H:%M} (Nova Iorque), "
        "o momento de referência da previsão."
    )
    with st.expander("Todas as features"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": [TEAM_LABELS[n] for n in TEAM_LABELS],
                    game.away.name: [sheet.away[n] for n in TEAM_LABELS],
                    game.home.name: [sheet.home[n] for n in TEAM_LABELS],
                }
            ),
            hide_index=True,
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": [feature_label(n) for n in sheet.game],
                    "Valor": list(sheet.game.values()),
                }
            ),
            hide_index=True,
        )
    _venue(game, sheet.game)


def _venue(game: GameDetail, values: dict[str, float]) -> None:
    st.subheader("Estádio")
    factor, games = values["park_factor"], values["park_games"]
    if not games:
        effect = "sem jogos nas 3 épocas anteriores: assume-se um estádio neutro (1,00)"
    else:
        diff = (factor - 1) * 100
        effect = (
            f"aqui marcam-se {abs(diff):.0f}% {'mais' if diff >= 0 else 'menos'} corridas por "
            f"jogo do que a média da liga (3 épocas anteriores, {games:.0f} jogos)"
        )
    st.markdown(f"**{game.venue}** · park factor **{factor:.2f}**: {effect}.")


def _starters(game: GameDetail) -> None:
    st.subheader("Lançadores titulares")
    for side in (game.away, game.home):
        st.markdown(f"**{side.name}**: {side.starter or 'TBD'}")
        if side.starter_id is None:
            st.caption("Lançador por anunciar.")
            continue
        stats = pitcher_stats(
            store(), side.starter_id, before=game.start_time,
            season=game.official_date.year,
        )  # fmt: skip
        line = stats.season
        if line.games:
            st.caption(
                f"Época {game.official_date.year} antes do jogo: {line.games} jogos "
                f"({line.starts} como titular), {_ip(line.outs)} IP, ERA {line.era:.2f}, "
                f"WHIP {line.whip:.2f}, {line.strikeouts} K, {line.walks} BB"
                if line.outs
                else f"Época {game.official_date.year}: {line.games} jogos, 0 IP"
            )
        if not stats.outings:
            st.caption("Sem jogos anteriores guardados.")
            continue
        table = ["| Dia | Adversário | IP | H | ER | BB | K | Pitches |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
        table += [
            f"| {o.official_date:%d/%m} | {'vs' if o.at_home else '@'} {o.opponent}"
            f"{'' if o.is_starter else ' (relief)'} | {_ip(o.outs)} | {o.hits} | "
            f"{o.earned_runs} | {o.walks} | {o.strikeouts} | {o.pitches} |"
            for o in stats.outings
        ]
        st.markdown("\n".join(table))


def _bullpens(game: GameDetail) -> None:
    st.subheader(f"Bullpen (últimos {BULLPEN_DAYS} dias)")
    for column, side in zip(st.columns(2), (game.away, game.home), strict=True):
        report = bullpen_report(store(), side.team_id, game.official_date, days=BULLPEN_DAYS)
        with column:
            st.markdown(f"**{side.name}**")
            days = " · ".join(
                f"{d.official_date:%d/%m}: {d.pitches} pitches" if d.games
                else f"{d.official_date:%d/%m}: sem jogo"
                for d in report.days
            )  # fmt: skip
            st.caption(days)
            if not report.relievers:
                st.caption("Nenhum reliever usado.")
                continue
            table = ["| Reliever | Jogos | IP | Pitches | Último |", "|---|---:|---:|---:|---|"]
            table += [
                f"| {r.name} | {r.appearances} | {_ip(r.outs)} | {r.pitches} | {r.last_day:%d/%m} |"
                for r in report.relievers
            ]
            st.markdown("\n".join(table))


st.title("Detalhe do jogo")
game = _select_game()
if game is not None:
    _header(game)
    _predictions(game)
    _shap(game)
    _features(game)
    _starters(game)
    _bullpens(game)
    if game.shown is not None:
        st.caption(f"Versão do modelo da previsão mostrada: `{game.shown.model_version}`.")
st.page_link(
    "views/hoje.py",
    label="Voltar a Hoje",
    query_params={"data": str(game.official_date)} if game else None,
)
