"""Hoje: today's games with their predictions, and yesterday's results."""

from datetime import timedelta
from zoneinfo import ZoneInfo

import streamlit as st
from common import game_day, long_date, short_date, store

from mlb_predictor.app_data import SIMULATED_SEASONS, GameCard, day_state, games_on

TIMEZONES = [
    "Europe/Lisbon", "Atlantic/Azores", "Atlantic/Madeira", "Europe/London", "Europe/Madrid",
    "America/Sao_Paulo", "America/New_York", "America/Chicago", "America/Denver",
    "America/Los_Angeles", "UTC",
]  # fmt: skip
ROUNDS = {"F": "Wild Card", "D": "Division Series", "L": "Championship Series",
          "W": "World Series"}  # fmt: skip
DASH = "\u2013"  # between the two teams' numbers
KINDS = {"morning": "Previsão da manhã", "final": "Previsão final (lineup confirmado)"}


def _timezone() -> ZoneInfo:
    options = list(TIMEZONES)
    browser = st.context.timezone
    if browser and browser not in options:
        options.append(browser)
    name = st.sidebar.selectbox(
        "Fuso horário", options, index=0, key="timezone", help="Hora de início dos jogos"
    )
    return ZoneInfo(name)


def _day():
    day = st.sidebar.date_input("Dia (hora de Nova Iorque)", value=game_day(), format="DD/MM/YYYY")
    if str(day) != st.query_params.get("data", str(game_day())):
        st.query_params["data"] = str(day)
    return day


def _percent(p: float | None) -> str:
    return "—" if p is None else f"{p:.0%}"


def _team(card: GameCard, side: str) -> str:
    team = getattr(card, side)
    name = f"**{team.name}**" if card.favourite == side else team.name
    starter = team.starter or "TBD"
    return f"{name}  \n{starter}"


def _game(card: GameCard, tz: ZoneInfo) -> None:
    local = card.start_time.astimezone(tz)
    with st.container(border=True):
        tags = [f"{local:%H:%M}"]
        if card.double_header in ("S", "Y"):
            tags.append(f"Jogo {card.game_number} (doubleheader)")
        if card.game_type in ROUNDS:
            tags.append(f"Postseason: {ROUNDS[card.game_type]}")
        st.caption(" · ".join([*tags, card.venue]))
        away, prob, home = st.columns([5, 4, 5])
        away.markdown(_team(card, "away"))
        home.markdown(_team(card, "home"))
        home.page_link(
            "pages/detalhe.py", label="Detalhe do jogo", query_params={"jogo": card.game_pk}
        )
        if card.postponed or card.cancelled:
            prob.markdown(f":red[**{'Adiado' if card.postponed else 'Cancelado'}**]")
            prob.caption("Sem previsão válida para este jogo.")
            return
        prob.markdown(f"#### {_percent(card.away.p_win)} {DASH} {_percent(card.home.p_win)}")
        notes = [KINDS[card.prediction_kind] if card.prediction_kind else "Ainda sem previsão"]
        if card.low_confidence:
            notes.append(":orange[Baixa confiança: lançador titular por anunciar]")
        if card.home_win is not None:
            notes.append(
                f"Final: **{card.away.score} {DASH} {card.home.score}** · {_verdict(card)}"
            )
        prob.caption("  \n".join(notes))


def _verdict(card: GameCard) -> str:
    if card.postponed:
        return "Adiado"
    if card.cancelled:
        return "Cancelado"
    if card.hit is None:
        return "Sem previsão" if card.prediction_kind is None else "Por jogar"
    return "Acertou" if card.hit else "Falhou"


def _yesterday(cards: list[GameCard]) -> None:
    st.subheader("Resultados de ontem")
    if not cards:
        st.caption("Não houve jogos ontem.")
        return
    rows = []
    for c in cards:
        favourite = getattr(c, c.favourite).name if c.favourite else "—"
        p = None if c.favourite is None else getattr(c, c.favourite).p_win
        score = "—" if c.away.score is None else f"{c.away.score} {DASH} {c.home.score}"
        notes = [KINDS.get(c.prediction_kind, "")] if c.prediction_kind else []
        if c.low_confidence:
            notes.append("Baixa confiança")
        rows.append(
            {
                "Jogo": f"{c.away.name} @ {c.home.name}",
                "Favorito": f"{favourite} ({_percent(p)})" if p is not None else favourite,
                "Resultado": score,
                "Previsão": "; ".join(notes),
                "": _verdict(c),
            }
        )
    judged = [c.hit for c in cards if c.hit is not None]
    if judged:
        st.markdown(f"O favorito do modelo ganhou **{sum(judged)} de {len(judged)}** jogos.")
    table = ["| | Jogo | Resultado | Favorito | Previsão |", "|---|---|---|---|---|"]
    table += [
        f"| {r['']} | {r['Jogo']} | {r['Resultado']} | {r['Favorito']} | {r['Previsão']} |"
        for r in rows
    ]
    st.markdown("\n".join(table))


data = store()
day = _day()
tz = _timezone()

st.title("Hoje")
st.caption(f"{long_date(day).capitalize()} (dia de jogo em Nova Iorque) · horas em {tz.key}")
state = day_state(data, day)
if not state.in_season:
    opening = (
        f"A próxima época abre a **{short_date(state.opening_day)}**."
        if state.opening_day
        else "A data de abertura da próxima época ainda não é conhecida."
    )
    st.info(f"Fora da época: não há jogos da MLB. {opening}")
    st.markdown("Entretanto, veja como o modelo se portou:")
    st.page_link("pages/historico.py", label="Histórico")
    st.page_link("pages/modelo.py", label="Modelo")
else:
    if day.year in SIMULATED_SEASONS:
        st.info(
            f"As previsões de {day.year} foram geradas por simulação: o pipeline foi corrido "
            "dia a dia sobre a época, só com o que se sabia em cada momento."
        )
    cards = games_on(data, day)
    if not cards:
        nxt = state.next_game_day
        st.info("Não há jogos hoje." + (f" Próximos jogos: {short_date(nxt)}." if nxt else ""))
    for card in cards:
        _game(card, tz)
    _yesterday(games_on(data, day - timedelta(days=1)))
