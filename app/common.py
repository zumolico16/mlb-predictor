"""Helpers shared by the app pages: the store, the clock and the game day,
dates and labels in Portuguese (numbers: `mlb_predictor.formatting`)."""

import os
from datetime import date, datetime, time, timedelta
from pathlib import Path

import streamlit as st

from mlb_predictor.clock import ET, Clock, SystemClock, today_et
from mlb_predictor.store import Store

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

WEEKDAYS = ("segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira",
            "sábado", "domingo")  # fmt: skip
MONTHS = ("janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
          "setembro", "outubro", "novembro", "dezembro")  # fmt: skip
DASH = "\u2013"  # between two teams' numbers, two seasons, two percentages
# The two predictions of a game: short labels (tables, charts) and names (sentences).
PREDICTION_LABELS = {"morning": "Manhã", "final": "Final"}
PREDICTION_NAMES = {"morning": "previsão da manhã", "final": "previsão final (lineup confirmado)"}
MODEL_NAMES = {"lightgbm": "LightGBM", "elo": "Elo"}
ROUNDS = {"F": "Wild Card", "D": "Division Series", "L": "Championship Series",
          "W": "World Series"}  # fmt: skip


def store() -> Store:
    return Store(os.environ.get("MLB_PREDICTOR_DATA_DIR", DATA_DIR))


def clock() -> Clock:
    """The app's only source of the current time."""
    return SystemClock()


def game_day() -> date:
    """The game day shown: `?data=AAAA-MM-DD` (e.g. to replay 2026), else today in New York."""
    raw = st.query_params.get("data")
    if raw:
        try:
            return date.fromisoformat(raw)
        except ValueError:
            st.warning(f"Data inválida: {raw!r}. A mostrar hoje.")
    return today_et(clock())


def as_of(day: date) -> datetime:
    """The instant the app looks from on game day `day`: the end of that day
    in New York, or now while the day is not over (today, or a future day)."""
    end = datetime.combine(day + timedelta(days=1), time(0), ET)
    return min(end, clock().now())


def simulation_notice(season: int) -> str:
    """The banner of a season whose predictions come from the replay simulation."""
    return (
        f"As previsões de {season} foram geradas por simulação: o pipeline foi corrido dia a "
        "dia sobre a época, só com o que se sabia em cada momento. A simulação retreinou o "
        "modelo todas as semanas; em produção, o modelo é retreinado com a cadência escolhida "
        "pelo backtest (uma vez por época)."
    )


def long_date(day: date) -> str:
    return f"{WEEKDAYS[day.weekday()]}, {day.day} de {MONTHS[day.month - 1]} de {day.year}"


def short_date(day: date) -> str:
    return f"{day.day} de {MONTHS[day.month - 1]} de {day.year}"
