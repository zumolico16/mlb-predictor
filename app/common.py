"""Helpers shared by the app pages: the store, the game day, dates in Portuguese."""

import os
from datetime import date
from pathlib import Path

import streamlit as st

from mlb_predictor.clock import SystemClock, today_et
from mlb_predictor.store import Store

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

WEEKDAYS = ("segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira",
            "sábado", "domingo")  # fmt: skip
MONTHS = ("janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
          "setembro", "outubro", "novembro", "dezembro")  # fmt: skip


def store() -> Store:
    return Store(os.environ.get("MLB_PREDICTOR_DATA_DIR", DATA_DIR))


def game_day() -> date:
    """The game day shown: `?data=AAAA-MM-DD` (e.g. to replay 2026), else today in New York."""
    raw = st.query_params.get("data")
    if raw:
        try:
            return date.fromisoformat(raw)
        except ValueError:
            st.warning(f"Data inválida: {raw!r}. A mostrar hoje.")
    return today_et(SystemClock())


def long_date(day: date) -> str:
    return f"{WEEKDAYS[day.weekday()]}, {day.day} de {MONTHS[day.month - 1]} de {day.year}"


def short_date(day: date) -> str:
    return f"{day.day} de {MONTHS[day.month - 1]} de {day.year}"
