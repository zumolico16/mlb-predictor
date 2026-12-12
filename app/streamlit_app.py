"""MLB Predictor: the Streamlit app (run: `uv run streamlit run app/streamlit_app.py`).

Read-only over the store (`data/`, or `MLB_PREDICTOR_DATA_DIR`): the pages
never compute a prediction, they show what the pipeline wrote, through
`mlb_predictor.app_data`.
"""

import sys
from pathlib import Path

import streamlit as st

# Without an installed package (e.g. a bare checkout), import it from src/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

st.set_page_config(page_title="MLB Predictor", page_icon="⚾", layout="wide")

PAGES = Path(__file__).parent / "pages"
navigation = st.navigation(
    [
        st.Page(PAGES / "hoje.py", title="Hoje", default=True),
        st.Page(PAGES / "detalhe.py", title="Detalhe do jogo"),
        st.Page(PAGES / "historico.py", title="Histórico"),
        st.Page(PAGES / "modelo.py", title="Modelo"),
    ]
)
navigation.run()
