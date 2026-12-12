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

# Not "pages/": Streamlit auto-discovers a pages/ directory beside the entry script
# (its legacy multipage mode), and a fresh server opened at /historico would then
# show the file names in the sidebar and skip this script's layout.
PAGES = Path(__file__).parent / "views"
navigation = st.navigation(
    [
        st.Page(PAGES / "hoje.py", title="Hoje", default=True),
        st.Page(PAGES / "detalhe.py", title="Detalhe do jogo"),
        st.Page(PAGES / "historico.py", title="Histórico"),
        st.Page(PAGES / "modelo.py", title="Modelo"),
    ]
)
navigation.run()
