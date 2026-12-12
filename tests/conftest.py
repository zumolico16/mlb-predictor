"""A sample store for the app: real recorded game days plus hand-made predictions."""

from datetime import date, datetime
from pathlib import Path

import pytest

from mlb_predictor.clock import ET
from mlb_predictor.ingest import ingest_range
from mlb_predictor.source import StatsApiSource
from mlb_predictor.store import PREDICTIONS, Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"

# 2026-07-18 (sample "today"): (game_pk, p_home of the morning, p_home of the final or None).
# 824414 Pirates 7 @ Guardians 1 and 824412 Pirates 3 @ Guardians 5: a split doubleheader.
SAMPLE_PREDICTIONS = {
    824414: (0.55, 0.57),  # home favoured, home lost: a miss
    824412: (0.58, None),  # home favoured, home won: a hit (morning only)
    824657: (0.40, 0.38),  # Twins 2 @ Cubs 6: away favoured, home won: a miss
}


def _prediction(game_pk, kind, p_home, day, *, low_confidence=False):
    return {
        "game_pk": game_pk,
        "kind": kind,
        "season": day.year,
        "official_date": day,
        "made_at": datetime.combine(day, datetime.min.time(), ET).replace(
            hour=10 if kind == "morning" else 12
        ),
        "model_version": "lightgbm-20260713T090000Z",
        "p_home": p_home,
        "p_away": 1 - p_home,
        "away_pitcher_id": None,
        "home_pitcher_id": None,
        "low_confidence": low_confidence,
        "top_shap": None,
    }


@pytest.fixture(scope="session")
def sample_store(tmp_path_factory):
    """2026-07-17, 2026-07-18 and 2026-09-27 as recorded (all games over, one
    rained out on 09-27), predictions for three games of 07-18 and every game
    of 07-17 (home favoured at 0.6, the Red Sox-Rays game 824766 low
    confidence). Read only: do not write to it."""
    store = Store(tmp_path_factory.mktemp("sample") / "data")
    source = StatsApiSource.replay(FIXTURES)
    for day in (date(2026, 7, 17), date(2026, 7, 18), date(2026, 9, 27)):
        ingest_range(day, day, source, store)
    rows = []
    for game_pk, (morning, final) in SAMPLE_PREDICTIONS.items():
        rows.append(_prediction(game_pk, "morning", morning, date(2026, 7, 18)))
        if final is not None:
            rows.append(_prediction(game_pk, "final", final, date(2026, 7, 18)))
    for r in store.query("SELECT game_pk FROM games WHERE official_date = '2026-07-17'"):
        rows.append(
            _prediction(
                r["game_pk"], "morning", 0.6, date(2026, 7, 17),
                low_confidence=r["game_pk"] == 824766,
            )
        )  # fmt: skip
    store.upsert(PREDICTIONS, rows)
    return store
