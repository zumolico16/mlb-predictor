"""The store's schema: tables that exist before anything writes to them."""

import os
from datetime import UTC, datetime
from pathlib import Path

from mlb_predictor.store import ODDS, Store


def test_the_odds_table_is_defined_and_empty(tmp_path):
    rows = Store(tmp_path).query(
        "SELECT game_pk, sportsbook, market, captured_at, away_price, home_price FROM odds"
    )

    assert rows == []


def _row(game_pk, **extra):
    captured_at = datetime(2026, 7, 17, 15, tzinfo=UTC)
    return {"game_pk": game_pk, "sportsbook": "x", "market": "moneyline",
            "captured_at": captured_at, "away_price": 2.0, "home_price": 1.8, **extra}  # fmt: skip


def test_writes_are_deterministic_whatever_the_row_order(tmp_path):
    a, b = Store(tmp_path / "a"), Store(tmp_path / "b")
    rows = [_row(3), _row(1), _row(2)]

    a.upsert(ODDS, rows)
    b.upsert(ODDS, rows[1:])
    b.upsert(ODDS, rows[:1])

    file = Path("odds") / "all.parquet"
    assert (a.data_dir / file).read_bytes() == (b.data_dir / file).read_bytes()
    assert [r["game_pk"] for r in a.query("SELECT game_pk FROM odds")] == [1, 2, 3]


def test_an_upsert_that_changes_nothing_leaves_the_file_untouched(tmp_path):
    store = Store(tmp_path)
    store.upsert(ODDS, [_row(1), _row(2)])
    file = tmp_path / "odds" / "all.parquet"
    os.utime(file, (0, 0))

    store.upsert(ODDS, [_row(2)])

    assert file.stat().st_mtime == 0

    store.upsert(ODDS, [_row(2, home_price=1.9)])

    assert file.stat().st_mtime != 0
    assert store.query("SELECT home_price FROM odds WHERE game_pk = 2") == [{"home_price": 1.9}]
