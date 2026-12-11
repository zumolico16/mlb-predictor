"""The store's schema: tables that exist before anything writes to them."""

from mlb_predictor.store import Store


def test_the_odds_table_is_defined_and_empty(tmp_path):
    rows = Store(tmp_path).query(
        "SELECT game_pk, sportsbook, market, captured_at, away_price, home_price FROM odds"
    )

    assert rows == []
