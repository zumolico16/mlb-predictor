"""Bullpen usage, derived from the stored pitcher appearances.

A reliever is any pitcher who did not start the game (sequence > 1). Usage is
counted on the game's official date; for a suspended game finished on a later
day, the boxscore does not say which day each pitcher worked.
"""

from datetime import date
from typing import Any

from mlb_predictor.store import Store


def reliever_usage(
    store: Store, start: date, end: date, *, team_id: int | None = None
) -> list[dict[str, Any]]:
    """One row per reliever and day within `start`..`end`: team_id, player_id,
    official_date, games, pitches, outs, batters_faced. Ordered by team, day,
    player."""
    return store.query(
        "SELECT team_id, player_id, official_date, count(*) AS games, "
        "sum(pitches)::INTEGER AS pitches, sum(outs)::INTEGER AS outs, "
        "sum(batters_faced)::INTEGER AS batters_faced "
        "FROM pitcher_appearances WHERE NOT is_starter AND official_date BETWEEN ? AND ? "
        "AND (?::INTEGER IS NULL OR team_id = ?) "
        "GROUP BY ALL ORDER BY team_id, official_date, player_id",
        [start, end, team_id, team_id],
    )


def bullpen_usage(
    store: Store, start: date, end: date, *, team_id: int | None = None
) -> list[dict[str, Any]]:
    """One row per team and day with games within `start`..`end`: team_id,
    official_date, games, relievers (distinct pitchers used in relief),
    pitches and outs thrown by the bullpen. Ordered by team and day."""
    return store.query(
        "SELECT team_id, official_date, count(DISTINCT game_pk) AS games, "
        "count(DISTINCT player_id) FILTER (NOT is_starter) AS relievers, "
        "coalesce(sum(pitches) FILTER (NOT is_starter), 0)::INTEGER AS pitches, "
        "coalesce(sum(outs) FILTER (NOT is_starter), 0)::INTEGER AS outs "
        "FROM pitcher_appearances WHERE official_date BETWEEN ? AND ? "
        "AND (?::INTEGER IS NULL OR team_id = ?) "
        "GROUP BY ALL ORDER BY team_id, official_date",
        [start, end, team_id, team_id],
    )
