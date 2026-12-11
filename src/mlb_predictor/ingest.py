"""Ingestion: copy what the MLB data source knows into the store."""

from dataclasses import asdict, dataclass
from datetime import date, timedelta

from mlb_predictor.clock import Clock, today_et
from mlb_predictor.source import Game, MlbDataSource
from mlb_predictor.store import GAMES, PLAYERS, TEAMS, Store


def ingest_day(day: date, source: MlbDataSource, store: Store) -> int:
    """`ingest_range` for a single game day."""
    return ingest_range(day, day, source, store)


def load_seasons(first: int, last: int, source: MlbDataSource, store: Store) -> dict[int, int]:
    """The historical load: every eligible game of seasons `first`..`last`, one
    schedule request per season (a whole calendar year: MLB seasons never
    cross New Year). Idempotent. Returns the number of games per season."""
    return {
        season: ingest_range(date(season, 1, 1), date(season, 12, 31), source, store)
        for season in range(first, last + 1)
    }


@dataclass(frozen=True)
class Update:
    start: date
    end: date
    games: int  # games written


def update(clock: Clock, source: MlbDataSource, store: Store, *, lookback_days: int = 1) -> Update:
    """The incremental daily update: re-ingest from the first day that may have
    changed up to today (the game day in New York), in one schedule request.

    That first day is the earliest of: `lookback_days` before today; the last
    day already in the store (so missed runs are caught up); and the day of any
    stored game last seen before it finished. Suspended games need no going
    back: the day they resume lists them with their final state.
    """
    today = today_et(clock)
    start = today - timedelta(days=lookback_days)
    (row,) = store.query(
        "SELECT max(official_date) AS last_day, "
        "min(official_date) FILTER (status IN ('Preview', 'Live') AND status_code NOT IN "
        "('T', 'U')) AS first_open_day FROM games WHERE official_date <= ?",
        [today],
    )
    start = min(d for d in (start, row["last_day"], row["first_open_day"]) if d is not None)
    return Update(start, today, ingest_range(start, today, source, store))


def ingest_range(start: date, end: date, source: MlbDataSource, store: Store) -> int:
    """Store the eligible games of `start`..`end` (schedule, status, teams, results).

    Idempotent: re-ingesting a range updates its games in place. Spring
    Training, exhibition and All-Star games are skipped. Returns the number
    of games written.
    """
    games = [g for g in source.games_between(start, end) if g.is_eligible]
    teams = {t.team_id: t for g in games for t in (g.away_team, g.home_team)}
    starters = {
        p.player_id: p for g in games for p in (g.away_starter, g.home_starter) if p is not None
    }
    store.upsert(TEAMS, (asdict(t) for t in teams.values()))
    store.upsert(PLAYERS, (asdict(p) for p in starters.values()))
    return store.upsert(GAMES, (_game_row(g) for g in games))


def _game_row(game: Game) -> dict:
    row = asdict(game)
    row["away_team_id"] = row.pop("away_team")["team_id"]
    row["home_team_id"] = row.pop("home_team")["team_id"]
    for side in ("away", "home"):
        starter = row.pop(f"{side}_starter")
        row[f"{side}_starter_id"] = None if starter is None else starter["player_id"]
    row["season_2020"] = game.season_2020
    row["rules_2023"] = game.rules_2023
    return row
