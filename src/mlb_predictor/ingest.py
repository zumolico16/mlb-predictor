"""Ingestion: copy what the MLB data source knows into the store."""

from dataclasses import asdict
from datetime import date

from mlb_predictor.source import Game, MlbDataSource
from mlb_predictor.store import GAMES, TEAMS, Store


def ingest_day(day: date, source: MlbDataSource, store: Store) -> int:
    """Store the eligible games of `day` (schedule, status, teams, results).

    Idempotent: re-ingesting a day updates its games in place. Spring
    Training, exhibition and All-Star games are skipped. Returns the number
    of games written.
    """
    games = [g for g in source.games_on(day) if g.is_eligible]
    teams = {t.team_id: t for g in games for t in (g.away_team, g.home_team)}
    store.upsert(TEAMS, (asdict(t) for t in teams.values()))
    return store.upsert(GAMES, (_game_row(g) for g in games))


def _game_row(game: Game) -> dict:
    row = asdict(game)
    row["away_team_id"] = row.pop("away_team")["team_id"]
    row["home_team_id"] = row.pop("home_team")["team_id"]
    return row
