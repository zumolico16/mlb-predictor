"""Ingestion: copy what the MLB data source knows into the store."""

import logging
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from itertools import batched

from mlb_predictor.clock import Clock, today_et
from mlb_predictor.source import Boxscore, Game, MlbDataSource
from mlb_predictor.store import (
    BATTER_GAMES,
    GAMES,
    LINEUPS,
    PITCHER_APPEARANCES,
    PLAYERS,
    TEAMS,
    Store,
)

log = logging.getLogger(__name__)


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
    """Store the eligible games of `start`..`end` (schedule, status, teams,
    results, starters and the lineups published so far).

    Idempotent: re-ingesting a range updates its games in place. Spring
    Training, exhibition and All-Star games are skipped. Returns the number
    of games written.
    """
    games = [g for g in source.games_between(start, end) if g.is_eligible]
    return store_games(games, store)


def store_games(games: Sequence[Game], store: Store) -> int:
    """Store games already fetched from the source (with their teams, starters
    and lineups so far), updating them in place. Returns the number written."""
    teams = {t.team_id: t for g in games for t in (g.away_team, g.home_team)}
    players = {
        p.player_id: p for g in games for p in (g.away_starter, g.home_starter) if p is not None
    }
    lineups = [row for g in games for row in _lineup_rows(g)]
    # Lineup listings shorten names ("Bobby Witt" for "Bobby Witt Jr."): they
    # only name players not known from a probable pitcher or a boxscore yet.
    known = {r["player_id"] for r in store.query("SELECT player_id FROM players")}
    for g in games:
        for spot in (*(g.away_lineup or ()), *(g.home_lineup or ())):
            if spot.player.player_id not in known:
                players.setdefault(spot.player.player_id, spot.player)
    store.upsert(TEAMS, (asdict(t) for t in teams.values()))
    store.upsert(PLAYERS, (asdict(p) for p in players.values()))
    store.upsert(LINEUPS, lineups)
    return store.upsert(GAMES, (_game_row(g) for g in games))


def _lineup_rows(game: Game) -> list[dict]:
    return [
        {
            "game_pk": game.game_pk,
            "season": game.season,
            "official_date": game.official_date,
            "side": side,
            "team_id": team.team_id,
            "slot": spot.slot,
            "player_id": spot.player.player_id,
            "position": spot.position,
        }
        for side, team, lineup in (
            ("away", game.away_team, game.away_lineup),
            ("home", game.home_team, game.home_lineup),
        )
        for spot in lineup or ()
    ]


def _game_row(game: Game) -> dict:
    row = asdict(game)
    del row["away_lineup"], row["home_lineup"]
    row["away_team_id"] = row.pop("away_team")["team_id"]
    row["home_team_id"] = row.pop("home_team")["team_id"]
    for side in ("away", "home"):
        starter = row.pop(f"{side}_starter")
        row[f"{side}_starter_id"] = None if starter is None else starter["player_id"]
    row["season_2020"] = game.season_2020
    row["rules_2023"] = game.rules_2023
    return row


# Played to the end, or called early: either way the game has a boxscore.
_OVER = ("F", "O")


def games_missing_stats(start: date, end: date, store: Store) -> list[int]:
    """The stored games of `start`..`end` that are over but whose boxscore
    stats are not loaded yet."""
    rows = store.query(
        "SELECT game_pk FROM games WHERE official_date BETWEEN ? AND ? "
        f"AND status_code IN {_OVER} "
        "AND game_pk NOT IN (SELECT game_pk FROM pitcher_appearances) ORDER BY game_pk",
        [start, end],
    )
    return [r["game_pk"] for r in rows]


def ingest_game_stats(
    start: date,
    end: date,
    source: MlbDataSource,
    store: Store,
    *,
    workers: int = 1,
    batch_size: int = 200,
) -> int:
    """Load the boxscores (pitcher appearances, batter lines, their names) of
    the stored games of `start`..`end` that are over and not loaded yet.

    Resumable: games are written `batch_size` at a time and loaded games are
    skipped, so an interrupted run picks up where it stopped. A boxscore that
    fails to load is logged and left for the next run. `workers` > 1 fetches
    boxscores concurrently (the transport still spaces requests). Run after
    the games themselves are ingested. Returns the number of games loaded.
    """
    games = {
        r["game_pk"]: r
        for r in store.query(
            "SELECT game_pk, season, official_date FROM games WHERE official_date BETWEEN ? AND ?",
            [start, end],
        )
    }
    loaded = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in batched(games_missing_stats(start, end, store), batch_size):
            boxscores = [b for b in pool.map(_try_boxscore(source), batch) if b is not None]
            _store_boxscores(boxscores, games, store)
            loaded += len(boxscores)
    return loaded


def _try_boxscore(source: MlbDataSource):
    def fetch(game_pk: int) -> Boxscore | None:
        try:
            return source.boxscore(game_pk)
        except Exception:
            log.exception("boxscore of game %s could not be loaded", game_pk)
            return None

    return fetch


def _store_boxscores(boxscores: Sequence[Boxscore], games: dict[int, dict], store: Store) -> None:
    players = {
        line.player.player_id: line.player
        for box in boxscores
        for line in (*box.pitchers, *box.batters)
    }
    store.upsert(PLAYERS, (asdict(p) for p in players.values()))
    store.upsert(BATTER_GAMES, _line_rows(boxscores, games, "batters"))
    # Last: a game counts as loaded once its pitcher appearances are stored.
    store.upsert(PITCHER_APPEARANCES, _line_rows(boxscores, games, "pitchers"))


def _line_rows(boxscores: Sequence[Boxscore], games: dict[int, dict], kind: str) -> Iterator[dict]:
    for box in boxscores:
        game = games[box.game_pk]
        for line in getattr(box, kind):
            row = asdict(line)
            row["player_id"] = row.pop("player")["player_id"]
            row["is_starter"] = line.is_starter
            yield {
                "game_pk": box.game_pk,
                "season": game["season"],
                "official_date": game["official_date"],
                **row,
            }
