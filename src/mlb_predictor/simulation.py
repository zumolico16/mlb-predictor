"""Season simulation: replay the prediction pipeline day by day over past games.

The live API cannot be asked what it said on a past day, so the simulation
serves the games already in the store through `StoreReplaySource`, an
`MlbDataSource` that only tells what was known at the clock's instant:

- a game is listed as scheduled (Preview, no score, no winner) until its
  first pitch, in progress (Live) from then on, and as it ended only once its
  result is recorded (04:00 ET the day after, `model.Game.result_known_at`);
- the probable starters are the stored starters: after a game the store keeps
  the pitchers who actually started (they differ from the announced probable
  in ~0.3% of games);
- a confirmed lineup is the stored one, published `LINEUP_LEAD` before first
  pitch (the real publication time is not stored; lineups usually come out
  2-5 hours before the game);
- a postponed game that was made up appears only on its makeup day, as the
  store keeps one row per game (the API's "Postponed" listing on the original
  day is lost); cancelled games keep their state all day.

A game's box score is served from the stored pitcher and batter lines once
its result is known (before that, `LookupError`, as for a box score that
failed to load). `simulate` never asks: it works on a copy of the store that
already holds every stored box score, and the features only use a game's box
score once its result is known (`features`), so having them early leaks
nothing. The workflow rehearsal (`scripts/rehearse.py`) starts from a store
without them and lets the night runs load them.
"""

import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from mlb_predictor import pipeline
from mlb_predictor.clock import ET, Clock, FixedClock
from mlb_predictor.evaluation import CADENCES, cadence_reports, choose_cadence
from mlb_predictor.features import FeatureRequest, compute_features
from mlb_predictor.model import Game as ModelGame
from mlb_predictor.model import History, load_games
from mlb_predictor.registry import MODEL_KINDS, make_model, save_model, train
from mlb_predictor.source import (
    BatterGame,
    Boxscore,
    Game,
    LineupSpot,
    PitcherAppearance,
    Player,
    Team,
)
from mlb_predictor.store import FEATURES, MODELS, Store

# How long before first pitch a stored lineup counts as published.
LINEUP_LEAD = timedelta(hours=3)


class StoreReplaySource:
    """`MlbDataSource` over a store of past games, as known at `clock.now()`."""

    def __init__(self, store: Store, clock: Clock) -> None:
        self.store = store
        self.clock = clock
        self._seasons: dict[int, list[Game]] = {}

    def games_between(self, start: date, end: date) -> list[Game]:
        now = self.clock.now()
        listed = []
        for season in range(start.year, end.year + 1):
            for game in self._season(season):
                on_day = start <= game.official_date <= end
                resumed = game.resumed_on is not None and start <= game.resumed_on <= end
                if on_day or resumed:
                    listed.append(_as_known_at(game, now))
        return listed

    def boxscore(self, game_pk: int) -> Boxscore:
        rows = self.store.query("SELECT * FROM games WHERE game_pk = ?", [game_pk])
        if not rows:
            raise LookupError(f"box score of game {game_pk}: no such game stored")
        game = ModelGame.from_row(rows[0])
        if game.home_win is None or self.clock.now() < game.result_known_at:
            raise LookupError(f"box score of game {game_pk}: not over at {self.clock.now()}")
        return Boxscore(
            game_pk,
            pitchers=tuple(self._lines(PitcherAppearance, "pitcher_appearances", game_pk)),
            batters=tuple(self._lines(BatterGame, "batter_games", game_pk)),
        )

    def _lines(self, line: type, table: str, game_pk: int) -> list:
        rows = self.store.query(
            f"SELECT t.*, p.full_name FROM {table} t LEFT JOIN players p USING (player_id) "
            "WHERE t.game_pk = ?",
            [game_pk],
        )
        names = {f.name for f in fields(line)} - {"player"}
        return [
            line(
                player=Player(r["player_id"], r["full_name"] or ""),
                **{k: v for k, v in r.items() if k in names},
            )
            for r in rows
        ]

    def _season(self, season: int) -> list[Game]:
        if season not in self._seasons:
            self._seasons[season] = _stored_games(self.store, season)
        return self._seasons[season]


def _as_known_at(game: Game, now: datetime) -> Game:
    """The game as the API would have listed it at `now`."""
    if game.status_code in ("D", "C"):  # postponed, cancelled: known all day
        return game
    if now >= ModelGame.from_row(_model_fields(game)).result_known_at:
        return game
    lineups_out = now >= game.start_time - LINEUP_LEAD
    hidden = {
        "away_score": None,
        "home_score": None,
        "home_win": None,
        "status_reason": None,
        "away_lineup": game.away_lineup if lineups_out else None,
        "home_lineup": game.home_lineup if lineups_out else None,
    }
    if now < game.start_time:
        state = {"status": "Preview", "status_code": "S", "detailed_state": "Scheduled"}
    elif game.resumed_on is not None:
        state = {"status": "Live", "status_code": "U", "detailed_state": "Suspended"}
    else:
        state = {"status": "Live", "status_code": "I", "detailed_state": "In Progress"}
    return replace(game, **hidden, **state)


def _model_fields(game: Game) -> dict[str, Any]:
    return {
        "game_pk": game.game_pk,
        "season": game.season,
        "game_type": game.game_type,
        "official_date": game.official_date,
        "start_time": game.start_time,
        "home_team_id": game.home_team.team_id,
        "away_team_id": game.away_team.team_id,
        "home_win": game.home_win,
        "resumed_on": game.resumed_on,
    }


def _stored_games(store: Store, season: int) -> list[Game]:
    teams = {r["team_id"]: r["name"] for r in store.query("SELECT * FROM teams")}
    rows = store.query(
        "SELECT g.*, a.full_name AS away_starter_name, h.full_name AS home_starter_name "
        "FROM games g "
        "LEFT JOIN players a ON a.player_id = g.away_starter_id "
        "LEFT JOIN players h ON h.player_id = g.home_starter_id "
        "WHERE g.season = ? ORDER BY g.start_time, g.game_pk",
        [season],
    )
    lineups: dict[tuple[int, str], list[LineupSpot]] = {}
    for r in store.query(
        "SELECT l.game_pk, l.side, l.slot, l.player_id, l.position, p.full_name "
        "FROM lineups l LEFT JOIN players p USING (player_id) "
        "WHERE l.season = ? ORDER BY l.game_pk, l.side, l.slot",
        [season],
    ):
        spot = LineupSpot(r["slot"], Player(r["player_id"], r["full_name"] or ""), r["position"])
        lineups.setdefault((r["game_pk"], r["side"]), []).append(spot)
    return [_game(row, teams, lineups) for row in rows]


def _game(
    row: Mapping[str, Any],
    teams: Mapping[int, str],
    lineups: Mapping[tuple[int, str], list[LineupSpot]],
) -> Game:
    def starter(side: str) -> Player | None:
        player_id = row[f"{side}_starter_id"]
        return None if player_id is None else Player(player_id, row[f"{side}_starter_name"] or "")

    def lineup(side: str) -> tuple[LineupSpot, ...] | None:
        spots = lineups.get((row["game_pk"], side))
        return tuple(spots) if spots else None

    return Game(
        game_pk=row["game_pk"],
        season=row["season"],
        game_type=row["game_type"],
        official_date=row["official_date"],
        start_time=row["start_time"],
        status=row["status"],
        status_code=row["status_code"],
        detailed_state=row["detailed_state"],
        status_reason=row["status_reason"],
        away_team=Team(row["away_team_id"], teams.get(row["away_team_id"], "")),
        home_team=Team(row["home_team_id"], teams.get(row["home_team_id"], "")),
        away_score=row["away_score"],
        home_score=row["home_score"],
        home_win=row["home_win"],
        venue_id=row["venue_id"],
        venue_name=row["venue_name"],
        double_header=row["double_header"],
        game_number=row["game_number"],
        day_night=row["day_night"],
        scheduled_innings=row["scheduled_innings"],
        away_starter=starter("away"),
        home_starter=starter("home"),
        rescheduled_from_date=row["rescheduled_from_date"],
        resumed_on=row["resumed_on"],
        away_lineup=lineup("away"),
        home_lineup=lineup("home"),
    )


# The scheduled runs of one simulated game day, New York wall-clock hours.
NIGHT_HOUR = 4
RETRAIN_HOUR = 5  # after the night run has recorded the previous day's results
MORNING_HOUR = 10
LINEUP_HOURS = range(11, 23)


@dataclass(frozen=True)
class SimulatedDay:
    day: date
    in_season: bool
    morning: int  # morning predictions written
    final: int  # final predictions written
    failed: int  # games whose prediction failed (logged)
    retrained: str | None  # the version trained that day, if any


@dataclass(frozen=True)
class SimulationResult:
    days: int
    in_season_days: int
    predictions: int  # new predictions added to the store
    failed: int
    versions: tuple[str, ...]  # model versions trained by the simulation


def simulate(
    store: Store,
    start: date,
    end: date,
    *,
    work_dir: Path,
    model_kind: str = "lightgbm",
    params: Mapping[str, Any] | None = None,
    retrain_days: int | None = None,
    progress: Callable[[SimulatedDay], None] | None = None,
) -> SimulationResult:
    """Run the pipeline over game days `start`..`end` as if live, then add the
    predictions (and the model versions trained) to `store`.

    Each day: night run at 04:00 ET, then, if a retrain is due, a `model_kind`
    version trained at 05:00 ET on the results known then, then the
    morning run at 10:00 ET and lineup runs every hour 11:00-22:00 ET, each
    with a `FixedClock` at that instant over a `StoreReplaySource`.

    A retrain is due on the first day (so it has a version trained just before
    its games), then every `retrain_days` days if given; else at the first day
    of each new period of the cadence production uses, the one the backtest
    chose (`evaluation.choose_cadence`: "season" for LightGBM, so one version
    per season; DEFAULT_CADENCE without a backtest).

    The runs write to a copy of the store made in `work_dir` (which must not
    exist), never to `store` itself: the replay rewrites games to their state
    of the moment and adds feature vectors at the run instants. Only the new
    predictions and versions are then copied into `store`, append-only: a
    prediction (game, kind) or version already there is kept as it was.
    """
    if work_dir.exists():
        raise FileExistsError(f"{work_dir} exists: the simulation needs a fresh working copy")
    shutil.copytree(store.data_dir, work_dir)
    work = Store(work_dir)
    period = _retrain_period(store, model_kind, params, start, retrain_days)
    days, versions, failed = [], [], 0
    day = start
    while day <= end:
        source = StoreReplaySource(store, FixedClock(_et(day, NIGHT_HOUR)))
        retrained = None
        pipeline.run("night", source.clock, source, work)
        if day == start or period(day) != period(day - timedelta(days=1)):
            retrained = _retrain(work, store, model_kind, params, _et(day, RETRAIN_HOUR))
            versions.append(retrained)
        written = {"morning": 0, "final": 0}
        day_failed, in_season, finals = 0, False, set()
        for mode, hour in [("morning", MORNING_HOUR), *(("lineup", h) for h in LINEUP_HOURS)]:
            source.clock = FixedClock(_et(day, hour))
            if mode == "morning":
                _warm_features(work, source, day)
            elif not _lineups_due(source, day, finals):
                continue  # the run would only refresh the games: skipped, it is slow
            result = pipeline.run(mode, source.clock, source, work)
            in_season = in_season or result.in_season
            if not result.in_season:
                break
            written["morning" if mode == "morning" else "final"] += len(result.written)
            if mode == "lineup":
                finals.update(result.written)
            day_failed += len(result.failed)
        simulated = SimulatedDay(
            day, in_season, written["morning"], written["final"], day_failed, retrained
        )
        days.append(simulated)
        failed += day_failed
        if progress is not None:
            progress(simulated)
        day += timedelta(days=1)
    added = _publish(work, store, versions)
    return SimulationResult(
        days=len(days),
        in_season_days=sum(d.in_season for d in days),
        predictions=added,
        failed=failed,
        versions=tuple(versions),
    )


def _retrain_period(
    store: Store,
    kind: str,
    params: Mapping[str, Any] | None,
    start: date,
    retrain_days: int | None,
) -> Callable[[date], object]:
    """Day -> its retrain period: a new period starts a retrain."""
    if retrain_days is not None:
        return lambda day: (day - start).days // retrain_days
    reference = make_model(kind, params, store=store).params()
    cadence = choose_cadence(cadence_reports(store, kind, reference)).cadence
    return (lambda day: day.year) if cadence == "season" else CADENCES[cadence]


def _lineups_due(source: StoreReplaySource, day: date, finals: set[int]) -> bool:
    """Whether a lineup run now could write a final prediction: a game not
    started yet with both lineups out and no final prediction made today."""
    return any(
        g.status == "Preview" and g.away_lineup and g.home_lineup and g.game_pk not in finals
        for g in source.games_between(day, day)
    )


def _et(day: date, hour: int) -> datetime:
    return datetime.combine(day, time(hour), ET)


def _retrain(
    work: Store, truth: Store, kind: str, params: Mapping[str, Any] | None, at: datetime
) -> str:
    history = History(load_games(truth)).until(at)
    version = train(make_model(kind, params, store=work), history, FixedClock(at))
    save_model(work, version)
    return version.version


def _warm_features(work: Store, source: StoreReplaySource, day: date) -> None:
    """Store the feature vectors the day's runs will ask for, in one batch.

    The models read a stored vector for a game at the exact run instant, and
    compute one otherwise (~1-2 s a call, whatever the batch size): stored
    vectors exist at 10:00 ET (`evaluation.reference_time`), so this adds the
    morning vector of games starting earlier and each game's final vector at
    the lineup run expected to make it. Only an optimisation: a vector not
    warmed here is computed by the model."""
    if not getattr(MODEL_KINDS.get(_active_kind(work, source.clock.now())), "uses_store", False):
        return
    morning = source.clock.now()
    requests = []
    for game in source.games_between(day, day):
        if game.official_date != day or game.status_code in pipeline.NOT_PLAYED:
            continue
        if game.start_time < morning:
            requests.append(FeatureRequest(game.game_pk, morning, with_lineups=True))
        published = game.start_time - LINEUP_LEAD
        for hour in LINEUP_HOURS:
            run_at = _et(day, hour)
            if published <= run_at < game.start_time:
                requests.append(FeatureRequest(game.game_pk, run_at, with_lineups=True))
                break
    if requests:
        work.upsert(FEATURES, compute_features(work, requests).to_pylist())


def _active_kind(work: Store, now: datetime) -> str | None:
    rows = work.query(
        "SELECT kind FROM models WHERE trained_at <= ? ORDER BY trained_at DESC, version DESC "
        "LIMIT 1",
        [now],
    )
    return rows[0]["kind"] if rows else None


def _publish(work: Store, store: Store, versions: list[str]) -> int:
    """Copy the simulation's new predictions and versions into `store`."""
    with work.connect() as con:
        predictions = con.sql("SELECT * FROM predictions").to_arrow_table().to_pylist()
        models = con.sql("SELECT * FROM models").to_arrow_table().to_pylist()
    models = [r for r in models if r["version"] in versions]
    known = {r["version"] for r in store.query("SELECT version FROM models")}
    store.upsert(MODELS, [r for r in models if r["version"] not in known])
    return len(pipeline.append_predictions(store, predictions))
