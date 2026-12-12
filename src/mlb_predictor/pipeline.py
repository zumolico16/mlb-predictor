"""The prediction pipeline: one entry point, one mode per scheduled run.

    run("morning", clock, source, store)

Every mode depends only on a `Clock` (the reference time: "today" is the game
day in New York, `today_et`), an `MlbDataSource` and the `Store`, so a run at
any past instant can be replayed from recorded API answers.

- **morning** (10:00 ET): refresh today's games in the store and write one
  "morning" prediction for each game that will be played, with the active
  model version (`registry.active_model`).
- **lineup** (#10) and **night** (#9) are new functions added to `MODES`.

Rules shared by all modes:

- *Off-season*: a day whose schedule lists no eligible game (regular season or
  postseason) ends the run before anything is written. This also covers
  off days in season (the All-Star break), where there is nothing to do either.
- *Append-only*: a prediction, once written, is never rewritten; re-running a
  mode only fills in the games still missing one (key: game_pk + kind).
- *Failure isolation*: a game that fails is logged and reported in the
  `RunResult`; the other games are still predicted and written.

Postponed and cancelled games get no prediction (a postponed game is predicted
on the day it is made up, where it is listed again). Doubleheader games are
separate games and get one prediction each. The model sees only results known
at the run's instant (`History.until(now)`), never today's results, even when
the replayed answers already contain them.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime

from mlb_predictor import model
from mlb_predictor.clock import Clock, today_et
from mlb_predictor.ingest import store_games
from mlb_predictor.registry import ModelVersion, active_model
from mlb_predictor.source import Game, MlbDataSource
from mlb_predictor.store import PREDICTIONS, Store

log = logging.getLogger(__name__)

# Games that will not be played on their listed day: postponed, cancelled.
NOT_PLAYED = frozenset({"D", "C"})


@dataclass(frozen=True)
class RunResult:
    mode: str
    day: date  # the game day (ET) the run worked on
    in_season: bool  # False: no eligible game today, nothing was written
    written: tuple[int, ...] = ()  # games given a new prediction
    skipped: tuple[int, ...] = ()  # already predicted, postponed or cancelled
    failed: tuple[int, ...] = ()  # errors, logged; the next run retries them


class NoActiveModel(RuntimeError):
    pass


def run(
    mode: str,
    clock: Clock,
    source: MlbDataSource,
    store: Store,
    *,
    version: ModelVersion | None = None,
) -> RunResult:
    """Run `mode` at `clock.now()`. `version` overrides the active model."""
    try:
        step = MODES[mode]
    except KeyError:
        raise ValueError(f"unknown mode {mode!r}; known: {sorted(MODES)}") from None
    return step(clock, source, store, version)


def morning(
    clock: Clock, source: MlbDataSource, store: Store, version: ModelVersion | None = None
) -> RunResult:
    now, day = clock.now(), today_et(clock)
    games = _todays_games(day, source)
    if not games:
        log.info("%s: no eligible game, nothing to do", day)
        return RunResult("morning", day, in_season=False)
    store_games(games, store)

    done = _predicted(store, "morning", [g.game_pk for g in games])
    todo = [g for g in games if g.game_pk not in done and g.status_code not in NOT_PLAYED]
    skipped = tuple(sorted({g.game_pk for g in games} - {g.game_pk for g in todo}))
    if not todo:
        return RunResult("morning", day, in_season=True, skipped=skipped)

    version = version or active_model(store, now)
    if version is None:
        raise NoActiveModel(f"no model version trained by {now.isoformat()}")
    history = model.History(model.load_games(store)).until(now)

    rows, failed = [], []
    for game in todo:
        try:
            (p_home,) = version.model.predict([_model_game(game)], history)
        except Exception:
            log.exception("morning prediction of game %s failed", game.game_pk)
            failed.append(game.game_pk)
            continue
        rows.append(_prediction_row(game, "morning", now, version, p_home))
    store.upsert(PREDICTIONS, rows)
    return RunResult(
        "morning",
        day,
        in_season=True,
        written=tuple(r["game_pk"] for r in rows),
        skipped=skipped,
        failed=tuple(failed),
    )


Mode = Callable[[Clock, MlbDataSource, Store, ModelVersion | None], RunResult]
MODES: dict[str, Mode] = {"morning": morning}


def _todays_games(day: date, source: MlbDataSource) -> list[Game]:
    # official_date: a suspended game resuming today still belongs to its first day.
    return [g for g in source.games_between(day, day) if g.is_eligible and g.official_date == day]


def _predicted(store: Store, kind: str, game_pks: Sequence[int]) -> set[int]:
    rows = store.query(
        "SELECT game_pk FROM predictions WHERE kind = ? AND list_contains(?, game_pk)",
        [kind, list(game_pks)],
    )
    return {r["game_pk"] for r in rows}


def _model_game(game: Game) -> model.Game:
    """What the model may know of a game it predicts: never its result."""
    return model.Game(
        game_pk=game.game_pk,
        season=game.season,
        game_type=game.game_type,
        official_date=game.official_date,
        start_time=game.start_time,
        home_team_id=game.home_team.team_id,
        away_team_id=game.away_team.team_id,
        home_win=None,
        resumed_on=game.resumed_on,
    )


def _prediction_row(
    game: Game, kind: str, made_at: datetime, version: ModelVersion, p_home: float
) -> dict:
    away, home = game.away_starter, game.home_starter
    return {
        "game_pk": game.game_pk,
        "kind": kind,
        "season": game.season,
        "official_date": game.official_date,
        "made_at": made_at,
        "model_version": version.version,
        "p_home": p_home,
        "p_away": 1.0 - p_home,
        "away_pitcher_id": away.player_id if away else None,
        "home_pitcher_id": home.player_id if home else None,
        "low_confidence": away is None or home is None,
        "top_shap": None,
    }
