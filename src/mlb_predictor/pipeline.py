"""The prediction pipeline: one entry point, one mode per scheduled run.

    run("morning" | "lineup" | "night", clock, source, store)

Every mode depends only on a `Clock` (the reference time: "today" is the game
day in New York, `today_et`), an `MlbDataSource` and the `Store`, so a run at
any past instant can be replayed from recorded API answers.

- **morning** (10:00 ET): refresh today's games in the store and write one
  "morning" prediction for each game that will be played, with the active
  model version (`registry.active_model`).
- **night** (04:00 ET): record the previous game day's games (final scores,
  winners, statuses) and load the box score stats of the games that are over.
  Results are not copied next to the predictions: they are linked through
  game_pk (`predictions_with_results`). Box scores missing from any earlier
  day of the season (a failed fetch, a suspended game finished later) are
  retried too, so a failure heals on the next run.
- **lineup** (hourly, 11:00-22:00 ET): refresh today's games (the schedule
  carries the lineups published so far) and write one "final" prediction for
  each game whose two lineups are both confirmed, that has not started yet
  (abstract state Preview: games under way, over, postponed or cancelled are
  skipped, a prediction made after first pitch would not be one) and that has
  no final prediction yet. Feature-based models are asked for the lineup
  features (`predict(..., with_lineups=True)` when their `predict` takes that
  keyword); for Elo the final equals the morning probability, modulo results
  learned in between (none: results arrive at night).

Rules shared by all modes:

- *Off-season*: a day (for night: the previous day) whose schedule lists no
  eligible game (regular season or postseason) ends the run before anything
  is written. This also covers off days in season (the All-Star break), where
  there is nothing to do either.
- *Append-only*: a prediction, once written, is never rewritten; re-running a
  mode only fills in the games still missing one (key: game_pk + kind).
  `append_predictions` is the one write path (the simulation uses it too).
- *Explained*: every prediction records the model version that made it
  and, for models that can `explain` themselves (LightGBM), its `TOP_SHAP`
  largest SHAP values, biggest |value| first, in log-odds of a home win
  (`lightgbm_model.Explanation`; with the Elo offset, Elo's own part is the
  `elo_home_prob` entry). Elo predictions have none (top_shap NULL).
- *Failure isolation*: a game that fails is logged and reported in the
  `RunResult`; the other games are still predicted and written.

Postponed and cancelled games get no prediction (a postponed game is predicted
on the day it is made up, where it is listed again). Doubleheader games are
separate games and get one prediction each. The model sees only results known
at the run's instant (`History.until(now)`), never today's results, even when
the replayed answers already contain them.
"""

import inspect
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from mlb_predictor import model
from mlb_predictor.clock import Clock, today_et
from mlb_predictor.ingest import games_missing_stats, ingest_game_stats, store_games
from mlb_predictor.registry import ModelVersion, active_model
from mlb_predictor.source import Game, MlbDataSource
from mlb_predictor.store import PREDICTIONS, Store

log = logging.getLogger(__name__)

# SHAP values kept per prediction: the largest by absolute value.
TOP_SHAP = 8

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
    return _predict_today(
        "morning", clock, source, store, version, lambda g: g.status_code not in NOT_PLAYED
    )


def lineup(
    clock: Clock, source: MlbDataSource, store: Store, version: ModelVersion | None = None
) -> RunResult:
    return _predict_today("final", clock, source, store, version, _final_due, mode="lineup")


def _final_due(game: Game) -> bool:
    """Both lineups confirmed and the game not started yet. A game already
    under way (or over, postponed, cancelled: abstract state Final) gets no
    final prediction: it would not be a prediction any more."""
    return game.status == "Preview" and bool(game.away_lineup) and bool(game.home_lineup)


def _predict_today(
    kind: str,
    clock: Clock,
    source: MlbDataSource,
    store: Store,
    version: ModelVersion | None,
    due: Callable[[Game], bool],
    *,
    mode: str | None = None,
) -> RunResult:
    """Refresh today's games, then write one `kind` prediction for each game
    that is `due` and has none yet."""
    mode = mode or kind
    now, day = clock.now(), today_et(clock)
    games = _todays_games(day, source)
    if not games:
        log.info("%s: no eligible game, nothing to do", day)
        return RunResult(mode, day, in_season=False)
    store_games(games, store)

    done = _predicted(store, kind, [g.game_pk for g in games])
    todo = [g for g in games if g.game_pk not in done and due(g)]
    skipped = tuple(sorted({g.game_pk for g in games} - {g.game_pk for g in todo}))
    if not todo:
        return RunResult(mode, day, in_season=True, skipped=skipped)

    version = version or active_model(store, now)
    if version is None:
        raise NoActiveModel(f"no model version trained by {now.isoformat()}")
    history = model.History(model.load_games(store)).until(now)

    rows, failed = [], []
    for game in todo:
        try:
            p_home, top_shap = _predict(version.model, game, history, with_lineups=kind == "final")
        except Exception:
            log.exception("%s prediction of game %s failed", kind, game.game_pk)
            failed.append(game.game_pk)
            continue
        rows.append(_prediction_row(game, kind, now, version, p_home, top_shap))
    written = append_predictions(store, rows)
    return RunResult(
        mode,
        day,
        in_season=True,
        written=tuple(r["game_pk"] for r in written),
        skipped=skipped,
        failed=tuple(failed),
    )


def _predict(
    win_model: model.WinModel, game: Game, history: model.History, *, with_lineups: bool
) -> tuple[float, list[dict] | None]:
    """P(home win) of one game, and its `TOP_SHAP` largest SHAP values for a
    model that can `explain` its predictions (LightGBM; None for Elo). A model
    whose `predict` takes a `with_lineups` keyword (feature-based models) is
    told whether the confirmed lineups, stored with the game, may be used;
    Elo ignores lineups."""
    games = [_model_game(game)]
    kwargs = {}
    if "with_lineups" in inspect.signature(win_model.predict).parameters:
        kwargs["with_lineups"] = with_lineups
    (p_home,) = win_model.predict(games, history, **kwargs)
    explain = getattr(win_model, "explain", None)
    if explain is None:
        return p_home, None
    (explanation,) = explain(games, history, **kwargs)
    top = explanation.contributions[:TOP_SHAP]
    return p_home, [{"feature": name, "value": value} for name, value in top]


def night(
    clock: Clock, source: MlbDataSource, store: Store, version: ModelVersion | None = None
) -> RunResult:
    """Record the results and box score stats of the previous game day."""
    day = today_et(clock) - timedelta(days=1)
    # Every listing of that day, including a suspended game finished that day
    # (it keeps its first official date): its listing carries the final state.
    games = [g for g in source.games_between(day, day) if g.is_eligible]
    if not games:
        log.info("%s: no eligible game, nothing to do", day)
        return RunResult("night", day, in_season=False)
    store_games(games, store)

    pks = {g.game_pk for g in games}
    missing_before = set(games_missing_stats(_season_start(day), day, store))
    # The whole season so far: retries box scores that failed on earlier nights
    # and covers suspended games, whose official date is an earlier day.
    ingest_game_stats(_season_start(day), day, source, store)
    missing_after = set(games_missing_stats(_season_start(day), day, store))
    written = missing_before - missing_after
    failed = missing_after & (pks | missing_before)
    return RunResult(
        "night",
        day,
        in_season=True,
        written=tuple(sorted(written)),
        skipped=tuple(sorted(pks - written - failed)),
        failed=tuple(sorted(failed)),
    )


Mode = Callable[[Clock, MlbDataSource, Store, ModelVersion | None], RunResult]
MODES: dict[str, Mode] = {"morning": morning, "lineup": lineup, "night": night}


def predictions_with_results(store: Store) -> list[dict]:
    """Every prediction with its game's outcome so far, linked by game_pk:
    the prediction columns plus status, detailed_state, away_score,
    home_score and home_win (None until the game has a winner)."""
    return store.query(
        "SELECT p.*, g.status, g.detailed_state, g.away_score, g.home_score, g.home_win "
        "FROM predictions p JOIN games g USING (game_pk) "
        "ORDER BY p.official_date, p.game_pk, p.kind"
    )


def _season_start(day: date) -> date:
    return date(day.year, 1, 1)  # MLB seasons never cross New Year


def _todays_games(day: date, source: MlbDataSource) -> list[Game]:
    # official_date: a suspended game resuming today still belongs to its first day.
    return [g for g in source.games_between(day, day) if g.is_eligible and g.official_date == day]


def append_predictions(store: Store, rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Write the prediction rows whose (game_pk, kind) is not stored yet, and
    return them: a prediction once made is never rewritten (append-only)."""
    stored = {
        (r["game_pk"], r["kind"])
        for r in store.query(
            "SELECT game_pk, kind FROM predictions WHERE list_contains(?, game_pk)",
            [sorted({r["game_pk"] for r in rows})],
        )
    }
    new = [r for r in rows if (r["game_pk"], r["kind"]) not in stored]
    store.upsert(PREDICTIONS, new)
    return new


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
    game: Game,
    kind: str,
    made_at: datetime,
    version: ModelVersion,
    p_home: float,
    top_shap: list[dict] | None,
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
        "top_shap": top_shap,
    }
