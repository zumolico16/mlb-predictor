"""Retraining: train a new version when the retrain cadence says one is due.

The cadence is the one the backtest chose (`evaluation.choose_cadence` over
the stored cadence reports of the model config; "season" for LightGBM, see
`evaluation`), or DEFAULT_CADENCE without reports. It cuts game days into
periods (`evaluation.CADENCES`; "season" = the season). A retrain is due
when the latest version of the kind trained at or before `now` misses a
result of a period that has already ended: a result known at `now` but not
when the version was trained, whose game is from before the current period
(the period of `now`'s New York day). So:

- season: once a year, at the first run after the new season's year starts
  (January 1, New York): the version then learns the whole last season,
  postseason included, before Opening Day. In-season results wait.
- monthly / weekly / daily: at the first run of a new month / ISO week / day
  when the previous ones brought new results.
- nothing new (the off-season once retrained): nothing to do.
- no version of the kind yet: due (if there are results at all).

This mirrors `evaluation.walk_forward(cadence=...)`, which refits at the start
of each period on every result known then. `force` retrains whatever the
cadence says (a manual dispatch).

The new version is fit on every result known at `now` (`History.until`),
stamped `trained_at = now` by the Clock, and saved. "Active" stays what
`registry.active_model` says: the latest version (any kind) trained at or
before an instant. A version trained now is the latest, so it is active from
now on, while a simulated run in the past still gets the version of its time.
Its metrics are the walk-forward of its last training season (fit on the
seasons before, as in `mlb-predictor train`) plus `cadence`, the cadence
that scheduled it.

Kinds that read features (`uses_store`, LightGBM) need the vector of each
training game at its reference time stored: those missing (new games since
the last `features` run) are computed and stored first.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from mlb_predictor.clock import Clock, today_et
from mlb_predictor.evaluation import (
    CADENCES,
    cadence_reports,
    choose_cadence,
    reference_time,
    walk_forward,
)
from mlb_predictor.features import FeatureRequest, compute_features
from mlb_predictor.model import Game, History, load_games
from mlb_predictor.registry import make_model, save_model, train
from mlb_predictor.store import FEATURES, MODELS, Store


@dataclass(frozen=True)
class RetrainResult:
    cadence: str
    trained: bool
    version: str | None  # the new version, or the latest one when nothing was due
    reason: str
    training_seasons: tuple[int, ...] = ()  # of the new version


def retrain(
    store: Store,
    clock: Clock,
    *,
    kind: str = "lightgbm",
    params: Mapping[str, Any] | None = None,
    cadence: str | None = None,
    force: bool = False,
) -> RetrainResult:
    """Train and save a `kind` version at `clock.now()` if one is due (see
    the module doc) or `force`; `cadence` overrides the backtest's choice."""
    now = clock.now()
    if cadence is None:
        reference = make_model(kind, params, store=store).params()
        cadence = choose_cadence(cadence_reports(store, kind, reference)).cadence
    if cadence not in CADENCES:
        raise ValueError(f"unknown cadence {cadence!r}; known: {', '.join(CADENCES)}")
    history = History(load_games(store)).until(now)
    if not len(history):
        return RetrainResult(cadence, False, None, "no results known yet")
    last = _latest(store, kind, now)
    due, reason = _due(history, last, cadence, today_et(clock))
    if not (due or force):
        return RetrainResult(cadence, False, last[0] if last else None, reason)

    model = make_model(kind, params, store=store)
    if getattr(model, "uses_store", False):
        _store_missing_features(store, history.games)
    metrics = {**_last_season_metrics(store, kind, params, history, clock), "cadence": cadence}
    version = train(model, history, clock, metrics)
    save_model(store, version)
    reason = reason if due else "forced"
    return RetrainResult(cadence, True, version.version, reason, tuple(version.training_seasons))


def _latest(store: Store, kind: str, now: datetime) -> tuple[str, datetime] | None:
    rows = store.query(
        f"SELECT version, trained_at FROM {MODELS.name} WHERE kind = ? AND trained_at <= ? "
        "ORDER BY trained_at DESC, version DESC LIMIT 1",
        [kind, now],
    )
    return (rows[0]["version"], rows[0]["trained_at"]) if rows else None


def _due(
    history: History, last: tuple[str, datetime] | None, cadence: str, today: date
) -> tuple[bool, str]:
    if last is None:
        return True, "no version of this kind yet"
    version, trained_at = last
    current = _period(cadence, today.year, today)
    missed = [
        g
        for g in history.after(trained_at)
        if _period(cadence, g.season, g.official_date) != current
    ]
    if missed:
        return True, f"{len(missed)} results of ended periods newer than {version}"
    return False, f"{version} is up to date for the {cadence} cadence"


def _period(cadence: str, season: int, day: date) -> object:
    return season if cadence == "season" else CADENCES[cadence](day)


def _last_season_metrics(
    store: Store, kind: str, params: Mapping[str, Any] | None, history: History, clock: Clock
) -> dict[str, Any]:
    games = list(history.games)
    last = max(g.season for g in games)
    report = walk_forward(games, lambda: make_model(kind, params, store=store), last, last, clock)
    if not report.seasons:
        return {}
    m = report.seasons[0].metrics
    return {
        "season": last,
        "n_games": m.n_games,
        "log_loss": m.log_loss,
        "brier": m.brier,
        "accuracy": m.accuracy,
    }


def _store_missing_features(store: Store, games: Sequence[Game]) -> int:
    stored = {
        (r["game_pk"], r["as_of"])
        for r in store.query(f"SELECT game_pk, as_of FROM {FEATURES.name} WHERE with_lineups")
    }
    missing = [g for g in games if (g.game_pk, reference_time(g)) not in stored]
    if not missing:
        return 0
    requests = [FeatureRequest(g.game_pk, reference_time(g), with_lineups=True) for g in missing]
    return store.upsert(FEATURES, compute_features(store, requests).to_pylist())
