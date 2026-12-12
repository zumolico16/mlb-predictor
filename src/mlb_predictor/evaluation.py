"""Walk-forward evaluation: for each test season N in a range, train a fresh
model on every season before N, then predict each game of N.

Each game is predicted at its reference time: 10:00 ET of its game day (the
morning run), or its start time if that is earlier (Tokyo/London series).
The model gets the results known at that instant (`History.until`), so a
model that learns online (Elo) uses the test season's earlier days, never
the game's own day or anything later; a model that only learns in `fit`
ignores them. Only games with a result (no ties, no cancellations) are
scored. Regular season and postseason are both included.

Retrain cadence (`cadence`, one of `CADENCES`): by default ("season") the
model is fit once per test season. With "monthly", "weekly" (ISO weeks) or
"daily" the season's games are cut into periods by game day, and a fresh model
is fit at the start of each period on every result known at that instant
(`History.until` of the reference time of the period's first game, so last
night's results count) and predicts that period's games: the backtest of how
often production should retrain. Elo learns online from every known result
when predicting, so its predictions are the same at any cadence; the cadence
matters for LightGBM, which only learns in `fit`. `choose_cadence` picks the
fastest cadence with a measurable gain from the stored reports.

Reports are idempotent in the store: the id is derived from the model kind,
its params and the season range, so re-running replaces the old report. The
report keeps every scored game's prediction too (`SeasonReport.predictions`,
stored in `evaluation_predictions`), e.g. for a backtest view of a season.
"""

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from itertools import groupby
from typing import Any

import numpy as np

from mlb_predictor.clock import ET, Clock
from mlb_predictor.metrics import EPSILON, CalibrationBin, Metrics, score
from mlb_predictor.model import Game, History, WinModel
from mlb_predictor.store import EVALUATION_PREDICTIONS, EVALUATION_REPORTS, Store

MORNING = time(10, 0)  # ET


@dataclass(frozen=True)
class GamePrediction:
    game_pk: int
    p_home: float
    home_win: bool


@dataclass(frozen=True)
class SeasonReport:
    season: int
    training_seasons: list[int]
    metrics: Metrics
    predictions: tuple[GamePrediction, ...] = ()


@dataclass(frozen=True)
class EvaluationReport:
    report_id: str
    created_at: datetime
    model_kind: str
    params: dict[str, Any]
    first_season: int
    last_season: int
    seasons: list[SeasonReport]
    cadence: str = "season"


# Retrain cadences: the period (of game days) a game's season is cut into; the
# model is refit at the start of each one. Coarsest last. Elo learns online
# from every known result anyway, so for it the cadence changes nothing.
CADENCES: dict[str, Callable[[date], object]] = {
    "daily": lambda day: day,
    "weekly": lambda day: day.isocalendar()[:2],  # ISO week, from Monday
    "monthly": lambda day: (day.year, day.month),
    "season": lambda day: None,
}


def reference_time(game: Game) -> datetime:
    """When a game is predicted in evaluation: the morning run, or the first
    pitch if that comes earlier."""
    return min(datetime.combine(game.official_date, MORNING, ET), game.start_time)


def walk_forward(
    games: Sequence[Game],
    make_model: Callable[[], WinModel],
    first: int,
    last: int,
    clock: Clock,
    cadence: str = "season",
) -> EvaluationReport:
    """Evaluate test seasons `first`..`last`, retraining at `cadence`.

    The scored games of a season are cut into periods by game day (`CADENCES`):
    a fresh model is fit at the start of each period (the reference time of
    its first game) on every result known then, and predicts that period's
    games. With "season" there is one period, so the model learns only from
    earlier seasons."""
    if cadence not in CADENCES:
        raise ValueError(f"unknown cadence {cadence!r}: want one of {', '.join(CADENCES)}")
    period_of = CADENCES[cadence]
    everything = History(games)
    seasons, kind, params = [], None, None
    for season in range(first, last + 1):
        to_score = sorted(
            (g for g in games if g.season == season and g.home_win is not None),
            key=lambda g: (reference_time(g), g.game_pk),
        )
        if not to_score:
            model = make_model()
            kind, params = model.kind, model.params()
            continue
        probabilities: list[float] = []
        training_seasons: set[int] = set()
        for _, period in groupby(to_score, key=lambda g: period_of(g.official_date)):
            period_games = list(period)
            model = make_model()
            kind, params = model.kind, model.params()
            training = everything.until(reference_time(period_games[0]))
            model.fit(training)
            training_seasons |= {g.season for g in training.games}
            for as_of, batch in groupby(period_games, key=reference_time):
                probabilities += model.predict(list(batch), everything.until(as_of))
        outcomes = [bool(g.home_win) for g in to_score]
        seasons.append(
            SeasonReport(
                season=season,
                training_seasons=sorted(training_seasons),
                metrics=score(probabilities, outcomes),
                predictions=tuple(
                    GamePrediction(g.game_pk, float(p), won)
                    for g, p, won in zip(to_score, probabilities, outcomes, strict=True)
                ),
            )
        )
    if kind is None or params is None:
        raise ValueError("empty season range")
    return EvaluationReport(
        report_id=report_id(kind, params, first, last, cadence),
        created_at=clock.now(),
        model_kind=kind,
        params=params,
        first_season=first,
        last_season=last,
        seasons=seasons,
        cadence=cadence,
    )


# Choosing a cadence. A finer cadence costs more fits, so it is only worth it
# if it predicts measurably better than the cadence chosen so far: on the games
# both predicted, the mean log-loss gain per game is at least MIN_LOG_LOSS_GAIN
# and more than twice its standard error (paired, per game).
MIN_LOG_LOSS_GAIN = 0.0005
DEFAULT_CADENCE = "weekly"  # without a backtest


@dataclass(frozen=True)
class CadenceComparison:
    cadence: str
    against: str  # the coarser cadence chosen so far
    n_games: int  # games both predicted
    log_loss_gain: float  # per game: against's log-loss minus this cadence's
    standard_error: float
    measurable: bool


@dataclass(frozen=True)
class CadenceChoice:
    cadence: str
    comparisons: tuple[CadenceComparison, ...]


def choose_cadence(
    reports: Iterable[EvaluationReport], min_gain: float = MIN_LOG_LOSS_GAIN
) -> CadenceChoice:
    """The fastest cadence with a measurable gain: walk the cadences of
    `reports` from coarsest to finest, moving the choice to a finer one only
    when it beats the current choice measurably. No reports: DEFAULT_CADENCE."""
    by_cadence = {r.cadence: r for r in reports}
    order = [c for c in reversed(CADENCES) if c in by_cadence]
    if not order:
        return CadenceChoice(DEFAULT_CADENCE, ())
    chosen, comparisons = order[0], []
    for cadence in order[1:]:
        step = _compare(by_cadence[cadence], by_cadence[chosen], min_gain)
        comparisons.append(step)
        if step.measurable:
            chosen = cadence
    return CadenceChoice(chosen, tuple(comparisons))


def cadence_reports(store: Store, kind: str, params: dict[str, Any]) -> list[EvaluationReport]:
    """The stored report of each cadence for this model config: the one with
    the most games when several season ranges were run. Feed to
    `choose_cadence`."""
    rows = store.query(
        "SELECT report_id, sum(n_games) AS n FROM evaluation_reports "
        "WHERE model_kind = ? AND params = ? GROUP BY report_id ORDER BY n DESC, report_id",
        [kind, json.dumps(params, sort_keys=True)],
    )
    best: dict[str, str] = {}
    for row in rows:
        best.setdefault(cadence_of(row["report_id"]), row["report_id"])
    return [load_report(store, rid) for rid in best.values()]


def _compare(
    finer: EvaluationReport, coarser: EvaluationReport, min_gain: float
) -> CadenceComparison:
    def losses(report: EvaluationReport) -> dict[int, float]:
        return {
            p.game_pk: -math.log(_clip(p.p_home) if p.home_win else 1 - _clip(p.p_home))
            for s in report.seasons
            for p in s.predictions
        }

    new, old = losses(finer), losses(coarser)
    gains = np.array([old[pk] - new[pk] for pk in sorted(new.keys() & old.keys())])
    n = len(gains)
    gain = float(gains.mean()) if n else 0.0
    error = float(gains.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    return CadenceComparison(
        cadence=finer.cadence,
        against=coarser.cadence,
        n_games=n,
        log_loss_gain=gain,
        standard_error=error,
        measurable=bool(n > 1 and gain >= min_gain and gain > 2 * error),
    )


def save_report(store: Store, report: EvaluationReport) -> None:
    store.upsert(
        EVALUATION_REPORTS,
        [
            {
                "report_id": report.report_id,
                "created_at": report.created_at,
                "model_kind": report.model_kind,
                "params": json.dumps(report.params, sort_keys=True),
                "first_season": report.first_season,
                "last_season": report.last_season,
                "season": s.season,
                "training_seasons": s.training_seasons,
                "n_games": s.metrics.n_games,
                "log_loss": s.metrics.log_loss,
                "brier": s.metrics.brier,
                "accuracy": s.metrics.accuracy,
                "calibration": [b.__dict__ for b in s.metrics.calibration],
            }
            for s in report.seasons
        ],
    )
    store.upsert(
        EVALUATION_PREDICTIONS,
        [
            {
                "report_id": report.report_id,
                "season": s.season,
                "game_pk": p.game_pk,
                "prediction_index": i,
                "p_home": p.p_home,
                "home_win": p.home_win,
            }
            for s in report.seasons
            for i, p in enumerate(s.predictions)
        ],
    )


def load_report(store: Store, report_id: str) -> EvaluationReport:
    rows = store.query(
        "SELECT * FROM evaluation_reports WHERE report_id = ? ORDER BY season", [report_id]
    )
    if not rows:
        raise KeyError(f"no evaluation report {report_id!r}")
    head = rows[0]
    predictions: dict[int, list[GamePrediction]] = {}
    for row in store.query(
        "SELECT season, game_pk, p_home, home_win FROM evaluation_predictions "
        "WHERE report_id = ? ORDER BY prediction_index",
        [report_id],
    ):
        predictions.setdefault(row["season"], []).append(
            GamePrediction(row["game_pk"], row["p_home"], row["home_win"])
        )
    return EvaluationReport(
        report_id=report_id,
        created_at=head["created_at"],
        model_kind=head["model_kind"],
        params=json.loads(head["params"]),
        first_season=head["first_season"],
        last_season=head["last_season"],
        cadence=cadence_of(report_id),
        seasons=[
            SeasonReport(
                season=row["season"],
                training_seasons=list(row["training_seasons"]),
                metrics=Metrics(
                    n_games=row["n_games"],
                    log_loss=row["log_loss"],
                    brier=row["brier"],
                    accuracy=row["accuracy"],
                    calibration=[CalibrationBin(**b) for b in row["calibration"]],
                ),
                predictions=tuple(predictions.get(row["season"], ())),
            )
            for row in rows
        ],
    )


def report_id(
    kind: str, params: dict[str, Any], first: int, last: int, cadence: str = "season"
) -> str:
    """`<kind>-<first>-<last>-<params digest>`, plus `-<cadence>` unless it is
    "season" (the ids of reports from before cadences stay valid)."""
    digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]
    base = f"{kind}-{first}-{last}-{digest}"
    return base if cadence == "season" else f"{base}-{cadence}"


def cadence_of(report_id: str) -> str:
    """The retrain cadence of a report, from its id (see `report_id`)."""
    last_part = report_id.rsplit("-", 1)[-1]
    return last_part if last_part in CADENCES else "season"


def _clip(p: float) -> float:
    return min(max(p, EPSILON), 1 - EPSILON)
