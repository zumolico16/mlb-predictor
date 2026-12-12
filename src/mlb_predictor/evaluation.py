"""Walk-forward evaluation: for each test season N in a range, train a fresh
model on every season before N, then predict each game of N.

Each game is predicted at its reference time: 10:00 ET of its game day (the
morning run), or its start time if that is earlier (Tokyo/London series).
The model gets the results known at that instant (`History.until`), so a
model that learns online (Elo) uses the test season's earlier days, never
the game's own day or anything later; a model that only learns in `fit`
ignores them. Only games with a result (no ties, no cancellations) are
scored. Regular season and postseason are both included.

Reports are idempotent in the store: the id is derived from the model kind,
its params and the season range, so re-running replaces the old report. The
report keeps every scored game's prediction too (`SeasonReport.predictions`,
stored in `evaluation_predictions`), e.g. for a backtest view of a season.
"""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, time
from itertools import groupby
from typing import Any

from mlb_predictor.clock import ET, Clock
from mlb_predictor.metrics import CalibrationBin, Metrics, score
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
) -> EvaluationReport:
    everything = History(games)
    seasons, kind, params = [], None, None
    for season in range(first, last + 1):
        model = make_model()
        kind, params = model.kind, model.params()
        training = History(g for g in games if g.season < season)
        model.fit(training)
        to_score = sorted(
            (g for g in games if g.season == season and g.home_win is not None),
            key=lambda g: (reference_time(g), g.game_pk),
        )
        if not to_score:
            continue
        probabilities: list[float] = []
        for as_of, batch in groupby(to_score, key=reference_time):
            batch_games = list(batch)
            probabilities += model.predict(batch_games, everything.until(as_of))
        outcomes = [bool(g.home_win) for g in to_score]
        seasons.append(
            SeasonReport(
                season=season,
                training_seasons=sorted({g.season for g in training.games}),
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
        report_id=_report_id(kind, params, first, last),
        created_at=clock.now(),
        model_kind=kind,
        params=params,
        first_season=first,
        last_season=last,
        seasons=seasons,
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


def _report_id(kind: str, params: dict[str, Any], first: int, last: int) -> str:
    digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]
    return f"{kind}-{first}-{last}-{digest}"
