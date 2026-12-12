"""Trained model versions: a model plus the metadata that makes it reproducible.

`train` fits a model on a history and stamps it with a version id
(`<kind>-<trained_at as YYYYMMDDTHHMMSSZ>`, the time coming from a Clock),
the seasons it saw, its params and any metrics the caller measured (e.g. the
last walk-forward season). `save_model` / `load_model` keep versions in the
store's `models` table; `MODEL_KINDS` maps a kind to its class so a stored
version can be rebuilt. Register new kinds (LightGBM) there.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from mlb_predictor.clock import Clock
from mlb_predictor.elo import Elo
from mlb_predictor.model import History, WinModel
from mlb_predictor.store import MODELS, Store

MODEL_KINDS: dict[str, type[WinModel]] = {Elo.kind: Elo}


@dataclass(frozen=True)
class ModelVersion:
    version: str
    kind: str
    trained_at: datetime
    training_seasons: list[int]
    params: dict[str, Any]
    model: WinModel
    metrics: dict[str, Any] = field(default_factory=dict)


def make_model(kind: str, params: Mapping[str, Any] | None = None) -> WinModel:
    try:
        cls = MODEL_KINDS[kind]
    except KeyError:
        raise ValueError(f"unknown model kind {kind!r}; known: {sorted(MODEL_KINDS)}") from None
    return cls(**(params or {}))


def train(
    model: WinModel,
    history: History,
    clock: Clock,
    metrics: Mapping[str, Any] | None = None,
) -> ModelVersion:
    model.fit(history)
    trained_at = clock.now()
    return ModelVersion(
        version=f"{model.kind}-{trained_at:%Y%m%dT%H%M%SZ}",
        kind=model.kind,
        trained_at=trained_at,
        training_seasons=sorted({g.season for g in history.games}),
        params=model.params(),
        model=model,
        metrics=dict(metrics or {}),
    )


def save_model(store: Store, version: ModelVersion) -> None:
    store.upsert(
        MODELS,
        [
            {
                "version": version.version,
                "kind": version.kind,
                "trained_at": version.trained_at,
                "training_seasons": version.training_seasons,
                "params": json.dumps(version.params, sort_keys=True),
                "metrics": json.dumps(version.metrics, sort_keys=True),
                "state": version.model.dump_state(),
            }
        ],
    )


def load_model(store: Store, version: str) -> ModelVersion:
    rows = store.query("SELECT * FROM models WHERE version = ?", [version])
    if not rows:
        raise KeyError(f"no model version {version!r}")
    return _from_row(rows[0])


def latest_model(store: Store, kind: str) -> ModelVersion | None:
    rows = store.query(
        "SELECT * FROM models WHERE kind = ? ORDER BY trained_at DESC, version DESC LIMIT 1",
        [kind],
    )
    return _from_row(rows[0]) if rows else None


def active_model(store: Store, as_of: datetime) -> ModelVersion | None:
    """The version predictions use at `as_of`: the most recently trained one
    (of any kind) that already existed then, so a simulated past run never
    picks a model trained after it."""
    rows = store.query(
        "SELECT * FROM models WHERE trained_at <= ? ORDER BY trained_at DESC, version DESC LIMIT 1",
        [as_of],
    )
    return _from_row(rows[0]) if rows else None


def _from_row(row: Mapping[str, Any]) -> ModelVersion:
    params = json.loads(row["params"])
    return ModelVersion(
        version=row["version"],
        kind=row["kind"],
        trained_at=row["trained_at"],
        training_seasons=list(row["training_seasons"]),
        params=params,
        model=MODEL_KINDS[row["kind"]].load(params, row["state"]),
        metrics=json.loads(row["metrics"]),
    )
