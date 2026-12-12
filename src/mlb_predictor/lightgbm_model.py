"""LightGBM: gradient-boosted trees on the feature vectors, calibrated.

Same `WinModel` interface as Elo (see `model`), plus a Store to read
features from (`uses_store`: the registry hands it over). Each game is
described by its feature vector (`features`) at its reference time: in `fit`
every training game at `evaluation.reference_time`, in `predict` every game
at `history.as_of`. Vectors already in the store's `features` table are
read from it (same game, same instant); others are computed. Every home/away
pair also enters as a home - away difference. NULLs go to LightGBM as
missing values, which it handles natively.

Two boosters are trained on the same games, stored in the same version:

- the *morning* one never sees the lineup columns (always masked), so it
  predicts the same with or without a published lineup; `predict` uses it
  by default, and the walk-forward evaluation measures it;
- the *final* one also sees the lineup columns (`predict(...,
  with_lineups=True)`, which the pipeline asks for its final predictions,
  made once both lineups are confirmed). It learns from the stored vectors
  with lineups (the lineups actually played); a lineup still missing at
  prediction time is just a missing value.

`explain` gives each prediction's SHAP values (LightGBM's TreeSHAP,
`pred_contrib`), in log-odds of the uncalibrated model (Platt stays close to
the identity on MLB data, so they read as log-odds of the prediction too).
With `elo_offset` the trees only explain the correction to Elo, so Elo's own
part is added as the `elo_home_prob` entry: logit(Elo) minus its training
mean, plus whatever the trees made of that column. Contributions plus the
base value (trees' expected value + the mean Elo logit) add up to the
uncalibrated log-odds (`Explanation.log_odds`).

Training:

- Sample weights fall with season age: `season_decay ** (last - season)`,
  the most recent training season weighing 1. `season` is a feature too.
- The last `calibration_share` of the training games (by time) is held out.
  A first booster trains on the rest, early-stopping on the held-out chunk
  (this picks the number of rounds). Its raw predictions on the chunk choose
  the calibration: Platt (logistic on the logit) or isotonic, whichever has
  the lowest log-loss in a two-fold split of the chunk (fit on one half,
  score on the other, both ways); the winner is then fit on the whole chunk.
  Both are guarded against small chunks, where a free calibration fits noise
  and undoes a good booster: Platt's slope and intercept are shrunk toward
  the identity (an L2 prior worth `PLATT_PRIOR_GAMES` games, negligible on
  thousands of MLB games), and isotonic is only a candidate from
  `MIN_ISOTONIC_GAMES` games up (it overfits below ~1000, see scikit-learn's
  calibration guide).
  The test season is never seen: only `fit`'s history is used. (On MLB data
  Platt wins and stays close to the identity: with the Elo offset and the
  log-loss objective the trees come out nearly calibrated already.)
- With `elo_offset` (default) the trees start from the logit of the
  `elo_home_prob` feature and learn corrections to it (LightGBM init_score).
- The final booster trains on every training game with that many rounds,
  and its predictions pass through the calibration.

Like Elo, the model refuses a history older than the results it learned
from (a simulation must use a version trained before the simulated day).
"""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar, Self

import lightgbm as lgb
import numpy as np
import pyarrow as pa
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

from mlb_predictor.evaluation import reference_time
from mlb_predictor.feature_catalog import FEATURE_NAMES, TEAM_FEATURES
from mlb_predictor.features import FeatureRequest, compute_features
from mlb_predictor.model import Game, History
from mlb_predictor.store import Store

EPSILON = 1e-6
CALIBRATIONS = ("platt", "isotonic")
PLATT_PRIOR_GAMES = 100.0
MIN_ISOTONIC_GAMES = 1000


@dataclass(frozen=True)
class Explanation:
    """One prediction's SHAP values: (feature, value) pairs in log-odds,
    largest |value| first, every column of the booster that made it plus
    `elo_home_prob` (see the module's docstring); `base` + the values =
    `log_odds`, the uncalibrated log-odds of a home win."""

    base: float
    contributions: tuple[tuple[str, float], ...]

    @property
    def log_odds(self) -> float:
        return self.base + sum(value for _, value in self.contributions)


@dataclass
class _Booster:
    """One trained booster and its calibration (morning or final)."""

    booster: lgb.Booster
    calibration: dict[str, Any]

    def dump(self) -> dict[str, Any]:
        return {"booster": self.booster.model_to_string(), "calibration": self.calibration}

    @classmethod
    def load(cls, data: Mapping[str, Any]) -> "_Booster":
        return cls(lgb.Booster(model_str=data["booster"]), data["calibration"])


class LightGbm:
    kind: ClassVar[str] = "lightgbm"
    uses_store: ClassVar[bool] = True

    def __init__(
        self,
        store: Store | None = None,
        *,
        season_decay: float = 0.8,
        calibration_share: float = 0.15,
        learning_rate: float = 0.02,
        num_leaves: int = 4,
        min_data_in_leaf: int = 200,
        feature_fraction: float = 0.7,
        lambda_l2: float = 10.0,
        max_rounds: int = 1000,
        seed: int = 13,
        elo_offset: bool = True,
    ) -> None:
        self.store = store
        self.season_decay = float(season_decay)
        self.calibration_share = float(calibration_share)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.min_data_in_leaf = int(min_data_in_leaf)
        self.feature_fraction = float(feature_fraction)
        self.lambda_l2 = float(lambda_l2)
        self.max_rounds = int(max_rounds)
        self.seed = int(seed)
        self.elo_offset = bool(elo_offset)
        # Keyed by with_lineups: False = morning booster, True = final booster.
        self._boosters: dict[bool, _Booster] = {}
        self._elo_logit_mean = 0.0
        self._learned_until: datetime | None = None
        self._features = _FeatureSource(store) if store is not None else None

    def params(self) -> dict[str, Any]:
        return {
            "season_decay": self.season_decay,
            "calibration_share": self.calibration_share,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "lambda_l2": self.lambda_l2,
            "max_rounds": self.max_rounds,
            "seed": self.seed,
            "elo_offset": self.elo_offset,
        }

    @property
    def calibration(self) -> str:
        """The morning booster's calibration chosen in `fit`: platt or
        isotonic (none only when the held-out chunk is too small to fit one)."""
        return self._fitted(False).calibration["method"]

    def fit(self, history: History) -> None:
        games = sorted(history.games, key=lambda g: (reference_time(g), g.game_pk))
        if not games:
            raise ValueError("LightGBM needs at least one result to learn from")
        y = np.array([float(bool(g.home_win)) for g in games])
        last = max(g.season for g in games)
        w = np.array([self.season_decay ** (last - g.season) for g in games])
        cut = len(games) - max(1, round(len(games) * self.calibration_share))
        if cut < 1:
            raise ValueError("too few results to hold out a calibration chunk")

        requests = [(g, reference_time(g)) for g in games]
        boosters = {}
        for with_lineups in (False, True):
            x = self._source().matrix(requests, with_lineups=with_lineups)
            names = _columns(with_lineups)
            first = self._train(
                x[:cut], y[:cut], w[:cut], self.max_rounds, names, valid=(x[cut:], y[cut:])
            )
            rounds = first.best_iteration or first.current_iteration()
            calibration = _choose_calibration(self._raw(first, x[cut:]), y[cut:])
            boosters[with_lineups] = _Booster(self._train(x, y, w, rounds, names), calibration)
            if not with_lineups:
                offset = self._offset(x)
                self._elo_logit_mean = 0.0 if offset is None else float(np.mean(offset))
        self._boosters = boosters
        self._learned_until = history.as_of

    def predict(
        self, games: Sequence[Game], history: History, *, with_lineups: bool = False
    ) -> list[float]:
        """P(home win) of each game at `history.as_of`. `with_lineups`: the
        lineups stored with the games are confirmed and may be used (final
        predictions); the final booster is used then."""
        booster, x = self._prepare(games, history, with_lineups)
        if x is None:
            return []
        raw = self._raw(booster.booster, x)
        return [float(p) for p in _calibrate(booster.calibration, raw)]

    def explain(
        self, games: Sequence[Game], history: History, *, with_lineups: bool = False
    ) -> list[Explanation]:
        """The SHAP values behind `predict(games, history, with_lineups=...)`."""
        booster, x = self._prepare(games, history, with_lineups)
        if x is None:
            return []
        names = _columns(with_lineups and True in self._boosters)
        contrib = booster.booster.predict(x, pred_contrib=True)
        offset = self._offset(x)
        explanations = []
        for i, row in enumerate(contrib):
            values = dict(zip(names, (float(v) for v in row[:-1]), strict=True))
            base = float(row[-1])
            if offset is not None:
                values["elo_home_prob"] += float(offset[i]) - self._elo_logit_mean
                base += self._elo_logit_mean
            ranked = sorted(values.items(), key=lambda kv: (-abs(kv[1]), names.index(kv[0])))
            explanations.append(Explanation(base, tuple(ranked)))
        return explanations

    def dump_state(self) -> str:
        if not self._boosters:
            raise ValueError("model not trained")
        return json.dumps(
            {
                "boosters": {
                    ("final" if lineups else "morning"): b.dump()
                    for lineups, b in self._boosters.items()
                },
                "elo_logit_mean": self._elo_logit_mean,
                "learned_until": self._learned_until.isoformat() if self._learned_until else None,
            }
        )

    @classmethod
    def load(cls, params: Mapping[str, Any], state: str, store: Store | None = None) -> Self:
        model = cls(store, **params)
        data = json.loads(state)
        if "boosters" in data:
            model._boosters = {
                name == "final": _Booster.load(b) for name, b in data["boosters"].items()
            }
        else:  # versions from before the final booster: morning only
            model._boosters = {False: _Booster.load(data)}
        model._elo_logit_mean = float(data.get("elo_logit_mean", 0.0))
        until = data["learned_until"]
        model._learned_until = datetime.fromisoformat(until) if until else None
        return model

    def _fitted(self, with_lineups: bool) -> _Booster:
        if not self._boosters:
            raise ValueError("model not trained")
        return self._boosters.get(with_lineups) or self._boosters[False]

    def _prepare(
        self, games: Sequence[Game], history: History, with_lineups: bool
    ) -> tuple[_Booster, np.ndarray | None]:
        booster = self._fitted(with_lineups)
        as_of = history.as_of
        if as_of is None:
            raise ValueError("predict needs a history with a reference time")
        if self._learned_until is not None and as_of < self._learned_until:
            raise ValueError(
                f"model already learned results known up to {self._learned_until}, "
                f"after this history's as_of {as_of}"
            )
        if not games:
            return booster, None
        lineups = with_lineups and True in self._boosters
        return booster, self._source().matrix([(g, as_of) for g in games], with_lineups=lineups)

    def _source(self) -> "_FeatureSource":
        if self._features is None:
            raise ValueError("LightGBM needs a Store to read features from")
        return self._features

    def _offset(self, x: np.ndarray) -> np.ndarray | None:
        """With `elo_offset`, trees start from Elo's logit and learn corrections."""
        if not self.elo_offset:
            return None
        return _logit(np.nan_to_num(x[:, _ELO_COLUMN], nan=0.5))

    def _raw(self, booster: lgb.Booster, x: np.ndarray) -> np.ndarray:
        """Uncalibrated P(home win)."""
        offset = self._offset(x)
        if offset is None:
            return booster.predict(x)
        return 1.0 / (1.0 + np.exp(-(booster.predict(x, raw_score=True) + offset)))

    def _train(self, x, y, w, rounds: int, names: Sequence[str], valid=None) -> lgb.Booster:
        params = {
            "objective": "binary",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "lambda_l2": self.lambda_l2,
            "seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 4,
            "verbose": -1,
        }
        train = lgb.Dataset(x, y, weight=w, init_score=self._offset(x), feature_name=list(names))
        callbacks, valid_sets = [], []
        if valid is not None and len(valid[1]):
            valid_sets = [
                lgb.Dataset(valid[0], valid[1], init_score=self._offset(valid[0]), reference=train)
            ]
            callbacks = [lgb.early_stopping(100, verbose=False)]
        return lgb.train(params, train, rounds, valid_sets=valid_sets, callbacks=callbacks)


# The columns the trees see: the features (the morning booster: all but the
# lineup ones), then every home/away pair as home - away.
def _model_columns(with_lineups: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    def kept(name: str) -> bool:
        return with_lineups or "lineup_" not in name

    return tuple(filter(kept, FEATURE_NAMES)), tuple(filter(kept, TEAM_FEATURES))


_LAYOUT = {lineups: _model_columns(lineups) for lineups in (False, True)}
MODEL_FEATURES: tuple[str, ...] = (
    *_LAYOUT[False][0],
    *(f"diff_{name}" for name in _LAYOUT[False][1]),
)
FINAL_FEATURES: tuple[str, ...] = (
    *_LAYOUT[True][0],
    *(f"diff_{name}" for name in _LAYOUT[True][1]),
)
_ELO_COLUMN = MODEL_FEATURES.index("elo_home_prob")
assert FINAL_FEATURES.index("elo_home_prob") == _ELO_COLUMN


def _columns(with_lineups: bool) -> tuple[str, ...]:
    return FINAL_FEATURES if with_lineups else MODEL_FEATURES


class _FeatureSource:
    """Feature vectors from the store: stored rows when there is one for the
    game at that exact instant (stored rows carry the lineups; the morning
    layout drops those columns), computed otherwise. Stored rows are read one
    season at a time and kept; the last computed batch is remembered, so
    `predict` then `explain` on the same games computes them once."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self._stored: dict[tuple[int, datetime], dict[str, Any]] = {}
        self._loaded: set[int] = set()
        self._last_computed: tuple[tuple, list[dict[str, Any]]] | None = None

    def matrix(
        self, requests: Sequence[tuple[Game, datetime]], *, with_lineups: bool
    ) -> np.ndarray:
        self._load({g.season for g, _ in requests} - self._loaded)
        rows: list[dict[str, Any] | None] = [
            self._stored.get((g.game_pk, as_of)) for g, as_of in requests
        ]
        missing = [i for i, row in enumerate(rows) if row is None]
        if missing:
            wanted = [
                FeatureRequest(requests[i][0].game_pk, requests[i][1], with_lineups)
                for i in missing
            ]
            key = tuple(wanted)
            if self._last_computed is None or self._last_computed[0] != key:
                self._last_computed = (key, compute_features(self.store, wanted).to_pylist())
            for i, row in zip(missing, self._last_computed[1], strict=True):
                rows[i] = row
        return np.array(
            [_vector(row, with_lineups) for row in rows if row is not None], dtype=np.float64
        )

    def _load(self, seasons: set[int]) -> None:
        if not seasons:
            return
        columns = ", ".join(FEATURE_NAMES)
        listed = ", ".join(str(int(s)) for s in sorted(seasons))
        with self.store.connect() as con:
            table: pa.Table = con.sql(
                f"SELECT game_pk, as_of, {columns} FROM features "
                f"WHERE with_lineups AND season IN ({listed})"
            ).to_arrow_table()
        for row in table.to_pylist():
            self._stored[(row["game_pk"], row["as_of"])] = row
        self._loaded |= seasons


def _vector(row: Mapping[str, Any], with_lineups: bool) -> list[float]:
    def value(name: str) -> float:
        v = row.get(name)
        return math.nan if v is None else float(v)

    names, pairs = _LAYOUT[with_lineups]
    base = [value(n) for n in names]
    diffs = [value(f"home_{n}") - value(f"away_{n}") for n in pairs]
    return base + diffs


def _choose_calibration(raw: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if len(y) < 20 or len(set(y)) < 2:
        return {"method": "none"}
    half = len(y) // 2
    folds = [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]
    losses = {}
    candidates = [m for m in CALIBRATIONS if m != "isotonic" or half >= MIN_ISOTONIC_GAMES]
    for method in candidates:
        total = 0.0
        for fit_on, score_on in folds:
            if len(set(y[fit_on])) < 2:
                total = math.inf
                break
            calibration = _fit_calibration(method, raw[fit_on], y[fit_on])
            total += _log_loss(_calibrate(calibration, raw[score_on]), y[score_on])
        losses[method] = total
    best = min(candidates, key=lambda m: losses[m])
    return _fit_calibration(best, raw, y) | {"cv_log_loss": {m: losses[m] / 2 for m in losses}}


def _fit_calibration(method: str, raw: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if method == "platt":
        a, b = _fit_platt(_logit(raw), y)
        return {"method": "platt", "a": a, "b": b}
    if method == "isotonic":
        fit = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(raw, y)
        return {
            "method": "isotonic",
            "x": [float(v) for v in fit.X_thresholds_],
            "y": [float(v) for v in fit.y_thresholds_],
        }
    return {"method": "none"}


def _fit_platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """P = sigmoid(a z + b) by maximum likelihood, with a Gaussian prior on
    (a, b) centred on the identity (1, 0) worth `PLATT_PRIOR_GAMES` games."""

    def loss(ab: np.ndarray) -> float:
        t = ab[0] * z + ab[1]
        nll = float(np.sum(np.logaddexp(0.0, t) - y * t))
        return nll + PLATT_PRIOR_GAMES / 2 * ((ab[0] - 1.0) ** 2 + ab[1] ** 2)

    a, b = minimize(loss, np.array([1.0, 0.0]), method="BFGS").x
    return float(a), float(b)


def _calibrate(calibration: Mapping[str, Any], raw: np.ndarray) -> np.ndarray:
    method = calibration["method"]
    if method == "platt":
        z = calibration["a"] * _logit(raw) + calibration["b"]
        return 1.0 / (1.0 + np.exp(-z))
    if method == "isotonic":
        return np.interp(raw, calibration["x"], calibration["y"])
    return np.asarray(raw, dtype=np.float64)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPSILON, 1 - EPSILON)
    return np.log(p / (1 - p))


def _log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
