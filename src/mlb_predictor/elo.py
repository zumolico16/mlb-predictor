"""Team Elo with home advantage: the baseline to beat.

P(home) = 1 / (1 + 10^(-(R_home + home_advantage - R_away) / 400)). After each
result both ratings move by k * (result - P) (times `postseason_k_factor` in
the postseason). Every team starts at 1500; at each new season ratings move
`season_regression` of the way back to 1500 (once per season boundary). Games
without a result (ties, cancellations) change nothing; see `model.History`.

Elo learns online: `predict` first learns every result in the history it has
not seen yet, so in a walk-forward test season each day's predictions use all
games finished before that day, and nothing after.
"""

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, ClassVar, Self

from mlb_predictor.model import Game, History

MEAN_RATING = 1500.0
POSTSEASON = frozenset({"F", "D", "L", "W"})


class Elo:
    kind: ClassVar[str] = "elo"

    def __init__(
        self,
        k: float = 5.0,
        home_advantage: float = 24.0,
        season_regression: float = 0.25,
        postseason_k_factor: float = 1.0,
    ) -> None:
        self.k = k
        self.home_advantage = home_advantage
        self.season_regression = season_regression
        self.postseason_k_factor = postseason_k_factor
        self._ratings: dict[int, float] = {}
        self._season: int | None = None
        self._learned_until: datetime | None = None

    def params(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "home_advantage": self.home_advantage,
            "season_regression": self.season_regression,
            "postseason_k_factor": self.postseason_k_factor,
        }

    def fit(self, history: History) -> None:
        self._ratings, self._season, self._learned_until = {}, None, None
        self._learn(history)

    def predict(self, games: Sequence[Game], history: History) -> list[float]:
        self._learn(history)
        return [self._home_win_probability(g) for g in games]

    def ratings(self, season: int | None = None) -> dict[int, float]:
        """Current ratings, as they would stand at the start of `season`."""
        shrink = self._shrink_to(season) if season is not None else 1.0
        return {team: MEAN_RATING + (r - MEAN_RATING) * shrink for team, r in self._ratings.items()}

    def dump_state(self) -> str:
        return json.dumps(
            {
                "ratings": {str(team): r for team, r in sorted(self._ratings.items())},
                "season": self._season,
                "learned_until": self._learned_until.isoformat() if self._learned_until else None,
            }
        )

    @classmethod
    def load(cls, params: Mapping[str, Any], state: str) -> Self:
        model = cls(**params)
        data = json.loads(state)
        model._ratings = {int(team): r for team, r in data["ratings"].items()}
        model._season = data["season"]
        until = data["learned_until"]
        model._learned_until = datetime.fromisoformat(until) if until else None
        return model

    def _learn(self, history: History) -> None:
        if history.as_of is None:
            return
        if self._learned_until is not None and history.as_of < self._learned_until:
            raise ValueError(
                f"model already learned results known up to {self._learned_until}, "
                f"after this history's as_of {history.as_of}"
            )
        for game in history.after(self._learned_until):
            self._update(game)
        self._learned_until = history.as_of

    def _update(self, game: Game) -> None:
        if self._season is None or game.season > self._season:
            self._ratings = self.ratings(game.season)
            self._season = game.season
        p = self._home_win_probability(game)
        k = self.k * (self.postseason_k_factor if game.game_type in POSTSEASON else 1.0)
        change = k * (float(bool(game.home_win)) - p)
        home, away = game.home_team_id, game.away_team_id
        self._ratings[home] = self._ratings.get(home, MEAN_RATING) + change
        self._ratings[away] = self._ratings.get(away, MEAN_RATING) - change

    def _home_win_probability(self, game: Game) -> float:
        shrink = self._shrink_to(game.season)
        home = (
            MEAN_RATING + (self._ratings.get(game.home_team_id, MEAN_RATING) - MEAN_RATING) * shrink
        )
        away = (
            MEAN_RATING + (self._ratings.get(game.away_team_id, MEAN_RATING) - MEAN_RATING) * shrink
        )
        return 1.0 / (1.0 + 10.0 ** (-(home + self.home_advantage - away) / 400.0))

    def _shrink_to(self, season: int) -> float:
        if self._season is None or season <= self._season:
            return 1.0
        return (1.0 - self.season_regression) ** (season - self._season)
