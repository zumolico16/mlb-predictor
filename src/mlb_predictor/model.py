"""The common model interface: train on past games, predict home-win chances.

A `Game` is the slice of a stored game row that models and evaluation need.
A `History` is the set of results known at a reference time (`as_of`): every
model sees the past only through it, so nothing after `as_of` can leak in.

When is a result known? Results are recorded by the 04:00 ET night run, so a
game's result counts as known from 04:00 ET of the day after it finished
(`Game.result_known_at`): the day after its official date, or after the day it
was resumed if it was suspended. Games of the same day (doubleheaders) never
see each other. Ties (game 449244, home_win NULL), cancelled and unplayed
games have no result and never enter a History.

`WinModel` is what Elo implements now and LightGBM later:

- `fit(history)` learns from every result in `history` (training set).
- `predict(games, history)` gives P(home win) for each game, using only the
  results in `history` (those known at the reference time `history.as_of`).
  A model may keep learning from results in `history` it did not see in
  `fit` (Elo does: online updating), but must refuse a history older than
  results it already learned from.
- `params()`, `dump_state()` and `WinModel.load(params, state)` let a trained
  model be stored and restored (see `registry`).
"""

import bisect
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, ClassVar, Protocol, Self

from mlb_predictor.clock import ET
from mlb_predictor.store import Store

RESULTS_RECORDED_AT = time(4, 0)  # ET, the morning after the game


@dataclass(frozen=True)
class Game:
    game_pk: int
    season: int
    game_type: str  # R regular; F, D, L, W postseason rounds
    official_date: date
    start_time: datetime
    home_team_id: int
    away_team_id: int
    home_win: bool | None  # None: not played, cancelled or tied
    resumed_on: date | None = None  # suspended games finish on this day

    @property
    def result_known_at(self) -> datetime:
        finished = self.resumed_on or self.official_date
        return datetime.combine(finished + timedelta(days=1), RESULTS_RECORDED_AT, ET)

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Self:
        return cls(**{name: row[name] for name in cls.__dataclass_fields__})


class History:
    """Results known at `as_of`, oldest first. Narrowing with `until` is cheap
    (the views share one sorted list), so evaluation can slice per day."""

    def __init__(self, games: Iterable[Game]) -> None:
        results = sorted(
            (g for g in games if g.home_win is not None),
            key=lambda g: (g.result_known_at, g.start_time, g.game_pk),
        )
        self._games = tuple(results)
        self._known_at = [g.result_known_at for g in results]
        self._end = len(results)
        self.as_of: datetime | None = results[-1].result_known_at if results else None

    def until(self, as_of: datetime) -> "History":
        """The results of this history already known at `as_of`."""
        view = object.__new__(History)
        view._games, view._known_at, view._end = self._games, self._known_at, self._end
        view._narrow(as_of)
        return view

    def after(self, instant: datetime | None) -> Sequence[Game]:
        """Results that became known after `instant` (all if None), oldest first."""
        start = 0 if instant is None else bisect.bisect_right(self._known_at, instant, 0, self._end)
        return self._games[start : self._end]

    @property
    def games(self) -> Sequence[Game]:
        return self._games[: self._end]

    def __len__(self) -> int:
        return self._end

    def _narrow(self, as_of: datetime) -> None:
        if as_of.tzinfo is None:
            raise ValueError("as_of must carry a timezone")
        self._end = bisect.bisect_right(self._known_at, as_of, 0, self._end)
        self.as_of = as_of


class WinModel(Protocol):
    kind: ClassVar[str]

    def params(self) -> dict[str, Any]: ...

    def fit(self, history: History) -> None: ...

    def predict(self, games: Sequence[Game], history: History) -> list[float]: ...

    def dump_state(self) -> str: ...

    @classmethod
    def load(cls, params: Mapping[str, Any], state: str) -> Self: ...


def load_games(store: Store, last_season: int | None = None) -> list[Game]:
    """Every stored game (up to `last_season`), as model `Game`s."""
    columns = ", ".join(Game.__dataclass_fields__)
    sql = f"SELECT {columns} FROM games"
    params: list[Any] = []
    if last_season is not None:
        sql += " WHERE season <= ?"
        params.append(last_season)
    return [
        Game.from_row(row) for row in store.query(sql + " ORDER BY start_time, game_pk", params)
    ]
