"""MLB data source: what the rest of the app knows about MLB, behind one interface.

`MlbDataSource` is the seam. `StatsApiSource` implements it over the MLB Stats
API through a `Transport` (`mlb_predictor.statsapi`): `StatsApiSource.live()`
talks to statsapi.mlb.com, `StatsApiSource.replay(dir)` serves recorded answers.

Later additions (probable pitchers, lineups, player stats, bullpen usage) are
new methods on the protocol, parsed here the same way.
"""

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Protocol

from mlb_predictor.statsapi import HttpTransport, ReplayTransport, Transport

# Regular season and the four postseason rounds (Wild Card, Division Series,
# League Championship Series, World Series). Everything else - Spring Training
# (S), exhibitions (E), the All-Star Game (A), intrasquad (I) - is left out.
ELIGIBLE_GAME_TYPES = frozenset({"R", "F", "D", "L", "W"})


@dataclass(frozen=True)
class Team:
    team_id: int
    name: str


@dataclass(frozen=True)
class Game:
    """One scheduled MLB game as listed on its game day."""

    game_pk: int
    season: int
    game_type: str
    official_date: date
    start_time: datetime  # UTC; a placeholder time when the start is TBD
    status: str  # abstractGameState: Preview, Live or Final
    status_code: str  # codedGameState: S, P, I, F, D (postponed), C (cancelled), ...
    detailed_state: str  # e.g. Scheduled, Final, Postponed, Completed Early
    away_team: Team
    home_team: Team
    away_score: int | None
    home_score: int | None
    home_win: bool | None  # set once the game has a winner
    venue_id: int
    venue_name: str
    double_header: str  # N (no), S (split, separate admission), Y (traditional)
    game_number: int  # 1 or 2 within a doubleheader
    day_night: str
    scheduled_innings: int

    @property
    def is_eligible(self) -> bool:
        """Regular season or postseason: the games we predict."""
        return self.game_type in ELIGIBLE_GAME_TYPES


class MlbDataSource(Protocol):
    def games_on(self, day: date) -> list[Game]:
        """Every MLB game whose official date is `day`, of any game type."""
        ...


_SCHEDULE_FIELDS = ",".join(
    [
        "dates", "date", "games", "gamePk", "gameType", "season", "gameDate", "officialDate",
        "status", "abstractGameState", "codedGameState", "detailedState",
        "teams", "away", "home", "team", "id", "name", "score", "isWinner",
        "venue", "doubleHeader", "gameNumber", "dayNight", "scheduledInnings",
    ]
)  # fmt: skip


class StatsApiSource:
    """`MlbDataSource` over the MLB Stats API."""

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    @classmethod
    def live(cls) -> "StatsApiSource":
        return cls(HttpTransport())

    @classmethod
    def replay(cls, fixtures_dir: Path | str) -> "StatsApiSource":
        return cls(ReplayTransport(fixtures_dir))

    def games_on(self, day: date) -> list[Game]:
        payload = self._transport.get(
            "/v1/schedule",
            {"sportId": 1, "date": day.isoformat(), "fields": _SCHEDULE_FIELDS},
        )
        games = (_parse_game(g) for d in payload.get("dates", []) for g in d["games"])
        # A postponed game stays in its original day's listing, but once it is
        # rescheduled its officialDate moves to the new day, where it is listed
        # again under the same gamePk. Keep it only on the day it belongs to.
        return [g for g in games if g.official_date == day]


def _parse_game(raw: dict[str, Any]) -> Game:
    away, home = raw["teams"]["away"], raw["teams"]["home"]
    return Game(
        game_pk=raw["gamePk"],
        season=int(raw["season"]),
        game_type=raw["gameType"],
        official_date=date.fromisoformat(raw["officialDate"]),
        start_time=datetime.fromisoformat(raw["gameDate"]),
        status=raw["status"]["abstractGameState"],
        status_code=raw["status"]["codedGameState"],
        detailed_state=raw["status"]["detailedState"],
        away_team=Team(away["team"]["id"], away["team"]["name"]),
        home_team=Team(home["team"]["id"], home["team"]["name"]),
        away_score=away.get("score"),
        home_score=home.get("score"),
        home_win=home.get("isWinner"),
        venue_id=raw["venue"]["id"],
        venue_name=raw["venue"]["name"],
        double_header=raw["doubleHeader"],
        game_number=raw["gameNumber"],
        day_night=raw["dayNight"],
        scheduled_innings=raw["scheduledInnings"],
    )
