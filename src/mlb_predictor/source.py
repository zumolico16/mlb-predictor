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
class Player:
    player_id: int
    full_name: str


@dataclass(frozen=True)
class LineupSpot:
    """One batter of a team's published starting lineup."""

    slot: int  # 1..9, the batting order
    player: Player
    position: str  # as the lineup lists it (DH, C, 1B, ..., P)


@dataclass(frozen=True)
class Game:
    """One scheduled MLB game as listed on its game day."""

    game_pk: int
    season: int
    game_type: str
    official_date: date
    start_time: datetime  # UTC, first pitch; a placeholder time when the start is TBD
    status: str  # abstractGameState: Preview, Live or Final
    status_code: str  # codedGameState: S, P, I, F, D (postponed), C (cancelled), ...
    detailed_state: str  # e.g. Scheduled, Final, Postponed, Cancelled, Completed Early
    status_reason: str | None  # why it was postponed, cancelled, suspended...: Rain, ...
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
    # The probable starters before the game; once it is played the API names
    # the pitchers who actually started (openers included). None while TBD.
    away_starter: Player | None
    home_starter: Player | None
    rescheduled_from_date: date | None  # a makeup: the day it was first scheduled
    resumed_on: date | None  # a suspended game: the day it is (to be) finished
    # Starting lineups, once the team has published (confirmed) one: before
    # that, None. Stays available after the game.
    away_lineup: tuple[LineupSpot, ...] | None = None
    home_lineup: tuple[LineupSpot, ...] | None = None

    @property
    def is_eligible(self) -> bool:
        """Regular season or postseason: the games we predict."""
        return self.game_type in ELIGIBLE_GAME_TYPES

    @property
    def season_2020(self) -> bool:
        """The pandemic season: 60 games, regional schedule, no fans, universal
        DH, runner on second in extra innings, 7-inning doubleheaders."""
        return self.season == 2020

    @property
    def rules_2023(self) -> bool:
        """Played under the 2023 rule changes: pitch clock, shift ban, bigger
        bases, limited pickoffs."""
        return self.season >= 2023


@dataclass(frozen=True)
class PitcherAppearance:
    """One pitcher's line in one game."""

    side: str  # away | home
    team_id: int
    player: Player
    sequence: int  # 1 for the starter, then in the order they came in
    outs: int | None  # outs recorded: innings pitched x 3
    batters_faced: int | None
    pitches: int | None
    strikes: int | None
    hits: int | None
    runs: int | None
    earned_runs: int | None
    walks: int | None
    intentional_walks: int | None
    strikeouts: int | None
    home_runs: int | None
    hit_by_pitch: int | None
    inherited_runners: int | None
    inherited_runners_scored: int | None
    win: bool
    loss: bool
    save: bool
    hold: bool
    blown_save: bool

    @property
    def is_starter(self) -> bool:
        return self.sequence == 1


@dataclass(frozen=True)
class BatterGame:
    """One batter's line in one game: every player who took a place in the
    batting order, starters and substitutes."""

    side: str
    team_id: int
    player: Player
    # 100, 200, ..., 900 for the starters; 101, 102, ... for whoever took
    # that slot later in the game (pinch hitters, defensive substitutions).
    batting_order: int
    position: str | None  # the first position he played (PH, PR for subs)
    plate_appearances: int | None
    at_bats: int | None
    runs: int | None
    hits: int | None
    doubles: int | None
    triples: int | None
    home_runs: int | None
    rbi: int | None
    walks: int | None
    intentional_walks: int | None
    strikeouts: int | None
    hit_by_pitch: int | None
    stolen_bases: int | None
    caught_stealing: int | None
    sac_flies: int | None
    sac_bunts: int | None
    grounded_into_double_play: int | None
    left_on_base: int | None

    @property
    def is_starter(self) -> bool:
        return self.batting_order % 100 == 0


@dataclass(frozen=True)
class Boxscore:
    game_pk: int
    pitchers: tuple[PitcherAppearance, ...]
    batters: tuple[BatterGame, ...]


class MlbDataSource(Protocol):
    def games_between(self, start: date, end: date) -> list[Game]:
        """The MLB games whose official date is within `start`..`end` (inclusive).
        At least every eligible game; other game types may or may not be included."""
        ...

    def boxscore(self, game_pk: int) -> Boxscore:
        """Who pitched and batted in a game, with their lines. Meant for games
        that are over; a game in progress gives its lines so far."""
        ...


_SCHEDULE_FIELDS = ",".join(
    [
        "dates", "date", "games", "gamePk", "gameType", "season", "gameDate", "officialDate",
        "status", "abstractGameState", "codedGameState", "detailedState", "reason",
        "rescheduledFromDate", "resumeGameDate", "resumedFrom", "resumedFromDate",
        "teams", "away", "home", "team", "id", "name", "score", "isWinner",
        "venue", "doubleHeader", "gameNumber", "dayNight", "scheduledInnings",
        "probablePitcher", "fullName",
        "lineups", "awayPlayers", "homePlayers", "primaryPosition", "abbreviation",
    ]
)  # fmt: skip


_BOXSCORE_STATS = {
    "pitching": {
        "outs": "outs", "batters_faced": "battersFaced", "pitches": "numberOfPitches",
        "strikes": "strikes", "hits": "hits", "runs": "runs", "earned_runs": "earnedRuns",
        "walks": "baseOnBalls", "intentional_walks": "intentionalWalks",
        "strikeouts": "strikeOuts", "home_runs": "homeRuns", "hit_by_pitch": "hitByPitch",
        "inherited_runners": "inheritedRunners",
        "inherited_runners_scored": "inheritedRunnersScored",
    },
    "batting": {
        "plate_appearances": "plateAppearances", "at_bats": "atBats", "runs": "runs",
        "hits": "hits", "doubles": "doubles", "triples": "triples", "home_runs": "homeRuns",
        "rbi": "rbi", "walks": "baseOnBalls", "intentional_walks": "intentionalWalks",
        "strikeouts": "strikeOuts", "hit_by_pitch": "hitByPitch",
        "stolen_bases": "stolenBases", "caught_stealing": "caughtStealing",
        "sac_flies": "sacFlies", "sac_bunts": "sacBunts",
        "grounded_into_double_play": "groundIntoDoublePlay", "left_on_base": "leftOnBase",
    },
}  # fmt: skip
_DECISIONS = {"win": "wins", "loss": "losses", "save": "saves", "hold": "holds",
              "blown_save": "blownSaves"}  # fmt: skip
# A full boxscore is ~170 KB; `fields` cuts it to ~60 KB (the API keeps some
# extra keys inside each player, e.g. seasonStats, whatever `fields` says).
_BOXSCORE_FIELDS = ",".join(
    ["teams", "away", "home", "team", "id", "players", "person", "fullName", "battingOrder",
     "allPositions", "abbreviation", "pitchers", "batters", "stats", "pitching", "batting",
     *_BOXSCORE_STATS["pitching"].values(), *_BOXSCORE_STATS["batting"].values(),
     *_DECISIONS.values()]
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

    def games_between(self, start: date, end: date) -> list[Game]:
        payload = self._transport.get(
            "/v1/schedule",
            {
                "sportId": 1,
                "startDate": start.isoformat(),
                "endDate": end.isoformat(),
                # Spring Training and exhibitions are never needed, and their
                # listings can be incomplete (no venue for games in Mexico).
                "gameType": ",".join(sorted(ELIGIBLE_GAME_TYPES)),
                "hydrate": "probablePitcher,lineups",
                "fields": _SCHEDULE_FIELDS,
            },
        )
        games: dict[int, Game] = {}
        for listing in payload.get("dates", []):
            for raw in listing["games"]:
                # A postponed game stays in its original day's listing, but once
                # it is rescheduled its officialDate moves to the new day, where
                # it is listed again under the same gamePk. Keep only the
                # listing on the day the game belongs to.
                if raw["officialDate"] == listing["date"]:
                    games[raw["gamePk"]] = _parse_game(raw)
                # A suspended game keeps its officialDate and is listed again on
                # the day it resumes: that listing carries its final state.
                elif "resumedFromDate" in raw and raw["gamePk"] not in games:
                    games[raw["gamePk"]] = _parse_game(raw, resumed_on=listing["date"])
        return list(games.values())

    def boxscore(self, game_pk: int) -> Boxscore:
        payload = self._transport.get(f"/v1/game/{game_pk}/boxscore", {"fields": _BOXSCORE_FIELDS})
        pitchers: list[PitcherAppearance] = []
        batters: list[BatterGame] = []
        for side in ("away", "home"):
            team = payload["teams"][side]
            team_id = team["team"]["id"]
            players = team["players"]
            for sequence, player_id in enumerate(team.get("pitchers", []), start=1):
                raw = players[f"ID{player_id}"]
                line = raw.get("stats", {}).get("pitching", {})
                pitchers.append(
                    PitcherAppearance(
                        side=side,
                        team_id=team_id,
                        player=_player(raw["person"]),
                        sequence=sequence,
                        **{k: line.get(v) for k, v in _BOXSCORE_STATS["pitching"].items()},
                        **{k: bool(line.get(v)) for k, v in _DECISIONS.items()},
                    )
                )
            for player_id in team.get("batters", []):
                raw = players[f"ID{player_id}"]
                if "battingOrder" not in raw:  # e.g. pitchers in a game with a DH
                    continue
                line = raw.get("stats", {}).get("batting", {})
                positions = raw.get("allPositions") or [{}]
                batters.append(
                    BatterGame(
                        side=side,
                        team_id=team_id,
                        player=_player(raw["person"]),
                        batting_order=int(raw["battingOrder"]),
                        position=positions[0].get("abbreviation"),
                        **{k: line.get(v) for k, v in _BOXSCORE_STATS["batting"].items()},
                    )
                )
        return Boxscore(game_pk, tuple(pitchers), tuple(batters))


def _parse_game(raw: dict[str, Any], resumed_on: str | None = None) -> Game:
    away, home = raw["teams"]["away"], raw["teams"]["home"]
    return Game(
        game_pk=raw["gamePk"],
        season=int(raw["season"]),
        game_type=raw["gameType"],
        official_date=date.fromisoformat(raw["officialDate"]),
        start_time=datetime.fromisoformat(raw.get("resumedFrom") or raw["gameDate"]),
        status=raw["status"]["abstractGameState"],
        status_code=raw["status"]["codedGameState"],
        detailed_state=raw["status"]["detailedState"],
        status_reason=raw["status"].get("reason"),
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
        away_starter=_parse_player(away.get("probablePitcher")),
        home_starter=_parse_player(home.get("probablePitcher")),
        rescheduled_from_date=_parse_date(raw.get("rescheduledFromDate")),
        resumed_on=_parse_date(resumed_on or raw.get("resumeGameDate")),
        away_lineup=_parse_lineup(raw.get("lineups", {}).get("awayPlayers")),
        home_lineup=_parse_lineup(raw.get("lineups", {}).get("homePlayers")),
    )


def _parse_lineup(raw: list[dict[str, Any]] | None) -> tuple[LineupSpot, ...] | None:
    if not raw:
        return None
    return tuple(
        LineupSpot(slot, _player(p), p["primaryPosition"]["abbreviation"])
        for slot, p in enumerate(raw, start=1)
    )


def _parse_date(raw: str | None) -> date | None:
    return None if raw is None else date.fromisoformat(raw)


def _parse_player(raw: dict[str, Any] | None) -> Player | None:
    return None if raw is None else _player(raw)


def _player(raw: dict[str, Any]) -> Player:
    return Player(raw["id"], raw["fullName"])
