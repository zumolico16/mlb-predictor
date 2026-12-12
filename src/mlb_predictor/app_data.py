"""What the Streamlit app shows, read from the store (never computed there).

The app pages only call this module: it turns store rows into small view
objects (`GameCard`, `DayState`) and holds the rules the pages share (which
prediction is shown, hit or miss, off-season). Read-only: nothing here writes.

Simulation: every prediction of the 2026 season was made by the 2026 replay
(`simulation`, made_at = the simulated instant), not by live runs, which
start with the 2027 season (`SIMULATED_SEASONS`).
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from mlb_predictor.metrics import favourite, favourite_won
from mlb_predictor.store import Store

# Seasons whose predictions come from the replay simulation, not live runs.
SIMULATED_SEASONS = frozenset({2026})

# Opening Days announced but maybe not in the store yet (MLB schedule).
KNOWN_OPENING_DAYS = {2027: date(2027, 3, 25)}

# Postponed (D) and cancelled (C) games are not played on their listed day.
POSTPONED, CANCELLED = "D", "C"

# In season, a stretch with no game longer than this means the season is over.
LONGEST_BREAK = timedelta(days=7)


@dataclass(frozen=True)
class TeamLine:
    team_id: int
    name: str
    starter: str | None  # the probable (or actual) starter; None while TBD
    p_win: float | None  # None: no prediction
    score: int | None


@dataclass(frozen=True)
class GameCard:
    game_pk: int
    official_date: date
    start_time: datetime  # UTC
    game_type: str  # R regular season; F, D, L, W postseason rounds
    status: str  # Preview, Live, Final
    status_code: str
    detailed_state: str
    double_header: str  # N, S (split), Y (traditional)
    game_number: int
    venue: str
    away: TeamLine
    home: TeamLine
    prediction_kind: str | None  # final if there is one, else morning; None: none
    low_confidence: bool
    model_version: str | None
    home_win: bool | None

    @property
    def postponed(self) -> bool:
        return self.status_code == POSTPONED

    @property
    def cancelled(self) -> bool:
        return self.status_code == CANCELLED

    @property
    def favourite(self) -> str | None:
        """The side the shown prediction favours (home at exactly 50%)."""
        return None if self.home.p_win is None else favourite(self.home.p_win)

    @property
    def hit(self) -> bool | None:
        """Whether the favourite won; None until there is a winner and a prediction."""
        if self.home_win is None or self.home.p_win is None:
            return None
        return favourite_won(self.home.p_win, self.home_win)


@dataclass(frozen=True)
class DayState:
    day: date
    in_season: bool
    next_game_day: date | None  # in season, a day without games: the next one known
    opening_day: date | None  # off-season: the next Opening Day, if known


def games_on(store: Store, day: date) -> list[GameCard]:
    """The games of game day `day` (ET), in start order, each with the
    prediction shown for it: the final one if made, else the morning one."""
    rows = store.query(
        """
        WITH shown AS (
            SELECT * FROM predictions WHERE official_date = ?
            QUALIFY row_number() OVER (
                PARTITION BY game_pk ORDER BY kind = 'final' DESC) = 1
        )
        SELECT g.*, ta.name AS away_name, th.name AS home_name,
            pa.full_name AS away_starter, ph.full_name AS home_starter,
            s.kind, s.p_home, s.p_away, s.low_confidence, s.model_version
        FROM games g
        LEFT JOIN teams ta ON ta.team_id = g.away_team_id
        LEFT JOIN teams th ON th.team_id = g.home_team_id
        LEFT JOIN shown s USING (game_pk)
        LEFT JOIN players pa
            ON pa.player_id = coalesce(s.away_pitcher_id, g.away_starter_id)
        LEFT JOIN players ph
            ON ph.player_id = coalesce(s.home_pitcher_id, g.home_starter_id)
        WHERE g.official_date = ?
        ORDER BY g.start_time, g.game_number, g.game_pk
        """,
        [day, day],
    )
    return [_card(r) for r in rows]


def _card(r: dict) -> GameCard:
    def side(name: str) -> TeamLine:
        return TeamLine(
            team_id=r[f"{name}_team_id"],
            name=r[f"{name}_name"] or str(r[f"{name}_team_id"]),
            starter=r[f"{name}_starter"],
            p_win=r[f"p_{name}"],
            score=r[f"{name}_score"],
        )

    return GameCard(
        game_pk=r["game_pk"],
        official_date=r["official_date"],
        start_time=r["start_time"],
        game_type=r["game_type"],
        status=r["status"],
        status_code=r["status_code"],
        detailed_state=r["detailed_state"],
        double_header=r["double_header"],
        game_number=r["game_number"],
        venue=r["venue_name"],
        away=side("away"),
        home=side("home"),
        prediction_kind=r["kind"],
        low_confidence=bool(r["low_confidence"]),
        model_version=r["model_version"],
        home_win=r["home_win"],
    )


def day_state(
    store: Store, day: date, *, known_opening_days: dict[int, date] = KNOWN_OPENING_DAYS
) -> DayState:
    """Whether `day` falls in a season, from the games stored around it.

    A day with games is in season. Without games, it is an off day in season
    (the All-Star break, a gap between postseason rounds) when its season
    already had games, the World Series is not over and either a later game
    of the season is stored or the last game is at most `LONGEST_BREAK` ago
    (live runs store each day's games on the day). Otherwise it is the
    off-season, and the next Opening Day is the first stored regular-season
    game after `day`, else the announced date in `known_opening_days`."""
    (row,) = store.query(
        """
        SELECT
            count(*) FILTER (official_date = $day) AS today,
            max(official_date) FILTER (official_date < $day) AS last_before,
            min(official_date) FILTER (official_date > $day) AS first_after,
            bool_or(game_type = 'W' AND home_win IS NOT NULL AND official_date < $day)
                AS series_played
        FROM games WHERE season = year($day)
        """.replace("$day", "$1::DATE"),
        [day],
    )
    if row["today"]:
        return DayState(day, in_season=True, next_game_day=None, opening_day=None)
    started, after = row["last_before"], row["first_after"]
    season_going = started is not None and not row["series_played"]
    if season_going and (after is not None or day - started <= LONGEST_BREAK):
        return DayState(day, in_season=True, next_game_day=after, opening_day=None)
    return DayState(
        day,
        in_season=False,
        next_game_day=None,
        opening_day=_opening_day(store, day, known_opening_days),
    )


def _opening_day(store: Store, day: date, known: dict[int, date]) -> date | None:
    (row,) = store.query(
        "SELECT min(official_date) AS first FROM games WHERE official_date > ? AND game_type = 'R'",
        [day],
    )
    announced = [d for d in known.values() if d > day]
    candidates = [d for d in (row["first"], min(announced, default=None)) if d is not None]
    return min(candidates, default=None)
