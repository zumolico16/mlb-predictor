"""What the app's game detail page shows, read from the store (read-only).

One game: its teams, venue and result, the predictions made for it (morning
and final, with their largest SHAP values), the stored feature vector at the
prediction's reference time, the starters' recent outings and the bullpens'
recent work. Like `app_data`, nothing here computes a model or writes.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from mlb_predictor.bullpen import bullpen_usage, reliever_usage
from mlb_predictor.feature_catalog import GAME_FEATURES, TEAM_FEATURES
from mlb_predictor.store import Store

# Portuguese labels of the catalog's features (baseball terms stay in English).
GAME_LABELS = {
    "season": "Época",
    "is_postseason": "Jogo de postseason",
    "is_night": "Jogo noturno",
    "park_factor": "Park factor do estádio",
    "park_games": "Jogos por trás do park factor",
    "home_venue_games_365d": "Jogos da equipa da casa neste estádio (365 dias)",
    "elo_home_prob": "Probabilidade Elo de vitória da casa",
}
TEAM_LABELS = {
    "sp_known": "Lançador anunciado",
    "sp_is_opener": "Lançador é opener",
    "sp_season_ip": "IP do lançador (época)",
    "sp_season_ra9": "RA9 do lançador (época)",
    "sp_season_fip": "FIP do lançador (época)",
    "sp_season_k_bb_pct": "K-BB% do lançador (época)",
    "sp_prev_ip": "IP do lançador (época anterior)",
    "sp_prev_ra9": "RA9 do lançador (época anterior)",
    "sp_prev_fip": "FIP do lançador (época anterior)",
    "sp_prev_k_bb_pct": "K-BB% do lançador (época anterior)",
    "sp_last5_ip_per_app": "IP por jogo do lançador (últimas 5)",
    "sp_last5_ra9": "RA9 do lançador (últimas 5)",
    "sp_last5_fip": "FIP do lançador (últimas 5)",
    "sp_rest_days": "Dias de descanso do lançador",
    "sp_last_pitches": "Pitches do lançador na última saída",
    "off_season_rpg": "Corridas marcadas por jogo (época)",
    "off_last10_rpg": "Corridas marcadas por jogo (últimos 10)",
    "off_season_woba": "wOBA do ataque (época)",
    "off_last10_woba": "wOBA do ataque (últimos 10)",
    "lineup_woba": "wOBA do lineup",
    "lineup_pa": "PA por trás do wOBA do lineup",
    "lineup_batters_with_pa": "Batedores do lineup com PA",
    "def_season_rapg": "Corridas sofridas por jogo (época)",
    "bp_season_ip": "IP do bullpen (época)",
    "bp_season_ra9": "RA9 do bullpen (época)",
    "bp_season_fip": "FIP do bullpen (época)",
    "bp_pitches_1d": "Pitches do bullpen (último dia)",
    "bp_pitches_3d": "Pitches do bullpen (últimos 3 dias)",
    "form_season_games": "Jogos na época",
    "form_season_win_pct": "% de vitórias (época)",
    "form_last10_win_pct": "% de vitórias (últimos 10)",
    "form_last10_run_diff": "Diferença de corridas por jogo (últimos 10)",
    "rest_days": "Dias desde o último jogo",
    "venue_change": "Mudou de estádio",
    "games_last_7d": "Jogos nos últimos 7 dias",
    "elo": "Elo",
}
_SIDE_SUFFIX = {"home": "casa", "away": "fora", "diff": "casa \u2212 fora"}


def feature_label(name: str) -> str:
    """A feature's Portuguese label: catalog names (`park_factor`,
    `home_sp_season_fip`) and the model's `diff_<team feature>` columns
    (home minus away). Unknown names come back unchanged."""
    if name in GAME_LABELS:
        return GAME_LABELS[name]
    side, _, team_feature = name.partition("_")
    if side in _SIDE_SUFFIX and team_feature in TEAM_LABELS:
        return f"{TEAM_LABELS[team_feature]} \u00b7 {_SIDE_SUFFIX[side]}"
    return name


@dataclass(frozen=True)
class Side:
    team_id: int
    name: str
    score: int | None
    starter_id: int | None  # the starter the latest prediction assumed, else the game's
    starter: str | None  # None while TBD


@dataclass(frozen=True)
class PredictionView:
    kind: str  # morning | final
    made_at: datetime  # UTC
    model_version: str
    p_home: float
    p_away: float
    low_confidence: bool
    top_shap: tuple[tuple[str, float], ...]  # (feature, log-odds toward home), biggest first


@dataclass(frozen=True)
class GameDetail:
    game_pk: int
    official_date: date
    start_time: datetime  # UTC
    game_type: str
    status_code: str
    detailed_state: str
    double_header: str
    game_number: int
    venue: str
    day_night: str | None
    away: Side
    home: Side
    home_win: bool | None
    predictions: tuple[PredictionView, ...]  # morning first, then final

    @property
    def shown(self) -> PredictionView | None:
        """The prediction the app shows for the game: the final one if made."""
        return self.predictions[-1] if self.predictions else None


@dataclass(frozen=True)
class FeatureSheet:
    """A stored feature vector, split into game-level and per-team values."""

    as_of: datetime  # the reference time it describes (UTC)
    with_lineups: bool
    game: dict[str, float]
    away: dict[str, float | None]  # team feature name (no side prefix) -> value
    home: dict[str, float | None]


@dataclass(frozen=True)
class Outing:
    game_pk: int
    official_date: date
    opponent: str
    at_home: bool
    is_starter: bool
    outs: int  # innings pitched x 3
    hits: int
    runs: int
    earned_runs: int
    walks: int
    strikeouts: int
    home_runs: int
    pitches: int


@dataclass(frozen=True)
class SeasonLine:
    games: int
    starts: int
    outs: int
    earned_runs: int
    hits: int
    walks: int
    strikeouts: int

    @property
    def era(self) -> float | None:
        return 27 * self.earned_runs / self.outs if self.outs else None

    @property
    def whip(self) -> float | None:
        return 3 * (self.hits + self.walks) / self.outs if self.outs else None


@dataclass(frozen=True)
class PitcherStats:
    outings: tuple[Outing, ...]  # most recent first
    season: SeasonLine  # every appearance of the season before the game


@dataclass(frozen=True)
class BullpenDay:
    official_date: date
    games: int
    relievers: int
    pitches: int
    outs: int


@dataclass(frozen=True)
class RelieverLoad:
    name: str
    appearances: int
    pitches: int
    outs: int
    last_day: date


@dataclass(frozen=True)
class BullpenReport:
    days: tuple[BullpenDay, ...]  # every day of the window, oldest first
    relievers: tuple[RelieverLoad, ...]  # most pitches first


def game_detail(store: Store, game_pk: int) -> GameDetail | None:
    """The game `game_pk` with its predictions; None if it is not stored."""
    rows = store.query(
        """
        SELECT g.*, ta.name AS away_name, th.name AS home_name
        FROM games g
        LEFT JOIN teams ta ON ta.team_id = g.away_team_id
        LEFT JOIN teams th ON th.team_id = g.home_team_id
        WHERE g.game_pk = ?
        """,
        [game_pk],
    )
    if not rows:
        return None
    g = rows[0]
    predictions = tuple(
        PredictionView(
            kind=p["kind"],
            made_at=p["made_at"],
            model_version=p["model_version"],
            p_home=p["p_home"],
            p_away=p["p_away"],
            low_confidence=bool(p["low_confidence"]),
            top_shap=tuple((s["feature"], s["value"]) for s in p["top_shap"] or ()),
        )
        for p in store.query(
            "SELECT * FROM predictions WHERE game_pk = ? ORDER BY kind = 'final', made_at",
            [game_pk],
        )
    )
    assumed = store.query(
        "SELECT away_pitcher_id, home_pitcher_id FROM predictions WHERE game_pk = ? "
        "ORDER BY kind = 'final' DESC LIMIT 1",
        [game_pk],
    )

    def side(name: str) -> Side:
        pitcher = (assumed[0][f"{name}_pitcher_id"] if assumed else None) or g[f"{name}_starter_id"]
        return Side(
            team_id=g[f"{name}_team_id"],
            name=g[f"{name}_name"] or str(g[f"{name}_team_id"]),
            score=g[f"{name}_score"],
            starter_id=pitcher,
            starter=_player_name(store, pitcher),
        )

    return GameDetail(
        game_pk=g["game_pk"],
        official_date=g["official_date"],
        start_time=g["start_time"],
        game_type=g["game_type"],
        status_code=g["status_code"],
        detailed_state=g["detailed_state"],
        double_header=g["double_header"],
        game_number=g["game_number"],
        venue=g["venue_name"],
        day_night=g["day_night"],
        away=side("away"),
        home=side("home"),
        home_win=g["home_win"],
        predictions=predictions,
    )


def _player_name(store: Store, player_id: int | None) -> str | None:
    if player_id is None:
        return None
    rows = store.query("SELECT full_name FROM players WHERE player_id = ?", [player_id])
    return rows[0]["full_name"] if rows else str(player_id)


def feature_sheet(store: Store, game_pk: int) -> FeatureSheet | None:
    """The stored feature vector the game's prediction saw: the latest stored
    at or before the first prediction (its reference time, 10:00 ET or the
    first pitch), with lineups if stored both ways. Without predictions, the
    latest stored. None if no vector is stored for the game."""
    rows = store.query(
        """
        SELECT f.* FROM features f
        WHERE f.game_pk = $1 AND f.as_of <= coalesce(
            (SELECT min(made_at) FROM predictions WHERE game_pk = $1), 'infinity'::TIMESTAMPTZ)
        ORDER BY f.as_of DESC, f.with_lineups DESC LIMIT 1
        """,
        [game_pk],
    )
    if not rows:
        return None
    r = rows[0]
    return FeatureSheet(
        as_of=r["as_of"],
        with_lineups=r["with_lineups"],
        game={name: r[name] for name in GAME_FEATURES},
        away={name: r[f"away_{name}"] for name in TEAM_FEATURES},
        home={name: r[f"home_{name}"] for name in TEAM_FEATURES},
    )


def pitcher_stats(
    store: Store, pitcher_id: int, *, before: datetime, season: int, last: int = 5
) -> PitcherStats:
    """A pitcher's `last` appearances in games that started before `before`
    (a game's first pitch) and are over, and his line for `season` so far."""
    rows = store.query(
        """
        SELECT a.*, g.start_time, g.season AS game_season,
            a.team_id = g.home_team_id AS at_home,
            t.name AS opponent
        FROM pitcher_appearances a
        JOIN games g USING (game_pk)
        LEFT JOIN teams t ON t.team_id = CASE WHEN a.team_id = g.home_team_id
            THEN g.away_team_id ELSE g.home_team_id END
        WHERE a.player_id = ? AND g.start_time < ? AND g.status_code IN ('F', 'O')
        ORDER BY g.start_time DESC
        """,
        [pitcher_id, before],
    )
    outings = tuple(
        Outing(
            game_pk=r["game_pk"],
            official_date=r["official_date"],
            opponent=r["opponent"] or "?",
            at_home=r["at_home"],
            is_starter=r["is_starter"],
            **{c: r[c] or 0 for c in _OUTING_COUNTS},
        )
        for r in rows[:last]
    )
    in_season = [r for r in rows if r["game_season"] == season]
    line = SeasonLine(
        games=len(in_season),
        starts=sum(bool(r["is_starter"]) for r in in_season),
        **{c: sum(r[c] or 0 for r in in_season) for c in _SEASON_COUNTS},
    )
    return PitcherStats(outings=outings, season=line)


_SEASON_COUNTS = ("outs", "earned_runs", "hits", "walks", "strikeouts")
_OUTING_COUNTS = (*_SEASON_COUNTS, "runs", "home_runs", "pitches")


def bullpen_report(store: Store, team_id: int, day: date, *, days: int = 3) -> BullpenReport:
    """A team's bullpen work in the `days` days before game day `day` (by
    official date): per day, and per reliever who pitched."""
    start, end = day - timedelta(days=days), day - timedelta(days=1)
    used = {r["official_date"]: r for r in bullpen_usage(store, start, end, team_id=team_id)}
    report_days = tuple(
        BullpenDay(
            official_date=d,
            **{
                c: used[d][c] if d in used else 0 for c in ("games", "relievers", "pitches", "outs")
            },
        )
        for d in (start + timedelta(days=i) for i in range(days))
    )
    loads: dict[int, dict] = {}
    for r in reliever_usage(store, start, end, team_id=team_id):
        load = loads.setdefault(r["player_id"], {"appearances": 0, "pitches": 0, "outs": 0})
        load["appearances"] += r["games"]
        load["pitches"] += r["pitches"] or 0
        load["outs"] += r["outs"] or 0
        load["last_day"] = r["official_date"]
    relievers = sorted(
        (RelieverLoad(name=_player_name(store, pid) or str(pid), **v) for pid, v in loads.items()),
        key=lambda x: (-x.pitches, x.name),
    )
    return BullpenReport(days=report_days, relievers=tuple(relievers))
