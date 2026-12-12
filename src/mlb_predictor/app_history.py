"""Queries for the Histórico page: past predictions beside their results, and
how well they scored (read only; reuses `pipeline.predictions_with_results`
and `metrics.score`).

A prediction is *judged* once its game has a winner (home_win not None);
postponed, cancelled or unfinished games stay in the table but never count
in the metrics.
"""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import date

from mlb_predictor.metrics import Metrics, score
from mlb_predictor.pipeline import predictions_with_results
from mlb_predictor.store import Store


@dataclass(frozen=True)
class PastPrediction:
    game_pk: int
    official_date: date
    kind: str  # "morning" | "final"
    model_version: str
    p_home: float
    low_confidence: bool
    away_team_id: int
    home_team_id: int
    away_team: str
    home_team: str
    away_score: int | None
    home_score: int | None
    home_win: bool | None
    detailed_state: str | None = None

    @property
    def model_kind(self) -> str:
        """The model family of the version: "lightgbm-20260325T090000Z" -> "lightgbm"."""
        return self.model_version.rsplit("-", 1)[0]

    @property
    def favourite(self) -> str:
        return "home" if self.p_home >= 0.5 else "away"  # like metrics.score

    @property
    def hit(self) -> bool | None:
        if self.home_win is None:
            return None
        return (self.p_home >= 0.5) == self.home_win


def past_predictions(store: Store) -> list[PastPrediction]:
    """Every stored prediction with its game's teams and result, by date."""
    teams = {
        r["game_pk"]: r
        for r in store.query(
            "SELECT g.game_pk, g.away_team_id, g.home_team_id, "
            "ta.name AS away_name, th.name AS home_name FROM games g "
            "LEFT JOIN teams ta ON ta.team_id = g.away_team_id "
            "LEFT JOIN teams th ON th.team_id = g.home_team_id "
            "WHERE g.game_pk IN (SELECT game_pk FROM predictions)"
        )
    }
    rows = []
    for r in predictions_with_results(store):
        t = teams[r["game_pk"]]
        rows.append(
            PastPrediction(
                game_pk=r["game_pk"],
                official_date=r["official_date"],
                kind=r["kind"],
                model_version=r["model_version"],
                p_home=r["p_home"],
                low_confidence=bool(r["low_confidence"]),
                away_team_id=t["away_team_id"],
                home_team_id=t["home_team_id"],
                away_team=t["away_name"] or str(t["away_team_id"]),
                home_team=t["home_name"] or str(t["home_team_id"]),
                away_score=r["away_score"],
                home_score=r["home_score"],
                home_win=r["home_win"],
                detailed_state=r["detailed_state"],
            )
        )
    return rows


@dataclass(frozen=True)
class CumulativePoint:
    day: date
    n_games: int  # judged predictions up to and including this day
    accuracy: float
    log_loss: float
    brier: float


def filter_predictions(
    rows: Iterable[PastPrediction],
    *,
    months: Collection[tuple[int, int]] | None = None,
    teams: Collection[int] | None = None,
    model_kinds: Collection[str] | None = None,
    versions: Collection[str] | None = None,
    kinds: Collection[str] | None = None,
) -> list[PastPrediction]:
    """The rows matching every filter given; None means "any". `months` are
    (year, month) of the game day; a team matches as home or away."""
    return [
        r
        for r in rows
        if (months is None or (r.official_date.year, r.official_date.month) in months)
        and (teams is None or r.home_team_id in teams or r.away_team_id in teams)
        and (model_kinds is None or r.model_kind in model_kinds)
        and (versions is None or r.model_version in versions)
        and (kinds is None or r.kind in kinds)
    ]


def _judged(rows: Iterable[PastPrediction]) -> list[PastPrediction]:
    return [r for r in rows if r.home_win is not None]


def evaluate(rows: Iterable[PastPrediction]) -> Metrics | None:
    """Accuracy, log-loss, Brier and calibration of the judged rows (None if none)."""
    judged = _judged(rows)
    if not judged:
        return None
    return score([r.p_home for r in judged], [r.home_win for r in judged])


def cumulative(rows: Iterable[PastPrediction]) -> list[CumulativePoint]:
    """Metrics of all judged rows up to each game day, one point per day."""
    by_day: dict[date, list[PastPrediction]] = {}
    for r in _judged(rows):
        by_day.setdefault(r.official_date, []).append(r)
    points: list[CumulativePoint] = []
    n = correct = log_loss = brier = 0.0
    for day in sorted(by_day):
        m = evaluate(by_day[day])  # one day's games, accumulated as sums
        n += m.n_games
        correct += m.accuracy * m.n_games
        log_loss += m.log_loss * m.n_games
        brier += m.brier * m.n_games
        points.append(CumulativePoint(day, int(n), correct / n, log_loss / n, brier / n))
    return points


def paired(rows: Iterable[PastPrediction]) -> list[PastPrediction]:
    """Only the games with both a morning and a final prediction, so the two
    kinds are compared on the same games."""
    rows = list(rows)
    kinds: dict[int, set[str]] = {}
    for r in rows:
        kinds.setdefault(r.game_pk, set()).add(r.kind)
    return [r for r in rows if kinds[r.game_pk] >= {"morning", "final"}]


def by_confidence(rows: Iterable[PastPrediction]) -> dict[str, Metrics]:
    """Metrics of the low-confidence predictions ("low") and of the rest
    ("normal"), leaving out a group with no judged prediction."""
    rows = list(rows)
    groups = {
        "low": evaluate(r for r in rows if r.low_confidence),
        "normal": evaluate(r for r in rows if not r.low_confidence),
    }
    return {k: m for k, m in groups.items() if m is not None}


def months_of(rows: Sequence[PastPrediction]) -> list[tuple[int, int]]:
    return sorted({(r.official_date.year, r.official_date.month) for r in rows})


def teams_of(rows: Sequence[PastPrediction]) -> dict[int, str]:
    """Team id -> name of every team in the rows, sorted by name."""
    names = {r.away_team_id: r.away_team for r in rows}
    names |= {r.home_team_id: r.home_team for r in rows}
    return dict(sorted(names.items(), key=lambda item: item[1]))


def versions_of(rows: Sequence[PastPrediction]) -> dict[str, list[str]]:
    """Model kind -> its versions in the rows, oldest first."""
    kinds: dict[str, set[str]] = {}
    for r in rows:
        kinds.setdefault(r.model_kind, set()).add(r.model_version)
    return {k: sorted(v) for k, v in sorted(kinds.items())}
