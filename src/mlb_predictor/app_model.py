"""Read-only queries behind the app's Modelo page.

`backtest(store)` finds the stored walk-forward reports (retrained once per
season) of LightGBM and of the Elo baseline and lines them up season by
season. The pages call only this module (and `app_data`).
"""

from dataclasses import dataclass
from datetime import date, datetime

from mlb_predictor.evaluation import (
    CADENCES,
    MIN_LOG_LOSS_GAIN,
    CadenceChoice,
    EvaluationReport,
    cadence_reports,
    choose_cadence,
    load_report,
)
from mlb_predictor.metrics import CalibrationBin, Metrics, score
from mlb_predictor.registry import ModelVersion, active_model
from mlb_predictor.store import Store

KINDS = ("lightgbm", "elo")


@dataclass(frozen=True)
class SeasonComparison:
    season: int
    lightgbm: Metrics | None
    elo: Metrics | None

    @property
    def winner(self) -> str | None:
        """The kind with the lower log-loss, when both predicted the season."""
        if self.lightgbm is None or self.elo is None:
            return None
        return "lightgbm" if self.lightgbm.log_loss < self.elo.log_loss else "elo"


@dataclass(frozen=True)
class Backtest:
    lightgbm: EvaluationReport | None
    elo: EvaluationReport | None

    def seasons(self) -> list[SeasonComparison]:
        by_kind = {
            kind: {s.season: s.metrics for s in report.seasons}
            for kind, report in (("lightgbm", self.lightgbm), ("elo", self.elo))
            if report is not None
        }
        seasons = sorted({s for metrics in by_kind.values() for s in metrics})
        return [
            SeasonComparison(
                season,
                by_kind.get("lightgbm", {}).get(season),
                by_kind.get("elo", {}).get(season),
            )
            for season in seasons
        ]

    def overall(self, kind: str) -> Metrics | None:
        """Every game of `kind`'s backtest pooled (weighted by games per season)."""
        report = getattr(self, kind)
        return None if report is None else pooled([s.metrics for s in report.seasons])


def pooled(parts: list[Metrics]) -> Metrics:
    """Metrics of the union of disjoint game sets, from each set's metrics."""
    n = sum(m.n_games for m in parts)

    def mean(values: list[tuple[int, float]]) -> float:
        return sum(w * v for w, v in values) / sum(w for w, _ in values)

    bins: dict[float, list[CalibrationBin]] = {}
    for m in parts:
        for b in m.calibration:
            bins.setdefault(b.lower, []).append(b)
    return Metrics(
        n_games=n,
        log_loss=mean([(m.n_games, m.log_loss) for m in parts]),
        brier=mean([(m.n_games, m.brier) for m in parts]),
        accuracy=mean([(m.n_games, m.accuracy) for m in parts]),
        calibration=[
            CalibrationBin(
                lower=lower,
                upper=same[0].upper,
                n_games=sum(b.n_games for b in same),
                mean_predicted=mean([(b.n_games, b.mean_predicted) for b in same]),
                observed=mean([(b.n_games, b.observed) for b in same]),
            )
            for lower, same in sorted(bins.items())
        ],
    )


def backtest(store: Store) -> Backtest:
    return Backtest(**{kind: main_report(store, kind) for kind in KINDS})


def main_report(store: Store, kind: str) -> EvaluationReport | None:
    """The walk-forward report (season cadence) of `kind` with the most games;
    among those, the newest."""
    rows = store.query(
        "SELECT report_id, sum(n_games) AS n, max(created_at) AS created "
        "FROM evaluation_reports WHERE model_kind = ? GROUP BY report_id "
        "ORDER BY n DESC, created DESC, report_id",
        [kind],
    )
    for row in rows:
        if _is_season_cadence(row["report_id"]):
            return load_report(store, row["report_id"])
    return None


def _is_season_cadence(report_id: str) -> bool:
    return report_id.rsplit("-", 1)[-1] not in CADENCES


@dataclass(frozen=True)
class CadenceRow:
    cadence: str
    first_season: int
    last_season: int
    metrics: Metrics  # every game this cadence predicted
    season_log_loss: float | None  # once-per-season retraining on those same games


@dataclass(frozen=True)
class CadenceBacktest:
    rows: list[CadenceRow]  # coarsest cadence first
    choice: CadenceChoice
    min_gain: float = MIN_LOG_LOSS_GAIN


def cadence_backtest(store: Store, report: EvaluationReport) -> CadenceBacktest:
    """The retrain-cadence backtest of `report`'s model config: every stored
    cadence and the one `choose_cadence` picks."""
    reports = cadence_reports(store, report.model_kind, report.params)
    order = list(reversed(CADENCES))
    reports.sort(key=lambda r: order.index(r.cadence))
    season = next((r for r in reports if r.cadence == "season"), None)
    season_p = {} if season is None else _predictions(season)
    rows = []
    for r in reports:
        mine = _predictions(r)
        common = [season_p[pk] for pk in mine if pk in season_p]
        rows.append(
            CadenceRow(
                cadence=r.cadence,
                first_season=r.first_season,
                last_season=r.last_season,
                metrics=pooled([s.metrics for s in r.seasons]),
                season_log_loss=(
                    score([p for p, _ in common], [w for _, w in common]).log_loss
                    if common
                    else None
                ),
            )
        )
    return CadenceBacktest(rows, choose_cadence(reports))


def _predictions(report: EvaluationReport) -> dict[int, tuple[float, bool]]:
    return {p.game_pk: (p.p_home, p.home_win) for s in report.seasons for p in s.predictions}


CADENCE_NAMES = {"season": "por época", "monthly": "mensal", "weekly": "semanal",
                 "daily": "diário"}  # fmt: skip


def decimal(x: float, places: int) -> str:
    """`x` with a decimal comma (Portuguese)."""
    return f"{x:.{places}f}".replace(".", ",")


def integer(n: int) -> str:
    """`n` with a space between thousands (Portuguese)."""
    return f"{n:,}".replace(",", " ")


def explain_cadence(result: CadenceBacktest) -> list[str]:
    """Why the chosen cadence won, in Portuguese (markdown), one line per
    comparison and the choice last."""
    choice = result.choice
    chosen = CADENCE_NAMES[choice.cadence]
    if not choice.comparisons and not result.rows:
        return [f"Ainda não há backtest de cadência: usa-se a cadência por defeito ({chosen})."]
    minimum = decimal(result.min_gain, 4)
    lines = []
    for c in choice.comparisons:
        name = CADENCE_NAMES[c.cadence].capitalize()
        detail = (
            f"(erro-padrão {decimal(c.standard_error, 5)}, {integer(c.n_games)} jogos em comum)"
        )
        if c.measurable:
            verdict = (
                f"melhora o log-loss em {decimal(c.log_loss_gain, 5)} por jogo {detail}: "
                "ganho mensurável, passa a ser a escolha."
            )
        elif c.log_loss_gain <= 0:
            verdict = (
                f"piora o log-loss em {decimal(-c.log_loss_gain, 5)} por jogo {detail}: "
                "retreinar mais vezes não ajudou."
            )
        elif c.log_loss_gain < result.min_gain:
            verdict = (
                f"melhora o log-loss só {decimal(c.log_loss_gain, 5)} por jogo {detail}, "
                f"abaixo do mínimo de {minimum}: não compensa."
            )
        else:
            verdict = (
                f"melhora o log-loss {decimal(c.log_loss_gain, 5)} por jogo {detail}, mas "
                "dentro do ruído (menos de 2 erros-padrão): não é mensurável."
            )
        lines.append(f"**{name}** vs {CADENCE_NAMES[c.against]}: {verdict}")
    lines.append(
        f"Cadência escolhida: **{chosen}**. Só se troca por uma cadência mais frequente "
        f"se, nos jogos que ambas previram, o log-loss melhorar pelo menos {minimum} por "
        "jogo e mais de 2 erros-padrão."
    )
    return lines


def active_version(store: Store, now: datetime) -> ModelVersion | None:
    """The version predictions use now (`registry.active_model`): its trained_at
    is the date of the last training."""
    return active_model(store, now)


def last_result_day(store: Store) -> date | None:
    """The latest game day with a stored result: to judge whether the active
    version has seen the recent games."""
    rows = store.query("SELECT max(official_date) AS day FROM games WHERE home_win IS NOT NULL")
    return rows[0]["day"]
