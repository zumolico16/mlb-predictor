"""Command line.

    mlb-predictor ingest --date 2026-07-04             # one game day
    mlb-predictor ingest --from 2026-07-01 --to 2026-07-04
    mlb-predictor load-history --first 2015 --last 2026
    mlb-predictor update [--now 2026-07-18T04:00:00-04:00] [--lookback-days 1]
    mlb-predictor evaluate --model elo --from 2016 --to 2026 [--param k=4 ...]
    mlb-predictor train --model elo [--through 2026] [--param k=4 ...]
    mlb-predictor evaluate --model lightgbm --from 2016 --to 2026  # reads features
    mlb-predictor stats --from 2026-07-01 --to 2026-07-04 [--workers 4]
    mlb-predictor stats --first 2015 --last 2026 --workers 4 --min-interval 0.15
    mlb-predictor run --mode morning [--now 2026-07-18T10:00:00-04:00] [--expect-et-hour 10]
    mlb-predictor run --mode lineup --expect-et-hour 11-22
    mlb-predictor features --first 2015 [--last 2026]
    mlb-predictor backtest-cadence --model lightgbm --from 2018 --to 2026 \
        --cadences season,monthly,weekly [--param ...]
    mlb-predictor simulate --from 2026-03-25 --to 2026-11-01 [--model lightgbm] [--retrain-days N]
    mlb-predictor retrain [--model lightgbm] [--now 2027-01-01T10:00:00Z] [--force] [--param ...]
    mlb-predictor retrain --expect-et-hour 5

All take `--data-dir` (default `data/`). `--replay DIR` reads recorded API
answers instead of the network; `--record DIR` talks to the live API and saves
every answer under DIR (how the test fixtures in tests/fixtures/statsapi are
made). `update --now` simulates the run at that instant (default: real time).
`evaluate` runs a walk-forward evaluation over stored games and saves the
report; `train` fits a model on every stored season (up to `--through`),
records the last season's walk-forward metrics and saves the version. Both
take `--now` for the timestamps.

`backtest-cadence` runs one walk-forward per retrain cadence (refitting at
each daily/weekly/monthly/season boundary, see `evaluation.CADENCES`), saves
each report and prints the cadence chosen from every stored cadence report
of that model config (`evaluation.choose_cadence`), so cadences run over
different season ranges (daily is slow) are compared on their common games.

`features` computes the feature vectors of every stored game of the seasons
(at its reference time, lineups included) into the `features` table.

`simulate` replays the pipeline day by day over stored games
(`mlb_predictor.simulation`): night, retrain, morning and lineup runs at their
ET hours with a fixed clock, over a copy of the store in `--work-dir` (default:
a temporary directory). Only the new predictions and model versions are added
to the data dir. It retrains every `--retrain-days` days, or by default at
each new period of the retrain cadence the backtest chose (as production).

`retrain` trains and saves a new version (active from then on) if the
retrain cadence chosen by the stored backtest says one is due at `--now`
(`mlb_predictor.retrain`); `--force` trains anyway (manual dispatch). It
takes `--expect-et-hour` like `run` (below), for the retrain workflow.

`stats` loads the boxscores (pitcher appearances, batter lines) of the stored
games that are over and not loaded yet: ingest the games first. It is
resumable; `--workers` fetches concurrently, `--min-interval` (seconds, default
0.5) spaces requests across all workers.

`run` is the prediction pipeline (`mlb_predictor.pipeline`) at `--now`
(default: real time). `--replay-store DIR` serves the games of another data
dir as they were known at `--now` (`simulation.StoreReplaySource`) instead
of the API: for rehearsals and simulations only (`scripts/rehearse.py`
replays 2026 with it), never in the production workflows.
It exits 1 if a game failed (the others are written).
`--expect-et-hour H` (or `H-H`) makes it do nothing, exit 0, unless the New
York wall-clock hour at `--now` is H (in the range): the GitHub workflows'
UTC crons fire at both possible UTC offsets (EDT and EST) and this keeps the
one run that falls on the intended ET hour.
"""

import argparse
import tempfile
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from mlb_predictor.clock import Clock, FixedClock, SystemClock, to_et
from mlb_predictor.evaluation import (
    CADENCES,
    EvaluationReport,
    cadence_reports,
    choose_cadence,
    save_report,
    walk_forward,
)
from mlb_predictor.features import build_features
from mlb_predictor.ingest import (
    games_missing_stats,
    ingest_game_stats,
    ingest_range,
    load_seasons,
    update,
)
from mlb_predictor.model import History, load_games
from mlb_predictor.pipeline import MODES, RunResult, run
from mlb_predictor.registry import MODEL_KINDS, make_model, save_model, train
from mlb_predictor.retrain import retrain
from mlb_predictor.simulation import SimulatedDay, StoreReplaySource, simulate
from mlb_predictor.source import MlbDataSource, StatsApiSource
from mlb_predictor.statsapi import HttpTransport, RecordingTransport, ReplayTransport, Transport
from mlb_predictor.store import DEFAULT_DATA_DIR, Store


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    store = Store(args.data_dir)
    if args.command in ("evaluate", "train", "backtest-cadence"):
        return _model_command(args, store)
    if args.command == "features":
        last = args.last or max(r["season"] for r in store.query("SELECT season FROM games"))
        count = build_features(store, args.first, last)
        print(f"{args.first}-{last}: features of {count} games stored in {args.data_dir}")
        return 0
    if args.command == "simulate":
        return _simulate(args, store)
    if args.command in ("run", "retrain") and not _at_expected_hour(args):
        return 0
    if args.command == "retrain":
        return _retrain(args, store)
    source: MlbDataSource = StatsApiSource(_transport(args))

    if args.command == "ingest":
        start, end = (args.date, args.date) if args.date else (args.start, args.end)
        if start is None or end is None:
            raise SystemExit("ingest: give --date, or both --from and --to")
        count = ingest_range(start, end, source, store)
        print(f"{_span(start, end)}: {count} games ingested into {args.data_dir}")
    elif args.command == "load-history":
        for season, count in load_seasons(args.first, args.last, source, store).items():
            print(f"{season}: {count} games ingested into {args.data_dir}")
    elif args.command == "stats":
        if args.first is not None and args.last is not None:
            start, end = date(args.first, 1, 1), date(args.last, 12, 31)
        elif args.date or (args.start and args.end):
            start, end = (args.date, args.date) if args.date else (args.start, args.end)
        else:
            raise SystemExit("stats: give --date, --from and --to, or --first and --last")
        count = ingest_game_stats(start, end, source, store, workers=args.workers)
        left = len(games_missing_stats(start, end, store))
        print(f"{_span(start, end)}: stats of {count} games loaded, {left} left to load")
    elif args.command == "run":
        clock = FixedClock(args.now) if args.now else SystemClock()
        if args.replay_store:
            source = StoreReplaySource(Store(args.replay_store), clock)
        outcome = run(args.mode, clock, source, store)
        print(_run_summary(outcome))
        return 1 if outcome.failed else 0
    else:
        clock = FixedClock(args.now) if args.now else SystemClock()
        result = update(clock, source, store, lookback_days=args.lookback_days)
        print(
            f"{_span(result.start, result.end)}: {result.games} games ingested into {args.data_dir}"
        )
    return 0


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    api = common.add_mutually_exclusive_group()
    api.add_argument("--replay", type=Path, metavar="DIR", help="serve recorded API answers")
    api.add_argument("--record", type=Path, metavar="DIR", help="save live API answers")
    common.add_argument(
        "--min-interval", type=float, default=0.5, help="seconds between live requests"
    )

    parser = argparse.ArgumentParser(prog="mlb-predictor")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", parents=[common], help="ingest game days")
    ingest.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD")
    ingest.add_argument("--from", dest="start", type=date.fromisoformat, help="YYYY-MM-DD")
    ingest.add_argument("--to", dest="end", type=date.fromisoformat, help="YYYY-MM-DD")
    history = commands.add_parser(
        "load-history", parents=[common], help="ingest whole seasons, one request each"
    )
    history.add_argument("--first", type=int, default=2015)
    history.add_argument("--last", type=int, required=True)
    daily = commands.add_parser("update", parents=[common], help="incremental daily update")
    daily.add_argument("--now", type=datetime.fromisoformat, help="simulated instant (ISO 8601)")
    daily.add_argument("--lookback-days", type=int, default=1)
    expect_hour = argparse.ArgumentParser(add_help=False)
    expect_hour.add_argument(
        "--expect-et-hour",
        type=_hours_option,
        metavar="H or H-H",
        help="do nothing unless the New York hour is this one (or in this range)",
    )
    pipeline = commands.add_parser(
        "run", parents=[common, expect_hour], help="run the prediction pipeline"
    )
    pipeline.add_argument("--mode", choices=sorted(MODES), required=True)
    pipeline.add_argument(
        "--replay-store",
        type=Path,
        metavar="DIR",
        help=(
            "rehearsal/simulation only: serve the games of this data dir as known at --now "
            "instead of the live API (no network)"
        ),
    )
    pipeline.add_argument("--now", type=datetime.fromisoformat, help="simulated instant (ISO 8601)")

    modelling = argparse.ArgumentParser(add_help=False)
    modelling.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    modelling.add_argument("--model", choices=sorted(MODEL_KINDS), default="elo")
    modelling.add_argument(
        "--param", action="append", default=[], metavar="NAME=VALUE", help="model parameter"
    )
    modelling.add_argument("--now", type=datetime.fromisoformat, help="simulated instant")
    evaluate = commands.add_parser(
        "evaluate", parents=[modelling], help="walk-forward evaluation, report saved"
    )
    evaluate.add_argument("--from", dest="first", type=int, required=True, help="first test season")
    evaluate.add_argument("--to", dest="last", type=int, required=True, help="last test season")
    cadence = commands.add_parser(
        "backtest-cadence", parents=[modelling], help="compare retrain cadences, reports saved"
    )
    cadence.add_argument("--from", dest="first", type=int, required=True, help="first test season")
    cadence.add_argument("--to", dest="last", type=int, required=True, help="last test season")
    cadence.add_argument("--cadences", type=_cadences, default=list(CADENCES), metavar="A,B")
    training = commands.add_parser("train", parents=[modelling], help="train and save a version")
    training.add_argument("--through", type=int, help="last training season (default: all)")
    stats = commands.add_parser(
        "stats", parents=[common], help="load boxscore stats of stored games"
    )
    stats.add_argument("--date", type=date.fromisoformat, help="YYYY-MM-DD")
    stats.add_argument("--from", dest="start", type=date.fromisoformat, help="YYYY-MM-DD")
    stats.add_argument("--to", dest="end", type=date.fromisoformat, help="YYYY-MM-DD")
    stats.add_argument("--first", type=int, help="first season")
    stats.add_argument("--last", type=int, help="last season")
    stats.add_argument("--workers", type=int, default=1)
    features = commands.add_parser("features", help="compute and store feature vectors")
    features.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    features.add_argument("--first", type=int, required=True, help="first season")
    features.add_argument("--last", type=int, help="last season (default: last stored)")
    sim = commands.add_parser("simulate", help="replay the pipeline over stored game days")
    sim.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    sim.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    sim.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    sim.add_argument("--model", choices=sorted(MODEL_KINDS), default="lightgbm")
    sim.add_argument(
        "--retrain-days",
        type=int,
        help="days between retrains (default: the retrain cadence the backtest chose)",
    )
    sim.add_argument("--work-dir", type=Path, help="working copy of the store (must not exist)")
    again = commands.add_parser(
        "retrain", parents=[expect_hour], help="train a new version if the cadence says so"
    )
    again.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    again.add_argument("--model", choices=sorted(MODEL_KINDS), default="lightgbm")
    again.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    again.add_argument("--now", type=datetime.fromisoformat, help="simulated instant")
    again.add_argument("--force", action="store_true", help="train whatever the cadence says")
    return parser


def _at_expected_hour(args: argparse.Namespace) -> bool:
    """False (and says so) when `--expect-et-hour` is given and the New York
    hour at `--now` (default: real time) is not one of its hours."""
    if not args.expect_et_hour:
        return True
    clock: Clock = FixedClock(args.now) if args.now else SystemClock()
    hours, label = args.expect_et_hour
    local = to_et(clock.now())
    if local.hour not in hours:
        print(f"{local:%H:%M} ET, not the expected hour ({label}): nothing done")
        return False
    return True


def _retrain(args: argparse.Namespace, store: Store) -> int:
    clock: Clock = FixedClock(args.now) if args.now else SystemClock()
    params = dict(_param(p) for p in args.param)
    result = retrain(store, clock, kind=args.model, params=params, force=args.force)
    if not result.trained:
        print(f"{result.cadence}: nothing to do ({result.reason})")
        return 0
    first, last = result.training_seasons[0], result.training_seasons[-1]
    print(
        f"{result.cadence}: model {result.version} trained on {first}-{last} ({result.reason}), "
        f"saved in {args.data_dir}"
    )
    return 0


def _simulate(args: argparse.Namespace, store: Store) -> int:
    def report(day: SimulatedDay) -> None:
        if day.in_season or day.retrained:
            trained = f", trained {day.retrained}" if day.retrained else ""
            failed = f", {day.failed} failed" if day.failed else ""
            print(
                f"{day.day}: {day.morning} morning, {day.final} final{failed}{trained}", flush=True
            )

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = args.work_dir or Path(tmp) / "data"
        result = simulate(
            store,
            args.start,
            args.end,
            work_dir=work_dir,
            model_kind=args.model,
            retrain_days=args.retrain_days,
            progress=report,
        )
    print(
        f"{_span(args.start, args.end)}: {result.days} days ({result.in_season_days} with games), "
        f"{result.predictions} predictions added to {args.data_dir}, "
        f"{len(result.versions)} versions trained, {result.failed} failed"
    )
    return 1 if result.failed else 0


def _model_command(args: argparse.Namespace, store: Store) -> int:
    clock: Clock = FixedClock(args.now) if args.now else SystemClock()
    params = dict(_param(p) for p in args.param)
    games = load_games(store, last_season=getattr(args, "through", None))
    if not games:
        raise SystemExit(f"no games in {args.data_dir}")

    if args.command == "evaluate":
        report = walk_forward(
            games, lambda: make_model(args.model, params, store=store), args.first, args.last, clock
        )
        save_report(store, report)
        _print_report(report)
        print(f"report {report.report_id} saved in {args.data_dir}")
        return 0

    if args.command == "backtest-cadence":
        for cadence in args.cadences:
            report = walk_forward(
                games, lambda: make_model(args.model, params, store=store),
                args.first, args.last, clock, cadence=cadence,
            )  # fmt: skip
            save_report(store, report)
            print(f"{cadence}: report {report.report_id} saved in {args.data_dir}")
        reports = cadence_reports(store, report.model_kind, report.params)
        _print_cadences(reports)
        return 0

    last = max(g.season for g in games)
    check = walk_forward(
        games, lambda: make_model(args.model, params, store=store), last, last, clock
    )
    metrics = {}
    if check.seasons:
        m = check.seasons[0].metrics
        metrics = {
            "season": last, "n_games": m.n_games, "log_loss": m.log_loss,
            "brier": m.brier, "accuracy": m.accuracy,
        }  # fmt: skip
    version = train(make_model(args.model, params, store=store), History(games), clock, metrics)
    save_model(store, version)
    seasons = version.training_seasons
    print(
        f"model {version.version} trained on {seasons[0]}-{seasons[-1]}, saved in {args.data_dir}"
    )
    return 0


def parse_et_hours(text: str) -> range:
    """The New York hours of an `--expect-et-hour` value: "4" or "11-22"."""
    first, _, last = text.partition("-")
    try:
        hours = range(int(first), int(last or first) + 1)
    except ValueError:
        message = f"want an hour (4) or a range (11-22), got {text!r}"
        raise argparse.ArgumentTypeError(message) from None
    if not hours or hours.start < 0 or hours.stop > 24:
        raise argparse.ArgumentTypeError(f"hours go from 0 to 23, got {text!r}")
    return hours


def _hours_option(text: str) -> tuple[range, str]:
    return parse_et_hours(text), text


def _cadences(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in CADENCES]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"cadences are {', '.join(CADENCES)}, got {text!r}")
    return names


def _param(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    if not sep:
        raise SystemExit(f"--param wants NAME=VALUE, got {text!r}")
    return name, float(value)


def _print_report(report: EvaluationReport) -> None:
    print(f"{report.model_kind} {report.params}")
    print("season  games  log-loss  brier   accuracy")
    for s in report.seasons:
        m = s.metrics
        print(f"{s.season}  {m.n_games:5d}  {m.log_loss:.4f}    {m.brier:.4f}  {m.accuracy:.4f}")


def _print_cadences(reports: list[EvaluationReport]) -> None:
    print("cadence  season  games  log-loss  brier   accuracy  ece")
    for report in sorted(reports, key=lambda r: list(CADENCES).index(r.cadence), reverse=True):
        for s in report.seasons:
            m = s.metrics
            ece = sum(b.n_games * abs(b.mean_predicted - b.observed) for b in m.calibration)
            print(
                f"{report.cadence:8} {s.season}  {m.n_games:5d}  {m.log_loss:.4f}    "
                f"{m.brier:.4f}  {m.accuracy:.4f}    {ece / m.n_games:.4f}"
            )
    choice = choose_cadence(reports)
    for c in choice.comparisons:
        verdict = "measurable" if c.measurable else "not measurable"
        print(
            f"{c.cadence} vs {c.against}: log-loss gain {c.log_loss_gain:+.5f} per game "
            f"(se {c.standard_error:.5f}, {c.n_games} games): {verdict}"
        )
    print(f"chosen cadence: {choice.cadence}")


def _transport(args: argparse.Namespace) -> Transport:
    if args.replay:
        return ReplayTransport(args.replay)
    live = HttpTransport(min_interval=args.min_interval)
    if args.record:
        return RecordingTransport(live, args.record)
    return live


def _run_summary(result: RunResult) -> str:
    head = f"{result.day.isoformat()} {result.mode}"
    if not result.in_season:
        return f"{head}: no eligible games (off-season), nothing written"
    if result.mode == "night":
        games = len(result.written) + len(result.skipped) + len(result.failed)
        text = f"{head}: results of {games} games recorded, {len(result.written)} box scores loaded"
    else:
        text = f"{head}: {len(result.written)} predictions written"
    if result.skipped and result.mode != "night":
        text += f", {len(result.skipped)} skipped"
    if result.failed:
        text += f", {len(result.failed)} failed: {', '.join(map(str, result.failed))}"
    return text


def _span(start: date, end: date) -> str:
    return start.isoformat() if start == end else f"{start.isoformat()}..{end.isoformat()}"
