"""Command line.

    mlb-predictor ingest --date 2026-07-04             # one game day
    mlb-predictor ingest --from 2026-07-01 --to 2026-07-04
    mlb-predictor load-history --first 2015 --last 2026
    mlb-predictor update [--now 2026-07-18T04:00:00-04:00] [--lookback-days 1]

All take `--data-dir` (default `data/`). `--replay DIR` reads recorded API
answers instead of the network; `--record DIR` talks to the live API and saves
every answer under DIR (how the test fixtures in tests/fixtures/statsapi are
made). `update --now` simulates the run at that instant (default: real time).
"""

import argparse
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from mlb_predictor.clock import Clock, FixedClock, SystemClock
from mlb_predictor.ingest import ingest_range, load_seasons, update
from mlb_predictor.source import StatsApiSource
from mlb_predictor.statsapi import HttpTransport, RecordingTransport, ReplayTransport, Transport
from mlb_predictor.store import DEFAULT_DATA_DIR, Store


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    source = StatsApiSource(_transport(args))
    store = Store(args.data_dir)

    if args.command == "ingest":
        start, end = (args.date, args.date) if args.date else (args.start, args.end)
        if start is None or end is None:
            raise SystemExit("ingest: give --date, or both --from and --to")
        count = ingest_range(start, end, source, store)
        print(f"{_span(start, end)}: {count} games ingested into {args.data_dir}")
    elif args.command == "load-history":
        for season, count in load_seasons(args.first, args.last, source, store).items():
            print(f"{season}: {count} games ingested into {args.data_dir}")
    else:
        clock: Clock = FixedClock(args.now) if args.now else SystemClock()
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
    return parser


def _transport(args: argparse.Namespace) -> Transport:
    if args.replay:
        return ReplayTransport(args.replay)
    if args.record:
        return RecordingTransport(HttpTransport(), args.record)
    return HttpTransport()


def _span(start: date, end: date) -> str:
    return start.isoformat() if start == end else f"{start.isoformat()}..{end.isoformat()}"
