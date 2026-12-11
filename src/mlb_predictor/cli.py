"""Command line: `mlb-predictor ingest --date 2026-07-04 [--data-dir data]`.

`--replay DIR` reads recorded API answers instead of the network;
`--record DIR` talks to the live API and saves every answer under DIR
(how the test fixtures in tests/fixtures/statsapi are made).
"""

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from mlb_predictor.ingest import ingest_day
from mlb_predictor.source import StatsApiSource
from mlb_predictor.statsapi import HttpTransport, RecordingTransport, ReplayTransport, Transport
from mlb_predictor.store import DEFAULT_DATA_DIR, Store


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlb-predictor")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="ingest one game day into the store")
    ingest.add_argument("--date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    ingest.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    api = ingest.add_mutually_exclusive_group()
    api.add_argument("--replay", type=Path, metavar="DIR", help="serve recorded API answers")
    api.add_argument("--record", type=Path, metavar="DIR", help="save live API answers")
    args = parser.parse_args(argv)

    transport: Transport
    if args.replay:
        transport = ReplayTransport(args.replay)
    elif args.record:
        transport = RecordingTransport(HttpTransport(), args.record)
    else:
        transport = HttpTransport()
    count = ingest_day(args.date, StatsApiSource(transport), Store(args.data_dir))
    print(f"{args.date.isoformat()}: {count} games ingested into {args.data_dir}")
    return 0
