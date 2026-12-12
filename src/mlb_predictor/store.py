"""Storage: Parquet files under a data directory, queried with DuckDB.

On-disk layout (data dir defaults to `data/`)::

    data/
      games/season=2026.parquet   # one file per season
      teams/all.parquet           # unpartitioned tables live in one file

Each table is a directory of Parquet files with one fixed schema (`Table`).
Writes are upserts by the table's key: a row whose key is already stored
replaces the old row, so re-running an ingestion never duplicates anything.
Only the partitions touched by a write are rewritten (atomically, via a temp
file), which keeps old seasons' files unchanged in git.

Reads go through `Store.query(sql)`, where every table is a view by name.
A table with no files yet reads as empty with its schema. New entities
(lineups, predictions, ...) are new `Table`s added to `TABLES`.
"""

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_DATA_DIR = Path("data")


@dataclass(frozen=True)
class Table:
    name: str
    schema: pa.Schema
    key: tuple[str, ...]
    partition_by: str | None = None


GAMES = Table(
    "games",
    pa.schema(
        [
            ("game_pk", pa.int64()),
            ("season", pa.int32()),
            ("game_type", pa.string()),
            ("official_date", pa.date32()),
            ("start_time", pa.timestamp("us", tz="UTC")),
            ("status", pa.string()),
            ("status_code", pa.string()),
            ("detailed_state", pa.string()),
            ("status_reason", pa.string()),
            ("away_team_id", pa.int32()),
            ("home_team_id", pa.int32()),
            ("away_score", pa.int32()),
            ("home_score", pa.int32()),
            ("home_win", pa.bool_()),
            ("venue_id", pa.int32()),
            ("venue_name", pa.string()),
            ("double_header", pa.string()),
            ("game_number", pa.int32()),
            ("day_night", pa.string()),
            ("scheduled_innings", pa.int32()),
            ("away_starter_id", pa.int64()),
            ("home_starter_id", pa.int64()),
            ("rescheduled_from_date", pa.date32()),
            ("resumed_on", pa.date32()),
            ("season_2020", pa.bool_()),  # the shortened pandemic season
            ("rules_2023", pa.bool_()),  # pitch clock, shift ban, bigger bases
        ]
    ),
    key=("game_pk",),
    partition_by="season",
)

TEAMS = Table(
    "teams",
    pa.schema([("team_id", pa.int32()), ("name", pa.string())]),
    key=("team_id",),
)

PLAYERS = Table(
    "players",
    pa.schema([("player_id", pa.int64()), ("full_name", pa.string())]),
    key=("player_id",),
)

# Bookmaker moneyline odds, for comparing predictions with the market later.
# Defined now so that turning odds collection on needs no migration; nothing
# writes to it yet. Prices are decimal odds; one row per quote snapshot.
ODDS = Table(
    "odds",
    pa.schema(
        [
            ("game_pk", pa.int64()),
            ("sportsbook", pa.string()),
            ("market", pa.string()),  # "moneyline"
            ("captured_at", pa.timestamp("us", tz="UTC")),
            ("away_price", pa.float64()),
            ("home_price", pa.float64()),
        ]
    ),
    key=("game_pk", "sportsbook", "market", "captured_at"),
)

# Trained model versions (see `registry`): params, metrics and the model's
# own state are JSON/text so that any model kind fits one schema.
MODELS = Table(
    "models",
    pa.schema(
        [
            ("version", pa.string()),
            ("kind", pa.string()),
            ("trained_at", pa.timestamp("us", tz="UTC")),
            ("training_seasons", pa.list_(pa.int32())),
            ("params", pa.string()),  # JSON
            ("metrics", pa.string()),  # JSON
            ("state", pa.string()),
        ]
    ),
    key=("version",),
)

_CALIBRATION_BIN = pa.struct(
    [
        ("lower", pa.float64()),
        ("upper", pa.float64()),
        ("n_games", pa.int32()),
        ("mean_predicted", pa.float64()),
        ("observed", pa.float64()),
    ]
)

# Walk-forward evaluation reports (see `evaluation`): one row per test season.
EVALUATION_REPORTS = Table(
    "evaluation_reports",
    pa.schema(
        [
            ("report_id", pa.string()),
            ("created_at", pa.timestamp("us", tz="UTC")),
            ("model_kind", pa.string()),
            ("params", pa.string()),  # JSON
            ("first_season", pa.int32()),
            ("last_season", pa.int32()),
            ("season", pa.int32()),
            ("training_seasons", pa.list_(pa.int32())),
            ("n_games", pa.int32()),
            ("log_loss", pa.float64()),
            ("brier", pa.float64()),
            ("accuracy", pa.float64()),
            ("calibration", pa.list_(_CALIBRATION_BIN)),
        ]
    ),
    key=("report_id", "season"),
)

TABLES: tuple[Table, ...] = (GAMES, TEAMS, PLAYERS, ODDS, MODELS, EVALUATION_REPORTS)


class Store:
    def __init__(self, data_dir: Path | str = DEFAULT_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)

    def upsert(self, table: Table, rows: Iterable[Mapping[str, Any]]) -> int:
        """Insert `rows`, replacing stored rows with the same key. Within one
        call the last row for a key wins. Returns the number of distinct rows."""
        latest = {tuple(row[k] for k in table.key): row for row in rows}
        by_file: dict[Path, list[Mapping[str, Any]]] = {}
        for row in latest.values():
            by_file.setdefault(self._file_for(table, row), []).append(row)
        for file, file_rows in by_file.items():
            self._merge_into(table, file, pa.Table.from_pylist(file_rows, schema=table.schema))
        return len(latest)

    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        """Run `sql` with every table available as a view; rows as dicts."""
        with self._connect() as con:
            result = con.execute(sql, params or [])
            columns = [d[0] for d in result.description]
            return [dict(zip(columns, row, strict=True)) for row in result.fetchall()]

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.execute("SET TimeZone = 'UTC'")
        for table in TABLES:
            files = sorted((self.data_dir / table.name).glob("*.parquet"))
            if files:
                paths = ", ".join(f"'{f.as_posix()}'" for f in files)
                con.execute(f"CREATE VIEW {table.name} AS SELECT * FROM read_parquet([{paths}])")
            else:
                con.register(table.name, table.schema.empty_table())
        return con

    def _file_for(self, table: Table, row: Mapping[str, Any]) -> Path:
        stem = (
            "all"
            if table.partition_by is None
            else f"{table.partition_by}={row[table.partition_by]}"
        )
        return self.data_dir / table.name / f"{stem}.parquet"

    def _merge_into(self, table: Table, file: Path, new: pa.Table) -> None:
        if file.exists():
            with duckdb.connect() as con:
                con.register("old", pq.read_table(file, schema=table.schema))
                con.register("new", new)
                match = " AND ".join(f"old.{k} = new.{k}" for k in table.key)
                merged = con.sql(
                    "SELECT old.* FROM old WHERE NOT EXISTS "
                    f"(SELECT 1 FROM new WHERE {match}) UNION ALL BY NAME SELECT * FROM new"
                ).to_arrow_table()
            new = merged.select(table.schema.names).cast(table.schema)
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".parquet.tmp")
        pq.write_table(new, tmp)
        os.replace(tmp, file)
