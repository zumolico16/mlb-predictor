from pathlib import Path

from mlb_predictor.cli import main
from mlb_predictor.store import Store

FIXTURES = Path(__file__).parent / "fixtures" / "statsapi"


def test_ingest_command_loads_a_day_into_the_data_dir(tmp_path, capsys):
    data = tmp_path / "data"

    exit_code = main(
        ["ingest", "--date", "2026-07-17", "--data-dir", str(data), "--replay", str(FIXTURES)]
    )

    assert exit_code == 0
    assert Store(data).query("SELECT count(*) AS n FROM games") == [{"n": 14}]
    assert "2026-07-17: 14 games" in capsys.readouterr().out


def test_ingest_command_loads_a_date_range(tmp_path, capsys):
    data = tmp_path / "data"

    main(["ingest", "--from", "2026-07-17", "--to", "2026-07-18", "--data-dir", str(data),
          "--replay", str(FIXTURES)])  # fmt: skip

    assert Store(data).query("SELECT count(*) AS n FROM games") == [{"n": 29}]
    assert "2026-07-17..2026-07-18: 29 games" in capsys.readouterr().out


def test_update_command_runs_the_daily_update_at_a_simulated_time(tmp_path, capsys):
    data = tmp_path / "data"
    argv = ["update", "--now", "2026-07-18T04:00:00-04:00", "--data-dir", str(data),
            "--replay", str(FIXTURES)]  # fmt: skip

    assert main(argv) == 0
    assert main(argv) == 0

    assert Store(data).query("SELECT count(*) AS n FROM games") == [{"n": 29}]
    assert "2026-07-17..2026-07-18: 29 games" in capsys.readouterr().out


def test_stats_command_loads_boxscores_of_ingested_games(tmp_path, capsys):
    data = tmp_path / "data"
    common = ["--date", "2026-10-28", "--data-dir", str(data), "--replay", str(FIXTURES)]

    main(["ingest", *common])
    assert main(["stats", *common]) == 0

    assert Store(data).query("SELECT count(*) AS n FROM pitcher_appearances") == [{"n": 11}]
    assert "2026-10-28: stats of 1 games loaded, 0 left to load" in capsys.readouterr().out
