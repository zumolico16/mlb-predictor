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


def _ingest_two_seasons(data):
    for start, end in [("2024-08-27", "2024-08-28"), ("2026-07-17", "2026-07-18")]:
        main(["ingest", "--from", start, "--to", end, "--data-dir", str(data),
              "--replay", str(FIXTURES)])  # fmt: skip


def test_evaluate_command_walks_forward_and_saves_the_report(tmp_path, capsys):
    data = tmp_path / "data"
    _ingest_two_seasons(data)

    argv = ["evaluate", "--model", "elo", "--from", "2025", "--to", "2026",
            "--param", "k=6", "--data-dir", str(data),
            "--now", "2026-12-11T12:00:00+00:00"]  # fmt: skip
    assert main(argv) == 0

    rows = Store(data).query("SELECT season, n_games, params FROM evaluation_reports")
    assert [(r["season"], r["n_games"]) for r in rows] == [
        (2026, 29)
    ]  # the PPD game is stored once, as played
    assert '"k": 6.0' in rows[0]["params"]
    out = capsys.readouterr().out
    assert "2026" in out
    assert "log-loss" in out


def test_train_command_saves_a_versioned_model(tmp_path, capsys):
    data = tmp_path / "data"
    _ingest_two_seasons(data)

    argv = ["train", "--model", "elo", "--data-dir", str(data),
            "--now", "2026-12-11T12:00:00+00:00"]  # fmt: skip
    assert main(argv) == 0

    rows = Store(data).query("SELECT version, training_seasons, metrics FROM models")
    assert [(r["version"], r["training_seasons"]) for r in rows] == [
        ("elo-20261211T120000Z", [2024, 2026])
    ]
    assert "log_loss" in rows[0]["metrics"]
    assert "elo-20261211T120000Z" in capsys.readouterr().out


def test_stats_command_loads_boxscores_of_ingested_games(tmp_path, capsys):
    data = tmp_path / "data"
    common = ["--date", "2026-10-28", "--data-dir", str(data), "--replay", str(FIXTURES)]

    main(["ingest", *common])
    assert main(["stats", *common]) == 0

    assert Store(data).query("SELECT count(*) AS n FROM pitcher_appearances") == [{"n": 11}]
    assert "2026-10-28: stats of 1 games loaded, 0 left to load" in capsys.readouterr().out


def test_run_command_makes_the_morning_predictions_at_a_simulated_time(tmp_path, capsys):
    data = tmp_path / "data"
    main(["ingest", "--date", "2026-07-17", "--data-dir", str(data), "--replay", str(FIXTURES)])
    main(["train", "--model", "elo", "--data-dir", str(data), "--now", "2026-07-18T05:00:00-04:00"])
    argv = ["run", "--mode", "morning", "--now", "2026-07-18T10:00:00-04:00",
            "--data-dir", str(data), "--replay", str(FIXTURES)]  # fmt: skip

    assert main(argv) == 0
    assert main(argv) == 0

    rows = Store(data).query("SELECT kind, count(*) AS n FROM predictions GROUP BY kind")
    assert rows == [{"kind": "morning", "n": 15}]
    out = capsys.readouterr().out
    assert "2026-07-18 morning: 15 predictions written" in out
    assert "2026-07-18 morning: 0 predictions written, 15 skipped" in out


def test_run_command_off_season_says_so(tmp_path, capsys):
    argv = ["run", "--mode", "morning", "--now", "2026-12-11T10:00:00-05:00",
            "--data-dir", str(tmp_path / "data"), "--replay", str(FIXTURES)]  # fmt: skip

    assert main(argv) == 0
    assert "2026-12-11 morning: no eligible games (off-season), nothing written" in (
        capsys.readouterr().out
    )


def test_run_command_night_records_the_previous_days_results(tmp_path, capsys):
    argv = ["run", "--mode", "night", "--now", "2026-07-18T04:00:00-04:00",
            "--data-dir", str(tmp_path / "data"), "--replay", str(FIXTURES)]  # fmt: skip

    assert main(argv) == 0
    assert "2026-07-17 night: results of 14 games recorded" in capsys.readouterr().out


def test_run_command_does_nothing_outside_the_expected_new_york_hour(tmp_path, capsys):
    # The workflow's UTC cron fires at 14:00 and 15:00 UTC to hit 10:00 ET both
    # in summer (EDT, UTC-4) and in winter (EST, UTC-5); only one run is meant.
    data = tmp_path / "data"
    argv = ["run", "--mode", "morning", "--expect-et-hour", "10", "--now", "2026-07-18T15:00:00Z",
            "--data-dir", str(data), "--replay", str(tmp_path / "no-fixtures")]  # fmt: skip

    assert main(argv) == 0
    assert not data.exists()
    assert "11:00 ET, not the expected hour (10): nothing done" in capsys.readouterr().out


def test_run_command_expected_hours_can_be_a_range(tmp_path, capsys):
    argv = ["run", "--mode", "night", "--expect-et-hour", "11-22",
            "--now", "2026-07-18T04:00:00-04:00",
            "--data-dir", str(tmp_path / "data"), "--replay", str(FIXTURES)]  # fmt: skip
    assert main(argv) == 0
    assert "04:00 ET, not the expected hour (11-22): nothing done" in capsys.readouterr().out

    argv[3:5] = ["--expect-et-hour", "3-4"]
    assert main(argv) == 0
    assert "2026-07-17 night: results of 14 games recorded" in capsys.readouterr().out


def test_backtest_cadence_command_saves_a_report_per_cadence_and_picks_one(tmp_path, capsys):
    data = tmp_path / "data"
    _ingest_two_seasons(data)

    argv = ["backtest-cadence", "--model", "elo", "--from", "2026", "--to", "2026",
            "--cadences", "season,weekly", "--data-dir", str(data),
            "--now", "2026-12-11T12:00:00+00:00"]  # fmt: skip
    assert main(argv) == 0

    rows = Store(data).query("SELECT report_id FROM evaluation_reports ORDER BY report_id")
    ids = [r["report_id"] for r in rows]
    assert len(ids) == 2
    assert ids[1] == ids[0] + "-weekly"
    out = capsys.readouterr().out
    assert "weekly" in out
    assert "chosen cadence: season" in out  # Elo learns online: retraining adds nothing


def test_simulate_command_adds_the_simulated_predictions_to_the_data_dir(tmp_path, capsys):
    data = tmp_path / "data"
    main(["ingest", "--from", "2026-07-17", "--to", "2026-07-18", "--replay", str(FIXTURES),
          "--data-dir", str(data)])  # fmt: skip
    capsys.readouterr()

    code = main(["simulate", "--from", "2026-07-18", "--to", "2026-07-18", "--model", "elo",
                 "--data-dir", str(data)])  # fmt: skip

    assert code == 0
    out = capsys.readouterr().out
    assert "2026-07-18: 15 morning, 15 final, trained elo-20260718T090000Z" in out
    assert "1 days (1 with games), 30 predictions added" in out


def test_run_command_can_replay_a_store_of_past_games_as_known_at_now(tmp_path, capsys):
    # The workflow rehearsal runs the pipeline over past days: the store's games
    # as they were at --now stand in for the live API.
    truth = tmp_path / "truth"
    for command in ("ingest", "stats"):
        main([command, "--date", "2026-07-17", "--data-dir", str(truth), "--replay", str(FIXTURES)])
    capsys.readouterr()
    night = ["run", "--mode", "night", "--now", "2026-07-18T04:00:00-04:00"]

    main([*night, "--data-dir", str(tmp_path / "api"), "--replay", str(FIXTURES)])
    from_api = capsys.readouterr().out
    assert main([*night, "--data-dir", str(tmp_path / "data"), "--replay-store", str(truth)]) == 0

    assert capsys.readouterr().out == from_api
    assert from_api.startswith("2026-07-17 night: results of 14 games recorded")
    assert Store(tmp_path / "data").query(
        "SELECT count(DISTINCT game_pk) AS n FROM pitcher_appearances"
    ) == Store(tmp_path / "api").query(
        "SELECT count(DISTINCT game_pk) AS n FROM pitcher_appearances"
    )
