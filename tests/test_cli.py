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
