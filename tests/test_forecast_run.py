import json
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from volatility_forecasting.data.returns import load_returns
from volatility_forecasting.data.snapshot import ingest
from volatility_forecasting.data.source import sha256
from volatility_forecasting.forecast_config import ForecastConfig
from volatility_forecasting.forecast_run import run_forecast
from volatility_forecasting.models import restore_model
from volatility_forecasting.walk_forward import generate_forecasts

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic_snapshot(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("walk-forward")
    inputs = base / "inputs"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/make_synthetic_study.py"),
            "--output",
            str(inputs),
        ],
        check=True,
    )
    config = inputs / "study.toml"
    snapshot = base / "snapshot"
    ingest(inputs / "prices.csv", inputs / "source.toml", config, snapshot)
    return snapshot, config


def test_forecast_cli_produces_linked_artifacts(
    synthetic_snapshot: tuple[Path, Path], tmp_path: Path
) -> None:
    snapshot, config = synthetic_snapshot
    output = tmp_path / "forecast"
    command = [
        sys.executable,
        "-m",
        "volatility_forecasting.cli",
        "forecast",
        "--snapshot",
        str(snapshot),
        "--config",
        str(config),
        "--output",
        str(output),
    ]
    first = subprocess.run(command, capture_output=True, text=True, check=True)
    summary = json.loads(first.stdout)
    assert json.loads(first.stderr)["event"] == "forecast_written"
    assert summary["data_kind"] == "synthetic"
    assert summary["symbols"] == 2
    assert summary["forecast_rows"] == 2232
    assert summary["target_rows"] == 744
    assert summary["targets_available"] == 636
    assert summary["garch_refits"] == 52

    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["snapshot_manifest_sha256"] == sha256(
        (snapshot / "manifest.json").read_bytes()
    )
    assert manifest["summary"] == summary
    for filename, digest in manifest["sha256"].items():
        assert sha256((output / filename).read_bytes()) == digest
    forecast_table = pq.read_table(output / "forecasts.parquet")
    targets_table = pq.read_table(output / "targets.parquet")
    assert forecast_table.schema.metadata[b"data_kind"] == b"synthetic"
    targets = {
        (row["symbol"], row["origin"], row["horizon"], row["period"])
        for row in targets_table.to_pylist()
    }
    matched = {
        (row["symbol"], row["origin"], row["horizon"], row["period"])
        for row in forecast_table.to_pylist()
    }
    assert matched == targets
    garch_forecasts = [
        row
        for row in forecast_table.to_pylist()
        if row["model"] == "garch" and row["status"] == "ok"
    ]
    assert garch_forecasts
    assert all(row["fit_through"] <= row["origin"] for row in garch_forecasts)
    states = json.loads((output / "model_states.json").read_bytes())
    assert {state["model"] for state in states} == {"rolling", "ewma", "garch"}
    for state in states:
        assert len(restore_model(state).forecast(21)) == 21

    attempt = subprocess.run(command, capture_output=True, text=True, check=False)
    assert attempt.returncode == 1
    assert json.loads(attempt.stderr)["event"] == "forecast_failed"


def test_future_changes_leave_earlier_forecasts_and_refits_unchanged(
    synthetic_snapshot: tuple[Path, Path],
) -> None:
    snapshot, config_file = synthetic_snapshot
    sessions = load_returns(snapshot).series["SIM_A"]
    config = ForecastConfig.parse(config_file.read_bytes())
    cutoff = date(2023, 3, 10)
    altered = tuple(
        replace(session, value=session.value * 2)
        if session.session > cutoff and session.value is not None
        else session
        for session in sessions
    )
    original = generate_forecasts("SIM_A", sessions, config)
    modified = generate_forecasts("SIM_A", altered, config)
    assert [row for row in original.forecasts if row.origin <= cutoff] == [
        row for row in modified.forecasts if row.origin <= cutoff
    ]
    assert [
        row for row in original.refits if str(row["origin"]) <= cutoff.isoformat()
    ] == [row for row in modified.refits if str(row["origin"]) <= cutoff.isoformat()]
    assert any(
        row.model == "garch" and row.origin <= cutoff and row.status == "ok"
        for row in original.forecasts
    )
    assert original.forecasts != modified.forecasts


def test_rejects_snapshot_tampering_before_writing(
    synthetic_snapshot: tuple[Path, Path], tmp_path: Path
) -> None:
    snapshot, config = synthetic_snapshot
    tampered = tmp_path / "tampered"
    shutil.copytree(snapshot, tampered)
    with (tampered / "observations.parquet").open("ab") as stream:
        stream.write(b"tampered")
    output = tmp_path / "result"
    with pytest.raises(ValueError, match="observations.parquet SHA-256 mismatch"):
        run_forecast(tampered, config, output)
    assert not output.exists()


def test_rejects_forecast_end_outside_snapshot(
    synthetic_snapshot: tuple[Path, Path], tmp_path: Path
) -> None:
    snapshot, config = synthetic_snapshot
    invalid = tmp_path / "forecast.toml"
    invalid.write_text(
        config.read_text(encoding="utf-8").replace(
            "end = 2023-06-30", "end = 2023-07-01"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="inside the snapshot study range"):
        run_forecast(snapshot, invalid, tmp_path / "result")
