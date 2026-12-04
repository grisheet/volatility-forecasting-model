import base64
import csv
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from PIL import Image

from volatility_forecasting.data.snapshot import ingest
from volatility_forecasting.data.source import sha256
from volatility_forecasting.evaluation.report import run_report
from volatility_forecasting.forecast_run import run_forecast, write_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def study(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    base = tmp_path_factory.mktemp("research-report")
    inputs, snapshot, output = (base / name for name in ("inputs", "snapshot", "run"))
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
    ingest(inputs / "prices.csv", inputs / "source.toml", config, snapshot)
    run_forecast(snapshot, config, output)
    return snapshot, output, config


def test_report_cli_outputs_auditable_scores_and_embedded_plots(
    study: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    snapshot, run, config = study
    output = tmp_path / "report"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "volatility_forecasting.cli",
            "report",
            "--snapshot",
            str(snapshot),
            "--run",
            str(run),
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(result.stdout)
    assert summary["data_kind"] == "synthetic"
    assert summary["holdout_matched_origin_horizons"] > 0
    assert summary["score_rows"] == 126
    assert json.loads(result.stderr)["event"] == "report_written"
    page = (output / "report.html").read_text(encoding="utf-8")
    assert "Synthetic demonstration" in page
    assert "Synthetic example window" in page
    images = re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", page)
    assert len(images) == 4
    for image in images:
        with Image.open(io.BytesIO(base64.b64decode(image))) as plot:
            assert plot.width >= 600 and plot.height >= 200
            plot.verify()
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["summary"] == summary
    assert manifest["forecast_manifest_sha256"] == sha256(
        (run / "manifest.json").read_bytes()
    )
    for name, digest in manifest["sha256"].items():
        assert sha256((output / name).read_bytes()) == digest
    with (output / "scores.csv").open(encoding="utf-8", newline="") as stream:
        scores = list(csv.DictReader(stream))
    assert len(scores) == 126
    assert all(row["data_kind"] == "synthetic" for row in scores)
    assert (
        sum(
            int(row["matched"])
            for row in scores
            if (row["period"], row["segment"], row["model"])
            == ("holdout", "all", "rolling")
        )
        == summary["holdout_matched_origin_horizons"]
    )
    with pytest.raises(FileExistsError, match="already exists"):
        run_report(snapshot, run, config, output)


def test_report_rejects_forged_target_even_with_updated_checksum(
    study: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    snapshot, run, config = study
    tampered = tmp_path / "tampered"
    shutil.copytree(run, tampered)
    target = tampered / "targets.parquet"
    table = pq.read_table(target).slice(1)
    pq.write_table(table, target)
    manifest = json.loads((tampered / "manifest.json").read_bytes())
    manifest["sha256"]["targets.parquet"] = sha256(target.read_bytes())
    write_json(tampered / "manifest.json", manifest)
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="missing expected labels"):
        run_report(snapshot, tampered, config, output)
    assert not output.exists()
