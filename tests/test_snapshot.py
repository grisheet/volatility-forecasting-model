import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import NoReturn

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from volatility_forecasting.data.snapshot import SnapshotSummary, ingest

FIXTURES = Path(__file__).parent / "fixtures"
PRICES = FIXTURES / "synthetic-prices.csv"
METADATA = FIXTURES / "synthetic-source.toml"
CONFIG = FIXTURES / "synthetic-study.toml"


def revised_prices(tmp_path: Path, data: bytes) -> tuple[Path, Path]:
    prices = tmp_path / "prices.csv"
    prices.write_bytes(data)
    metadata = tmp_path / "source.toml"
    digest = hashlib.sha256(data).hexdigest()
    metadata.write_text(
        re.sub(
            r'^sha256 = ".*"$',
            f'sha256 = "{digest}"',
            METADATA.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        ),
        encoding="utf-8",
    )
    return prices, metadata


def test_ingest_actions_gaps_and_manifest(tmp_path: Path) -> None:
    snapshot = tmp_path / "result"
    summary = ingest(PRICES, METADATA, CONFIG, snapshot)

    assert summary == SnapshotSummary("synthetic", 2, 12, 11, 1, 8, 0)
    table = pq.read_table(snapshot / "observations.parquet")
    assert table.schema.field("session").type == pa.date32()
    assert table.schema.field("session_close_utc").type == pa.timestamp("us", tz="UTC")
    assert table.schema.field("log_total_return").type == pa.float64()
    assert table.schema.metadata[b"data_kind"] == b"synthetic"
    assert (
        table.schema.metadata[b"input_sha256"].decode()
        == hashlib.sha256(PRICES.read_bytes()).hexdigest()
    )
    demo_a = [row for row in table.to_pylist() if row["symbol"] == "DEMO_A"]
    assert [row["return_status"] for row in demo_a] == [
        "no_previous_session",
        "ok",
        "ok",
        "ok",
        "missing_bar",
        "missing_previous_bar",
    ]
    returns = [row["log_total_return"] for row in demo_a]
    assert returns == [
        None,
        pytest.approx(math.log(1.02)),
        pytest.approx(0),
        pytest.approx(0),
        None,
        None,
    ]
    assert demo_a[3]["session_close_utc"] == datetime(2024, 11, 29, 18, tzinfo=UTC)
    assert demo_a[4]["close"] is None
    assert demo_a[5]["close"] == 51
    assert demo_a[5]["large_return"] is None

    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"]["data_kind"] == "synthetic"
    assert manifest["source"]["retrieved_at"] == "2024-12-03T22:00:00Z"
    assert manifest["coverage"]["DEMO_A"]["missing_sessions"] == ["2024-12-02"]
    assert manifest["coverage"]["DEMO_A"]["returns_after_missing_bar"] == ["2024-12-03"]
    assert manifest["coverage"]["DEMO_A"]["observed_bars"] == 5
    assert set(manifest["sha256"]) == {
        "observations.parquet",
        "prices.csv",
        "study.toml",
        "source.toml",
    }
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((snapshot / name).read_bytes()).hexdigest() == digest
    assert (snapshot / "prices.csv").read_bytes() == PRICES.read_bytes()
    assert (snapshot / "source.toml").read_bytes() == METADATA.read_bytes()
    assert (snapshot / "study.toml").read_bytes() == CONFIG.read_bytes()


def test_simultaneous_reverse_split_and_distribution(tmp_path: Path) -> None:
    data = PRICES.read_bytes().replace(
        b"2024-11-27,DEMO_A,51,0,2", b"2024-11-27,DEMO_A,202,2,0.5"
    )
    prices, metadata = revised_prices(tmp_path, data)
    output = tmp_path / "output"
    ingest(prices, metadata, CONFIG, output)
    table = pq.read_table(output / "observations.parquet")
    affected = [
        row
        for row in table.to_pylist()
        if row["symbol"] == "DEMO_A" and row["session"] == date(2024, 11, 27)
    ]
    assert affected[0]["log_total_return"] == pytest.approx(0)


def test_unexplained_jump_remains_visible(tmp_path: Path) -> None:
    data = PRICES.read_bytes().replace(
        b"2024-12-03,DEMO_B,26.75", b"2024-12-03,DEMO_B,53"
    )
    prices, metadata = revised_prices(tmp_path, data)
    output = tmp_path / "output"
    summary = ingest(prices, metadata, CONFIG, output)
    assert summary.large_returns == 1
    last = pq.read_table(output / "observations.parquet").to_pylist()[-1]
    assert last["large_return"] is True
    assert last["log_total_return"] == pytest.approx(math.log(2))


def test_shuffled_input_and_later_actions_preserve_earlier_rows(tmp_path: Path) -> None:
    header, *bars = PRICES.read_bytes().splitlines(keepends=True)
    later = b"2024-12-03,DEMO_B,53,0,2\n"
    shuffled = header + later + b"".join(reversed(bars[:-1]))
    prices, metadata = revised_prices(tmp_path, shuffled)
    before = tmp_path / "original"
    after = tmp_path / "modified"
    ingest(PRICES, METADATA, CONFIG, before)
    ingest(prices, metadata, CONFIG, after)

    original = pq.read_table(before / "observations.parquet").to_pylist()
    modified = pq.read_table(after / "observations.parquet").to_pylist()
    assert original[:-1] == modified[:-1]
    assert original[-1]["log_total_return"] != modified[-1]["log_total_return"]


@pytest.mark.parametrize(
    ("row", "error"),
    [
        (b"2024-11-25,DEMO_A,100,0,1", "duplicate bar"),
        (b"2024-11-28,DEMO_A,100,0,1", "not an exchange session"),
        (b"2024-11-22,DEMO_A,100,0,1", "outside the requested range"),
        (b"2024-11-26,OTHER,100,0,1", "unexpected symbol"),
        (b"2024-11-26,DEMO_A,0,0,1", "must be positive"),
        (b"2024-11-26,DEMO_A,100,-1,1", "nonnegative"),
        (b"2024-11-26,DEMO_A,100,0,0", "must be positive"),
        (b"2024-11-26,DEMO_A,100,0,Inf", "split_ratio must be finite"),
        (b"2024-11-26,DEMO_A,NaN,0,1", "close must be finite"),
        (b"2024-11-26,DEMO_A,100,0", "expected 5 fields"),
        (b'2024-11-26,DEMO_A,"100",0,"1', "malformed CSV"),
    ],
)
def test_reject_invalid_prices(row: bytes, error: str, tmp_path: Path) -> None:
    prices, metadata = revised_prices(tmp_path, PRICES.read_bytes() + row + b"\n")
    with pytest.raises(ValueError, match=error):
        ingest(prices, metadata, CONFIG, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_reject_entirely_missing_symbol(tmp_path: Path) -> None:
    data = b"".join(
        row
        for row in PRICES.read_bytes().splitlines(keepends=True)
        if b"DEMO_B" not in row
    )
    prices, metadata = revised_prices(tmp_path, data)
    with pytest.raises(ValueError, match="no bars for study symbols: DEMO_B"):
        ingest(prices, metadata, CONFIG, tmp_path / "output")


@pytest.mark.parametrize(
    ("before", "after", "error"),
    [
        ("2024-12-03T22:00:00Z", "2024-12-03T20:59:00Z", "precedes the last"),
        ("2024-12-03T22:00:00Z", "2024-12-03T22:00:00-05:00", "UTC TOML timestamp"),
        ("2024-11-25", "2024-11-26", "requested range must match"),
        ('DEMO_B = "DEMO_B"', 'DEMO_B = "DEMO_A"', "must be distinct"),
        (
            "unadjusted_close_with_cash_and_splits",
            "adjusted_close",
            "price_basis must be",
        ),
    ],
)
def test_reject_incompatible_metadata(
    before: str, after: str, error: str, tmp_path: Path
) -> None:
    metadata = tmp_path / "source.toml"
    metadata.write_text(
        METADATA.read_text(encoding="utf-8").replace(before, after), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=error):
        ingest(PRICES, metadata, CONFIG, tmp_path / "output")


def test_csv_checksum_mismatch(tmp_path: Path) -> None:
    prices = tmp_path / "changed.csv"
    prices.write_bytes(PRICES.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sha256 does not match"):
        ingest(prices, METADATA, CONFIG, tmp_path / "output")


def test_repeatable_snapshot_and_no_overwrite(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    ingest(PRICES, METADATA, CONFIG, first)
    ingest(PRICES, METADATA, CONFIG, second)
    manifest = first / "manifest.json"
    original = manifest.read_bytes()
    assert original == (second / manifest.name).read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        ingest(PRICES, METADATA, CONFIG, first)
    assert manifest.read_bytes() == original


def test_write_failure_leaves_no_partial_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_write(*args: object, **kwargs: object) -> NoReturn:
        raise OSError("simulated disk failure")

    monkeypatch.setattr(pq, "write_table", fail_write)
    with pytest.raises(OSError, match="simulated disk failure"):
        ingest(PRICES, METADATA, CONFIG, tmp_path / "output")
    assert not list(tmp_path.iterdir())


def test_cli_returns_json_summary_and_clean_error(tmp_path: Path) -> None:
    output = tmp_path / "output"
    command = [
        sys.executable,
        "-m",
        "volatility_forecasting.cli",
        "ingest",
        "--input",
        str(PRICES),
        "--source-metadata",
        str(METADATA),
        "--config",
        str(CONFIG),
        "--output",
        str(output),
    ]
    first = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(first.stdout)["valid_returns"] == 8
    assert json.loads(first.stderr)["event"] == "snapshot_written"
    second = subprocess.run(command, capture_output=True, text=True, check=False)
    assert second.returncode == 1
    assert second.stdout == ""
    assert json.loads(second.stderr)["event"] == "ingest_failed"
