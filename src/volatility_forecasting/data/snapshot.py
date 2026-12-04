"""Create an auditable local snapshot and a typed observation dataset."""

import json
import tempfile
from dataclasses import asdict, dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from volatility_forecasting.config import StudyConfig
from volatility_forecasting.data.calendar import CALENDAR, session_closes
from volatility_forecasting.data.prices import (
    CSV_FIELDS,
    Observation,
    build_observations,
    parse_bars,
)
from volatility_forecasting.data.source import SourceMetadata, sha256

OBSERVATION_SCHEMA = pa.schema(
    [
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("session", pa.date32(), nullable=False),
        pa.field("session_close_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("close", pa.float64()),
        pa.field("cash_distribution", pa.float64()),
        pa.field("split_ratio", pa.float64()),
        pa.field("log_total_return", pa.float64()),
        pa.field("return_status", pa.string(), nullable=False),
        pa.field("large_return", pa.bool_()),
    ]
)


@dataclass(frozen=True, slots=True)
class SnapshotSummary:
    data_kind: str
    symbols: int
    expected_rows: int
    bars: int
    missing_bars: int
    valid_returns: int
    large_returns: int


def ingest(
    prices_path: Path, metadata_path: Path, config_path: Path, output: Path
) -> SnapshotSummary:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"snapshot destination already exists: {output}")

    config_bytes = config_path.read_bytes()
    config = StudyConfig.parse(config_bytes)
    price_bytes = prices_path.read_bytes()
    metadata_bytes = metadata_path.read_bytes()
    source = SourceMetadata.parse(metadata_bytes, price_bytes, config)

    closes = session_closes(config.start, config.end)
    if not closes:
        raise ValueError("requested range contains no exchange sessions")
    if source.retrieved_at < max(closes.values()):
        raise ValueError(
            "retrieved_at precedes the last requested exchange session close"
        )

    bars = parse_bars(price_bytes, config, set(closes))
    observations = build_observations(config, closes, bars)
    summary = SnapshotSummary(
        data_kind=source.data_kind,
        symbols=len(config.symbols),
        expected_rows=len(observations),
        bars=len(bars),
        missing_bars=len(observations) - len(bars),
        valid_returns=sum(row.log_total_return is not None for row in observations),
        large_returns=sum(row.large_return is True for row in observations),
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ingest-", dir=output.parent) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        copied = {
            "prices.csv": price_bytes,
            "source.toml": metadata_bytes,
            "study.toml": config_bytes,
        }
        for name, data in copied.items():
            (stage / name).write_bytes(data)
        dataset = stage / "observations.parquet"
        schema = OBSERVATION_SCHEMA.with_metadata(
            {
                "schema_version": "1",
                "data_kind": source.data_kind,
                "input_sha256": source.sha256,
            }
        )
        table = pa.Table.from_pylist(
            [asdict(row) for row in observations], schema=schema
        )
        pq.write_table(table, dataset, compression="zstd")

        files = {name: sha256(data) for name, data in copied.items()}
        files[dataset.name] = sha256(dataset.read_bytes())
        manifest = {
            "schema_version": 1,
            "source": {
                **asdict(source),
                "retrieved_at": source.retrieved_at.isoformat().replace("+00:00", "Z"),
                "requested_start": source.requested_start.isoformat(),
                "requested_end": source.requested_end.isoformat(),
            },
            "calendar": CALENDAR,
            "csv_fields": CSV_FIELDS,
            "large_return_threshold": config.large_return_threshold,
            "summary": asdict(summary),
            "coverage": coverage(config.symbols, observations),
            "sha256": files,
            "software": {
                name: version(name)
                for name in (
                    "volatility-forecasting-model",
                    "exchange-calendars",
                    "pyarrow",
                )
            },
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.rename(output)
    return summary


def coverage(
    symbols: tuple[str, ...], observations: list[Observation]
) -> dict[str, dict[str, str | int | list[str]]]:
    result: dict[str, dict[str, str | int | list[str]]] = {}
    for symbol in symbols:
        rows = [row for row in observations if row.symbol == symbol]
        observed: list[date] = [row.session for row in rows if row.close is not None]
        result[symbol] = {
            "first_bar": observed[0].isoformat(),
            "last_bar": observed[-1].isoformat(),
            "observed_bars": len(observed),
            "valid_returns": sum(row.log_total_return is not None for row in rows),
            "missing_sessions": [
                row.session.isoformat()
                for row in rows
                if row.return_status == "missing_bar"
            ],
            "returns_after_missing_bar": [
                row.session.isoformat()
                for row in rows
                if row.return_status == "missing_previous_bar"
            ],
            "large_return_sessions": [
                row.session.isoformat() for row in rows if row.large_return
            ],
        }
    return result
