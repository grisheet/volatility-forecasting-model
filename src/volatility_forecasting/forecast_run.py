"""Write a reproducible forecast and label run from a verified snapshot."""

import json
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from volatility_forecasting.data.returns import load_returns
from volatility_forecasting.data.source import sha256
from volatility_forecasting.forecast_config import (
    TRADING_SESSIONS_PER_YEAR,
    ForecastConfig,
)
from volatility_forecasting.targets import Target, build_targets
from volatility_forecasting.walk_forward import Forecast, generate_forecasts

FORECAST_FIELDS = pa.schema(
    [
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("origin", pa.date32(), nullable=False),
        pa.field("origin_close_utc", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("period", pa.string(), nullable=False),
        pa.field("model", pa.string(), nullable=False),
        pa.field("horizon", pa.int64(), nullable=False),
        pa.field("fit_through", pa.date32()),
        pa.field("contiguous_returns", pa.int64(), nullable=False),
        pa.field("annualized_variance", pa.float64()),
        pa.field("volatility_pct", pa.float64()),
        pa.field("status", pa.string(), nullable=False),
    ]
)
TARGET_FIELDS = pa.schema(
    [
        pa.field("symbol", pa.string(), nullable=False),
        pa.field("origin", pa.date32(), nullable=False),
        pa.field("period", pa.string(), nullable=False),
        pa.field("horizon", pa.int64(), nullable=False),
        pa.field("target_end", pa.date32()),
        pa.field("annualized_variance", pa.float64()),
        pa.field("volatility_pct", pa.float64()),
        pa.field("status", pa.string(), nullable=False),
    ]
)


@dataclass(frozen=True, slots=True)
class RunSummary:
    data_kind: str
    symbols: int
    forecast_rows: int
    target_rows: int
    forecasts_available: int
    targets_available: int
    garch_refits: int
    garch_refit_failures: int


def run_forecast(snapshot: Path, config_path: Path, output: Path) -> RunSummary:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"forecast destination already exists: {output}")
    config_bytes = config_path.read_bytes()
    config = ForecastConfig.parse(config_bytes)
    panel = load_returns(snapshot)
    if (
        not panel.study.start
        <= config.development_start
        <= config.end
        <= panel.study.end
    ):
        raise ValueError("forecast period must be inside the snapshot study range")

    forecasts: list[Forecast] = []
    targets: list[Target] = []
    refits: list[dict[str, object]] = []
    states: list[dict[str, object]] = []
    for symbol, sessions in panel.series.items():
        outcome = generate_forecasts(symbol, sessions, config)
        forecasts.extend(outcome.forecasts)
        refits.extend(outcome.refits)
        states.extend(outcome.states.values())
        targets.extend(build_targets(symbol, sessions, config))

    if {target.period for target in targets} != {"development", "holdout"}:
        raise ValueError(
            "forecast config must select both development and holdout origins"
        )

    summary = RunSummary(
        panel.data_kind,
        len(panel.series),
        len(forecasts),
        len(targets),
        sum(row.status == "ok" for row in forecasts),
        sum(row.status == "ok" for row in targets),
        len(refits),
        sum(refit["status"] == "fit_failed" for refit in refits),
    )
    attributes = {
        "schema_version": "1",
        "data_kind": panel.data_kind,
        "observations_sha256": panel.observations_sha256,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".forecast-", dir=output.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        pq.write_table(
            pa.Table.from_pylist(
                [asdict(row) for row in forecasts],
                schema=FORECAST_FIELDS.with_metadata(attributes),
            ),
            stage / "forecasts.parquet",
            compression="zstd",
        )
        pq.write_table(
            pa.Table.from_pylist(
                [asdict(row) for row in targets],
                schema=TARGET_FIELDS.with_metadata(attributes),
            ),
            stage / "targets.parquet",
            compression="zstd",
        )
        (stage / "forecast.toml").write_bytes(config_bytes)
        write_json(stage / "garch_refits.json", refits)
        write_json(stage / "model_states.json", states)
        write_json(
            stage / "manifest.json",
            {
                "schema_version": 1,
                "data_kind": panel.data_kind,
                "snapshot_manifest_sha256": panel.manifest_sha256,
                "observations_sha256": panel.observations_sha256,
                "annualization_sessions": TRADING_SESSIONS_PER_YEAR,
                "summary": asdict(summary),
                "forecast_status_counts": status_counts(forecasts),
                "target_status_counts": status_counts(targets),
                "software": {
                    name: version(name)
                    for name in (
                        "volatility-forecasting-model",
                        "arch",
                        "numpy",
                        "scipy",
                        "pyarrow",
                    )
                },
                "sha256": {
                    path.name: sha256(path.read_bytes())
                    for path in sorted(stage.iterdir())
                },
            },
        )
        stage.rename(output)
    return summary


def status_counts(rows: Iterable[Forecast | Target]) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    for row in rows:
        counts.setdefault(row.period, Counter())[row.status] += 1
    return {period: dict(statuses) for period, statuses in counts.items()}


def write_json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
