"""Read linked run artifacts and verify that their keys match the source grid."""

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from volatility_forecasting.data.returns import ReturnPanel, load_returns
from volatility_forecasting.data.source import sha256
from volatility_forecasting.forecast_config import (
    TRADING_SESSIONS_PER_YEAR,
    ForecastConfig,
    Period,
)
from volatility_forecasting.forecast_run import FORECAST_FIELDS, TARGET_FIELDS
from volatility_forecasting.models import EWMA, GARCH, RollingVariance
from volatility_forecasting.targets import Target, build_targets

MODELS = (RollingVariance.name, EWMA.name, GARCH.name)
BASELINE = RollingVariance.name


@dataclass(slots=True)
class EvaluationPoint:
    symbol: str
    origin: date
    session_index: int
    period: Period
    horizon: int
    realized: float | None
    forecasts: dict[str, float | None]


@dataclass(frozen=True, slots=True)
class EvaluationInput:
    panel: ReturnPanel
    forecast_config: ForecastConfig
    run_manifest_sha256: str
    points: list[EvaluationPoint]
    refits: list[dict[str, object]]
    coverage: dict[str, Any]


def load_evaluation(snapshot: Path, run: Path) -> EvaluationInput:
    panel = load_returns(snapshot)
    snapshot_manifest = (snapshot / "manifest.json").read_bytes()
    if sha256(snapshot_manifest) != panel.manifest_sha256:
        raise ValueError("snapshot manifest changed during evaluation")
    manifest_raw = (run / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("data_kind") != panel.data_kind
        or manifest.get("observations_sha256") != panel.observations_sha256
        or manifest.get("snapshot_manifest_sha256") != panel.manifest_sha256
        or manifest.get("annualization_sessions") != TRADING_SESSIONS_PER_YEAR
    ):
        raise ValueError("run manifest does not match the supplied snapshot")
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict):
        raise ValueError("run manifest needs artifact hashes")

    def checked_file(name: str) -> bytes:
        raw = (run / name).read_bytes()
        if sha256(raw) != hashes.get(name):
            raise ValueError(f"{name} SHA-256 mismatch")
        return raw

    forecast_config = ForecastConfig.parse(checked_file("forecast.toml"))
    if (
        not panel.study.start
        <= forecast_config.development_start
        <= forecast_config.end
        <= panel.study.end
    ):
        raise ValueError("forecast dates are outside the snapshot range")
    attributes = {
        b"schema_version": b"1",
        b"data_kind": panel.data_kind.encode(),
        b"observations_sha256": panel.observations_sha256.encode(),
    }
    forecast_table = pq.read_table(pa.BufferReader(checked_file("forecasts.parquet")))
    target_table = pq.read_table(pa.BufferReader(checked_file("targets.parquet")))
    for table, expected in (
        (forecast_table, FORECAST_FIELDS),
        (target_table, TARGET_FIELDS),
    ):
        if not table.schema.equals(expected) or table.schema.metadata != attributes:
            raise ValueError("unexpected run Parquet schema or provenance metadata")

    point_index: dict[tuple[str, date, int], EvaluationPoint] = {}
    origin_closes = {}
    labels: dict[tuple[str, date, int], Target] = {}
    for symbol, series in panel.series.items():
        positions = {point.session: i for i, point in enumerate(series)}
        for session in series:
            origin_closes[symbol, session.session] = session.close_utc
        for label in build_targets(symbol, series, forecast_config):
            key = label.symbol, label.origin, label.horizon
            labels[key] = label
            point_index[key] = EvaluationPoint(
                label.symbol,
                label.origin,
                positions[label.origin],
                label.period,
                label.horizon,
                label.annualized_variance,
                {},
            )
    if {point.period for point in point_index.values()} != {"development", "holdout"}:
        raise ValueError("evaluation requires both configured periods")
    check_targets(target_table, labels)
    for row in forecast_table.to_pylist():
        point = point_index.get((row["symbol"], row["origin"], row["horizon"]))
        model, fit_through = row["model"], row["fit_through"]
        if (
            point is None
            or row["period"] != point.period
            or row["origin_close_utc"] != origin_closes[point.symbol, point.origin]
            or model not in MODELS
            or model in point.forecasts
        ):
            raise ValueError("unexpected or duplicate forecast key")
        value = read_variance(row)
        if value is not None:
            if fit_through is None or fit_through > point.origin:
                raise ValueError(
                    "successful forecasts must have a fit date through the origin"
                )
        elif fit_through is not None or row["status"] not in (
            "missing_origin_return",
            "insufficient_contiguous_history",
            "awaiting_refit",
            "fit_failed",
        ):
            raise ValueError("invalid unavailable forecast status")
        point.forecasts[model] = value
    if any(len(point.forecasts) != len(MODELS) for point in point_index.values()):
        raise ValueError("forecast artifact does not cover all expected model keys")

    refits = json.loads(checked_file("garch_refits.json"))
    if not isinstance(refits, list) or any(
        not isinstance(event, dict) for event in refits
    ):
        raise ValueError("GARCH refit artifact must be an array of objects")
    return EvaluationInput(
        panel,
        forecast_config,
        sha256(manifest_raw),
        list(point_index.values()),
        validate_refits(refits, point_index),
        json.loads(snapshot_manifest)["coverage"],
    )


def check_targets(table: pa.Table, labels: dict[tuple[str, date, int], Target]) -> None:
    for row in table.to_pylist():
        label = labels.pop((row["symbol"], row["origin"], row["horizon"]), None)
        if (
            label is None
            or row["period"] != label.period
            or row["status"] != label.status
            or row["target_end"] != label.target_end
        ):
            raise ValueError("target artifact disagrees with the linked snapshot")
        observed, expected = read_variance(row), label.annualized_variance
        if observed != expected and (
            observed is None
            or expected is None
            or not math.isclose(observed, expected, rel_tol=1e-12)
        ):
            raise ValueError("target variance disagrees with the linked snapshot")
    if labels:
        raise ValueError("target artifact is missing expected labels")


def read_variance(row: dict[str, Any]) -> float | None:
    variance = row["annualized_variance"]
    vol = row["volatility_pct"]
    if row["status"] == "ok":
        if (
            variance is None
            or not math.isfinite(variance)
            or variance < 0
            or vol is None
            or not math.isclose(vol, math.sqrt(variance) * 100, rel_tol=1e-12)
        ):
            raise ValueError("invalid variance or volatility units in run artifact")
        return float(variance)
    if variance is not None or vol is not None:
        raise ValueError("unavailable run rows must have null variance and volatility")
    return None


def validate_refits(
    refits: list[dict[str, object]],
    points: dict[tuple[str, date, int], EvaluationPoint],
) -> list[dict[str, object]]:
    origins = {
        (symbol, origin): point.period for (symbol, origin, _), point in points.items()
    }
    events = []
    seen = set()
    for event in refits:
        origin_text, symbol = event.get("origin"), event.get("symbol")
        status = event.get("status")
        if not isinstance(origin_text, str) or not isinstance(symbol, str):
            raise ValueError("invalid GARCH refit origin")
        key = symbol, date.fromisoformat(origin_text)
        if key not in origins or key in seen or status not in ("ok", "fit_failed"):
            raise ValueError("unexpected or duplicate GARCH refit")
        if status == "ok":
            persistence = event.get("persistence")
            if type(persistence) is not float or not 0 <= persistence < 1:
                raise ValueError("invalid GARCH refit persistence")
        seen.add(key)
        events.append({**event, "period": origins[key]})
    return events
