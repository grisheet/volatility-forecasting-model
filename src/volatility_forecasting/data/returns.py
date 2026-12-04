"""Verify a data snapshot and read its ordered daily return grid."""

import json
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from volatility_forecasting.config import StudyConfig
from volatility_forecasting.data.calendar import session_closes
from volatility_forecasting.data.snapshot import OBSERVATION_SCHEMA
from volatility_forecasting.data.source import sha256


@dataclass(frozen=True, slots=True)
class ReturnSession:
    session: date
    close_utc: datetime
    value: float | None


@dataclass(frozen=True, slots=True)
class ReturnPanel:
    data_kind: str
    observations_sha256: str
    manifest_sha256: str
    study: StudyConfig
    series: dict[str, tuple[ReturnSession, ...]]


def load_returns(snapshot: Path) -> ReturnPanel:
    manifest_bytes = (snapshot / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("unsupported snapshot manifest")
    hashes = manifest.get("sha256")
    source = manifest.get("source")
    if not isinstance(hashes, dict) or not isinstance(source, dict):
        raise ValueError("snapshot integrity or source metadata is missing")
    data_kind = source.get("data_kind")
    input_hash = source.get("sha256")
    if data_kind not in ("market", "synthetic") or not isinstance(input_hash, str):
        raise ValueError("snapshot source identity is invalid")

    dataset = (snapshot / "observations.parquet").read_bytes()
    study_bytes = (snapshot / "study.toml").read_bytes()
    dataset_hash = sha256(dataset)
    if dataset_hash != hashes.get("observations.parquet"):
        raise ValueError("observations.parquet SHA-256 mismatch")
    if sha256(study_bytes) != hashes.get("study.toml"):
        raise ValueError("study.toml SHA-256 mismatch")

    table = pq.read_table(pa.BufferReader(dataset))
    if not table.schema.equals(OBSERVATION_SCHEMA):
        raise ValueError("unexpected snapshot observation schema")
    metadata = table.schema.metadata or {}
    if (
        metadata.get(b"schema_version") != b"1"
        or metadata.get(b"data_kind") != data_kind.encode("utf-8")
        or metadata.get(b"input_sha256") != input_hash.encode("utf-8")
    ):
        raise ValueError("snapshot Parquet metadata disagrees with the manifest")

    study = StudyConfig.parse(study_bytes)
    closes = session_closes(study.start, study.end)
    if not closes or table.num_rows != len(closes) * len(study.symbols):
        raise ValueError("snapshot must contain the complete symbol and session grid")

    series: dict[str, tuple[ReturnSession, ...]] = {}
    rows = iter(table.to_pylist())
    for symbol in study.symbols:
        sessions = []
        for session, close in closes.items():
            row = next(rows)
            if (row["symbol"], row["session"], row["session_close_utc"]) != (
                symbol,
                session,
                close,
            ):
                raise ValueError("snapshot observations are missing or out of order")
            value = row["log_total_return"]
            status = row["return_status"]
            if status == "ok":
                if value is None or not math.isfinite(value * value):
                    raise ValueError(
                        "a valid snapshot return must have a finite square"
                    )
            elif value is not None or status not in (
                "no_previous_session",
                "missing_bar",
                "missing_previous_bar",
            ):
                raise ValueError("inconsistent snapshot return status")
            sessions.append(ReturnSession(session, close, value))
        series[symbol] = tuple(sessions)
    return ReturnPanel(data_kind, dataset_hash, sha256(manifest_bytes), study, series)
