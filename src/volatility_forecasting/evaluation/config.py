"""Evaluation choices fixed before reading holdout results."""

import tomllib
from dataclasses import dataclass
from datetime import date

from volatility_forecasting.config import require_date


@dataclass(frozen=True, slots=True)
class StressWindow:
    name: str
    start: date
    end: date


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    benchmark_symbol: str
    regime_window: int
    regime_quantile: float
    variance_floor: float
    rolling_window: int
    hac_min_lag: int
    inference_min_count: int
    calibration_bins: int
    stress_windows: tuple[StressWindow, ...]

    @classmethod
    def parse(cls, raw: bytes) -> "EvaluationConfig":
        table = tomllib.loads(raw.decode("utf-8")).get("evaluation")
        if not isinstance(table, dict):
            raise ValueError("config must include an [evaluation] table")
        benchmark = table.get("benchmark_symbol")
        if not isinstance(benchmark, str) or not benchmark.strip():
            raise ValueError("evaluation.benchmark_symbol must be a symbol")
        quantile = table.get("regime_quantile")
        floor = table.get("variance_floor")
        if type(quantile) is not float or not 0 < quantile < 1:
            raise ValueError(
                "evaluation.regime_quantile must be a decimal between 0 and 1"
            )
        if type(floor) is not float or not 0 < floor < 1:
            raise ValueError(
                "evaluation.variance_floor must be a positive decimal below 1"
            )
        windows = table.get("stress_windows", [])
        if not isinstance(windows, list):
            raise ValueError("evaluation.stress_windows must be an array of tables")
        stress: list[StressWindow] = []
        for window in windows:
            if not isinstance(window, dict):
                raise ValueError("each stress window must be a table")
            name = window.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("stress window name must be nonempty")
            start = require_date(window.get("start"), "stress start")
            end = require_date(window.get("end"), "stress end")
            if start > end or any(existing.name == name for existing in stress):
                raise ValueError("stress windows need ordered dates and unique names")
            stress.append(StressWindow(name, start, end))
        return cls(
            benchmark,
            read_integer(table, "regime_window", 2),
            quantile,
            floor,
            read_integer(table, "rolling_window", 2),
            read_integer(table, "hac_min_lag", 0),
            read_integer(table, "inference_min_count", 3),
            read_integer(table, "calibration_bins", 2),
            tuple(stress),
        )


def read_integer(table: dict[str, object], name: str, minimum: int) -> int:
    value = table.get(name)
    if type(value) is not int or value < minimum:
        raise ValueError(f"evaluation.{name} must be an integer >= {minimum}")
    return value
