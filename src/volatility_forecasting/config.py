"""Study configuration shared by command-line and library callers."""

import math
import tomllib
from dataclasses import dataclass
from datetime import date


def require_date(value: object, field: str) -> date:
    if not isinstance(value, date) or type(value) is not date:
        raise ValueError(f"{field} must be an unquoted TOML date (YYYY-MM-DD)")
    return value


@dataclass(frozen=True, slots=True)
class StudyConfig:
    symbols: tuple[str, ...]
    start: date
    end: date
    large_return_threshold: float

    @classmethod
    def parse(cls, raw: bytes) -> "StudyConfig":
        study = tomllib.loads(raw.decode("utf-8")).get("study")
        if not isinstance(study, dict):
            raise ValueError("config must include a [study] table")

        symbols = study.get("symbols")
        if (
            not isinstance(symbols, list)
            or not symbols
            or any(
                not isinstance(symbol, str) or not symbol or symbol != symbol.strip()
                for symbol in symbols
            )
        ):
            raise ValueError("study.symbols must be a nonempty array of symbol strings")
        if len(set(symbols)) != len(symbols):
            raise ValueError("study.symbols contains a duplicate symbol")

        start = require_date(study.get("start"), "study.start")
        end = require_date(study.get("end"), "study.end")
        if start > end:
            raise ValueError("study.start must be on or before study.end")

        threshold = study.get("large_return_threshold")
        if (
            not isinstance(threshold, int | float)
            or isinstance(threshold, bool)
            or not math.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError("study.large_return_threshold must be finite and positive")

        return cls(tuple(symbols), start, end, float(threshold))
