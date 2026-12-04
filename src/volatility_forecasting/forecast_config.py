"""Prespecified forecast periods, horizons, and model settings."""

import tomllib
from dataclasses import dataclass
from datetime import date
from typing import Literal

from volatility_forecasting.config import require_date
from volatility_forecasting.models.garch import MIN_GARCH_WINDOW

TRADING_SESSIONS_PER_YEAR = 252
Period = Literal["development", "holdout"]


@dataclass(frozen=True, slots=True)
class ForecastConfig:
    development_start: date
    holdout_start: date
    end: date
    horizons: tuple[int, ...]
    rolling_window: int
    ewma_decay: float
    ewma_initialization: int
    garch_window: int

    def __post_init__(self) -> None:
        if not self.development_start < self.holdout_start <= self.end:
            raise ValueError("require development_start < holdout_start <= end")
        if (
            not self.horizons
            or any(type(h) is not int or h <= 0 for h in self.horizons)
            or len(set(self.horizons)) != len(self.horizons)
        ):
            raise ValueError(
                "forecast.horizons must contain distinct positive integers"
            )
        for field, minimum in (
            ("rolling_window", 2),
            ("ewma_initialization", 2),
            ("garch_window", MIN_GARCH_WINDOW),
        ):
            value = getattr(self, field)
            if type(value) is not int or value < minimum:
                raise ValueError(
                    f"forecast.{field} must be an integer of at least {minimum}"
                )
        if not 0 < self.ewma_decay < 1:
            raise ValueError("forecast.ewma_decay must be between zero and one")

    @classmethod
    def parse(cls, raw: bytes) -> "ForecastConfig":
        table = tomllib.loads(raw.decode("utf-8")).get("forecast")
        if not isinstance(table, dict):
            raise ValueError("config must include a [forecast] table")
        horizons = table.get("horizons")
        decay = table.get("ewma_decay")
        if not isinstance(horizons, list):
            raise ValueError("forecast.horizons must be an array")
        if not isinstance(decay, int | float) or isinstance(decay, bool):
            raise ValueError("forecast.ewma_decay must be numeric")
        return cls(
            require_date(table.get("development_start"), "forecast.development_start"),
            require_date(table.get("holdout_start"), "forecast.holdout_start"),
            require_date(table.get("end"), "forecast.end"),
            tuple(horizons),
            require_integer(table.get("rolling_window"), "rolling_window"),
            float(decay),
            require_integer(table.get("ewma_initialization"), "ewma_initialization"),
            require_integer(table.get("garch_window"), "garch_window"),
        )

    def period(self, origin: date) -> Period:
        return "development" if origin < self.holdout_start else "holdout"


def require_integer(value: object, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"forecast.{field} must be an integer")
    return value
