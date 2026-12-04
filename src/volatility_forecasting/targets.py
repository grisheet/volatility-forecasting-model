"""Forward realized variance labels on the original exchange-session grid."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

from volatility_forecasting.data.returns import ReturnSession
from volatility_forecasting.forecast_config import (
    TRADING_SESSIONS_PER_YEAR,
    ForecastConfig,
    Period,
)

TargetStatus = Literal[
    "ok", "beyond_snapshot", "crosses_period_boundary", "missing_future_return"
]


@dataclass(frozen=True, slots=True)
class Target:
    symbol: str
    origin: date
    period: Period
    horizon: int
    target_end: date | None
    annualized_variance: float | None
    volatility_pct: float | None
    status: TargetStatus


def build_targets(
    symbol: str, sessions: Sequence[ReturnSession], config: ForecastConfig
) -> list[Target]:
    result = []
    for index, session in enumerate(sessions):
        origin = session.session
        if not config.development_start <= origin <= config.end:
            continue
        period = config.period(origin)
        for horizon in config.horizons:
            end_index = index + horizon
            end = sessions[end_index].session if end_index < len(sessions) else None
            variance = None
            status: TargetStatus
            if end is None:
                status = "beyond_snapshot"
            elif end > config.end or config.period(end) != period:
                status = "crosses_period_boundary"
            else:
                future = [point.value for point in sessions[index + 1 : end_index + 1]]
                if any(value is None for value in future):
                    status = "missing_future_return"
                else:
                    variance = TRADING_SESSIONS_PER_YEAR * math.fsum(
                        value**2 / horizon for value in future if value is not None
                    )
                    status = "ok"
            result.append(
                Target(
                    symbol,
                    origin,
                    period,
                    horizon,
                    end,
                    variance,
                    math.sqrt(variance) * 100 if variance is not None else None,
                    status,
                )
            )
    return result
