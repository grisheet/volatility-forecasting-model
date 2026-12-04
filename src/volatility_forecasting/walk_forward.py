"""Fit and forecast in exchange-session order using data through each origin."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Literal

from volatility_forecasting.data.returns import ReturnSession
from volatility_forecasting.forecast_config import (
    TRADING_SESSIONS_PER_YEAR,
    ForecastConfig,
    Period,
)
from volatility_forecasting.models import (
    EWMA,
    GARCH,
    FittedVariance,
    GARCHFitError,
    RollingVariance,
)

ForecastStatus = Literal[
    "ok",
    "missing_origin_return",
    "insufficient_contiguous_history",
    "awaiting_refit",
    "fit_failed",
]


@dataclass(frozen=True, slots=True)
class Forecast:
    symbol: str
    origin: date
    origin_close_utc: datetime
    period: Period
    model: str
    horizon: int
    fit_through: date | None
    contiguous_returns: int
    annualized_variance: float | None
    volatility_pct: float | None
    status: ForecastStatus


@dataclass(frozen=True, slots=True)
class ModelState:
    model: FittedVariance
    fit_through: date


@dataclass(slots=True)
class ForecastResult:
    forecasts: list[Forecast] = field(default_factory=list)
    refits: list[dict[str, object]] = field(default_factory=list)
    states: dict[str, dict[str, object]] = field(default_factory=dict)


def generate_forecasts(
    symbol: str, sessions: Sequence[ReturnSession], config: ForecastConfig
) -> ForecastResult:
    result = ForecastResult()
    history: list[float] = []
    ewma: ModelState | None = None
    garch: ModelState | None = None
    last_origin_week: tuple[int, int] | None = None
    refit_failed = False

    for session in sessions:
        origin, value = session.session, session.value
        if origin > config.end:
            break
        if value is None:
            history.clear()
            ewma = None
            garch = None
        else:
            history.append(value)
            if ewma is None and len(history) == config.ewma_initialization:
                ewma = ModelState(
                    EWMA.fit(
                        history,
                        decay=config.ewma_decay,
                        initialization=config.ewma_initialization,
                    ),
                    origin,
                )
            elif ewma is not None:
                assert isinstance(ewma.model, EWMA)
                ewma = replace(ewma, model=ewma.model.advance(value))

        if origin < config.development_start:
            continue

        week = origin.isocalendar()[:2]
        if week != last_origin_week:
            last_origin_week = week
            refit_failed = False
            if len(history) >= config.garch_window:
                garch, event = refit_garch(
                    symbol, origin, history[-config.garch_window :]
                )
                result.refits.append(event)
                refit_failed = garch is None
        elif garch is not None and value is not None:
            assert isinstance(garch.model, GARCH)
            garch = replace(garch, model=garch.model.advance(value))

        rolling = None
        if len(history) >= config.rolling_window:
            rolling = ModelState(
                RollingVariance.fit(history, window=config.rolling_window), origin
            )

        for name, state, window in (
            (RollingVariance.name, rolling, config.rolling_window),
            (EWMA.name, ewma, config.ewma_initialization),
            (GARCH.name, garch, config.garch_window),
        ):
            if state is None:
                status: ForecastStatus
                if value is None:
                    status = "missing_origin_return"
                elif len(history) < window:
                    status = "insufficient_contiguous_history"
                elif refit_failed:
                    status = "fit_failed"
                else:
                    status = "awaiting_refit"
                variances: tuple[float, ...] = ()
            else:
                status = "ok"
                variances = state.model.forecast(max(config.horizons))
                result.states[name] = {
                    "symbol": symbol,
                    "state_as_of": origin.isoformat(),
                    "fit_through": state.fit_through.isoformat(),
                    **state.model.serialize(),
                }

            for horizon in config.horizons:
                annual = None
                if variances:
                    annual = TRADING_SESSIONS_PER_YEAR * math.fsum(
                        daily / horizon for daily in variances[:horizon]
                    )
                result.forecasts.append(
                    Forecast(
                        symbol,
                        origin,
                        session.close_utc,
                        config.period(origin),
                        name,
                        horizon,
                        state.fit_through if state is not None else None,
                        len(history),
                        annual,
                        math.sqrt(annual) * 100 if annual is not None else None,
                        status,
                    )
                )

    return result


def refit_garch(
    symbol: str, origin: date, returns: Sequence[float]
) -> tuple[ModelState | None, dict[str, object]]:
    event: dict[str, object] = {
        "symbol": symbol,
        "origin": origin.isoformat(),
        "window_sessions": len(returns),
    }
    try:
        model = GARCH.fit(returns)
    except GARCHFitError as exc:
        return None, {**event, "status": "fit_failed", "error": str(exc)}
    return ModelState(model, origin), {**event, "status": "ok", **model.diagnostics()}
