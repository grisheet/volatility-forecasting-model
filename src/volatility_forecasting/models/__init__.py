"""Fitted models and versioned JSON state restoration."""

from collections.abc import Mapping

from volatility_forecasting.models.baselines import (
    EWMA,
    FittedVariance,
    RollingVariance,
)
from volatility_forecasting.models.garch import GARCH, GARCHFitError

__all__ = [
    "EWMA",
    "GARCH",
    "FittedVariance",
    "GARCHFitError",
    "RollingVariance",
    "restore_model",
]


def restore_model(payload: Mapping[str, object]) -> FittedVariance:
    version = payload.get("schema_version")
    state = payload.get("state")
    if type(version) is not int or version != 1 or not isinstance(state, dict):
        raise ValueError("invalid or unsupported model state schema")

    model = payload.get("model")
    variance = number(state, "next_variance")
    match model:
        case RollingVariance.name:
            return RollingVariance(variance, integer(state, "window"))
        case EWMA.name:
            return EWMA(
                variance, number(state, "decay"), integer(state, "initialization")
            )
        case GARCH.name:
            return GARCH(
                variance,
                number(state, "omega"),
                number(state, "alpha"),
                number(state, "beta"),
                integer(state, "sample_size"),
                optional_number(state, "residual_acf1"),
                optional_number(state, "squared_residual_acf1"),
            )
        case _:
            raise ValueError(f"unknown model {model!r}")


def number(state: Mapping[str, object], field: str) -> float:
    value = state.get(field)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError(f"state field {field} must be numeric")
    return float(value)


def optional_number(state: Mapping[str, object], field: str) -> float | None:
    if field in state and state[field] is None:
        return None
    return number(state, field)


def integer(state: Mapping[str, object], field: str) -> int:
    value = state.get(field)
    if type(value) is not int:
        raise ValueError(f"state field {field} must be an integer")
    return value
