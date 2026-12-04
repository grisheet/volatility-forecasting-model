"""Zero-mean variance baselines using decimal daily log returns."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import ClassVar


def validate_horizon(horizon: int) -> None:
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")


def validate_window(window: int) -> None:
    if type(window) is not int or window < 2:
        raise ValueError("window must be an integer of at least two sessions")


def square_return(value: float) -> float:
    squared = value * value
    if not math.isfinite(squared):
        raise ValueError("returns and squared returns must be finite")
    return squared


def mean_square(returns: Sequence[float]) -> float:
    return math.fsum(square_return(value) / len(returns) for value in returns)


@dataclass(frozen=True, slots=True)
class FittedVariance:
    next_variance: float
    name: ClassVar[str]

    def __post_init__(self) -> None:
        if not math.isfinite(self.next_variance) or self.next_variance < 0:
            raise ValueError("next_variance must be finite and nonnegative")

    def forecast(self, horizon: int) -> tuple[float, ...]:
        """Daily conditional variances for sessions 1 through horizon."""
        validate_horizon(horizon)
        return (self.next_variance,) * horizon

    def serialize(self) -> dict[str, object]:
        return {"schema_version": 1, "model": self.name, "state": asdict(self)}

    def diagnostics(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RollingVariance(FittedVariance):
    window: int
    name: ClassVar[str] = "rolling"

    def __post_init__(self) -> None:
        FittedVariance.__post_init__(self)
        validate_window(self.window)

    @classmethod
    def fit(cls, returns: Sequence[float], *, window: int = 21) -> "RollingVariance":
        validate_window(window)
        if len(returns) < window:
            raise ValueError(f"rolling variance needs {window} returns")
        return cls(mean_square(returns[-window:]), window)


@dataclass(frozen=True, slots=True)
class EWMA(FittedVariance):
    decay: float
    initialization: int
    name: ClassVar[str] = "ewma"

    def __post_init__(self) -> None:
        FittedVariance.__post_init__(self)
        validate_window(self.initialization)
        if not 0 < self.decay < 1:
            raise ValueError("EWMA decay must be between zero and one")

    @classmethod
    def fit(
        cls, returns: Sequence[float], *, decay: float = 0.94, initialization: int = 21
    ) -> "EWMA":
        validate_window(initialization)
        if len(returns) < initialization:
            raise ValueError(f"EWMA needs {initialization} returns to initialize")
        fitted = cls(mean_square(returns[:initialization]), decay, initialization)
        for value in returns[initialization:]:
            fitted = fitted.advance(value)
        return fitted

    def advance(self, daily_return: float) -> "EWMA":
        variance = self.decay * self.next_variance + (1 - self.decay) * square_return(
            daily_return
        )
        return replace(self, next_variance=variance)
