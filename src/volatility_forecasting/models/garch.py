"""Zero-mean, Gaussian GARCH(1,1) in decimal daily variance units."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import ClassVar

import numpy as np
from arch import arch_model
from numpy.typing import NDArray

from volatility_forecasting.models.baselines import (
    FittedVariance,
    square_return,
    validate_horizon,
)

MIN_GARCH_WINDOW = 30


class GARCHFitError(ValueError):
    """A numerical or model-adequacy failure during GARCH fitting."""


@dataclass(frozen=True, slots=True)
class GARCH(FittedVariance):
    omega: float
    alpha: float
    beta: float
    sample_size: int
    residual_acf1: float | None
    squared_residual_acf1: float | None
    name: ClassVar[str] = "garch"

    def __post_init__(self) -> None:
        FittedVariance.__post_init__(self)
        if self.next_variance <= 0 or not math.isfinite(self.omega) or self.omega <= 0:
            raise ValueError("GARCH variance and omega must be finite and positive")
        if not (
            math.isfinite(self.alpha)
            and math.isfinite(self.beta)
            and self.alpha >= 0
            and self.beta >= 0
            and self.alpha + self.beta < 1
        ):
            raise ValueError("GARCH fit violates covariance stationarity")
        if type(self.sample_size) is not int or self.sample_size < MIN_GARCH_WINDOW:
            raise ValueError(f"GARCH needs at least {MIN_GARCH_WINDOW} returns")
        for acf in (self.residual_acf1, self.squared_residual_acf1):
            if acf is not None and not -1 <= acf <= 1:
                raise ValueError("residual autocorrelations must be in [-1, 1]")

    @classmethod
    def fit(cls, returns: Sequence[float]) -> "GARCH":
        if len(returns) < MIN_GARCH_WINDOW:
            raise GARCHFitError(f"GARCH needs at least {MIN_GARCH_WINDOW} returns")
        # Optimize in percentage units for numerical conditioning.
        scaled = np.asarray(returns, dtype=np.float64) * 100
        if not np.isfinite(scaled).all() or float(np.std(scaled)) == 0:
            raise GARCHFitError("GARCH requires finite, nonconstant returns")
        try:
            result = arch_model(
                scaled,
                mean="Zero",
                vol="GARCH",
                p=1,
                o=0,
                q=1,
                dist="normal",
                rescale=False,
            ).fit(disp="off", show_warning=False, update_freq=0)
            flag = int(result.convergence_flag)
            if flag:
                raise GARCHFitError(
                    f"optimizer flag {flag}: {result.optimization_result.message}"
                )
            omega = float(result.params["omega"]) / 10_000
            alpha = float(result.params["alpha[1]"])
            beta = float(result.params["beta[1]"])
            last_variance = (float(result.conditional_volatility[-1]) / 100) ** 2
            if not math.isfinite(last_variance) or last_variance <= 0:
                raise GARCHFitError("last fitted conditional variance is invalid")
            residuals = np.asarray(result.std_resid, dtype=np.float64)
            return cls(
                omega + alpha * square_return(returns[-1]) + beta * last_variance,
                omega,
                alpha,
                beta,
                len(returns),
                lag_one_acf(residuals),
                lag_one_acf(np.square(residuals)),
            )
        except GARCHFitError:
            raise
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise GARCHFitError(str(exc)) from exc

    def advance(self, daily_return: float) -> "GARCH":
        """Use the newly observed return to advance the conditional state."""
        variance = (
            self.omega
            + self.alpha * square_return(daily_return)
            + self.beta * self.next_variance
        )
        return replace(self, next_variance=variance)

    def forecast(self, horizon: int) -> tuple[float, ...]:
        validate_horizon(horizon)
        values = [self.next_variance]
        for _ in range(1, horizon):
            values.append(self.omega + (self.alpha + self.beta) * values[-1])
        return tuple(values)

    def diagnostics(self) -> dict[str, object]:
        persistence = self.alpha + self.beta
        return {
            **asdict(self),
            "convergence_flag": 0,
            "persistence": persistence,
            "unconditional_variance": self.omega / (1 - persistence),
        }


def lag_one_acf(values: NDArray[np.float64]) -> float | None:
    if len(values) < 2 or not np.isfinite(values).all():
        return None
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if not math.isfinite(denominator) or denominator <= 0:
        return None
    return float((centered[1:] @ centered[:-1]) / denominator)
