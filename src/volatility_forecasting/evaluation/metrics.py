"""Loss, calibration, ranking, and time-series inference on common observations."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

Vector = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    bin: int
    count: int
    mean_forecast_variance: float
    mean_realized_variance: float


def qlike(realized: Vector, forecast: Vector, floor: float) -> Vector:
    safe = np.maximum(forecast, floor)
    return np.log(safe) + realized / safe


def rank_correlation(left: Vector, right: Vector) -> float | None:
    if len(left) < 3 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(np.corrcoef(rankdata(left), rankdata(right))[0, 1])


def calibration(realized: Vector, forecast: Vector, count: int) -> list[CalibrationBin]:
    if not len(forecast):
        return []
    cutoffs = np.unique(np.quantile(forecast, np.linspace(0, 1, count + 1)[1:-1]))
    bins = np.searchsorted(cutoffs, forecast, side="left")
    return [
        CalibrationBin(
            i + 1,
            int(mask.sum()),
            float(forecast[mask].mean()),
            float(realized[mask].mean()),
        )
        for i in range(len(cutoffs) + 1)
        if (mask := bins == i).any()
    ]


def hac_interval(
    positions: Sequence[int], losses: Vector, lag: int, minimum: int
) -> tuple[float, float] | None:
    """Pointwise 95% interval for mean paired loss difference on the session grid."""
    count = len(losses)
    if count < max(minimum, 2 * (lag + 1)):
        return None
    estimate = float(losses.mean())
    centered = {
        index: float(loss) - estimate
        for index, loss in zip(positions, losses, strict=True)
    }
    variance_sum = math.fsum(value**2 for value in centered.values())
    for offset in range(1, lag + 1):
        covariance_sum = math.fsum(
            value * centered.get(index - offset, 0.0)
            for index, value in centered.items()
        )
        variance_sum += 2 * (1 - offset / (lag + 1)) * covariance_sum
    if variance_sum <= 0:
        return None
    margin = NormalDist().inv_cdf(0.975) * math.sqrt(variance_sum) / count
    return estimate - margin, estimate + margin
