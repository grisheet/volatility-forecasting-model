"""Group evaluation by asset, horizon, regime, and prespecified stress period."""

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import date
from statistics import fmean, median

import numpy as np

from volatility_forecasting.data.returns import ReturnSession
from volatility_forecasting.evaluation.config import EvaluationConfig
from volatility_forecasting.evaluation.inputs import (
    BASELINE,
    MODELS,
    EvaluationInput,
    EvaluationPoint,
)
from volatility_forecasting.evaluation.metrics import (
    CalibrationBin,
    calibration,
    hac_interval,
    qlike,
    rank_correlation,
)
from volatility_forecasting.forecast_config import (
    TRADING_SESSIONS_PER_YEAR,
    ForecastConfig,
    Period,
)


@dataclass(frozen=True, slots=True)
class Group:
    symbol: str
    horizon: int
    period: Period
    segment: str


@dataclass(frozen=True, slots=True)
class Score:
    group: Group
    model: str
    origins: int
    valid_targets: int
    available_forecasts: int
    available_with_target: int
    matched: int
    qlike: float | None = None
    mae_pp: float | None = None
    rmse_pp: float | None = None
    spearman_rho: float | None = None
    observed_to_predicted_variance: float | None = None
    floor_hits: int = 0
    delta_qlike: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    hac_lag: int | None = None


@dataclass(frozen=True, slots=True)
class RollingLoss:
    group: Group
    origin: date
    model: str
    matched: int
    qlike: float | None


@dataclass(frozen=True, slots=True)
class RefitSummary:
    symbol: str
    period: str
    attempted: int
    failed: int
    near_boundary: int
    median_persistence: float | None
    median_residual_acf1: float | None
    median_squared_residual_acf1: float | None


@dataclass(slots=True)
class Analysis:
    threshold_pct: float | None
    development_regime_origins: int
    scores: list[Score] = field(default_factory=list)
    bins: list[tuple[Group, str, CalibrationBin]] = field(default_factory=list)
    rolling: list[RollingLoss] = field(default_factory=list)
    refits: list[RefitSummary] = field(default_factory=list)


def classify_regimes(
    benchmark: tuple[ReturnSession, ...],
    forecast: ForecastConfig,
    config: EvaluationConfig,
) -> tuple[dict[date, str], float | None, int]:
    trailing: deque[float | None] = deque(maxlen=config.regime_window)
    series: dict[date, float | None] = {}
    for point in benchmark:
        trailing.append(point.value)
        if forecast.development_start <= point.session <= forecast.end:
            series[point.session] = (
                100
                * math.sqrt(
                    TRADING_SESSIONS_PER_YEAR
                    * fmean(r * r for r in trailing if r is not None)
                )
                if len(trailing) == config.regime_window and None not in trailing
                else None
            )
    development = [
        value
        for day, value in series.items()
        if day < forecast.holdout_start and value is not None
    ]
    threshold = (
        float(np.quantile(development, config.regime_quantile)) if development else None
    )
    regimes = {}
    for day, value in series.items():
        if threshold is None or value is None:
            regimes[day] = "regime: unknown"
        else:
            regimes[day] = "regime: high" if value > threshold else "regime: typical"
    return regimes, threshold, len(development)


def analyze(data: EvaluationInput, config: EvaluationConfig) -> Analysis:
    benchmark = data.panel.series.get(config.benchmark_symbol)
    if benchmark is None:
        raise ValueError("evaluation benchmark is absent from the snapshot")
    regimes, threshold, count = classify_regimes(
        benchmark, data.forecast_config, config
    )
    analysis = Analysis(threshold, count)
    groups: dict[Group, list[EvaluationPoint]] = defaultdict(list)
    for point in data.points:
        segments = ["all", regimes[point.origin]]
        segments.extend(
            f"stress: {window.name}"
            for window in config.stress_windows
            if window.start <= point.origin <= window.end
        )
        for segment in segments:
            group = Group(point.symbol, point.horizon, point.period, segment)
            groups[group].append(point)

    for group, points in groups.items():
        matched = {
            point.session_index: point
            for point in points
            if point.realized is not None
            and all(value is not None for value in point.forecasts.values())
        }
        realized = np.array(
            [point.realized for point in matched.values()], dtype=np.float64
        )
        baseline = np.array(
            [point.forecasts[BASELINE] for point in matched.values()], dtype=np.float64
        )
        baseline_losses = qlike(realized, baseline, config.variance_floor)
        eligible_targets = sum(point.realized is not None for point in points)
        lag = max(config.hac_min_lag, group.horizon - 1)
        for model in MODELS:
            coverage = (
                group,
                model,
                len(points),
                eligible_targets,
                sum(point.forecasts[model] is not None for point in points),
                sum(
                    point.forecasts[model] is not None and point.realized is not None
                    for point in points
                ),
                len(matched),
            )
            if not matched:
                analysis.scores.append(Score(*coverage))
                continue
            values = np.array(
                [point.forecasts[model] for point in matched.values()], dtype=np.float64
            )
            losses = qlike(realized, values, config.variance_floor)
            errors = 100 * (np.sqrt(values) - np.sqrt(realized))
            interval = None
            delta = None
            if model != BASELINE:
                paired = losses - baseline_losses
                delta = float(paired.mean())
                interval = hac_interval(
                    list(matched), paired, lag, config.inference_min_count
                )
            mean_variance = float(values.mean())
            analysis.scores.append(
                Score(
                    *coverage,
                    qlike=float(losses.mean()),
                    mae_pp=float(np.abs(errors).mean()),
                    rmse_pp=float(np.sqrt(np.square(errors).mean())),
                    spearman_rho=rank_correlation(values, realized),
                    observed_to_predicted_variance=float(realized.mean())
                    / mean_variance
                    if mean_variance > 0
                    else None,
                    floor_hits=int(np.count_nonzero(values < config.variance_floor)),
                    delta_qlike=delta,
                    ci_low=interval[0] if interval else None,
                    ci_high=interval[1] if interval else None,
                    hac_lag=lag if interval else None,
                )
            )
            if group.segment == "all":
                analysis.bins.extend(
                    (group, model, entry)
                    for entry in calibration(realized, values, config.calibration_bins)
                )
                analysis.rolling.extend(
                    rolling_loss(
                        group,
                        model,
                        points,
                        dict(zip(matched, map(float, losses), strict=True)),
                        config.rolling_window,
                    )
                )
    analysis.refits = summarize_refits(data.refits)
    return analysis


def rolling_loss(
    group: Group,
    model: str,
    points: list[EvaluationPoint],
    losses: dict[int, float],
    window: int,
) -> list[RollingLoss]:
    trailing: deque[float | None] = deque(maxlen=window)
    rows = []
    minimum = math.ceil(0.8 * window)
    for point in points:
        trailing.append(losses.get(point.session_index))
        valid = [value for value in trailing if value is not None]
        mean = (
            fmean(valid) if len(trailing) == window and len(valid) >= minimum else None
        )
        rows.append(RollingLoss(group, point.origin, model, len(valid), mean))
    return rows


def summarize_refits(events: list[dict[str, object]]) -> list[RefitSummary]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for event in events:
        groups[str(event["symbol"]), str(event["period"])].append(event)
    rows = []
    for (symbol, period), refits in groups.items():
        successful = [event for event in refits if event["status"] == "ok"]
        persistence = [
            value
            for event in successful
            if isinstance(value := event.get("persistence"), float)
        ]
        rows.append(
            RefitSummary(
                symbol,
                period,
                len(refits),
                len(refits) - len(successful),
                sum(value >= 0.98 for value in persistence),
                median(persistence) if persistence else None,
                median_stat(successful, "residual_acf1"),
                median_stat(successful, "squared_residual_acf1"),
            )
        )
    return rows


def median_stat(events: list[dict[str, object]], field_name: str) -> float | None:
    values = [
        value for event in events if isinstance(value := event.get(field_name), float)
    ]
    return median(values) if values else None
