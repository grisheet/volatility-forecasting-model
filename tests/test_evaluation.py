import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from statistics import NormalDist

import numpy as np
import pytest

from volatility_forecasting.config import StudyConfig
from volatility_forecasting.data.returns import ReturnPanel, ReturnSession
from volatility_forecasting.evaluation.analysis import (
    Group,
    analyze,
    classify_regimes,
    rolling_loss,
)
from volatility_forecasting.evaluation.config import EvaluationConfig
from volatility_forecasting.evaluation.inputs import EvaluationInput, EvaluationPoint
from volatility_forecasting.evaluation.metrics import (
    calibration,
    hac_interval,
    qlike,
    rank_correlation,
)
from volatility_forecasting.forecast_config import ForecastConfig

START = date(2024, 1, 1)
SETTINGS = EvaluationConfig("SIM", 2, 0.75, 1e-8, 2, 1, 4, 5, ())
FORECAST = ForecastConfig(
    START, START + timedelta(days=3), START + timedelta(days=5), (1,), 2, 0.94, 2, 30
)


def sessions() -> tuple[ReturnSession, ...]:
    values = (0.01, 0.01, 0.02, 0.03, 0.04, None)
    days = (START + timedelta(days=i) for i in range(len(values)))
    return tuple(
        ReturnSession(
            day, datetime(day.year, day.month, day.day, 21, tzinfo=UTC), value
        )
        for day, value in zip(days, values, strict=True)
    )


def test_qlike_uses_floor_only_for_predicted_variance() -> None:
    assert qlike(np.array([0.0, 0.04]), np.array([0.0, 0.02]), 1e-8) == pytest.approx(
        [math.log(1e-8), math.log(0.02) + 2]
    )


def test_hac_uses_exchange_session_spacing() -> None:
    losses = np.array([1.0, 3.0, 1.0, 3.0])
    gap = hac_interval([0, 1, 3, 4], losses, 1, 4)
    margin = NormalDist().inv_cdf(0.975) * math.sqrt(2) / 4
    assert gap == pytest.approx((2 - margin, 2 + margin))
    consecutive = hac_interval([0, 1, 2, 3], losses, 1, 4)
    assert consecutive is not None and gap is not None and consecutive[0] > gap[0]
    assert hac_interval([0, 1, 3, 4], losses, 2, 4) is None
    assert hac_interval([0, 1, 3, 4], np.ones(4), 1, 4) is None


def test_calibration_preserves_ties_and_ranking_handles_constant_values() -> None:
    predicted = np.array([0.02, 0.01, 0.01, 0.02])
    actual = np.array([0.06, 0.02, 0.04, 0.08])
    bins = calibration(actual, predicted, 5)
    assert [item.count for item in bins] == [2, 2]
    assert [item.mean_realized_variance for item in bins] == pytest.approx([0.03, 0.07])
    assert rank_correlation(predicted, actual) == pytest.approx(2 / math.sqrt(5))
    assert rank_correlation(np.ones(4), actual) is None


def test_holdout_mutation_cannot_change_threshold_or_prior_regime() -> None:
    baseline = sessions()
    changed = (*baseline[:4], replace(baseline[4], value=1.0), baseline[5])
    regimes, threshold, count = classify_regimes(baseline, FORECAST, SETTINGS)
    updated, new_threshold, new_count = classify_regimes(changed, FORECAST, SETTINGS)
    assert count == new_count == 2
    assert new_threshold == threshold
    assert (
        updated[FORECAST.holdout_start]
        == regimes[FORECAST.holdout_start]
        == "regime: high"
    )
    assert regimes[FORECAST.end] == "regime: unknown"


def test_scores_use_only_common_origins_and_preserve_model_coverage() -> None:
    benchmark = sessions()
    panel = ReturnPanel(
        "synthetic",
        "",
        "",
        StudyConfig(("SIM",), START, FORECAST.end, 0.35),
        {"SIM": benchmark},
    )
    points = [
        EvaluationPoint(
            "SIM",
            FORECAST.holdout_start,
            3,
            "holdout",
            1,
            0.04,
            {"rolling": 0.01, "ewma": 0.04, "garch": 0.01},
        ),
        EvaluationPoint(
            "SIM",
            FORECAST.holdout_start + timedelta(days=1),
            4,
            "holdout",
            1,
            0.81,
            {"rolling": 0.01, "ewma": 0.01, "garch": None},
        ),
        EvaluationPoint(
            "SIM",
            FORECAST.end,
            5,
            "holdout",
            1,
            None,
            {"rolling": 0.01, "ewma": 0.01, "garch": 0.01},
        ),
    ]
    result = analyze(EvaluationInput(panel, FORECAST, "", points, [], {}), SETTINGS)
    rows = {row.model: row for row in result.scores if row.group.segment == "all"}
    assert all(row.matched == 1 and row.valid_targets == 2 for row in rows.values())
    assert rows["rolling"].available_with_target == 2
    assert rows["garch"].available_with_target == 1
    assert rows["rolling"].mae_pp == pytest.approx(10)
    assert rows["rolling"].rmse_pp == pytest.approx(10)
    assert rows["ewma"].mae_pp == 0
    assert rows["ewma"].delta_qlike == pytest.approx(math.log(4) - 3)
    assert rows["ewma"].ci_low is None


def test_rolling_window_counts_calendar_grid_and_suppresses_sparse_values() -> None:
    points = [
        EvaluationPoint("SIM", START + timedelta(days=i), i, "holdout", 1, None, {})
        for i in range(5)
    ]
    group = Group("SIM", 1, "holdout", "all")
    rows = rolling_loss(group, "rolling", points, {0: 1, 1: 3, 3: 5, 4: 7}, 2)
    assert [row.qlike for row in rows] == [None, 2, None, None, 6]
