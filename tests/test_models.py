import json
from random import Random

import numpy as np
import pytest
from arch import arch_model

from volatility_forecasting.models import (
    EWMA,
    GARCH,
    GARCHFitError,
    RollingVariance,
    restore_model,
)


def test_rolling_uses_mean_square_of_trailing_returns() -> None:
    model = RollingVariance.fit([0.80, -0.01, 0.02], window=2)
    assert model.forecast(3) == pytest.approx([0.00025] * 3)
    assert RollingVariance.fit([0.0, 0.0], window=2).forecast(1) == (0.0,)


def test_ewma_initializes_and_advances_with_latest_return() -> None:
    returns = [0.01, -0.02, 0.04]
    seed = EWMA.fit(returns[:2], decay=0.9, initialization=2)
    expected = 0.9 * 0.00025 + 0.1 * 0.04**2
    model = seed.advance(returns[2])
    assert model == EWMA.fit(returns, decay=0.9, initialization=2)
    assert model.forecast(3) == pytest.approx([expected] * 3)


def test_garch_recursive_forecast_and_daily_update() -> None:
    model = GARCH(0.0003, 0.00001, 0.1, 0.8, 126, None, 0.2)
    forecast = model.forecast(3)
    assert forecast == pytest.approx([0.0003, 0.00028, 0.000262])
    assert model.advance(0.02).forecast(1) == pytest.approx(
        [0.00001 + 0.1 * 0.02**2 + 0.8 * 0.0003]
    )
    assert model.diagnostics()["unconditional_variance"] == pytest.approx(0.0001)


def test_garch_fit_in_decimal_units_matches_arch_analytic_forecast() -> None:
    random = Random(7)
    variance = 0.0001
    returns = []
    for _ in range(252):
        daily_return = random.gauss(0, 1) * variance**0.5
        returns.append(daily_return)
        variance = 0.000005 + 0.10 * daily_return**2 + 0.85 * variance

    model = GARCH.fit(returns)
    reference = arch_model(
        np.asarray(returns) * 100,
        mean="Zero",
        vol="GARCH",
        p=1,
        o=0,
        q=1,
        dist="normal",
        rescale=False,
    ).fit(disp="off", show_warning=False)
    assert model.forecast(21) == pytest.approx(
        reference.forecast(horizon=21).variance.iloc[-1].to_numpy() / 10_000, rel=1e-8
    )
    assert model.diagnostics()["convergence_flag"] == 0
    assert model.residual_acf1 is not None
    assert model.squared_residual_acf1 is not None


def test_all_states_round_trip_as_json() -> None:
    models = (
        RollingVariance.fit([0.01, 0.02], window=2),
        EWMA.fit([0.01, 0.02, -0.01], initialization=2),
        GARCH(0.0003, 0.00001, 0.1, 0.8, 126, None, 0.2),
    )
    for model in models:
        restored = restore_model(
            json.loads(json.dumps(model.serialize(), allow_nan=False))
        )
        assert restored == model
        assert restored.forecast(21) == model.forecast(21)
        assert restored.diagnostics() == model.diagnostics()


def test_invalid_horizon_returns_and_garch_state_are_rejected() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        RollingVariance(0.0001, 21).forecast(0)
    with pytest.raises(ValueError, match="finite"):
        RollingVariance.fit([float("nan"), 0.01], window=2)
    with pytest.raises(GARCHFitError, match="nonconstant"):
        GARCH.fit([0.0] * 30)
    with pytest.raises(ValueError, match="stationarity"):
        GARCH(0.0003, 0.00001, 0.1, 0.9, 126, None, None)
    with pytest.raises(ValueError, match="state schema"):
        restore_model({"schema_version": 2, "model": "rolling"})
