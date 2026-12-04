from dataclasses import replace
from datetime import date

import pytest

from volatility_forecasting.data.calendar import session_closes
from volatility_forecasting.data.returns import ReturnSession
from volatility_forecasting.forecast_config import ForecastConfig
from volatility_forecasting.models import GARCH, GARCHFitError
from volatility_forecasting.targets import build_targets
from volatility_forecasting.walk_forward import generate_forecasts


def test_targets_use_future_sessions_and_reject_boundary_and_gaps() -> None:
    closes = session_closes(date(2024, 11, 25), date(2024, 12, 5))
    values = (0.30, 0.02, -0.03, 0.04, 0.05, None, 0.06, 0.07)
    sessions = [
        ReturnSession(day, close, value)
        for (day, close), value in zip(closes.items(), values, strict=True)
    ]
    config = ForecastConfig(
        date(2024, 11, 25),
        date(2024, 11, 29),
        date(2024, 12, 4),
        (1, 2),
        2,
        0.94,
        2,
        30,
    )
    targets = {(t.origin, t.horizon): t for t in build_targets("SIM", sessions, config)}
    first = targets[(date(2024, 11, 25), 2)]
    assert first.target_end == date(2024, 11, 27)
    assert first.annualized_variance == pytest.approx(252 * (0.02**2 + 0.03**2) / 2)
    assert first.volatility_pct == pytest.approx(40.4722126897)
    assert targets[(date(2024, 11, 27), 1)].status == "crosses_period_boundary"
    assert targets[(date(2024, 11, 27), 1)].target_end == date(2024, 11, 29)
    assert targets[(date(2024, 12, 2), 1)].status == "missing_future_return"
    assert (
        targets[(date(2024, 12, 3), 1)].status == "ok"
    )  # Origin return is not a target input.
    assert targets[(date(2024, 12, 4), 1)].status == "crosses_period_boundary"
    assert targets[(date(2024, 12, 4), 2)].status == "beyond_snapshot"


def test_garch_uses_weekly_refits_and_recovers_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closes = session_closes(date(2024, 1, 2), date(2024, 4, 1))
    sessions = [
        ReturnSession(day, close, (i + 1) / 10_000)
        for i, (day, close) in enumerate(closes.items())
    ]
    config = ForecastConfig(
        date(2024, 2, 20),
        date(2024, 3, 1),
        date(2024, 4, 1),
        (1,),
        2,
        0.94,
        2,
        30,
    )
    calls: list[list[float]] = []

    def fake_fit(cls: type[GARCH], values: list[float]) -> GARCH:
        calls.append(values)
        if len(calls) == 2:
            raise GARCHFitError("optimizer returned a failure")
        return cls(0.0001, 0.00001, 0.1, 0.8, len(values), None, None)

    monkeypatch.setattr(GARCH, "fit", classmethod(fake_fit))
    result = generate_forecasts("SIM", sessions, config)
    garch = {f.origin: f for f in result.forecasts if f.model == "garch"}
    assert [event["origin"] for event in result.refits][:3] == [
        "2024-02-20",
        "2024-02-26",
        "2024-03-04",
    ]
    refit_end = next(
        i for i, s in enumerate(sessions) if s.session == config.development_start
    )
    assert calls[0] == [
        session.value for session in sessions[refit_end - 29 : refit_end + 1]
    ]
    first = garch[date(2024, 2, 20)]
    after = garch[date(2024, 2, 21)]
    assert first.annualized_variance == pytest.approx(252 * 0.0001)
    after_return = sessions[refit_end + 1].value
    assert after_return is not None
    assert after.annualized_variance == pytest.approx(
        252 * (0.00001 + 0.1 * after_return**2 + 0.8 * 0.0001)
    )
    assert after.fit_through == date(2024, 2, 20)
    assert garch[date(2024, 2, 26)].status == "fit_failed"
    assert garch[date(2024, 2, 27)].annualized_variance is None
    assert result.refits[1]["error"] == "optimizer returned a failure"
    assert garch[date(2024, 3, 4)].status == "ok"
    assert all(f.status == "ok" for f in result.forecasts if f.model == "rolling")


def test_gap_invalidates_model_state_and_restarts_recursive_history() -> None:
    closes = session_closes(date(2024, 1, 2), date(2024, 3, 8))
    sessions = [
        ReturnSession(day, close, 0.02 if i % 2 else -0.01)
        for i, (day, close) in enumerate(closes.items())
    ]
    gap = date(2024, 2, 21)
    sessions = [
        replace(point, value=None) if point.session == gap else point
        for point in sessions
    ]
    config = ForecastConfig(
        date(2024, 2, 20),
        date(2024, 3, 1),
        date(2024, 3, 8),
        (1,),
        2,
        0.94,
        2,
        30,
    )
    forecasts = {
        (f.origin, f.model): f
        for f in generate_forecasts("SIM", sessions, config).forecasts
    }
    assert all(
        forecasts[(gap, model)].status == "missing_origin_return"
        for model in ("rolling", "ewma", "garch")
    )
    assert (
        forecasts[(date(2024, 2, 22), "ewma")].status
        == "insufficient_contiguous_history"
    )
    assert forecasts[(date(2024, 2, 23), "ewma")].fit_through == date(2024, 2, 23)
    assert (
        forecasts[(date(2024, 3, 1), "garch")].status
        == "insufficient_contiguous_history"
    )


def test_reaching_full_garch_window_midweek_waits_for_next_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closes = session_closes(date(2024, 1, 2), date(2024, 2, 26))
    sessions = [ReturnSession(day, close, 0.01) for day, close in closes.items()]
    config = ForecastConfig(
        date(2024, 2, 12), date(2024, 2, 21), date(2024, 2, 26), (1,), 2, 0.94, 2, 30
    )

    def fake_fit(cls: type[GARCH], values: list[float]) -> GARCH:
        return cls(0.0001, 0.00001, 0.1, 0.8, len(values), None, None)

    monkeypatch.setattr(GARCH, "fit", classmethod(fake_fit))
    result = generate_forecasts("SIM", sessions, config)
    garch = {f.origin: f for f in result.forecasts if f.model == "garch"}
    assert garch[date(2024, 2, 12)].status == "insufficient_contiguous_history"
    assert garch[date(2024, 2, 13)].status == "awaiting_refit"
    assert garch[date(2024, 2, 16)].status == "awaiting_refit"
    assert garch[date(2024, 2, 20)].status == "ok"
