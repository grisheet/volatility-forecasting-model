from datetime import UTC, date, datetime

from volatility_forecasting.data.calendar import session_closes


def test_thanksgiving_holiday_and_early_close() -> None:
    closes = session_closes(date(2024, 11, 27), date(2024, 12, 2))
    assert closes == {
        date(2024, 11, 27): datetime(2024, 11, 27, 21, tzinfo=UTC),
        date(2024, 11, 29): datetime(2024, 11, 29, 18, tzinfo=UTC),
        date(2024, 12, 2): datetime(2024, 12, 2, 21, tzinfo=UTC),
    }


def test_session_close_respects_daylight_saving() -> None:
    closes = session_closes(date(2024, 3, 8), date(2024, 3, 11))
    assert closes[date(2024, 3, 8)] == datetime(2024, 3, 8, 21, tzinfo=UTC)
    assert closes[date(2024, 3, 11)] == datetime(2024, 3, 11, 20, tzinfo=UTC)


def test_default_research_window_spans_requested_dates() -> None:
    closes = session_closes(date(2010, 1, 1), date(2025, 12, 31))
    assert min(closes) == date(2010, 1, 4)
    assert max(closes) == date(2025, 12, 31)
    assert date(2012, 10, 29) not in closes  # Hurricane Sandy closure
