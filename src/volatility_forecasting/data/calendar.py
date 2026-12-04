"""US equity session labels and actual scheduled close times."""

from datetime import date, datetime, timedelta

import exchange_calendars

CALENDAR = "XNYS"


def session_closes(start: date, end: date) -> dict[date, datetime]:
    # Pad the calendar so even a one-day or holiday-only request can be checked.
    calendar = exchange_calendars.get_calendar(
        CALENDAR, start=str(start - timedelta(days=7)), end=str(end + timedelta(days=7))
    )
    return {
        session.date(): calendar.session_close(session).to_pydatetime()
        for session in calendar.sessions
        if start <= session.date() <= end
    }
