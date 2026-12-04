"""Validate normalized prices and calculate adjacent-session total returns."""

import csv
import io
import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from volatility_forecasting.config import StudyConfig

CSV_FIELDS = ("session", "symbol", "close", "cash_distribution", "split_ratio")


@dataclass(frozen=True, slots=True)
class Bar:
    close: float
    cash_distribution: float
    split_ratio: float


@dataclass(frozen=True, slots=True)
class Observation:
    symbol: str
    session: date
    session_close_utc: datetime
    close: float | None
    cash_distribution: float | None
    split_ratio: float | None
    log_total_return: float | None
    return_status: Literal[
        "ok", "no_previous_session", "missing_bar", "missing_previous_bar"
    ]
    large_return: bool | None


def parse_bars(
    data: bytes, config: StudyConfig, session_dates: set[date]
) -> dict[tuple[str, date], Bar]:
    bars: dict[tuple[str, date], Bar] = {}
    symbols_seen: set[str] = set()
    with io.StringIO(data.decode("utf-8-sig"), newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            if next(reader, None) != list(CSV_FIELDS):
                raise ValueError(f"CSV header must be {','.join(CSV_FIELDS)}")
            for row in reader:
                try:
                    symbol, session, bar = parse_row(row, config, session_dates)
                    key = symbol, session
                    if key in bars:
                        raise ValueError(f"duplicate bar for {symbol} on {session}")
                except ValueError as exc:
                    raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
                bars[key] = bar
                symbols_seen.add(symbol)
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {reader.line_num}: {exc}") from exc

    missing = sorted(set(config.symbols) - symbols_seen)
    if missing:
        raise ValueError(f"no bars for study symbols: {', '.join(missing)}")
    return bars


def parse_row(
    row: list[str], config: StudyConfig, session_dates: set[date]
) -> tuple[str, date, Bar]:
    if len(row) != len(CSV_FIELDS):
        raise ValueError(f"expected {len(CSV_FIELDS)} fields, got {len(row)}")
    session_text, symbol, close_text, cash_text, split_text = row
    try:
        session = date.fromisoformat(session_text)
    except ValueError as exc:
        raise ValueError("session must be YYYY-MM-DD") from exc
    if session.isoformat() != session_text:
        raise ValueError("session must be YYYY-MM-DD")
    if symbol not in config.symbols:
        raise ValueError(f"unexpected symbol {symbol!r}")
    if not config.start <= session <= config.end:
        raise ValueError(f"{session} is outside the requested range")
    if session not in session_dates:
        raise ValueError(f"{session} is not an exchange session")

    close = finite_number(close_text, "close")
    cash = finite_number(cash_text, "cash_distribution")
    split = finite_number(split_text, "split_ratio")
    if close <= 0 or cash < 0 or split <= 0:
        raise ValueError(
            "close and split_ratio must be positive, cash_distribution nonnegative"
        )
    if not math.isfinite(close + cash):
        raise ValueError(
            "close plus cash_distribution is outside the supported numeric range"
        )
    return symbol, session, Bar(close, cash, split)


def finite_number(value: str, field: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def build_observations(
    config: StudyConfig,
    closes: dict[date, datetime],
    bars: dict[tuple[str, date], Bar],
) -> list[Observation]:
    observations: list[Observation] = []
    sessions = sorted(closes)
    for symbol in config.symbols:
        previous_bar: Bar | None = None
        for index, session in enumerate(sessions):
            bar = bars.get((symbol, session))
            value = None
            if bar is None:
                status: Literal[
                    "ok", "no_previous_session", "missing_bar", "missing_previous_bar"
                ] = "missing_bar"
            elif index == 0:
                status = "no_previous_session"
            elif previous_bar is None:
                status = "missing_previous_bar"
            else:
                value = (
                    math.log(bar.split_ratio)
                    + math.log(bar.close + bar.cash_distribution)
                    - math.log(previous_bar.close)
                )
                status = "ok"

            observations.append(
                Observation(
                    symbol=symbol,
                    session=session,
                    session_close_utc=closes[session],
                    close=bar.close if bar else None,
                    cash_distribution=bar.cash_distribution if bar else None,
                    split_ratio=bar.split_ratio if bar else None,
                    log_total_return=value,
                    return_status=status,
                    large_return=abs(value) > config.large_return_threshold
                    if value is not None
                    else None,
                )
            )
            previous_bar = bar
    return observations
