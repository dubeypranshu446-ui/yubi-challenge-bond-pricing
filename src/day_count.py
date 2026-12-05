from __future__ import annotations

import calendar
from datetime import date
from enum import Enum
from typing import Optional


class DayCountConvention(str, Enum):
    THIRTY_360 = "30/360"
    ACT_365 = "ACT/365"
    ACT_ACT = "ACT/ACT"


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _thirty_360_us(start: date, end: date) -> float:
    """US 30/360 (Bond Basis / NASD) with standard February EOM handling."""
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if _is_last_day_of_feb(start):
        if _is_last_day_of_feb(end):
            d2 = 30
        d1 = 30

    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return days / 360.0


def _act_365(start: date, end: date) -> float:
    """Actual/365 Fixed."""
    return (end - start).days / 365.0


def _act_act_isda(start: date, end: date) -> float:
    """Actual/Actual (ISDA): splits actual days across leap (366) and non-leap (365) years."""
    if start.year == end.year:
        denom = 366.0 if calendar.isleap(start.year) else 365.0
        return (end - start).days / denom

    total = 0.0
    # First partial year
    end_of_start_year = date(start.year + 1, 1, 1)
    denom_start = 366.0 if calendar.isleap(start.year) else 365.0
    total += (end_of_start_year - start).days / denom_start

    # Full intermediate years
    total += (end.year - start.year - 1)

    # Final partial year
    start_of_end_year = date(end.year, 1, 1)
    denom_end = 366.0 if calendar.isleap(end.year) else 365.0
    total += (end - start_of_end_year).days / denom_end

    return total


def _act_act_icma(
    start: date,
    end: date,
    period_start: date,
    period_end: date,
    frequency: int,
) -> float:
    """Actual/Actual (ICMA): standard for government and corporate bond coupon accrual."""
    period_days = (period_end - period_start).days
    if period_days <= 0:
        raise ValueError("period_end must be strictly after period_start")
    return (end - start).days / (frequency * period_days)


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
    *,
    period_start: Optional[date] = None,
    period_end: Optional[date] = None,
    frequency: int = 2,
) -> float:
    """
    Calculate the year fraction between two dates under the specified convention.
    Raises ValueError if end < start.
    """
    if end < start:
        raise ValueError(f"end date ({end}) cannot be before start date ({start})")
    if end == start:
        return 0.0

    conv = DayCountConvention(convention)

    if conv == DayCountConvention.THIRTY_360:
        return _thirty_360_us(start, end)
    if conv == DayCountConvention.ACT_365:
        return _act_365(start, end)
    if conv == DayCountConvention.ACT_ACT:
        if period_start is not None and period_end is not None:
            return _act_act_icma(start, end, period_start, period_end, frequency)
        return _act_act_isda(start, end)

    raise ValueError(f"Unsupported day-count convention: {convention}")