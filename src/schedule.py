from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from typing import List, Tuple

from src.day_count import DayCountConvention


@dataclass(frozen=True)
class Bond:
    face_value: float
    coupon_rate: float  # Annual coupon rate as a decimal (e.g., 0.06 for 6%)
    maturity_date: date
    frequency: int = 2  # 1 = annual, 2 = semi-annual, 0 = zero-coupon
    day_count: DayCountConvention = DayCountConvention.ACT_ACT

    def __post_init__(self) -> None:
        if self.face_value <= 0:
            raise ValueError("face_value must be positive")
        if self.coupon_rate < 0:
            raise ValueError("coupon_rate cannot be negative")
        if self.frequency not in (0, 1, 2):
            raise ValueError("frequency must be 0 (zero-coupon), 1 (annual), or 2 (semi-annual)")


@dataclass(frozen=True)
class CashFlow:
    payment_date: date
    amount: float
    period_start: date
    period_end: date


def _subtract_months(d: date, months: int, eom_anchor: bool) -> date:
    """Subtract a given number of months, preserving end-of-month if anchored."""
    total_months = (d.year * 12 + (d.month - 1)) - months
    year = total_months // 12
    month = (total_months % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    day = last_day if eom_anchor else min(d.day, last_day)
    return date(year, month, day)


def generate_schedule(bond: Bond, settlement_date: date) -> Tuple[List[CashFlow], date, date]:
    """
    Generate all future cash flows strictly after settlement_date.

    Returns:
        (cash_flows, prev_coupon_date, next_coupon_date)
    """
    if settlement_date >= bond.maturity_date:
        raise ValueError("settlement_date must be strictly before maturity_date")

    # Zero-coupon bond
    if bond.frequency == 0 or bond.coupon_rate == 0.0:
        cf = CashFlow(
            payment_date=bond.maturity_date,
            amount=bond.face_value,
            period_start=settlement_date,
            period_end=bond.maturity_date,
        )
        return [cf], settlement_date, bond.maturity_date

    step_months = 12 // bond.frequency
    eom_anchor = bond.maturity_date.day == calendar.monthrange(
        bond.maturity_date.year, bond.maturity_date.month
    )[1]

    # Roll backward from maturity until we step on or before settlement_date
    dates: List[date] = [bond.maturity_date]
    k = 1
    while dates[-1] > settlement_date:
        dates.append(_subtract_months(bond.maturity_date, k * step_months, eom_anchor))
        k += 1

    dates.reverse()  # Chronological: dates[0] <= settlement_date < dates[1] ... <= maturity_date

    prev_coupon = dates[0]
    next_coupon = dates[1]
    coupon_amt = bond.face_value * bond.coupon_rate / bond.frequency

    cash_flows: List[CashFlow] = []
    for i in range(1, len(dates)):
        p_start = dates[i - 1]
        p_end = dates[i]
        amt = coupon_amt + (bond.face_value if p_end == bond.maturity_date else 0.0)
        cash_flows.append(
            CashFlow(
                payment_date=p_end,
                amount=amt,
                period_start=p_start,
                period_end=p_end,
            )
        )

    return cash_flows, prev_coupon, next_coupon