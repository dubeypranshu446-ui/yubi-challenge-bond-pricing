from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import List, Tuple

from src.day_count import year_fraction
from src.schedule import Bond, CashFlow, generate_schedule


@dataclass(frozen=True)
class PriceResult:
    clean_price: float
    dirty_price: float
    accrued_interest: float


def _discount_exponents(
    bond: Bond,
    settlement_date: date,
    cash_flows: List[CashFlow],
    prev_coupon: date,
    next_coupon: date,
) -> Tuple[List[float], int]:
    """
    Return (exponents_in_periods, compounding_frequency) for discounting cash flows.
    """
    if bond.frequency == 0 or bond.coupon_rate == 0.0:
        comp_freq = bond.frequency if bond.frequency > 0 else 1
        t_years = year_fraction(settlement_date, bond.maturity_date, bond.day_count)
        return [t_years * comp_freq], comp_freq

    if settlement_date == prev_coupon:
        w = 1.0
    else:
        rem = year_fraction(
            settlement_date,
            next_coupon,
            bond.day_count,
            period_start=prev_coupon,
            period_end=next_coupon,
            frequency=bond.frequency,
        )
        full = year_fraction(
            prev_coupon,
            next_coupon,
            bond.day_count,
            period_start=prev_coupon,
            period_end=next_coupon,
            frequency=bond.frequency,
        )
        w = rem / full if full > 0 else 1.0

    exponents = [w + i for i in range(len(cash_flows))]
    return exponents, bond.frequency


def accrued_interest(bond: Bond, settlement_date: date) -> float:
    """Calculate accrued interest from the previous coupon date to settlement_date."""
    if bond.frequency == 0 or bond.coupon_rate == 0.0:
        return 0.0

    _, prev_coupon, next_coupon = generate_schedule(bond, settlement_date)
    if settlement_date == prev_coupon:
        return 0.0

    accrual_frac = year_fraction(
        prev_coupon,
        settlement_date,
        bond.day_count,
        period_start=prev_coupon,
        period_end=next_coupon,
        frequency=bond.frequency,
    )
    return bond.face_value * bond.coupon_rate * accrual_frac


def dirty_price(bond: Bond, settlement_date: date, ytm: float) -> float:
    """Calculate dirty (full) price of the bond given a yield to maturity."""
    cash_flows, prev_coupon, next_coupon = generate_schedule(bond, settlement_date)
    exponents, freq = _discount_exponents(bond, settlement_date, cash_flows, prev_coupon, next_coupon)

    if 1.0 + ytm / freq <= 0.0:
        raise ValueError(f"Yield {ytm} results in non-positive discount base for frequency {freq}")

    base = 1.0 + ytm / freq
    return sum(cf.amount / (base ** exp) for cf, exp in zip(cash_flows, exponents))


def clean_price(bond: Bond, settlement_date: date, ytm: float) -> float:
    """Calculate clean (flat) price = dirty price - accrued interest."""
    return dirty_price(bond, settlement_date, ytm) - accrued_interest(bond, settlement_date)


def price_bond(bond: Bond, settlement_date: date, ytm: float) -> PriceResult:
    """Return clean price, dirty price, and accrued interest together."""
    ai = accrued_interest(bond, settlement_date)
    dp = dirty_price(bond, settlement_date, ytm)
    return PriceResult(clean_price=dp - ai, dirty_price=dp, accrued_interest=ai)


def _dirty_price_and_derivative(
    cash_flows: List[CashFlow],
    exponents: List[float],
    freq: int,
    ytm: float,
) -> Tuple[float, float]:
    """Compute dirty price and d(dirty_price)/d(ytm) in one pass."""
    base = 1.0 + ytm / freq
    price = 0.0
    d_price = 0.0
    for cf, exp in zip(cash_flows, exponents):
        pv = cf.amount / (base ** exp)
        price += pv
        d_price -= (exp / freq) * pv / base
    return price, d_price


def yield_to_maturity(
    bond: Bond,
    settlement_date: date,
    target_price: float,
    *,
    is_clean: bool = True,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """
    Solve for Yield to Maturity (YTM) from clean or dirty price.
    Uses Newton-Raphson with an automatic bisection fallback for guaranteed convergence.
    """
    if target_price <= 0:
        raise ValueError("target_price must be positive")

    ai = accrued_interest(bond, settlement_date) if is_clean else 0.0
    target_dirty = target_price + ai

    cash_flows, prev_coupon, next_coupon = generate_schedule(bond, settlement_date)
    exponents, freq = _discount_exponents(bond, settlement_date, cash_flows, prev_coupon, next_coupon)

    # 1. Newton-Raphson
    y = bond.coupon_rate if bond.coupon_rate > 0 else 0.05
    min_y = -freq + 1e-6

    for _ in range(max_iter):
        if y <= min_y:
            break
        p, dp = _dirty_price_and_derivative(cash_flows, exponents, freq, y)
        diff = p - target_dirty
        if abs(diff) < tol:
            return y
        if abs(dp) < 1e-14:
            break
        y_next = y - diff / dp
        if y_next <= min_y or y_next > 10.0:
            break
        if abs(y_next - y) < tol:
            return y_next
        y = y_next

    # 2. Bisection fallback
    low = -0.95 if freq == 1 else -1.90
    high = 5.0

    def f(rate: float) -> float:
        p, _ = _dirty_price_and_derivative(cash_flows, exponents, freq, rate)
        return p - target_dirty

    f_low = f(low)
    f_high = f(high)
    if f_low * f_high > 0:
        raise RuntimeError(f"Could not bracket YTM for target price {target_price}")

    for _ in range(200):
        mid = 0.5 * (low + high)
        f_mid = f(mid)
        if abs(f_mid) < tol or (high - low) < tol:
            return mid
        if f_low * f_mid <= 0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid

    return 0.5 * (low + high)