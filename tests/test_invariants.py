from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.batch import price_batch_numpy
from src.day_count import DayCountConvention, year_fraction
from src.pricer import accrued_interest, clean_price, dirty_price, price_bond, yield_to_maturity
from src.risk import risk_metrics
from src.schedule import Bond


def test_par_bond_prices_at_par():
    """Invariant 1: A bond with coupon == yield on a coupon date prices exactly at par."""
    bond = Bond(100.0, 0.06, date(2030, 6, 30), frequency=2, day_count=DayCountConvention.ACT_ACT)
    settlement = date(2026, 6, 30)  # Exact coupon date
    res = price_bond(bond, settlement, ytm=0.06)
    assert res.clean_price == pytest.approx(100.0, abs=1e-9)
    assert res.dirty_price == pytest.approx(100.0, abs=1e-9)
    assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)


def test_price_falls_as_yield_rises():
    """Invariant 2: Bond price is strictly monotonically decreasing with yield."""
    bond = Bond(100.0, 0.05, date(2032, 12, 15), frequency=2, day_count=DayCountConvention.ACT_365)
    settlement = date(2026, 12, 5)
    yields = [0.01, 0.03, 0.05, 0.07, 0.10, 0.15]
    prices = [dirty_price(bond, settlement, y) for y in yields]
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))


@pytest.mark.parametrize("conv", [DayCountConvention.THIRTY_360, DayCountConvention.ACT_365, DayCountConvention.ACT_ACT])
@pytest.mark.parametrize("freq", [1, 2])
@pytest.mark.parametrize("ytm", [0.005, 0.04, 0.085, 0.18])
def test_price_to_yield_roundtrip(conv, freq, ytm):
    """Invariant 3: Price -> YTM -> Price returns the original price."""
    bond = Bond(100.0, 0.06, date(2031, 8, 31), frequency=freq, day_count=conv)
    settlement = date(2026, 12, 5)
    cp = clean_price(bond, settlement, ytm)
    recovered_ytm = yield_to_maturity(bond, settlement, cp, is_clean=True)
    recovered_cp = clean_price(bond, settlement, recovered_ytm)
    assert recovered_ytm == pytest.approx(ytm, abs=1e-9)
    assert recovered_cp == pytest.approx(cp, abs=1e-8)


def test_zero_coupon_matches_closed_form():
    """Invariant 4: A zero-coupon bond matches F / (1 + y)^T."""
    bond = Bond(1000.0, 0.0, date(2030, 12, 5), frequency=0, day_count=DayCountConvention.ACT_365)
    settlement = date(2026, 12, 5)
    ytm = 0.065
    t_years = year_fraction(settlement, bond.maturity_date, DayCountConvention.ACT_365)
    expected = 1000.0 / ((1.0 + ytm) ** t_years)
    assert dirty_price(bond, settlement, ytm) == pytest.approx(expected, rel=1e-12)
    assert accrued_interest(bond, settlement) == 0.0


def test_accrued_interest_zero_on_coupon_date():
    """Invariant 5: Accrued interest is strictly zero on any coupon payment date."""
    bond = Bond(100.0, 0.075, date(2029, 8, 31), frequency=2, day_count=DayCountConvention.ACT_ACT)
    assert accrued_interest(bond, date(2026, 8, 31)) == 0.0
    assert accrued_interest(bond, date(2027, 2, 28)) == 0.0
    assert accrued_interest(bond, date(2028, 2, 29)) == 0.0  # Leap year coupon date


def test_leap_year_and_month_end_day_counts():
    """Invariant 6: Day-count conventions handle leap years and month-end rules accurately."""
    # Leap year full year
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT) == pytest.approx(1.0)
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_365) == pytest.approx(366 / 365)

    # US 30/360 month-end rules
    assert year_fraction(date(2024, 1, 31), date(2024, 2, 29), DayCountConvention.THIRTY_360) == pytest.approx(29 / 360)
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360) == pytest.approx(30 / 360)
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360) == pytest.approx(1.0)


def test_duration_matches_finite_difference():
    """Invariant 7: Analytical modified duration matches central finite-difference approximation."""
    bond = Bond(100.0, 0.06, date(2031, 8, 31), frequency=2, day_count=DayCountConvention.ACT_ACT)
    settlement = date(2026, 12, 5)
    ytm = 0.07
    dy = 1e-6

    p0 = dirty_price(bond, settlement, ytm)
    p_up = dirty_price(bond, settlement, ytm + dy)
    p_down = dirty_price(bond, settlement, ytm - dy)

    fd_mod_dur = -(p_up - p_down) / (2.0 * dy * p0)
    metrics = risk_metrics(bond, settlement, ytm)

    assert metrics.modified_duration == pytest.approx(fd_mod_dur, rel=1e-6)


def test_batch_numpy_matches_scalar_pricer():
    """Verify vectorized NumPy batch engine matches scalar engine on coupon dates."""
    bond = Bond(100.0, 0.06, date(2030, 6, 30), frequency=2, day_count=DayCountConvention.ACT_ACT)
    settlement = date(2026, 6, 30)  # 8 semi-annual periods remaining
    ytm = 0.075

    scalar_res = price_bond(bond, settlement, ytm)
    batch_res = price_batch_numpy(
        face_values=np.array([100.0]),
        coupon_rates=np.array([0.06]),
        ytms=np.array([ytm]),
        n_periods=np.array([8]),
        frequencies=np.array([2]),
        first_period_frac=np.array([1.0]),
    )

    assert batch_res["dirty_price"][0] == pytest.approx(scalar_res.dirty_price, rel=1e-10)
    assert batch_res["clean_price"][0] == pytest.approx(scalar_res.clean_price, rel=1e-10)