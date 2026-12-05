from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.pricer import _discount_exponents
from src.schedule import Bond, generate_schedule


@dataclass(frozen=True)
class RiskMetrics:
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float  # % change in dirty price per 1% relative change in yield


def risk_metrics(bond: Bond, settlement_date: date, ytm: float) -> RiskMetrics:
    """
    Compute analytical fixed-income risk metrics at a given YTM:
    - Macaulay Duration (years)
    - Modified Duration (years)
    - Convexity (years^2)
    - DV01 (price change per 1 bp = 0.0001 drop in yield)
    - Yield Elasticity: (dP / P) / (dy / y) = -Modified Duration * ytm
    """
    cash_flows, prev_coupon, next_coupon = generate_schedule(bond, settlement_date)
    exponents, freq = _discount_exponents(bond, settlement_date, cash_flows, prev_coupon, next_coupon)

    base = 1.0 + ytm / freq
    if base <= 0.0:
        raise ValueError(f"Yield {ytm} results in non-positive discount base for frequency {freq}")

    dirty_p = 0.0
    weighted_time = 0.0
    weighted_conv = 0.0

    for cf, exp in zip(cash_flows, exponents):
        pv = cf.amount / (base ** exp)
        dirty_p += pv
        t_years = exp / freq
        weighted_time += t_years * pv
        weighted_conv += (exp * (exp + 1.0) / (freq ** 2)) * pv

    mac_dur = weighted_time / dirty_p
    mod_dur = mac_dur / base
    conv = weighted_conv / (dirty_p * (base ** 2))
    dv01 = mod_dur * dirty_p * 1e-4
    elasticity = -mod_dur * ytm

    return RiskMetrics(
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=conv,
        dv01=dv01,
        yield_elasticity=elasticity,
    )