from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass(frozen=True)
class BenchmarkResult:
    n_bonds: int
    elapsed_seconds: float
    bonds_per_second: float
    mean_dirty_price: float
    mean_clean_price: float


def price_batch_numpy(
    face_values: np.ndarray,
    coupon_rates: np.ndarray,
    ytms: np.ndarray,
    n_periods: np.ndarray,
    frequencies: np.ndarray,
    first_period_frac: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """
    Vectorized NumPy bond pricer for fixed-rate bonds.

    Parameters
    ----------
    face_values : np.ndarray
        Par/face value of each bond.
    coupon_rates : np.ndarray
        Annual coupon rate (decimal) for each bond.
    ytms : np.ndarray
        Annual yield to maturity (decimal) for each bond.
    n_periods : np.ndarray
        Number of remaining coupon periods (integer >= 1).
    frequencies : np.ndarray
        Coupons per year (1 for annual, 2 for semi-annual).
    first_period_frac : np.ndarray | None
        Fractional period w in (0, 1] until the next coupon. Defaults to 1.0 (on coupon date).

    Returns
    -------
    Dict with 'dirty_price', 'clean_price', and 'accrued_interest' arrays.
    """
    face = np.asarray(face_values, dtype=np.float64)
    c_rate = np.asarray(coupon_rates, dtype=np.float64)
    y = np.asarray(ytms, dtype=np.float64)
    n = np.asarray(n_periods, dtype=np.float64)
    freq = np.asarray(frequencies, dtype=np.float64)

    if first_period_frac is None:
        w = np.ones_like(face, dtype=np.float64)
    else:
        w = np.asarray(first_period_frac, dtype=np.float64)

    r = y / freq
    coupon = face * c_rate / freq
    base = 1.0 + r

    # Handle r == 0 safely without division by zero
    zero_r = np.isclose(r, 0.0, atol=1e-12)
    safe_r = np.where(zero_r, 1.0, r)

    discount_n = np.power(base, -n)
    annuity = np.where(zero_r, n, (1.0 - discount_n) / safe_r)

    # Price as of previous coupon date, then compound forward by (1 - w) periods
    pv_prev_coupon = coupon * annuity + face * discount_n
    dirty_price = pv_prev_coupon * np.power(base, 1.0 - w)

    # Accrued interest = coupon * (1 - w)
    accrued_interest = coupon * (1.0 - w)
    clean_price = dirty_price - accrued_interest

    return {
        "dirty_price": dirty_price,
        "clean_price": clean_price,
        "accrued_interest": accrued_interest,
    }


def run_benchmark(n_bonds: int = 100_000, seed: int = 42) -> BenchmarkResult:
    """Generate a deterministic synthetic bond portfolio and benchmark pricing throughput."""
    rng = np.random.default_rng(seed)

    face = np.full(n_bonds, 100.0, dtype=np.float64)
    coupon_rates = rng.uniform(0.01, 0.12, size=n_bonds)
    ytms = rng.uniform(0.01, 0.12, size=n_bonds)
    n_periods = rng.integers(1, 61, size=n_bonds)
    frequencies = rng.choice(np.array([1, 2], dtype=np.float64), size=n_bonds)
    w = rng.uniform(0.05, 1.0, size=n_bonds)

    # Warm-up call to avoid cold-cache skew
    _ = price_batch_numpy(face[:1000], coupon_rates[:1000], ytms[:1000], n_periods[:1000], frequencies[:1000], w[:1000])

    start = time.perf_counter()
    result = price_batch_numpy(face, coupon_rates, ytms, n_periods, frequencies, w)
    elapsed = time.perf_counter() - start

    return BenchmarkResult(
        n_bonds=n_bonds,
        elapsed_seconds=elapsed,
        bonds_per_second=n_bonds / elapsed,
        mean_dirty_price=float(np.mean(result["dirty_price"])),
        mean_clean_price=float(np.mean(result["clean_price"])),
    )