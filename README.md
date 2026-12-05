# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing engine supporting fixed-rate (annual, semi-annual, and zero-coupon) bonds, multiple day-count conventions, analytical risk metrics, and vectorized NumPy batch valuation.

## Architecture
- `src/day_count.py` — `30/360` (US Bond Basis), `ACT/365` (Fixed), and `ACT/ACT` (ICMA/ISDA) year-fraction calculators.
- `src/schedule.py` — Backward-rolled cash-flow schedule generator with end-of-month (EOM) and leap-year handling.
- `src/pricer.py` — Accrued interest, dirty/clean pricing, and Yield-to-Maturity (YTM) solver using Newton-Raphson with automatic bisection fallback.
- `src/risk.py` — Analytical Macaulay duration, modified duration, convexity, DV01, and yield elasticity.
- `src/batch.py` — Vectorized NumPy batch pricer and throughput benchmark.
- `src/main.py` — End-to-end valuation demo and 100,000-bond benchmark runner.
- `tests/test_invariants.py` — Automated `pytest` suite verifying core financial invariants.

## One-Command Execution
Builds the pinned Docker container, runs the full invariant test suite, and executes the sample valuation + 100,000-bond benchmark in under 3 minutes:

```bash
make run