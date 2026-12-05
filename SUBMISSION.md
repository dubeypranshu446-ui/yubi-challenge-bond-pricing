### 6. `SUBMISSION.md` (Under 800 words — exact PDF template)



Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Pranshu Dubey
Institution & Roll Identifier: VIT Bhopal University | 23BCE11721
GitHub Repository Link: https://github.com/https://github.com/dubeypranshu446-ui/yubi-challenge-bond-pricing
Target Commit Hash: [RUN `git rev-parse HEAD` BEFORE SUBMITTING]

## 1. Problem Definition
Fixed-income markets require deterministic, high-precision valuation across heterogeneous term-sheet conventions, day-count rules, and high-throughput portfolios. This project implements a bond pricing engine that generates cash-flow schedules, computes clean/dirty prices and accrued interest, inverts price to Yield-to-Maturity (YTM), calculates risk sensitivities (including yield elasticity), and benchmarks vectorized batch valuation.

## 2. Solution Approach with Use Case
From a trading or risk-desk perspective, the engine executes a four-stage pipeline:
1. **Schedule Generation**: Given a bond's face value, coupon rate, maturity, frequency, and day-count convention, roll backward from maturity to produce exact future cash flows and coupon period boundaries.
2. **Valuation & Accrual**: Compute accrued interest using the specified day-count fraction, discount each cash flow to obtain the dirty price, and derive the clean price (`dirty - accrued`).
3. **Yield Inversion**: Solve for YTM from clean or dirty price using analytical Newton-Raphson, automatically falling back to bisection if derivatives approach zero or iterates leave the valid domain.
4. **Risk & Batch Analytics**: Compute analytical duration, convexity, DV01, and yield elasticity, and price 100,000-bond portfolios in vectorized NumPy.

**Trade-off Rationale**: Separating an exact date-aware scalar engine (`src/pricer.py`) from a closed-form vectorized batch engine (`src/batch.py`) preserves full calendar accuracy for individual term sheets while eliminating Python loop overhead for portfolio-scale workloads.

## 3. User Interface Design
A deterministic CLI (`src/main.py`) outputs single-bond valuation, YTM round-trip error, risk metrics, and batch throughput benchmarks, orchestrated via a single `make run` Docker command.

## 4. System Architecture & Technical Approach
- **Day-Count Conventions**: Implements US `30/360` (NASD/Bond Basis with February EOM rules), `ACT/365` Fixed, and `ACT/ACT` (ICMA for coupon periods; ISDA leap-year split fallback).
- **Pricing Formulation**: Dirty price discounts cash flows $CF_i$ at fractional period exponents $w + i$ using $(1 + y/f)^{-(w+i)}$, where $w$ is the remaining fraction of the current coupon period.
- **Price Elasticity of Demand**: Interpreted in fixed-income terms as **yield elasticity of price**, defined as $\frac{dP/P}{dy/y} = -D_{\text{mod}} \cdot y$, measuring percentage price sensitivity per 1% relative change in yield.
- **Data Structures & Runtime**: Immutable `dataclass(frozen=True)` models ensure thread-safe, side-effect-free valuation; contiguous `float64` NumPy arrays power SIMD-accelerated batch pricing.

## 5. Invariants, Concurrency & Edge Conditions
Verified automatically in `tests/test_invariants.py`:
- **Par Parity**: Coupon == YTM on a coupon date prices exactly at par with zero accrued interest.
- **Monotonicity**: Dirty price strictly decreases as yield increases.
- **Round-Trip Parity**: `price -> YTM -> price` recovers inputs within `1e-9` across all conventions and frequencies.
- **Zero-Coupon Closed Form**: Matches $F / (1+y)^T$ to `1e-12` relative tolerance.
- **Coupon-Date Accrual**: Accrued interest is strictly `0.0` on coupon dates, including Feb 29 leap-year dates.
- **Edge Cases**: Leap years (2024, 2028) and month-end roll dates (Aug 31 ↔ Feb 28/29).
- **Finite-Difference Check**: Analytical modified duration matches central finite-difference approximation within `1e-6`.

## 6. Empirical Benchmarks & Performance Metrics
Executed locally on Windows (Python 3.14, NumPy) with deterministic seed `42` across 100,000 synthetic fixed-rate bonds (1–60 periods, 1%–12% coupons/yields):
- **Elapsed Time**: `0.0123 s`
- **Throughput**: `8,142,991 bonds/sec`
- **YTM Round-Trip Error**: `2.78e-17`
- **Mean Dirty / Clean Price**: `113.0286` / `110.7043`

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off**: The NumPy batch engine uses the closed-form annuity formula for uniform periods rather than per-bond date-schedule construction, trading arbitrary irregular-stub support for >8M bonds/sec throughput.
- **10x Scale Bottlenecks & Remediation**: At 10M+ bonds, memory bandwidth and RAM allocation for intermediate `float64` arrays become the primary bottleneck. Remediation: process in cache-friendly chunks (e.g., 250k bonds/chunk) or offload to C++/Rust or Numba/CUDA kernels with in-place buffer reuse.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used**: Gemini (architecture planning, code drafting, and test scaffolding).
- **Documented Flaw & Fix**: During verification of `src/day_count.py`, the AI asserted that US `30/360` between `2024-01-31` and `2024-02-29` should return `30/360` (`0.083333`). Running the test revealed `29/360` (`0.080556`). Diagnosis: Under strict US `30/360` (NASD), `d2` on the last day of February is only adjusted to `30` if `d1` is *also* the last day of February—not when `d1` is Jan 31. I verified the code against the NASD rule, confirmed `29/360` was financially accurate, and locked the correct expectation into `tests/test_invariants.py`.