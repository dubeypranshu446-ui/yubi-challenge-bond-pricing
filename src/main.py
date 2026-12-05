from __future__ import annotations

from datetime import date

from src.batch import run_benchmark
from src.day_count import DayCountConvention
from src.pricer import price_bond, yield_to_maturity
from src.risk import risk_metrics
from src.schedule import Bond


def main() -> None:
    print("=== Yubi High-Precision Bond Pricing Engine ===\n")

    settlement = date(2026, 12, 5)
    bond = Bond(
        face_value=100.0,
        coupon_rate=0.06,
        maturity_date=date(2031, 8, 31),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT,
    )
    ytm = 0.0725

    res = price_bond(bond, settlement, ytm)
    recovered_ytm = yield_to_maturity(bond, settlement, res.clean_price, is_clean=True)
    risk = risk_metrics(bond, settlement, ytm)

    print(f"Sample Bond: Face={bond.face_value}, Coupon={bond.coupon_rate:.2%}, "
          f"Maturity={bond.maturity_date}, Freq={bond.frequency}, DayCount={bond.day_count.value}")
    print(f"Settlement : {settlement} | Input YTM: {ytm:.4%}")
    print(f"  Clean Price      : {res.clean_price:.6f}")
    print(f"  Accrued Interest : {res.accrued_interest:.6f}")
    print(f"  Dirty Price      : {res.dirty_price:.6f}")
    print(f"  Recovered YTM    : {recovered_ytm:.8%} (err={abs(recovered_ytm - ytm):.2e})")
    print(f"  Macaulay Dur     : {risk.macaulay_duration:.6f} yrs")
    print(f"  Modified Dur     : {risk.modified_duration:.6f} yrs")
    print(f"  Convexity        : {risk.convexity:.6f}")
    print(f"  DV01             : {risk.dv01:.6f}")
    print(f"  Yield Elasticity : {risk.yield_elasticity:.6f}\n")

    bench = run_benchmark(n_bonds=100_000, seed=42)
    print("=== NumPy Batch Pricing Benchmark ===")
    print(f"  Bonds Priced     : {bench.n_bonds:,}")
    print(f"  Elapsed Time     : {bench.elapsed_seconds:.4f} s")
    print(f"  Throughput       : {bench.bonds_per_second:,.0f} bonds/sec")
    print(f"  Mean Dirty Price : {bench.mean_dirty_price:.4f}")
    print(f"  Mean Clean Price : {bench.mean_clean_price:.4f}")


if __name__ == "__main__":
    main()