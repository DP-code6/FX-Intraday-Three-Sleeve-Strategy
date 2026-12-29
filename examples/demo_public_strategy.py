"""Runnable demonstration of the research validation toolkit on a PUBLIC placeholder strategy.

This script does NOT contain the private EUR/USD intraday signals. Instead, it
generates synthetic daily FX-like price data and runs a simple public moving-average
crossover through the exact same validation pipeline:
  1. In-sample vs sealed-holdout split
  2. Sign-flip and random-shift permutation (luck) tests
  3. Circular block-bootstrap Monte Carlo drawdown bands
  4. Transaction-cost sensitivity sweep and Deflated Sharpe Ratio check
  5. Pre-registered holdout pass/fail gate evaluation
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

# Allow running directly as python examples/demo_public_strategy.py
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from toolkit import (
    HoldoutGates,
    block_bootstrap_monte_carlo,
    compute_daily_metrics,
    cost_sensitivity_sweep,
    deflated_sharpe_ratio,
    evaluate_holdout,
    random_shift_permutation_test,
    sign_flip_permutation_test,
)


def generate_synthetic_fx_pips(n_days: int = 2772, seed: int = 2026) -> pd.DataFrame:
    """Create 11 years of synthetic weekday FX close prices with mild trend persistence."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=n_days)
    # AR(1)-style mild drift component + noise (in pips)
    drift = np.zeros(n_days)
    for t in range(1, n_days):
        drift[t] = 0.92 * drift[t - 1] + rng.normal(0.0, 0.9)
    daily_change_pips = drift + rng.normal(0.0, 45.0, size=n_days)
    price = 1.1000 + np.cumsum(daily_change_pips) * 1e-4
    return pd.DataFrame({"close": price, "change_pips": daily_change_pips}, index=dates)


def run_ma_crossover(df: pd.DataFrame, fast: int = 10, slow: int = 40, spread_pips: float = 0.3) -> pd.DataFrame:
    """Simple public placeholder strategy: long when fast MA > slow MA, else short."""
    fast_ma = df["close"].rolling(fast).mean()
    slow_ma = df["close"].rolling(slow).mean()
    # Shift by 1 bar to prevent look-ahead bias
    pos = np.where(fast_ma > slow_ma, 1.0, -1.0)
    pos = pd.Series(pos, index=df.index).shift(1).fillna(0.0)
    pos.iloc[:slow] = 0.0

    turnover = pos.diff().abs().fillna(0.0)
    # Count round-trip entry transitions as trades
    trades = (turnover > 0).astype(float)
    gross_pnl = pos * df["change_pips"]
    exec_pnl = gross_pnl - spread_pips * trades
    return pd.DataFrame({"position": pos, "trades": trades, "mid_pnl": gross_pnl, "exec_pnl": exec_pnl})


def main() -> None:
    df = generate_synthetic_fx_pips()
    strat = run_ma_crossover(df, fast=10, slow=40, spread_pips=0.3)

    is_mask = strat.index < "2024-01-01"
    ho_mask = strat.index >= "2024-01-01"
    is_df = strat.loc[is_mask]
    ho_df = strat.loc[ho_mask]

    print("=== PUBLIC PLACEHOLDER DEMO: MA(10/40) ON SYNTHETIC FX DATA ===")
    print(f"In-sample days: {len(is_df)} | Sealed holdout days: {len(ho_df)}\n")

    print("1. In-sample metrics (after 0.3-pip spread):")
    for k, v in compute_daily_metrics(is_df["exec_pnl"], is_df["trades"]).items():
        print(f"   {k:24s}: {v}")

    print("\n2. Permutation tests (in-sample):")
    p_flip = sign_flip_permutation_test(is_df["exec_pnl"].to_numpy(), n_perm=1000, seed=42)
    print(f"   Sign-flip  | obs Sharpe={p_flip['observed_sharpe']}, null p95={p_flip['null_p95']}, p={p_flip['p_value']}")
    p_shift = random_shift_permutation_test(
        is_df["position"].to_numpy(),
        df.loc[is_mask, "change_pips"].to_numpy(),
        cost_per_turnover=0.3,
        n_perm=500,
        seed=42,
    )
    print(f"   Rand-shift | obs Sharpe={p_shift['observed_sharpe']}, null p95={p_shift['null_p95']}, p={p_shift['p_value']}")

    print("\n3. Block-bootstrap Monte Carlo (in-sample, 3-year horizon, 5-day blocks):")
    mc = block_bootstrap_monte_carlo(is_df["exec_pnl"].to_numpy(), horizon_days=756, block_size=5, n_paths=1000, seed=42)
    print(f"   3y Max DD percentiles : {mc['max_drawdown_percentiles']}")
    print(f"   3y Return percentiles : {mc['total_return_percentiles']}")
    print(f"   Prob(3y total < 0)    : {mc['prob_negative_total']}")

    print("\n4. Cost sensitivity sweep (in-sample):")
    sweep = cost_sensitivity_sweep(is_df["mid_pnl"], is_df["trades"], cost_levels=(0.0, 0.3, 0.5, 1.0))
    print(sweep.to_string(index=False))

    print("\n5. Deflated Sharpe Ratio (adjusting for 25 research trials):")
    dsr = deflated_sharpe_ratio(is_df["exec_pnl"].to_numpy(), n_trials=25)
    print(f"   {dsr}")

    print("\n6. Sealed holdout evaluation (2024-2026) against pre-registered gates:")
    gates = HoldoutGates(min_total_mid=0.0, min_total_exec=0.0, min_sharpe_exec=0.5, min_sharpe_mid_alt=0.8, min_positive_years=2, max_drawdown_exec=1500.0)
    ho_res = evaluate_holdout(ho_df["mid_pnl"], ho_df["exec_pnl"], gates=gates)
    print(f"   Overall verdict: {ho_res['overall']}")
    for name, detail in ho_res["checks"].items():
        print(f"   - {name:22s}: {'PASS' if detail['pass'] else 'FAIL'} ({detail})")


if __name__ == "__main__":
    main()
