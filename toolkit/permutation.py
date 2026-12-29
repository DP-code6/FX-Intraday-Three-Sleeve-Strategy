"""Permutation (luck) tests for rule-based trading strategies."""

from __future__ import annotations

import numpy as np

from .metrics import annualised_sharpe


def sign_flip_permutation_test(
    daily_pnl: np.ndarray,
    n_perm: int = 5000,
    seed: int = 42,
    trading_days_per_year: int = 252,
) -> dict[str, float | int | np.ndarray]:
    """Randomly flip the sign (+1 / -1) of each day's P&L to test directional edge.

    Under the null hypothesis that trade direction has no skill, the distribution
    of daily P&L is symmetric around zero. Empirical p-value uses the +1 smoothing
    convention: (count(null >= observed) + 1) / (n_perm + 1).
    """
    arr = np.asarray(daily_pnl, dtype=float)
    observed = annualised_sharpe(arr, trading_days_per_year)
    rng = np.random.default_rng(seed)
    n = arr.size
    sqrt_t = np.sqrt(trading_days_per_year)

    null_sharpes = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        signs = rng.choice((-1.0, 1.0), size=n)
        flipped = arr * signs
        std = float(np.std(flipped, ddof=1))
        null_sharpes[i] = (float(np.mean(flipped)) / std * sqrt_t) if std > 0 else 0.0

    p_value = float((np.sum(null_sharpes >= observed) + 1) / (n_perm + 1))
    return {
        "observed_sharpe": round(observed, 3),
        "null_mean": round(float(np.mean(null_sharpes)), 3),
        "null_p95": round(float(np.percentile(null_sharpes, 95)), 3),
        "null_p99": round(float(np.percentile(null_sharpes, 99)), 3),
        "p_value": round(p_value, 4),
        "n_perm": int(n_perm),
        "null_distribution": null_sharpes,
    }


def random_shift_permutation_test(
    positions: np.ndarray,
    bar_returns: np.ndarray,
    cost_per_turnover: float = 0.0,
    n_perm: int = 2000,
    seed: int = 42,
    bars_per_year: int = 252,
) -> dict[str, float | int | np.ndarray]:
    """Circularly shift signal positions against returns to test timing skill.

    Preserves the exact autocorrelation and trade frequency of the strategy while
    breaking alignment between entry times and market moves.
    """
    pos = np.asarray(positions, dtype=float)
    ret = np.asarray(bar_returns, dtype=float)
    if pos.shape != ret.shape:
        raise ValueError("positions and bar_returns must have the same shape.")
    n = pos.size
    if n < 10:
        raise ValueError("Need at least 10 observations for a shift permutation test.")

    def _eval(p: np.ndarray) -> float:
        turnover = np.abs(np.diff(p, prepend=0.0))
        pnl = p * ret - cost_per_turnover * turnover
        return annualised_sharpe(pnl, bars_per_year)

    observed = _eval(pos)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(1, n, size=n_perm)
    null_sharpes = np.empty(n_perm, dtype=float)
    for i, s in enumerate(shifts):
        null_sharpes[i] = _eval(np.roll(pos, int(s)))

    p_value = float((np.sum(null_sharpes >= observed) + 1) / (n_perm + 1))
    return {
        "observed_sharpe": round(observed, 3),
        "null_median": round(float(np.median(null_sharpes)), 3),
        "null_p95": round(float(np.percentile(null_sharpes, 95)), 3),
        "null_p99": round(float(np.percentile(null_sharpes, 99)), 3),
        "p_value": round(p_value, 4),
        "n_perm": int(n_perm),
        "null_distribution": null_sharpes,
    }
