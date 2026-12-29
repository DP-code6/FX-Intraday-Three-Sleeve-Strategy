"""Circular block-bootstrap Monte Carlo simulation for drawdown and return bands."""

from __future__ import annotations

import numpy as np

from .metrics import longest_underwater_days, max_drawdown


def block_bootstrap_monte_carlo(
    daily_pnl: np.ndarray,
    horizon_days: int = 252,
    block_size: int = 5,
    n_paths: int = 5000,
    seed: int = 42,
) -> dict[str, object]:
    """Simulate future equity paths by resampling contiguous blocks of daily P&L.

    Using a circular block bootstrap (e.g. 5-trading-day blocks) preserves short-term
    volatility clustering and weekly structure better than i.i.d. single-day shuffling.
    """
    arr = np.asarray(daily_pnl, dtype=float)
    n = arr.size
    if n < block_size:
        raise ValueError("daily_pnl length must be at least block_size.")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(horizon_days / block_size))
    offsets = np.arange(block_size)

    totals = np.empty(n_paths, dtype=float)
    max_dds = np.empty(n_paths, dtype=float)
    underwaters = np.empty(n_paths, dtype=int)

    for i in range(n_paths):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:horizon_days] % n
        path = arr[idx]
        totals[i] = float(np.sum(path))
        max_dds[i] = max_drawdown(path)
        underwaters[i] = longest_underwater_days(path)

    return {
        "horizon_days": int(horizon_days),
        "block_size": int(block_size),
        "n_paths": int(n_paths),
        "total_return_percentiles": {
            "p5": round(float(np.percentile(totals, 5)), 2),
            "p25": round(float(np.percentile(totals, 25)), 2),
            "p50": round(float(np.percentile(totals, 50)), 2),
            "p75": round(float(np.percentile(totals, 75)), 2),
            "p95": round(float(np.percentile(totals, 95)), 2),
        },
        "max_drawdown_percentiles": {
            "p50": round(float(np.percentile(max_dds, 50)), 2),
            "p90": round(float(np.percentile(max_dds, 90)), 2),
            "p95": round(float(np.percentile(max_dds, 95)), 2),
            "p99": round(float(np.percentile(max_dds, 99)), 2),
        },
        "underwater_days_percentiles": {
            "p50": int(np.percentile(underwaters, 50)),
            "p95": int(np.percentile(underwaters, 95)),
        },
        "prob_negative_total": round(float(np.mean(totals < 0.0)), 4),
    }
