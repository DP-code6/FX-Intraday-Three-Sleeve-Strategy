"""Core daily performance and drawdown metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(pnl: np.ndarray) -> float:
    """Largest peak-to-trough fall in cumulative P&L (starting from 0)."""
    arr = np.asarray(pnl, dtype=float)
    if arr.size == 0:
        return 0.0
    equity = np.concatenate(([0.0], np.cumsum(arr)))
    peaks = np.maximum.accumulate(equity)
    return float(np.max(peaks - equity))


def longest_underwater_days(pnl: np.ndarray) -> int:
    """Longest consecutive run of days spent strictly below the prior equity peak."""
    arr = np.asarray(pnl, dtype=float)
    if arr.size == 0:
        return 0
    equity = np.cumsum(arr)
    peak = 0.0
    current = 0
    longest = 0
    for val in equity:
        if val >= peak:
            peak = val
            current = 0
        else:
            current += 1
            if current > longest:
                longest = current
    return int(longest)


def annualised_sharpe(daily_pnl: np.ndarray, trading_days_per_year: int = 252) -> float:
    """Annualised Sharpe ratio from a daily P&L series (including inactive days as 0)."""
    arr = np.asarray(daily_pnl, dtype=float)
    if arr.size < 2:
        return 0.0
    std = float(np.std(arr, ddof=1))
    if std <= 0.0:
        return 0.0
    return float(np.mean(arr) / std * np.sqrt(trading_days_per_year))


def annualised_sortino(daily_pnl: np.ndarray, trading_days_per_year: int = 252) -> float:
    """Annualised Sortino ratio using downside deviation below zero."""
    arr = np.asarray(daily_pnl, dtype=float)
    if arr.size < 2:
        return 0.0
    downside = np.minimum(arr, 0.0)
    dd_rms = float(np.sqrt(np.mean(downside ** 2)))
    if dd_rms <= 0.0:
        return 0.0
    return float(np.mean(arr) / dd_rms * np.sqrt(trading_days_per_year))


def compute_daily_metrics(
    daily_pnl: pd.Series,
    trade_counts: pd.Series | None = None,
    trading_days_per_year: int = 252,
) -> dict[str, float | int]:
    """Compute portfolio-level summary metrics from a daily P&L series."""
    s = pd.Series(daily_pnl, dtype=float).dropna()
    arr = s.to_numpy()
    n_days = int(arr.size)
    total = float(np.sum(arr))
    ann_pnl = float(np.mean(arr) * trading_days_per_year) if n_days else 0.0
    sharpe = annualised_sharpe(arr, trading_days_per_year)
    sortino = annualised_sortino(arr, trading_days_per_year)
    mdd = max_drawdown(arr)
    uw = longest_underwater_days(arr)

    active = arr[arr != 0.0]
    wins = active[active > 0.0]
    losses = active[active < 0.0]
    win_rate = float(len(wins) / len(active) * 100.0) if len(active) else 0.0
    gross_loss = float(np.abs(np.sum(losses)))
    profit_factor = float(np.sum(wins) / gross_loss) if gross_loss > 0 else float("inf")

    total_trades = int(trade_counts.sum()) if trade_counts is not None else int(len(active))
    mean_per_trade = float(total / total_trades) if total_trades > 0 else 0.0

    return {
        "valid_days": n_days,
        "total_trades": total_trades,
        "total_pnl": round(total, 2),
        "annualised_pnl": round(ann_pnl, 2),
        "mean_per_trade": round(mean_per_trade, 4),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 3) if np.isfinite(profit_factor) else float("inf"),
        "sharpe_daily": round(sharpe, 3),
        "sortino_daily": round(sortino, 3),
        "max_drawdown": round(mdd, 2),
        "longest_underwater_days": uw,
    }


def yearly_breakdown(daily_pnl: pd.Series, trading_days_per_year: int = 252) -> pd.DataFrame:
    """Return year-by-year total P&L, daily Sharpe, and max drawdown."""
    s = pd.Series(daily_pnl, dtype=float).dropna()
    if not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError("daily_pnl must have a DatetimeIndex for yearly_breakdown.")
    rows = []
    for year, grp in s.groupby(s.index.year):
        arr = grp.to_numpy()
        rows.append(
            {
                "year": int(year),
                "valid_days": int(len(arr)),
                "total_pnl": round(float(np.sum(arr)), 2),
                "sharpe_daily": round(annualised_sharpe(arr, trading_days_per_year), 3),
                "max_drawdown": round(max_drawdown(arr), 2),
            }
        )
    return pd.DataFrame(rows)
