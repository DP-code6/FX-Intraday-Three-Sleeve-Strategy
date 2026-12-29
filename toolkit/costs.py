"""Transaction-cost sensitivity sweep and Deflated Sharpe Ratio helper."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .metrics import annualised_sharpe, max_drawdown


def cost_sensitivity_sweep(
    daily_gross_pnl: pd.Series,
    daily_trade_counts: pd.Series,
    cost_levels: list[float] | tuple[float, ...] = (0.0, 0.2, 0.3, 0.5, 0.75, 1.0),
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Evaluate total P&L, Sharpe, and max drawdown across per-trade cost levels."""
    gross = pd.Series(daily_gross_pnl, dtype=float)
    trades = pd.Series(daily_trade_counts, dtype=float).reindex(gross.index).fillna(0.0)
    rows = []
    for cost in cost_levels:
        net = (gross - cost * trades).to_numpy()
        rows.append(
            {
                "cost_per_trade": float(cost),
                "total_pnl": round(float(np.sum(net)), 2),
                "mean_per_trade": round(float(np.sum(net) / trades.sum()), 4) if trades.sum() > 0 else 0.0,
                "sharpe_daily": round(annualised_sharpe(net, trading_days_per_year), 3),
                "max_drawdown": round(max_drawdown(net), 2),
            }
        )
    return pd.DataFrame(rows)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf_approx(p: float) -> float:
    """Acklam's rational approximation to the standard normal quantile (no scipy needed)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie strictly between 0 and 1.")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def deflated_sharpe_ratio(
    daily_pnl: np.ndarray,
    n_trials: int = 20,
    trading_days_per_year: int = 252,
) -> dict[str, float | int]:
    """Approximate Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Adjusts an observed Sharpe ratio for non-normal skewness/kurtosis and for the
    expected maximum Sharpe ratio across n_trials independent strategy variants.
    """
    arr = np.asarray(daily_pnl, dtype=float)
    n = arr.size
    if n < 10:
        raise ValueError("Need at least 10 observations.")
    std = float(np.std(arr, ddof=1))
    if std <= 0:
        return {"observed_sharpe_ann": 0.0, "expected_max_null_sharpe_ann": 0.0, "dsr_probability": 0.5, "n_trials": n_trials}

    sr_daily = float(np.mean(arr) / std)
    z = (arr - np.mean(arr)) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    # Expected maximum of n_trials standard normals (Euler-Mascheroni approximation)
    euler_gamma = 0.5772156649
    if n_trials <= 1:
        sr0_daily = 0.0
    else:
        z1 = _norm_ppf_approx(1.0 - 1.0 / n_trials)
        z2 = _norm_ppf_approx(1.0 - 1.0 / (n_trials * math.e))
        e_max_z = (1.0 - euler_gamma) * z1 + euler_gamma * z2
        # Daily Sharpe under null has std approx 1/sqrt(n)
        sr0_daily = e_max_z / math.sqrt(n)

    denom = math.sqrt(max(1e-12, 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2)))
    z_stat = (sr_daily - sr0_daily) * math.sqrt(n - 1) / denom
    dsr = _norm_cdf(z_stat)

    return {
        "observed_sharpe_ann": round(sr_daily * math.sqrt(trading_days_per_year), 3),
        "expected_max_null_sharpe_ann": round(sr0_daily * math.sqrt(trading_days_per_year), 3),
        "dsr_probability": round(dsr, 4),
        "n_trials": int(n_trials),
    }
