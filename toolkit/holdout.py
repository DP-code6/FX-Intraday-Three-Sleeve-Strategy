"""Sealed-holdout evaluation harness with pre-registered pass/fail gates."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .metrics import compute_daily_metrics, yearly_breakdown


@dataclass(frozen=True)
class HoldoutGates:
    """Pre-registered thresholds fixed before inspecting the holdout sample."""

    min_total_mid: float = 0.0
    min_total_exec: float = 0.0
    min_sharpe_exec: float = 1.0
    min_sharpe_mid_alt: float = 1.3
    min_positive_years: int = 2
    max_drawdown_exec: float = 215.0


def evaluate_holdout(
    daily_mid: pd.Series,
    daily_exec: pd.Series,
    gates: HoldoutGates = HoldoutGates(),
) -> dict[str, object]:
    """Evaluate a strategy on a sealed holdout period against pre-registered gates."""
    m_mid = compute_daily_metrics(daily_mid)
    m_exec = compute_daily_metrics(daily_exec)
    yr_mid = yearly_breakdown(daily_mid)
    yr_exec = yearly_breakdown(daily_exec)

    pos_years_exec = int((yr_exec["total_pnl"] > 0).sum())
    pos_years_mid = int((yr_mid["total_pnl"] > 0).sum())

    checks = {
        "positive_on_mid": {
            "value": m_mid["total_pnl"],
            "threshold": f"> {gates.min_total_mid}",
            "pass": bool(m_mid["total_pnl"] > gates.min_total_mid),
        },
        "positive_on_exec": {
            "value": m_exec["total_pnl"],
            "threshold": f"> {gates.min_total_exec}",
            "pass": bool(m_exec["total_pnl"] > gates.min_total_exec),
        },
        "sharpe_gate": {
            "exec_sharpe": m_exec["sharpe_daily"],
            "mid_sharpe": m_mid["sharpe_daily"],
            "threshold": f"exec >= {gates.min_sharpe_exec} or mid >= {gates.min_sharpe_mid_alt}",
            "pass": bool(
                m_exec["sharpe_daily"] >= gates.min_sharpe_exec
                or m_mid["sharpe_daily"] >= gates.min_sharpe_mid_alt
            ),
        },
        "positive_years_gate": {
            "exec_positive_years": pos_years_exec,
            "mid_positive_years": pos_years_mid,
            "total_years": int(len(yr_exec)),
            "threshold": f">= {gates.min_positive_years}",
            "pass": bool(pos_years_exec >= gates.min_positive_years),
        },
        "max_drawdown_gate": {
            "exec_max_dd": m_exec["max_drawdown"],
            "mid_max_dd": m_mid["max_drawdown"],
            "threshold": f"<= {gates.max_drawdown_exec}",
            "pass": bool(m_exec["max_drawdown"] <= gates.max_drawdown_exec),
        },
    }

    overall = "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"
    return {
        "overall": overall,
        "checks": checks,
        "mid_metrics": m_mid,
        "exec_metrics": m_exec,
        "yearly_exec": yr_exec,
    }
