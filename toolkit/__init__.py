"""Generic statistical validation toolkit for intraday trading research."""

from .metrics import compute_daily_metrics, yearly_breakdown
from .permutation import sign_flip_permutation_test, random_shift_permutation_test
from .monte_carlo import block_bootstrap_monte_carlo
from .holdout import HoldoutGates, evaluate_holdout
from .costs import cost_sensitivity_sweep, deflated_sharpe_ratio

__all__ = [
    "compute_daily_metrics",
    "yearly_breakdown",
    "sign_flip_permutation_test",
    "random_shift_permutation_test",
    "block_bootstrap_monte_carlo",
    "HoldoutGates",
    "evaluate_holdout",
    "cost_sensitivity_sweep",
    "deflated_sharpe_ratio",
]
