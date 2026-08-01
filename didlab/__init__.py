"""
didlab — a difference-in-differences laboratory.

Every estimator is checked against a truth that is known exactly rather than
assumed, using three kinds of test:

  * algebraic identities that must hold in any dataset (weights sum to one; the
    Goodman-Bacon components reproduce the TWFE coefficient),
  * noiseless recovery, where a correctly specified estimator must return the true
    estimand to machine precision,
  * cross-implementation agreement between estimators that theory says coincide
    (Sun-Abraham vs Callaway-Sant'Anna; Gardner vs BJS; Wooldridge vs CS).

See tests/test_didlab.py for the full suite.
"""

from .core import Panel, make_panel, NEVER, twoway_demean, ols_pivoted, cluster_se, logit_irls
from .estimators import (
    did_2x2, twfe_static, twfe_event_study,
    callaway_santanna, cs_aggregate, sun_abraham, bjs_imputation,
    gardner_two_stage, wooldridge_etwfe, stacked_did, did_m,
    ddd_2x2, ddd_staggered, changes_in_changes, dose_response,
    callaway_santanna_conditional,
)
from .diagnostics import (
    dcdh_weights, bacon_decomposition, honest_did, permutation_test, pretrend_power,
)

__version__ = "0.1.0"

__all__ = [
    "Panel", "make_panel", "NEVER", "twoway_demean", "ols_pivoted", "cluster_se", "logit_irls",
    "did_2x2", "twfe_static", "twfe_event_study",
    "callaway_santanna", "cs_aggregate", "sun_abraham", "bjs_imputation",
    "gardner_two_stage", "wooldridge_etwfe", "stacked_did", "did_m",
    "ddd_2x2", "ddd_staggered", "changes_in_changes", "dose_response",
    "callaway_santanna_conditional",
    "dcdh_weights", "bacon_decomposition", "honest_did", "permutation_test", "pretrend_power",
]
