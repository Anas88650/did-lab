"""
didlab.diagnostics — what TWFE is really averaging, and how far you can trust it.

Contains the two decompositions that expose the weighting problem, plus the
sensitivity and power tools that turn "the pre-trends look fine" into a
quantitative statement.
"""

from __future__ import annotations

import numpy as np

from .core import Panel, twoway_demean
from .estimators import did_2x2, twfe_static


# ===========================================================================
# implicit weights
# ===========================================================================

def dcdh_weights(P: Panel):
    """
    de Chaisemartin-D'Haultfoeuille weights.

    Under Y_it = a_i + l_t + tau_it * D_it the static TWFE estimand is exactly

        beta = sum_{treated cells} w_it * tau_it,   w_it = Dtilde_it / sum(Dtilde^2)

    with sum(w_it) = 1, because sum(Dtilde * D) = sum(Dtilde^2) when Dtilde is the
    two-way residual of D. Weights are negative wherever Dtilde < 0 — cells the
    regression effectively subtracts. Negative weights are a property of the TIMING
    DESIGN, not of effect heterogeneity: they appear even when every effect is
    identical, and are harmless there only because the weights sum to one.
    """
    r = twfe_static(P)
    # General form: beta = sum(Dtilde * y)/sum(Dtilde^2), and under
    # y = a + l + tau*D this is sum(w * tau/D) with w = Dtilde*D/sum(Dtilde^2).
    # For binary D the D factor drops out and this is the familiar Dtilde/sum(Dtilde^2);
    # for a continuous dose it does not, and omitting it breaks sum(w) = 1.
    W = r["Dtilde"] * P.D / r["denom"]
    m = P.treated_cells
    w = W[m]
    per_unit = np.zeros_like(P.tau)
    np.divide(P.tau, P.D, out=per_unit, where=P.D > 0)
    return dict(W=W, w_treated=w, sum_w=float(w.sum()),
                n_negative=int((w < 0).sum()),
                share_negative=float((w < 0).mean()) if w.size else 0.0,
                mass_negative=float(w[w < 0].sum()) if (w < 0).any() else 0.0,
                implied_beta=float((W * per_unit)[m].sum()), beta=r["beta"])


def bacon_decomposition(P: Panel):
    """
    Goodman-Bacon decomposition of static TWFE into 2x2 DiDs.

    The weights are derived rather than recalled. Each 2x2 uses (n_a + n_b) units
    over some span of periods, and its weight is proportional to
        (sample share)^2 * nbar(1 - nbar) * (within-subsample treatment variance).
    For the "early vs late" comparison the sub-panel is the first g_l periods, a
    fraction (1 - Dbar_l) of time, inside which cohort k is treated for a fraction
    (Dbar_k - Dbar_l)/(1 - Dbar_l); the period-span factors cancel, leaving the
    closed forms below. The test suite checks sum(s) == 1 and
    sum(s * beta_2x2) == beta_TWFE.
    """
    assert P.design in ("staggered", "twobytwo", "ddd"), "Bacon needs absorbing treatment"
    N, T = P.N, P.T
    gs = [float(x) for x in P.cohorts]
    never = ~np.isfinite(P.g)
    nU = float(never.sum()) / N
    n = {k: float((P.g == k).sum()) / N for k in gs}
    Db = {k: (T - k) / T for k in gs}
    comps = []

    for k in gs:
        if nU > 0:
            npair, nbar = n[k] + nU, n[k] / (n[k] + nU)
            comps.append(dict(
                kind="treated vs never treated", label=f"cohort {int(k)} vs never treated",
                beta=did_2x2(P.Y, P.g == k, np.arange(T) >= k, control_rows=never),
                raw=npair ** 2 * nbar * (1 - nbar) * Db[k] * (1 - Db[k]), contaminated=False))

    for a in range(len(gs)):
        for b in range(a + 1, len(gs)):
            k, l = gs[a], gs[b]           # k earlier, so Dbar_k > Dbar_l
            npair, nbar = n[k] + n[l], n[k] / (n[k] + n[l])
            comps.append(dict(
                kind="treated vs not yet treated", label=f"cohort {int(k)} vs later {int(l)}",
                beta=did_2x2(P.Y, P.g == k, np.arange(T) >= k, control_rows=P.g == l,
                             use_cols=np.arange(T) < l),
                raw=npair ** 2 * nbar * (1 - nbar) * (Db[k] - Db[l]) * (1 - Db[k]),
                contaminated=False))
            comps.append(dict(
                kind="treated vs ALREADY treated", label=f"cohort {int(l)} vs earlier {int(k)}",
                beta=did_2x2(P.Y, P.g == l, np.arange(T) >= l, control_rows=P.g == k,
                             use_cols=np.arange(T) >= k),
                raw=npair ** 2 * nbar * (1 - nbar) * Db[l] * (Db[k] - Db[l]),
                contaminated=True))

    tot = sum(c["raw"] for c in comps)
    for c in comps:
        c["weight"] = c["raw"] / tot
    return dict(components=sorted(comps, key=lambda c: -c["weight"]),
                implied_beta=float(sum(c["weight"] * c["beta"] for c in comps
                                       if np.isfinite(c["beta"]))),
                sum_weights=float(sum(c["weight"] for c in comps)),
                weight_on_contaminated=float(sum(c["weight"] for c in comps if c["contaminated"])))


# ===========================================================================
# Honest DiD — Rambachan & Roth sensitivity
# ===========================================================================

def honest_did(coef: dict, se: dict, ref=-1, restriction="RM", M_grid=None, alpha=0.05):
    """
    Sensitivity analysis in the spirit of Rambachan & Roth (2023).

    Instead of testing whether pre-trends are flat, ask: how large would a violation
    of parallel trends have to be before the conclusion changes?

    restriction = "RM"  (relative magnitudes): the post-treatment change in the
        differential trend is at most Mbar times the LARGEST pre-treatment change.
        Mbar = 1 means "post-treatment violations no worse than what we already see".
        Bias bound at horizon h is h * Mbar * max|pre-period first difference|.

    restriction = "SD"  (smoothness): the differential trend has second differences
        bounded by M, so it can curve away from the linear extrapolation of the
        pre-trend by at most M*h*(h+1)/2.

    NOTE ON SCOPE. This returns the identified set inflated by a normal critical
    value, which is the sensitivity bound, not the conditional/hybrid inference
    procedure of the HonestDiD package. Breakdown values agree closely in the cases
    tested here; formal coverage under partial identification does not follow from
    this and is not claimed.
    """
    pre = sorted([e for e in coef if e < ref])
    post = sorted([e for e in coef if e >= 0])
    if not post:
        return dict(error="no post-treatment periods")
    if M_grid is None:
        M_grid = np.linspace(0, 10, 401)

    # first differences of the estimated pre-trend, treating coef[ref] = 0
    seq = pre + [ref]
    diffs = [abs(coef[seq[i + 1]] - coef[seq[i]]) for i in range(len(seq) - 1)]
    max_pre = max(diffs) if diffs else 0.0
    # linear extrapolation of the pre-trend, for the smoothness restriction
    slope = (coef[ref] - coef[pre[-1]]) if pre else 0.0

    out = {}
    for e in post:
        h = e - ref                      # horizons since the base period
        rows = []
        for M in M_grid:
            if restriction == "RM":
                b, centre = h * M * max_pre, coef[e]
            else:
                b, centre = M * h * (h + 1) / 2.0, coef[e] - slope * h
            crit = 1.959963984540054
            rows.append(dict(M=float(M),
                             lo=float(centre - b - crit * se.get(e, 0.0)),
                             hi=float(centre + b + crit * se.get(e, 0.0)),
                             id_lo=float(centre - b), id_hi=float(centre + b)))
        out[e] = rows

    # breakdown: smallest M at which the CI for the first post period includes zero
    first = post[0]
    breakdown = None
    for r in out[first]:
        if r["lo"] <= 0 <= r["hi"]:
            breakdown = r["M"]
            break
    return dict(bounds=out, breakdown=breakdown, max_pre_violation=float(max_pre),
                restriction=restriction, pre_periods=pre, post_periods=post)


# ===========================================================================
# placebo / randomisation inference
# ===========================================================================

def permutation_test(P: Panel, estimator, n_perm=200, seed=0):
    """
    Randomisation inference: reshuffle adoption dates across units and recompute.
    Gives a p-value that does not lean on asymptotics or on a cluster count.
    """
    rng = np.random.default_rng(seed)
    obs = estimator(P)
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(P.N)
        gp = P.g[perm]
        Dp = (np.arange(P.T)[None, :] >= gp[:, None]).astype(float)
        Pp = Panel(Y=P.Y, D=Dp, g=gp, tau=P.tau, Y0=P.Y0, X=P.X, elig=P.elig, design=P.design,
                   meta=P.meta)
        v = estimator(Pp)
        if np.isfinite(v):
            null.append(v)
    null = np.array(null)
    p = float((np.abs(null) >= abs(obs)).mean()) if null.size else np.nan
    return dict(observed=float(obs), p_value=p, null=null)


def pretrend_power(se_pre, slope, n_sim=20000, alpha=0.05, horizon=1, seed=0):
    """
    Roth (2022): how much power does the usual pre-trend test actually have, and how
    biased is the estimate CONDITIONAL on having passed it?

    se_pre  standard errors of the pre-period event-study coefficients, ordered from
            the furthest lead to the period just before the base.
    slope   per-period slope of a hypothesised linear violation.
    """
    rng = np.random.default_rng(seed)
    k = len(se_pre)
    se_pre = np.asarray(se_pre, float)
    # a linear violation implies pre coefficients -slope*1, -slope*2, ... going back
    means = -slope * np.arange(k, 0, -1)
    draws = rng.normal(means, se_pre, size=(n_sim, k))
    t = np.abs(draws / se_pre)
    crit = 1.959963984540054
    rejected = (t > crit).any(1)
    bias = slope * horizon
    passed = ~rejected
    return dict(power=float(rejected.mean()),
                bias_if_undetected=float(bias),
                share_passing=float(passed.mean()),
                expected_bias_given_pass=float(bias) if passed.any() else np.nan)
