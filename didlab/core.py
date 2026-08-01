"""
didlab.core — panel container, simulation, and the linear algebra everything else uses.

Design rules that make verification possible
--------------------------------------------
1. Panels are BALANCED. The two-way within transformation
   x~_it = x_it - xbar_i. - xbar_.t + xbar_.. is then EXACT, so every fixed-effects
   estimator reduces to a small OLS on demeaned data: no alternating projections,
   no convergence tolerance, nothing to get subtly wrong.
2. The DGP writes the true effect tau_it onto every cell, so the estimand is known
   exactly rather than approximated.
3. With noise_sd = 0, a correctly specified estimator must return the true estimand
   to machine precision. That is the sharpest test available, and it is what most of
   the test suite does.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

NEVER = np.inf


# ===========================================================================
# linear algebra
# ===========================================================================

def twoway_demean(X: np.ndarray) -> np.ndarray:
    """Exact two-way within transformation (valid because panels are balanced)."""
    return X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()


def ols_pivoted(X: np.ndarray, y: np.ndarray):
    """
    OLS that survives collinear columns. Pivoted Gram-Schmidt drops dependent
    columns and reports NaN in their slots, rather than silently returning a
    minimum-norm solution that looks like an estimate but is not identified.
    """
    n, k = X.shape
    keep, Q = [], np.zeros((n, 0))
    for j in range(k):
        v = X[:, j].astype(float).copy()
        if Q.shape[1]:
            v -= Q @ (Q.T @ v)
        nv = np.linalg.norm(v)
        if nv > 1e-9 * max(1.0, np.linalg.norm(X[:, j])):
            Q = np.hstack([Q, (v / nv)[:, None]])
            keep.append(j)
    beta = np.full(k, np.nan)
    if keep:
        beta[keep] = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
    return beta, keep


def cluster_se(X, y, beta, clusters, keep=None):
    """CR1 cluster-robust standard errors."""
    if keep is not None:
        X, beta = X[:, keep], beta[keep]
    u = y - X @ beta
    bread = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    uc = np.unique(clusters)
    for c in uc:
        m = clusters == c
        s = X[m].T @ u[m]
        meat += np.outer(s, s)
    G, n, k = len(uc), X.shape[0], X.shape[1]
    adj = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = bread @ meat @ bread * adj
    return np.sqrt(np.maximum(np.diag(V), 0))


def logit_irls(X, d, max_iter=100, tol=1e-11):
    """Logistic regression by iteratively reweighted least squares."""
    b = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = np.maximum(p * (1 - p), 1e-10)
        z = eta + (d - p) / W
        WX = X * W[:, None]
        step = np.linalg.lstsq(X.T @ WX, X.T @ (W * z), rcond=None)[0]
        if np.max(np.abs(step - b)) < tol:
            b = step
            break
        b = step
    return b, 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


# ===========================================================================
# panel container
# ===========================================================================

@dataclass
class Panel:
    Y: np.ndarray                     # (N,T) observed outcome
    D: np.ndarray                     # (N,T) treatment: 0/1, or dose
    g: np.ndarray                     # (N,)  first treated period; inf = never
    tau: np.ndarray                   # (N,T) true effect actually applied
    Y0: np.ndarray                    # (N,T) untreated potential outcome
    X: np.ndarray | None = None       # (N,k) unit covariates
    elig: np.ndarray | None = None    # (N,)  eligibility indicator, for DDD
    design: str = "staggered"
    meta: dict = field(default_factory=dict)

    @property
    def N(self): return self.Y.shape[0]

    @property
    def T(self): return self.Y.shape[1]

    @property
    def cohorts(self):
        return sorted({float(x) for x in self.g if np.isfinite(x)})

    @property
    def treated_cells(self): return self.D > 0

    def has_never_treated(self) -> bool:
        return bool((~np.isfinite(self.g)).any())

    # ---- true estimands -------------------------------------------------
    def true_att(self) -> float:
        m = self.treated_cells
        return float(self.tau[m].mean()) if m.any() else np.nan

    def true_att_gt(self) -> dict:
        out = {}
        for gv in self.cohorts:
            rows = self.g == gv
            for t in range(int(gv), self.T):
                out[(int(gv), t)] = float(self.tau[rows, t].mean())
        return out

    def true_att_e(self) -> dict:
        num, den = {}, {}
        for gv in self.cohorts:
            rows = self.g == gv
            n = int(rows.sum())
            for t in range(int(gv), self.T):
                e = t - int(gv)
                num[e] = num.get(e, 0.0) + n * float(self.tau[rows, t].mean())
                den[e] = den.get(e, 0.0) + n
        return {e: num[e] / den[e] for e in sorted(num)}

    def true_switch_effect(self) -> float:
        """Estimand of DID_M: effect among units at the periods they switch."""
        num = den = 0.0
        for t in range(1, self.T):
            prev, now = self.D[:, t - 1], self.D[:, t]
            inn, out = (prev == 0) & (now == 1), (prev == 1) & (now == 0)
            if inn.any():
                num += inn.sum() * self.tau[inn, t].mean(); den += inn.sum()
            if out.any():
                num += out.sum() * self.tau[out, t - 1].mean(); den += out.sum()
        return float(num / den) if den else np.nan


# ===========================================================================
# data generating process
# ===========================================================================

def make_panel(N=400, T=10, design="staggered", cohorts=None, effect=None,
               unit_fe_sd=1.0, time_fe_sd=0.5, noise_sd=1.0,
               cohort_trend=None, dose_fn=None, switch_p=(0.25, 0.25),
               subgroup_share=None, n_cov=0, cov_selection=0.0, cov_trend=0.0,
               seed=0):
    """
    Build a balanced panel whose true effect is known on every cell.

    design       "staggered" | "twobytwo" | "switching" | "dose" | "ddd"
    cohorts      {first_treated_period or NEVER : share of units}
    effect       callable(g, e) -> tau at event time e >= 0. Default: constant 1.0.
    cohort_trend callable(g) -> per-period differential trend. Breaks unconditional
                 parallel trends on purpose.
    n_cov        number of unit covariates X.
    cov_selection strength of X in assigning cohorts (selection into treatment).
    cov_trend    strength of X in the untreated trend. With cov_selection > 0 and
                 cov_trend > 0, UNCONDITIONAL parallel trends fails while
                 CONDITIONAL parallel trends holds — the case conditional DiD is for.
    """
    rng = np.random.default_rng(seed)
    if effect is None:
        effect = lambda g, e: 1.0
    if cohorts is None:
        cohorts = ({T // 2: 0.5, NEVER: 0.5} if design in ("twobytwo", "ddd")
                   else {int(0.3 * T): 0.3, int(0.5 * T): 0.3, NEVER: 0.4})

    X = rng.normal(0, 1, (N, n_cov)) if n_cov else None

    # ---- cohort assignment (optionally selected on X) --------------------
    keys = list(cohorts.keys())
    shares = np.array([cohorts[k] for k in keys], float)
    shares /= shares.sum()
    counts = np.floor(shares * N).astype(int)
    counts[-1] += N - counts.sum()

    if X is not None and cov_selection:
        score = X @ np.ones(n_cov) * cov_selection + rng.normal(0, 1, N)
        order = np.argsort(score)          # low score -> earliest cohort
    else:
        order = rng.permutation(N)
    g = np.empty(N)
    pos = 0
    for k, c in zip(keys, counts):
        g[order[pos:pos + c]] = float(k)
        pos += c

    # ---- treatment path --------------------------------------------------
    tt = np.arange(T)[None, :]
    if design == "switching":
        p01, p10 = switch_p
        D = np.zeros((N, T))
        D[:, 0] = (rng.random(N) < 0.3).astype(float)
        for t in range(1, T):
            on = D[:, t - 1] == 1
            flip = np.where(on, rng.random(N) < p10, rng.random(N) < p01)
            D[:, t] = np.where(flip, 1 - D[:, t - 1], D[:, t - 1])
        g = np.where(D.any(1), D.argmax(1).astype(float), NEVER)
    else:
        D = (tt >= g[:, None]).astype(float)

    dose = np.ones(N)
    if design == "dose":
        dose = dose_fn(rng, N) if dose_fn else rng.uniform(0.2, 1.0, N)
        D = D * dose[:, None]

    elig = None
    if design == "ddd" or subgroup_share is not None:
        elig = (rng.random(N) < (subgroup_share if subgroup_share is not None else 0.5)).astype(float)

    # ---- true effects ----------------------------------------------------
    tau = np.zeros((N, T))
    for i in range(N):
        gi = g[i]
        if not np.isfinite(gi):
            continue
        for t in range(T):
            if D[i, t] > 0:
                e = 0 if design == "switching" else t - int(gi)
                tau[i, t] = effect(gi, max(e, 0)) * (dose[i] if design == "dose" else 1.0)
        if elig is not None and elig[i] == 0:
            tau[i, :] = 0.0

    # ---- untreated potential outcome -------------------------------------
    alpha = rng.normal(0, unit_fe_sd, N)[:, None]
    lam = rng.normal(0, time_fe_sd, T)[None, :]
    Y0 = alpha + lam + rng.normal(0, noise_sd, (N, T))
    if X is not None and cov_trend:
        Y0 = Y0 + (X @ np.ones(n_cov) * cov_trend)[:, None] * np.arange(T)[None, :]
    if cohort_trend is not None:
        for i in range(N):
            Y0[i, :] += cohort_trend(g[i]) * np.arange(T)
    if elig is not None:
        Y0 = Y0 + 0.4 * elig[:, None] + 0.1 * elig[:, None] * np.arange(T)[None, :]

    return Panel(Y=Y0 + tau, D=D, g=g, tau=tau, Y0=Y0, X=X, elig=elig, design=design,
                 meta=dict(dose=dose, n_cov=n_cov))
