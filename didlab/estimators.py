"""
didlab.estimators — the DiD estimator zoo.

Every estimator takes a Panel and returns plain numbers. Equivalences that hold by
theory are asserted in the test suite rather than assumed here, e.g.

  * Gardner two-stage == BJS imputation, exactly and always. The stage-1 residuals
    are orthogonal to the unit and time dummies fitted on untreated cells, so they
    average to exactly zero there, and stage 2 reduces to the mean residual on
    treated cells.
  * Wooldridge ETWFE == Callaway-Sant'Anna (never-treated), in a balanced panel
    with no covariates: the saturated regression is just a different parameterisation
    of the same group-time means.
  * Sun-Abraham == Callaway-Sant'Anna (never-treated), same reason.

Those are independent code paths that must agree, which is a far stronger check
than any one of them looking plausible on its own.
"""

from __future__ import annotations

import numpy as np

from .core import Panel, twoway_demean, ols_pivoted, cluster_se, logit_irls


# ===========================================================================
# building blocks
# ===========================================================================

def did_2x2(Y, treated_rows, post_cols, control_rows=None, use_cols=None):
    """Canonical 2x2: (ybar_11 - ybar_10) - (ybar_01 - ybar_00)."""
    if control_rows is None:
        control_rows = ~treated_rows
    cols = np.ones(Y.shape[1], bool) if use_cols is None else use_cols
    post, pre = post_cols & cols, (~post_cols) & cols
    if not (post.any() and pre.any() and treated_rows.any() and control_rows.any()):
        return np.nan
    return float((Y[np.ix_(treated_rows, post)].mean() - Y[np.ix_(treated_rows, pre)].mean())
                 - (Y[np.ix_(control_rows, post)].mean() - Y[np.ix_(control_rows, pre)].mean()))


def twfe_static(P: Panel):
    """Static two-way fixed effects."""
    Dt, Yt = twoway_demean(P.D), twoway_demean(P.Y)
    den = float((Dt ** 2).sum())
    beta = float((Dt * Yt).sum() / den)
    ii = np.repeat(np.arange(P.N), P.T)
    se = cluster_se(Dt.reshape(-1, 1), Yt.reshape(-1), np.array([beta]), ii)[0]
    return dict(beta=beta, se=se, Dtilde=Dt, denom=den)


def twfe_event_study(P: Panel, ref=-1, emin=None, emax=None):
    """Dynamic TWFE with relative-time indicators, binned at the endpoints."""
    N, T = P.N, P.T
    fin = np.isfinite(P.g)
    E = np.full((N, T), np.nan)
    E[fin] = np.arange(T)[None, :] - P.g[fin][:, None]
    emin = emin if emin is not None else -(T - 1)
    emax = emax if emax is not None else (T - 1)
    Ec = np.clip(E, emin, emax)
    evs = [e for e in range(emin, emax + 1) if e != ref]
    X = np.column_stack([twoway_demean((Ec == e).astype(float)).reshape(-1) for e in evs])
    y = twoway_demean(P.Y).reshape(-1)
    beta, keep = ols_pivoted(X, y)
    se = np.full(len(evs), np.nan)
    if keep:
        s = cluster_se(X, y, beta, np.repeat(np.arange(N), T), keep=keep)
        for pos, j in enumerate(keep):
            se[j] = s[pos]
    coef = {e: beta[j] for j, e in enumerate(evs)}
    coef[ref] = 0.0
    ses = {e: se[j] for j, e in enumerate(evs)}
    ses[ref] = 0.0
    return dict(event_times=evs, coef=coef, se=ses, ref=ref)


# ===========================================================================
# heterogeneity-robust estimators
# ===========================================================================

def callaway_santanna(P: Panel, control="notyettreated"):
    """
    ATT(g,t) with a universal base period g-1:
        ATT(g,t) = [ybar_g,t - ybar_g,g-1] - [ybar_C,t - ybar_C,g-1]
    control = "nevertreated" | "notyettreated".
    """
    never = ~np.isfinite(P.g)
    out = {}
    for g in [int(x) for x in P.cohorts]:
        if g - 1 < 0:
            continue
        rows_g = P.g == g
        for t in range(P.T):
            if t == g - 1:
                continue
            rows_c = never if control == "nevertreated" else (P.g > max(t, g - 1)) & (P.g != g)
            if not rows_c.any() or not rows_g.any():
                continue
            dg = P.Y[rows_g, t].mean() - P.Y[rows_g, g - 1].mean()
            dc = P.Y[rows_c, t].mean() - P.Y[rows_c, g - 1].mean()
            out[(g, t)] = float(dg - dc)
    return out


def cs_aggregate(P: Panel, attgt: dict):
    """Cohort-size weighted aggregation of ATT(g,t)."""
    sizes = {int(g): float((P.g == g).sum()) for g in P.cohorts}
    num = den = 0.0
    dn, dd, gn, gd, pre = {}, {}, {}, {}, {}
    for (g, t), v in attgt.items():
        w = sizes[g]
        e = t - g
        if t >= g:
            num += w * v; den += w
            dn[e] = dn.get(e, 0.0) + w * v; dd[e] = dd.get(e, 0.0) + w
            gn[g] = gn.get(g, 0.0) + w * v; gd[g] = gd.get(g, 0.0) + w
        elif t < g - 1:
            pre[(g, t)] = v
            dn[e] = dn.get(e, 0.0) + w * v; dd[e] = dd.get(e, 0.0) + w
    return dict(overall=float(num / den) if den else np.nan,
                dynamic={e: dn[e] / dd[e] for e in sorted(dn)},
                by_cohort={g: gn[g] / gd[g] for g in sorted(gn)},
                pretrend=pre)


def sun_abraham(P: Panel, ref=-1):
    """Interaction-weighted estimator: saturated cohort x relative-time regression."""
    N, T = P.N, P.T
    fin = np.isfinite(P.g)
    E = np.full((N, T), np.nan)
    E[fin] = np.arange(T)[None, :] - P.g[fin][:, None]
    terms, labels = [], []
    for g in [int(x) for x in P.cohorts]:
        rows = (P.g == g)[:, None]
        for e in range(-(T - 1), T):
            if e == ref:
                continue
            M = (rows & (E == e)).astype(float)
            if M.sum() == 0:
                continue
            terms.append(twoway_demean(M).reshape(-1))
            labels.append((g, e))
    if not terms:
        return dict(catt={}, iw={}, overall=np.nan)
    beta, _ = ols_pivoted(np.column_stack(terms), twoway_demean(P.Y).reshape(-1))
    catt = {lab: beta[j] for j, lab in enumerate(labels)}
    sizes = {int(g): float((P.g == g).sum()) for g in P.cohorts}
    n, d, on, od = {}, {}, 0.0, 0.0
    for (g, e), v in catt.items():
        if not np.isfinite(v) or e < 0 or g + e >= T:
            continue
        n[e] = n.get(e, 0.0) + sizes[g] * v; d[e] = d.get(e, 0.0) + sizes[g]
        on += sizes[g] * v; od += sizes[g]
    return dict(catt=catt, iw={e: n[e] / d[e] for e in sorted(n)},
                overall=float(on / od) if od else np.nan)


def bjs_imputation(P: Panel):
    """
    Borusyak-Jaravel-Spiess: fit unit and time effects on UNTREATED cells only,
    impute Y(0) for treated cells, average the residual.
    """
    a, l = _fe_on_untreated(P)
    tauhat = P.Y - (a[:, None] + l[None, :])
    m = P.treated_cells
    dn, dd = {}, {}
    for i in np.where(np.isfinite(P.g))[0]:
        for t in range(int(P.g[i]), P.T):
            e = t - int(P.g[i])
            dn[e] = dn.get(e, 0.0) + tauhat[i, t]; dd[e] = dd.get(e, 0.0) + 1
    return dict(overall=float(tauhat[m].mean()),
                dynamic={e: dn[e] / dd[e] for e in sorted(dn)}, tauhat=tauhat)


def _fe_on_untreated(P: Panel, iters=5000, tol=1e-14):
    """Alternating projections for unit and time effects on untreated cells only."""
    U = P.D <= 0
    a, l = np.zeros(P.N), np.zeros(P.T)
    for _ in range(iters):
        delta = 0.0
        for i in range(P.N):
            if U[i].any():
                na = (P.Y[i, U[i]] - l[U[i]]).mean()
                delta = max(delta, abs(na - a[i])); a[i] = na
        acc = []
        for t in range(P.T):
            if U[:, t].any():
                nl = (P.Y[U[:, t], t] - a[U[:, t]]).mean()
                delta = max(delta, abs(nl - l[t])); l[t] = nl; acc.append(nl)
        if acc:
            l -= np.mean(acc)
        if delta < tol:
            break
    return a, l


def gardner_two_stage(P: Panel):
    """
    Gardner (2022): stage 1 fits unit and time effects on untreated cells, stage 2
    regresses the residualised outcome on treatment. Because the stage-1 residuals
    average to exactly zero on untreated cells, this equals BJS imputation exactly.
    """
    a, l = _fe_on_untreated(P)
    resid = (P.Y - (a[:, None] + l[None, :])).reshape(-1)
    d = (P.D > 0).astype(float).reshape(-1)
    X = np.column_stack([np.ones_like(d), d])
    beta, keep = ols_pivoted(X, resid)
    return dict(overall=float(beta[1]))


def wooldridge_etwfe(P: Panel):
    """
    Wooldridge ETWFE: saturated cohort x period interactions for post-treatment
    cells, on top of unit and time effects. A reparameterisation of the same
    group-time means Callaway-Sant'Anna uses.
    """
    N, T = P.N, P.T
    terms, labels = [], []
    for g in [int(x) for x in P.cohorts]:
        rows = (P.g == g)[:, None]
        for t in range(g, T):
            M = (rows & (np.arange(T)[None, :] == t)).astype(float)
            if M.sum() == 0:
                continue
            terms.append(twoway_demean(M).reshape(-1)); labels.append((g, t))
    if not terms:
        return dict(attgt={}, overall=np.nan)
    beta, _ = ols_pivoted(np.column_stack(terms), twoway_demean(P.Y).reshape(-1))
    attgt = {lab: beta[j] for j, lab in enumerate(labels)}
    sizes = {int(g): float((P.g == g).sum()) for g in P.cohorts}
    num = den = 0.0
    for (g, t), v in attgt.items():
        if np.isfinite(v):
            num += sizes[g] * v; den += sizes[g]
    return dict(attgt=attgt, overall=float(num / den) if den else np.nan)


def stacked_did(P: Panel, window=None):
    """
    Wing/Cunningham-style stacked DiD: one clean sub-experiment per cohort, each
    using only never-treated controls inside an event window, stacked with
    sub-experiment fixed effects.
    """
    if not P.has_never_treated():
        return dict(overall=np.nan, note="stacked DiD needs never-treated controls")
    never = ~np.isfinite(P.g)
    num = den = 0.0
    for g in [int(x) for x in P.cohorts]:
        lo = 0 if window is None else max(0, g - window)
        hi = P.T - 1 if window is None else min(P.T - 1, g + window)
        if lo >= g or hi < g:
            continue
        cols = np.zeros(P.T, bool); cols[lo:hi + 1] = True
        rows_g = P.g == g
        b = did_2x2(P.Y, rows_g, np.arange(P.T) >= g, control_rows=never, use_cols=cols)
        if np.isfinite(b):
            w = rows_g.sum() * (hi - g + 1)
            num += w * b; den += w
    return dict(overall=float(num / den) if den else np.nan)


def did_m(P: Panel):
    """de Chaisemartin-D'Haultfoeuille DID_M, for treatment that switches off again."""
    num = den = 0.0
    for t in range(1, P.T):
        prev, now = P.D[:, t - 1], P.D[:, t]
        dY = P.Y[:, t] - P.Y[:, t - 1]
        inn, st0 = (prev == 0) & (now == 1), (prev == 0) & (now == 0)
        out, st1 = (prev == 1) & (now == 0), (prev == 1) & (now == 1)
        if inn.any() and st0.any():
            num += inn.sum() * (dY[inn].mean() - dY[st0].mean()); den += inn.sum()
        if out.any() and st1.any():
            num += out.sum() * (dY[st1].mean() - dY[out].mean()); den += out.sum()
    return dict(did_m=float(num / den) if den else np.nan)


def ddd_2x2(P: Panel):
    """Triple difference: DiD among the eligible minus DiD among the ineligible."""
    assert P.elig is not None, "DDD needs an eligibility subgroup"
    g0 = P.cohorts[0]
    post = np.arange(P.T) >= g0
    treated = np.isfinite(P.g)
    e1, e0 = P.elig == 1, P.elig == 0
    d1 = did_2x2(P.Y[e1], treated[e1], post)
    d0 = did_2x2(P.Y[e0], treated[e0], post)
    return dict(ddd=d1 - d0, did_eligible=d1, did_ineligible=d0)


def ddd_staggered(P: Panel, control="notyettreated"):
    """
    Staggered triple difference: run Callaway-Sant'Anna separately on the eligible
    and ineligible subgroups and difference the aggregates.
    """
    assert P.elig is not None, "DDD needs an eligibility subgroup"
    outs = {}
    for name, mask in (("eligible", P.elig == 1), ("ineligible", P.elig == 0)):
        sub = Panel(Y=P.Y[mask], D=P.D[mask], g=P.g[mask], tau=P.tau[mask], Y0=P.Y0[mask],
                    X=None if P.X is None else P.X[mask], design=P.design)
        outs[name] = cs_aggregate(sub, callaway_santanna(sub, control=control))["overall"]
    return dict(ddd=outs["eligible"] - outs["ineligible"], **outs)


def changes_in_changes(P: Panel, n_q=999):
    """
    Athey-Imbens changes-in-changes for the 2x2 case. Maps each treated pre-period
    outcome through the control group's own pre->post quantile transformation,
    which reduces to DiD when effects are additive and constant.
    """
    g0 = P.cohorts[0]
    tr, ct = np.isfinite(P.g), ~np.isfinite(P.g)
    pre, post = np.arange(P.T) < g0, np.arange(P.T) >= g0
    y_tr_pre = P.Y[np.ix_(tr, pre)].ravel()
    y_tr_post = P.Y[np.ix_(tr, post)].ravel()
    y_ct_pre = P.Y[np.ix_(ct, pre)].ravel()
    y_ct_post = P.Y[np.ix_(ct, post)].ravel()
    if min(map(len, (y_tr_pre, y_tr_post, y_ct_pre, y_ct_post))) == 0:
        return dict(att=np.nan)
    q = np.linspace(0, 100, n_q)
    # k(y) = F^{-1}_{ctrl,post}( F_{ctrl,pre}(y) )
    ranks = np.searchsorted(np.sort(y_ct_pre), y_tr_pre, side="right") / len(y_ct_pre)
    ranks = np.clip(ranks, 1e-9, 1 - 1e-9)
    mapped = np.percentile(y_ct_post, ranks * 100)
    return dict(att=float(y_tr_post.mean() - mapped.mean()),
                counterfactual_mean=float(mapped.mean()))


def dose_response(P: Panel, n_bins=5):
    """
    Continuous treatment: ATT(d) by dose bin against never-treated, plus the average
    causal response (ACR), the slope of ATT(d) in d.
    """
    dose = P.meta.get("dose")
    if dose is None or not P.has_never_treated():
        return dict(att_by_dose={}, acr=np.nan)
    g0 = int(P.cohorts[0])
    never = ~np.isfinite(P.g)
    base = P.Y[:, :g0].mean(1)
    postm = P.Y[:, g0:].mean(1)
    dY = postm - base
    ctrl = dY[never].mean()
    treated = np.isfinite(P.g)
    d_tr = dose[treated]
    edges = np.quantile(d_tr, np.linspace(0, 1, n_bins + 1))
    out, xs, ys = {}, [], []
    for b in range(n_bins):
        m = treated & (dose >= edges[b]) & (dose <= edges[b + 1])
        if m.sum() < 2:
            continue
        att = float(dY[m].mean() - ctrl)
        dm = float(dose[m].mean())
        out[round(dm, 3)] = att; xs.append(dm); ys.append(att)
    acr = np.nan
    if len(xs) >= 2:
        A = np.column_stack([np.ones(len(xs)), xs])
        acr = float(np.linalg.lstsq(A, np.array(ys), rcond=None)[0][1])
    return dict(att_by_dose=out, acr=acr)


# ===========================================================================
# conditional DiD — covariate adjustment
# ===========================================================================

def _drdid_2period(dY, d, X, method="dr"):
    """
    Sant'Anna-Zhao doubly robust DiD on a two-period difference.
    method: "reg" (outcome regression) | "ipw" (Abadie) | "dr".
    """
    Xd = np.column_stack([np.ones(len(d)), X]) if X is not None and X.size else np.ones((len(d), 1))
    m = np.zeros(len(d))
    if method in ("reg", "dr"):
        c = d == 0
        if c.sum() > Xd.shape[1]:
            coef = np.linalg.lstsq(Xd[c], dY[c], rcond=None)[0]
            m = Xd @ coef
    if method == "reg":
        return float(dY[d == 1].mean() - m[d == 1].mean())
    _, p = logit_irls(Xd, d)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    w1 = d / d.mean()
    w0 = (1 - d) * p / (1 - p)
    if w0.mean() <= 0:
        return np.nan
    w0 = w0 / w0.mean()
    if method == "ipw":
        return float((w1 * dY).mean() - (w0 * dY).mean())
    r = dY - m
    return float((w1 * r).mean() - (w0 * r).mean())


def callaway_santanna_conditional(P: Panel, method="dr", control="nevertreated", X=None):
    """
    Callaway-Sant'Anna ATT(g,t) with covariate adjustment. Use when treatment timing
    is selected on covariates that also shift the untreated trend, so that parallel
    trends holds only CONDITIONAL on X.
    """
    Xu = P.X if X is None else X
    never = ~np.isfinite(P.g)
    out = {}
    for g in [int(x) for x in P.cohorts]:
        if g - 1 < 0:
            continue
        rows_g = P.g == g
        for t in range(P.T):
            if t == g - 1:
                continue
            rows_c = never if control == "nevertreated" else (P.g > max(t, g - 1)) & (P.g != g)
            use = rows_g | rows_c
            if not rows_c.any() or not rows_g.any():
                continue
            dY = P.Y[use, t] - P.Y[use, g - 1]
            d = rows_g[use].astype(float)
            out[(g, t)] = _drdid_2period(dY, d, None if Xu is None else Xu[use], method)
    return out
