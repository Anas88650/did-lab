"""
Export panels and Python estimator results so the JS engine can be checked on
IDENTICAL data. Run from the repo root:

    python tools/export_panels.py        ->  tests/panels.json
    node tests/test_js_port.js
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import didlab as dl
from didlab import NEVER

SENT = 1e9   # JSON has no Infinity
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "panels.json")


def clean(o):
    """
    JSON has no NaN or Infinity, and Python's json.dump emits them bare, which JS
    refuses to parse. Non-finite results are real answers here — "stacked DiD is
    undefined without never-treated controls" — so they become null and the JS side
    checks that it also returns a non-finite value.
    """
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (int, np.integer)):
        return int(o)
    return o


def pack(name, P, es_window=(-4, 4)):
    exp = {}
    exp["twfe"] = dl.twfe_static(P)["beta"]
    w = dl.dcdh_weights(P)
    exp.update(dcdh_sum=w["sum_w"], dcdh_implied=w["implied_beta"], dcdh_nneg=w["n_negative"])
    exp["true_att"] = P.true_att()

    if P.design in ("staggered", "twobytwo", "ddd"):
        b = dl.bacon_decomposition(P)
        exp.update(bacon_implied=b["implied_beta"], bacon_sumw=b["sum_weights"],
                   bacon_badw=b["weight_on_contaminated"])
        ctrl = "nevertreated" if P.has_never_treated() else "notyettreated"
        agg = dl.cs_aggregate(P, dl.callaway_santanna(P, control=ctrl))
        exp["cs_overall"] = agg["overall"]
        exp["cs_dyn"] = {str(k): v for k, v in agg["dynamic"].items() if k >= 0}
        exp["sa_overall"] = dl.sun_abraham(P)["overall"]
        exp["bjs_overall"] = dl.bjs_imputation(P)["overall"]
        exp["gardner"] = dl.gardner_two_stage(P)["overall"]
        exp["etwfe"] = dl.wooldridge_etwfe(P)["overall"]
        exp["stacked"] = dl.stacked_did(P)["overall"]

        es = dl.twfe_event_study(P, emin=es_window[0], emax=es_window[1])
        exp["es_coef"] = {str(k): v for k, v in es["coef"].items() if np.isfinite(v)}
        exp["es_se"] = {str(k): v for k, v in es["se"].items() if np.isfinite(v)}
        h = dl.honest_did(es["coef"], es["se"], restriction="RM",
                          M_grid=np.round(np.arange(0, 3.0001, 0.05), 4))
        exp["honest_maxpre"] = h["max_pre_violation"]
        exp["honest_breakdown"] = h["breakdown"] if h["breakdown"] is not None else -1.0
        first = h["post_periods"][0]
        exp["honest_lo_at_1"] = [r for r in h["bounds"][first] if abs(r["M"] - 1.0) < 1e-9][0]["lo"]

    if P.design == "switching":
        exp["did_m"] = dl.did_m(P)["did_m"]
        exp["true_switch"] = P.true_switch_effect()
    if P.design == "ddd":
        exp["ddd"] = dl.ddd_2x2(P)["ddd"]
    if P.design == "twobytwo":
        exp["cic"] = dl.changes_in_changes(P)["att"]
    if P.X is not None:
        for meth in ("reg", "ipw", "dr"):
            exp[f"cond_{meth}"] = dl.cs_aggregate(
                P, dl.callaway_santanna_conditional(P, method=meth))["overall"]

    return dict(name=name, N=P.N, T=P.T, design=P.design,
                Y=P.Y.tolist(), D=P.D.tolist(), tau=P.tau.tolist(),
                g=[SENT if not np.isfinite(x) else float(x) for x in P.g],
                X=None if P.X is None else P.X.tolist(),
                elig=None if P.elig is None else P.elig.tolist(),
                es_window=list(es_window), expected=clean(exp))


EFF = lambda g, e: 1.0 + 0.6 * e + 0.3 * (g == 3)

cases = [
    pack("staggered_heterogeneous", dl.make_panel(
        N=180, T=10, cohorts={3: .3, 5: .3, 7: .2, NEVER: .2}, effect=EFF, noise_sd=1.0, seed=7)),
    pack("staggered_noiseless", dl.make_panel(
        N=180, T=10, cohorts={3: .3, 5: .3, 7: .2, NEVER: .2}, effect=EFF, noise_sd=0.0, seed=11)),
    pack("no_never_treated", dl.make_panel(
        N=150, T=12, cohorts={3: .35, 6: .35, 9: .3},
        effect=lambda g, e: 1.0 + 0.8 * e, noise_sd=0.0, seed=17)),
    pack("twobytwo", dl.make_panel(
        N=160, T=8, design="twobytwo", cohorts={4: .5, NEVER: .5},
        effect=lambda g, e: 2.0, noise_sd=1.0, seed=3), es_window=(-3, 3)),
    pack("switching", dl.make_panel(
        N=200, T=10, design="switching", effect=lambda g, e: 1.4, noise_sd=0.0, seed=9)),
    pack("ddd", dl.make_panel(
        N=240, T=8, design="ddd", cohorts={4: .5, NEVER: .5}, effect=lambda g, e: 2.3,
        noise_sd=0.0, subgroup_share=.5, seed=13), es_window=(-3, 3)),
    pack("covariates_selected", dl.make_panel(
        N=300, T=8, cohorts={3: .3, 5: .3, NEVER: .4}, effect=lambda g, e: 2.0,
        noise_sd=0.0, n_cov=2, cov_selection=2.0, cov_trend=0.5, seed=23), es_window=(-2, 2)),
    pack("continuous_dose", dl.make_panel(
        N=300, T=8, design="dose", cohorts={4: .6, NEVER: .4}, effect=lambda g, e: 3.0,
        noise_sd=0.0, seed=19)),
    pack("pretrend_violated", dl.make_panel(
        N=200, T=10, cohorts={5: .6, NEVER: .4}, effect=lambda g, e: 0.5, noise_sd=1.0,
        cohort_trend=lambda g: 0.15 if np.isfinite(g) else 0.0, seed=47)),
]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(cases, open(OUT, "w"))
print(f"wrote {len(cases)} panels -> tests/panels.json")
for c in cases:
    e = c["expected"]
    extra = ""
    if "cs_overall" in e:
        extra = f"  cs={e['cs_overall']:.5f} bjs={e['bjs_overall']:.5f} etwfe={e['etwfe']:.5f}"
    if "cond_dr" in e:
        extra += f"  dr={e['cond_dr']:.5f}"
    print(f"  {c['name']:<24} twfe={e['twfe']:9.5f}{extra}")
