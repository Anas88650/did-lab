"""
Test suite for didlab.

Four kinds of test, in increasing order of what they prove:

  A. ALGEBRAIC IDENTITIES   must hold in any dataset, noise included.
  B. NOISELESS RECOVERY     with sigma_e = 0, a correct estimator must return the
                            true estimand to machine precision.
  C. CROSS-IMPLEMENTATION   estimators that theory says coincide, computed by
                            independent code paths, must agree.
  D. PATHOLOGY & TOOLING    the substantive claims, plus sensitivity and inference.

Run:  python -m pytest tests/ -q     or     python tests/test_didlab.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import didlab as dl
from didlab import NEVER
from didlab.estimators import _drdid_2period

LOG, NPASS, NFAIL = [], 0, 0


def ck(label, got, want, tol, unit=""):
    global NPASS, NFAIL
    ok = np.isfinite(got) and abs(got - want) <= tol
    NPASS, NFAIL = NPASS + ok, NFAIL + (not ok)
    LOG.append(f"{'PASS' if ok else 'FAIL'}  {label:<54} {got: .10g}{unit}  want {want:g} +/-{tol:g}")


def ck_true(label, cond, note=""):
    global NPASS, NFAIL
    NPASS, NFAIL = NPASS + bool(cond), NFAIL + (not cond)
    LOG.append(f"{'PASS' if cond else 'FAIL'}  {label:<54} {note}")


def twfe_by_dummies(P):
    """Independent TWFE: explicit dummies, no demeaning identity."""
    N, T = P.N, P.T
    ii, tt = np.repeat(np.arange(N), T), np.tile(np.arange(T), N)
    Du, Dt = np.zeros((N * T, N - 1)), np.zeros((N * T, T - 1))
    for j in range(1, N): Du[ii == j, j - 1] = 1
    for j in range(1, T): Dt[tt == j, j - 1] = 1
    X = np.column_stack([np.ones(N * T), P.D.reshape(-1), Du, Dt])
    return float(np.linalg.lstsq(X, P.Y.reshape(-1), rcond=None)[0][1])


EFF = lambda g, e: 1.0 + 0.6 * e + 0.3 * (g == 3)
COH = {3: .3, 5: .3, 7: .2, NEVER: .2}

# ===========================================================================
LOG.append("A. ALGEBRAIC IDENTITIES  (hold with noise present)")
# ===========================================================================
P = dl.make_panel(N=300, T=10, cohorts=COH, effect=EFF, noise_sd=1.0, seed=7)
tw = dl.twfe_static(P)
ck("TWFE: demeaning == explicit dummies", tw["beta"], twfe_by_dummies(P), 1e-9)

w = dl.dcdh_weights(P)
ck("dCDH: implicit weights sum to 1", w["sum_w"], 1.0, 1e-12)

bac = dl.bacon_decomposition(P)
ck("Bacon: weights sum to 1", bac["sum_weights"], 1.0, 1e-12)
ck("Bacon: sum(w x 2x2) reproduces TWFE", bac["implied_beta"], tw["beta"], 1e-9)

P22 = dl.make_panel(N=200, T=8, design="twobytwo", cohorts={4: .5, NEVER: .5},
                    effect=lambda g, e: 2.0, noise_sd=1.0, seed=3)
ck("2x2: TWFE == difference of four means", dl.twfe_static(P22)["beta"],
   dl.did_2x2(P22.Y, np.isfinite(P22.g), np.arange(P22.T) >= 4), 1e-10)

# Gardner's stage-1 residuals average to exactly zero on untreated cells, so
# stage 2 collapses to the mean residual on treated cells: BJS, exactly, always.
ck("Gardner two-stage == BJS imputation (with noise)",
   dl.gardner_two_stage(P)["overall"], dl.bjs_imputation(P)["overall"], 1e-9)

# ===========================================================================
LOG.append("")
LOG.append("B. NOISELESS RECOVERY  (exact, or the estimator is wrong)")
# ===========================================================================
P0 = dl.make_panel(N=300, T=10, cohorts=COH, effect=EFF, noise_sd=0.0, seed=11)
truth, true_gt, true_e = P0.true_att(), P0.true_att_gt(), P0.true_att_e()

ck("dCDH: beta == sum(w x true tau)", dl.dcdh_weights(P0)["implied_beta"],
   dl.twfe_static(P0)["beta"], 1e-9)

for ctrl in ("nevertreated", "notyettreated"):
    gt = dl.callaway_santanna(P0, control=ctrl)
    ck(f"CS ({ctrl}): every ATT(g,t) exact",
       max(abs(gt[k] - true_gt[k]) for k in true_gt if k in gt), 0.0, 1e-9)
    agg = dl.cs_aggregate(P0, gt)
    ck(f"CS ({ctrl}): overall ATT exact", agg["overall"], truth, 1e-9)
    ck(f"CS ({ctrl}): pre-trends exactly zero",
       max((abs(v) for v in agg["pretrend"].values()), default=0.0), 0.0, 1e-9)

bj = dl.bjs_imputation(P0)
ck("BJS: overall ATT exact", bj["overall"], truth, 1e-8)
ck("BJS: dynamic path exact",
   max(abs(bj["dynamic"][e] - true_e[e]) for e in true_e if e in bj["dynamic"]), 0.0, 1e-8)
ck("Wooldridge ETWFE: overall ATT exact", dl.wooldridge_etwfe(P0)["overall"], truth, 1e-8)
ck("Stacked DiD: overall ATT exact", dl.stacked_did(P0)["overall"], truth, 1e-8)

Phom = dl.make_panel(N=300, T=10, cohorts=COH, effect=lambda g, e: 1.7, noise_sd=0.0, seed=5)
ck("TWFE unbiased under homogeneous static effects",
   dl.twfe_static(Phom)["beta"], Phom.true_att(), 1e-9)
whom = dl.dcdh_weights(Phom)
ck_true("  ... negative weights exist even so", whom["n_negative"] > 0,
        f"{whom['share_negative']*100:.1f}% of treated cells weighted negatively")
ck("  ... but sum(w x tau) still equals tau", whom["implied_beta"], Phom.true_att(), 1e-9)

Psw = dl.make_panel(N=400, T=10, design="switching", effect=lambda g, e: 1.4,
                    noise_sd=0.0, seed=9)
ck("DID_M recovers the switching effect", dl.did_m(Psw)["did_m"],
   Psw.true_switch_effect(), 1e-9)

Pd = dl.make_panel(N=600, T=8, design="ddd", cohorts={4: .5, NEVER: .5},
                   effect=lambda g, e: 2.3, noise_sd=0.0, subgroup_share=.5, seed=13)
ddd_target = float(Pd.tau[(Pd.D > 0) & (Pd.elig[:, None] == 1)].mean())
ck("DDD (2x2) recovers the eligible-group effect", dl.ddd_2x2(Pd)["ddd"], ddd_target, 1e-9)
ck("DDD differences away the ineligible shock", dl.ddd_2x2(Pd)["did_ineligible"], 0.0, 1e-9)

Pdd = dl.make_panel(N=800, T=10, design="ddd", cohorts={3: .3, 6: .3, NEVER: .4},
                    effect=lambda g, e: 2.0, noise_sd=0.0, subgroup_share=.5, seed=31)
ddd_t2 = float(Pdd.tau[(Pdd.D > 0) & (Pdd.elig[:, None] == 1)].mean())
ck("DDD (staggered) recovers the effect", dl.ddd_staggered(Pdd)["ddd"], ddd_t2, 1e-8)

Pcic = dl.make_panel(N=600, T=6, design="twobytwo", cohorts={3: .5, NEVER: .5},
                     effect=lambda g, e: 1.9, noise_sd=1.0, seed=41)
ck_true("Changes-in-changes ~ DiD under additive constant effects",
        abs(dl.changes_in_changes(Pcic)["att"] - 1.9) < 0.25,
        f"CiC {dl.changes_in_changes(Pcic)['att']:.3f} vs true 1.900")

Pdose = dl.make_panel(N=1500, T=8, design="dose", cohorts={4: .6, NEVER: .4},
                      effect=lambda g, e: 3.0, noise_sd=0.0, seed=19)
ck("Continuous dose: ACR recovers the per-unit response",
   dl.dose_response(Pdose)["acr"], 3.0, 0.05)
# The weight identity must survive a non-binary treatment, which is only true with
# the D factor in w = Dtilde*D/sum(Dtilde^2).
wdose = dl.dcdh_weights(Pdose)
ck("Continuous dose: weights still sum to 1", wdose["sum_w"], 1.0, 1e-12)
ck("Continuous dose: beta == sum(w x per-unit effect)",
   wdose["implied_beta"], dl.twfe_static(Pdose)["beta"], 1e-9)

# ===========================================================================
LOG.append("")
LOG.append("C. CROSS-IMPLEMENTATION AGREEMENT  (independent code paths)")
# ===========================================================================
sa = dl.sun_abraham(P0)
csn = dl.cs_aggregate(P0, dl.callaway_santanna(P0, control="nevertreated"))
ck("Sun-Abraham IW == Callaway-Sant'Anna dynamic",
   max(abs(sa["iw"][e] - csn["dynamic"][e]) for e in sa["iw"] if e in csn["dynamic"]), 0.0, 1e-8)
ck("Sun-Abraham overall == CS overall", sa["overall"], csn["overall"], 1e-8)
ck("Wooldridge ETWFE == CS overall", dl.wooldridge_etwfe(P0)["overall"], csn["overall"], 1e-8)
ck("Gardner == BJS (noiseless)", dl.gardner_two_stage(P0)["overall"], bj["overall"], 1e-9)

# ===========================================================================
LOG.append("")
LOG.append("D1. CONDITIONAL DiD  (parallel trends holds only given X)")
# ===========================================================================
Pc = dl.make_panel(N=900, T=8, cohorts={3: .3, 5: .3, NEVER: .4},
                   effect=lambda g, e: 2.0, noise_sd=0.0,
                   n_cov=2, cov_selection=2.0, cov_trend=0.5, seed=23)
tru_c = Pc.true_att()
uncond = dl.cs_aggregate(Pc, dl.callaway_santanna(Pc, control="nevertreated"))["overall"]
ck_true("Unconditional CS is biased when timing is selected on X",
        abs(uncond - tru_c) > 0.5, f"CS {uncond:.3f} vs true {tru_c:.3f}")
for meth in ("reg", "dr"):
    v = dl.cs_aggregate(Pc, dl.callaway_santanna_conditional(Pc, method=meth))["overall"]
    ck(f"Conditional CS ({meth}) recovers the true ATT", v, tru_c, 1e-8)

# Double robustness, tested in both directions on a large 2-period sample.
rng = np.random.default_rng(5)
n = 200000
X = rng.normal(0, 1, (n, 1))
TAU = 1.5
# (i) propensity score CORRECT, outcome model WRONG (true trend is exp(X))
d = (rng.random(n) < 1 / (1 + np.exp(-(0.3 + 0.8 * X[:, 0])))).astype(float)
dY = np.exp(X[:, 0]) + TAU * d + rng.normal(0, 0.1, n)
ck_true("DR: consistent when only the propensity score is right",
        abs(_drdid_2period(dY, d, X, "dr") - TAU) < 0.05,
        f"dr {_drdid_2period(dY, d, X, 'dr'):.4f} vs reg {_drdid_2period(dY, d, X, 'reg'):.4f} (biased)")
# (ii) outcome model CORRECT, propensity score WRONG (assignment driven by X^2)
d2 = (rng.random(n) < 1 / (1 + np.exp(-(0.3 + 1.2 * (X[:, 0] ** 2 - 1))))).astype(float)
dY2 = 2.0 * X[:, 0] + TAU * d2 + rng.normal(0, 0.1, n)
ck_true("DR: consistent when only the outcome model is right",
        abs(_drdid_2period(dY2, d2, X, "dr") - TAU) < 0.05,
        f"dr {_drdid_2period(dY2, d2, X, 'dr'):.4f} vs ipw {_drdid_2period(dY2, d2, X, 'ipw'):.4f} (biased)")

# ===========================================================================
LOG.append("")
LOG.append("D2. HONEST DiD  (Rambachan-Roth sensitivity)")
# ===========================================================================
Pe = dl.make_panel(N=500, T=10, cohorts={5: .6, NEVER: .4}, effect=lambda g, e: 1.2,
                   noise_sd=1.0, seed=29)
es = dl.twfe_event_study(Pe, emin=-4, emax=4)
h = dl.honest_did(es["coef"], es["se"], restriction="RM")
row0 = h["bounds"][0][0]
crit = 1.959963984540054
ck("Honest DiD at M=0 reproduces the conventional CI (lower)",
   row0["lo"], es["coef"][0] - crit * es["se"][0], 1e-9)
ck("Honest DiD at M=0 reproduces the conventional CI (upper)",
   row0["hi"], es["coef"][0] + crit * es["se"][0], 1e-9)
widths = [r["hi"] - r["lo"] for r in h["bounds"][0]]
ck_true("Honest DiD: the interval only widens as M grows",
        all(widths[i] <= widths[i + 1] + 1e-12 for i in range(len(widths) - 1)),
        f"width {widths[0]:.3f} -> {widths[-1]:.3f}")
# A breakdown value only exists if a violation large enough to overturn the result
# is admissible. Build a panel with a genuine pre-trend so that it does, then check
# the CI really does straddle zero at the breakdown and not just before it.
Pv = dl.make_panel(N=400, T=10, cohorts={5: .6, NEVER: .4}, effect=lambda g, e: 0.5,
                   noise_sd=1.0, cohort_trend=lambda g: 0.15 if np.isfinite(g) else 0.0,
                   seed=47)
esv = dl.twfe_event_study(Pv, emin=-4, emax=4)
hv = dl.honest_did(esv["coef"], esv["se"], restriction="RM")
ck_true("Honest DiD: finds a breakdown when pre-trends are violated",
        hv["breakdown"] is not None, f"conclusion breaks at Mbar = {hv['breakdown']}")
if hv["breakdown"] is not None:
    rows = hv["bounds"][hv["post_periods"][0]]
    at = [r for r in rows if r["M"] == hv["breakdown"]][0]
    before = [r for r in rows if r["M"] < hv["breakdown"]]
    ck_true("  ... zero is inside the interval at the breakdown",
            at["lo"] <= 0 <= at["hi"], f"[{at['lo']:.3f}, {at['hi']:.3f}]")
    ck_true("  ... and outside it just below the breakdown",
            (not before) or not (before[-1]["lo"] <= 0 <= before[-1]["hi"]),
            f"[{before[-1]['lo']:.3f}, {before[-1]['hi']:.3f}]" if before else "M=0 is the breakdown")
ck_true("Honest DiD: the clean panel is far more robust than the trending one",
        h["breakdown"] is None or h["breakdown"] > hv["breakdown"],
        f"clean panel breaks at Mbar = {h['breakdown']}, trending panel at {hv['breakdown']}")

Pflat = dl.make_panel(N=400, T=10, cohorts={5: .6, NEVER: .4}, effect=lambda g, e: 1.2,
                      noise_sd=0.0, seed=33)
esf = dl.twfe_event_study(Pflat, emin=-4, emax=4)
hf = dl.honest_did(esf["coef"], esf["se"], restriction="RM")
ck("Exactly flat pre-trends give a zero relative-magnitude bound",
   hf["max_pre_violation"], 0.0, 1e-9)

# ===========================================================================
LOG.append("")
LOG.append("E. PATHOLOGY  (all true effects positive by construction)")
# ===========================================================================
Pbad = dl.make_panel(N=300, T=12, cohorts={3: .35, 6: .35, 9: .3},
                     effect=lambda g, e: 1.0 + 0.8 * e, noise_sd=0.0, seed=17)
b_bad, t_bad = dl.twfe_static(Pbad)["beta"], Pbad.true_att()
wb, bb = dl.dcdh_weights(Pbad), dl.bacon_decomposition(Pbad)
ck_true("every true effect is strictly positive", float(Pbad.tau[Pbad.D > 0].min()) > 0,
        f"min tau = {Pbad.tau[Pbad.D>0].min():.3f}")
ck_true("TWFE badly biased downward", b_bad < 0.6 * t_bad,
        f"TWFE {b_bad:.3f} vs true {t_bad:.3f} (bias {b_bad-t_bad:+.3f})")
ck_true("negative weights present", wb["n_negative"] > 0,
        f"{wb['n_negative']}/{wb['w_treated'].size} cells, mass {wb['mass_negative']:.3f}")
ck_true("Bacon weight on already-treated controls", bb["weight_on_contaminated"] > .2,
        f"{bb['weight_on_contaminated']*100:.1f}% of the TWFE estimate")

Pflip = dl.make_panel(N=300, T=14, cohorts={2: .5, 9: .5},
                      effect=lambda g, e: 0.3 + 1.2 * e, noise_sd=0.0, seed=23)
ck_true("TWFE takes the WRONG SIGN", dl.twfe_static(Pflip)["beta"] < 0,
        f"TWFE {dl.twfe_static(Pflip)['beta']:+.3f} vs true {Pflip.true_att():+.3f}")
gtb = dl.callaway_santanna(Pbad, control="notyettreated")
ck("CS still exact on the pathological panel",
   max(abs(gtb[k] - Pbad.true_att_gt()[k]) for k in gtb if k[1] >= k[0]), 0.0, 1e-9)

# ===========================================================================
LOG.append("")
LOG.append("F. INFERENCE")
# ===========================================================================
cov, R = 0, 300
for r in range(R):
    Pm = dl.make_panel(N=120, T=8, cohorts={3: .3, 5: .3, NEVER: .4},
                       effect=lambda g, e: 1.0, noise_sd=1.0, seed=1000 + r)
    res = dl.twfe_static(Pm)
    cov += (res["beta"] - 1.96 * res["se"] <= Pm.true_att() <= res["beta"] + 1.96 * res["se"])
ck("TWFE cluster-SE coverage ~ 95%", cov / R, 0.95, 0.045)

Pnull = dl.make_panel(N=200, T=8, cohorts={3: .3, 5: .3, NEVER: .4},
                      effect=lambda g, e: 0.0, noise_sd=1.0, seed=77)
pt_null = dl.permutation_test(Pnull, lambda q: dl.twfe_static(q)["beta"], n_perm=200)
ck_true("Randomisation inference does not reject under the sharp null",
        pt_null["p_value"] > 0.05, f"p = {pt_null['p_value']:.3f}")
Palt = dl.make_panel(N=200, T=8, cohorts={3: .3, 5: .3, NEVER: .4},
                     effect=lambda g, e: 1.5, noise_sd=1.0, seed=77)
pt_alt = dl.permutation_test(Palt, lambda q: dl.twfe_static(q)["beta"], n_perm=200)
ck_true("... and does reject when there is a real effect",
        pt_alt["p_value"] < 0.05, f"p = {pt_alt['p_value']:.3f}")

pw0 = dl.pretrend_power([0.2, 0.2, 0.2], slope=0.0)
pw1 = dl.pretrend_power([0.2, 0.2, 0.2], slope=0.3)
ck_true("Pre-trend test has more power against a bigger violation",
        pw1["power"] > pw0["power"], f"power {pw0['power']:.3f} -> {pw1['power']:.3f}")
# Roth's point: a violation can be small enough to pass the pre-test almost always
# and still be large enough to matter for the estimate.
pw2 = dl.pretrend_power([0.3, 0.3, 0.3], slope=0.12, horizon=3)
ck_true("... yet miss a violation that still moves the estimate",
        pw2["power"] < 0.5,
        f"caught {pw2['power']*100:.0f}% of the time, but biases the 3-period "
        f"effect by {pw2['bias_if_undetected']:.2f}")

LOG.append("")
LOG.append(f"RESULT: {NPASS} passed, {NFAIL} failed")
print("\n".join(LOG))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_output.txt"), "w") as f:
    f.write("\n".join(LOG))


def test_all_pass():
    assert NFAIL == 0, f"{NFAIL} checks failed"


if __name__ == "__main__":
    sys.exit(1 if NFAIL else 0)
