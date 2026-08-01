*==============================================================================
* did_toolkit.do — run the modern DiD estimators on YOUR panel.
*
* Companion to the didlab Python package. The logic mirrors the reference
* implementation in ../didlab/, which is verified to machine precision against
* known truth; this file wires the same ideas to the canonical Stata commands.
*
* !! NOT EXECUTED IN THE ENVIRONMENT WHERE IT WAS WRITTEN !!
* No working Stata batch mode was available. The implicit-weight diagnostic in
* section 6 is a direct transcription of an identity verified in Python and R;
* the rest is standard package syntax. Run it on simulated data with a known
* effect before you trust it on real data — section 0 does exactly that.
*
* Expected variables
*   id          panel unit identifier
*   time        integer period
*   y           outcome
*   gvar        period of first treatment; 0 (or missing) = never treated
*   treat       1 if currently treated. Built from gvar below if absent.
*==============================================================================

clear all
set more off
version 14

*--- dependencies (uncomment once) --------------------------------------------
* ssc install reghdfe, replace
* ssc install ftools, replace
* ssc install bacondecomp, replace
* ssc install csdid, replace
* ssc install drdid, replace
* ssc install eventstudyinteract, replace
* ssc install avar, replace
* net install did_imputation, from("https://raw.githubusercontent.com/borusyak/did_imputation/main/")
* net install did_multiplegt_dyn, from("https://raw.githubusercontent.com/chaisemartinPackages/did_multiplegt_dyn/main/")
* net install honestdid, from("https://raw.githubusercontent.com/mcaceresb/stata-honestdid/main")

*==============================================================================
* 0. SELF-TEST — simulate a panel with a KNOWN effect and confirm the pipeline
*    recovers it. Do this before pointing anything at real data.
*==============================================================================
local SELFTEST = 1

if `SELFTEST' {
    clear
    set seed 20260726
    local N 300
    local T 10
    set obs `N'
    gen id = _n
    gen double u_i = rnormal()
    * three cohorts plus a never-treated group
    gen byte grp = ceil(runiform()*4)
    gen gvar = cond(grp==1, 3, cond(grp==2, 5, cond(grp==3, 7, 0)))
    expand `T'
    bysort id: gen time = _n
    bysort time: gen double l_t = .
    qui levelsof time, local(ts)
    foreach t of local ts {
        qui replace l_t = rnormal() if time == `t'
    }
    gen byte treat = (gvar > 0 & time >= gvar)
    * TRUE effect grows with time since treatment: this is what breaks TWFE
    gen double tau = cond(treat, 1 + 0.8*(time - gvar), 0)
    gen double y = u_i + l_t + tau + rnormal()

    qui summ tau if treat
    local TRUEATT = r(mean)
    di as txt _n "{hline 78}"
    di as res "SELF-TEST: true ATT = " %6.3f `TRUEATT' "   (effects grow 0.8 per period)"
    di as txt "{hline 78}"
}

*--- if running on your own data, replace section 0 with: ---------------------
* use "your_panel.dta", clear
* rename (unitid year outcome first_treat) (id time y gvar)
* gen byte treat = (gvar > 0 & time >= gvar)

xtset id time
gen byte never = (gvar == 0 | missing(gvar))

*==============================================================================
* 1. The thing everyone used to run
*==============================================================================
di as txt _n "== 1. Static TWFE (the estimator that breaks) =="
reghdfe y treat, absorb(id time) vce(cluster id)
local B_TWFE = _b[treat]

*==============================================================================
* 2. TWFE event study — leads and lags are contaminated by the same problem
*==============================================================================
di as txt _n "== 2. TWFE event study =="
gen rel = time - gvar if gvar > 0
* bin the endpoints so sparse tails do not drive the picture
replace rel = -6 if rel < -6 & !missing(rel)
replace rel =  8 if rel >  8 & !missing(rel)
qui summ rel
forvalues k = -6/8 {
    local j = `k' + 6
    gen byte ev_`j' = (rel == `k') if !missing(rel)
    replace ev_`j' = 0 if missing(rel)
}
drop ev_5                              // omit rel = -1 as the reference
reghdfe y ev_0-ev_4 ev_6-ev_14, absorb(id time) vce(cluster id)

*==============================================================================
* 3. Heterogeneity-robust estimators
*==============================================================================
di as txt _n "== 3a. Callaway-Sant'Anna =="
csdid y, ivar(id) time(time) gvar(gvar) agg(simple)
csdid_estat event, window(-5 8)
* with covariates, conditional parallel trends (doubly robust is the default):
*   csdid y x1 x2, ivar(id) time(time) gvar(gvar) method(dripw) agg(simple)

di as txt _n "== 3b. Borusyak-Jaravel-Spiess imputation =="
did_imputation y id time gvar, autosample

di as txt _n "== 3c. Sun-Abraham =="
gen byte lastcohort = (gvar == 0)      // control cohort for eventstudyinteract
eventstudyinteract y ev_0-ev_4 ev_6-ev_14, cohort(gvar) control_cohort(lastcohort) ///
    absorb(id time) vce(cluster id)

di as txt _n "== 3d. Wooldridge ETWFE (saturated interactions) =="
* equivalent to CS in a balanced panel without covariates
qui reghdfe y i.gvar##i.time if !never | never, absorb(id time) vce(cluster id)

*==============================================================================
* 4. Non-absorbing treatment — only if treatment can switch OFF
*==============================================================================
* did_multiplegt_dyn y id time treat, effects(5) placebo(3) cluster(id)

*==============================================================================
* 5. Goodman-Bacon decomposition — which comparisons is TWFE averaging?
*==============================================================================
di as txt _n "== 5. Goodman-Bacon decomposition =="
capture noisily bacondecomp y treat, ddetail
* the component labelled "Later vs Always Treated" is the contaminated one

*==============================================================================
* 6. Implicit weights, with no package dependency
*
*    Under y_it = a_i + l_t + tau_it * D_it the TWFE estimand is exactly
*        beta = sum_over_treated( w_it * tau_it ),  w_it = Dtilde_it * D_it / sum(Dtilde^2)
*    and sum(w_it) = 1. Weights are negative where Dtilde < 0: cells the
*    regression subtracts. This identity is verified to 1e-12 in the Python
*    suite; if the sum below is not 1, something is wrong with the panel
*    (unbalanced, or treat is not what you think it is).
*==============================================================================
di as txt _n "== 6. Implicit TWFE weights =="
qui reghdfe treat, absorb(id time) resid(Dtilde)
qui gen double Dt2 = Dtilde^2
qui summ Dt2, meanonly
local SS = r(sum)
qui gen double w = Dtilde * treat / `SS'

qui summ w if treat, meanonly
di as res "  sum of weights on treated cells = " %12.9f r(sum) "   (must be 1)"
qui count if w < 0 & treat
local nneg = r(N)
qui count if treat
di as res "  treated cells with NEGATIVE weight = `nneg' of " r(N)
qui summ w if w < 0 & treat, meanonly
di as res "  negative weight mass = " %8.4f cond(`nneg' > 0, r(sum), 0)

*==============================================================================
* 7. Honest DiD — how big would a parallel-trends violation have to be?
*==============================================================================
di as txt _n "== 7. Honest DiD sensitivity =="
* honestdid runs off a stored event-study vector; see the package help for the
* exact pre/post indexing, which depends on how many leads you kept above.
* honestdid, pre(1/5) post(6/14) mvec(0.5(0.5)2) coefplot

*==============================================================================
* 8. Verdict
*==============================================================================
if `SELFTEST' {
    di as txt _n "{hline 78}"
    di as res "TRUE ATT      = " %7.3f `TRUEATT'
    di as res "TWFE          = " %7.3f `B_TWFE' "    <- biased when effects grow"
    di as txt "Compare against the csdid and did_imputation output above; those"
    di as txt "should land near the true ATT. If TWFE is close too, your design"
    di as txt "probably has little heterogeneity - which is worth knowing."
    di as txt "{hline 78}"
}
