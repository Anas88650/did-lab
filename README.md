# The DiD Laboratory

**An interactive difference-in-differences laboratory, where every estimator is scored against a truth that is known rather than assumed.**

[![tests](https://github.com/Anas88650/did-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Anas88650/did-lab/actions/workflows/tests.yml)
[![pages](https://github.com/Anas88650/did-lab/actions/workflows/pages.yml/badge.svg)](https://anas88650.github.io/did-lab/)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> 🔬 **[Open the interactive lab →](https://anas88650.github.io/did-lab/)**
> Build a design, set the true treatment effects yourself, and watch fourteen estimator families get graded live.

Difference-in-differences is the workhorse of applied economics, and for two decades it was routinely run in a way we now know is wrong whenever treatment arrives at different times and effects differ across units. There are excellent packages implementing the fixes — `did`, `fixest`, `didimputation`, `HonestDiD`, `csdid` — and excellent papers explaining them. What is harder to find is somewhere you can *watch the failure happen*, change one thing, and see what it does.

That is what this is.

---

## Why another DiD repository

The distinguishing claim here is not coverage. It is **verification**. Every estimator in this repository is checked three ways, and the checks run in CI:

| Kind of check | What it proves | Example |
|---|---|---|
| **Algebraic identity** | Must hold in *any* dataset, noise included. Failure means the implementation is simply wrong. | The Goodman-Bacon components reproduce the TWFE coefficient to `1e-9`; the implicit weights sum to `1` to `1e-12`. |
| **Noiseless recovery** | With `σ_ε = 0`, a correctly specified estimator must return the true estimand to *machine precision*. | Callaway–Sant'Anna recovers every `ATT(g,t)` to `1.8e-15`. |
| **Cross-implementation** | Estimators that theory says coincide, computed by independent code paths, must agree. | Sun–Abraham vs Callaway–Sant'Anna agree to `8e-15`; Gardner two-stage equals BJS imputation exactly, by construction. |

On top of that, the **JavaScript engine that runs the web page is checked against the Python reference on identical panels** — 157 comparisons, agreeing to nine decimal places or better. Two independent implementations held to agreement is a much stronger guarantee than either one looking plausible alone.

```
$ python tests/test_didlab.py
RESULT: 56 passed, 0 failed

$ python tools/export_panels.py && node tests/test_js_port.js
RESULT: 157 passed, 0 failed
```

This approach earns its keep. It caught a real bug during development: the de Chaisemartin–D'Haultfœuille weight identity generalises to `w = D̃·D / ΣD̃²`, and the familiar `D̃ / ΣD̃²` form is only correct for binary treatment. With a continuous dose the weights summed to 1.34 instead of 1. A test now covers it in both engines.

---

## What is implemented

**Estimators**

| Estimator | Reference | For |
|---|---|---|
| 2×2 DiD | — | One adoption date |
| Two-way fixed effects | — | The thing that breaks |
| TWFE event study | — | Dynamic effects, contaminated |
| Callaway–Sant'Anna | Callaway & Sant'Anna (2021) | Staggered adoption; never- or not-yet-treated controls |
| Sun–Abraham | Sun & Abraham (2021) | Interaction-weighted event study |
| BJS imputation | Borusyak, Jaravel & Spiess (2024) | Impute `Y(0)` from untreated cells |
| Gardner two-stage | Gardner (2022) | Two-stage DiD |
| Wooldridge ETWFE | Wooldridge (2021, 2023) | Saturated interactions |
| Stacked DiD | Wing, Freedman & Hollingsworth (2024) | Clean sub-experiments |
| DID_M | de Chaisemartin & D'Haultfœuille (2020) | Treatment that switches **off** again |
| Triple difference (2×2 and staggered) | Ortiz-Villavicencio & Sant'Anna (2025) | Only part of the treated group is eligible |
| Changes-in-changes | Athey & Imbens (2006) | Distributional, non-additive effects |
| Continuous-dose DiD | Callaway, Goodman-Bacon & Sant'Anna (2024) | Treatment intensity, not a switch |
| Conditional DiD — OR / IPW / **doubly robust** | Sant'Anna & Zhao (2020); Abadie (2005) | Parallel trends holds only *given X* |

**Diagnostics**

| Diagnostic | Reference | Answers |
|---|---|---|
| Goodman-Bacon decomposition | Goodman-Bacon (2021) | Which 2×2 comparisons is TWFE averaging, and how much weight sits on already-treated controls? |
| Implicit weights | de Chaisemartin & D'Haultfœuille (2020) | Which observations does the regression *subtract*? |
| Honest DiD | Rambachan & Roth (2023) | How large would a parallel-trends violation have to be to overturn the result? |
| Randomisation inference | — | A p-value that does not lean on asymptotics or cluster counts |
| Pre-trend power | Roth (2022) | Is your pre-trend test even capable of catching the violation that would matter? |

---

## The substantive point, in one table

Run `tests/test_didlab.py` and it prints, among other things, this — on a panel where **every true effect is strictly positive by construction**:

```
PASS  every true effect is strictly positive      min tau = 1.000
PASS  TWFE badly biased downward                  TWFE 0.581 vs true 3.439 (bias -2.858)
PASS  negative weights present                    315/1845 cells, mass -0.302
PASS  Bacon weight on already-treated controls    50.8% of the TWFE estimate
PASS  TWFE takes the WRONG SIGN                   TWFE -2.100 vs true +5.665
PASS  CS still exact on the pathological panel    1.78e-15
```

And the point most often missed — negative weights are a property of the **timing design**, not of effect heterogeneity:

```
PASS  TWFE unbiased under homogeneous static effects   1.7  want 1.7
PASS    ... negative weights exist even so             21.4% of treated cells weighted negatively
PASS    ... but sum(w x tau) still equals tau          1.7  want 1.7
```

They are there either way. They are harmless only because the weights sum to one, so `Σw·τ = τ·Σw = τ` when `τ` is constant. Heterogeneity is what turns an awkward weighting scheme into actual bias.

---

## Quick start

```bash
git clone https://github.com/Anas88650/did-lab.git && cd did-lab
pip install -r requirements.txt

python tests/test_didlab.py          # the full verification suite
python build.py                      # rebuild web/index.html
```

```python
import didlab as dl
from didlab import NEVER

P = dl.make_panel(
    N=400, T=10,
    cohorts={3: .3, 5: .3, 7: .2, NEVER: .2},
    effect=lambda g, e: 1.0 + 0.8 * e,      # effects grow after treatment
    noise_sd=1.0, seed=7,
)

print("truth          ", P.true_att())
print("TWFE           ", dl.twfe_static(P)["beta"])
print("Callaway-SA    ", dl.cs_aggregate(P, dl.callaway_santanna(P))["overall"])
print("BJS imputation ", dl.bjs_imputation(P)["overall"])

bac = dl.bacon_decomposition(P)
print(f"{bac['weight_on_contaminated']:.1%} of TWFE rests on already-treated controls")
```

Covariate-driven trends, where the unconditional estimators fail too:

```python
P = dl.make_panel(N=900, T=8, cohorts={3: .3, 5: .3, NEVER: .4},
                  effect=lambda g, e: 2.0, noise_sd=0.0,
                  n_cov=2, cov_selection=2.0, cov_trend=0.5, seed=23)

dl.cs_aggregate(P, dl.callaway_santanna(P))["overall"]                            # -1.22  ✗
dl.cs_aggregate(P, dl.callaway_santanna_conditional(P, method="dr"))["overall"]   #  2.00  ✓
```

---

## The website

The site is built from `web/` into `site/` by `build.py` and deployed to GitHub
Pages on every push to `main`.

| Page | What it is |
|---|---|
| [Overview](https://anas88650.github.io/did-lab/) | The headline result and why the numbers are trustworthy |
| [Interactive lab](https://anas88650.github.io/did-lab/lab/) | Build a design, set the true effects, grade fourteen estimator families |
| [Methods](https://anas88650.github.io/did-lab/methods/) | Every estimator, the assumption it rests on, and when to reach for it |
| [Python API](https://anas88650.github.io/did-lab/api/) | Generated from the package source, so it cannot drift |
| [Offline copy](https://anas88650.github.io/did-lab/lab-standalone.html) | The whole lab as one self-contained HTML file, no network needed |

---

## Repository layout

```
didlab/                  Python reference implementation
  core.py                panel container, DGP, linear algebra
  estimators.py          the estimator zoo
  diagnostics.py         Bacon, implicit weights, Honest DiD, RI, power
tests/
  test_didlab.py         56 checks: identities, noiseless recovery, cross-implementation
  test_js_port.js        157 checks: JS engine vs Python on identical panels
tools/export_panels.py   writes tests/panels.json for the cross-check
web/                     site sources
  didlab.js              JS engine — single source of truth
  app.js                 UI layer for the lab
  layout.html            shared page shell
  pages/*.html           body fragments for the static pages
  index.template.html    the lab's markup
  assets/                tokens.css, site.css, lab.css, social.png
  social-card.html       source for the social preview image
R/did_toolkit.R          companion script for your own panel
stata/did_toolkit.do     companion script for your own panel
build.py                 static site generator -> site/
site/                    GENERATED — gitignored, rebuilt in CI, never edit
```

`site/` is build output. Edit the sources in `web/`, then run `python build.py`.

### Custom domain

Set `CUSTOM_DOMAIN` in `build.py` and everything else follows — canonical links,
sitemap, social-card URLs, and a `CNAME` file in the build output.

Then, **in this order** (configuring GitHub first avoids a window where someone
else could claim the domain):

1. Repo → Settings → Pages → Custom domain → enter the domain → Save.
2. At your DNS provider, for an apex domain (`example.com`) add four `A` records
   to `185.199.108.153`, `185.199.109.153`, `185.199.110.153`, `185.199.111.153`,
   and optionally four `AAAA` records to `2606:50c0:8000::153` through
   `2606:50c0:8003::153`. For a subdomain (`www.example.com`) add a single
   `CNAME` to `anas88650.github.io`.
3. Wait for the DNS check to pass, then tick **Enforce HTTPS** (it can take up to
   24 hours to become available).

---

## Scope, and what this cannot tell you

Being explicit, because a simulation that oversells itself is worse than none:

- **Panels are balanced.** This is deliberate: it makes the two-way within transformation exact, so no estimator here depends on an iterative solver's tolerance. Unbalanced panels are not supported.
- **Standard errors are a unit-level bootstrap**, not the analytic variances the published packages report. Honest, but not identical.
- **Honest DiD here is the sensitivity bound** — the identified set inflated by a normal critical value — not the conditional/hybrid inference procedure of the `HonestDiD` package. Breakdown values agree closely in the cases tested; formal coverage under partial identification does not follow from this and is not claimed.
- **Not implemented:** synthetic DiD, synthetic control, spillover/interference designs, repeated cross-sections, survey weights. The reference implementations of several of these are in [`igerber/diff-diff`](https://github.com/igerber/diff-diff), which covers far more ground non-interactively.
- **The R and Stata companions have not been executed in this environment** (no R installation; Stata batch mode unavailable). They are written against the canonical packages and mirror the verified Python logic, but treat them as unrun until you run them.

**Most importantly:** no simulation can tell you whether parallel trends holds in *your* data. Nothing can. That remains an argument you have to make. The most this repository can do is show you precisely how much it would cost you to be wrong.

---

## References

Abadie (2005) · Athey & Imbens (2006) · Borusyak, Jaravel & Spiess (2024) · Callaway & Sant'Anna (2021) · Callaway, Goodman-Bacon & Sant'Anna (2024) · de Chaisemartin & D'Haultfœuille (2020) · Gardner (2022) · Goodman-Bacon (2021) · Ortiz-Villavicencio & Sant'Anna (2025) · Rambachan & Roth (2023) · Roth (2022) · Sant'Anna & Zhao (2020) · Sun & Abraham (2021) · Wing, Freedman & Hollingsworth (2024) · Wooldridge (2021, 2023)

## License

MIT — see [LICENSE](LICENSE).
