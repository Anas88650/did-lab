/* didlab — UI layer. Engine lives in didlab.js; this file only orchestrates and draws. */
(function () {
  "use strict";
  var D = (typeof DIDLAB !== "undefined") ? DIDLAB : require("./didlab.js");
  var $ = function (id) { return document.getElementById(id); };
  var css = function (n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); };
  var fmt = function (v, d) { return (v === null || v === undefined || !isFinite(v)) ? "—" : v.toFixed(d === undefined ? 2 : d); };
  var signed = function (v, d) { return (!isFinite(v)) ? "—" : (v >= 0 ? "+" : "") + v.toFixed(d === undefined ? 2 : d); };

  /* ===================== scenarios ===================== */
  var PRESETS = [
    { id: "twobytwo", name: "Textbook 2×2",
      claim: "One adoption date and a clean control group. Every estimator agrees, and TWFE is fine.",
      o: { design: "twobytwo", N: 400, T: 10, base: 2, slope: 0, spread: 0, noise: 1, trend: 0,
           neverShare: .5, covSelection: 0, covTrend: 0 } },
    { id: "homog", name: "Staggered, constant effect",
      claim: "Negative weights are already present — and TWFE is still exactly right. Heterogeneity, not timing, is what causes bias.",
      o: { design: "staggered", N: 400, T: 10, base: 2, slope: 0, spread: 0, noise: 1, trend: 0,
           neverShare: .25, covSelection: 0, covTrend: 0 } },
    { id: "grow", name: "Effects grow over time",
      claim: "Identical design, identical weights. Only the effects changed — and TWFE collapses.",
      o: { design: "staggered", N: 400, T: 10, base: 1, slope: .8, spread: 0, noise: 1, trend: 0,
           neverShare: .25, covSelection: 0, covTrend: 0 } },
    { id: "flip", name: "The sign flip",
      claim: "Every true effect is positive. TWFE reports a negative number.",
      o: { design: "staggered", N: 400, T: 14, base: .3, slope: 1.2, spread: 0, noise: .6, trend: 0,
           neverShare: 0, covSelection: 0, covTrend: 0 } },
    { id: "spread", name: "Late adopters respond less",
      claim: "Cohort-level heterogeneity with no dynamics at all is still enough to bias TWFE.",
      o: { design: "staggered", N: 400, T: 10, base: 2.5, slope: 0, spread: 2.2, noise: 1, trend: 0,
           neverShare: .25, covSelection: 0, covTrend: 0 } },
    { id: "cov", name: "Trends depend on covariates",
      claim: "Timing is selected on X, and X shifts the trend. Unconditional estimators fail; doubly robust recovers the truth.",
      o: { design: "staggered", N: 500, T: 8, base: 2, slope: 0, spread: 0, noise: .4, trend: 0,
           neverShare: .4, covSelection: 2, covTrend: .5 } },
    { id: "trend", name: "Parallel trends fails",
      claim: "The design is fine; the assumption is not. No estimator can save you — but Honest DiD tells you how bad it would have to be.",
      o: { design: "staggered", N: 400, T: 10, base: 1.2, slope: 0, spread: 0, noise: .8, trend: .3,
           neverShare: .25, covSelection: 0, covTrend: 0 } },
    { id: "switch", name: "Treatment switches off",
      claim: "Treatment turns on and off, so 'event time' is undefined and absorbing-treatment estimators do not apply.",
      o: { design: "switching", N: 400, T: 10, base: 2, slope: 0, spread: 0, noise: 1, trend: 0,
           neverShare: 0, covSelection: 0, covTrend: 0 } },
    { id: "ddd", name: "Triple difference",
      claim: "Only an eligible subgroup responds, and the control group is contaminated by a shock the DDD differences away.",
      o: { design: "ddd", N: 600, T: 8, base: 2.3, slope: 0, spread: 0, noise: 1, trend: 0,
           neverShare: .5, covSelection: 0, covTrend: 0 } }
  ];

  var S = Object.assign({ seed: 1 }, PRESETS[2].o), CUR = "grow", P = null, R = null;

  function cohortsFor(o) {
    if (o.design === "twobytwo" || o.design === "ddd")
      return [{ g: Math.floor(o.T / 2), share: 1 - o.neverShare }, { g: Infinity, share: o.neverShare }];
    if (o.design === "switching") return [{ g: 0, share: 1 }];
    var body = 1 - o.neverShare;
    var gs = [Math.floor(o.T * .25), Math.floor(o.T * .45), Math.floor(o.T * .65)];
    var out = gs.map(function (g) { return { g: g, share: body / 3 }; });
    if (o.neverShare > 0) out.push({ g: Infinity, share: o.neverShare });
    return out;
  }

  /* ===================== compute ===================== */
  // Sun-Abraham and ETWFE build a saturated design matrix and are by far the most
  // expensive estimators here. They are computed once for display but skipped inside
  // the bootstrap, where CS and BJS already stand in for them (the test suite shows
  // the three coincide in this setting).
  function estimatorSet(P, fast) {
    var hasNever = D.hasNever(P), out = [];
    var add = function (key, label, value, colour, robust, note) {
      out.push({ key: key, label: label, value: value, colour: colour, robust: robust, note: note });
    };
    add("TWFE", "Two-way fixed effects", D.twfe(P).beta, "--twfe", false, "regression-weighted");
    if (P.design === "switching") {
      add("DIDM", "de Chaisemartin–D'Haultfœuille DID_M", D.didM(P).didM, "--cs", true, "for switching treatment");
      return out;
    }
    var cs = D.csAggregate(P, D.csAttGT(P, hasNever ? "never" : "notyet")), bjs = D.bjs(P);
    out.csDyn = cs.dynamic; out.bjsDyn = bjs.dynamic;      // the event-study chart reuses these
    add("CS", "Callaway–Sant'Anna", cs.overall, "--cs", true,
        hasNever ? "never-treated controls" : "not-yet-treated controls");
    if (!fast) add("SA", "Sun–Abraham", D.sunAbraham(P).overall, "--sa", true, "interaction-weighted");
    add("BJS", "Borusyak–Jaravel–Spiess", bjs.overall, "--bjs", true, "imputation");
    if (!fast) {
      add("GARD", "Gardner two-stage", D.gardner(P).overall, "--bjs", true, "identical to BJS here");
      add("ETWFE", "Wooldridge ETWFE", D.etwfe(P).overall, "--sa", true, "saturated interactions");
    }
    if (hasNever) add("STACK", "Stacked DiD", D.stacked(P).overall, "--cs", true, "clean sub-experiments");
    if (P.X) {
      add("DR", "Conditional DiD — doubly robust", D.csAggregate(P, D.csConditional(P, "dr", "never")).overall,
          "--sa", true, "adjusts for X");
      add("REG", "Conditional DiD — outcome regression", D.csAggregate(P, D.csConditional(P, "reg", "never")).overall,
          "--bjs", true, "adjusts for X");
      add("IPW", "Conditional DiD — inverse propensity", D.csAggregate(P, D.csConditional(P, "ipw", "never")).overall,
          "--twfe", true, "adjusts for X");
    }
    if (P.design === "ddd") add("DDD", "Triple difference", D.ddd2x2(P).ddd, "--cs", true, "nets out the subgroup shock");
    if (P.design === "twobytwo") add("CIC", "Changes-in-changes", D.changesInChanges(P).att, "--bjs", true, "distributional");
    return out;
  }

  /**
   * Estimators that exist in the library but do not apply to the design on screen,
   * with the reason. Listing them beats hiding them: which estimator is unavailable,
   * and why, is most of what you need to know when choosing one.
   */
  function unavailable(P) {
    var out = [];
    if (P.design !== "switching")
      out.push(["de Chaisemartin–D'Haultfœuille DID_M", "treatment here is absorbing — it never switches off"]);
    else
      out.push(["Callaway–Sant'Anna, Sun–Abraham, BJS, ETWFE, stacked",
                "treatment switches off, so cohorts and event time do not exist"]);
    if (!P.X)
      out.push(["Conditional DiD — outcome regression, IPW, doubly robust",
                "no covariates in this design; set “Selection on X” above zero"]);
    if (P.design !== "ddd")
      out.push(["Triple difference", "no eligibility subgroup in this design"]);
    if (P.design !== "twobytwo")
      out.push(["Changes-in-changes", "defined here for a single adoption date"]);
    if (P.design !== "switching" && !D.hasNever(P))
      out.push(["Stacked DiD", "no never-treated units to build clean sub-experiments from"]);
    return out;
  }

  function truthFor(P) {
    if (P.design === "switching") return D.trueSwitchEffect(P);
    if (P.design === "ddd" && P.elig) {
      var s = 0, n = 0;
      for (var i = 0; i < P.N; i++) if (P.elig[i] === 1)
        for (var t = 0; t < P.T; t++) if (P.D[i][t] > 0) { s += P.tau[i][t]; n++; }
      if (n) return s / n;
    }
    return D.trueATT(P);
  }

  /**
   * Unit-level bootstrap, run in small asynchronous slices so the page stays
   * responsive. Point estimates are drawn first and the intervals fill in behind
   * them; blocking the main thread for a whole bootstrap is what made the previous
   * version feel frozen.
   */
  var bootToken = 0;
  function runBootstrap(P, B, onProgress, onDone) {
    var myToken = ++bootToken, rnd = D.mulberry32(9876), acc = {}, b = 0;

    function replicate() {
      var idx = new Int32Array(P.N), i;
      for (i = 0; i < P.N; i++) idx[i] = Math.floor(rnd() * P.N);
      var Pb = { N: P.N, T: P.T, design: P.design, Y: [], D: [], tau: [], Y0: [],
                 g: new Float64Array(P.N), dose: new Float64Array(P.N),
                 X: P.X ? [] : null, elig: P.elig ? new Float64Array(P.N) : null };
      for (i = 0; i < P.N; i++) {
        var s = idx[i];
        Pb.Y.push(P.Y[s]); Pb.D.push(P.D[s]); Pb.tau.push(P.tau[s]); Pb.Y0.push(P.Y0[s]);
        Pb.g[i] = P.g[s]; Pb.dose[i] = P.dose[s];
        if (P.X) Pb.X.push(P.X[s]);
        if (P.elig) Pb.elig[i] = P.elig[s];
      }
      var gs = [];
      for (i = 0; i < P.N; i++) if (isFinite(Pb.g[i]) && gs.indexOf(Pb.g[i]) < 0) gs.push(Pb.g[i]);
      gs.sort(function (x, y) { return x - y; });
      Pb.gset = gs;
      try {
        estimatorSet(Pb, true).forEach(function (e) {
          if (isFinite(e.value)) (acc[e.key] = acc[e.key] || []).push(e.value);
        });
      } catch (err) { /* a resample can drop a cohort entirely; skip it */ }
    }

    function summarise() {
      var out = {};
      Object.keys(acc).forEach(function (k) {
        var v = acc[k].slice().sort(function (a, b2) { return a - b2; });
        if (v.length < 8) return;
        out[k] = { lo: v[Math.floor(.025 * v.length)],
                   hi: v[Math.min(v.length - 1, Math.floor(.975 * v.length))] };
      });
      return out;
    }

    function chunk() {
      if (myToken !== bootToken) return;          // a newer run superseded this one
      var end = Math.min(b + 4, B);
      for (; b < end; b++) replicate();
      if (b < B) { onProgress(summarise(), b / B); setTimeout(chunk, 0); }
      else onDone(summarise());
    }
    setTimeout(chunk, 0);
  }

  function recompute() {
    var o = Object.assign({}, S);
    o.cohorts = cohortsFor(o);
    o.nCov = (o.covSelection > 0 || o.covTrend > 0) ? 2 : 0;
    P = D.makePanel(o);
    var lo = -Math.min(5, P.T - 2), hi = Math.min(6, P.T - 2);
    var hasNever = D.hasNever(P);
    var es = P.design === "switching" ? null : D.eventStudy(P, lo, hi);
    var est = estimatorSet(P);
    R = {
      est: est,
      truth: truthFor(P),
      wts: D.dcdhWeights(P),
      bacon: D.bacon(P),
      es: es,
      esWindow: [lo, hi],
      trueDyn: D.trueDynamic(P),
      csDyn: est.csDyn || {},
      bjsDyn: est.bjsDyn || {},
      honest: es ? D.honestDid(es.coef, es.se, "RM") : null,
      ci: {},
      ciDone: false,
      hasNever: hasNever
    };
    render();                       // paint point estimates immediately
    $("ciNote").textContent = "computing intervals…";
    runBootstrap(P, 60,
      function (partial) { R.ci = partial; drawEstimates(); },
      function (final) {
        R.ci = final; R.ciDone = true;
        $("ciNote").textContent = "95% CI, unit-level bootstrap, 60 draws";
        drawEstimates(); renderTables();
      });
  }

  /* ===================== plotting helpers ===================== */
  function fit(cv, hCss) {
    if (hCss) cv.style.height = hCss + "px";
    var r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = Math.max(1, Math.round(r.width * dpr));
    cv.height = Math.max(1, Math.round(r.height * dpr));
    var c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, r.width, r.height);
    return { c: c, w: r.width, h: r.height };
  }
  function nice(range, want) {
    if (!(range > 0)) return 1;
    var raw = range / want, p = Math.pow(10, Math.floor(Math.log10(raw))), n = raw / p;
    return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * p;
  }
  function gridY(c, g, vmin, vmax, Y, fmtv) {
    var st = nice(vmax - vmin, 4);
    c.font = "10.5px " + css("--mono");
    c.textAlign = "right"; c.textBaseline = "middle";
    for (var v = Math.ceil(vmin / st) * st; v <= vmax; v += st) {
      var y = Y(v);
      c.strokeStyle = Math.abs(v) < 1e-9 ? css("--ink-3") : css("--rule");
      c.lineWidth = 1; c.globalAlpha = Math.abs(v) < 1e-9 ? .75 : .55;
      c.beginPath(); c.moveTo(g.x0, y); c.lineTo(g.x0 + g.w, y); c.stroke();
      c.globalAlpha = 1;
      c.fillStyle = css("--ink-3");
      c.fillText(fmtv ? fmtv(v) : v.toFixed(Math.max(0, -Math.floor(Math.log10(st)))), g.x0 - 8, y);
    }
  }
  function axisLabel(c, text, x, y, rot) {
    c.save(); c.translate(x, y); if (rot) c.rotate(rot);
    c.font = "10px " + css("--mono"); c.fillStyle = css("--ink-3");
    c.textAlign = "center"; c.textBaseline = "middle";
    c.fillText(text, 0, 0); c.restore();
  }

  /* ===================== charts ===================== */
  function drawAdoption() {
    var cv = $("cvAdopt"), F = fit(cv, 250), c = F.c, N = P.N, T = P.T;
    var g = { x0: 40, y0: 10, w: F.w - 52, h: F.h - 40 };
    var order = [];
    for (var i = 0; i < N; i++) order.push(i);
    order.sort(function (a, b) {
      var ga = isFinite(P.g[a]) ? P.g[a] : 1e9, gb = isFinite(P.g[b]) ? P.g[b] : 1e9;
      return ga - gb || a - b;
    });
    var ch = g.h / N, cw = g.w / T;
    var cUn = css("--sunk"), cTr = css("--cs"), cDose = css("--bjs"), cElig = css("--sa");
    for (var r = 0; r < N; r++) {
      var u = order[r];
      for (var t = 0; t < T; t++) {
        var d = P.D[u][t];
        if (d > 0) {
          c.globalAlpha = P.design === "dose" ? Math.max(.28, Math.min(1, d)) : 1;
          c.fillStyle = (P.elig && P.elig[u] === 1) ? cElig : (P.design === "dose" ? cDose : cTr);
        } else { c.globalAlpha = 1; c.fillStyle = cUn; }
        c.fillRect(g.x0 + t * cw, g.y0 + r * ch, Math.max(cw - .5, .5), Math.max(ch, .7));
      }
    }
    c.globalAlpha = 1;
    // cohort boundaries
    c.strokeStyle = css("--surface"); c.lineWidth = 1.5;
    var seen = null;
    for (var q = 0; q < N; q++) {
      var gv = P.g[order[q]];
      if (seen !== null && gv !== seen) {
        c.beginPath(); c.moveTo(g.x0, g.y0 + q * ch); c.lineTo(g.x0 + g.w, g.y0 + q * ch); c.stroke();
      }
      seen = gv;
    }
    c.font = "10.5px " + css("--mono"); c.fillStyle = css("--ink-3");
    c.textAlign = "center"; c.textBaseline = "top";
    var stepT = Math.max(1, Math.round(T / 9));
    for (var t2 = 0; t2 < T; t2 += stepT) c.fillText(String(t2), g.x0 + (t2 + .5) * cw, g.y0 + g.h + 7);
    axisLabel(c, "period", g.x0 + g.w / 2, F.h - 8, 0);
    axisLabel(c, "units, sorted by adoption date", 13, g.y0 + g.h / 2, -Math.PI / 2);
  }

  function drawEstimates() {
    var cv = $("cvEst"), rows = R.est.slice();
    var F = fit(cv, Math.max(180, 34 * rows.length + 56)), c = F.c;
    var g = { x0: 12, y0: 14, w: F.w - 24, h: F.h - 46 };
    var vals = [R.truth];
    rows.forEach(function (e) {
      vals.push(e.value);
      var ci = R.ci[e.key]; if (ci) { vals.push(ci.lo); vals.push(ci.hi); }
    });
    vals = vals.filter(isFinite);
    var vmin = Math.min.apply(null, vals), vmax = Math.max.apply(null, vals);
    var pad = (vmax - vmin) * .18 || 1; vmin -= pad; vmax += pad;
    var X = function (v) { return g.x0 + (v - vmin) / (vmax - vmin) * g.w; };
    var rowH = g.h / rows.length;

    // truth band
    var tx = X(R.truth);
    c.strokeStyle = css("--ink"); c.lineWidth = 1.5; c.setLineDash([5, 4]);
    c.beginPath(); c.moveTo(tx, g.y0 - 6); c.lineTo(tx, g.y0 + g.h + 4); c.stroke();
    c.setLineDash([]);
    c.font = "600 11px " + css("--sans"); c.fillStyle = css("--ink");
    c.textAlign = Math.abs(tx - g.x0 - g.w) < 90 ? "right" : "left"; c.textBaseline = "bottom";
    c.fillText("truth " + fmt(R.truth), tx + (c.textAlign === "left" ? 6 : -6), g.y0 - 6);

    rows.forEach(function (e, i) {
      var y = g.y0 + (i + .5) * rowH;
      var ci = R.ci[e.key];
      var col = css(e.colour);
      if (ci && isFinite(ci.lo)) {
        c.strokeStyle = col; c.globalAlpha = .38; c.lineWidth = 5; c.lineCap = "round";
        c.beginPath(); c.moveTo(X(ci.lo), y); c.lineTo(X(ci.hi), y); c.stroke();
        c.globalAlpha = 1; c.lineCap = "butt";
      }
      if (isFinite(e.value)) {
        c.beginPath(); c.arc(X(e.value), y, 5.5, 0, 6.283);
        c.fillStyle = col; c.fill();
        c.strokeStyle = css("--surface"); c.lineWidth = 2; c.stroke();
      }
      c.font = "11.5px " + css("--sans"); c.fillStyle = css("--ink-2");
      c.textBaseline = "bottom"; c.textAlign = "left";
      c.fillText(e.label, g.x0, y - 9);
      c.font = "600 11.5px " + css("--mono");
      c.fillStyle = isFinite(e.value) && Math.abs(e.value - R.truth) > .1 * Math.max(1, Math.abs(R.truth))
        ? css("--neg") : css("--ink");
      c.textAlign = "right";
      c.fillText(fmt(e.value), g.x0 + g.w, y - 9);
    });
    c.strokeStyle = css("--rule"); c.lineWidth = 1;
    c.beginPath(); c.moveTo(g.x0, g.y0 + g.h + 2); c.lineTo(g.x0 + g.w, g.y0 + g.h + 2); c.stroke();
    c.font = "10.5px " + css("--mono"); c.fillStyle = css("--ink-3");
    c.textAlign = "center"; c.textBaseline = "top";
    var st = nice(vmax - vmin, 5);
    for (var v = Math.ceil(vmin / st) * st; v <= vmax; v += st)
      c.fillText(v.toFixed(Math.max(0, -Math.floor(Math.log10(st)))), X(v), g.y0 + g.h + 8);
  }

  function drawEvent() {
    var cv = $("cvEvent"), F = fit(cv, 300), c = F.c;
    if (P.design === "switching") {
      c.fillStyle = css("--ink-3"); c.font = "15px " + css("--serif");
      c.textAlign = "center"; c.textBaseline = "middle";
      c.fillText("Event time is undefined when treatment switches on and off.", F.w / 2, F.h / 2 - 10);
      c.font = "13px " + css("--serif");
      c.fillText("Use DID_M, which compares units at the moment they switch.", F.w / 2, F.h / 2 + 14);
      return;
    }
    var lo = R.esWindow[0], hi = R.esWindow[1];
    var series = [
      { k: "truth", label: "true effect", col: css("--ink"), dash: [], data: R.trueDyn, w: 2.5 },
      { k: "twfe", label: "TWFE", col: css("--twfe"), dash: [], data: R.es.coef, w: 2 },
      { k: "cs", label: "Callaway–Sant'Anna", col: css("--cs"), dash: [5, 3], data: R.csDyn, w: 2 },
      { k: "bjs", label: "BJS", col: css("--bjs"), dash: [2, 3], data: R.bjsDyn, w: 2 }
    ];
    var vals = [0];
    series.forEach(function (s) {
      for (var e = lo; e <= hi; e++) { var v = s.data[e]; if (v !== undefined && isFinite(v)) vals.push(v); }
    });
    var vmin = Math.min.apply(null, vals), vmax = Math.max.apply(null, vals);
    var pad = (vmax - vmin) * .16 || 1; vmin -= pad; vmax += pad;
    var g = { x0: 48, y0: 12, w: F.w - 62, h: F.h - 52 };
    var X = function (e) { return g.x0 + (e - lo) / (hi - lo) * g.w; };
    var Y = function (v) { return g.y0 + g.h - (v - vmin) / (vmax - vmin) * g.h; };
    gridY(c, g, vmin, vmax, Y);

    // treatment onset
    c.strokeStyle = css("--ink-3"); c.setLineDash([3, 3]); c.lineWidth = 1; c.globalAlpha = .8;
    c.beginPath(); c.moveTo(X(-0.5), g.y0); c.lineTo(X(-0.5), g.y0 + g.h); c.stroke();
    c.setLineDash([]); c.globalAlpha = 1;
    c.font = "10px " + css("--mono"); c.fillStyle = css("--ink-3");
    c.textAlign = "center"; c.textBaseline = "top";
    c.fillText("treatment", X(-0.5), g.y0 + 1);

    c.font = "10.5px " + css("--mono"); c.fillStyle = css("--ink-3");
    c.textAlign = "center"; c.textBaseline = "top";
    for (var e2 = lo; e2 <= hi; e2++) c.fillText((e2 > 0 ? "+" : "") + e2, X(e2), g.y0 + g.h + 8);
    axisLabel(c, "periods since treatment", g.x0 + g.w / 2, F.h - 8, 0);

    series.forEach(function (s) {
      c.strokeStyle = s.col; c.lineWidth = s.w; c.setLineDash(s.dash);
      c.beginPath(); var started = false, lastX = null, lastY = null;
      for (var e = lo; e <= hi; e++) {
        var v = s.data[e];
        if (v === undefined || !isFinite(v)) { started = false; continue; }
        var x = X(e), y = Y(v);
        if (!started) { c.moveTo(x, y); started = true; } else c.lineTo(x, y);
        lastX = x; lastY = y;
      }
      c.stroke(); c.setLineDash([]);
      for (var e3 = lo; e3 <= hi; e3++) {
        var v3 = s.data[e3];
        if (v3 === undefined || !isFinite(v3)) continue;
        c.beginPath(); c.arc(X(e3), Y(v3), 2.6, 0, 6.283); c.fillStyle = s.col; c.fill();
      }
      if (lastX !== null && lastX < g.x0 + g.w - 4) {
        c.font = "600 10.5px " + css("--sans"); c.fillStyle = s.col;
        c.textAlign = "left"; c.textBaseline = "middle";
      }
    });
  }

  function drawWeights() {
    var cv = $("cvWts"), F = fit(cv, 200), c = F.c, w = R.wts.w;
    if (!w.length) return;
    var span = Math.max.apply(null, w.map(Math.abs)) * 1.06 || 1;
    var lo = -span, hi = span, nb = 45, bins = new Array(nb).fill(0);
    w.forEach(function (v) { bins[Math.min(nb - 1, Math.max(0, Math.floor((v - lo) / (hi - lo) * nb)))]++; });
    var mx = Math.max.apply(null, bins);
    var g = { x0: 10, y0: 12, w: F.w - 20, h: F.h - 44 };
    var bw = g.w / nb;
    for (var k = 0; k < nb; k++) {
      if (!bins[k]) continue;
      var centre = lo + (k + .5) / nb * (hi - lo), h = bins[k] / mx * g.h;
      c.fillStyle = centre < 0 ? css("--neg") : css("--pos");
      c.fillRect(g.x0 + k * bw, g.y0 + g.h - h, Math.max(bw - 1.5, 1), h);
    }
    var zx = g.x0 + (0 - lo) / (hi - lo) * g.w;
    c.strokeStyle = css("--ink"); c.lineWidth = 1.2;
    c.beginPath(); c.moveTo(zx, g.y0 - 4); c.lineTo(zx, g.y0 + g.h); c.stroke();
    c.font = "10.5px " + css("--mono"); c.fillStyle = css("--ink-3");
    c.textAlign = "center"; c.textBaseline = "top";
    c.fillText("0", zx, g.y0 + g.h + 7);
    c.textAlign = "left"; c.fillStyle = css("--neg");
    c.fillText("← subtracted", g.x0 + 2, g.y0 + g.h + 7);
    c.textAlign = "right"; c.fillStyle = css("--pos");
    c.fillText("added →", g.x0 + g.w - 2, g.y0 + g.h + 7);
    axisLabel(c, "implicit weight on each treated cell", g.x0 + g.w / 2, F.h - 7, 0);
  }

  function drawBacon() {
    var cv = $("cvBacon"), F = fit(cv, 240), c = F.c;
    if (!R.bacon) {
      c.fillStyle = css("--ink-3"); c.font = "14px " + css("--serif");
      c.textAlign = "center"; c.textBaseline = "middle";
      c.fillText("The decomposition assumes treatment is absorbing.", F.w / 2, F.h / 2);
      return;
    }
    var comps = R.bacon.comps.filter(function (x) { return isFinite(x.beta) && isFinite(x.w); });
    if (!comps.length) return;
    var bs = comps.map(function (x) { return x.beta; }).concat([R.truth, R.wts.beta]);
    var vmin = Math.min.apply(null, bs), vmax = Math.max.apply(null, bs);
    var pad = (vmax - vmin) * .18 || 1; vmin -= pad; vmax += pad;
    var wmax = Math.max.apply(null, comps.map(function (x) { return x.w; })) * 1.12;
    var g = { x0: 50, y0: 12, w: F.w - 64, h: F.h - 48 };
    var X = function (v) { return g.x0 + Math.max(0, v) / wmax * g.w; };
    var Y = function (v) { return g.y0 + g.h - (v - vmin) / (vmax - vmin) * g.h; };
    gridY(c, g, vmin, vmax, Y);

    [[R.truth, css("--ink"), "truth"], [R.wts.beta, css("--twfe"), "TWFE"]].forEach(function (ln) {
      c.strokeStyle = ln[1]; c.lineWidth = 1.5; c.setLineDash([5, 4]);
      c.beginPath(); c.moveTo(g.x0, Y(ln[0])); c.lineTo(g.x0 + g.w, Y(ln[0])); c.stroke();
      c.setLineDash([]);
      c.font = "600 10px " + css("--sans"); c.fillStyle = ln[1];
      c.textAlign = "right"; c.textBaseline = "bottom";
      c.fillText(ln[2], g.x0 + g.w, Y(ln[0]) - 3);
    });
    comps.forEach(function (x) {
      var r = 4 + 9 * Math.sqrt(Math.max(x.w, 0) / wmax);
      c.beginPath(); c.arc(X(x.w), Y(x.beta), r, 0, 6.283);
      c.fillStyle = x.contaminated ? css("--neg") : css("--cs");
      c.globalAlpha = .82; c.fill(); c.globalAlpha = 1;
      c.strokeStyle = css("--surface"); c.lineWidth = 1.5; c.stroke();
    });
    c.font = "10.5px " + css("--mono"); c.fillStyle = css("--ink-3");
    c.textAlign = "center"; c.textBaseline = "top";
    var st = nice(wmax, 4);
    for (var v = 0; v <= wmax; v += st) c.fillText(v.toFixed(2), X(v), g.y0 + g.h + 7);
    axisLabel(c, "weight in the TWFE estimate", g.x0 + g.w / 2, F.h - 7, 0);
    axisLabel(c, "2×2 estimate", 13, g.y0 + g.h / 2, -Math.PI / 2);
  }

  function drawHonest() {
    var cv = $("cvHonest"), F = fit(cv, 240), c = F.c;
    if (!R.honest || !R.honest.post.length) {
      c.fillStyle = css("--ink-3"); c.font = "14px " + css("--serif");
      c.textAlign = "center"; c.textBaseline = "middle";
      c.fillText("Not available for this design.", F.w / 2, F.h / 2);
      return;
    }
    var H = R.honest, e0 = H.post[0], rows = H.bounds[e0];
    var Mmax = rows[rows.length - 1].M;
    var vals = [];
    rows.forEach(function (r) { if (isFinite(r.lo)) vals.push(r.lo); if (isFinite(r.hi)) vals.push(r.hi); });
    vals.push(0);
    var vmin = Math.min.apply(null, vals), vmax = Math.max.apply(null, vals);
    var pad = (vmax - vmin) * .12 || 1; vmin -= pad; vmax += pad;
    var g = { x0: 48, y0: 12, w: F.w - 62, h: F.h - 48 };
    var X = function (m) { return g.x0 + m / Mmax * g.w; };
    var Y = function (v) { return g.y0 + g.h - (v - vmin) / (vmax - vmin) * g.h; };
    gridY(c, g, vmin, vmax, Y);

    c.beginPath();
    rows.forEach(function (r, i) { var x = X(r.M), y = Y(r.hi); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    for (var i = rows.length - 1; i >= 0; i--) c.lineTo(X(rows[i].M), Y(rows[i].lo));
    c.closePath();
    c.fillStyle = css("--cs"); c.globalAlpha = .18; c.fill(); c.globalAlpha = 1;
    c.strokeStyle = css("--cs"); c.lineWidth = 1.6;
    c.beginPath();
    rows.forEach(function (r, i) { var x = X(r.M), y = Y(r.hi); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke();
    c.beginPath();
    rows.forEach(function (r, i) { var x = X(r.M), y = Y(r.lo); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke();

    if (H.breakdown !== null) {
      var bx = X(H.breakdown);
      c.strokeStyle = css("--neg"); c.lineWidth = 1.6; c.setLineDash([4, 3]);
      c.beginPath(); c.moveTo(bx, g.y0); c.lineTo(bx, g.y0 + g.h); c.stroke(); c.setLineDash([]);
      c.font = "600 10.5px " + css("--sans"); c.fillStyle = css("--neg");
      c.textAlign = bx > g.x0 + g.w * .7 ? "right" : "left"; c.textBaseline = "top";
      c.fillText("breaks at M̄ = " + H.breakdown.toFixed(2), bx + (c.textAlign === "left" ? 5 : -5), g.y0 + 2);
    }
    c.font = "10.5px " + css("--mono"); c.fillStyle = css("--ink-3");
    c.textAlign = "center"; c.textBaseline = "top";
    var st = nice(Mmax, 5);
    for (var m = 0; m <= Mmax + 1e-9; m += st) c.fillText(m.toFixed(1), X(m), g.y0 + g.h + 7);
    axisLabel(c, "M̄  —  allowed violation, relative to the largest pre-trend wobble", g.x0 + g.w / 2, F.h - 7, 0);
    axisLabel(c, "effect at e = 0", 13, g.y0 + g.h / 2, -Math.PI / 2);
  }

  /* ===================== narrative ===================== */
  function verdict() {
    var twfe = R.est[0].value, truth = R.truth;
    var err = twfe - truth, pct = Math.abs(truth) > 1e-6 ? Math.abs(err / truth) * 100 : NaN;
    var bad = Math.abs(err) > 0.1 * Math.max(1, Math.abs(truth));
    var el = $("verdict"), n = function (v, cls) {
      return '<span class="num' + (cls ? " " + cls : "") + '">' + v + "</span>";
    };
    var parts = [];
    parts.push("The average effect on the treated is " + n(fmt(truth)) + ". Two-way fixed effects reports " +
               n(fmt(twfe), bad ? "bad" : "good") + ".");
    if (P.design === "switching") {
      parts.push("Because treatment switches off again, every absorbing-treatment estimator is inapplicable here — " +
                 "there is no such thing as a cohort. DID_M compares units at the moment they switch, and returns " +
                 n(fmt(R.est[1] ? R.est[1].value : NaN)) + ".");
    } else if (S.covSelection > 0 && S.covTrend > 0) {
      var dr = R.est.filter(function (e) { return e.key === "DR"; })[0];
      var cs = R.est.filter(function (e) { return e.key === "CS"; })[0];
      parts.push("Adoption timing here is selected on a covariate that also shifts the untreated trend, so parallel " +
                 "trends holds only <b>conditional on X</b>. That breaks the unconditional estimators too — " +
                 "Callaway–Sant'Anna gives " + n(fmt(cs ? cs.value : NaN), "bad") + ". Adjusting for X, the doubly " +
                 "robust estimator returns " + n(fmt(dr ? dr.value : NaN), "good") + ".");
    } else if (S.trend > 0) {
      parts.push("Parallel trends is violated by construction: treated units are on a differential trend of " +
                 n(S.trend.toFixed(2)) + " per period. No estimator can undo that — they are all biased. " +
                 "The honest question is how large a violation would have to be to overturn the finding, which is " +
                 "what step 6 answers.");
    } else if (bad && R.bacon) {
      parts.push("The gap is " + n(signed(err), "bad") + (isFinite(pct) ? " (" + pct.toFixed(0) + "% off)" : "") +
                 ". It comes from the weighting: " + n((R.bacon.badW * 100).toFixed(0) + "%") +
                 " of the TWFE estimate rests on comparisons that use <b>already-treated</b> units as controls, and " +
                 n((R.wts.shareNeg * 100).toFixed(0) + "%") + " of treated cells enter with a negative weight. " +
                 "The heterogeneity-robust estimators avoid those comparisons and land on the truth.");
    } else if (bad) {
      parts.push("The gap is " + n(signed(err), "bad") + ".");
    } else {
      parts.push("They agree, because " + (S.slope === 0 && S.spread === 0
        ? "the treatment effect is the same for every unit in every period — the one case where TWFE's awkward weighting is harmless."
        : "this design gives TWFE no contaminated comparisons to make."));
    }
    el.className = "verdict " + (bad ? "bad" : "good");
    $("verdictText").innerHTML = parts.join(" ");
  }

  function renderTables() {
    var rows = "";
    rows += '<tr class="truth"><td>True ATT — known by construction</td><td>' + fmt(R.truth, 3) +
            "</td><td>—</td><td>—</td><td>—</td></tr>";
    R.est.forEach(function (e) {
      var ci = R.ci[e.key] || {}, bias = e.value - R.truth;
      var ok = isFinite(bias) && Math.abs(bias) <= 0.1 * Math.max(1, Math.abs(R.truth));
      rows += '<tr><td><span class="name"><span class="dot" style="background:var(' + e.colour + ')"></span>' +
              e.label + '</span></td><td>' + fmt(e.value, 3) + "</td>" +
              "<td>[" + fmt(ci.lo) + ", " + fmt(ci.hi) + "]</td>" +
              '<td class="' + (ok ? "bias-ok" : "bias-bad") + '">' + signed(bias, 3) + "</td>" +
              '<td><span class="tag ' + (ok ? "ok" : "bad") + '">' + (ok ? "on target" : "off") + "</span></td></tr>";
    });
    unavailable(P).forEach(function (u) {
      rows += '<tr class="muted"><td>' + u[0] + "</td><td>—</td><td>—</td><td>—</td>" +
              '<td><span class="tag na" title="' + u[1] + '">n/a</span></td></tr>' +
              '<tr class="muted"><td colspan="5" style="padding-top:0;border-bottom:1px solid var(--rule);' +
              'font-size:11.5px;color:var(--ink-3)">↳ ' + u[1] + "</td></tr>";
    });
    $("estRows").innerHTML = rows;

    // step 5: the conditional family, with its own comparison
    var hasX = !!P.X;
    $("condPrompt").classList.toggle("hidden", hasX);
    $("condLive").classList.toggle("hidden", !hasX);
    if (hasX) {
      var why = {
        REG: "the outcome model is correctly specified",
        IPW: "the propensity score is correctly specified",
        DR: "<b>either</b> model is correct — hence “doubly robust”"
      };
      var cr = "";
      var uncond = R.est.filter(function (e) { return e.key === "CS"; })[0];
      if (uncond) {
        cr += '<tr class="muted"><td>None — unconditional Callaway–Sant\'Anna</td><td>' +
              fmt(uncond.value, 3) + "</td><td>" + signed(uncond.value - R.truth, 3) +
              "</td><td>trends are parallel without conditioning</td></tr>";
      }
      ["REG", "IPW", "DR"].forEach(function (k) {
        var e = R.est.filter(function (x) { return x.key === k; })[0];
        if (!e) return;
        var bias = e.value - R.truth;
        var ok = Math.abs(bias) <= 0.1 * Math.max(1, Math.abs(R.truth));
        cr += "<tr" + (k === "DR" ? ' class="truth"' : "") + '><td><span class="name">' +
              '<span class="dot" style="background:var(' + e.colour + ')"></span>' +
              e.label.replace("Conditional DiD — ", "") + "</span></td><td>" + fmt(e.value, 3) +
              '</td><td class="' + (ok ? "bias-ok" : "bias-bad") + '">' + signed(bias, 3) +
              "</td><td>" + why[k] + "</td></tr>";
      });
      $("condRows").innerHTML = cr;
      $("condNote").textContent = "true ATT " + fmt(R.truth, 3) +
        " · selection on X " + S.covSelection.toFixed(2) + " · X-driven trend " + S.covTrend.toFixed(2);
    }

    var br = "";
    if (R.bacon) {
      R.bacon.comps.slice(0, 8).forEach(function (x) {
        br += "<tr" + (x.contaminated ? ' class="muted"' : "") + "><td>" + x.label +
              (x.contaminated ? ' <span class="tag bad">contaminated</span>' : "") +
              "</td><td>" + fmt(x.w, 3) + "</td><td>" + fmt(x.beta, 3) + "</td></tr>";
      });
      br += '<tr class="truth"><td>Total weight on already-treated controls</td><td>' +
            fmt(R.bacon.badW, 3) + "</td><td>—</td></tr>";
    } else {
      br = '<tr><td colspan="3">Not defined — the decomposition assumes absorbing treatment.</td></tr>';
    }
    $("baconRows").innerHTML = br;

    var ver = [
      { k: "Implicit weights sum to", v: R.wts.sum.toFixed(12), ok: Math.abs(R.wts.sum - 1) < 1e-9 },
      { k: "Treated cells weighted negatively", v: (R.wts.shareNeg * 100).toFixed(1) + "%", ok: null },
      { k: "Negative weight mass", v: R.wts.negMass.toFixed(4), ok: null }
    ];
    if (R.bacon) ver.splice(1, 0, {
      k: "Bacon Σw·β minus TWFE", v: (R.bacon.implied - R.wts.beta).toExponential(1),
      ok: Math.abs(R.bacon.implied - R.wts.beta) < 1e-8
    });
    $("verify").innerHTML = ver.map(function (x) {
      return '<div class="vcell"><span class="k">' + x.k + '</span><span class="v' +
             (x.ok === true ? " ok" : "") + '">' + x.v + (x.ok === true ? " ✓" : "") + "</span></div>";
    }).join("");

    $("noteAdopt").textContent = P.N + " units × " + P.T + " periods · " +
      (R.hasNever ? P.gset.length + " cohorts + never-treated" : P.gset.length + " cohorts, no never-treated");
    $("noteWts").textContent = R.wts.nNeg + " of " + R.wts.w.length + " treated cells enter negatively";
    var H = R.honest;
    $("noteHonest").textContent = H ? (H.breakdown === null
      ? "robust across the whole range tested"
      : "conclusion breaks at M̄ = " + H.breakdown.toFixed(2)) : "";
  }

  function renderLegends() {
    $("legEvent").innerHTML = [["--ink", "true effect"], ["--twfe", "TWFE event study"],
      ["--cs", "Callaway–Sant'Anna"], ["--bjs", "BJS imputation"]]
      .map(function (x) { return '<span class="item"><span class="ln" style="border-color:var(' + x[0] + ')"></span>' + x[1] + "</span>"; }).join("");
    $("legBacon").innerHTML = [["--cs", "clean comparison"], ["--neg", "uses already-treated as controls"]]
      .map(function (x) { return '<span class="item"><span class="dot" style="background:var(' + x[0] + ')"></span>' + x[1] + "</span>"; }).join("");
    $("legAdopt").innerHTML = [["--sunk", "untreated"],
      [P.elig ? "--sa" : (P.design === "dose" ? "--bjs" : "--cs"), P.elig ? "treated & eligible" : "treated"]]
      .concat(P.elig ? [["--cs", "treated, not eligible"]] : [])
      .map(function (x) { return '<span class="item"><span class="dot" style="background:var(' + x[0] + ')"></span>' + x[1] + "</span>"; }).join("");
  }

  function render() {
    verdict(); renderTables(); renderLegends();
    drawAdoption(); drawEstimates(); drawEvent(); drawWeights(); drawBacon(); drawHonest();
  }

  /* ===================== controls ===================== */
  var CTL = [
    { k: "design", label: "Design", type: "select", opts: [
      ["twobytwo", "Canonical 2×2"], ["staggered", "Staggered adoption"],
      ["switching", "Switches on and off"], ["dose", "Continuous dose"], ["ddd", "Triple difference"]] },
    { k: "slope", label: "Effect growth / period", min: -1, max: 2, step: .1 },
    { k: "spread", label: "Spread across cohorts", min: 0, max: 3, step: .1 },
    { k: "neverShare", label: "Never-treated share", min: 0, max: .6, step: .05 },
    { k: "noise", label: "Noise σ", min: 0, max: 3, step: .1 },
    { k: "trend", label: "Differential trend", min: 0, max: .6, step: .05 },
    { k: "covSelection", label: "Selection on X", min: 0, max: 3, step: .25 },
    { k: "covTrend", label: "X shifts the trend", min: 0, max: 1, step: .1 },
    { k: "T", label: "Periods", min: 6, max: 16, step: 1 },
    { k: "N", label: "Units", min: 100, max: 700, step: 50 }
  ];

  function buildUI() {
    $("chips").innerHTML = PRESETS.map(function (p) {
      return '<button class="chip" data-p="' + p.id + '" aria-pressed="' + (p.id === CUR) + '">' + p.name + "</button>";
    }).join("");
    $("controls").innerHTML = CTL.map(function (c) {
      if (c.type === "select") {
        return '<div class="field"><label for="c_' + c.k + '">' + c.label + "</label>" +
          '<select id="c_' + c.k + '">' + c.opts.map(function (o) {
            return '<option value="' + o[0] + '">' + o[1] + "</option>"; }).join("") + "</select></div>";
      }
      return '<div class="field"><label for="c_' + c.k + '">' + c.label + ' <b id="v_' + c.k + '"></b></label>' +
        '<input type="range" id="c_' + c.k + '" min="' + c.min + '" max="' + c.max + '" step="' + c.step + '"></div>';
    }).join("");
    CTL.forEach(function (c) {
      var el = $("c_" + c.k);
      el.addEventListener("input", function () {
        S[c.k] = c.type === "select" ? this.value : +this.value;
        if (c.type !== "select") $("v_" + c.k).textContent = (+this.value).toFixed(c.step < 1 ? 2 : 0);
        schedule();
      });
    });
    $("chips").addEventListener("click", function (e) {
      var b = e.target.closest("button[data-p]"); if (!b) return;
      var p = PRESETS.filter(function (x) { return x.id === b.dataset.p; })[0];
      CUR = p.id; S = Object.assign({ seed: S.seed }, p.o);
      Array.prototype.forEach.call(this.querySelectorAll("button"), function (x) {
        x.setAttribute("aria-pressed", String(x === b));
      });
      $("claim").textContent = p.claim;
      syncControls(); schedule();
    });
    $("resample").addEventListener("click", function () { S.seed = (S.seed + 1) | 0; schedule(); });
    $("enableCov").addEventListener("click", function () {
      S.covSelection = 2; S.covTrend = 0.5;
      if (S.design === "switching" || S.design === "dose") S.design = "staggered";
      syncControls(); schedule();
      setTimeout(function () { $("condStep").scrollIntoView({ behavior: "smooth", block: "start" }); }, 60);
    });
  }

  function syncControls() {
    CTL.forEach(function (c) {
      var el = $("c_" + c.k); if (!el) return;
      el.value = S[c.k];
      if (c.type !== "select") $("v_" + c.k).textContent = (+S[c.k]).toFixed(c.step < 1 ? 2 : 0);
    });
  }

  var pending = null;
  function schedule() {
    if (pending) clearTimeout(pending);
    document.body.style.cursor = "progress";
    pending = setTimeout(function () {
      recompute();
      document.body.style.cursor = "";
      pending = null;
    }, 30);
  }

  var rt;
  window.addEventListener("resize", function () {
    clearTimeout(rt);
    rt = setTimeout(function () { if (R) render(); }, 120);
  });
  function themeRedraw() { if (R) render(); }
  if (window.matchMedia) {
    var mq = window.matchMedia("(prefers-color-scheme: dark)");
    (mq.addEventListener ? mq.addEventListener.bind(mq, "change") : mq.addListener.bind(mq))(themeRedraw);
  }
  new MutationObserver(themeRedraw).observe(document.documentElement,
    { attributes: true, attributeFilter: ["data-theme"] });

  buildUI();
  syncControls();
  $("claim").textContent = PRESETS.filter(function (p) { return p.id === CUR; })[0].claim;
  recompute();
})();
