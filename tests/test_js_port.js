/*
 * Cross-implementation check: web/didlab.js must reproduce the Python reference in
 * didlab/ on IDENTICAL data. Two independent implementations held to agreement is
 * a much stronger guarantee than either one looking plausible alone.
 *
 *   python tools/export_panels.py
 *   node tests/test_js_port.js
 */
const fs = require('fs');
const path = require('path');
const D = require(path.join(__dirname, '..', 'web', 'didlab.js'));
const cases = JSON.parse(fs.readFileSync(path.join(__dirname, 'panels.json'), 'utf8'));
const SENT = 1e9;

let pass = 0, fail = 0;
const fails = [];
function ck(label, got, want, tol) {
  // null means Python returned a non-finite value: a real answer (e.g. stacked DiD
  // is undefined without never-treated controls). The JS side must agree it is
  // undefined rather than invent a number.
  const ok = want === null || want === undefined
    ? !Number.isFinite(got)
    : Number.isFinite(got) && Math.abs(got - want) <= tol;
  if (ok) pass++; else { fail++; fails.push(`${label}: js ${got} vs py ${want}`); }
  const shown = want === null || want === undefined ? '   both undefined' : `py ${fmt(want)}`;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${label.padEnd(46)} js ${fmt(got)}  ${shown}`);
}
const fmt = (v) => (Number.isFinite(v) ? v.toFixed(9).padStart(14) : String(v).padStart(14));
const worst = (a, b) => {
  let w = 0;
  for (const k in b) if (a[k] !== undefined && Number.isFinite(a[k])) w = Math.max(w, Math.abs(a[k] - b[k]));
  return w;
};

for (const c of cases) {
  const P = {
    N: c.N, T: c.T, design: c.design,
    Y: c.Y.map(r => Float64Array.from(r)),
    D: c.D.map(r => Float64Array.from(r)),
    tau: c.tau.map(r => Float64Array.from(r)),
    g: Float64Array.from(c.g.map(v => (v >= SENT ? Infinity : v))),
    X: c.X ? c.X.map(r => Float64Array.from(r)) : null,
    elig: c.elig ? Float64Array.from(c.elig) : null,
    dose: new Float64Array(c.N).fill(1)
  };
  P.gset = [...new Set([...P.g].filter(Number.isFinite))].sort((a, b) => a - b);
  const E = c.expected;
  console.log(`\n--- ${c.name}  (N=${c.N}, T=${c.T}, ${c.design}${c.X ? ', +covariates' : ''})`);

  ck('TWFE', D.twfe(P).beta, E.twfe, 1e-9);
  const w = D.dcdhWeights(P);
  ck('dCDH weights sum to 1', w.sum, E.dcdh_sum, 1e-12);
  ck('dCDH implied beta', w.implied, E.dcdh_implied, 1e-9);
  ck('dCDH negative-weight count', w.nNeg, E.dcdh_nneg, 0);
  ck('true ATT', D.trueATT(P), E.true_att, 1e-12);

  if (E.bacon_implied !== undefined) {
    const b = D.bacon(P);
    ck('Bacon weights sum to 1', b.sumW, E.bacon_sumw, 1e-12);
    ck('Bacon implied beta', b.implied, E.bacon_implied, 1e-9);
    ck('Bacon weight on contaminated', b.badW, E.bacon_badw, 1e-9);

    const hasNever = D.hasNever(P);
    const agg = D.csAggregate(P, D.csAttGT(P, hasNever ? 'never' : 'notyet'));
    ck('CS overall', agg.overall, E.cs_overall, 1e-9);
    ck('CS dynamic path (worst)', worst(agg.dynamic, E.cs_dyn), 0, 1e-9);
    ck('Sun-Abraham overall', D.sunAbraham(P).overall, E.sa_overall, 1e-8);
    ck('BJS overall', D.bjs(P).overall, E.bjs_overall, 1e-8);
    ck('Gardner two-stage', D.gardner(P).overall, E.gardner, 1e-8);
    ck('Wooldridge ETWFE', D.etwfe(P).overall, E.etwfe, 1e-8);
    ck('Stacked DiD', D.stacked(P).overall, E.stacked, 1e-8);

    const es = D.eventStudy(P, c.es_window[0], c.es_window[1]);
    ck('Event-study coefficients (worst)', worst(es.coef, E.es_coef), 0, 1e-8);
    ck('Event-study cluster SEs (worst)', worst(es.se, E.es_se), 0, 1e-8);

    const grid = []; for (let m = 0; m <= 3.0001; m += 0.05) grid.push(+m.toFixed(4));
    const h = D.honestDid(es.coef, es.se, 'RM', grid);
    ck('Honest DiD max pre-violation', h.maxPre, E.honest_maxpre, 1e-9);
    ck('Honest DiD breakdown Mbar', h.breakdown === null ? -1 : h.breakdown,
       E.honest_breakdown, 1e-9);
    const at1 = h.bounds[h.post[0]].find(r => Math.abs(r.M - 1.0) < 1e-9);
    ck('Honest DiD lower bound at Mbar=1', at1.lo, E.honest_lo_at_1, 1e-8);
  }
  if (E.did_m !== undefined) {
    ck('DID_M', D.didM(P).didM, E.did_m, 1e-9);
    ck('true switching effect', D.trueSwitchEffect(P), E.true_switch, 1e-12);
  }
  if (E.ddd !== undefined) ck('DDD (2x2)', D.ddd2x2(P).ddd, E.ddd, 1e-9);
  if (E.cic !== undefined) ck('Changes-in-changes', D.changesInChanges(P).att, E.cic, 1e-6);
  if (E.cond_dr !== undefined) {
    for (const m of ['reg', 'ipw', 'dr']) {
      ck(`Conditional CS (${m})`, D.csAggregate(P, D.csConditional(P, m, 'never')).overall,
         E['cond_' + m], 1e-7);
    }
  }
}

console.log(`\nRESULT: ${pass} passed, ${fail} failed`);
if (fails.length) { console.log('\nFailures:'); fails.forEach(f => console.log('  ' + f)); }
process.exit(fail ? 1 : 0);
