/*
 * didlab.js — browser port of the Python reference engine in ../didlab/.
 *
 * This file is the single source of truth for the JS engine. web/index.html is
 * GENERATED from it by build.py; never edit the engine inside the built HTML.
 *
 * tests/test_js_port.js checks this file against the Python reference on identical
 * panels exported by tools/export_panels.py, so the two implementations are held
 * to agreement rather than assumed to agree.
 *
 * Panels are matrices of shape (N, T): arrays of Float64Array rows.
 * Cohort g[i] is the first treated period; Infinity marks never-treated.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.DIDLAB = factory();
}(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var CRIT = 1.959963984540054;

  /* ===================== rng ===================== */
  function mulberry32(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      var t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  function normals(rnd, n) {
    var out = new Float64Array(n);
    for (var i = 0; i < n; i += 2) {
      var u = Math.max(rnd(), 1e-12), v = rnd(), r = Math.sqrt(-2 * Math.log(u));
      out[i] = r * Math.cos(2 * Math.PI * v);
      if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
    }
    return out;
  }

  /* ===================== linear algebra ===================== */
  function mk(N, T) { var a = []; for (var i = 0; i < N; i++) a.push(new Float64Array(T)); return a; }

  function demean(X, N, T) {
    var ri = new Float64Array(N), ct = new Float64Array(T), tot = 0, i, t;
    for (i = 0; i < N; i++) { var s = 0; for (t = 0; t < T; t++) { s += X[i][t]; ct[t] += X[i][t]; } ri[i] = s / T; tot += s; }
    tot /= (N * T);
    for (t = 0; t < T; t++) ct[t] /= N;
    var out = mk(N, T);
    for (i = 0; i < N; i++) for (t = 0; t < T; t++) out[i][t] = X[i][t] - ri[i] - ct[t] + tot;
    return out;
  }

  /** Solve A x = b for small dense A (Gaussian elimination, partial pivoting). */
  function solve(A, b) {
    var m = b.length, i, j, k;
    var M = A.map(function (r, ri) { return Float64Array.from(r).concat ? Float64Array.from(r) : r.slice(); });
    var y = Float64Array.from(b);
    for (k = 0; k < m; k++) {
      var piv = k;
      for (i = k + 1; i < m; i++) if (Math.abs(M[i][k]) > Math.abs(M[piv][k])) piv = i;
      var tmp = M[k]; M[k] = M[piv]; M[piv] = tmp;
      var tb = y[k]; y[k] = y[piv]; y[piv] = tb;
      if (Math.abs(M[k][k]) < 1e-13) continue;
      for (i = k + 1; i < m; i++) {
        var f = M[i][k] / M[k][k];
        for (j = k; j < m; j++) M[i][j] -= f * M[k][j];
        y[i] -= f * y[k];
      }
    }
    var x = new Float64Array(m);
    for (i = m - 1; i >= 0; i--) {
      var s = y[i];
      for (j = i + 1; j < m; j++) s -= M[i][j] * x[j];
      x[i] = Math.abs(M[i][i]) < 1e-13 ? NaN : s / M[i][i];
    }
    return x;
  }

  /** Inverse of a small dense matrix, by solving against each unit vector. */
  function inv(A) {
    var m = A.length, out = [], i, j;
    for (i = 0; i < m; i++) out.push(new Float64Array(m));
    for (j = 0; j < m; j++) {
      var e = new Float64Array(m); e[j] = 1;
      var x = solve(A, e);
      for (i = 0; i < m; i++) out[i][j] = x[i];
    }
    return out;
  }

  /**
   * CR1 cluster-robust SEs for a multi-column demeaned model, clustered on units.
   * Mirrors didlab.core.cluster_se exactly so the Python and JS event studies (and
   * therefore the Honest DiD bounds built on them) are comparable.
   */
  function clusterSEmulti(cols, y, beta, keep, N, T) {
    var m = keep.length, n = y.length, i, j, l;
    if (!m) return [];
    var XtX = [], u = new Float64Array(n);
    for (j = 0; j < m; j++) XtX.push(new Float64Array(m));
    for (i = 0; i < n; i++) {
      var fit = 0;
      for (j = 0; j < m; j++) fit += beta[keep[j]] * cols[keep[j]][i];
      u[i] = y[i] - fit;
    }
    for (j = 0; j < m; j++) for (l = 0; l < m; l++) {
      var s = 0, cj = cols[keep[j]], cl = cols[keep[l]];
      for (i = 0; i < n; i++) s += cj[i] * cl[i];
      XtX[j][l] = s;
    }
    var bread = inv(XtX), meat = [];
    for (j = 0; j < m; j++) meat.push(new Float64Array(m));
    for (var g = 0; g < N; g++) {
      var sc = new Float64Array(m);
      for (var t = 0; t < T; t++) {
        var idx = g * T + t;
        for (j = 0; j < m; j++) sc[j] += cols[keep[j]][idx] * u[idx];
      }
      for (j = 0; j < m; j++) for (l = 0; l < m; l++) meat[j][l] += sc[j] * sc[l];
    }
    var adj = (N / Math.max(N - 1, 1)) * ((n - 1) / Math.max(n - m, 1));
    var se = new Array(m);
    for (j = 0; j < m; j++) {
      var v = 0;
      for (var a = 0; a < m; a++) for (var b = 0; b < m; b++) v += bread[j][a] * meat[a][b] * bread[b][j];
      se[j] = Math.sqrt(Math.max(v * adj, 0));
    }
    return se;
  }

  /** OLS on a list of column vectors; collinear columns are dropped (NaN slots). */
  function olsCols(cols, y) { return olsColsFull(cols, y).beta; }

  function olsColsFull(cols, y) {
    var k = cols.length, n = y.length, keep = [], Q = [], i, j;
    for (j = 0; j < k; j++) {
      var v = Float64Array.from(cols[j]), n0 = 0;
      for (i = 0; i < n; i++) n0 += v[i] * v[i];
      n0 = Math.sqrt(n0);
      for (var q = 0; q < Q.length; q++) {
        var d = 0, Qq = Q[q];
        for (i = 0; i < n; i++) d += Qq[i] * v[i];
        for (i = 0; i < n; i++) v[i] -= d * Qq[i];
      }
      var nv = 0; for (i = 0; i < n; i++) nv += v[i] * v[i]; nv = Math.sqrt(nv);
      if (nv > 1e-9 * Math.max(1, n0)) { for (i = 0; i < n; i++) v[i] /= nv; Q.push(v); keep.push(j); }
    }
    var m = keep.length, A = [], b = new Float64Array(m);
    for (var r = 0; r < m; r++) {
      A.push(new Float64Array(m));
      var cr = cols[keep[r]];
      for (var c = 0; c < m; c++) {
        var cc = cols[keep[c]], s = 0;
        for (i = 0; i < n; i++) s += cr[i] * cc[i];
        A[r][c] = s;
      }
      var sy = 0; for (i = 0; i < n; i++) sy += cr[i] * y[i]; b[r] = sy;
    }
    var sol = m ? solve(A, b) : [];
    var beta = new Array(k).fill(NaN);
    for (var z = 0; z < m; z++) beta[keep[z]] = sol[z];
    return { beta: beta, keep: keep };
  }

  /** Cluster-robust SE (CR1) for a single-regressor demeaned model. */
  function clusterSE1(x, y, beta, N, T) {
    var bread = 0, i, t;
    for (i = 0; i < N; i++) for (t = 0; t < T; t++) bread += x[i][t] * x[i][t];
    var meat = 0;
    for (i = 0; i < N; i++) {
      var s = 0;
      for (t = 0; t < T; t++) s += x[i][t] * (y[i][t] - beta * x[i][t]);
      meat += s * s;
    }
    var n = N * T, adj = (N / Math.max(N - 1, 1)) * ((n - 1) / Math.max(n - 1, 1));
    return Math.sqrt(Math.max(meat / (bread * bread) * adj, 0));
  }

  /** Logistic regression by IRLS. X is an array of Float64Array rows. */
  function logitIRLS(X, d) {
    var n = X.length, k = X[0].length, b = new Float64Array(k), it, i, j, l;
    for (it = 0; it < 60; it++) {
      var A = [], rhs = new Float64Array(k);
      for (j = 0; j < k; j++) A.push(new Float64Array(k));
      for (i = 0; i < n; i++) {
        var eta = 0;
        for (j = 0; j < k; j++) eta += X[i][j] * b[j];
        eta = Math.max(-30, Math.min(30, eta));
        var p = 1 / (1 + Math.exp(-eta)), W = Math.max(p * (1 - p), 1e-10);
        var z = eta + (d[i] - p) / W;
        for (j = 0; j < k; j++) {
          rhs[j] += W * X[i][j] * z;
          for (l = 0; l < k; l++) A[j][l] += W * X[i][j] * X[i][l];
        }
      }
      var nb = solve(A, rhs), delta = 0;
      for (j = 0; j < k; j++) { if (!isFinite(nb[j])) { nb[j] = b[j]; } delta = Math.max(delta, Math.abs(nb[j] - b[j])); }
      b = nb;
      if (delta < 1e-11) break;
    }
    var p = new Float64Array(n);
    for (i = 0; i < n; i++) {
      var e2 = 0;
      for (j = 0; j < k; j++) e2 += X[i][j] * b[j];
      p[i] = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, e2))));
    }
    return { beta: b, p: p };
  }

  /* ===================== data generating process ===================== */
  function makePanel(o) {
    var N = o.N, T = o.T, rnd = mulberry32((o.seed >>> 0) || 1), i, t;
    var nCov = o.nCov || 0;
    var X = null;
    if (nCov) {
      var xs = normals(rnd, N * nCov);
      X = []; for (i = 0; i < N; i++) { var row = new Float64Array(nCov); for (var c = 0; c < nCov; c++) row[c] = xs[i * nCov + c]; X.push(row); }
    }

    // cohort assignment, optionally selected on X
    var spec = o.cohorts, tot = 0;
    for (i = 0; i < spec.length; i++) tot += spec[i].share;
    var counts = [], acc = 0;
    for (i = 0; i < spec.length; i++) {
      var cnt = (i === spec.length - 1) ? N - acc : Math.floor(spec[i].share / tot * N);
      counts.push(cnt); acc += cnt;
    }
    var order = [];
    for (i = 0; i < N; i++) order.push(i);
    if (X && o.covSelection) {
      var noise = normals(rnd, N);
      var score = order.map(function (i2) {
        var s = 0; for (var c2 = 0; c2 < nCov; c2++) s += X[i2][c2];
        return { i: i2, v: s * o.covSelection + noise[i2] };
      });
      score.sort(function (a, b) { return a.v - b.v; });
      order = score.map(function (s) { return s.i; });
    } else {
      for (i = N - 1; i > 0; i--) { var j2 = Math.floor(rnd() * (i + 1)); var tm = order[i]; order[i] = order[j2]; order[j2] = tm; }
    }
    var g = new Float64Array(N), pos = 0;
    for (i = 0; i < spec.length; i++) for (var q = 0; q < counts[i]; q++) g[order[pos++]] = spec[i].g;

    // treatment path
    var D = mk(N, T), dose = new Float64Array(N).fill(1);
    if (o.design === "switching") {
      for (i = 0; i < N; i++) {
        D[i][0] = rnd() < 0.3 ? 1 : 0;
        for (t = 1; t < T; t++) D[i][t] = rnd() < 0.25 ? 1 - D[i][t - 1] : D[i][t - 1];
        var first = Infinity;
        for (t = 0; t < T; t++) if (D[i][t] > 0) { first = t; break; }
        g[i] = first;
      }
    } else {
      for (i = 0; i < N; i++) for (t = 0; t < T; t++) D[i][t] = (isFinite(g[i]) && t >= g[i]) ? 1 : 0;
    }
    if (o.design === "dose") for (i = 0; i < N; i++) { dose[i] = 0.2 + 0.8 * rnd(); for (t = 0; t < T; t++) D[i][t] *= dose[i]; }

    var elig = null;
    if (o.design === "ddd") { elig = new Float64Array(N); for (i = 0; i < N; i++) elig[i] = rnd() < 0.5 ? 1 : 0; }

    var gset = [];
    for (i = 0; i < N; i++) if (isFinite(g[i]) && gset.indexOf(g[i]) < 0) gset.push(g[i]);
    gset.sort(function (a, b) { return a - b; });

    function effect(gi, e) {
      var rank = gset.indexOf(gi), mid = (gset.length - 1) / 2;
      var spread = gset.length > 1 ? (o.spread || 0) * (rank - mid) / Math.max(mid, 1) : 0;
      return (o.base || 0) + (o.slope || 0) * e + spread;
    }
    var tau = mk(N, T);
    for (i = 0; i < N; i++) {
      if (!isFinite(g[i])) continue;
      for (t = 0; t < T; t++) if (D[i][t] > 0) {
        var e = o.design === "switching" ? 0 : t - g[i];
        tau[i][t] = effect(g[i], Math.max(e, 0)) * (o.design === "dose" ? dose[i] : 1);
      }
      if (elig && elig[i] === 0) for (t = 0; t < T; t++) tau[i][t] = 0;
    }

    var au = normals(rnd, N), lt = normals(rnd, T), ep = normals(rnd, N * T);
    var Y = mk(N, T), Y0 = mk(N, T);
    for (i = 0; i < N; i++) {
      var xsum = 0;
      if (X) for (var c3 = 0; c3 < nCov; c3++) xsum += X[i][c3];
      for (t = 0; t < T; t++) {
        var v = au[i] + 0.5 * lt[t] + ep[i * T + t] * (o.noise || 0);
        if (X && o.covTrend) v += xsum * o.covTrend * t;
        if (o.trend && isFinite(g[i])) v += o.trend * t;
        if (elig) v += 0.4 * elig[i] + 0.1 * elig[i] * t;
        Y0[i][t] = v; Y[i][t] = v + tau[i][t];
      }
    }
    return { Y: Y, D: D, g: g, tau: tau, Y0: Y0, X: X, elig: elig, N: N, T: T,
             design: o.design, gset: gset, dose: dose };
  }

  /* ===================== truth ===================== */
  function trueATT(P) {
    var s = 0, n = 0;
    for (var i = 0; i < P.N; i++) for (var t = 0; t < P.T; t++) if (P.D[i][t] > 0) { s += P.tau[i][t]; n++; }
    return n ? s / n : NaN;
  }
  function trueDynamic(P) {
    var num = {}, den = {};
    for (var i = 0; i < P.N; i++) { if (!isFinite(P.g[i])) continue;
      for (var t = P.g[i]; t < P.T; t++) { var e = t - P.g[i]; num[e] = (num[e] || 0) + P.tau[i][t]; den[e] = (den[e] || 0) + 1; } }
    var o = {}; for (var k in num) o[k] = num[k] / den[k];
    return o;
  }
  function trueSwitchEffect(P) {
    var num = 0, den = 0;
    for (var t = 1; t < P.T; t++) for (var i = 0; i < P.N; i++) {
      var p = P.D[i][t - 1], c = P.D[i][t];
      if (p === 0 && c === 1) { num += P.tau[i][t]; den++; }
      else if (p === 1 && c === 0) { num += P.tau[i][t - 1]; den++; }
    }
    return den ? num / den : NaN;
  }
  function hasNever(P) { for (var i = 0; i < P.N; i++) if (!isFinite(P.g[i])) return true; return false; }

  /* ===================== estimators ===================== */
  function twfe(P) {
    var Dt = demean(P.D, P.N, P.T), Yt = demean(P.Y, P.N, P.T), num = 0, den = 0;
    for (var i = 0; i < P.N; i++) for (var t = 0; t < P.T; t++) { num += Dt[i][t] * Yt[i][t]; den += Dt[i][t] * Dt[i][t]; }
    var beta = num / den;
    return { beta: beta, se: clusterSE1(Dt, Yt, beta, P.N, P.T), Dt: Dt, denom: den };
  }

  function did2x2(P, trRows, postCols, ctRows, useCols) {
    var s = [0, 0, 0, 0], n = [0, 0, 0, 0];
    for (var i = 0; i < P.N; i++) {
      var isT = trRows[i], isC = ctRows[i];
      if (!isT && !isC) continue;
      for (var t = 0; t < P.T; t++) {
        if (useCols && !useCols[t]) continue;
        var k = (isT ? 0 : 2) + (postCols[t] ? 0 : 1);
        s[k] += P.Y[i][t]; n[k]++;
      }
    }
    if (!n[0] || !n[1] || !n[2] || !n[3]) return NaN;
    return (s[0] / n[0] - s[1] / n[1]) - (s[2] / n[2] - s[3] / n[3]);
  }

  function eventStudy(P, lo, hi, ref) {
    ref = ref === undefined ? -1 : ref;
    var N = P.N, T = P.T, evs = [], e;
    for (e = lo; e <= hi; e++) if (e !== ref) evs.push(e);
    var cols = evs.map(function (ev) {
      var M = mk(N, T);
      for (var i = 0; i < N; i++) { if (!isFinite(P.g[i])) continue;
        for (var t = 0; t < T; t++) if (Math.max(lo, Math.min(hi, t - P.g[i])) === ev) M[i][t] = 1; }
      var Md = demean(M, N, T), f = new Float64Array(N * T);
      for (var a = 0; a < N; a++) for (var b = 0; b < T; b++) f[a * T + b] = Md[a][b];
      return f;
    });
    var Yd = demean(P.Y, N, T), y = new Float64Array(N * T);
    for (var a2 = 0; a2 < N; a2++) for (var b2 = 0; b2 < T; b2++) y[a2 * T + b2] = Yd[a2][b2];
    var fitres = olsColsFull(cols, y), beta = fitres.beta, coef = {}, se = {};
    var ses = clusterSEmulti(cols, y, beta, fitres.keep, N, T);
    evs.forEach(function (ev, j2) { coef[ev] = beta[j2]; se[ev] = NaN; });
    fitres.keep.forEach(function (j3, pos) { se[evs[j3]] = ses[pos]; });
    coef[ref] = 0; se[ref] = 0;
    return { coef: coef, se: se, ref: ref, eventTimes: evs };
  }

  function csAttGT(P, control) {
    var out = {}, i;
    P.gset.forEach(function (g) {
      if (g - 1 < 0) return;
      var rg = []; for (i = 0; i < P.N; i++) rg.push(P.g[i] === g);
      for (var t = 0; t < P.T; t++) {
        if (t === g - 1) continue;
        var rc = [];
        for (i = 0; i < P.N; i++) rc.push(control === "never" ? !isFinite(P.g[i])
                                          : (P.g[i] > Math.max(t, g - 1) && P.g[i] !== g));
        var sg = 0, sb = 0, ng = 0, sc = 0, sd = 0, nc = 0;
        for (i = 0; i < P.N; i++) {
          if (rg[i]) { sg += P.Y[i][t]; sb += P.Y[i][g - 1]; ng++; }
          if (rc[i]) { sc += P.Y[i][t]; sd += P.Y[i][g - 1]; nc++; }
        }
        if (!ng || !nc) continue;
        out[g + "|" + t] = (sg / ng - sb / ng) - (sc / nc - sd / nc);
      }
    });
    return out;
  }

  function csAggregate(P, gt) {
    var sizes = {}, i;
    P.gset.forEach(function (g) { var c = 0; for (i = 0; i < P.N; i++) if (P.g[i] === g) c++; sizes[g] = c; });
    var num = 0, den = 0, dn = {}, dd = {}, gn = {}, gd = {}, pre = [];
    for (var k in gt) {
      var p = k.split("|"), g = +p[0], t = +p[1], w = sizes[g], v = gt[k], e = t - g;
      if (!isFinite(v)) continue;
      if (t >= g) {
        num += w * v; den += w;
        dn[e] = (dn[e] || 0) + w * v; dd[e] = (dd[e] || 0) + w;
        gn[g] = (gn[g] || 0) + w * v; gd[g] = (gd[g] || 0) + w;
      } else if (t < g - 1) {
        pre.push({ g: g, t: t, e: e, v: v });
        dn[e] = (dn[e] || 0) + w * v; dd[e] = (dd[e] || 0) + w;
      }
    }
    var dyn = {}; for (var e2 in dn) dyn[e2] = dn[e2] / dd[e2];
    var byG = {}; for (var g2 in gn) byG[g2] = gn[g2] / gd[g2];
    return { overall: den ? num / den : NaN, dynamic: dyn, byCohort: byG, pretrend: pre };
  }

  function sunAbraham(P, ref) {
    ref = ref === undefined ? -1 : ref;
    var N = P.N, T = P.T, terms = [], labels = [], i;
    P.gset.forEach(function (g) {
      for (var e = -(T - 1); e < T; e++) {
        if (e === ref) continue;
        var M = mk(N, T), any = 0;
        for (i = 0; i < N; i++) { if (P.g[i] !== g) continue;
          for (var t = 0; t < T; t++) if (t - g === e) { M[i][t] = 1; any++; } }
        if (!any) continue;
        var Md = demean(M, N, T), f = new Float64Array(N * T);
        for (var a = 0; a < N; a++) for (var b = 0; b < T; b++) f[a * T + b] = Md[a][b];
        terms.push(f); labels.push([g, e]);
      }
    });
    if (!terms.length) return { catt: {}, iw: {}, overall: NaN };
    var Yd = demean(P.Y, N, T), y = new Float64Array(N * T);
    for (var a2 = 0; a2 < N; a2++) for (var b2 = 0; b2 < T; b2++) y[a2 * T + b2] = Yd[a2][b2];
    var beta = olsCols(terms, y);
    var sizes = {};
    P.gset.forEach(function (g) { var c = 0; for (i = 0; i < N; i++) if (P.g[i] === g) c++; sizes[g] = c; });
    var n = {}, d = {}, on = 0, od = 0, catt = {};
    labels.forEach(function (lab, j) {
      var g = lab[0], e = lab[1], v = beta[j];
      catt[g + "|" + e] = v;
      if (!isFinite(v) || e < 0 || g + e >= T) return;
      n[e] = (n[e] || 0) + sizes[g] * v; d[e] = (d[e] || 0) + sizes[g];
      on += sizes[g] * v; od += sizes[g];
    });
    var iw = {}; for (var e3 in n) iw[e3] = n[e3] / d[e3];
    return { catt: catt, iw: iw, overall: od ? on / od : NaN };
  }

  function feOnUntreated(P) {
    var N = P.N, T = P.T, a = new Float64Array(N), l = new Float64Array(T), i, t;
    var U = []; for (i = 0; i < N; i++) { var r = []; for (t = 0; t < T; t++) r.push(P.D[i][t] <= 0); U.push(r); }
    for (var it = 0; it < 4000; it++) {
      var delta = 0;
      for (i = 0; i < N; i++) { var s = 0, n = 0;
        for (t = 0; t < T; t++) if (U[i][t]) { s += P.Y[i][t] - l[t]; n++; }
        if (n) { var na = s / n; delta = Math.max(delta, Math.abs(na - a[i])); a[i] = na; } }
      var acc = 0, cnt = 0;
      for (t = 0; t < T; t++) { var s2 = 0, n2 = 0;
        for (i = 0; i < N; i++) if (U[i][t]) { s2 += P.Y[i][t] - a[i]; n2++; }
        if (n2) { var nl = s2 / n2; delta = Math.max(delta, Math.abs(nl - l[t])); l[t] = nl; acc += nl; cnt++; } }
      if (cnt) { var mn = acc / cnt; for (t = 0; t < T; t++) l[t] -= mn; }
      if (delta < 1e-14) break;
    }
    return { a: a, l: l };
  }

  function bjs(P) {
    var f = feOnUntreated(P), num = 0, den = 0, dn = {}, dd = {};
    for (var i = 0; i < P.N; i++) for (var t = 0; t < P.T; t++) if (P.D[i][t] > 0) {
      var r = P.Y[i][t] - f.a[i] - f.l[t];
      num += r; den++;
      if (isFinite(P.g[i])) { var e = t - P.g[i]; dn[e] = (dn[e] || 0) + r; dd[e] = (dd[e] || 0) + 1; }
    }
    var dyn = {}; for (var e2 in dn) dyn[e2] = dn[e2] / dd[e2];
    return { overall: den ? num / den : NaN, dynamic: dyn };
  }

  function gardner(P) {
    var f = feOnUntreated(P), n = P.N * P.T;
    var resid = new Float64Array(n), d = new Float64Array(n), one = new Float64Array(n).fill(1);
    for (var i = 0; i < P.N; i++) for (var t = 0; t < P.T; t++) {
      resid[i * P.T + t] = P.Y[i][t] - f.a[i] - f.l[t];
      d[i * P.T + t] = P.D[i][t] > 0 ? 1 : 0;
    }
    var b = olsCols([one, d], resid);
    return { overall: b[1] };
  }

  function etwfe(P) {
    var N = P.N, T = P.T, terms = [], labels = [], i;
    P.gset.forEach(function (g) {
      for (var t = g; t < T; t++) {
        var M = mk(N, T), any = 0;
        for (i = 0; i < N; i++) if (P.g[i] === g) { M[i][t] = 1; any++; }
        if (!any) continue;
        var Md = demean(M, N, T), f = new Float64Array(N * T);
        for (var a = 0; a < N; a++) for (var b = 0; b < T; b++) f[a * T + b] = Md[a][b];
        terms.push(f); labels.push([g, t]);
      }
    });
    if (!terms.length) return { overall: NaN, attgt: {} };
    var Yd = demean(P.Y, N, T), y = new Float64Array(N * T);
    for (var a2 = 0; a2 < N; a2++) for (var b2 = 0; b2 < T; b2++) y[a2 * T + b2] = Yd[a2][b2];
    var beta = olsCols(terms, y), sizes = {}, attgt = {};
    P.gset.forEach(function (g) { var c = 0; for (i = 0; i < N; i++) if (P.g[i] === g) c++; sizes[g] = c; });
    var num = 0, den = 0;
    labels.forEach(function (lab, j) {
      attgt[lab[0] + "|" + lab[1]] = beta[j];
      if (isFinite(beta[j])) { num += sizes[lab[0]] * beta[j]; den += sizes[lab[0]]; }
    });
    return { overall: den ? num / den : NaN, attgt: attgt };
  }

  function stacked(P, window) {
    if (!hasNever(P)) return { overall: NaN, note: "needs never-treated controls" };
    var never = [], i;
    for (i = 0; i < P.N; i++) never.push(!isFinite(P.g[i]));
    var num = 0, den = 0;
    P.gset.forEach(function (g) {
      var lo = window == null ? 0 : Math.max(0, g - window);
      var hi = window == null ? P.T - 1 : Math.min(P.T - 1, g + window);
      if (lo >= g || hi < g) return;
      var cols = [], post = [], rg = [], ng = 0;
      for (var t = 0; t < P.T; t++) { cols.push(t >= lo && t <= hi); post.push(t >= g); }
      for (i = 0; i < P.N; i++) { rg.push(P.g[i] === g); if (P.g[i] === g) ng++; }
      var b = did2x2(P, rg, post, never, cols);
      if (isFinite(b)) { var w = ng * (hi - g + 1); num += w * b; den += w; }
    });
    return { overall: den ? num / den : NaN };
  }

  function didM(P) {
    var num = 0, den = 0;
    for (var t = 1; t < P.T; t++) {
      var In = [], S0 = [], Out = [], S1 = [];
      for (var i = 0; i < P.N; i++) {
        var p = P.D[i][t - 1], c = P.D[i][t], dy = P.Y[i][t] - P.Y[i][t - 1];
        if (p === 0 && c === 1) In.push(dy); else if (p === 0 && c === 0) S0.push(dy);
        else if (p === 1 && c === 0) Out.push(dy); else if (p === 1 && c === 1) S1.push(dy);
      }
      var mean = function (x) { var s = 0; for (var q = 0; q < x.length; q++) s += x[q]; return s / x.length; };
      if (In.length && S0.length) { num += In.length * (mean(In) - mean(S0)); den += In.length; }
      if (Out.length && S1.length) { num += Out.length * (mean(S1) - mean(Out)); den += Out.length; }
    }
    return { didM: den ? num / den : NaN };
  }

  function ddd2x2(P) {
    if (!P.elig) return { ddd: NaN };
    var g0 = P.gset[0], post = [], i;
    for (var t = 0; t < P.T; t++) post.push(t >= g0);
    function sub(flag) {
      var tr = [], ct = [];
      for (i = 0; i < P.N; i++) { var inS = P.elig[i] === flag; tr.push(inS && isFinite(P.g[i])); ct.push(inS && !isFinite(P.g[i])); }
      return did2x2(P, tr, post, ct, null);
    }
    var d1 = sub(1), d0 = sub(0);
    return { ddd: d1 - d0, eligible: d1, ineligible: d0 };
  }

  function changesInChanges(P) {
    var g0 = P.gset[0], trPre = [], trPost = [], ctPre = [], ctPost = [];
    for (var i = 0; i < P.N; i++) {
      var tr = isFinite(P.g[i]);
      for (var t = 0; t < P.T; t++) {
        var arr = tr ? (t < g0 ? trPre : trPost) : (t < g0 ? ctPre : ctPost);
        arr.push(P.Y[i][t]);
      }
    }
    if (!trPre.length || !trPost.length || !ctPre.length || !ctPost.length) return { att: NaN };
    var sPre = ctPre.slice().sort(function (a, b) { return a - b; });
    var sPost = ctPost.slice().sort(function (a, b) { return a - b; });
    function quantile(sorted, p) {
      var idx = p * (sorted.length - 1), lo = Math.floor(idx), hi = Math.ceil(idx);
      return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
    }
    var m = 0;
    for (var k = 0; k < trPre.length; k++) {
      var y = trPre[k], c = 0, l = 0, h = sPre.length;
      while (l < h) { var mid = (l + h) >> 1; if (sPre[mid] <= y) l = mid + 1; else h = mid; }
      c = l / sPre.length;
      m += quantile(sPost, Math.min(Math.max(c, 1e-9), 1 - 1e-9));
    }
    m /= trPre.length;
    var mp = 0; for (var q = 0; q < trPost.length; q++) mp += trPost[q]; mp /= trPost.length;
    return { att: mp - m, counterfactual: m };
  }

  /* ---- conditional DiD (Sant'Anna-Zhao) ---- */
  function drdid2period(dY, d, X, method) {
    var n = d.length, i, j;
    var k = X ? X[0].length : 0;
    var Xd = [];
    for (i = 0; i < n; i++) {
      var row = new Float64Array(k + 1); row[0] = 1;
      for (j = 0; j < k; j++) row[j + 1] = X[i][j];
      Xd.push(row);
    }
    var m = new Float64Array(n);
    if (method === "reg" || method === "dr") {
      var cIdx = []; for (i = 0; i < n; i++) if (d[i] === 0) cIdx.push(i);
      if (cIdx.length > k + 1) {
        var cols = [];
        for (j = 0; j <= k; j++) { var col = new Float64Array(cIdx.length);
          for (i = 0; i < cIdx.length; i++) col[i] = Xd[cIdx[i]][j]; cols.push(col); }
        var yv = new Float64Array(cIdx.length);
        for (i = 0; i < cIdx.length; i++) yv[i] = dY[cIdx[i]];
        var coef = olsCols(cols, yv);
        for (i = 0; i < n; i++) { var s = 0; for (j = 0; j <= k; j++) if (isFinite(coef[j])) s += coef[j] * Xd[i][j]; m[i] = s; }
      }
    }
    var dbar = 0; for (i = 0; i < n; i++) dbar += d[i]; dbar /= n;
    if (method === "reg") {
      var a = 0, b = 0, nt = 0;
      for (i = 0; i < n; i++) if (d[i] === 1) { a += dY[i]; b += m[i]; nt++; }
      return nt ? (a - b) / nt : NaN;
    }
    var ps = logitIRLS(Xd, d).p;
    var w1 = new Float64Array(n), w0 = new Float64Array(n), w0s = 0;
    for (i = 0; i < n; i++) {
      var p = Math.min(Math.max(ps[i], 1e-6), 1 - 1e-6);
      w1[i] = d[i] / dbar;
      w0[i] = (1 - d[i]) * p / (1 - p);
      w0s += w0[i];
    }
    if (w0s <= 0) return NaN;
    for (i = 0; i < n; i++) w0[i] = w0[i] / (w0s / n);
    var t1 = 0, t0 = 0;
    for (i = 0; i < n; i++) {
      var r = method === "ipw" ? dY[i] : dY[i] - m[i];
      t1 += w1[i] * r; t0 += w0[i] * r;
    }
    return (t1 - t0) / n;
  }

  function csConditional(P, method, control) {
    control = control || "never";
    var out = {}, i;
    P.gset.forEach(function (g) {
      if (g - 1 < 0) return;
      for (var t = 0; t < P.T; t++) {
        if (t === g - 1) continue;
        var idx = [], d = [];
        for (i = 0; i < P.N; i++) {
          var isG = P.g[i] === g;
          var isC = control === "never" ? !isFinite(P.g[i]) : (P.g[i] > Math.max(t, g - 1) && P.g[i] !== g);
          if (isG || isC) { idx.push(i); d.push(isG ? 1 : 0); }
        }
        if (!idx.length) continue;
        var nT = 0, nC = 0;
        for (i = 0; i < d.length; i++) d[i] === 1 ? nT++ : nC++;
        if (!nT || !nC) continue;
        var dY = new Float64Array(idx.length), Xs = P.X ? [] : null;
        for (i = 0; i < idx.length; i++) {
          dY[i] = P.Y[idx[i]][t] - P.Y[idx[i]][g - 1];
          if (Xs) Xs.push(P.X[idx[i]]);
        }
        out[g + "|" + t] = drdid2period(dY, Float64Array.from(d), Xs, method);
      }
    });
    return out;
  }

  /* ===================== diagnostics ===================== */
  function dcdhWeights(P) {
    // beta = sum(w * tau/D) with w = Dtilde*D/sum(Dtilde^2). The D factor is
    // invisible for binary treatment but essential for a continuous dose.
    var r = twfe(P), w = [], neg = 0, negMass = 0, sum = 0, implied = 0;
    for (var i = 0; i < P.N; i++) for (var t = 0; t < P.T; t++) if (P.D[i][t] > 0) {
      var wi = r.Dt[i][t] * P.D[i][t] / r.denom;
      w.push(wi); sum += wi; implied += wi * (P.tau[i][t] / P.D[i][t]);
      if (wi < 0) { neg++; negMass += wi; }
    }
    return { w: w, sum: sum, nNeg: neg, shareNeg: w.length ? neg / w.length : 0,
             negMass: negMass, implied: implied, beta: r.beta };
  }

  function bacon(P) {
    if (P.design === "switching" || P.design === "dose") return null;
    var T = P.T, N = P.N, gs = P.gset.slice(), comps = [], i;
    var never = [], nU = 0;
    for (i = 0; i < N; i++) { var nv = !isFinite(P.g[i]); never.push(nv); if (nv) nU++; }
    nU /= N;
    var nk = {}, Db = {};
    gs.forEach(function (k) { var c = 0; for (i = 0; i < N; i++) if (P.g[i] === k) c++; nk[k] = c / N; Db[k] = (T - k) / T; });
    var rowsOf = function (k) { var r = []; for (i = 0; i < N; i++) r.push(P.g[i] === k); return r; };
    var postOf = function (k) { var p = []; for (var t = 0; t < T; t++) p.push(t >= k); return p; };

    gs.forEach(function (k) {
      if (nU > 0) {
        var np = nk[k] + nU, nb = nk[k] / np;
        comps.push({ kind: "clean", label: "cohort " + k + " vs never treated",
                     beta: did2x2(P, rowsOf(k), postOf(k), never, null),
                     raw: np * np * nb * (1 - nb) * Db[k] * (1 - Db[k]), contaminated: false });
      }
    });
    for (var a = 0; a < gs.length; a++) for (var b = a + 1; b < gs.length; b++) {
      var k = gs[a], l = gs[b], np = nk[k] + nk[l], nb = nk[k] / np;
      var cA = [], cB = [];
      for (var t = 0; t < T; t++) { cA.push(t < l); cB.push(t >= k); }
      comps.push({ kind: "clean", label: "cohort " + k + " vs not-yet-treated " + l,
                   beta: did2x2(P, rowsOf(k), postOf(k), rowsOf(l), cA),
                   raw: np * np * nb * (1 - nb) * (Db[k] - Db[l]) * (1 - Db[k]), contaminated: false });
      comps.push({ kind: "contaminated", label: "cohort " + l + " vs ALREADY-treated " + k,
                   beta: did2x2(P, rowsOf(l), postOf(l), rowsOf(k), cB),
                   raw: np * np * nb * (1 - nb) * Db[l] * (Db[k] - Db[l]), contaminated: true });
    }
    var tot = 0; comps.forEach(function (c) { tot += c.raw; });
    var implied = 0, badW = 0, sumW = 0;
    comps.forEach(function (c) { c.w = c.raw / tot; sumW += c.w; if (isFinite(c.beta)) implied += c.w * c.beta; if (c.contaminated) badW += c.w; });
    comps.sort(function (x, y) { return y.w - x.w; });
    return { comps: comps, implied: implied, sumW: sumW, badW: badW };
  }

  function honestDid(coef, se, restriction, Mgrid) {
    restriction = restriction || "RM";
    var keys = Object.keys(coef).map(Number).sort(function (a, b) { return a - b; });
    var ref = -1;
    var pre = keys.filter(function (e) { return e < ref; });
    var post = keys.filter(function (e) { return e >= 0; });
    if (!post.length) return null;
    if (!Mgrid) { Mgrid = []; for (var m = 0; m <= 3.0001; m += 0.05) Mgrid.push(+m.toFixed(4)); }
    var seq = pre.concat([ref]), diffs = [];
    for (var i = 0; i < seq.length - 1; i++) diffs.push(Math.abs((coef[seq[i + 1]] || 0) - (coef[seq[i]] || 0)));
    var maxPre = diffs.length ? Math.max.apply(null, diffs) : 0;
    var slope = pre.length ? (coef[ref] - coef[pre[pre.length - 1]]) : 0;
    var bounds = {};
    post.forEach(function (e) {
      var h = e - ref;
      bounds[e] = Mgrid.map(function (M) {
        var bias = restriction === "RM" ? h * M * maxPre : M * h * (h + 1) / 2;
        var centre = restriction === "RM" ? coef[e] : coef[e] - slope * h;
        var s = se[e] || 0;
        return { M: M, lo: centre - bias - CRIT * s, hi: centre + bias + CRIT * s,
                 idLo: centre - bias, idHi: centre + bias };
      });
    });
    var first = post[0], breakdown = null;
    for (var j = 0; j < bounds[first].length; j++) {
      var r = bounds[first][j];
      if (r.lo <= 0 && 0 <= r.hi) { breakdown = r.M; break; }
    }
    return { bounds: bounds, breakdown: breakdown, maxPre: maxPre, post: post, pre: pre,
             restriction: restriction, grid: Mgrid };
  }

  function permutationTest(P, fn, nPerm, seed) {
    nPerm = nPerm || 150;
    var rnd = mulberry32(seed || 4242), obs = fn(P), nul = [];
    for (var b = 0; b < nPerm; b++) {
      var idx = []; for (var i = 0; i < P.N; i++) idx.push(i);
      for (i = P.N - 1; i > 0; i--) { var j = Math.floor(rnd() * (i + 1)); var t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
      var gp = new Float64Array(P.N), Dp = mk(P.N, P.T);
      for (i = 0; i < P.N; i++) { gp[i] = P.g[idx[i]];
        for (var tt = 0; tt < P.T; tt++) Dp[i][tt] = (isFinite(gp[i]) && tt >= gp[i]) ? 1 : 0; }
      var gs = []; for (i = 0; i < P.N; i++) if (isFinite(gp[i]) && gs.indexOf(gp[i]) < 0) gs.push(gp[i]);
      gs.sort(function (x, y) { return x - y; });
      var v = fn({ Y: P.Y, D: Dp, g: gp, tau: P.tau, Y0: P.Y0, X: P.X, elig: P.elig,
                   N: P.N, T: P.T, design: P.design, gset: gs, dose: P.dose });
      if (isFinite(v)) nul.push(v);
    }
    var ge = 0; nul.forEach(function (v) { if (Math.abs(v) >= Math.abs(obs)) ge++; });
    return { observed: obs, p: nul.length ? ge / nul.length : NaN, nul: nul };
  }

  return {
    mulberry32: mulberry32, normals: normals, mk: mk, demean: demean, solve: solve,
    olsCols: olsCols, olsColsFull: olsColsFull, clusterSEmulti: clusterSEmulti,
    logitIRLS: logitIRLS, makePanel: makePanel,
    trueATT: trueATT, trueDynamic: trueDynamic, trueSwitchEffect: trueSwitchEffect, hasNever: hasNever,
    twfe: twfe, did2x2: did2x2, eventStudy: eventStudy, csAttGT: csAttGT, csAggregate: csAggregate,
    sunAbraham: sunAbraham, bjs: bjs, gardner: gardner, etwfe: etwfe, stacked: stacked,
    didM: didM, ddd2x2: ddd2x2, changesInChanges: changesInChanges,
    drdid2period: drdid2period, csConditional: csConditional,
    dcdhWeights: dcdhWeights, bacon: bacon, honestDid: honestDid, permutationTest: permutationTest,
    CRIT: CRIT
  };
}));
