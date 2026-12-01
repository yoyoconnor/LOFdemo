/*
 * lof.js — Local Outlier Factor, written from scratch for this project.
 *
 * Implements the algorithm of Breunig et al. (SIGMOD 2000) exactly as Section IV
 * of our paper describes it, in two modes:
 *
 *   fit(reference, k)      Steps 1–3 on a reference set of normal behaviour:
 *                          k nearest neighbours, k-distance, reachability
 *                          distance and local reachability density (lrd).
 *   score(model, q)        Novelty mode: scores an unseen point q against the
 *                          fixed reference. q is never added to the reference.
 *   batchScores(model)     Batch mode: the LOF of every reference point against
 *                          the others (used for the paper's worked example).
 *
 * Neighbour search is brute force (O(n^2 m) to fit, O(n m) per query), the same
 * as scikit-learn's LocalOutlierFactor(algorithm="brute"). Neighbour sets keep
 * exactly k points; ties at the k-distance are broken by reference index, which
 * is also what scikit-learn does. See README "Implementation notes".
 *
 * No dependencies. Works in the browser (window.LOF) and in Node (require).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.LOF = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // Guard added to the mean reachability distance before inverting it, so that
  // duplicate points (mean reach-dist = 0) give a huge but finite density.
  // scikit-learn uses the same constant, which keeps the two implementations
  // numerically comparable.
  const EPS = 1e-10;

  /** Euclidean distance between two equal-length numeric arrays. */
  function euclidean(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
    return Math.sqrt(s);
  }

  /**
   * Brute-force k nearest neighbours of q among `points`.
   * `skip` is an index to exclude (the point itself when fitting), or -1.
   * Returns [{ index, dist }] sorted by distance, then index.
   */
  function kNearest(points, q, k, skip) {
    const cand = [];
    for (let j = 0; j < points.length; j++) {
      if (j === skip) continue;
      cand.push({ index: j, dist: euclidean(q, points[j]) });
    }
    cand.sort((a, b) => a.dist - b.dist || a.index - b.index);
    return cand.slice(0, k);
  }

  function checkPoints(points, name) {
    if (!Array.isArray(points) || points.length === 0) throw new TypeError(`${name} must be a non-empty array of points`);
    const m = points[0].length;
    for (const p of points) {
      if (!p || p.length !== m) throw new TypeError(`every point in ${name} must have ${m} features`);
      for (const v of p) if (!Number.isFinite(v)) throw new TypeError(`${name} contains a non-finite value`);
    }
    return m;
  }

  /**
   * Fit LOF on a reference set (novelty mode, Steps 1–3 of Section IV).
   * @param {number[][]} reference  n points × m features, assumed normal
   * @param {number} k              neighbourhood size, 1 ≤ k < n
   */
  function fit(reference, k) {
    const m = checkPoints(reference, 'reference');
    const n = reference.length;
    if (!Number.isInteger(k) || k < 1 || k >= n) throw new RangeError(`k must be an integer from 1 to ${n - 1}`);

    // Step 1: k nearest neighbours of every point (excluding itself) and its k-distance.
    const neighbors = new Array(n);
    const kDistance = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const nb = kNearest(reference, reference[i], k, i);
      neighbors[i] = nb;
      kDistance[i] = nb[k - 1].dist;
    }

    // Steps 2–3: reach-dist_k(p, o) = max{k-distance(o), d(p, o)};
    // lrd_k(p) = 1 / mean of those reachability distances.
    // Step 2 must finish for every point first, because it uses the
    // neighbours' k-distances from Step 1.
    const lrd = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (const { index: o, dist } of neighbors[i]) sum += Math.max(kDistance[o], dist);
      lrd[i] = 1 / (sum / k + EPS);
    }

    return { reference, k, dims: m, neighbors, kDistance, lrd };
  }

  /**
   * Score an unseen point against a fitted reference (novelty mode, Step 4).
   * Returns the LOF and every intermediate value, so a caller can explain it.
   */
  function score(model, q) {
    if (!q || q.length !== model.dims) throw new TypeError(`query must have ${model.dims} features`);
    const { reference, k, kDistance, lrd } = model;
    const nb = kNearest(reference, q, k, -1);
    let reachSum = 0, lrdSum = 0;
    const reachDistances = new Array(k);
    nb.forEach(({ index: o, dist }, i) => {
      const r = Math.max(kDistance[o], dist);
      reachDistances[i] = r;
      reachSum += r;
      lrdSum += lrd[o];
    });
    const lrdQ = 1 / (reachSum / k + EPS);
    const meanNeighborLrd = lrdSum / k;
    return {
      lof: meanNeighborLrd / lrdQ,
      lrd: lrdQ,
      meanNeighborLrd,
      kDistance: nb[k - 1].dist,
      neighbors: nb.map(x => x.index),
      neighborDistances: nb.map(x => x.dist),
      reachDistances,
    };
  }

  /** Batch mode: LOF of every reference point, each compared with the others. */
  function batchScores(model) {
    const { neighbors, lrd, k } = model;
    const out = new Float64Array(lrd.length);
    for (let i = 0; i < lrd.length; i++) {
      let s = 0;
      for (const { index: o } of neighbors[i]) s += lrd[o];
      out[i] = (s / k) / lrd[i];
    }
    return out;
  }

  /**
   * Baseline used for comparison: a global k-NN distance detector that flags q
   * when its k-distance exceeds the given quantile of the reference k-distances.
   */
  function globalKnnThreshold(model, quantile = 0.98) {
    const s = Array.from(model.kDistance).sort((a, b) => a - b);
    return s[Math.floor(quantile * (s.length - 1))];
  }

  return { fit, score, batchScores, globalKnnThreshold, kNearest, euclidean, EPS };
});
