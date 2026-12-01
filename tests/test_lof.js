/*
 * Unit tests for src/lof.js and the demo scenario.
 * Run with:  node --test tests/      (Node 18 or newer; no packages needed)
 */
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const LOF = require(path.join(__dirname, '..', 'src', 'lof.js'));
const S = require(path.join(__dirname, '..', 'src', 'scenario.js'));

const close = (a, b, tol = 1e-9, msg) => assert.ok(Math.abs(a - b) <= tol, msg || `expected ${b}, got ${a}`);

// ---------------------------------------------------------------------------
// 1. The paper's worked numerical example (Section IV-D, Table II)
// ---------------------------------------------------------------------------
test('worked example: unit square plus P = (3, 0), k = 2', () => {
  const pts = [[0, 0], [1, 0], [0, 1], [1, 1], [3, 0]]; // A B C D P
  const m = LOF.fit(pts, 2);
  const lof = LOF.batchScores(m);
  const s5 = Math.sqrt(5);

  // Step 1: every corner has 2-distance 1; P's neighbours are B and D, 2-distance √5
  for (let i = 0; i < 4; i++) close(m.kDistance[i], 1);
  close(m.kDistance[4], s5);
  assert.deepEqual(m.neighbors[4].map(n => n.index).sort(), [1, 3]);

  // Step 3: corners have lrd 1; lrd(P) = 2 / (2 + √5) ≈ 0.472
  for (let i = 0; i < 4; i++) close(m.lrd[i], 1, 1e-8);
  close(m.lrd[4], 2 / (2 + s5), 1e-8);

  // Step 4: corners score exactly 1; LOF(P) = (2 + √5) / 2 ≈ 2.118
  for (let i = 0; i < 4; i++) close(lof[i], 1, 1e-8);
  close(lof[4], (2 + s5) / 2, 1e-8);
});

// ---------------------------------------------------------------------------
// 2. The paper's Fig. 2 layout (Section IV-E), batch mode, k = 4
// ---------------------------------------------------------------------------
test('Fig. 2: p next to a dense cluster scores 1.92, q in the sparse cluster 0.92', () => {
  const sparse = [], dense = [];
  for (let i = 0; i < 5; i++) for (let j = 0; j < 4; j++) sparse.push([i * 0.8, j * 0.8]);       // 5×4 grid, spacing 0.80
  for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) dense.push([8 + i * 0.24, j * 0.24]);  // 5×5 grid, spacing 0.24
  const p = [8 + 4 * 0.24 + 0.6, 2 * 0.24];   // 0.60 beyond the rightmost point of the centre row
  const pts = [...sparse, ...dense, p];
  const lof = LOF.batchScores(LOF.fit(pts, 4));
  const q = sparse.findIndex(([x, y]) => Math.abs(x - 1.6) < 1e-9 && Math.abs(y - 0.8) < 1e-9);

  assert.equal(lof[pts.length - 1].toFixed(2), '1.92');
  assert.equal(lof[q].toFixed(2), '0.92');
  const maxCluster = Math.max(...Array.from(lof).slice(0, -1));
  assert.ok(maxCluster <= 1.16, `no cluster point should exceed 1.16, max was ${maxCluster}`);
});

// ---------------------------------------------------------------------------
// 3. Properties that must hold for any correct LOF
// ---------------------------------------------------------------------------
test('points inside a uniform grid score about 1', () => {
  const pts = [];
  for (let i = 0; i < 12; i++) for (let j = 0; j < 12; j++) pts.push([i, j]);
  const lof = LOF.batchScores(LOF.fit(pts, 4));
  for (let i = 3; i < 9; i++) for (let j = 3; j < 9; j++) close(lof[i * 12 + j], 1, 1e-8);
});

test('LOF is unchanged by scaling and shifting every feature together', () => {
  const ref = S.makeReference(7).points;
  const q = [2.7, 0.4, 2.4];
  const base = LOF.score(LOF.fit(ref, 10), q).lof;
  const tf = p => p.map(v => v * 3.7 - 11);
  const moved = LOF.score(LOF.fit(ref.map(tf), 10), tf(q)).lof;
  close(moved, base, 1e-9);
});

test('novelty mode never changes the fitted reference', () => {
  const ref = S.makeReference(7);
  const m = LOF.fit(ref.points, 10);
  const lrdBefore = Array.from(m.lrd), kdBefore = Array.from(m.kDistance);
  const first = LOF.score(m, [-4.6, -1.6, -2.2]).lof;
  for (let i = 0; i < 50; i++) LOF.score(m, [-4.6, -1.6 + i * 0.01, -2.2]);   // a burst of similar points
  assert.deepEqual(Array.from(m.lrd), lrdBefore);
  assert.deepEqual(Array.from(m.kDistance), kdBefore);
  assert.equal(LOF.score(m, [-4.6, -1.6, -2.2]).lof, first);
});

test('score() returns the parts of the LOF ratio consistently', () => {
  const ref = S.makeReference(7);
  const m = LOF.fit(ref.points, 10);
  const r = LOF.score(m, [2.25, -0.35, 2.2]);
  assert.equal(r.neighbors.length, 10);
  close(r.lof, r.meanNeighborLrd / r.lrd, 1e-12);
  close(r.kDistance, Math.max(...r.neighborDistances), 1e-12);
  r.reachDistances.forEach((d, i) => close(d, Math.max(m.kDistance[r.neighbors[i]], r.neighborDistances[i]), 1e-12));
});

test('duplicate points give a finite score', () => {
  const pts = [[0, 0], [0, 0], [0, 0], [1, 1], [2, 2]];
  const lof = LOF.batchScores(LOF.fit(pts, 2));
  lof.forEach(v => assert.ok(Number.isFinite(v)));
});

test('bad input is rejected with a clear error', () => {
  assert.throws(() => LOF.fit([[0, 0], [1, 1]], 2), /k must be an integer from 1 to 1/);
  assert.throws(() => LOF.fit([[0, 0], [1]], 1), /must have 2 features/);
  assert.throws(() => LOF.fit([[0, NaN], [1, 1]], 1), /non-finite/);
  assert.throws(() => LOF.score(LOF.fit([[0, 0], [1, 1], [2, 2]], 1), [1]), /query must have 2 features/);
});

// ---------------------------------------------------------------------------
// 4. The demo scenario: the outcomes the video describes
// ---------------------------------------------------------------------------
test('same seed, same reference and scores', () => {
  const a = S.makeReference(7), b = S.makeReference(7);
  assert.deepEqual(a.points, b.points);
  const ra = LOF.score(LOF.fit(a.points, 10), [0, 0, 2.4]).lof;
  const rb = LOF.score(LOF.fit(b.points, 10), [0, 0, 2.4]).lof;
  assert.equal(ra, rb);
});

test('scenario outcomes hold for 50 different case seeds (k = 10, tau = 1.8)', () => {
  const ref = S.makeReference(7);
  const m = LOF.fit(ref.points, 10);
  const gTau = LOF.globalKnnThreshold(m, 0.98);
  for (let seed = 1; seed <= 50; seed++) {
    const rng = S.mulberry32(seed);
    const out = {};
    for (const [key, c] of Object.entries(S.CASES)) {
      const q = c.generate(rng, ref);
      const r = LOF.score(m, q);
      out[key] = { r, q };
    }
    // Kiosk beacon: 0.50 from its nearest kiosk, caught by LOF, missed by the global rule
    const kiosks = ref.points.filter((_, i) => ref.groups[i] === 2);
    close(Math.min(...kiosks.map(k => LOF.euclidean(out.beacon.q, k))), 0.5, 1e-6, 'beacon must sit 0.50 from its nearest kiosk');
    assert.ok(out.beacon.r.lof > 1.8, `seed ${seed}: beacon LOF ${out.beacon.r.lof}`);
    assert.ok(out.beacon.r.kDistance <= gTau, `seed ${seed}: global rule should miss the beacon`);
    assert.ok(out.beacon.r.neighbors.every(i => ref.groups[i] === 2), 'beacon is compared only with kiosks');
    // Lateral sweep: loud enough that both detectors catch it
    assert.ok(out.lateral.r.lof > 1.8 && out.lateral.r.kDistance > gTau, `seed ${seed}: lateral`);
    // Slow & low: stays inside peer ranges, LOF misses it (the known limitation)
    assert.ok(out.slow.r.lof < 1.8, `seed ${seed}: slow LOF ${out.slow.r.lof}`);
    // Ordinary host-hour: no alert
    assert.ok(out.peer.r.lof < 1.8, `seed ${seed}: peer LOF ${out.peer.r.lof}`);
  }
});

test('the global k-NN rule cannot see inside the dense kiosk group', () => {
  const ref = S.makeReference(7);
  const m = LOF.fit(ref.points, 10);
  const gTau = LOF.globalKnnThreshold(m, 0.98);
  const kioskMaxK = Math.max(...Array.from(m.kDistance).filter((_, i) => ref.groups[i] === 2));
  const proxyMedianK = Array.from(m.kDistance).filter((_, i) => ref.groups[i] === 0).sort((a, b) => a - b)[30];
  assert.ok(kioskMaxK < proxyMedianK && proxyMedianK < gTau);
});
