#!/usr/bin/env node
/*
 * run_cases.js — runs the demo's test cases without a browser and prints the results.
 *
 *   node cli/run_cases.js                 default: k=10, tau=1.8, seed=2026
 *   node cli/run_cases.js --k 20 --tau 2  change parameters
 *   node cli/run_cases.js --json          machine-readable output
 *
 * Every number comes from src/lof.js, the same code the browser demo runs.
 */
'use strict';
const path = require('path');
const LOF = require(path.join(__dirname, '..', 'src', 'lof.js'));
const S = require(path.join(__dirname, '..', 'src', 'scenario.js'));

function args(argv) {
  const o = { k: 10, tau: 1.8, seed: 2026, refSeed: 7, normals: 2000, json: false };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i], v = argv[i + 1];
    if (a === '--json') o.json = true;
    else if (a === '--k') { o.k = parseInt(v, 10); i++; }
    else if (a === '--tau') { o.tau = parseFloat(v); i++; }
    else if (a === '--seed') { o.seed = parseInt(v, 10); i++; }
    else if (a === '--ref-seed') { o.refSeed = parseInt(v, 10); i++; }
    else if (a === '--normals') { o.normals = parseInt(v, 10); i++; }
    else if (a === '-h' || a === '--help') { console.log('usage: node cli/run_cases.js [--k N] [--tau X] [--seed N] [--ref-seed N] [--normals N] [--json]'); process.exit(0); }
    else { console.error(`unknown option ${a}`); process.exit(2); }
  }
  if (!(o.k >= 1)) { console.error('--k must be a positive integer'); process.exit(2); }
  return o;
}

const ms = (t0) => Number(process.hrtime.bigint() - t0) / 1e6;

function run(o) {
  const ref = S.makeReference(o.refSeed);
  let t0 = process.hrtime.bigint();
  const model = LOF.fit(ref.points, o.k);
  const fitMs = ms(t0);
  const gTau = LOF.globalKnnThreshold(model, 0.98);
  const rng = S.mulberry32(o.seed);
  const groupOf = i => S.GROUPS[ref.groups[i]].prefix;

  // 1. The scripted test cases
  const cases = Object.entries(S.CASES).map(([key, c]) => {
    const q = c.generate(rng, ref);
    const r = LOF.score(model, q);
    const flagged = r.lof > o.tau;
    const counts = {};
    r.neighbors.forEach(i => { const g = groupOf(i); counts[g] = (counts[g] || 0) + 1; });
    return {
      case: key, label: c.label, truth: c.truth, point: q.map(v => +v.toFixed(4)),
      lof: r.lof, lrd: r.lrd, meanNeighborLrd: r.meanNeighborLrd, kDistance: r.kDistance,
      lof_verdict: S.verdict(c.truth, flagged),
      global_verdict: S.verdict(c.truth, r.kDistance > gTau),
      neighbors: counts,
    };
  });

  // 2. False alarms on ordinary traffic
  t0 = process.hrtime.bigint();
  let fp = 0, gfp = 0;
  const perGroup = S.GROUPS.map(() => ({ n: 0, lofFp: 0, globalFp: 0 }));
  for (let i = 0; i < o.normals; i++) {
    const e = S.normalEvent(rng);
    const r = LOF.score(model, e.point);
    const pg = perGroup[e.group]; pg.n++;
    if (r.lof > o.tau) { fp++; pg.lofFp++; }
    if (r.kDistance > gTau) { gfp++; pg.globalFp++; }
  }
  const scoreMs = ms(t0) / o.normals;

  // 3. k sensitivity on the beacon case (Section IX-A)
  const beaconPoint = cases.find(c => c.case === 'beacon').point;
  const kSweep = [4, 6, 8, 10, 15, 20, 30].filter(k => k < ref.points.length).map(k => {
    const m = LOF.fit(ref.points, k);
    const r = LOF.score(m, beaconPoint);
    return { k, lof: r.lof, global_flags: r.kDistance > LOF.globalKnnThreshold(m, 0.98) };
  });

  return {
    params: { k: o.k, tau: o.tau, case_seed: o.seed, reference_seed: o.refSeed, reference_size: ref.points.length, features: 3 },
    global_knn_cutoff: gTau,
    cases,
    normal_traffic: {
      n: o.normals, lof_false_alarms: fp, global_false_alarms: gfp,
      per_group: S.GROUPS.map((g, i) => ({ group: g.name, ...perGroup[i] })),
    },
    k_sweep_beacon: kSweep,
    timing_ms: { fit: fitMs, per_query: scoreMs },
  };
}

function pct(a, n) { return n ? (100 * a / n).toFixed(1) + '%' : '-'; }
const VERDICT = { tp: 'CAUGHT', fp: 'FALSE ALARM', miss: 'MISSED', ok: 'no alert' };
// Colour only when printing to a terminal (never in files or pipes); NO_COLOR turns it off.
const COLOR = process.stdout.isTTY && !process.env.NO_COLOR;
const paint = (code, text) => COLOR ? `\x1b[${code}m${text}\x1b[0m` : text;
const VCOLOR = { tp: '1;31', fp: '1;33', miss: '1;35', ok: '2' };
const verdictCell = v => paint(VCOLOR[v], VERDICT[v].padEnd(13));

function print(res) {
  const p = res.params;
  const line = '-'.repeat(96);
  console.log(`LOF test cases   k=${p.k}  tau=${p.tau}  reference=${p.reference_size} host-hours x ${p.features} features  (seeds: reference ${p.reference_seed}, cases ${p.case_seed})`);
  console.log(`Global k-NN baseline flags a host-hour when its k-distance > ${res.global_knn_cutoff.toFixed(3)} (98th percentile of the reference)\n`);
  console.log('Case                       Truth    LOF     lrd(q)  mean lrd(o)  k-dist  LOF result    Global k-NN   Neighbours');
  console.log(line);
  for (const c of res.cases) {
    const nb = Object.entries(c.neighbors).map(([g, n]) => `${g}x${n}`).join(' ');
    console.log(
      c.label.padEnd(26), c.truth.padEnd(8), c.lof.toFixed(3).padStart(6), c.lrd.toFixed(3).padStart(8),
      c.meanNeighborLrd.toFixed(3).padStart(12), c.kDistance.toFixed(3).padStart(7), ' ' + verdictCell(c.lof_verdict),
      verdictCell(c.global_verdict), nb);
  }
  const t = res.normal_traffic;
  console.log(paint('1', `\nOrdinary traffic: ${t.n} normal host-hours scored`));
  console.log(`  LOF false alarms:          ${t.lof_false_alarms} (${pct(t.lof_false_alarms, t.n)})`);
  console.log(`  Global k-NN false alarms:  ${t.global_false_alarms} (${pct(t.global_false_alarms, t.n)})`);
  for (const g of t.per_group) console.log(`    ${g.group.padEnd(14)} n=${String(g.n).padStart(5)}   LOF ${pct(g.lofFp, g.n).padStart(6)}   global ${pct(g.globalFp, g.n).padStart(6)}`);
  console.log('\nk sensitivity, kiosk beacon case:');
  console.log('  ' + res.k_sweep_beacon.map(r => `k=${r.k}: ${r.lof.toFixed(2)}${r.global_flags ? '*' : ''}`).join('   ') + '   (* = global k-NN also flags it)');
  console.log(`\nTiming (this machine): fit ${res.timing_ms.fit.toFixed(1)} ms, ${(res.timing_ms.per_query * 1000).toFixed(0)} µs per scored host-hour`);
}

if (require.main === module) {
  const o = args(process.argv);
  const res = run(o);
  if (o.json) console.log(JSON.stringify(res, null, 2)); else print(res);
}
module.exports = { run };
