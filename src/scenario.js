/*
 * scenario.js — the synthetic network used by the demo, the CLI and the tests.
 *
 * Each point is one simulated host-hour with three scaled features:
 *   [0] outbound bytes   [1] unique destinations   [2] processes spawned
 * The units are arbitrary (already scaled), as Section VII-B of the paper
 * recommends; only relative distances matter to LOF.
 *
 * Three peer groups have deliberately different densities, which is the
 * situation where the paper argues LOF beats a global threshold:
 *   proxies       wide and loose
 *   workstations  medium
 *   POS kiosks    tight
 *
 * Everything is driven by a seeded generator, so the same seed always gives
 * the same reference set and the same test cases.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./lof.js'));
  else root.Scenario = factory(root.LOF);
})(typeof self !== 'undefined' ? self : this, function (LOF) {
  'use strict';

  /** Small, fast, seedable PRNG (mulberry32). Returns floats in [0, 1). */
  function mulberry32(seed) {
    let a = seed | 0;
    return function () {
      a = a + 0x6D2B79F5 | 0;
      let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  /** Standard normal sample (Box–Muller) from a uniform generator. */
  function gauss(rng) {
    const u = 1 - rng(), v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // c = centre, s = per-feature spread (std dev), n = reference size, w = share of live traffic
  const GROUPS = [
    { id: 'prx', name: 'Proxy servers', prefix: 'PRX', c: [5.5, 3.2, 1.0],   s: [1.1, 1.0, 0.9],    n: 60,  w: 0.16 },
    { id: 'ws',  name: 'Workstations',  prefix: 'WS',  c: [0, 0, 2.4],       s: [0.55, 0.5, 0.6],   n: 150, w: 0.56 },
    { id: 'pos', name: 'POS kiosks',    prefix: 'POS', c: [-4.6, -2.6, -2.2], s: [0.16, 0.14, 0.18], n: 80,  w: 0.28 },
  ];

  const sample = (g, rng) => g.c.map((c, i) => c + gauss(rng) * g.s[i]);

  /** The reference set of normal behaviour: 290 host-hours. Default seed 7. */
  function makeReference(seed = 7) {
    const rng = mulberry32(seed);
    const points = [], groups = [];
    GROUPS.forEach((g, gi) => { for (let i = 0; i < g.n; i++) { points.push(sample(g, rng)); groups.push(gi); } });
    return { points, groups };
  }

  /** One ordinary host-hour drawn from the live traffic mix. */
  function normalEvent(rng) {
    const r = rng();
    const gi = r < GROUPS[0].w ? 0 : r < GROUPS[0].w + GROUPS[1].w ? 1 : 2;
    return { point: sample(GROUPS[gi], rng), group: gi };
  }

  /*
   * Scripted test cases. truth is the ground-truth label used to score the
   * outcome: 'attack' should alert, 'benign' and 'normal' should not.
   * generate(rng, ref) returns the 3-feature point.
   */
  const CASES = {
    peer: {
      label: 'Ordinary workstation hour', truth: 'normal', group: 1,
      generate: rng => GROUPS[1].c.map((c, i) => c + gauss(rng) * GROUPS[1].s[i] * 0.45),
    },
    beacon: {
      label: 'Kiosk beaconing', truth: 'attack', group: 2,
      // Placed straight above the kiosk cloud on the destinations axis, exactly
      // 0.50 from its nearest reference kiosk (solved by bisection). That is
      // closer than two neighbouring proxies typically sit, so the point is only
      // *locally* unusual. This reproduces the o2 example from Section II-C.
      generate: (rng, ref) => {
        const c = GROUPS[2].c;
        const kiosks = ref.points.filter((_, i) => ref.groups[i] === 2);
        const jx = gauss(rng) * 0.04, jz = gauss(rng) * 0.04;
        let lo = 0, hi = 3;
        for (let it = 0; it < 40; it++) {
          const mid = (lo + hi) / 2;
          const d = Math.min(...kiosks.map(q => LOF.euclidean([c[0] + jx, c[1] + mid, c[2] + jz], q)));
          if (d < 0.5) lo = mid; else hi = mid;
        }
        return [c[0] + jx, c[1] + hi, c[2] + jz];
      },
    },
    exfil: {
      label: 'Overnight exfiltration', truth: 'attack', group: 1,
      generate: rng => [2.7 + gauss(rng) * 0.15, 0.4 + gauss(rng) * 0.15, 2.4 + gauss(rng) * 0.2],
    },
    lateral: {
      label: 'Lateral sweep', truth: 'attack', group: 1,
      generate: rng => [-1 + gauss(rng) * 0.6, 5.6 + gauss(rng) * 0.4, 5.2 + gauss(rng) * 0.4],
    },
    slow: {
      label: 'Slow & low intrusion', truth: 'attack', group: 1,
      // Stays within ~1 standard deviation of normal workstation behaviour:
      // the adversarial case from Section IX-D that LOF is expected to miss.
      generate: rng => GROUPS[1].c.map((c, i) => c + (i === 0 ? 1.1 : 0.5) * GROUPS[1].s[i] * (0.8 + rng() * 0.4)),
    },
    backup: {
      label: 'Scheduled backup', truth: 'benign', group: 1,
      // Legitimate but rare: the false-positive case from Section IX-C.
      generate: rng => [2.25 + gauss(rng) * 0.12, -0.35 + gauss(rng) * 0.1, 2.2 + gauss(rng) * 0.15],
    },
  };

  /**
   * Classify a scored point. Returns one of:
   *   'tp' attack flagged · 'fp' non-attack flagged · 'miss' attack not flagged · 'ok' normal, not flagged
   */
  function verdict(truth, flagged) {
    if (flagged) return truth === 'attack' ? 'tp' : 'fp';
    return truth === 'attack' ? 'miss' : 'ok';
  }

  return { mulberry32, gauss, GROUPS, sample, makeReference, normalEvent, CASES, verdict };
});
