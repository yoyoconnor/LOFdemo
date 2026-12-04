"""
Unit tests for the Python port. Standard library only.

    python3 -m unittest discover -s in-python -v

The same checks as tests/test_lof.js, plus a cross-language test: the Python
scores must match the JavaScript scores saved in tests/data/scenario.json.
"""
import json
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lof as LOF        # noqa: E402
import scenario as S     # noqa: E402

JS_DATA = os.path.join(HERE, "..", "tests", "data", "scenario.json")


class PaperExamples(unittest.TestCase):
    def test_worked_example(self):
        """Section IV-D: unit square plus P = (3, 0), k = 2."""
        pts = [[0, 0], [1, 0], [0, 1], [1, 1], [3, 0]]
        m = LOF.fit(pts, 2)
        lof = LOF.batch_scores(m)
        s5 = math.sqrt(5)
        for i in range(4):
            self.assertAlmostEqual(m.k_distance[i], 1, places=9)
            self.assertAlmostEqual(m.lrd[i], 1, places=8)
            self.assertAlmostEqual(lof[i], 1, places=8)
        self.assertAlmostEqual(m.k_distance[4], s5, places=9)
        self.assertEqual(sorted(o for o, _ in m.neighbors[4]), [1, 3])
        self.assertAlmostEqual(m.lrd[4], 2 / (2 + s5), places=8)
        self.assertAlmostEqual(lof[4], (2 + s5) / 2, places=8)   # ~2.118

    def test_fig2(self):
        """Section IV-E: p next to a dense cluster scores 1.92, q in the sparse cluster 0.92."""
        sparse = [[i * 0.8, j * 0.8] for i in range(5) for j in range(4)]
        dense = [[8 + i * 0.24, j * 0.24] for i in range(5) for j in range(5)]
        p = [8 + 4 * 0.24 + 0.6, 2 * 0.24]
        pts = sparse + dense + [p]
        lof = LOF.batch_scores(LOF.fit(pts, 4))
        q = next(i for i, (x, y) in enumerate(sparse) if abs(x - 1.6) < 1e-9 and abs(y - 0.8) < 1e-9)
        self.assertEqual(f"{lof[-1]:.2f}", "1.92")
        self.assertEqual(f"{lof[q]:.2f}", "0.92")
        self.assertLessEqual(max(lof[:-1]), 1.16)


class Properties(unittest.TestCase):
    def test_grid_interior_scores_one(self):
        pts = [[i, j] for i in range(12) for j in range(12)]
        lof = LOF.batch_scores(LOF.fit(pts, 4))
        for i in range(3, 9):
            for j in range(3, 9):
                self.assertAlmostEqual(lof[i * 12 + j], 1, places=8)

    def test_scale_and_shift_invariance(self):
        ref = S.make_reference(7)["points"]
        q = [2.7, 0.4, 2.4]
        base = LOF.score(LOF.fit(ref, 10), q)["lof"]
        tf = lambda p: [v * 3.7 - 11 for v in p]
        moved = LOF.score(LOF.fit([tf(p) for p in ref], 10), tf(q))["lof"]
        self.assertAlmostEqual(moved, base, places=9)

    def test_novelty_mode_never_changes_reference(self):
        m = LOF.fit(S.make_reference(7)["points"], 10)
        lrd, kd = list(m.lrd), list(m.k_distance)
        first = LOF.score(m, [-4.6, -1.6, -2.2])["lof"]
        for i in range(50):
            LOF.score(m, [-4.6, -1.6 + i * 0.01, -2.2])
        self.assertEqual(m.lrd, lrd)
        self.assertEqual(m.k_distance, kd)
        self.assertEqual(LOF.score(m, [-4.6, -1.6, -2.2])["lof"], first)

    def test_score_parts_are_consistent(self):
        m = LOF.fit(S.make_reference(7)["points"], 10)
        r = LOF.score(m, [2.25, -0.35, 2.2])
        self.assertEqual(len(r["neighbors"]), 10)
        self.assertAlmostEqual(r["lof"], r["mean_neighbor_lrd"] / r["lrd"], places=12)
        self.assertAlmostEqual(r["k_distance"], max(r["neighbor_distances"]), places=12)

    def test_duplicates_stay_finite(self):
        lof = LOF.batch_scores(LOF.fit([[0, 0], [0, 0], [0, 0], [1, 1], [2, 2]], 2))
        self.assertTrue(all(math.isfinite(v) for v in lof))

    def test_bad_input_rejected(self):
        with self.assertRaises(ValueError):
            LOF.fit([[0, 0], [1, 1]], 2)
        with self.assertRaises(TypeError):
            LOF.fit([[0, 0], [1]], 1)
        with self.assertRaises(TypeError):
            LOF.fit([[0, float("nan")], [1, 1]], 1)


class Scenario(unittest.TestCase):
    def test_same_seed_same_results(self):
        a, b = S.make_reference(7), S.make_reference(7)
        self.assertEqual(a["points"], b["points"])
        self.assertEqual(LOF.score(LOF.fit(a["points"], 10), [0, 0, 2.4])["lof"],
                         LOF.score(LOF.fit(b["points"], 10), [0, 0, 2.4])["lof"])

    def test_global_rule_cannot_see_inside_kiosk_group(self):
        ref = S.make_reference(7)
        m = LOF.fit(ref["points"], 10)
        g_tau = LOF.global_knn_threshold(m, 0.98)
        kiosk_max = max(kd for kd, g in zip(m.k_distance, ref["groups"]) if g == 2)
        proxy_median = sorted(kd for kd, g in zip(m.k_distance, ref["groups"]) if g == 0)[30]
        self.assertTrue(kiosk_max < proxy_median < g_tau)

    def test_outcomes_hold_for_50_seeds(self):
        ref = S.make_reference(7)
        m = LOF.fit(ref["points"], 10)
        g_tau = LOF.global_knn_threshold(m, 0.98)
        kiosks = [p for p, g in zip(ref["points"], ref["groups"]) if g == 2]
        for seed in range(1, 51):
            rng = S.mulberry32(seed)
            out = {}
            for key, c in S.CASES.items():
                q = c["generate"](rng, ref)
                out[key] = (q, LOF.score(m, q))
            q, r = out["beacon"]
            self.assertAlmostEqual(min(LOF.euclidean(q, k) for k in kiosks), 0.5, places=6)
            self.assertGreater(r["lof"], 1.8)
            self.assertLessEqual(r["k_distance"], g_tau)              # global rule misses it
            self.assertTrue(all(ref["groups"][i] == 2 for i in r["neighbors"]))
            self.assertTrue(out["lateral"][1]["lof"] > 1.8 and out["lateral"][1]["k_distance"] > g_tau)
            self.assertLess(out["slow"][1]["lof"], 1.8)
            self.assertLess(out["peer"][1]["lof"], 1.8)


@unittest.skipUnless(os.path.exists(JS_DATA), "run `node cli/export_data.js` to create tests/data/scenario.json")
class MatchesJavaScript(unittest.TestCase):
    def test_same_reference_and_queries(self):
        with open(JS_DATA) as f:
            d = json.load(f)
        ref = S.make_reference(7)["points"]
        diff = max(abs(a - b) for p, q in zip(ref, d["reference"]) for a, b in zip(p, q))
        self.assertLess(diff, 1e-12)

    def test_same_scores(self):
        with open(JS_DATA) as f:
            d = json.load(f)
        ref = S.make_reference(7)["points"]
        for run in d["runs"]:
            m = LOF.fit(ref, run["k"])
            py = [LOF.score(m, q)["lof"] for q in d["queries"]]
            self.assertLess(max(abs(a - b) for a, b in zip(py, run["novelty_lof"])), 1e-12, f"k={run['k']}")
            self.assertLess(max(abs(a - b) for a, b in zip(LOF.batch_scores(m), run["batch_lof"])), 1e-12, f"k={run['k']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
