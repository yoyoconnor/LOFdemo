#!/usr/bin/env python3
"""
crosscheck_sklearn.py — checks our from-scratch LOF against scikit-learn.

Reads tests/data/scenario.json (written by `node cli/export_data.js`), refits
the same reference with scikit-learn's LocalOutlierFactor, and compares:

  * novelty mode: our score(model, q) vs  -lof.score_samples(Q)   (novelty=True)
  * batch mode:   our batchScores(model) vs -lof.negative_outlier_factor_
  * the paper's worked example (Section IV-D)

scikit-learn is used ONLY here, as an independent reference. The demo and the
CLI never call it.

    pip install -r requirements.txt
    python3 tests/crosscheck_sklearn.py
"""
import json
import pathlib
import sys

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

TOL = 1e-6
DATA = pathlib.Path(__file__).resolve().parent / "data" / "scenario.json"


def lof_model(k, novelty):
    return LocalOutlierFactor(n_neighbors=k, novelty=novelty, algorithm="brute", metric="euclidean")


def main() -> int:
    if not DATA.exists():
        print(f"{DATA} not found. Run `node cli/export_data.js` first.")
        return 2
    d = json.loads(DATA.read_text())
    ref = np.asarray(d["reference"], dtype=float)
    queries = np.asarray(d["queries"], dtype=float)
    ok = True
    print(f"Reference: {ref.shape[0]} points x {ref.shape[1]} features; queries: {queries.shape[0]}")

    for run in d["runs"]:
        k = run["k"]
        ours_nov = np.asarray(run["novelty_lof"])
        theirs_nov = -lof_model(k, True).fit(ref).score_samples(queries)
        ours_batch = np.asarray(run["batch_lof"])
        theirs_batch = -lof_model(k, False).fit(ref).negative_outlier_factor_
        dn = float(np.max(np.abs(ours_nov - theirs_nov)))
        db = float(np.max(np.abs(ours_batch - theirs_batch)))
        passed = dn < TOL and db < TOL
        ok &= passed
        print(f"k={k:>2}  novelty: max |ours - sklearn| = {dn:.2e}   batch: {db:.2e}   {'PASS' if passed else 'FAIL'}")

    w = d["worked_example"]
    theirs = -lof_model(w["k"], False).fit(np.asarray(w["points"], float)).negative_outlier_factor_
    dw = float(np.max(np.abs(np.asarray(w["batch_lof"]) - theirs)))
    ok &= dw < TOL
    print(f"worked example (k=2): ours {np.round(w['batch_lof'], 3).tolist()}  sklearn {np.round(theirs, 3).tolist()}  "
          f"{'PASS' if dw < TOL else 'FAIL'}")

    print(f"\nscikit-learn {__import__('sklearn').__version__}, numpy {np.__version__}")
    print("ALL MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
