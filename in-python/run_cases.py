#!/usr/bin/env python3
"""
run_cases.py: the Python version of cli/run_cases.js. Runs every test case
and prints the full LOF calculation. Standard library only.

    python3 in-python/run_cases.py
    python3 in-python/run_cases.py --k 20 --tau 2.0
    python3 in-python/run_cases.py --json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lof as LOF        # noqa: E402
import scenario as S     # noqa: E402

VERDICT = {"tp": "CAUGHT", "fp": "FALSE ALARM", "miss": "MISSED", "ok": "no alert"}
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
VCOLOR = {"tp": "1;31", "fp": "1;33", "miss": "1;35", "ok": "2"}


def paint(code, text):
    return f"\x1b[{code}m{text}\x1b[0m" if COLOR else text


def run(k=10, tau=1.8, seed=2026, ref_seed=7, normals=2000):
    ref = S.make_reference(ref_seed)
    t0 = time.perf_counter()
    model = LOF.fit(ref["points"], k)
    fit_ms = (time.perf_counter() - t0) * 1000
    g_tau = LOF.global_knn_threshold(model, 0.98)
    rng = S.mulberry32(seed)
    prefix = lambda i: S.GROUPS[ref["groups"][i]]["prefix"]

    # 1. The scripted test cases
    cases = []
    for key, c in S.CASES.items():
        q = c["generate"](rng, ref)
        r = LOF.score(model, q)
        counts = {}
        for i in r["neighbors"]:
            counts[prefix(i)] = counts.get(prefix(i), 0) + 1
        cases.append({
            "case": key, "label": c["label"], "truth": c["truth"], "point": [round(v, 4) for v in q],
            "lof": r["lof"], "lrd": r["lrd"], "mean_neighbor_lrd": r["mean_neighbor_lrd"], "k_distance": r["k_distance"],
            "lof_verdict": S.verdict(c["truth"], r["lof"] > tau),
            "global_verdict": S.verdict(c["truth"], r["k_distance"] > g_tau),
            "neighbors": counts,
        })

    # 2. False alarms on ordinary traffic
    t0 = time.perf_counter()
    fp = gfp = 0
    per_group = [{"n": 0, "lof_fp": 0, "global_fp": 0} for _ in S.GROUPS]
    for _ in range(normals):
        e = S.normal_event(rng)
        r = LOF.score(model, e["point"])
        pg = per_group[e["group"]]
        pg["n"] += 1
        if r["lof"] > tau:
            fp += 1
            pg["lof_fp"] += 1
        if r["k_distance"] > g_tau:
            gfp += 1
            pg["global_fp"] += 1
    per_query_ms = (time.perf_counter() - t0) * 1000 / normals

    # 3. k sensitivity on the beacon case
    beacon = next(c for c in cases if c["case"] == "beacon")["point"]
    k_sweep = []
    for kk in [4, 6, 8, 10, 15, 20, 30]:
        if kk < len(ref["points"]):
            m = LOF.fit(ref["points"], kk)
            r = LOF.score(m, beacon)
            k_sweep.append({"k": kk, "lof": r["lof"], "global_flags": r["k_distance"] > LOF.global_knn_threshold(m, 0.98)})

    return {
        "params": {"k": k, "tau": tau, "case_seed": seed, "reference_seed": ref_seed,
                   "reference_size": len(ref["points"]), "features": 3},
        "global_knn_cutoff": g_tau,
        "cases": cases,
        "normal_traffic": {"n": normals, "lof_false_alarms": fp, "global_false_alarms": gfp,
                           "per_group": [dict(group=g["name"], **per_group[i]) for i, g in enumerate(S.GROUPS)]},
        "k_sweep_beacon": k_sweep,
        "timing_ms": {"fit": fit_ms, "per_query": per_query_ms},
    }


def pct(a, n):
    return f"{100 * a / n:.1f}%" if n else "-"


def print_report(res):
    p = res["params"]
    print(f"LOF test cases (Python)   k={p['k']}  tau={p['tau']}  reference={p['reference_size']} host-hours x {p['features']} features  "
          f"(seeds: reference {p['reference_seed']}, cases {p['case_seed']})")
    print(f"Global k-NN baseline flags a host-hour when its k-distance > {res['global_knn_cutoff']:.3f} (98th percentile of the reference)\n")
    print("Case                       Truth    LOF     lrd(q)  mean lrd(o)  k-dist  LOF result    Global k-NN   Neighbours")
    print("-" * 96)
    for c in res["cases"]:
        nb = " ".join(f"{g}x{n}" for g, n in c["neighbors"].items())
        print(f"{c['label']:<26} {c['truth']:<8} {c['lof']:6.3f} {c['lrd']:8.3f} {c['mean_neighbor_lrd']:12.3f} "
              f"{c['k_distance']:7.3f}  {paint(VCOLOR[c['lof_verdict']], VERDICT[c['lof_verdict']].ljust(13))} "
              f"{paint(VCOLOR[c['global_verdict']], VERDICT[c['global_verdict']].ljust(13))} {nb}")
    t = res["normal_traffic"]
    print(paint("1", f"\nOrdinary traffic: {t['n']} normal host-hours scored"))
    print(f"  LOF false alarms:          {t['lof_false_alarms']} ({pct(t['lof_false_alarms'], t['n'])})")
    print(f"  Global k-NN false alarms:  {t['global_false_alarms']} ({pct(t['global_false_alarms'], t['n'])})")
    for g in t["per_group"]:
        print(f"    {g['group']:<14} n={g['n']:>5}   LOF {pct(g['lof_fp'], g['n']):>6}   global {pct(g['global_fp'], g['n']):>6}")
    print("\nk sensitivity, kiosk beacon case:")
    print("  " + "   ".join(f"k={r['k']}: {r['lof']:.2f}{'*' if r['global_flags'] else ''}" for r in res["k_sweep_beacon"])
          + "   (* = global k-NN also flags it)")
    tm = res["timing_ms"]
    print(f"\nTiming (this machine, pure Python): fit {tm['fit']:.1f} ms, {tm['per_query'] * 1000:.0f} µs per scored host-hour")


def main():
    ap = argparse.ArgumentParser(description="Run the LOF test cases (Python port).")
    ap.add_argument("--k", type=int, default=10, help="neighbourhood size (default 10)")
    ap.add_argument("--tau", type=float, default=1.8, help="LOF alert threshold (default 1.8)")
    ap.add_argument("--seed", type=int, default=2026, help="test-case seed (default 2026)")
    ap.add_argument("--ref-seed", type=int, default=7, help="reference seed (default 7)")
    ap.add_argument("--normals", type=int, default=2000, help="ordinary host-hours to score (default 2000)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args()
    if a.k < 1:
        ap.error("--k must be a positive integer")
    res = run(a.k, a.tau, a.seed, a.ref_seed, a.normals)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print_report(res)


if __name__ == "__main__":
    main()
