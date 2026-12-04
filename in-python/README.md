# LOF in Python

A line-for-line Python port of the algorithm in `src/lof.js`, with the same test network and the same command-line runner. It uses **only the Python standard library**: no NumPy, no scikit-learn, nothing to install.

It exists so the algorithm can be read, run and graded in Python. The interactive 3D demo still uses the JavaScript version, because it runs in the web browser.

| File | Python version of | What it does |
|---|---|---|
| `lof.py` | `src/lof.js` | The algorithm: k nearest neighbours, k-distance, reachability distance, local reachability density, LOF. `fit`, `score` (novelty mode), `batch_scores` (batch mode), `global_knn_threshold` (baseline) |
| `scenario.py` | `src/scenario.js` | The seeded synthetic network (290 host-hours, 3 peer groups) and the 6 test cases |
| `run_cases.py` | `cli/run_cases.js` | Runs every test case and prints the full calculation |
| `test_lof.py` | `tests/test_lof.js` | The same 11 tests (paper's worked example, Fig. 2, properties, scenario outcomes), plus 2 tests that check the Python scores against the JavaScript scores |

## Requirements

Python 3.9 or newer. Check with `python3 --version`.

## Run the test cases

From the project root:

```bash
python3 in-python/run_cases.py
python3 in-python/run_cases.py --k 20 --tau 2.0
python3 in-python/run_cases.py --json
```

Options are the same as the JavaScript runner: `--k` (default 10), `--tau` (1.8), `--seed` (2026), `--ref-seed` (7), `--normals` (2000).

**Expected output:** identical to [`../sample_output/cases.txt`](../sample_output/cases.txt), apart from the first line (which says "Python") and the timing line. The Python version is slower (about 120 µs per host-hour against about 25–50 µs for JavaScript) because it is interpreted with no vectorisation.

## Run the tests

```bash
python3 -m unittest discover -s in-python -v
```

Expected: `Ran 13 tests` and `OK`.

## Does it give the same answers as the JavaScript version?

Yes. Both versions use the same seeded random generator (mulberry32) and do the arithmetic in the same order. Across all 290 reference points and 506 test points, for k = 4, 10 and 20, the Python and JavaScript LOF scores differ by at most about 10⁻¹⁵, the last digit of double precision. The tiny differences come from the math libraries' `log` and `cos`. `test_lof.py` checks this automatically against `tests/data/scenario.json`.
