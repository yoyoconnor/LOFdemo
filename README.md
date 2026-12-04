# LOF Field: Local Outlier Factor Proof of Concept

**Algorithm:** Local Outlier Factor (LOF), Breunig et al., ACM SIGMOD 2000  
**Paper:** *Local Outlier Factor for Cybersecurity: Algorithmic Foundations and EDR/SIEM Applications*  
**Team:** Connor Barbaccia, Jackson Borth, Ella Dierlam, Warren "Sam" Flenniken, Isabella Nigro, Kinnari Patel (University of Alabama)  
**Language:** JavaScript. The algorithm, the demo, the command-line runner and the unit tests are all JavaScript (Node.js 18+ and any modern browser). Python is used only for the optional scikit-learn cross-check and to serve the demo locally. A full Python port of the algorithm and test runner is in [`in-python/`](in-python/).  
**Live demo:** https://lofdemo.vercel.app/  
**Video:** the recorded demonstration is submitted separately with this code.

![The demo catching a kiosk beacon that a global threshold misses](sample_output/demo_beacon_alert.png)

---

## 1. The problem

Endpoint (EDR) and SIEM tools have to flag behaviour no signature describes. Anomaly detection learns what "normal" looks like instead, but most detectors use **one global threshold**, and normal behaviour is not uniform across a network. A proxy server talks to many hosts every hour; a point-of-sale kiosk talks to almost nobody.

A kiosk that suddenly contacts new destinations can still look ordinary next to the whole network, so a global rule misses it. Compared with **other kiosks**, it is extremely unusual. LOF scores each host-hour by comparing its local density with the density of its nearest neighbours, so it can catch this case.

This project implements LOF from scratch, runs it on a simulated network, and shows where it succeeds and where it fails.

## 2. What's in the box

| Path | What it is | Written by us? |
|---|---|---|
| `src/lof.js` | **The algorithm.** k-nearest neighbours, k-distance, reachability distance, local reachability density, LOF score. Novelty mode and batch mode. No dependencies. | Yes |
| `src/scenario.js` | Seeded synthetic network: 290 reference host-hours in 3 peer groups, plus the 6 scripted test cases | Yes |
| `index.html` | Interactive 3D demo with a guided 12-step walkthrough | Yes (uses Three.js for drawing only) |
| `cli/run_cases.js` | Runs every test case in the terminal and prints the full LOF calculation | Yes |
| `cli/export_data.js` | Writes reference data and our scores to JSON for the cross-check | Yes |
| `tests/test_lof.js` | 11 unit tests, including the paper's worked example and Fig. 2 | Yes |
| `video/terminal_demo.sh` | Runs the command-line steps from the video one keypress at a time | Yes |
| `tests/crosscheck_sklearn.py` | Compares our scores with scikit-learn's `LocalOutlierFactor` | Yes (uses scikit-learn as an independent reference) |
| `in-python/` | Python port of the algorithm, test network, command-line runner and tests (standard library only); gives the same scores as the JavaScript version | Yes |
| `sample_output/` | Expected output from every command, plus screenshots | Generated |

### External libraries and what they do

| Library | Used for | Used by the algorithm? |
|---|---|---|
| [Three.js r128](https://threejs.org) (CDN) | 3D rendering in `index.html` | **No.** Drawing only |
| Google Fonts (Big Shoulders Display, Geist Mono) | Typography in the demo | No |
| scikit-learn, NumPy | Independent check of our results in `tests/crosscheck_sklearn.py` | **No.** Verification only |
| Node.js built-in `node:test` | Running the unit tests | No |

Every LOF number in the demo, the CLI and the tests comes from `src/lof.js`.

## 3. Requirements

- **Node.js 18 or newer** for the CLI and the tests. Check with `node -v`.
- **A modern browser with WebGL** (Chrome, Edge, Firefox or Safari) for the demo, and an internet connection on first load (Three.js and fonts come from a CDN).
- **Python 3.9+** to serve the demo locally (built into macOS and most Linux distributions).
- **Optional:** `numpy` and `scikit-learn` for the cross-check: `pip install -r requirements.txt`

There is nothing to `npm install`.

## 4. Running the demo

```bash
cd lof-field
python3 -m http.server 8000        # or: npm run demo
```

Open **http://localhost:8000**. (Opening `index.html` directly also works in most browsers.)

**What you'll see:** a 3D view of the reference network: proxies (blue, loose), workstations (cyan, medium) and kiosks (gold, tight). After two seconds a guided story begins. Press **Space** or click **Continue** to step through it. It injects real test cases, scores them live, and explains each result with the actual numbers.

**Controls**

| Input | Action |
|---|---|
| Drag / scroll / pinch | Orbit / zoom |
| <kbd>Space</kbd>, <kbd>→</kbd> | Next story step |
| <kbd>Esc</kbd> | Skip the story |
| <kbd>H</kbd> or the chip at bottom left | Open the control panel |
| <kbd>1</kbd>–<kbd>5</kbd> | Inject: kiosk beacon, exfiltration, lateral sweep, slow & low, backup job |
| Panel sliders | Change k, the alert threshold τ, and the event rate (k refits the model live) |
| Panel **Seed** box + **Restart stream** | Restart the live stream from a seed (default 2026) |

**Seed setting.** The live stream and the injected test cases come from seeded random generators, so the same seed always produces the same host-hours in the same order. Change it in the panel and press **Restart stream** (or <kbd>Enter</kbd>), or open the page with a seed in the address, e.g. `http://localhost:8000/?seed=42`. Restarting clears the live host-hours and totals; the 290-point reference set never changes. Injected cases have their own stream, so pressing <kbd>1</kbd> as the first injection after a restart always gives the same kiosk beacon for that seed. (When cases appear in the live stream depends on the event rate and on when you press keys, so the order is reproducible for the same actions, not the timing.)

Selecting any alert shows its local reachability density, its neighbours' mean density, the LOF ratio, which peer groups its k neighbours came from, and whether the global k-NN baseline would flag it.

## 5. Running the test cases

```bash
node cli/run_cases.js              # or: npm run cases
node cli/run_cases.js --k 20 --tau 2.0
node cli/run_cases.js --json       # machine-readable
```

Options: `--k` neighbours (default 10), `--tau` LOF alert threshold (1.8), `--seed` test-case seed (2026), `--ref-seed` reference seed (7), `--normals` how many ordinary host-hours to score (2000).

### Expected output (defaults)

```
Case                       Truth    LOF     lrd(q)  mean lrd(o)  k-dist  LOF result    Global k-NN   Neighbours
------------------------------------------------------------------------------------------------
Ordinary workstation hour  normal    0.944    3.135        2.959   0.316  no alert      no alert      WSx10
Kiosk beaconing            attack    3.001    1.581        4.745   0.730  CAUGHT        MISSED        POSx10
Overnight exfiltration     attack    2.853    0.563        1.607   1.969  CAUGHT        CAUGHT        WSx10
Lateral sweep              attack    8.090    0.173        1.398   5.979  CAUGHT        CAUGHT        WSx10
Slow & low intrusion       attack    1.059    1.732        1.834   0.578  MISSED        MISSED        WSx10
Scheduled backup           benign    2.162    0.765        1.655   1.540  FALSE ALARM   no alert      WSx10
```

Full output, including false-alarm rates and a k sweep, is in [`sample_output/cases.txt`](sample_output/cases.txt). Timing lines vary by machine; every other number is deterministic.

### The six test cases

| Case | Input (3 scaled features) | Expected | Why it's in the set |
|---|---|---|---|
| Ordinary workstation hour | Drawn near the workstation centre | No alert, LOF ≈ 1 | Sanity check |
| **Kiosk beaconing** | Above the kiosk cloud on the destinations axis, exactly **0.50** from the nearest kiosk | **LOF catches it; the global rule misses it** | The paper's central claim (Section II-C) |
| Overnight exfiltration | Workstation with high outbound bytes | Caught | Typical data theft |
| Lateral sweep | Many new destinations and processes | Caught by both | Loud attacks need no local comparison |
| Slow & low intrusion | Kept within about one standard deviation of normal workstations | **Missed** | Known limitation (Section IX-D) |
| Scheduled backup | Legitimate but rare high-output workstation | **False alarm** | LOF measures difference, not intent (Section IX-C) |

## 6. Running the tests

```bash
node --test tests/test_lof.js      # or: npm test
```

Expected: `# pass 11` and `# fail 0` (see [`sample_output/tests.txt`](sample_output/tests.txt)). The tests check:

1. **The paper's worked example** (Section IV-D): unit square plus P = (3, 0), k = 2. Corners score 1.000; P scores (2 + √5)/2 ≈ 2.118, with every intermediate value checked.
2. **The paper's Fig. 2** (Section IV-E): p scores 1.92, q scores 0.92, no cluster point above 1.16.
3. Properties any correct LOF must have: grid interiors score 1, scores don't change when every feature is scaled and shifted together, novelty scoring never modifies the reference, duplicate points stay finite.
4. Input validation.
5. **Scenario outcomes across 50 random seeds**: the beacon is always caught by LOF and missed by the global rule, the lateral sweep is always caught by both, slow & low is always missed.

### Cross-check against scikit-learn (optional)

```bash
pip install -r requirements.txt
node cli/export_data.js && python3 tests/crosscheck_sklearn.py      # or: npm run crosscheck
```

Expected ([`sample_output/sklearn_crosscheck.txt`](sample_output/sklearn_crosscheck.txt)):

```
k= 4  novelty: max |ours - sklearn| = 4.90e-13   batch: 2.19e-13   PASS
k=10  novelty: max |ours - sklearn| = 7.47e-14   batch: 5.45e-14   PASS
k=20  novelty: max |ours - sklearn| = 3.95e-14   batch: 2.78e-14   PASS
worked example (k=2): ours [1.0, 1.0, 1.0, 1.0, 2.118]  sklearn [1.0, 1.0, 1.0, 1.0, 2.118]  PASS
ALL MATCH
```

Across 506 queries and all 290 reference points, our implementation agrees with scikit-learn to within about 10⁻¹².

### Python version

Everything in sections 5 and 6 also runs in Python, with no packages to install:

```bash
python3 in-python/run_cases.py                    # same table as node cli/run_cases.js
python3 -m unittest discover -s in-python -v      # 13 tests: the 11 above + 2 that check Python matches JavaScript
```

See [`in-python/README.md`](in-python/README.md). The Python and JavaScript scores agree to within about 10⁻¹⁵.

## 7. Implementation notes

**The algorithm** (`src/lof.js`), following Section IV of the paper:

1. **Fit** on the reference set R. For each point p, find its k nearest neighbours (excluding p) and its *k-distance*, the distance to the k-th neighbour.
2. **Reachability distance:** reach-dist(p, o) = max{ k-distance(o), d(p, o) }. This smooths very small distances inside dense clusters.
3. **Local reachability density:** lrd(p) = 1 / mean reach-dist(p, o) over p's neighbours.
4. **Score** an unseen point q (novelty mode): find its k neighbours in R, compute lrd(q) the same way, then LOF(q) = mean lrd(o) / lrd(q).

Scores near 1 mean q is as dense as its neighbours. Scores well above 1 mean its neighbours are much denser than it is.

**Key decisions**

| Decision | Why |
|---|---|
| **Novelty mode** with a fixed reference | New host-hours never join the reference, so a burst of similar attacks can't shield each other (Section IV-C). Matches how a SOC would monitor continuously. |
| **Brute-force neighbour search** | Exact and simple. At 290 reference points it scores a host-hour in well under 0.1 ms (27 µs on an M-series MacBook Air). Section V explains why real deployments need indexes or GPUs. |
| Neighbour sets of **exactly k** points; ties broken by index | Matches scikit-learn, so results are directly comparable. The original definition includes every point tied at the k-distance; with continuous random features, ties don't occur. |
| 10⁻¹⁰ added to the mean reachability distance | Keeps duplicate points finite. scikit-learn uses the same constant. |
| **Global k-NN baseline** at the 98th percentile of reference k-distances | Gives a concrete "global threshold" detector to compare against. |
| Seeded data generator | Every run of the CLI and the tests produces identical numbers, and the demo's seed setting makes its live stream repeatable. |
| One module shared by the browser and Node | The demo and the tests run literally the same LOF code. |

**The simulated data** (`src/scenario.js`): 3 scaled features per host-hour (outbound bytes, unique destinations, processes spawned). Proxies: 60 points, wide spread. Workstations: 150, medium. Kiosks: 80, tight. Units are arbitrary; LOF only uses relative distances.

## 8. What the results show

- **LOF catches the locally anomalous kiosk the global rule misses.** The beacon sits 0.50 from its nearest kiosk, closer than two neighbouring proxies typically sit (0.60). Its k-distance (0.73) is below the global cutoff (1.92), so the global rule sees nothing unusual. Its 10 neighbours are all kiosks and are about 3× denser than it is, so LOF = 3.00.
- **A global threshold puts its false alarms in the wrong places.** On 2,000 ordinary host-hours, both detectors raise a similar number of false alarms (LOF 1.9%, global 1.7%). But the global rule raises **all** of them on proxies (10.9% of proxy hours) and is blind inside the kiosk group (0.0%). LOF spreads them evenly across groups (1.0–2.1%).
- **The beacon result is stable across k.** It stays between 2.5 and 3.1 from k = 4 to k = 30 and is caught at every value.
- **Matches expectations from the paper:** the slow & low attacker is missed and the backup job is a false alarm, as Sections IX-C and IX-D predict.

## 9. Known limitations

- **Synthetic data.** The network is simulated with Gaussian peer groups. Real telemetry is messier, heavier-tailed and changes over time.
- **Three features.** Real EDR features number in the dozens; distance-based methods degrade as dimensions grow (Section IX-B).
- **Brute-force search.** Fine at 290 points; a 10,000-host organisation produces about 240,000 host-hours a day, which needs approximate search, indexes or a GPU.
- **Static reference.** No drift handling or retraining.
- **Fixed k and τ.** Chosen by hand. LOF's sensitivity to k is a documented weakness (Section IX-A).
- **No explanation of which feature caused an alert,** only which peers the host was compared with.
- **The 3D demo needs WebGL** and loads Three.js from a CDN.

## 10. What we'd do with more time

1. Run on a real dataset such as BETH and report precision, recall and false-alarm rate.
2. Incremental LOF for streaming data (Pokrajac et al.).
3. Approximate neighbour search (HNSW) and a GPU path, and measure how they change rankings near the threshold.
4. Choose k per peer group, or use LoOP's probabilistic scores.
5. Per-feature explanations by recomputing the score with each feature removed.

## License

MIT for the code in this repository. Three.js is MIT-licensed by its authors.
