"""
scenario.py: the synthetic network, a Python port of src/scenario.js.

Each point is one simulated host-hour with three scaled features:
    [0] outbound bytes   [1] unique destinations   [2] processes spawned

It uses the same seeded generator (mulberry32) and the same Box-Muller
transform as the JavaScript version, so the same seed gives the same
reference set and the same test cases in both languages.
"""
import math

import lof as LOF

_MASK = 0xFFFFFFFF


def _imul(a, b):
    return (a * b) & _MASK


def mulberry32(seed):
    """Seedable PRNG identical to the JavaScript mulberry32. Returns floats in [0, 1)."""
    state = [seed & _MASK]

    def rng():
        a = (state[0] + 0x6D2B79F5) & _MASK
        state[0] = a
        t = _imul(a ^ (a >> 15), 1 | a)
        t = ((t + _imul(t ^ (t >> 7), 61 | t)) & _MASK) ^ t
        return ((t ^ (t >> 14)) & _MASK) / 4294967296

    return rng


def gauss(rng):
    """Standard normal sample (Box-Muller)."""
    u = 1 - rng()
    v = rng()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


# c = centre, s = per-feature spread, n = reference size, w = share of live traffic
GROUPS = [
    {"id": "prx", "name": "Proxy servers", "prefix": "PRX", "c": [5.5, 3.2, 1.0],    "s": [1.1, 1.0, 0.9],    "n": 60,  "w": 0.16},
    {"id": "ws",  "name": "Workstations",  "prefix": "WS",  "c": [0, 0, 2.4],        "s": [0.55, 0.5, 0.6],   "n": 150, "w": 0.56},
    {"id": "pos", "name": "POS kiosks",    "prefix": "POS", "c": [-4.6, -2.6, -2.2], "s": [0.16, 0.14, 0.18], "n": 80,  "w": 0.28},
]


def sample(g, rng):
    return [c + gauss(rng) * s for c, s in zip(g["c"], g["s"])]


def make_reference(seed=7):
    """The reference set of normal behaviour: 290 host-hours. Default seed 7."""
    rng = mulberry32(seed)
    points, groups = [], []
    for gi, g in enumerate(GROUPS):
        for _ in range(g["n"]):
            points.append(sample(g, rng))
            groups.append(gi)
    return {"points": points, "groups": groups}


def normal_event(rng):
    """One ordinary host-hour drawn from the live traffic mix."""
    r = rng()
    gi = 0 if r < GROUPS[0]["w"] else 1 if r < GROUPS[0]["w"] + GROUPS[1]["w"] else 2
    return {"point": sample(GROUPS[gi], rng), "group": gi}


def _peer(rng, ref):
    g = GROUPS[1]
    return [c + gauss(rng) * s * 0.45 for c, s in zip(g["c"], g["s"])]


def _beacon(rng, ref):
    # Straight above the kiosk cloud on the destinations axis, exactly 0.50 from
    # its nearest reference kiosk (solved by bisection): only locally unusual.
    c = GROUPS[2]["c"]
    kiosks = [p for p, g in zip(ref["points"], ref["groups"]) if g == 2]
    jx = gauss(rng) * 0.04
    jz = gauss(rng) * 0.04
    lo, hi = 0.0, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        d = min(LOF.euclidean([c[0] + jx, c[1] + mid, c[2] + jz], q) for q in kiosks)
        if d < 0.5:
            lo = mid
        else:
            hi = mid
    return [c[0] + jx, c[1] + hi, c[2] + jz]


def _exfil(rng, ref):
    x = 2.7 + gauss(rng) * 0.15
    y = 0.4 + gauss(rng) * 0.15
    z = 2.4 + gauss(rng) * 0.2
    return [x, y, z]


def _lateral(rng, ref):
    x = -1 + gauss(rng) * 0.6
    y = 5.6 + gauss(rng) * 0.4
    z = 5.2 + gauss(rng) * 0.4
    return [x, y, z]


def _slow(rng, ref):
    # Stays within about one standard deviation of normal workstation behaviour.
    g = GROUPS[1]
    return [c + (1.1 if i == 0 else 0.5) * g["s"][i] * (0.8 + rng() * 0.4) for i, c in enumerate(g["c"])]


def _backup(rng, ref):
    x = 2.25 + gauss(rng) * 0.12
    y = -0.35 + gauss(rng) * 0.1
    z = 2.2 + gauss(rng) * 0.15
    return [x, y, z]


# Same order as the JavaScript CASES object, so the random stream lines up.
CASES = {
    "peer":    {"label": "Ordinary workstation hour", "truth": "normal", "group": 1, "generate": _peer},
    "beacon":  {"label": "Kiosk beaconing",           "truth": "attack", "group": 2, "generate": _beacon},
    "exfil":   {"label": "Overnight exfiltration",    "truth": "attack", "group": 1, "generate": _exfil},
    "lateral": {"label": "Lateral sweep",             "truth": "attack", "group": 1, "generate": _lateral},
    "slow":    {"label": "Slow & low intrusion",      "truth": "attack", "group": 1, "generate": _slow},
    "backup":  {"label": "Scheduled backup",          "truth": "benign", "group": 1, "generate": _backup},
}


def verdict(truth, flagged):
    """'tp' attack flagged, 'fp' non-attack flagged, 'miss' attack not flagged, 'ok' normal not flagged."""
    if flagged:
        return "tp" if truth == "attack" else "fp"
    return "miss" if truth == "attack" else "ok"
