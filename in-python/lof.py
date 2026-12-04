"""
lof.py: Local Outlier Factor, a line-for-line Python port of src/lof.js.

Implements the algorithm of Breunig et al. (SIGMOD 2000) as Section IV of the
paper describes it, with no third-party packages:

    fit(reference, k)      Steps 1-3 on a reference set of normal behaviour:
                           k nearest neighbours, k-distance, reachability
                           distance and local reachability density (lrd).
    score(model, q)        Novelty mode: scores an unseen point q against the
                           fixed reference. q is never added to the reference.
    batch_scores(model)    Batch mode: the LOF of every reference point against
                           the others (used for the paper's worked example).

Neighbour search is brute force. Neighbour sets keep exactly k points; ties at
the k-distance are broken by reference index, the same as the JavaScript
version and scikit-learn. Arithmetic is done in the same order as the
JavaScript version, so both produce the same scores.
"""
import math

# Added to the mean reachability distance before inverting it, so duplicate
# points give a huge but finite density. scikit-learn uses the same constant.
EPS = 1e-10


def euclidean(a, b):
    """Euclidean distance between two equal-length sequences."""
    s = 0.0
    for x, y in zip(a, b):
        d = x - y
        s += d * d
    return math.sqrt(s)


def k_nearest(points, q, k, skip=-1):
    """Brute-force k nearest neighbours of q. Returns [(index, dist)] sorted by distance, then index."""
    cand = [(j, euclidean(q, p)) for j, p in enumerate(points) if j != skip]
    cand.sort(key=lambda c: (c[1], c[0]))
    return cand[:k]


def _check_points(points, name):
    if not points:
        raise TypeError(f"{name} must be a non-empty list of points")
    m = len(points[0])
    for p in points:
        if len(p) != m:
            raise TypeError(f"every point in {name} must have {m} features")
        for v in p:
            if not math.isfinite(v):
                raise TypeError(f"{name} contains a non-finite value")
    return m


class LOFModel:
    """A fitted reference set: neighbours, k-distances and local reachability densities."""

    def __init__(self, reference, k, dims, neighbors, k_distance, lrd):
        self.reference = reference
        self.k = k
        self.dims = dims
        self.neighbors = neighbors      # per point: [(index, dist)] of its k nearest neighbours
        self.k_distance = k_distance    # per point: distance to its k-th neighbour
        self.lrd = lrd                  # per point: local reachability density


def fit(reference, k):
    """Fit LOF on a reference set (novelty mode, Steps 1-3 of Section IV)."""
    m = _check_points(reference, "reference")
    n = len(reference)
    if not isinstance(k, int) or k < 1 or k >= n:
        raise ValueError(f"k must be an integer from 1 to {n - 1}")

    # Step 1: k nearest neighbours of every point (excluding itself) and its k-distance.
    neighbors, k_distance = [], []
    for i in range(n):
        nb = k_nearest(reference, reference[i], k, i)
        neighbors.append(nb)
        k_distance.append(nb[k - 1][1])

    # Steps 2-3: reach-dist_k(p, o) = max{k-distance(o), d(p, o)};
    # lrd_k(p) = 1 / mean of those reachability distances.
    lrd = []
    for i in range(n):
        total = 0.0
        for o, dist in neighbors[i]:
            total += max(k_distance[o], dist)
        lrd.append(1 / (total / k + EPS))

    return LOFModel(reference, k, m, neighbors, k_distance, lrd)


def score(model, q):
    """Score an unseen point against a fitted reference (novelty mode, Step 4)."""
    if len(q) != model.dims:
        raise TypeError(f"query must have {model.dims} features")
    k = model.k
    nb = k_nearest(model.reference, q, k)
    reach_sum, lrd_sum, reach = 0.0, 0.0, []
    for o, dist in nb:
        r = max(model.k_distance[o], dist)
        reach.append(r)
        reach_sum += r
        lrd_sum += model.lrd[o]
    lrd_q = 1 / (reach_sum / k + EPS)
    mean_neighbor_lrd = lrd_sum / k
    return {
        "lof": mean_neighbor_lrd / lrd_q,
        "lrd": lrd_q,
        "mean_neighbor_lrd": mean_neighbor_lrd,
        "k_distance": nb[k - 1][1],
        "neighbors": [o for o, _ in nb],
        "neighbor_distances": [d for _, d in nb],
        "reach_distances": reach,
    }


def batch_scores(model):
    """Batch mode: LOF of every reference point, each compared with the others."""
    out = []
    for i, nb in enumerate(model.neighbors):
        s = 0.0
        for o, _ in nb:
            s += model.lrd[o]
        out.append((s / model.k) / model.lrd[i])
    return out


def global_knn_threshold(model, quantile=0.98):
    """Baseline: flag q when its k-distance exceeds this quantile of the reference k-distances."""
    s = sorted(model.k_distance)
    return s[math.floor(quantile * (len(s) - 1))]
