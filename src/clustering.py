"""Machine behavioral profile construction, Hellinger K-Means, and JSD validation."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import assert_no_forbidden_features, format_feature_key


def build_machine_distribution_matrix(
    exec_events_df: pd.DataFrame,
    feature_col: str = "ancestry_path",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-machine count and probability matrices over a behavioral column.

    Returns (counts_df, probs_df), each indexed by sorted `machine_id` (30 rows)
    with columns equal to sorted distinct values of `feature_col` (e.g. 25
    ordered ancestry paths in reference). Each row of `probs_df` sums to 1.0.
    """
    assert_no_forbidden_features([feature_col])

    counts_by_machine: dict[str, Counter[str]] = defaultdict(Counter)
    all_keys: set[str] = set()

    for machine_id, raw_val in zip(
        exec_events_df["machine_id"],
        exec_events_df[feature_col],
    ):
        key = format_feature_key(raw_val)
        counts_by_machine[machine_id][key] += 1
        all_keys.add(key)

    machines = sorted(counts_by_machine)
    columns = sorted(all_keys)
    rows = [[counts_by_machine[m][col] for col in columns] for m in machines]

    counts_df = pd.DataFrame(
        rows,
        index=pd.Index(machines, name="machine_id"),
        columns=columns,
        dtype="int64",
    )
    probs_df = counts_df.div(counts_df.sum(axis=1), axis=0)
    return counts_df, probs_df


def to_hellinger_vectors(probs_df: pd.DataFrame) -> pd.DataFrame:
    """Apply element-wise sqrt(p) so Euclidean distance equals sqrt(2) * Hellinger distance."""
    assert_no_forbidden_features(probs_df.columns)
    return np.sqrt(probs_df)


def _canonicalize_labels(labels: np.ndarray) -> np.ndarray:
    """Relabel cluster IDs to 0..K-1 ordered by first appearance for determinism."""
    mapping: dict[int, int] = {}
    out = np.empty_like(labels, dtype=np.int64)
    for idx, raw_lbl in enumerate(labels):
        lbl = int(raw_lbl)
        if lbl not in mapping:
            mapping[lbl] = len(mapping)
        out[idx] = mapping[lbl]
    return out


def pairwise_jsd_matrix(probs: np.ndarray) -> np.ndarray:
    """Compute the N x N base-2 Jensen-Shannon Distance matrix in [0, 1]."""
    p = np.asarray(probs, dtype=np.float64)
    n = p.shape[0]
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        pi = p[i]
        for j in range(i + 1, n):
            pj = p[j]
            m = 0.5 * (pi + pj)
            mask_i = pi > 0.0
            mask_j = pj > 0.0
            kl_i = float(np.sum(pi[mask_i] * np.log2(pi[mask_i] / m[mask_i])))
            kl_j = float(np.sum(pj[mask_j] * np.log2(pj[mask_j] / m[mask_j])))
            js = max(0.0, 0.5 * (kl_i + kl_j))
            d = float(np.sqrt(js))
            dist[i, j] = d
            dist[j, i] = d
    return dist


def pairwise_euclidean_matrix(X: np.ndarray) -> np.ndarray:
    """Compute the N x N pairwise Euclidean distance matrix."""
    arr = np.asarray(X, dtype=np.float64)
    diff = arr[:, None, :] - arr[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def agglomerative_linkage_tree(
    dist_matrix: np.ndarray,
    linkage: str = "average",
) -> list[tuple[int, int, float, int]]:
    """Run agglomerative clustering and return scipy-style linkage rows.

    Each row is (left_node_id, right_node_id, merge_distance, merged_size),
    where leaves are 0..N-1 and step i creates node N + i.
    """
    if linkage not in {"average", "complete", "single"}:
        raise ValueError(f"Unsupported linkage: {linkage!r}")

    D = np.asarray(dist_matrix, dtype=np.float64)
    n = D.shape[0]
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    next_cid = n
    rows: list[tuple[int, int, float, int]] = []

    while len(clusters) > 1:
        cids = sorted(clusters)
        best_pair: tuple[int, int] | None = None
        best_dist = float("inf")

        for a_idx in range(len(cids)):
            ca = cids[a_idx]
            ma = clusters[ca]
            for b_idx in range(a_idx + 1, len(cids)):
                cb = cids[b_idx]
                mb = clusters[cb]
                sub = D[np.ix_(ma, mb)]
                if linkage == "average":
                    d = float(np.mean(sub))
                elif linkage == "complete":
                    d = float(np.max(sub))
                else:
                    d = float(np.min(sub))
                if d < best_dist:
                    best_dist = d
                    best_pair = (ca, cb)

        assert best_pair is not None
        ca, cb = best_pair
        merged = clusters.pop(ca) + clusters.pop(cb)
        clusters[next_cid] = merged
        rows.append((ca, cb, best_dist, len(merged)))
        next_cid += 1

    return rows


def agglomerative_hierarchical(
    dist_matrix: np.ndarray,
    linkage: str = "average",
) -> tuple[list[tuple[int, float]], dict[int, np.ndarray]]:
    """Run deterministic bottom-up agglomerative clustering on a precomputed distance matrix.

    Supports linkage in {"average", "complete", "single"}.
    Returns:
      - merge_history: list of (k_after_merge, merge_distance) from K = N-1 down to 1
      - labels_by_k: dict mapping each K in 1..N to canonical cluster labels (length N)
    """
    if linkage not in {"average", "complete", "single"}:
        raise ValueError(f"Unsupported linkage: {linkage!r}")

    D = np.asarray(dist_matrix, dtype=np.float64)
    n = D.shape[0]
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    next_cid = n

    def _labels_from_clusters(cur_clusters: dict[int, list[int]]) -> np.ndarray:
        lbls = np.empty(n, dtype=np.int64)
        for cid, members in cur_clusters.items():
            for idx in members:
                lbls[idx] = cid
        return _canonicalize_labels(lbls)

    labels_by_k: dict[int, np.ndarray] = {n: _labels_from_clusters(clusters)}
    merge_history: list[tuple[int, float]] = []

    while len(clusters) > 1:
        cids = sorted(clusters)
        best_pair: tuple[int, int] | None = None
        best_dist = float("inf")

        for a_idx in range(len(cids)):
            ca = cids[a_idx]
            ma = clusters[ca]
            for b_idx in range(a_idx + 1, len(cids)):
                cb = cids[b_idx]
                mb = clusters[cb]
                sub = D[np.ix_(ma, mb)]
                if linkage == "average":
                    d = float(np.mean(sub))
                elif linkage == "complete":
                    d = float(np.max(sub))
                else:
                    d = float(np.min(sub))
                if d < best_dist:
                    best_dist = d
                    best_pair = (ca, cb)

        assert best_pair is not None
        ca, cb = best_pair
        merged = clusters.pop(ca) + clusters.pop(cb)
        clusters[next_cid] = merged
        next_cid += 1

        k_now = len(clusters)
        merge_history.append((k_now, best_dist))
        labels_by_k[k_now] = _labels_from_clusters(clusters)

    return merge_history, labels_by_k


def _kmeans_plus_plus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centroids = np.empty((k, X.shape[1]), dtype=np.float64)
    first = int(rng.integers(0, n))
    centroids[0] = X[first]

    for c in range(1, k):
        diff = X[:, None, :] - centroids[None, :c, :]
        sq_dists = np.min(np.sum(diff * diff, axis=-1), axis=1)
        total = float(np.sum(sq_dists))
        if total <= 0.0:
            chosen = int(rng.integers(0, n))
        else:
            probs = sq_dists / total
            chosen = int(rng.choice(n, p=probs))
        centroids[c] = X[chosen]
    return centroids


def fit_hellinger_kmeans(
    hellinger_X: np.ndarray,
    k: int,
    *,
    n_init: int = 50,
    max_iter: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit multi-restart k-means++ on Hellinger-transformed machine vectors (sqrt(p)).

    Returns (canonical_labels, centroids_aligned_to_labels, best_inertia).
    """
    X = np.asarray(hellinger_X, dtype=np.float64)
    n = X.shape[0]
    if not (1 <= k <= n):
        raise ValueError(f"k must be in [1, {n}], got {k}")

    rng = np.random.default_rng(seed)
    best_labels: np.ndarray | None = None
    best_centroids: np.ndarray | None = None
    best_inertia = float("inf")

    for _ in range(n_init):
        centroids = _kmeans_plus_plus_init(X, k, rng)
        labels = np.zeros(n, dtype=np.int64)

        for _ in range(max_iter):
            diff = X[:, None, :] - centroids[None, :, :]
            sq_dists = np.sum(diff * diff, axis=-1)
            new_labels = np.argmin(sq_dists, axis=1)

            # Repair any empty cluster by reassigning the worst-fit point.
            for c in range(k):
                if not np.any(new_labels == c):
                    min_sq = sq_dists[np.arange(n), new_labels]
                    farthest = int(np.argmax(min_sq))
                    new_labels[farthest] = c

            new_centroids = np.vstack([X[new_labels == c].mean(axis=0) for c in range(k)])
            if np.array_equal(new_labels, labels) and np.allclose(new_centroids, centroids):
                labels = new_labels
                centroids = new_centroids
                break
            labels = new_labels
            centroids = new_centroids

        inertia = float(np.sum((X - centroids[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centroids = centroids.copy()

    assert best_labels is not None and best_centroids is not None
    canonical = _canonicalize_labels(best_labels)
    aligned_centroids = np.vstack([X[canonical == c].mean(axis=0) for c in range(k)])
    return canonical, aligned_centroids, best_inertia


def predict_hellinger_kmeans(
    hellinger_X: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Assign Hellinger-transformed machine vectors to their nearest learned centroid."""
    X = np.asarray(hellinger_X, dtype=np.float64)
    C = np.asarray(centroids, dtype=np.float64)
    diff = X[:, None, :] - C[None, :, :]
    sq_dists = np.sum(diff * diff, axis=-1)
    return np.argmin(sq_dists, axis=1)


def silhouette_score_precomputed(dist_matrix: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean silhouette score from a precomputed N x N distance matrix."""
    D = np.asarray(dist_matrix, dtype=np.float64)
    lbls = np.asarray(labels, dtype=np.int64)
    unique_lbls = np.unique(lbls)
    n = D.shape[0]
    if len(unique_lbls) < 2 or len(unique_lbls) >= n:
        return 0.0

    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ci = lbls[i]
        same_mask = (lbls == ci)
        same_mask[i] = False
        if not np.any(same_mask):
            scores[i] = 0.0
            continue
        a_i = float(np.mean(D[i, same_mask]))
        b_i = min(
            float(np.mean(D[i, lbls == cj]))
            for cj in unique_lbls
            if cj != ci
        )
        denom = max(a_i, b_i)
        scores[i] = 0.0 if denom == 0.0 else (b_i - a_i) / denom
    return float(np.mean(scores))


def adjusted_rand_index(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Compute exact Adjusted Rand Index (ARI) between two clusterings of equal length."""
    a = np.asarray(labels_a, dtype=np.int64)
    b = np.asarray(labels_b, dtype=np.int64)
    n = len(a)
    if n < 2:
        return 1.0

    def _comb2(x: int) -> int:
        return x * (x - 1) // 2

    contingency: Counter[tuple[int, int]] = Counter(zip(a.tolist(), b.tolist()))
    row_sums: Counter[int] = Counter(a.tolist())
    col_sums: Counter[int] = Counter(b.tolist())

    sum_comb_ij = sum(_comb2(v) for v in contingency.values())
    sum_comb_a = sum(_comb2(v) for v in row_sums.values())
    sum_comb_b = sum(_comb2(v) for v in col_sums.values())
    total_comb = _comb2(n)

    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if denom == 0.0:
        return 1.0 if sum_comb_ij == expected else 0.0
    return float((sum_comb_ij - expected) / denom)


def fit_machine_groups(
    reference_exec_df: pd.DataFrame,
    k: int = 3,
    *,
    n_init: int = 50,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Group machines from reference exec events using Hellinger K-Means.

    Returns (groups_df, centroids, path_columns) where groups_df has exact
    columns ['machine_id', 'group_id'] sorted by machine_id.
    """
    _, probs_df = build_machine_distribution_matrix(reference_exec_df, "ancestry_path")
    hellinger_df = to_hellinger_vectors(probs_df)
    labels, centroids, _ = fit_hellinger_kmeans(
        hellinger_df.to_numpy(),
        k=k,
        n_init=n_init,
        seed=seed,
    )
    groups_df = pd.DataFrame(
        {
            "machine_id": probs_df.index.tolist(),
            "group_id": labels.astype(int).tolist(),
        }
    )
    return groups_df, centroids, list(probs_df.columns)


def save_machine_groups(
    groups_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Validate and save machine_groups.csv with exact columns machine_id,group_id."""
    if list(groups_df.columns) != ["machine_id", "group_id"]:
        raise ValueError(f"Expected columns ['machine_id', 'group_id'], got {list(groups_df.columns)}")
    if groups_df["machine_id"].isna().any() or groups_df["group_id"].isna().any():
        raise ValueError("machine_groups.csv cannot contain null values")
    if groups_df["machine_id"].nunique() != len(groups_df):
        raise ValueError("Duplicate machine_id rows detected")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    groups_df.to_csv(out, index=False)
    return out
