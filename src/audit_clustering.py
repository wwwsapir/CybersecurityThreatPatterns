"""Run the K=2..8 machine clustering audit on reference.events.jsonl.

Compares Hellinger K-Means against deterministic Agglomerative Hierarchical
Clustering + JSD across:
  1. Merge-height jumps (K = 10 -> 1)
  2. Silhouette scores & inertia (K = 2..8)
  3. Within-group vs. between-group JSD separation and daily event rates
  4. Multi-view agreement (ancestry_path vs. parent->child vs. executable)
  5. Cross-day stability (Days 1-3 vs. Days 4-7, and Days 1-5 vs. all 7 days)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.clustering import (
    adjusted_rand_index,
    agglomerative_hierarchical,
    build_machine_distribution_matrix,
    fit_hellinger_kmeans,
    pairwise_euclidean_matrix,
    pairwise_jsd_matrix,
    silhouette_score_precomputed,
    to_hellinger_vectors,
)
from src.process_tree import enrich_exec_events
from src.utils import DEFAULT_DATA_DIR, REPO_ROOT, load_training_data, utc_date_to_us

DEFAULT_BENCHMARK_PATH = REPO_ROOT / "benchmarks" / "kmeans_result_per_k.csv"


def main(
    data_dir: Path = DEFAULT_DATA_DIR,
    k_range: range = range(2, 9),
    benchmark_output_path: Path = DEFAULT_BENCHMARK_PATH,
) -> None:
    initial_df, reference_df = load_training_data(data_dir)
    exec_df = enrich_exec_events(initial_df, reference_df)
    exec_df["parent_child"] = list(
        zip(exec_df["parent_executable"], exec_df["executable"])
    )

    counts_df, probs_df = build_machine_distribution_matrix(exec_df, "ancestry_path")
    hellinger_df = to_hellinger_vectors(probs_df)

    P = probs_df.to_numpy()
    H = hellinger_df.to_numpy()
    D_jsd = pairwise_jsd_matrix(P)
    D_hel = pairwise_euclidean_matrix(H)

    # 1. Hierarchical + JSD merge heights
    merges_avg, hier_avg_labels = agglomerative_hierarchical(D_jsd, linkage="average")
    merges_cmp, hier_cmp_labels = agglomerative_hierarchical(D_jsd, linkage="complete")

    print("=== 1. HIERARCHICAL + JSD MERGE HEIGHTS (LAST 10 MERGES) ===")
    print(f"{'step':>10s} | {'avg_linkage_JSD':>15s} | {'complete_linkage_JSD':>20s}")
    for (k_a, d_a), (_, d_c) in zip(merges_avg[-10:], merges_cmp[-10:]):
        print(f"K={k_a + 1:2d} -> {k_a:2d} | {d_a:15.4f} | {d_c:20.4f}")

    # 2. K = 2..8 comparison: Hierarchical JSD vs. Hellinger K-Means
    print("\n=== 2. K = 2..8 AUDIT (HIERARCHICAL JSD vs. HELLINGER K-MEANS) ===")
    print(
        f"{'K':>2s} | {'KM_MinInertia':>13s} | {'KM_TotalDist':>12s} | "
        f"{'KM_Sil(Hel)':>11s} | {'KM_Sil(JSD)':>11s} | {'HierAvg_Sil':>11s} | {'ARI(KM,Hier)':>12s}"
    )
    merge_dist_from_k = {k_after + 1: d for k_after, d in merges_avg}
    km_results: dict[int, tuple[np.ndarray, float]] = {}
    benchmark_rows: list[dict[str, float | int]] = []
    best_k = 2
    best_sil = -1.0

    for k in k_range:
        lbl_avg = hier_avg_labels[k]
        lbl_cmp = hier_cmp_labels[k]
        lbl_km, centroids_km, inertia = fit_hellinger_kmeans(H, k, n_init=50, seed=42)
        km_results[k] = (lbl_km, inertia)

        point_dists = np.linalg.norm(H - centroids_km[lbl_km], axis=1)
        total_dist = float(np.sum(point_dists))
        mean_dist = float(np.mean(point_dists))

        sil_avg = silhouette_score_precomputed(D_jsd, lbl_avg)
        sil_cmp = silhouette_score_precomputed(D_jsd, lbl_cmp)
        sil_km_hel = silhouette_score_precomputed(D_hel, lbl_km)
        sil_km_jsd = silhouette_score_precomputed(D_jsd, lbl_km)
        ari = adjusted_rand_index(lbl_km, lbl_avg)

        if sil_km_jsd > best_sil:
            best_sil = sil_km_jsd
            best_k = k

        benchmark_rows.append(
            {
                "k": k,
                "min_inertia_sq_dist": inertia,
                "total_dist_to_centroid": total_dist,
                "mean_dist_to_centroid": mean_dist,
                "kmeans_silhouette_hellinger": sil_km_hel,
                "kmeans_silhouette_jsd": sil_km_jsd,
                "hier_avg_silhouette_jsd": sil_avg,
                "hier_complete_silhouette_jsd": sil_cmp,
                "hier_avg_merge_jsd_to_k_minus_1": merge_dist_from_k[k],
                "ari_kmeans_vs_hier_avg": ari,
            }
        )

        print(
            f"{k:2d} | {inertia:13.4f} | {total_dist:12.4f} | "
            f"{sil_km_hel:11.4f} | {sil_km_jsd:11.4f} | {sil_avg:11.4f} | {ari:12.4f}"
        )

    benchmark_df = pd.DataFrame(benchmark_rows)
    benchmark_output_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark_df.to_csv(benchmark_output_path, index=False, float_format="%.6f")
    print(f"\nSaved per-K clustering benchmark table to {benchmark_output_path.relative_to(REPO_ROOT)}")

    # 3. Within-group vs. between-group JSD & per-group daily rates at best_k
    best_labels, _ = km_results[best_k]
    within = []
    between = []
    n = len(best_labels)
    for i in range(n):
        for j in range(i + 1, n):
            if best_labels[i] == best_labels[j]:
                within.append(D_jsd[i, j])
            else:
                between.append(D_jsd[i, j])

    print(f"\n=== 3. SEPARATION & RATES AT BEST SILHOUETTE K = {best_k} ===")
    print(
        f"Within-group JSD : min={min(within):.4f}, mean={np.mean(within):.4f}, max={max(within):.4f}"
    )
    print(
        f"Between-group JSD: min={min(between):.4f}, mean={np.mean(between):.4f}, max={max(between):.4f}"
    )
    daily_rates = counts_df.sum(axis=1) / 7.0
    for g in range(best_k):
        mask = best_labels == g
        g_rates = daily_rates.iloc[mask]
        g_probs = probs_df.iloc[mask].mean(axis=0).sort_values(ascending=False)
        top3 = ", ".join(
            f"{'->'.join(p.split('/')[-1] for p in k.split(' -> '))} ({100*v:.1f}%)"
            for k, v in g_probs.head(3).items()
        )
        print(
            f"  Group {g}: n={int(mask.sum()):2d} | execs/day={g_rates.min():.1f}..{g_rates.max():.1f} "
            f"(mean {g_rates.mean():.1f}) | top paths: {top3}"
        )

    # 4. Multi-view agreement at best_k
    print(f"\n=== 4. MULTI-VIEW AGREEMENT AT K = {best_k} ===")
    for view in ("parent_child", "executable"):
        _, v_probs = build_machine_distribution_matrix(exec_df, view)
        v_hel = to_hellinger_vectors(v_probs).to_numpy()
        v_jsd = pairwise_jsd_matrix(v_probs.to_numpy())
        v_km, _, _ = fit_hellinger_kmeans(v_hel, best_k, n_init=50, seed=42)
        _, v_hier = agglomerative_hierarchical(v_jsd, linkage="average")
        print(
            f"  View={view:13s} ({v_probs.shape[1]:2d} dims) | "
            f"ARI(KM_view, KM_ancestry)={adjusted_rand_index(v_km, best_labels):.4f} | "
            f"ARI(Hier_view, KM_ancestry)={adjusted_rand_index(v_hier[best_k], best_labels):.4f} | "
            f"Sil(JSD)={silhouette_score_precomputed(v_jsd, v_km):.4f}"
        )

    # 5. Cross-day stability at best_k
    print(f"\n=== 5. TEMPORAL STABILITY AT K = {best_k} ===")
    day4_cutoff = utc_date_to_us(2026, 11, 4)
    day6_cutoff = utc_date_to_us(2026, 11, 6)

    def _cluster_subset(sub_df) -> np.ndarray:
        _, sp = build_machine_distribution_matrix(sub_df, "ancestry_path")
        sh = to_hellinger_vectors(sp).to_numpy()
        lbl, _, _ = fit_hellinger_kmeans(sh, best_k, n_init=50, seed=42)
        return lbl

    lbl_d13 = _cluster_subset(exec_df[exec_df["timestamp_us"] < day4_cutoff])
    lbl_d47 = _cluster_subset(exec_df[exec_df["timestamp_us"] >= day4_cutoff])
    lbl_d15 = _cluster_subset(exec_df[exec_df["timestamp_us"] < day6_cutoff])

    print(f"  ARI(Days 1-3 vs. Days 4-7)    = {adjusted_rand_index(lbl_d13, lbl_d47):.4f}")
    print(f"  ARI(Days 1-5 vs. All 7 days)  = {adjusted_rand_index(lbl_d15, best_labels):.4f}")
    print(f"  ARI(Days 1-3 vs. All 7 days)  = {adjusted_rand_index(lbl_d13, best_labels):.4f}")
    print(f"  ARI(Days 4-7 vs. All 7 days)  = {adjusted_rand_index(lbl_d47, best_labels):.4f}")


if __name__ == "__main__":
    main()
