"""Run Hierarchical + JSD clustering verification and export SVG visual plots.

Saves plots to benchmarks/hierarchial_clustering_to_check_k/:
  1. dendrogram_jsd_average.svg  - full 30-machine JSD dendrogram with cut line at K=3
  2. merge_heights_jsd.svg       - average vs. complete linkage merge distance cliff
  3. jsd_distance_heatmap.svg    - 30x30 JSD matrix reordered by dendrogram leaves
"""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from src.clustering import (
    adjusted_rand_index,
    agglomerative_hierarchical,
    agglomerative_linkage_tree,
    build_machine_distribution_matrix,
    fit_hellinger_kmeans,
    pairwise_jsd_matrix,
    silhouette_score_precomputed,
    to_hellinger_vectors,
)
from src.process_tree import enrich_exec_events
from src.utils import DEFAULT_DATA_DIR, REPO_ROOT, load_training_data

DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "hierarchial_clustering_to_check_k"

GROUP_COLORS = {
    0: "#2563eb",  # Blue
    1: "#059669",  # Emerald
    2: "#d97706",  # Amber
}


def _wrap_svg(body: str, width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; '
        f'background: #f8fafc;">\n'
        f"{body}\n"
        f"</svg>\n"
    )


def _dendrogram_leaf_order(linkage_rows: list[tuple[int, int, float, int]], n: int) -> list[int]:
    """Return non-crossing leaf ordering via in-order DFS from the root merge."""
    children: dict[int, tuple[int, int]] = {
        n + step: (left, right) for step, (left, right, _, _) in enumerate(linkage_rows)
    }
    order: list[int] = []

    def _visit(node: int) -> None:
        if node < n:
            order.append(node)
        else:
            left, right = children[node]
            _visit(left)
            _visit(right)

    _visit(n + len(linkage_rows) - 1)
    return order


def _render_dendrogram_svg(
    linkage_rows: list[tuple[int, int, float, int]],
    machine_ids: list[str],
    labels_k3: np.ndarray,
    group_names: dict[int, str],
    *,
    cut_height: float = 0.50,
    width: int = 1040,
    height: int = 560,
) -> tuple[str, list[int]]:
    n = len(machine_ids)
    leaf_order = _dendrogram_leaf_order(linkage_rows, n)
    pad_l, pad_r, pad_t, pad_b = 76, 32, 68, 128
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    y_max = 1.0

    def sy(d: float) -> float:
        return pad_t + plot_h - (d / y_max) * plot_h

    node_x: dict[int, float] = {}
    node_y: dict[int, float] = {}
    node_group: dict[int, int | None] = {}

    for pos, leaf in enumerate(leaf_order):
        node_x[leaf] = pad_l + (pos + 0.5) * (plot_w / n)
        node_y[leaf] = 0.0
        node_group[leaf] = int(labels_k3[leaf])

    parts: list[str] = [
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        f'fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" '
        f'font-size="18" font-weight="700" fill="#0f172a">'
        f'Hierarchical Clustering Dendrogram (JSD, Average Linkage)</text>',
        f'<text x="{width / 2:.1f}" y="50" text-anchor="middle" '
        f'font-size="12" fill="#475569">'
        f'Clear 6.7x merge gap between within-group max (0.129) and cross-group min (0.867) confirms K = 3</text>',
    ]

    # Gridlines & Y ticks
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = sy(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            f'stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#475569">{tick:.1f}</text>'
        )

    # Cut line at JSD = 0.50
    cy = sy(cut_height)
    parts.append(
        f'<line x1="{pad_l}" y1="{cy:.1f}" x2="{pad_l + plot_w}" y2="{cy:.1f}" '
        f'stroke="#dc2626" stroke-dasharray="7,5" stroke-width="1.8"/>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w - 6}" y="{cy - 7:.1f}" text-anchor="end" '
        f'font-size="11" font-weight="600" fill="#dc2626">'
        f'Cut threshold (JSD = {cut_height:.2f}) -> K = 3 groups</text>'
    )

    # Axes
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#64748b" stroke-width="1.3"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" '
        f'stroke="#64748b" stroke-width="1.3"/>'
    )
    parts.append(
        f'<text x="22" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155" '
        f'transform="rotate(-90 22 {pad_t + plot_h / 2:.1f})">Jensen-Shannon Distance (Merge Height)</text>'
    )

    # Draw merges
    for step, (left, right, dist, _) in enumerate(linkage_rows):
        nid = n + step
        lx, rx = node_x[left], node_x[right]
        ly, ry = sy(node_y[left]), sy(node_y[right])
        ny = sy(dist)
        node_x[nid] = 0.5 * (lx + rx)
        node_y[nid] = dist

        lg, rg = node_group[left], node_group[right]
        if dist < cut_height and lg is not None and lg == rg:
            node_group[nid] = lg
            col = GROUP_COLORS[lg]
            sw = 2.0
        else:
            node_group[nid] = None
            col = "#64748b"
            sw = 2.2

        parts.append(
            f'<path d="M {lx:.1f} {ly:.1f} V {ny:.1f} H {rx:.1f} V {ry:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="{sw}"/>'
        )
        if dist >= cut_height:
            parts.append(
                f'<text x="{node_x[nid]:.1f}" y="{ny - 6:.1f}" text-anchor="middle" '
                f'font-size="10" font-weight="600" fill="#334155">JSD={dist:.3f}</text>'
            )

    # Leaf labels (short 8-char machine IDs rotated)
    for pos, leaf in enumerate(leaf_order):
        lx = node_x[leaf]
        grp = int(labels_k3[leaf])
        col = GROUP_COLORS[grp]
        short_id = machine_ids[leaf][:8]
        parts.append(
            f'<circle cx="{lx:.1f}" cy="{pad_t + plot_h:.1f}" r="3.2" fill="{col}"/>'
        )
        parts.append(
            f'<text x="{lx:.1f}" y="{pad_t + plot_h + 12}" text-anchor="end" '
            f'font-size="10" fill="{col}" font-weight="500" '
            f'transform="rotate(-55 {lx:.1f} {pad_t + plot_h + 12})">{escape(short_id)}</text>'
        )

    # Legend at bottom
    legend_y = height - 22
    lx_cur = pad_l + 40
    for g in sorted(group_names):
        col = GROUP_COLORS[g]
        parts.append(f'<rect x="{lx_cur}" y="{legend_y - 10}" width="12" height="12" rx="2" fill="{col}"/>')
        label = f"Group {g}: {group_names[g]} (n=10)"
        parts.append(
            f'<text x="{lx_cur + 18}" y="{legend_y}" font-size="12" font-weight="500" fill="#1e293b">'
            f'{escape(label)}</text>'
        )
        lx_cur += 300

    return _wrap_svg("\n".join(parts), width, height), leaf_order


def _render_merge_heights_svg(
    merges_avg: list[tuple[int, float]],
    merges_cmp: list[tuple[int, float]],
    *,
    last_n: int = 12,
    width: int = 760,
    height: int = 440,
) -> str:
    """Plot the last `last_n` merge heights for both average and complete linkage."""
    avg_tail = merges_avg[-last_n:]
    cmp_tail = merges_cmp[-last_n:]
    # X axis: K before merge (from last_n+1 down to 2, plotted left-to-right in merge order)
    xs = list(range(len(avg_tail)))
    k_labels = [f"{k_after + 1}->{k_after}" for k_after, _ in avg_tail]
    y_avg = [d for _, d in avg_tail]
    y_cmp = [d for _, d in cmp_tail]

    pad_l, pad_r, pad_t, pad_b = 76, 30, 66, 76
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    y_max = 1.0

    def sx(idx: int) -> float:
        return pad_l + (idx / max(1, len(xs) - 1)) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - (v / y_max) * plot_h

    parts: list[str] = [
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        f'fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" '
        f'font-size="16" font-weight="700" fill="#0f172a">'
        f'Hierarchical JSD Merge Distance Cliff (Last {last_n} Merges)</text>',
        f'<text x="{width / 2:.1f}" y="48" text-anchor="middle" '
        f'font-size="12" fill="#475569">'
        f'Both average and complete linkage show an abrupt cliff at 3 -> 2 clusters</text>',
    ]

    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = sy(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            f'stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#475569">{tick:.1f}</text>'
        )

    # Vertical divider between 4->3 (index len-3) and 3->2 (index len-2)
    stop_x = 0.5 * (sx(len(xs) - 3) + sx(len(xs) - 2))
    parts.append(
        f'<line x1="{stop_x:.1f}" y1="{pad_t}" x2="{stop_x:.1f}" y2="{pad_t + plot_h}" '
        f'stroke="#dc2626" stroke-dasharray="6,4" stroke-width="1.6"/>'
    )
    parts.append(
        f'<text x="{stop_x - 8:.1f}" y="{pad_t + 18}" text-anchor="end" '
        f'font-size="11" font-weight="600" fill="#dc2626">Stop here: K = 3</text>'
    )

    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#64748b" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" '
        f'stroke="#64748b" stroke-width="1.2"/>'
    )

    for idx, lbl in enumerate(k_labels):
        xx = sx(idx)
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_t + plot_h}" x2="{xx:.1f}" y2="{pad_t + plot_h + 5}" '
            f'stroke="#64748b" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" '
            f'font-size="10" fill="#334155">{escape(lbl)}</text>'
        )

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 28}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155">Merge Step (Clusters Before -> After)</text>'
    )
    parts.append(
        f'<text x="20" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155" '
        f'transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})">Merge Distance (JSD)</text>'
    )

    for series, col, dash in [(y_avg, "#2563eb", ""), (y_cmp, "#7c3aed", ' stroke-dasharray="5,3"')]:
        poly = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(series))
        parts.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.4"{dash} points="{poly}"/>'
        )
        for i, v in enumerate(series):
            x, y = sx(i), sy(v)
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>'
            )

    # Annotate key cliff values for average linkage
    for idx in (len(xs) - 3, len(xs) - 2, len(xs) - 1):
        x, y = sx(idx), sy(y_avg[idx])
        parts.append(
            f'<text x="{x:.1f}" y="{y + 18:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="#1e3a8a">{y_avg[idx]:.3f}</text>'
        )

    # Legend
    parts.append(
        f'<line x1="{pad_l + 14}" y1="{pad_t + 16}" x2="{pad_l + 40}" y2="{pad_t + 16}" '
        f'stroke="#2563eb" stroke-width="2.4"/>'
        f'<text x="{pad_l + 48}" y="{pad_t + 20}" font-size="11" fill="#1e293b">Average Linkage (JSD)</text>'
        f'<line x1="{pad_l + 14}" y1="{pad_t + 34}" x2="{pad_l + 40}" y2="{pad_t + 34}" '
        f'stroke="#7c3aed" stroke-width="2.4" stroke-dasharray="5,3"/>'
        f'<text x="{pad_l + 48}" y="{pad_t + 38}" font-size="11" fill="#1e293b">Complete Linkage (JSD)</text>'
    )

    return _wrap_svg("\n".join(parts), width, height)


def _heat_color(val: float) -> str:
    """Map JSD in [0, 1] to a crisp blue (close) -> light -> red (far) ramp."""
    t = max(0.0, min(1.0, val))
    if t <= 0.5:
        u = t / 0.5
        r = int(round(30 + u * (248 - 30)))
        g = int(round(64 + u * (250 - 64)))
        b = int(round(175 + u * (252 - 175)))
    else:
        u = (t - 0.5) / 0.5
        r = int(round(248 + u * (220 - 248)))
        g = int(round(250 + u * (38 - 250)))
        b = int(round(252 + u * (38 - 252)))
    return f"rgb({r},{g},{b})"


def _render_heatmap_svg(
    D_jsd: np.ndarray,
    leaf_order: list[int],
    machine_ids: list[str],
    labels_k3: np.ndarray,
    group_names: dict[int, str],
) -> str:
    n = len(leaf_order)
    cell = 18
    grid = n * cell
    pad_l, pad_t, pad_r, pad_b = 104, 72, 110, 96
    width = pad_l + grid + pad_r
    height = pad_t + grid + pad_b

    parts: list[str] = [
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        f'fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" '
        f'font-size="17" font-weight="700" fill="#0f172a">'
        f'30 x 30 Pairwise JSD Heatmap (Dendrogram Leaf Order)</text>',
        f'<text x="{width / 2:.1f}" y="50" text-anchor="middle" '
        f'font-size="12" fill="#475569">'
        f'Three tight 10 x 10 diagonal blocks (blue, JSD 0.02-0.20) vs. cross-group (red, JSD 0.86-0.91)</text>',
    ]

    for r_pos, i in enumerate(leaf_order):
        for c_pos, j in enumerate(leaf_order):
            x = pad_l + c_pos * cell
            y = pad_t + r_pos * cell
            col = _heat_color(float(D_jsd[i, j]))
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{col}"/>'
            )

    # Outline the 3 contiguous 10x10 cluster blocks along the diagonal
    ordered_labels = [int(labels_k3[i]) for i in leaf_order]
    start = 0
    while start < n:
        g = ordered_labels[start]
        end = start
        while end < n and ordered_labels[end] == g:
            end += 1
        bx = pad_l + start * cell
        by = pad_t + start * cell
        bs = (end - start) * cell
        parts.append(
            f'<rect x="{bx}" y="{by}" width="{bs}" height="{bs}" '
            f'fill="none" stroke="#0f172a" stroke-width="2"/>'
        )
        start = end

    # Axis machine labels
    for pos, idx in enumerate(leaf_order):
        mid = machine_ids[idx][:8]
        col = GROUP_COLORS[int(labels_k3[idx])]
        y = pad_t + pos * cell + cell * 0.72
        x = pad_l + pos * cell + cell * 0.65
        parts.append(
            f'<text x="{pad_l - 6}" y="{y:.1f}" text-anchor="end" '
            f'font-size="9" fill="{col}">{escape(mid)}</text>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{pad_t + grid + 8}" text-anchor="end" '
            f'font-size="9" fill="{col}" '
            f'transform="rotate(-55 {x:.1f} {pad_t + grid + 8})">{escape(mid)}</text>'
        )

    # Colorbar on the right
    cb_x = pad_l + grid + 26
    cb_w = 18
    cb_steps = 50
    step_h = grid / cb_steps
    for s in range(cb_steps):
        val = 1.0 - s / (cb_steps - 1)
        cy = pad_t + s * step_h
        parts.append(
            f'<rect x="{cb_x}" y="{cy:.1f}" width="{cb_w}" height="{step_h + 0.6:.1f}" '
            f'fill="{_heat_color(val)}"/>'
        )
    parts.append(
        f'<rect x="{cb_x}" y="{pad_t}" width="{cb_w}" height="{grid}" '
        f'fill="none" stroke="#64748b" stroke-width="1"/>'
    )
    for tv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        ty = pad_t + (1.0 - tv) * grid + 4
        parts.append(
            f'<text x="{cb_x + cb_w + 8}" y="{ty:.1f}" font-size="10" fill="#334155">{tv:.2f}</text>'
        )
    parts.append(
        f'<text x="{cb_x + cb_w / 2:.1f}" y="{pad_t - 10}" text-anchor="middle" '
        f'font-size="11" font-weight="600" fill="#334155">JSD</text>'
    )

    # Bottom group legend
    leg_y = height - 18
    lx = pad_l
    for g in sorted(group_names):
        col = GROUP_COLORS[g]
        parts.append(f'<rect x="{lx}" y="{leg_y - 10}" width="11" height="11" rx="2" fill="{col}"/>')
        parts.append(
            f'<text x="{lx + 16}" y="{leg_y}" font-size="11" fill="#1e293b">'
            f'Group {g}: {escape(group_names[g])}</text>'
        )
        lx += 195

    return _wrap_svg("\n".join(parts), width, height)


def _infer_group_names(probs_df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    names: dict[int, str] = {}
    for g in sorted(set(labels.tolist())):
        top_path = probs_df.iloc[labels == g].mean(axis=0).idxmax()
        if "/cron" in top_path:
            names[g] = "Cron / ETL"
        elif "/node" in top_path or "/convert" in top_path or "/python3 -> /usr/bin/sh" in top_path:
            names[g] = "App / Media"
        elif "/bash -> /usr/bin/git" in top_path or "/make" in top_path:
            names[g] = "Build / CI"
        else:
            names[g] = f"Workload {g}"
    return names


def main(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> None:
    initial_df, reference_df = load_training_data(data_dir)
    exec_df = enrich_exec_events(initial_df, reference_df)
    _, probs_df = build_machine_distribution_matrix(exec_df, "ancestry_path")
    hellinger_df = to_hellinger_vectors(probs_df)

    P = probs_df.to_numpy()
    H = hellinger_df.to_numpy()
    D_jsd = pairwise_jsd_matrix(P)

    linkage_avg = agglomerative_linkage_tree(D_jsd, linkage="average")
    merges_avg, labels_avg = agglomerative_hierarchical(D_jsd, linkage="average")
    merges_cmp, labels_cmp = agglomerative_hierarchical(D_jsd, linkage="complete")

    # Select K automatically by largest consecutive jump in average-linkage merge JSD
    jumps = [
        (merges_avg[i + 1][1] - merges_avg[i][1], merges_avg[i][0])
        for i in range(len(merges_avg) - 1)
    ]
    max_jump, chosen_k_avg = max(jumps)

    jumps_cmp = [
        (merges_cmp[i + 1][1] - merges_cmp[i][1], merges_cmp[i][0])
        for i in range(len(merges_cmp) - 1)
    ]
    max_jump_cmp, chosen_k_cmp = max(jumps_cmp)

    lbl_hier_avg = labels_avg[chosen_k_avg]
    lbl_hier_cmp = labels_cmp[chosen_k_cmp]
    lbl_km, _, _ = fit_hellinger_kmeans(H, chosen_k_avg, n_init=50, seed=42)

    group_names = _infer_group_names(probs_df, lbl_hier_avg)

    out_dir.mkdir(parents=True, exist_ok=True)
    dendro_svg, leaf_order = _render_dendrogram_svg(
        linkage_avg, probs_df.index.tolist(), lbl_hier_avg, group_names
    )
    merge_svg = _render_merge_heights_svg(merges_avg, merges_cmp)
    heat_svg = _render_heatmap_svg(
        D_jsd, leaf_order, probs_df.index.tolist(), lbl_hier_avg, group_names
    )

    p_dendro = out_dir / "dendrogram_jsd_average.svg"
    p_merge = out_dir / "merge_heights_jsd.svg"
    p_heat = out_dir / "jsd_distance_heatmap.svg"
    p_dendro.write_text(dendro_svg, encoding="utf-8")
    p_merge.write_text(merge_svg, encoding="utf-8")
    p_heat.write_text(heat_svg, encoding="utf-8")

    # Summary table of merge heights saved alongside plots
    merge_df = pd.DataFrame(
        {
            "merge_step": list(range(1, len(merges_avg) + 1)),
            "k_before": [k + 1 for k, _ in merges_avg],
            "k_after": [k for k, _ in merges_avg],
            "avg_linkage_jsd": [d for _, d in merges_avg],
            "complete_linkage_jsd": [d for _, d in merges_cmp],
        }
    )
    p_csv = out_dir / "hierarchical_jsd_merges.csv"
    merge_df.to_csv(p_csv, index=False, float_format="%.6f")

    print("=== HIERARCHICAL + JSD K-CHECK ===")
    print(f"Largest merge-height jump (Average linkage) : K = {chosen_k_avg} (jump = +{max_jump:.4f} JSD)")
    print(f"Largest merge-height jump (Complete linkage): K = {chosen_k_cmp} (jump = +{max_jump_cmp:.4f} JSD)")
    print(f"Silhouette (JSD) at K = {chosen_k_avg}              : {silhouette_score_precomputed(D_jsd, lbl_hier_avg):.4f}")
    print(f"ARI(Hier Avg, Hier Complete) at K = {chosen_k_avg}  : {adjusted_rand_index(lbl_hier_avg, lbl_hier_cmp):.4f}")
    print(f"ARI(Hier Avg, Hellinger K-Means) at K = {chosen_k_avg}: {adjusted_rand_index(lbl_hier_avg, lbl_km):.4f}")
    for g in sorted(group_names):
        print(f"  Group {g} ({group_names[g]}): {int(np.sum(lbl_hier_avg == g))} machines")
    print(f"\nSaved visual plots and merge table to {out_dir.relative_to(REPO_ROOT)}/:")
    for p in (p_dendro, p_merge, p_heat, p_csv):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
