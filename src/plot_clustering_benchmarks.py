"""Generate crisp vector SVG line graphs for every metric in benchmarks/kmeans_result_per_k.csv.

Uses only pandas and the Python standard library so results reproduce cleanly
without installing extra plotting packages or altering the global Python environment.
"""

from html import escape
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.clustering import (
    build_machine_distribution_matrix,
    fit_hellinger_kmeans,
    to_hellinger_vectors,
)
from src.process_tree import enrich_exec_events
from src.utils import DEFAULT_DATA_DIR, REPO_ROOT, load_training_data

DEFAULT_CSV_PATH = REPO_ROOT / "benchmarks" / "kmeans_result_per_k.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks"

GROUP_COLORS: dict[int, str] = {
    0: "#2563eb",  # Blue (Cron / ETL)
    1: "#059669",  # Emerald (App / Media)
    2: "#d97706",  # Amber (Build / CI)
}

METRIC_META: dict[str, tuple[str, str, str]] = {
    "min_inertia_sq_dist": (
        "K-Means Min Inertia (Squared Hellinger Dist)",
        "Sum of Squared Distances",
        "#2563eb",
    ),
    "total_dist_to_centroid": (
        "K-Means Total Distance to Centroid",
        "Total Euclidean Dist (Hellinger)",
        "#1d4ed8",
    ),
    "mean_dist_to_centroid": (
        "K-Means Mean Distance to Centroid",
        "Mean Euclidean Dist (Hellinger)",
        "#0284c7",
    ),
    "kmeans_silhouette_hellinger": (
        "K-Means Silhouette Score (Hellinger)",
        "Silhouette Score",
        "#059669",
    ),
    "kmeans_silhouette_jsd": (
        "K-Means Silhouette Score (JSD)",
        "Silhouette Score",
        "#10b981",
    ),
    "hier_avg_silhouette_jsd": (
        "Hierarchical (Average) Silhouette (JSD)",
        "Silhouette Score",
        "#7c3aed",
    ),
    "hier_complete_silhouette_jsd": (
        "Hierarchical (Complete) Silhouette (JSD)",
        "Silhouette Score",
        "#9333ea",
    ),
    "hier_avg_merge_jsd_to_k_minus_1": (
        "Hierarchical Merge JSD (K -> K-1)",
        "Merge Distance (JSD)",
        "#dc2626",
    ),
    "ari_kmeans_vs_hier_avg": (
        "Agreement: K-Means vs. Hierarchical (ARI)",
        "Adjusted Rand Index",
        "#d97706",
    ),
}


def _nice_bounds(ymin: float, ymax: float, n_ticks: int = 5) -> tuple[float, float, list[float]]:
    """Compute clean rounded axis limits and tick positions."""
    if ymax <= ymin:
        ymin, ymax = ymin - 0.5, ymax + 0.5
    span = ymax - ymin
    lo = max(0.0, ymin - 0.08 * span) if ymin >= 0.0 else ymin - 0.08 * span
    hi = ymax + 0.14 * span

    raw_step = (hi - lo) / max(1, n_ticks - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag

    tick_lo = math.floor(lo / step) * step
    if ymin >= 0.0 and tick_lo < 0.0:
        tick_lo = 0.0
    tick_hi = math.ceil(hi / step) * step

    ticks: list[float] = []
    cur = tick_lo
    while cur <= tick_hi + 1e-9 * step:
        ticks.append(round(cur, 10))
        cur += step
    return ticks[0], ticks[-1], ticks


def _fmt_num(val: float) -> str:
    if abs(val) >= 10.0:
        return f"{val:.1f}"
    if abs(val) >= 1.0:
        return f"{val:.2f}"
    return f"{val:.3f}"


def _render_panel_svg(
    ks: list[int],
    ys: list[float],
    *,
    title: str,
    y_label: str,
    color: str,
    width: int = 640,
    height: int = 400,
    highlight_k: int | None = 3,
    offset_x: int = 0,
    offset_y: int = 0,
) -> str:
    """Render one SVG <g> panel for a single metric line graph."""
    pad_l, pad_r, pad_t, pad_b = 78, 28, 48, 54
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    y_lo, y_hi, y_ticks = _nice_bounds(min(ys), max(ys))
    x_min, x_max = min(ks), max(ks)
    x_span = max(1, x_max - x_min)
    y_span = max(1e-12, y_hi - y_lo)

    def sx(k_val: int) -> float:
        return pad_l + ((k_val - x_min) / x_span) * plot_w

    def sy(y_val: float) -> float:
        return pad_t + plot_h - ((y_val - y_lo) / y_span) * plot_h

    parts: list[str] = [f'<g transform="translate({offset_x},{offset_y})">']
    parts.append(
        f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="8" '
        f'fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="{width / 2:.1f}" y="28" text-anchor="middle" '
        f'font-size="14" font-weight="600" fill="#0f172a">{escape(title)}</text>'
    )

    # Horizontal gridlines + Y ticks
    for tv in y_ticks:
        yy = sy(tv)
        parts.append(
            f'  <line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            f'stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#475569">{_fmt_num(tv)}</text>'
        )

    # Highlight reference vertical line (K = 3)
    if highlight_k is not None and x_min <= highlight_k <= x_max:
        hx = sx(highlight_k)
        parts.append(
            f'  <line x1="{hx:.1f}" y1="{pad_t}" x2="{hx:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.3"/>'
        )
        parts.append(
            f'  <text x="{hx + 5:.1f}" y="{pad_t + 14}" font-size="10" '
            f'font-weight="600" fill="#64748b">K={highlight_k}</text>'
        )

    # Axes
    parts.append(
        f'  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#64748b" stroke-width="1.2"/>'
    )
    parts.append(
        f'  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" '
        f'stroke="#64748b" stroke-width="1.2"/>'
    )

    # X ticks
    for kv in ks:
        xx = sx(kv)
        parts.append(
            f'  <line x1="{xx:.1f}" y1="{pad_t + plot_h}" x2="{xx:.1f}" y2="{pad_t + plot_h + 5}" '
            f'stroke="#64748b" stroke-width="1.2"/>'
        )
        parts.append(
            f'  <text x="{xx:.1f}" y="{pad_t + plot_h + 20}" text-anchor="middle" '
            f'font-size="11" fill="#334155">{kv}</text>'
        )

    # Axis labels
    parts.append(
        f'  <text x="{pad_l + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155">Number of Clusters (K)</text>'
    )
    parts.append(
        f'  <text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155" '
        f'transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})">{escape(y_label)}</text>'
    )

    # Line + points + value labels
    pts = [(sx(kv), sy(yv)) for kv, yv in zip(ks, ys)]
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    parts.append(
        f'  <polyline fill="none" stroke="{color}" stroke-width="2.4" points="{poly_pts}"/>'
    )
    for (x, y), kv, yv in zip(pts, ks, ys):
        r = 5.0 if kv == highlight_k else 3.8
        stroke = "#0f172a" if kv == highlight_k else "#ffffff"
        parts.append(
            f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{color}" '
            f'stroke="{stroke}" stroke-width="1.5"/>'
        )
        lbl_y = y - 9.0 if y > pad_t + 22 else y + 16.0
        parts.append(
            f'  <text x="{x:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#1e293b">{_fmt_num(yv)}</text>'
        )

    parts.append("</g>")
    return "\n".join(parts)


def _wrap_svg(body: str, width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; '
        f'background: #f8fafc;">\n'
        f"{body}\n"
        f"</svg>\n"
    )


def plot_benchmarks(
    csv_path: Path = DEFAULT_CSV_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    highlight_k: int | None = 3,
) -> list[Path]:
    """Read kmeans_result_per_k.csv and write one SVG per metric plus a combined overview."""
    df = pd.read_csv(csv_path)
    ks = [int(v) for v in df["k"].tolist()]
    metric_cols = [c for c in df.columns if c != "k"]
    out_dir.mkdir(parents=True, exist_ok=True)
    per_metric_dir = out_dir / "k_graphs_per_metric"
    per_metric_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    # 1. Individual graph per metric column
    for col in metric_cols:
        title, y_label, color = METRIC_META.get(
            col, (col.replace("_", " ").title(), col, "#2563eb")
        )
        panel = _render_panel_svg(
            ks,
            df[col].astype(float).tolist(),
            title=title,
            y_label=y_label,
            color=color,
            width=640,
            height=400,
            highlight_k=highlight_k,
        )
        out_path = per_metric_dir / f"plot_{col}.svg"
        out_path.write_text(_wrap_svg(panel, 640, 400), encoding="utf-8")
        saved.append(out_path)

    # 2. Combined 3x3 overview dashboard
    cols_per_row = 3
    n_rows = math.ceil(len(metric_cols) / cols_per_row)
    cell_w, cell_h, gap, margin = 520, 340, 18, 24
    header_h = 44
    total_w = 2 * margin + cols_per_row * cell_w + (cols_per_row - 1) * gap
    total_h = 2 * margin + header_h + n_rows * cell_h + (n_rows - 1) * gap

    overview_parts: list[str] = [
        f'<text x="{total_w / 2:.1f}" y="{margin + 24}" text-anchor="middle" '
        f'font-size="20" font-weight="700" fill="#0f172a">'
        f'Clustering Benchmarks per K (Hellinger K-Means vs. Hierarchical JSD)</text>'
    ]
    for idx, col in enumerate(metric_cols):
        r, c = divmod(idx, cols_per_row)
        ox = margin + c * (cell_w + gap)
        oy = margin + header_h + r * (cell_h + gap)
        title, y_label, color = METRIC_META.get(
            col, (col.replace("_", " ").title(), col, "#2563eb")
        )
        overview_parts.append(
            _render_panel_svg(
                ks,
                df[col].astype(float).tolist(),
                title=title,
                y_label=y_label,
                color=color,
                width=cell_w,
                height=cell_h,
                highlight_k=highlight_k,
                offset_x=ox,
                offset_y=oy,
            )
        )

    overview_path = out_dir / "kmeans_result_per_k_overview.svg"
    overview_path.write_text(
        _wrap_svg("\n".join(overview_parts), total_w, total_h), encoding="utf-8"
    )
    saved.append(overview_path)
    return saved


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
            names[g] = f"Cluster {g}"
    return names


def plot_kmeans_2d_pca(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    k: int = 3,
    *,
    width: int = 780,
    height: int = 560,
) -> Path:
    """Project the 30 Hellinger machine vectors and K-Means centroids to 2D via PCA."""
    initial_df, reference_df = load_training_data(data_dir)
    exec_df = enrich_exec_events(initial_df, reference_df)
    _, probs_df = build_machine_distribution_matrix(exec_df, "ancestry_path")
    H = to_hellinger_vectors(probs_df).to_numpy()

    labels, centroids, _ = fit_hellinger_kmeans(H, k=k, n_init=50, seed=42)
    group_names = _infer_group_names(probs_df, labels)

    # Exact 2D PCA via SVD on centered Hellinger vectors
    mean_vec = H.mean(axis=0)
    H_centered = H - mean_vec
    _, s_vals, vt = np.linalg.svd(H_centered, full_matrices=False)
    var_ratios = (s_vals ** 2) / np.sum(s_vals ** 2)
    pc_basis = vt[:2].T  # (25, 2)

    pts_2d = H_centered @ pc_basis
    cent_2d = (centroids - mean_vec) @ pc_basis

    pad_l, pad_r, pad_t, pad_b = 76, 36, 72, 86
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = np.concatenate([pts_2d[:, 0], cent_2d[:, 0]])
    all_y = np.concatenate([pts_2d[:, 1], cent_2d[:, 1]])
    x_lo, x_hi, x_ticks = _nice_bounds(float(all_x.min()), float(all_x.max()), n_ticks=6)
    y_lo, y_hi, y_ticks = _nice_bounds(float(all_y.min()), float(all_y.max()), n_ticks=6)
    # Give extra top/bottom symmetry when negative values exist
    x_lo = min(x_lo, float(all_x.min()) - 0.08 * (float(all_x.max()) - float(all_x.min())))
    y_lo = min(y_lo, float(all_y.min()) - 0.08 * (float(all_y.max()) - float(all_y.min())))
    x_span = max(1e-12, x_hi - x_lo)
    y_span = max(1e-12, y_hi - y_lo)

    def sx(val: float) -> float:
        return pad_l + ((val - x_lo) / x_span) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - ((val - y_lo) / y_span) * plot_h

    total_var_pct = 100.0 * float(var_ratios[0] + var_ratios[1])
    parts: list[str] = [
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        f'fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" '
        f'font-size="18" font-weight="700" fill="#0f172a">'
        f'Hellinger K-Means (K = {k}): 2D PCA Projection of 30 Machines</text>',
        f'<text x="{width / 2:.1f}" y="50" text-anchor="middle" '
        f'font-size="12" fill="#475569">'
        f'PC1 + PC2 capture {total_var_pct:.1f}% of total variance in 25D Hellinger space | black x = cluster centroid</text>',
    ]

    # Gridlines & ticks
    for tv in y_ticks:
        if y_lo <= tv <= y_hi:
            yy = sy(tv)
            parts.append(
                f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
                f'stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" '
                f'font-size="11" fill="#475569">{tv:.2f}</text>'
            )
    for tv in x_ticks:
        if x_lo <= tv <= x_hi:
            xx = sx(tv)
            parts.append(
                f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + plot_h}" '
                f'stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{xx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" '
                f'font-size="11" fill="#475569">{tv:.2f}</text>'
            )

    # Axes border
    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        f'fill="none" stroke="#64748b" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h + 40}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155">'
        f'PC1 ({100.0 * float(var_ratios[0]):.1f}% variance)</text>'
    )
    parts.append(
        f'<text x="20" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155" '
        f'transform="rotate(-90 20 {pad_t + plot_h / 2:.1f})">'
        f'PC2 ({100.0 * float(var_ratios[1]):.1f}% variance)</text>'
    )

    # Draw machine dots first
    for idx in range(len(pts_2d)):
        g = int(labels[idx])
        col = GROUP_COLORS.get(g, "#334155")
        px, py = sx(float(pts_2d[idx, 0])), sy(float(pts_2d[idx, 1]))
        parts.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{col}" '
            f'fill-opacity="0.82" stroke="#ffffff" stroke-width="1.4"/>'
        )

    # Draw small black 'x' centroid markers ON TOP of the dots
    half = 5.5
    for g in range(k):
        cx, cy = sx(float(cent_2d[g, 0])), sy(float(cent_2d[g, 1]))
        # Subtle white halo behind black X so it reads clearly over colored dots
        parts.append(
            f'<path d="M {cx - half:.1f} {cy - half:.1f} L {cx + half:.1f} {cy + half:.1f} '
            f'M {cx + half:.1f} {cy - half:.1f} L {cx - half:.1f} {cy + half:.1f}" '
            f'stroke="#ffffff" stroke-width="4.2" stroke-linecap="round"/>'
        )
        parts.append(
            f'<path d="M {cx - half:.1f} {cy - half:.1f} L {cx + half:.1f} {cy + half:.1f} '
            f'M {cx + half:.1f} {cy - half:.1f} L {cx - half:.1f} {cy + half:.1f}" '
            f'stroke="#000000" stroke-width="2.2" stroke-linecap="round"/>'
        )
        # Cluster callout label offset cleanly away from center
        dx = 16.0 if cent_2d[g, 0] < 0.2 else -16.0
        anchor = "start" if dx > 0 else "end"
        dy = -22.0 if cent_2d[g, 1] >= 0 else 28.0
        parts.append(
            f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" '
            f'font-size="12" font-weight="600" fill="{GROUP_COLORS.get(g, "#0f172a")}">'
            f'Group {g}: {escape(group_names[g])} (n={int(np.sum(labels == g))})</text>'
        )

    # Bottom legend
    leg_y = height - 18
    lx = pad_l
    for g in range(k):
        col = GROUP_COLORS.get(g, "#334155")
        parts.append(f'<circle cx="{lx + 6}" cy="{leg_y - 4}" r="5" fill="{col}"/>')
        parts.append(
            f'<text x="{lx + 17}" y="{leg_y}" font-size="11" fill="#1e293b">'
            f'Group {g}: {escape(group_names[g])}</text>'
        )
        lx += 185

    # Centroid X entry in legend
    parts.append(
        f'<path d="M {lx + 2} {leg_y - 8} L {lx + 10} {leg_y} '
        f'M {lx + 10} {leg_y - 8} L {lx + 2} {leg_y}" '
        f'stroke="#000000" stroke-width="2.0" stroke-linecap="round"/>'
    )
    parts.append(
        f'<text x="{lx + 17}" y="{leg_y}" font-size="11" font-weight="600" fill="#0f172a">Centroid</text>'
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"kmeans_k{k}_clusters_2d_pca.svg"
    out_path.write_text(_wrap_svg("\n".join(parts), width, height), encoding="utf-8")
    return out_path


def main() -> None:
    paths = plot_benchmarks()
    pca_path = plot_kmeans_2d_pca()
    paths.append(pca_path)
    print(f"Saved {len(paths)} SVG charts to {DEFAULT_OUT_DIR.relative_to(REPO_ROOT)}/:")
    for p in paths:
        print(f"  - {p.relative_to(DEFAULT_OUT_DIR)}")


if __name__ == "__main__":
    main()
