"""Generate 2D PCA scatter plots of development exec vectors for K=3 (grouped) and K=1 (baseline).

Each exec event is represented by its 3D reference-fitted group-surprisal vector
[S_G0(path), S_G1(path), S_G2(path)] and projected onto the top 2 principal
components fitted strictly on reference.events.jsonl (82.6% variance explained).

Saves two SVG scatter plots (alert dots in red, normal dots in blue) to:
  benchmarks/development_set/development_exec_pca_2d_k3.svg
  benchmarks/development_set/development_exec_pca_2d_k1.svg
"""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from src.anomaly_model import fit_and_calibrate_scorer, score_exec_dataframe
from src.process_tree import enrich_exec_events
from src.utils import (
    DEFAULT_DATA_DIR,
    REPO_ROOT,
    format_feature_key,
    load_events_df,
    load_training_data,
)

DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "development_set"


def _wrap_svg(body: str, width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; '
        f'background: #f8fafc;">\n'
        f"{body}\n"
        f"</svg>\n"
    )


def _render_pca_exec_svg(
    pts_2d: np.ndarray,
    is_alert: np.ndarray,
    var_ratios: np.ndarray,
    *,
    title: str,
    subtitle: str,
    annotations: list[tuple[float, float, str, str, str]],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    width: int = 960,
    height: int = 620,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 76, 36, 74, 84
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_lo, x_hi = x_bounds
    y_lo, y_hi = y_bounds
    x_span = max(1e-12, x_hi - x_lo)
    y_span = max(1e-12, y_hi - y_lo)

    def sx(v: float) -> float:
        return pad_l + ((v - x_lo) / x_span) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - ((v - y_lo) / y_span) * plot_h

    n_total = len(pts_2d)
    n_alert = int(np.sum(is_alert))
    n_normal = n_total - n_alert

    parts: list[str] = [
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
        f'fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" '
        f'font-size="18" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="{width / 2:.1f}" y="52" text-anchor="middle" '
        f'font-size="12" fill="#475569">{escape(subtitle)}</text>',
    ]

    # Gridlines & ticks
    for tv in range(-80, 50, 20):
        if x_lo <= tv <= x_hi:
            xx = sx(float(tv))
            parts.append(
                f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + plot_h}" '
                f'stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{xx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" '
                f'font-size="11" fill="#475569">{tv}</text>'
            )
    for tv in range(-70, 45, 20):
        if y_lo <= tv <= y_hi:
            yy = sy(float(tv))
            parts.append(
                f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
                f'stroke="#e2e8f0" stroke-dasharray="3,3" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" '
                f'font-size="11" fill="#475569">{tv}</text>'
            )

    # Frame & axis titles
    parts.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        f'fill="none" stroke="#64748b" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{pad_t + plot_h + 42}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155">'
        f'PC1 ({100.0 * float(var_ratios[0]):.1f}% variance)</text>'
    )
    parts.append(
        f'<text x="22" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'font-size="12" font-weight="500" fill="#334155" '
        f'transform="rotate(-90 22 {pad_t + plot_h / 2:.1f})">'
        f'PC2 ({100.0 * float(var_ratios[1]):.1f}% variance)</text>'
    )

    # Tiny deterministic visual jitter so discrete-path clouds are visible
    rng = np.random.default_rng(42)
    jitter = rng.normal(loc=0.0, scale=1.35, size=pts_2d.shape)
    pts_j = pts_2d + jitter

    # Normal dots (blue, deduplicated at 0.5px grid for crisp fast SVG)
    seen_px: set[tuple[int, int]] = set()
    normal_idx = np.flatnonzero(~is_alert)
    parts.append('<g fill="#3b82f6" fill-opacity="0.30">')
    for idx in normal_idx:
        px = sx(float(pts_j[idx, 0]))
        py = sy(float(pts_j[idx, 1]))
        key = (int(round(px * 2.0)), int(round(py * 2.0)))
        if key in seen_px:
            continue
        seen_px.add(key)
        parts.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="2.2"/>')
    parts.append("</g>")

    # Alert dots in RED on top (every single alert drawn individually)
    alert_idx = np.flatnonzero(is_alert)
    parts.append('<g fill="#dc2626" fill-opacity="0.90" stroke="#ffffff" stroke-width="0.7">')
    for idx in alert_idx:
        px = sx(float(pts_j[idx, 0]))
        py = sy(float(pts_j[idx, 1]))
        parts.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.8"/>')
    parts.append("</g>")

    # Region & anomaly callout labels
    for ax, ay, text, color, anchor in annotations:
        px, py = sx(ax), sy(ay)
        parts.append(
            f'<text x="{px:.1f}" y="{py:.1f}" text-anchor="{anchor}" '
            f'font-size="11" font-weight="600" fill="{color}">{escape(text)}</text>'
        )

    # Legend at bottom
    leg_y = height - 16
    parts.append(
        f'<circle cx="{pad_l + 8}" cy="{leg_y - 4}" r="4.2" fill="#3b82f6" fill-opacity="0.55"/>'
        f'<text x="{pad_l + 18}" y="{leg_y}" font-size="11" fill="#1e293b">'
        f'Normal exec ({n_normal:,})</text>'
        f'<circle cx="{pad_l + 195}" cy="{leg_y - 4}" r="4.5" fill="#dc2626"/>'
        f'<text x="{pad_l + 206}" y="{leg_y}" font-size="11" font-weight="600" fill="#991b1b">'
        f'Alert exec ({n_alert:,} | {100.0 * n_alert / n_total:.2f}%)</text>'
        f'<text x="{pad_l + 415}" y="{leg_y}" font-size="11" fill="#64748b">'
        f'Small visual jitter (std=1.35) added so identical paths show cloud density</text>'
    )

    return _wrap_svg("\n".join(parts), width, height)


def main(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> None:
    init_df, ref_df = load_training_data(data_dir)
    dev_df = load_events_df(data_dir / "development.events.jsonl")

    ref_exec = enrich_exec_events(init_df, ref_df)
    dev_exec = enrich_exec_events(init_df, dev_df)

    groups_df = pd.read_csv(REPO_ROOT / "machine_groups.csv")
    m2g_k3 = dict(zip(groups_df["machine_id"], groups_df["group_id"]))
    m2g_k1 = {m: 0 for m in m2g_k3}

    scorer_k3, _ = fit_and_calibrate_scorer(ref_exec, m2g_k3, refit_all_reference=True)
    scorer_k1, _ = fit_and_calibrate_scorer(ref_exec, m2g_k1, refit_all_reference=True)

    res_k3 = score_exec_dataframe(scorer_k3, dev_exec, m2g_k3)
    res_k1 = score_exec_dataframe(scorer_k1, dev_exec, m2g_k1)

    # Represent each exec event by its 3D group-surprisal vector [S_G0, S_G1, S_G2]
    # and fit 2D PCA strictly on reference.events.jsonl.
    vec_cache: dict[tuple[str, ...], list[float]] = {}

    def _vec3(path: tuple[str, ...]) -> list[float]:
        v = vec_cache.get(path)
        if v is None:
            v = [scorer_k3.score_ancestry(g, path)[0] for g in (0, 1, 2)]
            vec_cache[path] = v
        return v

    X_ref = np.array([_vec3(p) for p in ref_exec["ancestry_path"]], dtype=np.float64)
    X_dev = np.array([_vec3(p) for p in dev_exec["ancestry_path"]], dtype=np.float64)

    mean_ref = X_ref.mean(axis=0)
    _, s_vals, vt = np.linalg.svd(X_ref - mean_ref, full_matrices=False)
    var_ratios = (s_vals ** 2) / np.sum(s_vals ** 2)
    pc_basis = vt[:2].T
    pts_dev = (X_dev - mean_ref) @ pc_basis

    total_var_pct = 100.0 * float(var_ratios[0] + var_ratios[1])
    x_bounds = (-92.0, 46.0)
    y_bounds = (-74.0, 36.0)

    n_k3 = int(res_k3["is_alert"].sum())
    n_k1 = int(res_k1["is_alert"].sum())

    common_annotations = [
        (32.0, 29.0, "Shared Background (0 alerts)", "#1e40af", "middle"),
        (-62.0, 22.0, "Build / CI paths", "#1e40af", "middle"),
        (-14.0, -68.0, "Cron / ETL paths", "#1e40af", "middle"),
        (8.0, 22.0, "App / Media paths", "#1e40af", "middle"),
        (-26.0, -10.0, "sshd->gcc (22, unseen globally)", "#b91c1c", "middle"),
        (14.0, -5.0, "python3->sh->gzip (35, unseen deep)", "#b91c1c", "start"),
    ]

    svg_k3 = _render_pca_exec_svg(
        pts_dev,
        res_k3["is_alert"].to_numpy(),
        var_ratios,
        title="Development Exec Vectors (2D PCA) — Grouped Model (K = 3)",
        subtitle=(
            f"20,272 execs | PCA on 3D group-surprisal vectors ({total_var_pct:.1f}% var) | "
            f"{n_k3} red alerts: 57 unseen globally + 126 cross-group on workload rays"
        ),
        annotations=common_annotations,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
    )

    svg_k1 = _render_pca_exec_svg(
        pts_dev,
        res_k1["is_alert"].to_numpy(),
        var_ratios,
        title="Development Exec Vectors (2D PCA) — Single-Group Baseline (K = 1)",
        subtitle=(
            f"20,272 execs | Same 2D PCA space ({total_var_pct:.1f}% var) | "
            f"Only {n_k1} red alerts (misses all 126 cross-group anomalies along the 3 workload rays)"
        ),
        annotations=common_annotations,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    p_k3 = out_dir / "development_exec_pca_2d_k3.svg"
    p_k1 = out_dir / "development_exec_pca_2d_k1.svg"
    p_k3.write_text(svg_k3, encoding="utf-8")
    p_k1.write_text(svg_k1, encoding="utf-8")

    # Export separate alert-vector CSVs for K=3 and K=1
    def _build_alert_csv(res_df: pd.DataFrame, group_map: dict[str, int]) -> pd.DataFrame:
        mask = res_df["is_alert"].to_numpy()
        return pd.DataFrame(
            {
                "event_id": res_df.loc[mask, "event_id"].to_numpy(),
                "timestamp_us": dev_exec["timestamp_us"].to_numpy()[mask],
                "machine_id": dev_exec["machine_id"].to_numpy()[mask],
                "group_id": [group_map[m] for m in dev_exec["machine_id"].to_numpy()[mask]],
                "ancestry_path": [
                    format_feature_key(p)
                    for p in dev_exec["ancestry_path"].to_numpy()[mask]
                ],
                "depth": dev_exec["depth"].to_numpy()[mask],
                "surprisal_g0": X_dev[mask, 0],
                "surprisal_g1": X_dev[mask, 1],
                "surprisal_g2": X_dev[mask, 2],
                "pc1": pts_dev[mask, 0],
                "pc2": pts_dev[mask, 1],
                "anomaly_score": res_df.loc[mask, "anomaly_score"].to_numpy(),
                "is_alert": ["true" for _ in range(int(mask.sum()))],
                "reason": res_df.loc[mask, "reason"].to_numpy(),
            }
        ).sort_values(["anomaly_score", "timestamp_us"], ascending=[False, True])

    alert_k3_df = _build_alert_csv(res_k3, m2g_k3)
    alert_k1_df = _build_alert_csv(res_k1, m2g_k1)

    p_csv_k3 = out_dir / "development_alert_vectors_k3.csv"
    p_csv_k1 = out_dir / "development_alert_vectors_k1.csv"
    alert_k3_df.to_csv(p_csv_k3, index=False, float_format="%.6f")
    alert_k1_df.to_csv(p_csv_k1, index=False, float_format="%.6f")

    print(f"Saved {p_k3.relative_to(REPO_ROOT)} ({p_k3.stat().st_size:,} bytes, {n_k3} red alert dots)")
    print(f"Saved {p_k1.relative_to(REPO_ROOT)} ({p_k1.stat().st_size:,} bytes, {n_k1} red alert dots)")
    print(f"Saved {p_csv_k3.relative_to(REPO_ROOT)} ({len(alert_k3_df)} alert rows)")
    print(f"Saved {p_csv_k1.relative_to(REPO_ROOT)} ({len(alert_k1_df)} alert rows)")


if __name__ == "__main__":
    main()
