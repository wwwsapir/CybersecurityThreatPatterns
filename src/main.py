"""Main entry point for the Process Behaviour Assignment pipeline.

Reproduces all core deliverables from resources/dataset/:
  - machine_trees.json   (aggregated reference behavioral trees)
  - machine_groups.csv   (30 rows: machine_id,group_id from Hellinger K-Means, K=3)
  - event_scores.csv     (30,354 rows: Grouped K=3 Chain-Rule Tree Surprisal on evaluation)
  - baseline_scores.csv  (30,354 rows: Single-Group K=1 baseline on evaluation)
"""

from pathlib import Path

from src.anomaly_model import (
    DEFAULT_BETA,
    DEFAULT_MARGIN_BITS,
    fit_and_calibrate_scorer,
    save_event_scores,
    score_exec_dataframe,
)
from src.clustering import fit_machine_groups, save_machine_groups
from src.process_tree import build_machine_trees, enrich_exec_events, save_machine_trees
from src.utils import DEFAULT_DATA_DIR, REPO_ROOT, load_events_df, load_training_data

DEFAULT_TREES_PATH = REPO_ROOT / "machine_trees.json"
DEFAULT_GROUPS_PATH = REPO_ROOT / "machine_groups.csv"
DEFAULT_EVENT_SCORES_PATH = REPO_ROOT / "event_scores.csv"
DEFAULT_BASELINE_SCORES_PATH = REPO_ROOT / "baseline_scores.csv"
DEFAULT_K = 3


def main(
    data_dir: Path = DEFAULT_DATA_DIR,
    trees_output_path: Path = DEFAULT_TREES_PATH,
    groups_output_path: Path = DEFAULT_GROUPS_PATH,
    event_scores_path: Path = DEFAULT_EVENT_SCORES_PATH,
    baseline_scores_path: Path = DEFAULT_BASELINE_SCORES_PATH,
    k: int = DEFAULT_K,
    beta: float = DEFAULT_BETA,
    margin_bits: float = DEFAULT_MARGIN_BITS,
) -> None:
    """Run the full end-to-end training, calibration, and evaluation scoring pipeline."""
    # 1. Load training-permitted files only (initial_processes + reference)
    initial_processes_df, reference_events_df = load_training_data(data_dir)
    reference_exec_df = enrich_exec_events(initial_processes_df, reference_events_df)

    # 2. Save aggregated per-machine reference trees
    machine_trees = build_machine_trees(initial_processes_df, reference_exec_df)
    saved_trees = save_machine_trees(machine_trees, trees_output_path)

    # 3. Group machines on all 7 reference days via Hellinger K-Means (K=3)
    groups_df, _, _ = fit_machine_groups(reference_exec_df, k=k)
    saved_groups = save_machine_groups(groups_df, groups_output_path)

    m2g_grouped = dict(zip(groups_df["machine_id"], groups_df["group_id"]))
    m2g_baseline = {m: 0 for m in m2g_grouped}

    # 4. Fit on reference Days 1-5, calibrate per-group thresholds on Days 6-7,
    #    then refit counts on all 7 reference days keeping calibrated thresholds fixed
    grouped_scorer, grouped_summary = fit_and_calibrate_scorer(
        reference_exec_df,
        m2g_grouped,
        beta=beta,
        margin_bits=margin_bits,
        refit_all_reference=True,
    )
    baseline_scorer, baseline_summary = fit_and_calibrate_scorer(
        reference_exec_df,
        m2g_baseline,
        beta=beta,
        margin_bits=margin_bits,
        refit_all_reference=True,
    )

    # 5. Causally replay evaluation.events.jsonl and score with both frozen models
    eval_events_df = load_events_df(data_dir / "evaluation.events.jsonl")
    eval_exec_df = enrich_exec_events(initial_processes_df, eval_events_df)

    grouped_scores_df = score_exec_dataframe(grouped_scorer, eval_exec_df, m2g_grouped)
    baseline_scores_df = score_exec_dataframe(baseline_scorer, eval_exec_df, m2g_baseline)

    saved_event_scores = save_event_scores(grouped_scores_df, event_scores_path)
    saved_baseline_scores = save_event_scores(baseline_scores_df, baseline_scores_path)

    # 6. Concise summary
    n_eval = len(eval_exec_df)
    n_grp = int(grouped_scores_df["is_alert"].sum())
    n_base = int(baseline_scores_df["is_alert"].sum())
    n_both = int((grouped_scores_df["is_alert"] & baseline_scores_df["is_alert"]).sum())

    print(
        f"Reference: {len(reference_exec_df):,} execs | "
        f"Saved {saved_trees.name}, {saved_groups.name} (K={k})"
    )
    print(
        f"Clean Nov 6-7 holdout false alerts: "
        f"Grouped={grouped_summary['holdout_false_alerts']} "
        f"(thresholds={grouped_summary['thresholds_by_group']}) | "
        f"Baseline={baseline_summary['holdout_false_alerts']} "
        f"(thresholds={baseline_summary['thresholds_by_group']})"
    )
    print(
        f"Evaluation ({n_eval:,} execs): "
        f"Grouped alerts={n_grp} ({100*n_grp/n_eval:.3f}%), "
        f"Baseline alerts={n_base} ({100*n_base/n_eval:.3f}%), "
        f"Overlap={n_both}, Grouped-only={n_grp - n_both}, Baseline-only={n_base - n_both}"
    )
    print(f"Saved {saved_event_scores.name} and {saved_baseline_scores.name}")


if __name__ == "__main__":
    main()
