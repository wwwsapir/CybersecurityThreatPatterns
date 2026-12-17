"""Main entry point for the Process Behaviour Assignment pipeline."""

from pathlib import Path

from src.clustering import fit_machine_groups, save_machine_groups
from src.process_tree import build_machine_trees, enrich_exec_events, save_machine_trees
from src.utils import DEFAULT_DATA_DIR, REPO_ROOT, load_training_data

DEFAULT_TREES_PATH = REPO_ROOT / "machine_trees.json"
DEFAULT_GROUPS_PATH = REPO_ROOT / "machine_groups.csv"
DEFAULT_K = 3


def main(
    data_dir: Path = DEFAULT_DATA_DIR,
    trees_output_path: Path = DEFAULT_TREES_PATH,
    groups_output_path: Path = DEFAULT_GROUPS_PATH,
    k: int = DEFAULT_K,
) -> None:
    """Run the training and evaluation pipeline."""
    initial_processes_df, reference_events_df = load_training_data(data_dir)
    reference_exec_df = enrich_exec_events(initial_processes_df, reference_events_df)

    machine_trees = build_machine_trees(initial_processes_df, reference_exec_df)
    saved_trees = save_machine_trees(machine_trees, trees_output_path)

    groups_df, _, _ = fit_machine_groups(reference_exec_df, k=k)
    saved_groups = save_machine_groups(groups_df, groups_output_path)

    counts = groups_df["group_id"].value_counts().sort_index().to_dict()
    print(
        f"Loaded initial_processes: {initial_processes_df.shape} | "
        f"reference_events: {reference_events_df.shape} | "
        f"enriched_exec: {reference_exec_df.shape}"
    )
    print(f"Saved {len(machine_trees)} machine trees to {saved_trees.name}")
    print(f"Saved {len(groups_df)} machine groups (K={k}, sizes={counts}) to {saved_groups.name}")


if __name__ == "__main__":
    main()
