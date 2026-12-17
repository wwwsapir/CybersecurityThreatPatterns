"""Main entry point for the Process Behaviour Assignment pipeline."""

from pathlib import Path

from src.process_tree import build_machine_trees, enrich_exec_events, save_machine_trees
from src.utils import DEFAULT_DATA_DIR, REPO_ROOT, load_training_data

DEFAULT_TREES_PATH = REPO_ROOT / "machine_trees.json"


def main(
    data_dir: Path = DEFAULT_DATA_DIR,
    trees_output_path: Path = DEFAULT_TREES_PATH,
) -> None:
    """Run the training and evaluation pipeline."""
    initial_processes_df, reference_events_df = load_training_data(data_dir)
    reference_exec_df = enrich_exec_events(initial_processes_df, reference_events_df)
    machine_trees = build_machine_trees(initial_processes_df, reference_exec_df)
    saved_path = save_machine_trees(machine_trees, trees_output_path)
    print(
        f"Loaded initial_processes: {initial_processes_df.shape} | "
        f"reference_events: {reference_events_df.shape} | "
        f"enriched_exec: {reference_exec_df.shape} | "
        f"saved {len(machine_trees)} machine trees to {saved_path.name}"
    )


if __name__ == "__main__":
    main()
