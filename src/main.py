"""Main entry point for the Process Behaviour Assignment pipeline."""

from pathlib import Path

import pandas as pd

from src.process_tree import build_machine_trees, enrich_exec_events, save_machine_trees
from src.utils import load_events_df, load_initial_processes_df

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "resources" / "dataset"
DEFAULT_TREES_PATH = REPO_ROOT / "machine_trees.json"


def load_training_data(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load only the files permitted for model training and grouping.

    Per assignment.md, only initial_processes.json (root process tree state)
    and reference.events.jsonl (normal-only period) may be used for fitting
    machine groups, model parameters, and the alert threshold.
    """
    initial_processes_df = load_initial_processes_df(data_dir / "initial_processes.json")
    reference_events_df = load_events_df(data_dir / "reference.events.jsonl")
    return initial_processes_df, reference_events_df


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
