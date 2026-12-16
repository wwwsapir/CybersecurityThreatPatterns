"""Main entry point for the Process Behaviour Assignment pipeline."""

from pathlib import Path

import pandas as pd

from src.utils import load_events_df, load_initial_processes_df

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "resources" / "dataset"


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


def main(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Run the training and evaluation pipeline."""
    initial_processes_df, reference_events_df = load_training_data(data_dir)
    n_exec = int((reference_events_df["event_type"] == "exec").sum())
    print(
        f"Loaded initial_processes: {initial_processes_df.shape} | "
        f"reference_events: {reference_events_df.shape} ({n_exec:,} exec events)"
    )


if __name__ == "__main__":
    main()
