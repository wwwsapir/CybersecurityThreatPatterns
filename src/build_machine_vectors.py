"""Build and export the 30 x 25 Hellinger-transformed machine vector table."""

from pathlib import Path

import numpy as np

from src.clustering import build_machine_distribution_matrix, to_hellinger_vectors
from src.process_tree import enrich_exec_events
from src.utils import DEFAULT_DATA_DIR, REPO_ROOT, load_training_data

DEFAULT_OUTPUT_PATH = REPO_ROOT / "benchmarks" / "paths_hellinger_dist_clustering_references.csv"


def main(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> None:
    """Generate the full machine-by-path Hellinger vector table from reference data."""
    initial_processes_df, reference_events_df = load_training_data(data_dir)
    reference_exec_df = enrich_exec_events(initial_processes_df, reference_events_df)
    _, probs_df = build_machine_distribution_matrix(reference_exec_df, "ancestry_path")
    hellinger_df = to_hellinger_vectors(probs_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hellinger_df.to_csv(output_path, float_format="%.6f")

    norms = np.linalg.norm(hellinger_df.to_numpy(), axis=1)
    print(
        f"Saved Hellinger machine vectors to {output_path.name}: "
        f"shape={hellinger_df.shape}, L2 norm range=[{norms.min():.6f}, {norms.max():.6f}]"
    )
    print(f"Columns ({len(hellinger_df.columns)} ordered ancestry paths):")
    for i, col in enumerate(hellinger_df.columns):
        print(f"  [{i:2d}] {col}")


if __name__ == "__main__":
    main()
