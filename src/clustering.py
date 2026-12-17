"""Machine behavioral profile construction and clustering on reference telemetry."""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from src.utils import assert_no_forbidden_features


def _format_feature_key(value: object) -> str:
    if isinstance(value, tuple):
        return " -> ".join(str(part) for part in value)
    return str(value)


def build_machine_distribution_matrix(
    exec_events_df: pd.DataFrame,
    feature_col: str = "ancestry_path",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-machine count and probability matrices over a behavioral column.

    Returns (counts_df, probs_df), each indexed by sorted `machine_id` (30 rows)
    with columns equal to sorted distinct values of `feature_col` (e.g. 25
    ordered ancestry paths in reference). Each row of `probs_df` sums to 1.0.
    """
    assert_no_forbidden_features([feature_col])

    counts_by_machine: dict[str, Counter[str]] = defaultdict(Counter)
    all_keys: set[str] = set()

    for machine_id, raw_val in zip(
        exec_events_df["machine_id"],
        exec_events_df[feature_col],
    ):
        key = _format_feature_key(raw_val)
        counts_by_machine[machine_id][key] += 1
        all_keys.add(key)

    machines = sorted(counts_by_machine)
    columns = sorted(all_keys)
    rows = [[counts_by_machine[m][col] for col in columns] for m in machines]

    counts_df = pd.DataFrame(rows, index=pd.Index(machines, name="machine_id"), columns=columns, dtype="int64")
    probs_df = counts_df.div(counts_df.sum(axis=1), axis=0)
    return counts_df, probs_df


def to_hellinger_vectors(probs_df: pd.DataFrame) -> pd.DataFrame:
    """Apply element-wise sqrt(p) so Euclidean distance equals sqrt(2) * Hellinger distance."""
    assert_no_forbidden_features(probs_df.columns)
    return np.sqrt(probs_df)
