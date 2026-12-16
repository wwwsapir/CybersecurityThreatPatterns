"""Shared constants, guardrails, and data loaders for the Process Behaviour Assignment."""

from collections.abc import Iterable
import json
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Column Governance (per assignment.md: "No identifiers as features")
# ---------------------------------------------------------------------------

# Loaded ONLY for plumbing (tree joins, group lookup, output CSV keys).
# Strictly FORBIDDEN as behavioral features during model training or scoring.
PLUMBING_ONLY_ID_COLS: frozenset[str] = frozenset(
    {
        "event_id",
        "machine_id",
        "process_key",
        "parent_process_key",
    }
)

# Dropped at load time (banned identifiers, zero-variance uid, pure-noise argv,
# and process_start_us which is 100% redundant with timestamp_us).
DROPPED_ON_LOAD_COLS: frozenset[str] = frozenset(
    {
        "boot_id",
        "host_pid",
        "host_ppid",
        "uid",
        "argv",
        "process_start_us",
    }
)

# Complete blacklist of all identifier columns banned by assignment.md
# (the 4 loaded plumbing IDs + the 3 dropped IDs, in case any slip back in).
FORBIDDEN_FEATURE_COLS: frozenset[str] = PLUMBING_ONLY_ID_COLS | frozenset(
    {
        "boot_id",
        "host_pid",
        "host_ppid",
    }
)

# Raw columns allowed to drive live tree state and candidate behavioral/temporal features.
ALLOWED_RAW_BEHAVIORAL_COLS: frozenset[str] = frozenset(
    {
        "event_type",
        "executable",
        "timestamp_us",
    }
)

# Exact 7 columns to keep when loading *.events.jsonl.
LOADED_EVENT_COLS: tuple[str, ...] = (
    "event_id",
    "timestamp_us",
    "machine_id",
    "event_type",
    "process_key",
    "parent_process_key",
    "executable",
)

# Exact 4 columns to keep when loading initial_processes.json
# (no event_id, timestamp_us, or event_type exist in that file).
LOADED_INITIAL_COLS: tuple[str, ...] = (
    "machine_id",
    "process_key",
    "parent_process_key",
    "executable",
)


def assert_no_forbidden_features(feature_cols: Iterable[str]) -> None:
    """Raise ValueError if any banned identifier column is present in feature_cols."""
    leaked = sorted(set(feature_cols) & FORBIDDEN_FEATURE_COLS)
    if leaked:
        raise ValueError(
            f"Forbidden identifier column(s) passed as features: {leaked}"
        )


def load_events_df(
    path: str | Path,
    *,
    index_by_event_id: bool = True,
) -> pd.DataFrame:
    """Load an *.events.jsonl file into a DataFrame with only the 7 needed columns.

    Streams line-by-line via json.loads so dropped columns (like argv lists) are
    never allocated in pandas and timestamp_us stays exact int64 microseconds.
    """
    file_path = Path(path)
    cols: dict[str, list] = {col: [] for col in LOADED_EVENT_COLS}

    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            ev = json.loads(line)
            for col in LOADED_EVENT_COLS:
                cols[col].append(ev[col])

    df = pd.DataFrame(cols)
    df["timestamp_us"] = df["timestamp_us"].astype("int64")

    if index_by_event_id:
        df = df.set_index("event_id", verify_integrity=True)

    return df


def load_initial_processes_df(path: str | Path) -> pd.DataFrame:
    """Load initial_processes.json into a DataFrame with only the 4 needed columns.

    Uses a default RangeIndex because initial_processes.json has no event_id.
    """
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    cols: dict[str, list] = {
        col: [rec[col] for rec in records] for col in LOADED_INITIAL_COLS
    }
    return pd.DataFrame(cols)


def load_data_df(
    path: str | Path,
    *,
    index_by_event_id: bool = True,
) -> pd.DataFrame:
    """Load any tabular dataset file (*.events.jsonl or initial_processes.json)."""
    file_path = Path(path)
    if file_path.suffix == ".jsonl":
        return load_events_df(file_path, index_by_event_id=index_by_event_id)
    if file_path.name == "initial_processes.json":
        return load_initial_processes_df(file_path)
    raise ValueError(
        f"Unsupported tabular dataset file: {file_path.name}. "
        "Expected *.events.jsonl or initial_processes.json."
    )
