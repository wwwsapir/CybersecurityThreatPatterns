"""Shared constants and guardrails for the Process Behaviour Assignment."""

from collections.abc import Iterable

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


def assert_no_forbidden_features(feature_cols: Iterable[str]) -> None:
    """Raise ValueError if any banned identifier column is present in feature_cols."""
    leaked = sorted(set(feature_cols) & FORBIDDEN_FEATURE_COLS)
    if leaked:
        raise ValueError(
            f"Forbidden identifier column(s) passed as features: {leaked}"
        )
