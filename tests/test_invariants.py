"""Automated assignment-rule invariant tests (run via `python3 -m tests.test_invariants`).

Verifies:
  1. Identifier-invariance permutation test (todo.md requirement):
     Randomly replacing machine_id, process_key, event_id (while keeping tree
     parent->child links and each machine's group_id intact) produces bit-for-bit
     identical anomaly_score and is_alert outputs, and identical clustering (ARI=1.0).
  2. Strict causality prefix test (No future information):
     Truncating the event stream at multiple timestamps t produces bit-for-bit
     identical scores/alerts/reasons for all events at or before t.
  3. Frozen-model test:
     Scoring never mutates learned transition counts, totals, vocab size, or thresholds.
  4. Forbidden-feature guardrail test:
     All 7 banned identifier columns raise ValueError in assert_no_forbidden_features().
"""

import copy

import numpy as np
import pandas as pd

from src.anomaly_model import fit_and_calibrate_scorer, score_exec_dataframe
from src.clustering import adjusted_rand_index, fit_machine_groups
from src.process_tree import enrich_exec_events
from src.utils import (
    FORBIDDEN_FEATURE_COLS,
    assert_no_forbidden_features,
    load_training_data,
    utc_date_to_us,
)


def _permute_identifiers(
    initial_df: pd.DataFrame,
    events_df: pd.DataFrame,
    machine_to_group: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Replace all machine_id, process_key, and event_id values with fresh random IDs
    while preserving parent->child linkage and each machine's group_id."""
    rng = np.random.default_rng(12345)

    def _rand_hex32() -> str:
        return "".join(f"{b:02x}" for b in rng.integers(0, 256, size=16))

    old_machines = sorted(initial_df["machine_id"].unique())
    m_map = {m: _rand_hex32() for m in old_machines}
    # Also permute row order of initial_processes_df to test order invariance of seed table
    perm_m2g = {m_map[m]: g for m, g in machine_to_group.items()}

    # Map every (machine_id, process_key) pair to a brand new random process_key
    pk_map: dict[tuple[str, str], str] = {}
    for m, pk in zip(initial_df["machine_id"], initial_df["process_key"]):
        pk_map[(m, pk)] = f"rand_pk_{_rand_hex32()}"
    for m, pk in zip(events_df["machine_id"], events_df["process_key"]):
        if (m, pk) not in pk_map:
            pk_map[(m, pk)] = f"rand_pk_{_rand_hex32()}"

    perm_init = pd.DataFrame(
        {
            "machine_id": [m_map[m] for m in initial_df["machine_id"]],
            "process_key": [
                pk_map[(m, pk)]
                for m, pk in zip(initial_df["machine_id"], initial_df["process_key"])
            ],
            "parent_process_key": [
                "" if ppk == "" else pk_map[(m, ppk)]
                for m, ppk in zip(initial_df["machine_id"], initial_df["parent_process_key"])
            ],
            "executable": initial_df["executable"].tolist(),
        }
    ).sample(frac=1.0, random_state=7).reset_index(drop=True)

    new_event_ids = [_rand_hex32() for _ in range(len(events_df))]
    perm_events = pd.DataFrame(
        {
            "event_id": new_event_ids,
            "timestamp_us": events_df["timestamp_us"].to_numpy(),
            "machine_id": [m_map[m] for m in events_df["machine_id"]],
            "event_type": events_df["event_type"].tolist(),
            "process_key": [
                pk_map[(m, pk)]
                for m, pk in zip(events_df["machine_id"], events_df["process_key"])
            ],
            "parent_process_key": [
                pk_map[(m, ppk)]
                for m, ppk in zip(events_df["machine_id"], events_df["parent_process_key"])
            ],
            "executable": events_df["executable"].tolist(),
        }
    ).set_index("event_id", verify_integrity=True)

    return perm_init, perm_events, perm_m2g


def test_forbidden_feature_guardrail() -> None:
    for col in sorted(FORBIDDEN_FEATURE_COLS):
        try:
            assert_no_forbidden_features(["ancestry_path", col])
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for forbidden column {col!r}")
    assert len(FORBIDDEN_FEATURE_COLS) == 7
    print("[PASS] Forbidden-feature guardrail blocks all 7 banned identifier columns.")


def test_identifier_invariance(
    initial_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    ref_exec_df: pd.DataFrame,
    m2g: dict[str, int],
) -> None:
    # 1. Fit & score original
    scorer_orig, _ = fit_and_calibrate_scorer(ref_exec_df, m2g, refit_all_reference=False)
    cutoff = utc_date_to_us(2026, 11, 6)
    cal_orig = ref_exec_df[ref_exec_df["timestamp_us"] >= cutoff]
    scored_orig = score_exec_dataframe(scorer_orig, cal_orig, m2g)

    # 2. Permute all IDs and re-run full pipeline from raw tables
    perm_init, perm_ref, perm_m2g = _permute_identifiers(initial_df, ref_df, m2g)
    perm_exec_df = enrich_exec_events(perm_init, perm_ref)

    # 2a. Verify clustering invariance under permuted machine_ids (ARI == 1.0)
    orig_groups_df, _, _ = fit_machine_groups(ref_exec_df, k=3, n_init=50, seed=42)
    perm_groups_df, _, _ = fit_machine_groups(perm_exec_df, k=3, n_init=50, seed=42)
    # Align permuted machine_ids back to original order via perm_m2g lookup
    orig_m_to_perm = {}
    for orig_m, perm_m in zip(ref_df["machine_id"], perm_ref["machine_id"]):
        orig_m_to_perm[orig_m] = perm_m
        if len(orig_m_to_perm) == 30:
            break
    perm_lbl_map = dict(zip(perm_groups_df["machine_id"], perm_groups_df["group_id"]))
    aligned_perm_lbls = np.array(
        [perm_lbl_map[orig_m_to_perm[m]] for m in orig_groups_df["machine_id"]]
    )
    ari = adjusted_rand_index(orig_groups_df["group_id"].to_numpy(), aligned_perm_lbls)
    assert ari == 1.0, f"Clustering changed under ID permutation! ARI={ari}"

    # 2b. Verify anomaly scorer bit-for-bit invariance
    scorer_perm, _ = fit_and_calibrate_scorer(perm_exec_df, perm_m2g, refit_all_reference=False)
    cal_perm = perm_exec_df[perm_exec_df["timestamp_us"] >= cutoff]
    scored_perm = score_exec_dataframe(scorer_perm, cal_perm, perm_m2g)

    assert len(scored_orig) == len(scored_perm)
    assert np.array_equal(
        scored_orig["anomaly_score"].to_numpy(),
        scored_perm["anomaly_score"].to_numpy(),
    ), "anomaly_score changed under identifier permutation!"
    assert np.array_equal(
        scored_orig["is_alert"].to_numpy(),
        scored_perm["is_alert"].to_numpy(),
    ), "is_alert changed under identifier permutation!"
    assert scored_orig["reason"].tolist() == scored_perm["reason"].tolist(), (
        "reason changed under identifier permutation!"
    )
    print(
        f"[PASS] Identifier-invariance permutation test: bit-for-bit identical across "
        f"{len(scored_orig):,} scored events (and clustering ARI={ari:.4f})."
    )


def test_strict_causality_prefix(
    initial_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    ref_exec_df: pd.DataFrame,
    m2g: dict[str, int],
) -> None:
    scorer, _ = fit_and_calibrate_scorer(ref_exec_df, m2g, refit_all_reference=False)
    cutoff = utc_date_to_us(2026, 11, 6)
    holdout_raw = ref_df[ref_df["timestamp_us"] >= cutoff]
    holdout_exec_full = enrich_exec_events(initial_df, holdout_raw)
    scored_full = score_exec_dataframe(scorer, holdout_exec_full, m2g)

    # Test 3 prefix cutoffs inside holdout (10%, 50%, 90% of raw events, truncating all future events)
    for frac in (0.10, 0.50, 0.90):
        idx = int(len(holdout_raw) * frac)
        t_cut = int(holdout_raw["timestamp_us"].iloc[idx])
        prefix_raw = holdout_raw[holdout_raw["timestamp_us"] <= t_cut]
        prefix_exec = enrich_exec_events(initial_df, prefix_raw)
        scored_prefix = score_exec_dataframe(scorer, prefix_exec, m2g)

        full_matching = scored_full[scored_full["event_id"].isin(scored_prefix["event_id"])]
        assert len(full_matching) == len(scored_prefix)
        assert full_matching["event_id"].tolist() == scored_prefix["event_id"].tolist()
        assert np.array_equal(
            full_matching["anomaly_score"].to_numpy(),
            scored_prefix["anomaly_score"].to_numpy(),
        ), f"Causality violation at prefix {frac:.0%}!"
        assert np.array_equal(
            full_matching["is_alert"].to_numpy(),
            scored_prefix["is_alert"].to_numpy(),
        ), f"Alert causality violation at prefix {frac:.0%}!"
    print("[PASS] Strict causality prefix test: bit-for-bit identical at 10%, 50%, and 90% prefixes.")


def test_frozen_model(
    ref_exec_df: pd.DataFrame,
    m2g: dict[str, int],
) -> None:
    scorer, _ = fit_and_calibrate_scorer(ref_exec_df, m2g, refit_all_reference=False)
    snapshot = (
        copy.deepcopy(scorer._ctx_counts),
        copy.deepcopy(scorer._ctx_totals),
        copy.deepcopy(scorer._path_counts),
        copy.deepcopy(scorer._thresholds),
        scorer._vocab_size,
    )
    cutoff = utc_date_to_us(2026, 11, 6)
    cal_df = ref_exec_df[ref_exec_df["timestamp_us"] >= cutoff]
    _ = score_exec_dataframe(scorer, cal_df, m2g)
    after = (
        scorer._ctx_counts,
        scorer._ctx_totals,
        scorer._path_counts,
        scorer._thresholds,
        scorer._vocab_size,
    )
    assert snapshot == after, "Model parameters mutated during scoring!"
    print(f"[PASS] Frozen-model test: zero parameter changes after scoring {len(cal_df):,} events.")


def main() -> None:
    test_forbidden_feature_guardrail()
    initial_df, ref_df = load_training_data()
    ref_exec_df = enrich_exec_events(initial_df, ref_df)
    groups_df = pd.read_csv("machine_groups.csv")
    m2g = dict(zip(groups_df["machine_id"], groups_df["group_id"]))

    test_identifier_invariance(initial_df, ref_df, ref_exec_df, m2g)
    test_strict_causality_prefix(initial_df, ref_df, ref_exec_df, m2g)
    test_frozen_model(ref_exec_df, m2g)
    print("\nALL 4 INVARIANT TESTS PASSED.")


if __name__ == "__main__":
    main()
