# TODO (Triggered Checks & Deferred Tasks)

*Review this file after completing each stage to check whether any trigger conditions below have been met.*

## After the first training:
- [x] **Identifier-invariance permutation test:** Randomly replace all `machine_id`, `process_key`, `event_id`, `boot_id`, and `host_pid` values (preserving parent–child links and each machine's `group_id`) and assert that every `anomaly_score` and `is_alert` output is bit-for-bit identical. *(Verified via `python3 -m tests.test_invariants`: bit-for-bit identical across all 20,132 holdout events + clustering `ARI = 1.0000`.)*
