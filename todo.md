# TODO (Triggered Checks & Deferred Tasks)

*Review this file after completing each stage to check whether any trigger conditions below have been met.*

## After the first training:
- [ ] **Identifier-invariance permutation test:** Randomly replace all `machine_id`, `process_key`, `event_id`, `boot_id`, and `host_pid` values (preserving parent–child links and each machine's `group_id`) and assert that every `anomaly_score` and `is_alert` output is bit-for-bit identical.
