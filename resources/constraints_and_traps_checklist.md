# Hard Constraints & Traps Checklist

A self-contained checklist of hard rules, subtle failure modes, and deliverable contracts for the Process Behaviour Assignment.

---

## 1. The 5 Core Landmines

1. **Strict causality (No future information)**
   * When scoring `development` or `evaluation`, an event's score may use ONLY the `reference` period plus events **at or before its own timestamp** (files are sorted by `timestamp_us`, then `event_id`).
   * **Forbidden:** using an event's later children, process lifetime (`exit` time), or any later event. (Fitting on `reference` *may* use all reference events.)
   * **Traps to avoid:** Fitting TF-IDF/IDF weights, scalers, `argv` vocabularies, normalization statistics, or percentile ranks across the full `development` or `evaluation` batch. Every vocabulary, normalizer, and parameter must be fitted strictly on `reference`.

2. **No identifiers as features**
   * **Forbidden as behavioral features:** `machine_id`, `boot_id`, `process_key`, `event_id`, `host_pid`, `host_ppid`.
   * **Permitted ONLY for:** joining records to build the process tree, looking up a machine's `group_id`, and writing output CSVs.
   * **Traps to avoid:** Indirectly leaking PIDs/PPIDs or PID deltas into a feature vector; computing per-machine (instead of per-group) normal baselines; or keying the live process tree by `process_key` alone — `process_key` is unique *within a machine*, so the tree must be keyed by `(machine_id, process_key)` to prevent cross-machine collisions.

3. **Frozen model, live process tree**
   * Machine groups, model parameters, and the alert threshold must be learned on `reference` and kept **frozen** for the main result. (Any experiment that updates model parameters during `development` or `evaluation` must be reported *separately*.)
   * Continuously updating the **live process tree** while scoring `development` and `evaluation` (tracking which processes exist, their parents, and their current executables) is **required** and is not considered learning.
   * **Process tree lifecycle mechanics:**
     * Seed the tree from `initial_processes.json` (a JSON **array**, not JSONL; 150 records = 5 per machine; 9 fields — no `event_id`, `event_type`, `timestamp_us`, or `argv`; each machine's `systemd` root has empty `parent_process_key` and `host_ppid == 0`; initial processes stay alive for the entire recording).
     * `fork`: process is created and **still runs its parent's executable**.
     * `exec`: process switches to its own executable. **These are the only events to score.**
     * `exit`: process terminates.
   * **Traps to avoid:** Resetting process-tree state between `reference` → `development` → `evaluation` instead of verifying and carrying live processes across file boundaries; failing to update a process's executable on `exec` before its children read their parent's executable.

4. **"Not every field carries useful signal" (Signal vs. Noise audit)**
   * **Explicit `uid` simplification:** User changes between parent and child are not modeled in this synthetic data, so a child's `uid` differing from its parent's (e.g., root `sshd` → user 1000) does **not** carry meaning.
   * `boot_id` is constant (one boot per machine) and forbidden as a feature.
   * **Traps to avoid:** Blindly feeding every column (including `uid` transitions or raw unnormalized `argv` tokens such as ephemeral paths/IDs) into a model without first auditing which fields carry real behavioral signal.

5. **Justified thresholding & fair baseline calibration**
   * **Do not assume a fixed percentage of events is abnormal** (no arbitrary top-k% cutoff or fixed `contamination` rate).
   * **Required `reference` workflow order:**
     1. Learn machine groups (may use all 7 days of `reference`, Nov 1–7).
     2. Fit the scoring model on earlier `reference` days and hold back the last days (e.g., Nov 6–7) to calibrate and check the threshold (there is no separate holdout file).
     3. Optionally refit the model on all 7 `reference` days, **keeping the same threshold rule**.
   * **Fair baseline comparison:** Calibrate the single-group baseline (`baseline_scores.csv`) with the **exact same threshold procedure** as the grouped model.

---

## 2. Period Hygiene & Scope Rules

* **`reference.events.jsonl` (Nov 1–7, 2026 | 212,490 events | 70,830 `exec`):** Normal activity only. Fit groups, model parameters, and alert threshold here.
* **`development.events.jsonl` (Nov 8–9, 2026 | 60,816 events | 20,272 `exec`):** Unlabelled mix of normal and anomalous activity. Explore freely to compare design choices; **never treat as clean training data**.
* **`evaluation.events.jsonl` (Nov 10–12, 2026 | 91,062 events | 30,354 `exec`):** Unlabelled mix of normal and anomalous activity. Produce final scores and explain findings; do not tune model/hyperparameters on it.
* **Data boundaries & safety:** Use only files from `dataset.zip`. Commands and arguments in the telemetry are illustrative — never execute them.
* **Core modeling requirements:**
  * **Grouping:** 30 machines, each running one stable unlabelled workload for the whole recording. Choose the number of groups $K$ and justify it.
  * **Ancestry:** Score every `exec` event against its own group's normal behavior using **both parent–child relationships and deeper ancestry** (not just 1-hop parent → child).
  * **Baseline:** Compare against the **same method** fitted with all 30 machines treated as one group.
  * **Complexity bar:** A well-reasoned statistical approach is enough; avoid unnecessary over-engineering.

---

## 3. Exact Deliverable & Output Schema Contracts

* **Runnable code** with clear instructions to reproduce all results.
* **`machine_groups.csv`**:
  * Columns: `machine_id,group_id`
  * Exactly **30 rows** (one per machine).
* **`event_scores.csv`** (grouped model) and **`baseline_scores.csv`** (single-group baseline):
  * Columns: `event_id,anomaly_score,is_alert,reason`
  * Exactly **30,354 rows** (one row for every evaluation `exec` event, each `event_id` appearing exactly once).
  * `anomaly_score`: finite number, **higher = more anomalous** *(watch sign conventions if using log-likelihood or `decision_function`)*.
  * `is_alert`: lowercase `true` or `false` *(do not accidentally emit Python `True`/`False`)*.
  * `reason`: short, human-readable explanation.
* **Short report covering all 5 required areas:**
  1. How the number of groups ($K$) and the grouping were chosen, and what distinguishes the groups.
  2. Scoring method and threshold justification.
  3. **Label-free comparison with the single-group baseline**, including all 4 required points:
     * false alerts on the held-back clean reference days;
     * alert counts on `development` and `evaluation`;
     * alert overlap between grouped and baseline methods;
     * concrete examples whose score changes because of grouping.
  4. Top findings, explained through **process ancestry and peer machines**.
  5. **Suspected false positives** and limitations *(terminology rule: always call benign-looking alerts **suspected** false positives, since `development` and `evaluation` have no labels)*.
