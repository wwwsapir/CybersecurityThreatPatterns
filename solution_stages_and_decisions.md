# Solution Stages & Decisions

A living log of our methodology, empirical findings, design decisions, and trade-offs for defending the Process Behaviour Assignment in an interview. Every decision below is backed by direct checks on the dataset under `resources/dataset/`.

---

## Stage 1: Dataset Schema, Data Types & Integrity Audit

### Goal
Inspect all five files in `resources/dataset/` before choosing any model—verify every assumption in [assignment.md](assignment.md), measure actual column distributions and types, and surface synthetic quirks or hidden traps early.

### Files Verified
| File | Records | `exec` Events | Time Span (UTC) | Notes |
|---|---|---|---|---|
| `manifest.json` | 7 keys | – | – | Format v1, 30 machines, `scored_event_type = "exec"`, `synthetic = true` |
| `initial_processes.json` | 150 (5 × 30) | – | `2026-10-31 00:00:00.000001–.000400` | JSON array; 9 fields; identical 5 roots per machine (`systemd`, `python3`, `bash`, `cron`, `sshd`) |
| `reference.events.jsonl` | 212,490 | 70,830 | `2026-11-01 00:01:02` – `2026-11-07 23:58:45` | Normal activity only; 5,037–9,927 events/machine |
| `development.events.jsonl` | 60,816 | 20,272 | `2026-11-08 00:01:13` – `2026-11-09 23:58:32` | Unlabeled mixture; 1,560–2,559 events/machine |
| `evaluation.events.jsonl` | 91,062 | 30,354 | `2026-11-10 00:01:07` – `2026-11-12 23:59:02` | Unlabeled mixture; 2,304–4,215 events/machine |

### Column Inventory & Observed Types (`pandas 2.2.2`)
No `null` or mixed-type values exist in any column across all 364,368 event records and 150 initial process records.

| Column | JSON Type | Python Type | Pandas Dtype (`read_json`) | Present In | Observed Behavior in Practice |
|---|---|---|---|---|---|
| `event_id` | string | `str` | `object` | `.events.jsonl` | 32-char lowercase hex; 100% globally unique (0 duplicates) |
| `timestamp_us` | integer | `int` | `datetime64[ns]`* (`int64` if `convert_dates=False`) | `.events.jsonl` | Strictly increasing with 0 ties; 0 sort violations |
| `event_type` | string | `str` | `object` | `.events.jsonl` | Strictly `fork` → `exec` → `exit` (1:1:1 per process) |
| `argv` | array | `list[str]` | `object` | `.events.jsonl` | Always `[]` on `fork`; always `[basename(executable), "/srv/jobs/<12-hex>"]` on `exec`/`exit` |
| `machine_id` | string | `str` | `object` | Both | 30 unique 32-char hex IDs; all 30 present in every file |
| `boot_id` | string | `str` | `object` | Both | 30 unique 32-char hex IDs; strictly 1:1 with `machine_id` |
| `process_key` | string | `str` | `object` | Both | Always `<machine_id>:<boot_id>:<host_pid>`; globally unique |
| `parent_process_key` | string | `str` | `object` | Both | Always resolves to an already-seen live parent (`""` only on `systemd`) |
| `host_pid` | integer | `int` | `int64` | Both | `1, 100, 200, 300, 400` in initial; `1001..6445` in events |
| `host_ppid` | integer | `int` | `int64` | Both | `0` for `systemd`, `1` for other initial daemons; matches parent `host_pid` (0 mismatches) |
| `process_start_us` | integer | `int` | `int64` | Both | Equals `fork` `timestamp_us`; constant across `fork`/`exec`/`exit` |
| `executable` | string | `str` | `object` | Both | Closed vocabulary: same 16 `exec` binaries and 8 parent (`fork`) binaries in all 3 files |
| `uid` | integer | `int` | `int64` | Both | `0` or `1000` in initial; **constant `1000` on 100% of events** |

*\*Pandas gotcha:* `pd.read_json(..., lines=True)` defaults to `convert_dates=True` and auto-converts `timestamp_us` (because its name contains `"timestamp"`) to tz-naive `datetime64[ns]`, while leaving `process_start_us` as `int64`. Always disable date auto-conversion (`convert_dates=False`) or parse via `json.loads` to keep timestamps as exact `int64` microseconds.

### Key Empirical Findings & Invariants
* **All assignment schema claims hold with 0 violations:** exact event/exec counts, date boundaries, strict timestamp ordering, 0 orphan processes, 0 dead parents, 0 events emitted by the 150 initial processes.
* **No cross-file process carryover:** 0 non-initial processes stay alive across `reference` → `development` → `evaluation`. Every chain in `development` and `evaluation` starts from the 5 `initial_processes.json` roots (tree depths from `systemd` are strictly 1–4).
* **Closed executable vocabulary:** All three splits share the exact same 16 `exec` binaries (`/usr/bin/sh`, `python3`, `convert`, `make`, `gcc`, `gzip`, `node`, `bash`, `awk`, `git`, `as`, `sort`, `id`, `find`, `curl`, `ps`). Anomalies cannot be detected by unseen binary names alone—they must come from ancestry, peer-group context, and/or temporal behavior.
* **Synthetic vs. real Linux contradictions observed:**
  1. `host_pid` is non-monotonic in time (29,147 backward/forward jumps per machine despite sorted PIDs forming exact `1001..1000+N`).
  2. Immediate `uid` drop (`0` → `1000`) on `fork` from root daemons without `setuid`.
  3. `argv` resets to `[]` on `fork` instead of inheriting the parent's `argv`.
  4. Constant `1,000 µs` (1.000 ms) delay between every `fork` and `exec` across all 121,456 processes.
  5. Strict 1:1:1 `fork` → `exec` → `exit` with no fork-without-exec or multi-exec chains, and synthetic `/srv/jobs/<12-hex>` argument on every binary.

---

## Stage 2: Column Pruning & Data-Loading Strategy

### Goal
Eliminate forbidden, zero-variance, and redundant columns *before* constructing pandas DataFrames so that:
1. Banned identifiers cannot accidentally leak into features.
2. High-cardinality random noise (`argv[1]`) cannot pollute modeling.
3. Memory overhead is reduced (especially avoiding 364k Python `list` allocations for `argv`).

### Column Disposition Decision (13 Columns → 7 Loaded, 3 Modeled)

#### 1. Drop at Load Time (6 columns — never loaded into pandas)
* **`boot_id`** — Banned as a feature by `assignment.md`; strictly 1:1 with `machine_id` (0 reboots), already embedded in `process_key`, unused in outputs.
* **`host_pid`** — Banned as a feature; redundant with `process_key` for tree construction and non-monotonic in time; unused in outputs.
* **`host_ppid`** — Banned as a feature; 100% redundant with `parent_process_key` (0 mismatches); unused in outputs.
* **`uid`** — Zero variance across all event files (`1000` on 364,368 / 364,368 events); `assignment.md` explicitly notes parent→child `uid` shifts from initial root daemons are meaningless.
* **`argv`** — Empirically carries zero signal beyond `executable`: `[]` on every `fork`, and `[basename(executable), "/srv/jobs/<12-hex>"]` on every `exec`/`exit`. All 121,456 `argv[1]` tokens are globally unique with uniform hex distribution (all 256 two-hex prefixes appear 423–537 times; each hex digit `0`–`f` appears ~91,092 times). Including it would only inject unique-ID noise.
* **`process_start_us`** — 100% mathematically redundant with `timestamp_us`: `process_start_us == fork.timestamp_us` and `exec.timestamp_us - process_start_us == 1,000 µs` identically on all 121,456 processes, and constant per role across all 30 machines in `initial_processes.json`.

#### 2. Load for Plumbing Only — Strictly Excluded from Features (4 columns)
* **`event_id`** — Primary key required for `event_scores.csv` and `baseline_scores.csv`.
* **`machine_id`** — Required to build per-machine profiles for grouping, write `machine_groups.csv`, map events to `group_id`, and scope process trees per machine.
* **`process_key` & `parent_process_key`** — Required to maintain the live process tree and reconstruct parent–child and deeper ancestry paths.

#### 3. Load as Candidate Behavioral / State Columns (3 columns)
* **`event_type`** — Drives live process-tree updates (`fork` registers node, `exec` updates executable & triggers scoring, `exit` marks node dead; `exit` is never used retroactively to score its own `exec`).
* **`executable`** — Primary behavioral signal for grouping and ancestry modeling.
* **`timestamp_us`** — Needed for strict chronological ordering, splitting `reference` into training vs. held-back calibration days (e.g., Nov 6–7), and testing whether temporal/rate features carry signal in EDA.

### Implementation Note on Loading into Pandas
* **`pd.read_json(..., lines=True)` does not support `usecols`** (unlike `pd.read_csv`), so calling `pd.read_json` directly still parses and allocates all 13 columns (including 364k `argv` lists) and triggers the `convert_dates=True` mismatch on `timestamp_us`.
* **Chosen loading pattern for EDA/pandas work:** Stream each `.jsonl` file line-by-line with `json.loads`, extract only the 7 kept keys (`KEEP_COLS = ("event_id", "timestamp_us", "machine_id", "event_type", "process_key", "parent_process_key", "executable")`), and construct the `pd.DataFrame` from those pruned records (optionally casting `event_type`, `executable`, and `machine_id` to `category`).
* **Architectural caveat for final scoring:** While pandas is convenient for EDA and group clustering, the final causal scoring replay can also run directly as a single-pass `json.loads` stream (O(live processes) memory), which enforces the **No future information** rule by construction.

### Interview Defense Talking Points (Stages 1–2)
* *"How do you know `argv` doesn't hide suspicious flags in `evaluation`?"* — We checked 100% of `exec` events across all three files (`reference`, `development`, `evaluation`), not just a sample: every single one has length 2, `argv[0] == basename(executable)`, and `argv[1]` matching `^/srv/jobs/[0-9a-f]{12}$` with uniform hex digit distribution and zero reuse. Note that we verified schema/format only—we did not tune any model parameters on `evaluation`.
* *"Why didn't you drop `machine_id` and `process_key` if identifiers are banned?"* — `assignment.md` bans identifiers as *behavioral features* while explicitly permitting them for tree joins, group lookups, and output CSV keys. We separate plumbing columns from feature columns explicitly and will enforce identifier-invariance with an automated permutation test later.
* *"Why drop `process_start_us` if process age might matter?"* — Because `exec` always occurs exactly `1,000 µs` after `fork`, `process_start_us` adds zero information beyond `timestamp_us` (and any causal parent age at a child's `exec` can be computed from the parent's `fork` `timestamp_us` stored in the live tree).

---

## Stage 3: Identifier-Leakage Guardrails (`src/utils.py`)

### Goal
Codify the boundary between **plumbing-only identifiers** and **allowed behavioral columns** in code before writing any loader or model, enforcing the `No identifiers as features` rule from [assignment.md](assignment.md).

### Design Trade-Off Considered
* **Rejected option — Prefixing forbidden columns (e.g. `no_training_machine_id`):** Rejected because a naming convention is only a visual hint (a model will still happily train on prefixed columns if passed the DataFrame), encourages blacklist-style filtering over explicit feature whitelisting, and introduces unnecessary renaming back and forth against `initial_processes.json` and the required output CSV schemas (`machine_id`, `event_id`).
* **Chosen approach — Centralized column governance + runtime assertion in [src/utils.py](src/utils.py):**
  * `PLUMBING_ONLY_ID_COLS`: the 4 kept identifiers (`event_id`, `machine_id`, `process_key`, `parent_process_key`), explicitly documented as join/routing/output-only.
  * `DROPPED_ON_LOAD_COLS`: the 6 columns excluded at load time.
  * `FORBIDDEN_FEATURE_COLS`: full 7-column blacklist (`PLUMBING_ONLY_ID_COLS` union the 3 dropped IDs `boot_id`, `host_pid`, `host_ppid` as a safety net).
  * `ALLOWED_RAW_BEHAVIORAL_COLS` & `LOADED_EVENT_COLS`: explicit whitelist of raw behavioral/state inputs and the 7 columns to load.
  * `assert_no_forbidden_features(feature_cols)`: runtime guard that raises `ValueError` if any blacklisted column is ever passed to training or scoring.

### Defense-in-Depth Plan
1. **Load-time pruning** (Stage 2) removes 3 banned IDs before they enter memory.
2. **Code-level guard** ([src/utils.py](src/utils.py)) blocks any blacklisted column from entering feature pipelines, alongside an architectural separation where model `fit()`/`score()` accept only `group_id` and whitelisted behavioral features.
3. **Behavioral verification** (tracked in [todo.md](todo.md) for right after first training): run an identifier-invariance permutation test replacing all IDs while keeping tree links and `group_id` intact to prove scores are bit-for-bit unchanged.

---

## Stage 4: Pruned Data Loading, Causal Process Trees & Saved Machine Trees (`machine_trees.json`)

### Goal
Build the clean, reusable data-loading and causal process-tree reconstruction pipeline—loading only training-permitted files—and persist an aggregated per-machine behavioral tree (`machine_trees.json`) for inspection and downstream reference.

### Key Decisions & Implementation
* **Whitelisted DataFrame loaders ([src/utils.py](src/utils.py)):**
  * `load_events_df()` streams `*.events.jsonl` line-by-line via `json.loads`, keeping only the 7 whitelisted columns (`event_id` set as unique index, `timestamp_us` forced to `int64`). The 6 dropped columns are never allocated in pandas.
  * `load_initial_processes_df()` loads `initial_processes.json` with its 4 kept columns (`RangeIndex`, since that file has no `event_id`).
* **Standard Python package entry point ([src/__init__.py](src/__init__.py), [src/main.py](src/main.py)):**
  * Kept `src/__init__.py` side-effect-free (1-line docstring only) and placed `main()` in `src/main.py` (runnable via `python3 -m src.main`) to avoid circular imports.
  * `load_training_data()` loads **only** `initial_processes.json` and `reference.events.jsonl` (excluding `development` and `evaluation` from training by construction).
* **Causal live process-tree replay ([src/process_tree.py](src/process_tree.py)):**
  * `enrich_exec_events()` seeds live state keyed by `(machine_id, process_key)` from `initial_processes.json`, updates on `fork` → `exec` → `exit` in strict chronological order (zero future information), and attaches `parent_executable`, `grandparent_executable`, ordered `ancestry_path` tuple, and `depth` to every `exec` event (`70,830` rows in `reference`, max depth `4`).
  * Kept **full executable paths** (e.g. `/usr/bin/sh`, never stripped to basenames) so directory context (such as `/tmp/sh` vs. `/usr/bin/sh` in real telemetry) is preserved.
* **Saved per-machine behavioral trees ([machine_trees.json](machine_trees.json)):**
  * `build_machine_trees()` + `save_machine_trees()` aggregate each machine's `reference` `exec` counts into a `/usr/bin/systemd`-rooted tree (marking the 5 initial processes with `is_initial: true` and accumulating `exec_count` along every observed ordered path) and save all 30 trees to [machine_trees.json](machine_trees.json) for future reference and manual inspection.
  * Initial observation from [machine_trees.json](machine_trees.json): all 30 machines fall into exactly **3 distinct tree topologies** (`10` machines with 12 paths, `10` with 14 paths, `10` with 15 paths; 25 distinct paths fleet-wide)—to be validated quantitatively via multi-view clustering next (checking for any hidden frequency/rate sub-clusters).

---

## Stage 5: Timestamp Analysis & Clean Temporal Holdout Split (`reference` Nov 1–5 vs. Nov 6–7)

### Goal
Audit whether `timestamp_us` carries behavioral timing signal (wall-clock schedule or process-lifecycle latencies) and partition the clean 7-day `reference` dataset chronologically into a **model-fitting window** and an **out-of-sample, guaranteed-clean validation/calibration window** before training any anomaly scorer, following [assignment.md](assignment.md).

### Timestamp Signal Decisions (Excluded Timing Features)
Empirical checks show that wall-clock schedules and per-process spawn latencies are synthetic constants/noise with zero behavioral signal:
1. **Wall-clock time (`hour`, `day-of-week`, `minute`):** All 30 machines operate uniformly 24/7 (`0/30` hosts have silent hours, days, or minutes; on `34,182` independent root jobs in `reference`, per-machine $\chi^2 / \text{df}$ median is `0.99` for hours and `0.96` for minutes, and `cron` children fire uniformly across minutes `0`–`59`).
2. **Parent `fork` → child `fork` latency (non-initial parents):** Consistently **`91.0`–`108.9 ms`** (mean `100.0 ms`, std `3.67 ms`) across all 30 machines, all 5 non-initial parent binaries, and both `reference` (`n = 36,648`) and `development` (`n = 10,500`, zero outliers). *(Attaching this delta to the parent would also violate the no-future-information rule.)*
3. **Process `fork` → `exec` latency:** Literally **constant `1,000 µs` (`1.000 ms`)** across **100% of all `121,456` processes** in `reference`, `development`, and `evaluation` (`min = 1,000 µs`, `max = 1,000 µs`, zero variance).

*(Decision: do not engineer wall-clock or spawn-latency features from `timestamp_us`; retain `timestamp_us` for causal ordering, the clean holdout split below, and checking job rate/burstiness.)*

### Verified Split Specification
* **UTC Cutoff:** `2026-11-06 00:00:00 UTC` (`timestamp_us = 1793923200000000`)
* **Fit Window (Days 1–5, Nov 1–5):** `152,094` events (`50,698` `exec` events, `71.6%`)
* **Clean Calibration / Holdout Window (Days 6–7, Nov 6–7):** `60,396` events (`20,132` `exec` events, `28.4%`—nearly identical in size to `development`'s `20,272` `exec` events)
* **Boundary Integrity:** `0` processes span the Nov 5 → Nov 6 midnight boundary, so no process chain is split across train and holdout.

### Why This Split Is Important (Interview Defense)
1. **Only way to measure false positives cleanly:** Both `development` and `evaluation` are **unlabeled mixtures** containing unknown anomalies, so you cannot compute a true false-positive rate on them. Holding back Nov 6–7 gives a guaranteed-clean, unseen validation set where every alert is a known false positive.
2. **Prevents in-sample threshold optimism:** Setting the alert threshold on the same events used to fit model parameters underestimates tail scores on unseen normal activity, leading to excessive false alerts in `development`/`evaluation`.
3. **Fair, label-free baseline comparison:** [assignment.md](assignment.md) requires comparing the grouped model against the single-group baseline on **false alerts on the held-back clean reference days** using the exact same threshold calibration rule.
4. **Why chronological instead of random split:** A random row split would break parent–child process chains across train/validation and violate causal time ordering. Splitting by day mirrors production deployment (past normal data → future unseen days).
5. **Exact order of use (per [assignment.md](assignment.md)):**
   * **All 7 days (Nov 1–7):** Learn machine groups *(and cross-check stability via Days 1–3 vs. Days 4–7)*.
   * **Days 1–5 → Days 6–7:** Fit both the grouped model and single-group baseline on Nov 1–5; calibrate and evaluate clean false alerts on Nov 6–7.
   * **Final refit (optional):** Refit model parameters on all 7 `reference` days while keeping the exact same threshold rule fixed.

---

## Stage 6: Machine-Clustering Representation & Algorithm Choice

### Goal
Select a production-ready clustering method to group the 30 machines by their `reference` behavior, and establish a rigorous, reproducible way to choose and justify $K$.

### Input Representation (`src/clustering.py`)
* Build a **`30 × 25` numeric probability matrix** (`probs_df`): one row per machine, one column per distinct ordered `ancestry_path` observed in `reference.events.jsonl` (7 days), where cell $(m, j)$ is machine $m$'s proportion of `exec` events on path $j$ ($\sum_j p_{m,j} = 1$).
* **Why continuous path probabilities over binary presence (`0/1`):** Binary features (e.g. K-Modes / binary Jaccard) discard frequency ratios (such as `systemd -> python3 -> sh` running at `18.5%` on App/Media vs. `1.9%` on Cron/ETL) and are fragile to a single stray command flipping `0 -> 1`.
* **Why ordered `ancestry_path` over `executable` unigrams:** Preserves parent→child direction and depth (e.g., `python3 -> sh` vs. `cron -> sh -> python3`).
* **Identifier compliance:** Only the pure `30 × 25` float matrix enters the clustering model; `machine_id` is strictly a row label used afterward to map `machine_id -> group_id`.

### Chosen Production Model: Hellinger K-Means (`sqrt(p_m)`)
* **Feature transform:** Apply $\mathbf{x}_m = \sqrt{\mathbf{p}_m}$ before K-Means so Euclidean distance in $\mathbb{R}^{25}$ equals the **Hellinger distance** between probability distributions (bounded, zero-safe, tightly equivalent to JSD, and avoids letting 1–2 largest paths dominate raw Euclidean squared error).
* **Why K-Means for production:**
  * **Scales linearly ($O(N \cdot K \cdot D)$):** Unlike Agglomerative Hierarchical Clustering ($O(N^2)$ memory / $O(N^3)$ time), K-Means handles a growing production fleet (thousands of machines) without needing an $N \times N$ pairwise distance matrix.
  * **Clean onboarding of new machines:** Produces explicit workload centroids for assigning future machines via `fit()` / `predict()`.
  * **Why not alternatives:** DBSCAN can leave hosts unassigned as noise (`-1`) and is fragile at $N = 30$; full GMM overfits covariances at $N = 30, D = 25$; plain Multinomial EM suffers from count-scale BIC over-splitting under mild per-host variance.
* **Mitigating K-Means' local-minimum risk:** Run K-Means with `k-means++` initialization across **multiple independent restarts** (with a fixed random seed for reproducibility) and select the run with the lowest total within-cluster squared distance to centroids (inertia).

### Cross-Check & $K$-Validation Method: Agglomerative Hierarchical Clustering + JSD
* Because our fleet currently has only **$N = 30$ machines**, computing the full `30 × 30` pairwise **Jensen–Shannon Distance (JSD)** matrix and running deterministic **Agglomerative Hierarchical Clustering** (average linkage) takes <1 ms.
* **Role in the pipeline:** Hierarchical + JSD does not require specifying $K$ upfront—it builds the full merge tree ($K = 30 \to 1$) and exposes the **merge-height jump** directly. We use it alongside silhouette scores over $K = 2..8$, multi-view checks (`executable`, `parent -> child`, `ancestry_path`), and Day 1–3 vs. Day 4–7 stability to independently confirm that our chosen $K$ and Hellinger K-Means assignments are not artifacts of initialization or spherical assumptions.

---

## Stage 7: Hellinger K-Means Fitting & Per-$K$ Sweep ($K = 2..8$)

### Goal
Generate the Hellinger-transformed machine vector table from `reference.events.jsonl` and fit multi-restart Hellinger K-Means across $K = 2..8$ so we can evaluate cluster compactness and separation quantitatively and visually.

### Execution & Artifacts
* **Hellinger feature matrix ([src/build_machine_vectors.py](src/build_machine_vectors.py)):** Exported the `30 × 25` $\sqrt{\mathbf{p}_m}$ matrix (indexed by `machine_id`, columns = all 25 ordered `ancestry_path` titles, L2 norm `1.000000` per row) to [benchmarks/paths_hellinger_dist_clustering_references.csv](benchmarks/paths_hellinger_dist_clustering_references.csv).
* **Multi-restart K-Means sweep ([src/clustering.py](src/clustering.py), [src/audit_clustering.py](src/audit_clustering.py)):** Ran `fit_hellinger_kmeans()` (`k-means++`, `n_init = 50` restarts, `seed = 42`, pure `numpy`) for every $K \in \{2..8\}$, saving the full per-$K$ metrics (`min_inertia_sq_dist`, `total_dist_to_centroid`, `mean_dist_to_centroid`, Hellinger & JSD silhouette scores, and cross-method ARI) to [benchmarks/kmeans_result_per_k.csv](benchmarks/kmeans_result_per_k.csv).
* **Visual graphs ([src/plot_clustering_benchmarks.py](src/plot_clustering_benchmarks.py)):** Generated zero-dependency vector `.svg` line charts (chosen over installing `matplotlib` globally outside a venv to preserve clean reproducibility):
  * Combined 3×3 overview: [benchmarks/kmeans_result_per_k_overview.svg](benchmarks/kmeans_result_per_k_overview.svg)
  * Per-metric line graphs directory: `benchmarks/k_graphs_per_metric/`

---

## Stage 8: Deciding on $K = 3$

### Goal
Select the final number of machine groups $K$ using convergent quantitative evidence rather than relying on a single metric or visual impression.

### Quantitative Evidence (see `benchmarks/kmeans_result_per_k_overview.svg` & `benchmarks/k_graphs_per_metric/`)
* **Sharp inertia elbow:** Minimum squared-distance inertia drops **98.1%** from $K = 2$ (`7.4708`, total dist `12.8569`) to **$K = 3$** (`0.1396`, total dist `1.8816`), then flattens out at $K = 4$ (`0.1172`) and beyond (`0.0979` → `0.0564`).
* **Clear silhouette peak:** Peaks strongly at **$K = 3$** (`0.9226` Hellinger / `0.9080` JSD), compared to $K = 2$ (`0.6069` / `0.5956`), then drops steeply at $K = 4$ (`0.7025` / `0.6931`) and collapses to `0.51`–`0.29` for $K = 5..8$.
* **Multi-view consistency at $K = 3$:** Clustering on `ancestry_path` (25 dims), `parent_child` (23 dims), and `executable` (16 dims) yields **`ARI = 1.0000`** across all views.
* **Temporal stability at $K = 3$:** `ARI(Days 1–3 vs. Days 4–7) = 1.0000` and `ARI(Days 1–5 vs. All 7 days) = 1.0000`—confirming the 3 groups are time-invariant and have zero dependence on the Nov 6–7 holdout days.
* **Interpretable workload personas (`10 / 10 / 10` hosts, overlapping daily rates with no hidden rate sub-clusters):**
  * **Group 0 — Cron / ETL (`n = 10`, `273–473` execs/day):** `cron→sh`, `cron→sh→python3→gzip`, `cron→sh→awk`, `cron→python3→sort`
  * **Group 1 — App / Media (`n = 10`, `240–371` execs/day):** `python3→sh→node`, `python3→convert`, `python3→python3→convert`
  * **Group 2 — Build / CI (`n = 10`, `283–452` execs/day):** `bash→git`, `bash→make→gcc→as`, `bash→sh→make→gcc`

### Interview Note
Seeing 3 tree topologies in Stage 4 was only a **hypothesis** for $K = 3$—binary topologies alone can miss same-topology frequency sub-clusters ($K > 3$) or over-split nearly identical hosts that differ by one stray command ($K < 3$). Evaluating the continuous `30 × 25` probability distributions proved neither failure occurred.

---

## Stage 9: Independent $K$ Check with Agglomerative Hierarchical Clustering + JSD

### Goal
Independently verify both $K = 3$ and the exact Hellinger K-Means cluster assignments using a second, deterministic algorithm family that does not require specifying $K$ upfront.

### Results & Visual Evidence (`benchmarks/hierarchial_clustering_to_check_k/`)
Executed via [src/plot_hierarchical_check.py](src/plot_hierarchical_check.py) on the `30 × 30` pairwise JSD distance matrix:
* **Unambiguous merge-height cliff at $K = 3$:**
  * **Average linkage:** Largest jump occurs at $K = 3 \to 2$ (`+0.7385` JSD, jumping **6.7×** from `0.1287` at $4 \to 3$ to `0.8671` at $3 \to 2$).
  * **Complete linkage:** Largest jump also occurs at $K = 3 \to 2$ (`+0.6829` JSD, from `0.1962` to `0.8791`).
* **Clean separation margin:** Within-group pairwise JSD is `0.0220–0.1962` (`mean 0.0799`) vs. between-group JSD `0.8592–0.9094` (`mean 0.8784`)—a **4.4× empty margin** between the farthest peers and closest non-peers.
* **Exact cross-algorithm agreement at $K = 3$:**
  * `ARI(Hier Average, Hier Complete) = 1.0000`
  * `ARI(Hier Average, Hellinger K-Means) = 1.0000` *(agreement immediately drops to `0.908`, `0.691`, `0.529` for $K = 4..6$, confirming further splits cut noise)*
* **Saved visual plots & merge table in `benchmarks/hierarchial_clustering_to_check_k/`:**
  * `dendrogram_jsd_average.svg` — full 30-machine dendrogram with cut line at `JSD = 0.50`
  * `merge_heights_jsd.svg` — average vs. complete linkage merge cliff
  * `jsd_distance_heatmap.svg` — reordered `30 × 30` JSD matrix displaying three crisp `10 × 10` diagonal blocks
  * `hierarchical_jsd_merges.csv` — full 29-step merge-distance log

---

## Stage 10: Anomaly-Scoring Model Choice (Chain-Rule Tree Surprisal)

### Goal
Select a statistical anomaly-scoring model for individual `exec` events that incorporates both parent–child relationships and deeper ancestry, adapts cleanly per machine group ($K = 3$) and for the single-group baseline ($K = 1$), respects strict causality, and produces clear, security-analyst-friendly `reason` explanations.

### Options Evaluated
* **Option A (Chosen) — Exact Chain-Rule Tree Surprisal with Recursive Dirichlet Backoff:** Exact joint negative log-likelihood along the process tree branch with 1 smoothing hyperparameter ($\beta = 1.0$). Zero double-counting, minimal depth bias (since deeper normal transitions in `reference` are ~100% deterministic, contributing ~0 bits), natural severity ranking by *where* the ancestry breaks, and direct per-hop `reason` attribution.
* **Option B (Rejected) — Multi-Level Additive Surprisal (`full_path` + `(gp, p, c)` + `(p, c)`):** Simpler, but double-counts correlated levels (`parent -> child` is nested inside `full_path`) and requires arbitrary combining weights.
* **Option C (Deferred unless needed) — Ancestry Surprisal + Causal Sliding-Window Burst Score:** Adds window-size and weighting hyperparameters and risks false alerts from benign ±15% daily volume jitter. Better to validate pure ancestry first and only add a causal rate term if `development` reveals burst anomalies that ancestry misses.
* **Black-box tabular models (Rejected — Isolation Forest / One-Class SVM):** On 25 discrete normal paths per fleet, one-hot + tree-based outlier detectors introduce random-seed variance, poor discrete zero-count calibration, and opaque scores that hinder analyst triage.

### Chosen Model Specification
* **Per-group score (in bits, higher = more anomalous):** For an `exec` event with full ancestry $(e_0, e_1, \dots, e_d)$ ($e_0 = \text{/usr/bin/systemd}$) on a machine in group $g$:
  $$S_g(e_0 \to \dots \to e_d) = \sum_{t=1}^{d} -\log_2 \hat{P}_g\!\left(e_t \mid e_0, \dots, e_{t-1}\right)$$
* **Root-daemon entry ($t = 1$):** Because the 4 non-`systemd` initial daemons (`cron`, `bash`, `python3`, `sshd`) never emit `exec` events themselves, we count the root activation $(e_0) \to e_1$ once per direct root job—ensuring wrong-role root daemons (e.g., `systemd -> bash` on a Cron/ETL host) are penalized right from hop 1.
* **Recursive Dirichlet backoff ($\beta = 1.0$):**
  $$\hat{P}_g(e_t \mid c) = \frac{\text{count}_g(c, e_t) + \beta \cdot \hat{P}_g\!\left(e_t \mid \text{suffix}(c)\right)}{\text{count}_g(c) + \beta}$$
  backing off recursively from full prefix → `(grandparent, parent)` → `parent` → group marginal → uniform prior over `train_vocab + <UNSEEN>`.
* **Explainability (`reason`):** Identifies the highest-surprisal hop $t^*$ along the chain and reports both the unexpected transition and the normal peer children observed under that context in group $g$.
* **Per-group threshold calibration ($\tau_g$):** Fit model parameters strictly on `reference` Days 1–5 (`Nov 1–5`); calibrate an independent threshold $\tau_g$ for each group $g$ from its held-back clean Days 6–7 (`Nov 6–7`) scores (no fixed anomaly percentage assumption). Apply the **exact same fitting and threshold calibration procedure** to the single-group baseline ($K = 1$).

---

## Stage 11: First Training (`Nov 1–5`) & Per-Group Threshold Calibration (`Nov 6–7`)

### Goal
Fit both the **Grouped ($K = 3$)** and **Single-Group Baseline ($K = 1$)** `ChainRuleTreeScorer` models strictly on `reference` Days 1–5 (`50,698` `exec`s), measure their clean out-of-sample score distributions on Days 6–7 (`20,132` `exec`s), and lock in a justified, label-free threshold calibration rule without assuming any fixed percentage of anomalies.

### Clean Holdout (Nov 6–7) Score Distributions & Calibrated Thresholds
Using [src/anomaly_model.py](src/anomaly_model.py) (`beta = 1.0`), calibrated with the identical rule $\tau_g = \max(\text{clean\_holdout\_scores}_g) + 2.0\text{ bits}$ (an event alerts only if it is at least $4\times$ less probable than the rarest normal event observed on clean holdout days):

| Model / Group | Holdout `n` | Min (bits) | Median (bits) | Max (bits) | Calibrated $\tau_g$ (`max + 2.0b`) | Clean Holdout False Alerts |
|---|---:|---:|---:|---:|---:|---:|
| **Grouped — Group 0 (Cron/ETL)** | 7,190 | `0.899` | `1.920` | `4.580` | **`6.580`** | `0` |
| **Grouped — Group 1 (App/Media)** | 6,171 | `1.654` | `2.042` | `4.588` | **`6.588`** | `0` |
| **Grouped — Group 2 (Build/CI)** | 6,771 | `1.904` | `2.006` | `4.568` | **`6.568`** | `0` |
| **Baseline ($K = 1$, all 30 hosts)** | 20,132 | `2.554` | `3.533` | `4.532` | **`6.532`** | `0` |

### Why This Calibration Rule Is Defensible
* **No fixed anomaly-rate assumption:** Thresholds derive strictly from the clean holdout tail plus an explicit probability-ratio safety margin ($2.0\text{ bits} = 4\times$), not a top-$k\%$ cutoff.
* **Per-group calibration, fair baseline:** Every group gets its own $\tau_g$ from its own clean Nov 6–7 distribution, and the single-group baseline ($K = 1$) uses the exact same `fit_and_calibrate_scorer()` function and `+ 2.0 bits` rule.
* **Huge clean-vs-anomalous margin:** Clean normal paths stay tightly within `0.9`–`4.6` bits across all groups, whereas unseen-hop and cross-group probe paths jump to `38`–`84` bits under the grouped model (while cross-group probes stay at `3.3`–`3.6` bits under the single-group baseline, confirming why grouping matters).
* **Final refit hygiene:** After calibrating $\tau_g$ on Nov 1–5 → Nov 6–7, `fit_and_calibrate_scorer()` optionally refits transition counts on all 7 `reference` days while keeping those exact calibrated $\tau_g$ thresholds fixed (per [assignment.md](assignment.md)).

---

## Stage 12: Automated Rule-Compliance Verification (`tests/test_invariants.py`)

### Goal
Verify mathematically that our data loader, clustering, and first trained anomaly model obey every hard rule in [assignment.md](assignment.md) before touching `development.events.jsonl` (completing the deferred `After the first training` check in [todo.md](todo.md)).

### Tests Executed (`python3 -m tests.test_invariants`) — All Passed
* **Forbidden-feature guardrail:** Confirmed all 7 banned identifier columns raise `ValueError` in `assert_no_forbidden_features()`.
* **Identifier-invariance permutation test:** Randomly replaced all `machine_id`, `process_key`, and `event_id` values and shuffled `initial_processes.json` (preserving tree parent→child linkage and `group_id`)—verified **bit-for-bit identical** `anomaly_score`, `is_alert`, and `reason` across all `20,132` holdout events, plus clustering `ARI = 1.0000`.
* **Strict causality prefix test (`No future information`):** Truncated raw holdout events at 10%, 50%, and 90% prefixes and verified **bit-for-bit identical** scores and alerts for all events at or before each cutoff.
* **Frozen-model test:** Confirmed zero mutation to learned transition counts, totals, vocabulary size, or thresholds after scoring `20,132` events.

---

## Stage 13: Exploratory Evaluation & Visualization on `development.events.jsonl`

### Goal
Evaluate both frozen models (`Grouped K = 3` and `Baseline K = 1`, fitted & calibrated strictly on `reference`, zero training on `development`) on `development.events.jsonl` (`20,272` `exec` events) to validate design choices, inspect alert quality, and compare grouped vs. baseline detection.

### Results & Artifacts (`benchmarks/development_set/`, via [src/plot_development_scores.py](src/plot_development_scores.py))
* **Alert counts & overlap:**
  * **Grouped ($K = 3$):** **`183` alerts** (`0.903%`), scores **`25.46`–`86.75` bits** vs. non-alerts **`0.90`–`4.60` bits** (a **20.9-bit empty gap** around the `~6.58`-bit thresholds).
  * **Single-Group Baseline ($K = 1$):** **`57` alerts** (`0.281%`), scores **`30.81`–`30.83` bits** vs. non-alerts `2.54`–`4.54` bits.
  * **Overlap:** `57` both alert, **`126` Grouped-only** (`68.9%` of grouped alerts completely missed by Baseline), `0` Baseline-only.
* **Three distinct anomaly classes uncovered:**
  1. **Globally unseen 1-hop `parent -> child` (`22` alerts, both models):** `systemd -> sshd -> gcc`.
  2. **Globally unseen deeper-ancestry chain (`35` alerts, both models — would be missed by a 1-hop model):** `systemd -> python3 -> sh -> gzip` (every 1-hop edge is normal fleet-wide; only grandparent `python3` exposes it).
  3. **Cross-group workload anomalies (`126` alerts, Grouped ONLY):** Build/Cron/App chains executing on the wrong server role (`28.4`–`86.7` bits in Grouped vs. `2.54`–`3.68` bits in Baseline).
* **Analyst-facing `reason` upgrade ([src/anomaly_model.py](src/anomaly_model.py)):** After inspecting the initial alert CSVs, upgraded `reason` strings (using only frozen `reference` counts, zero change to scores/alerts, re-verified by `tests.test_invariants`) so every alert explicitly classifies **Cross-group anomaly** (naming the normal peer group), **Globally unseen parent->child**, or **Globally unseen deeper ancestry**, and labels $K = 1$ explicitly as `single-group baseline (K=1)`.
* **Saved visual plots & separate alert CSVs in `benchmarks/development_set/`:**
  * 2D PCA scatter plots of `development` `exec` events embedded via reference-fitted 3D group-surprisal vectors (`82.6%` variance explained): `development_exec_pca_2d_k3.svg` (`183` red alerts) and `development_exec_pca_2d_k1.svg` (`57` red alerts).
  * Separate alert-vector CSVs: `development_alert_vectors_k3.csv` (`183` rows) and `development_alert_vectors_k1.csv` (`57` rows).

---

## Stage 14: Checking Whether `development` Alerts Reflect a New Normal Machine Group or Drift

### Goal
Because `development.events.jsonl` occurs *after* `reference` (Nov 8–9), explicitly test the operational hypothesis that repeated alerts might reflect a **new normal machine group**, a host changing roles, or temporal/burst drift rather than true isolated anomalies.

### Quantitative Checks
1. **Per-machine distribution shift (`JSD(reference -> development)`):**
   * Across all 30 machines, `JSD(reference -> development)` stayed in **`0.0658`–`0.1095`**—indistinguishable from normal within-group sampling jitter (`0.08` mean) and far below cross-workload JSD (`0.86`–`0.91`).
   * Every host kept **>98.5%** of its `reference` workload; alerts were only `4`–`10` `exec` events out of `520`–`852` per host (`0.9%`). **Conclusion:** no machine changed roles and no 4th normal group emerged.
2. **Fleet-wide benign-drift triage note (suspected false positive candidate):**
   * Unlike isolated cross-group chains, `systemd -> python3 -> sh -> gzip` appeared across **`24/30` hosts** (`35` events, ~1–2 per host across all 3 groups). While structurally a clear deeper-ancestry violation, its broad fleet-wide distribution makes it the primary candidate to flag as a ***suspected* false positive** (e.g., newly deployed compression task) if labels were available.
3. **Non-ancestry (rate / burst) blind-spot check:**
   * Daily `dev/ref` volume ratios stayed in `0.81`–`1.21` (`median = 1.002`).
   * Max 5-minute root-job bursts (`4`–`6` in both `reference` and `development`) and max 1-hour bursts (`12`–`19` vs. `12`–`22` in `reference`) showed zero rate anomalies.
   * **Design decision:** Lock in pure **Option A** (`ChainRuleTreeScorer`) without adding Option C's sliding-window burst term.

---

## Stage 15: Final Evaluation Scoring (`event_scores.csv` & `baseline_scores.csv`) & Contract Verification

### Goal
Run the frozen end-to-end pipeline ([src/main.py](src/main.py)) on `evaluation.events.jsonl` (`30,354` `exec` events, Nov 10–12) to produce the required submission CSVs and verify every deliverable contract automatically.

### Results (`python3 -m src.main` & `python3 -m tests.test_invariants`)
* **Deliverables verified (all 5 invariant & contract tests pass):**
  * [machine_groups.csv](machine_groups.csv): `30` unique machines (`10 / 10 / 10`), exact columns `machine_id,group_id`.
  * [event_scores.csv](event_scores.csv) & [baseline_scores.csv](baseline_scores.csv): exact `30,354` unique evaluation `exec` `event_id`s, finite scores, lowercase `true`/`false`, non-empty analyst-grade `reason`s, plus **strict causality prefix checks passed directly on `evaluation.events.jsonl`** (at 25% and 75%).
* **Evaluation alert comparison (`30,354` `exec`s):**
  * **Grouped ($K = 3$):** **`293` alerts** (`0.965%`), `25.46`–`86.75` bits vs. non-alerts `0.90`–`4.60` bits.
  * **Single-Group Baseline ($K = 1$):** **`77` alerts** (`0.254%`), `30.81`–`30.83` bits vs. non-alerts `2.54`–`4.54` bits.
  * **Overlap:** `77` both alert, **`216` Grouped-only** (`73.7%` of grouped alerts — **3.8×** more alerts surfaced by grouping), `0` Baseline-only.
  * **Class breakdown:** `216` cross-group anomalies (Grouped-only), `48` globally unseen deeper-ancestry (`systemd -> python3 -> sh -> gzip`, `28/30` hosts — prime *suspected* false positive candidate if benign fleet rollout), and `29` globally unseen 1-hop `parent -> child` (`systemd -> sshd -> gcc`, `18/30` hosts).
* **Evaluation drift / new-normal-group & burst check:**
  * Per-machine `JSD(reference -> evaluation)` stayed in **`0.0691`–`0.1139`** (`median = 0.0901`), with only `6`–`17` alerts per host (`≤ 1.61%` of each host's `exec`s)—confirming no host switched roles and no 4th normal group appeared in `evaluation`.
  * Daily `eval/ref` volume ratio `0.796`–`1.233` (`median = 1.009`), 5-min max bursts `4–6` (ref `4–6`), 1-hr max bursts `12–20` (ref `12–22`)—zero rate/burst anomalies missed.











