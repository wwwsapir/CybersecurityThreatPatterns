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




