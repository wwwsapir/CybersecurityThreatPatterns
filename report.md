# Process Behaviour Anomaly Detection — Report

## Executive Summary

We grouped the 30 Linux hosts into **3 stable workloads (`10 / 10 / 10`)**—**Group 0 (Cron/ETL)**, **Group 1 (App/Media)**, and **Group 2 (Build/CI)**—using continuous ordered process-ancestry distributions, production-scalable **Hellinger K-Means** (`k-means++`, `50` restarts), and an independent deterministic cross-check via **Agglomerative Hierarchical Clustering + Jensen–Shannon Distance (JSD)** (`ARI = 1.0000`). Using a strictly causal **Chain-Rule Tree Surprisal** scorer with recursive Dirichlet backoff ($\beta = 1.0$), fitted on `reference` Days 1–5, calibrated per group on clean Days 6–7, and refitted on all 7 `reference` days with those thresholds locked, the **Grouped ($K = 3$) model flags `293` alerts (`0.965%`)** on `evaluation.events.jsonl` (`30,354` `exec`s) versus **`77` alerts (`0.254%`)** for the **Single-Group Baseline ($K = 1$)** (`0` alerts on the clean Nov 6–7 holdout for both), retaining `100%` of baseline alerts while surfacing **`216` additional out-of-role alerts (`3.8×` total)**.

---

## 1. Chronological Actions, Stages & Decision Explanations

### Action 1: Audit dataset schema, data types, and integrity (`resources/dataset/`)

**Stages in order:**
1. Inspected all 5 files (`manifest.json`, `initial_processes.json`, `reference.events.jsonl`, `development.events.jsonl`, `evaluation.events.jsonl`) across all `364,368` event records and `150` initial process records (`5` identical roots per host: `systemd`, `python3`, `bash`, `cron`, `sshd`).
2. Verified data integrity and lifecycle invariants: `0` nulls, `0` timestamp sort violations, `0` orphan or dead-parent references, strict 1:1:1 `fork` → `exec` → `exit` lifecycles, `0` non-initial processes crossing file boundaries, and a closed vocabulary of the exact same `16` `exec` binaries across all 3 event splits.
3. Audited every column's distribution (`uid`, `argv`, `process_start_us`, `boot_id`, `host_pid`, `host_ppid`) and documented synthetic-vs-Linux contradictions.

**Decision Explanation:**
We audited 100% of records before writing any pipeline code (Stage 1) so feature choices would be driven by measured evidence rather than assumptions from real Linux. Confirming the closed `16`-binary vocabulary in Stage 2 showed that simple unseen-binary detection cannot catch any anomalies in `development` or `evaluation`; anomalies must instead come from process ancestry, peer-group context, or timing. Stage 3 proved empirically that `uid` is constant `1000` on `100%` of events, `argv` is always `[]` on `fork` and `[basename(executable), "/srv/jobs/<12-hex>"]` on `100%` of `exec`/`exit` (with `121,456` globally unique uniform random hex tokens), `process_start_us` equals `exec.timestamp_us - 1,000 µs` identically, and `boot_id` is 1:1 with `machine_id`. Checking all records also exposed synthetic artifacts that contradict real Linux (`host_pid` jumping non-monotonically `29,147` times, instant root→`1000` `uid` drop on `fork`, `argv` resetting to `[]` on `fork`, constant `1.000 ms` `fork→exec` delay), preventing us from engineering features around synthetic quirks.

---

### Action 2: Prune non-informative columns at load time and enforce identifier guardrails (`src/utils.py`, `src/main.py`)

**Stages in order:**
1. Defined centralized column governance in `src/utils.py`: `DROPPED_ON_LOAD_COLS` (`6` columns: `boot_id`, `host_pid`, `host_ppid`, `uid`, `argv`, `process_start_us`), `PLUMBING_ONLY_ID_COLS` (`4` kept IDs: `event_id`, `machine_id`, `process_key`, `parent_process_key`), `FORBIDDEN_FEATURE_COLS` (all `7` banned identifiers), `ALLOWED_RAW_BEHAVIORAL_COLS` (`event_type`, `executable`, `timestamp_us`), and runtime assertion `assert_no_forbidden_features()`.
2. Implemented line-by-line streaming `json.loads` loaders (`load_events_df`, `load_initial_processes_df`) that extract only the `7` whitelisted event columns (`event_id` set as unique index, `timestamp_us` forced to `int64`) and `4` initial-process columns.
3. Locked `load_training_data()` strictly to `initial_processes.json` and `reference.events.jsonl`.

**Decision Explanation:**
We dropped the `6` banned, constant, or redundant columns at load time (Stage 1) rather than loading all `13` columns and filtering later so banned IDs and unique random `argv` tokens never enter DataFrames or waste memory on `364k` Python `list` objects. We rejected renaming forbidden columns with a `no_training_` prefix because a naming convention is only cosmetic (a model can still train on prefixed columns) and requires renaming back and forth against output CSV schemas; explicit whitelisting plus a runtime assertion (`assert_no_forbidden_features`) and keeping identifiers physically outside model `fit()`/`score()` signatures is much safer. We used streaming `json.loads` in Stage 2 instead of `pd.read_json(..., lines=True)` because `pd.read_json` has no `usecols` parameter and silently auto-converts `timestamp_us` to `datetime64[ns]` while leaving `process_start_us` as `int64`. Locking `load_training_data()` in Stage 3 prevents accidental training leakage from `development` or `evaluation`.

---

### Action 3: Reconstruct causal process trees and persist per-machine reference trees (`src/process_tree.py`, `machine_trees.json`)

**Stages in order:**
1. Seeded live process state keyed defensively by `(machine_id, process_key)` from `initial_processes.json` (`150` initial processes).
2. Replayed `fork`, `exec`, and `exit` strictly chronologically in `enrich_exec_events()` to attach `parent_executable`, `grandparent_executable`, ordered `ancestry_path` (depths `1–4`), `depth`, and `parent_is_initial` to every `exec` event (`70,830` rows in `reference`).
3. Preserved full executable paths (e.g. `/usr/bin/sh`) rather than stripping to basenames.
4. Aggregated all 30 machines' `reference` trees under `/usr/bin/systemd` and exported them to `machine_trees.json` (`build_machine_trees`, `save_machine_trees`).

**Decision Explanation:**
Raw event rows contain only `process_key`, `parent_process_key`, and the current `executable`, so we had to reconstruct live process trees before analyzing parent–child or deeper ancestry. Updating a process's executable strictly on `exec` before any child reads it (Stage 2) guarantees zero future-information leakage, while `exit` only retires a process from live state and is never used retroactively to score its own `exec`. Keying live state by `(machine_id, process_key)` (Stage 1) guards against any cross-machine key collision. We kept full paths in Stage 3 instead of basenames because in real security telemetry directory location is critical (`/tmp/sh` vs. `/usr/bin/sh`). Exporting `machine_trees.json` (Stage 4) revealed `25` distinct fleet paths and exactly `3` distinct tree topologies (`10 / 10 / 10`), which we treated strictly as a hypothesis to test quantitatively via continuous clustering rather than assuming $K = 3$ from topology alone.

---

### Action 4: Audit timestamp/latency signals and create the chronological `reference` holdout split

**Stages in order:**
1. Tested all 30 machines individually on `34,182` independent root jobs in `reference` for hour-of-day and minute-of-hour uniformity (including `cron` schedules).
2. Measured `fork → exec` latency across all `121,456` processes and non-initial `parent fork → child fork` latency across both `reference` (`n = 36,648`) and `development` (`n = 10,500`).
3. Excluded wall-clock and spawn-latency features from modeling while keeping `timestamp_us` for causal ordering, chronological splitting, and drift/burst checks.
4. Split `reference.events.jsonl` chronologically at `2026-11-06 00:00:00 UTC` into a Fit window (Days 1–5, `50,698` `exec`s, `71.6%`) and a Clean Holdout window (Days 6–7, `20,132` `exec`s, `28.4%`), verifying `0` processes span the midnight boundary.

**Decision Explanation:**
In Stage 1 we tested independent root jobs per machine rather than all `exec` rows so correlated multi-step children would not artificially inflate $\chi^2$ statistics; `0/30` hosts had silent hours, days, or minutes (hour $\chi^2/\text{df}$ median `0.99`, minute `0.96`, even for `cron`). In Stage 2, `fork → exec` was literally constant (`1.000 ms`, zero variance) and non-initial parent→child spawn latency stayed tightly in `91–109 ms` in both `reference` and `development` with zero outliers (and attaching a child's spawn delay to a parent would also violate strict causality). Consequently, Stage 3 excluded clock and latency features so pure synthetic noise would not trigger false alerts. We chose a chronological split in Stage 4 instead of a random row split because random splitting breaks parent–child process chains and leaks future context; holding back clean Days 6–7 provides the only guaranteed-normal out-of-sample data for threshold calibration, since `development` and `evaluation` are unlabeled mixtures.

---

### Action 5: Vectorize machines and select the production clustering method (`src/clustering.py`, `src/build_machine_vectors.py`)

**Stages in order:**
1. Aggregated all 7 `reference` days into a `30 × 25` continuous probability matrix (`build_machine_distribution_matrix`), where each row is a machine's proportion over all `25` ordered `ancestry_path`s ($\sum_j p_{m,j} = 1$) and `machine_id` stays strictly an index label outside the feature matrix.
2. Applied the element-wise Hellinger transform $\mathbf{x}_m = \sqrt{\mathbf{p}_m}$ (`to_hellinger_vectors`, unit L2 norm `1.000000` per row) and exported `benchmarks/paths_hellinger_dist_clustering_references.csv`.
3. Implemented pure-`numpy` multi-restart **Hellinger K-Means** (`k-means++`, `n_init = 50`, `seed = 42`) as the production clusterer and deterministic **Agglomerative Hierarchical Clustering on pairwise JSD** as an independent $K$-validation check.

**Decision Explanation:**
We chose continuous ordered `ancestry_path` probabilities (Stage 1) over binary `0/1` presence because binary features are fragile to a single stray command flipping `0 → 1` and blind to frequency ratios (e.g. `systemd → python3 → sh` runs at `18.5%` on App/Media vs. `1.9%` on Cron/ETL). We rejected unordered `executable` unigrams because they lose parent–child direction (e.g. `python3 → sh` vs. `cron → sh → python3`). Applying $\sqrt{\mathbf{p}_m}$ in Stage 2 turns Euclidean distance into $\sqrt{2} \times \text{Hellinger distance}$—a bounded, zero-safe distribution metric tightly equivalent to JSD that prevents one large path from dominating squared error. In Stage 3 we chose Hellinger K-Means for production instead of Hierarchical + JSD because K-Means scales linearly ($O(N \cdot K \cdot D)$) to thousands of hosts and produces explicit centroids (`fit()` / `predict()`) for onboarding newly provisioned machines, whereas Hierarchical + JSD requires an $O(N^2)$ pairwise matrix and has no native centroid assignment. We also rejected DBSCAN (can leave hosts unassigned as `-1` noise; fragile density at $N = 30$), full GMM (covariance overfitting when $N = 30 \approx D = 25$), and plain Multinomial EM (count-scale BIC over-splitting). Running `50` `k-means++` restarts mitigates K-Means local minima, while at $N = 30$ Hierarchical + JSD runs in <1 ms and independently validates $K$ without needing $K$ upfront.

---

### Action 6: Sweep $K = 2..8$, choose $K = 3$, cross-check with Hierarchical + JSD, and export `machine_groups.csv` (`src/audit_clustering.py`, `src/plot_clustering_benchmarks.py`, `src/plot_hierarchical_check.py`)

**Stages in order:**
1. Ran 50-restart Hellinger K-Means for every $K \in \{2..8\}$, saving `benchmarks/kmeans_result_per_k.csv`, individual per-metric SVG charts (`benchmarks/k_graphs_per_metric/`), the combined 3×3 overview (`benchmarks/kmeans_result_per_k_overview.svg`), and the 2D PCA cluster plot with centroids (`benchmarks/kmeans_k3_clusters_2d_pca.svg`).
2. Checked multi-view agreement (`ancestry_path` vs. `parent_child` vs. `executable`) and temporal stability (`Days 1–3` vs. `Days 4–7`, and `Days 1–5` vs. all `7` days) at $K = 3$.
3. Ran deterministic Agglomerative Hierarchical Clustering (average and complete linkage) on the `30 × 30` pairwise JSD matrix, exporting the dendrogram, merge-height cliff chart, JSD heatmap, and merge log to `benchmarks/hierarchial_clustering_to_check_k/`.
4. Locked in $K = 3$ and exported `machine_groups.csv` (`30` rows: `10` Group 0 Cron/ETL, `10` Group 1 App/Media, `10` Group 2 Build/CI).

**Decision Explanation:**
Even though Action 3 showed `3` tree topologies, topologies alone could hide same-topology frequency sub-clusters ($K > 3$) or over-split near-identical hosts ($K < 3$). Sweeping $K = 2..8$ on continuous probabilities (Stage 1) settled $K = 3$ decisively: inertia drops **98.1%** from $K = 2$ (`7.4708`) to $K = 3$ (`0.1396`) and flattens at $K = 4$ (`0.1172`), silhouette peaks sharply at $K = 3$ (`0.9226` Hellinger / `0.9080` JSD vs. `0.7025` at $K = 4$), and 2D PCA captures `99.1%` of total variance. Stage 2 proved that $K = 3$ assignments are invariant across feature views and day splits (`ARI = 1.0000`, confirming zero dependence on the Nov 6–7 holdout days), while overlapping daily volumes (`240–473` execs/day) ruled out hidden rate sub-clusters. Stage 3 independently verified $K = 3$ with a deterministic algorithm that requires no $K$ upfront: both average and complete linkage hit their largest merge-height cliff at `3 → 2` (**6.7× jump** from `0.1287` to `0.8671` avg JSD, with a **4.4× empty margin** between within-group `0.022–0.196` and between-group `0.859–0.909`) and matched Hellinger K-Means with **`ARI = 1.0000`** (while agreement drops to `0.908`–`0.529` for $K = 4..6$). We wrote pure-Python vector SVG plotting instead of installing `matplotlib` globally to keep the environment dependency-free (`numpy` + `pandas` only).

---

### Action 7: Choose, train (Days 1–5), calibrate (Days 6–7), and refit (Days 1–7) the anomaly scorer (`src/anomaly_model.py`)

**Stages in order:**
1. Quantified deeper-ancestry information gain on `reference` (`H(child) = 3.6138` bits → given `parent`: `1.7425` bits → given `grandparent`: `0.7711` bits, a `-0.9714`-bit gain) and designed **Chain-Rule Tree Surprisal** with recursive Dirichlet backoff ($\beta = 1.0$) and initial-daemon root entry counting (`parent_is_initial`):
   $$S_g(e_0, \dots, e_d) = \sum_{t=1}^{d} -\log_2 \hat{P}_g(e_t \mid e_0, \dots, e_{t-1}), \qquad \hat{P}_g(e_t \mid c) = \frac{\text{count}_g(c, e_t) + \beta \cdot \hat{P}_g(e_t \mid \text{suffix}(c))}{\text{count}_g(c) + \beta}$$
2. Fitted both the Grouped ($K = 3$) and Single-Group Baseline ($K = 1$) scorers strictly on `reference` Days 1–5 (`50,698` `exec`s).
3. Calibrated independent per-group thresholds on clean held-back Days 6–7 (`20,132` `exec`s) using the identical label-free rule $\tau_g = \max(\text{holdout}_g) + 2.0\text{ bits}$ ($\tau_0 = 6.580$, $\tau_1 = 6.588$, $\tau_2 = 6.568$; baseline $\tau_0 = 6.532$ bits; `0` clean holdout alerts for both).
4. Refitted transition counts on all `7` `reference` days (Nov 1–7, `70,830` `exec`s) while keeping the exact calibrated thresholds from Stage 3 locked (`refit_all_reference = True`).

**Decision Explanation:**
Stage 1's `-0.97`-bit conditional entropy drop from `parent` to `grandparent` proved that 1-hop parent→child models miss substantial ancestry structure. We chose exact Chain-Rule Tree Surprisal over multi-level additive surprisal (which double-counts nested transitions and requires arbitrary combining weights) and over black-box Isolation Forest / One-Class SVM (which add random-seed variance, calibrate poorly on discrete zero counts, and yield opaque scores). Our model has a single smoothing hyperparameter ($\beta = 1.0$), $O(d)$ streaming latency, exact hop-level explanations, and no unfair depth bias because deeper normal hops in `reference` are nearly 100% deterministic (~`0` bits). Counting root-daemon entry ($t = 1$) once per root job via `parent_is_initial` penalizes wrong-role initial daemons immediately at hop 1 without double-counting `systemd → sh`. We deferred adding a sliding-window burst term (Option C) until testing `development` so we would not risk false alerts on benign volume jitter. In Stages 2–3 we calibrated per group on clean Nov 6–7 rather than in-sample or via a fixed top-$k\%$ anomaly assumption: adding `+2.0 bits` requires an alert to be at least $4\times$ ($2^2$) less probable than the rarest clean holdout event, prevents higher-entropy roles from dominating alerts, and applies the exact same function (`fit_and_calibrate_scorer`) to both $K = 3$ and $K = 1$. Finally, Stage 4 refitted counts on all 7 `reference` days with the Stage 3 thresholds locked (per `assignment.md`) so the frozen scorer uses all available normal reference data without relaxing threshold calibration.

---

### Action 8: Run automated assignment-rule invariant tests (`tests/test_invariants.py`)

**Stages in order:**
1. Verified that all `7` banned identifier columns raise `ValueError` in `assert_no_forbidden_features()`.
2. Ran an identifier-invariance permutation test randomly replacing all `machine_id`, `process_key`, and `event_id` values and shuffling `initial_processes.json` (while preserving parent→child linkage and `group_id`) across all `20,132` holdout events and clustering.
3. Ran strict causality prefix tests truncating the holdout stream at `10%`, `50%`, and `90%` and checking all outputs at or before each cutoff.
4. Verified frozen-model immutability by deep-copying learned counts, totals, vocabulary size, and thresholds before and after scoring `20,132` events.

**Decision Explanation:**
We ran these executable checks immediately after first training and before touching `development` or `evaluation` so compliance with `assignment.md`'s hard rules was proved by runtime behavior rather than manual inspection alone. Stage 2 verified bit-for-bit identical `anomaly_score`, `is_alert`, and `reason` strings across all `20,132` holdout events plus clustering `ARI = 1.0000`, proving zero identifier leakage. Stage 3 verified bit-for-bit identical outputs at every prefix cutoff, proving zero future-information leakage. Stage 4 confirmed zero parameter mutations during scoring while allowing live process-tree updates as required.

---

### Action 9: Validate design choices, test drift/burst hypotheses, and upgrade `reason` explanations on `development.events.jsonl` (`src/plot_development_scores.py`, `benchmarks/development_set/`)

**Stages in order:**
1. Scored `development.events.jsonl` (`20,272` `exec`s, Nov 8–9) with both frozen 7-day models (`K = 3` and `K = 1`) strictly for exploration (zero training on `development`).
2. Compared alert counts, overlap, and score separation (`183` Grouped vs. `57` Baseline; `126` Grouped-only, `0` Baseline-only; `20.9`-bit empty gap between max normal `4.60b` and min alert `25.46b`), saving separate alert CSVs (`development_alert_vectors_k3.csv`, `k1.csv`) and 2D PCA scatter plots on 3D group-surprisal vectors (`82.6%` variance).
3. Tested whether future alerts indicated a 4th normal machine group, host role switching, or rate/burst anomalies (`JSD(ref, dev) = 0.066–0.110`, daily `dev/ref` volume ratio `0.81–1.21`, 5-min bursts `4–6`).
4. Upgraded `reason` formatting in `src/anomaly_model.py` using only frozen `reference` counts so every alert explicitly distinguishes **Cross-group anomaly** (naming the normal peer role), **Globally unseen parent->child**, **Globally unseen deeper ancestry**, and `single-group baseline (K=1)`, then re-ran `tests.test_invariants` and regenerated the `development` alert CSVs.

**Decision Explanation:**
Because `development` occurs after `reference` and is unlabeled, Stage 3 explicitly tested whether repeated alerts might be a newly emerging normal machine group or missed burst attacks rather than isolated structural anomalies. Every host stayed overwhelmingly within its reference role (`JSD(ref, dev) = 0.066–0.110` vs. `0.86–0.91` between roles; >`98.5%` normal activity) and volume/burst counts matched `reference`, ruling out a 4th normal group and justifying locking pure Option A instead of adding Option C's burst term. In Stage 4, auditing the initial Stage 2 alert CSVs showed that raw hop messages lacked peer-role and fleet-wide context; upgrading `reason` strictly from frozen `reference` counts improved analyst triage with zero change to any `anomaly_score` or `is_alert`, and re-running `tests.test_invariants` confirmed bit-for-bit invariance including `reason` text.

---

### Action 10: Produce final `evaluation` scores, verify contracts & drift, and analyze findings (`src/main.py`, `event_scores.csv`, `baseline_scores.csv`)

**Stages in order:**
1. Executed the frozen end-to-end pipeline (`python3 -m src.main`) on `evaluation.events.jsonl` (`30,354` `exec`s, Nov 10–12) to generate `machine_trees.json`, `machine_groups.csv`, `event_scores.csv`, and `baseline_scores.csv`.
2. Ran `python3 -m tests.test_invariants` (all `5/5` tests passed), validating exact row counts (`30` / `30,354` / `30,354`), unique `event_id` set equality, finite scores, strictly lowercase `true`/`false`, non-empty `reason`s, and strict causality prefix checks directly on `evaluation.events.jsonl` at `25%` and `75%`.
3. Repeated the role-drift and burst stability check on `evaluation`: `JSD(ref, eval) = 0.069–0.114`, `6–17` alerts per host (`≤ 1.61%`), daily `eval/ref` volume ratio `0.80–1.23`, and 5-min bursts `4–6` (identical to `reference`).
4. Compiled the label-free Grouped vs. Baseline comparison (`293` vs. `77` alerts; `216` Grouped-only, `0` Baseline-only), concrete score-shift examples, top 3 findings, suspected false positives, and limitations.

**Decision Explanation:**
We tested deliverable contracts and causality directly on `evaluation` (Stage 2) rather than relying solely on holdout tests so any output-schema or runtime bug would fail loudly. Repeating the drift/burst check on `evaluation` (Stage 3) confirmed that no host switched roles and no 4th normal workload appeared during Nov 10–12. In Stage 4 we evaluated Grouped vs. Baseline strictly on label-free evidence and explicitly refrained from claiming ground-truth true/false positive rates on `evaluation` (or `development`): because both splits are unlabeled, cross-group alerts are presented as strong out-of-role anomaly candidates and the fleet-wide `systemd → python3 → sh → gzip` pattern is explicitly labeled a ***suspected* false positive** requiring owner verification.

---

## 2. Quantitative Evidence & Baseline Comparison

### A. Per-$K$ Clustering Summary (`benchmarks/kmeans_result_per_k.csv`)

| $K$ | K-Means Min Inertia | K-Means Sil (Hellinger) | K-Means Sil (JSD) | Hier Avg Sil (JSD) | Merge JSD ($K \to K-1$) | ARI (KM vs. Hier) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | `7.4708` | `0.6069` | `0.5956` | `0.5956` | `0.8841` | `1.0000` |
| **3** | **`0.1396`** | **`0.9226`** | **`0.9080`** | **`0.9080`** | **`0.8671`** | **`1.0000`** |
| 4 | `0.1172` | `0.7025` | `0.6931` | `0.7168` | `0.1287` | `0.9080` |
| 5 | `0.0979` | `0.5107` | `0.5055` | `0.5128` | `0.1140` | `0.6910` |
| 6 | `0.0805` | `0.3234` | `0.3231` | `0.4828` | `0.1011` | `0.5291` |

**What distinguishes the 3 groups (`machine_groups.csv`):**
* **Group 0 — Cron / ETL (`10` hosts, `273–473` execs/day):** `cron→sh` (`23.5%`), `cron→sh→python3→gzip` (`12.0%`), `cron→sh→awk` (`11.6%`), `cron→python3→sort` (`10.9%`).
* **Group 1 — App / Media (`10` hosts, `240–371` execs/day):** `python3→sh` (`18.5%`), `python3→sh→node` (`16.0%`), `python3→convert` (`14.8%`), `python3→python3→convert` (`13.7%`).
* **Group 2 — Build / CI (`10` hosts, `283–452` execs/day):** `bash→git` (`11.8%`), `bash→make→gcc→as` (`11.6%`), `bash→sh→make→gcc` (`11.3%`).
* **Shared fleet background (all `30` hosts, `8` paths):** `sh→{find, gzip}`, `sshd→bash→{id, ps}`, `python3→sh→curl`.

### B. Label-Free Comparison: Grouped ($K = 3$) vs. Single-Group Baseline ($K = 1$)

| Evidence Metric | Grouped ($K = 3$) | Single-Group Baseline ($K = 1$) |
|---|---:|---:|
| Clean holdout alerts (Nov 6–7, `20,132` execs; calibrated via `max + 2.0b`) | **`0`** (`0.000%`) | **`0`** (`0.000%`) |
| `development` alerts (Nov 8–9, `20,272` execs, unlabeled) | **`183`** (`0.903%`) | **`57`** (`0.281%`) |
| `evaluation` alerts (Nov 10–12, `30,354` execs, unlabeled) | **`293`** (`0.965%`) | **`77`** (`0.254%`) |
| Overlap (Both models alert) | `57` (dev) / `77` (eval) | `57` (dev) / `77` (eval) |
| Grouped ONLY (missed by Baseline) | **`126` (dev) / `216` (eval)** | `0` |
| Baseline ONLY | `0` | `0` |

### C. Concrete `evaluation` Examples Changed by Grouping

| `event_id` | Host & Group | Ancestry Path | Grouped ($K = 3$) | Baseline ($K = 1$) | Explanation |
|---|---|---|---:|---:|---|
| `520211e6...` | `c0ebd22f..` (G0 Cron/ETL) | `systemd→bash→make→gcc→as` | **`86.75b` (ALERT)** | `3.62b` (normal) | Normal Build/CI chain (G2); unseen on Cron peers |
| `ddaf3819...` | `a316c3bc..` (G1 App/Media) | `systemd→bash→make→gcc→as` | **`86.71b` (ALERT)** | `3.62b` (normal) | Compilation chain on App/Media host; masked in baseline |
| `aac50a41...` | `1a986b89..` (G2 Build/CI) | `systemd→cron→sh→python3→gzip` | **`68.95b` (ALERT)** | `3.51b` (normal) | Normal Cron/ETL pipeline (G0); unseen on Build peers |
| `db3c5c79...` | `c0ebd22f..` (G0 Cron/ETL) | `systemd→python3→sh→node` | **`54.53b` (ALERT)** | `3.28b` (normal) | Under `python3→sh`, Cron peers run `curl`, never `node` |

---

## 3. Top Evaluation Findings, Suspected False Positives & Limitations

### Top Findings (`293` Evaluation Alerts)
1. **Cross-group out-of-role activity (`216` alerts, `73.7%` — Grouped ONLY):** Build/CI compiler chains on Cron/App hosts (`47.9–86.7b`), Cron/ETL pipelines on Build/App hosts (`34.3–69.0b`), and App/Media `node`/`convert` chains on Cron/Build hosts (`28.4–60.5b`). None occurred even once on peer machines in `reference`, and they appear sporadically (median a few events per host, mixed across both foreign roles) rather than as a single persistent new job.
2. **Globally unseen 1-hop `parent → child` (`29` alerts across `18/30` hosts — Both models):** `systemd → sshd → gcc` (e.g. `event_id=aff5f135...` on `ec9e0545..`, G1, `43.09b` Grouped / `30.83b` Baseline). Peers across all 3 groups only spawn `bash` directly under `sshd`.
3. **Globally unseen deeper ancestry (`48` alerts across `28/30` hosts — Both models):** `systemd → python3 → sh → gzip` (e.g. `event_id=66d43a45...` on `7d2de933..`, G1, `28.80b` Grouped / `30.81b` Baseline). Every 1-hop edge (`systemd→python3`, `python3→sh`, `sh→gzip`) is normal fleet-wide; only conditioning on `grandparent = python3` exposes that `python3→sh` peers run `curl` (and `node` in G1), never `gzip`.

### Suspected False Positives & Limitations
* **Suspected false positive — Fleet-wide `systemd → python3 → sh → gzip` (`48` eval alerts across `28/30` hosts):** Although unseen in `reference`, this exact single chain appears uniformly across nearly every host in all 3 groups (`10/10` G0, `8/10` G1, `10/10` G2, ~`1–2×` per host) using a routine compression binary. Because `evaluation` is unlabeled, it cannot be confirmed—it is flagged as a ***suspected* false positive** consistent with a newly rolled-out fleet compression job (while still warranting triage since archiving can also precede exfiltration).
* **Multi-step alert amplification:** Event-level scoring fires multiple alerts (e.g., `make`, `gcc`, `as`) for one multi-step chain; production SOC triage should correlate alerts by root process subtree.
* **Synthetic vs. real Linux scope:** Excluding `uid`, `argv`, wall-clock schedules, and spawn latencies was empirically justified on this synthetic telemetry, whereas real Linux hosts require command-line flags, `setuid` transitions, temporal schedules, and burst detection.
* **Frozen model under concept drift:** Keeping groups and counts frozen (per assignment rules) means legitimate post-reference deployments will alert until an operator-approved baseline refresh, and new machine roles require an out-of-distribution centroid distance check during onboarding.

---

## 4. How to Reproduce

**Requirements:** Python 3.12+ with `numpy` and `pandas` only (no `scikit-learn`, `scipy`, or `matplotlib` required).

```bash
# 1. Unzip the dataset (if resources/dataset/ is not already present)
unzip -o resources/decompress_first.zip -d resources/

# 2. Reproduce machine_trees.json, machine_groups.csv, event_scores.csv, baseline_scores.csv
python3 -m src.main

# 3. Run all 5 automated invariant & deliverable contract tests
python3 -m tests.test_invariants

# 4. (Optional) Reproduce all benchmark CSVs and SVG plots
python3 -m src.build_machine_vectors
python3 -m src.audit_clustering
python3 -m src.plot_clustering_benchmarks
python3 -m src.plot_hierarchical_check
python3 -m src.plot_development_scores
```
