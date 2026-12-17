# Process Behaviour Anomaly Detection — Report

## Executive Summary

Using causal process-tree reconstruction, production-ready **Hellinger K-Means** clustering (independently confirmed via deterministic **Hierarchical Clustering + JSD**, `ARI = 1.0000`), and a strictly causal **Chain-Rule Tree Surprisal** scorer with recursive Dirichlet backoff ($\beta = 1.0$), we group the 30 machines into **3 stable workloads (`10 / 10 / 10`)**—**Cron/ETL**, **App/Media**, and **Build/CI**—and score every `evaluation` `exec` event against its peer group. On `evaluation.events.jsonl` (`30,354` `exec` events), the **Grouped ($K = 3$) model flags `293` alerts (`0.965%`)** versus **`77` alerts (`0.254%`)** for the **Single-Group Baseline ($K = 1$)** (`0` clean holdout false alerts for both), preserving `100%` of baseline detections while uncovering **`216` additional cross-group anomalies** (`3.8×` total detections).

---

## 1. Chronological Actions, Decisions & Engineering Rationale

* **Action 1 — Dataset Schema, Data-Type & Integrity Audit (`resources/dataset/`):**
  * Audited 100% of records across all 5 files (`manifest.json`, `initial_processes.json`, `reference`, `development`, `evaluation`): verified 0 nulls, exact event/exec counts, strict timestamp order, exact 1:1:1 `fork`/`exec`/`exit` lifecycles, 0 processes crossing file boundaries, and a closed vocabulary of the same 16 `exec` binaries across all 3 splits.
  * Identified non-informative fields and synthetic-vs-Linux artifacts: `uid` is constant `1000` on `100%` of events (`364,368 / 364,368`), `argv` is `[]` on `fork` and `[basename(executable), "/srv/jobs/<12-hex>"]` on `100%` of `exec`/`exit` (all `121,456` hex tokens globally unique and uniformly distributed), `process_start_us` is redundant with `timestamp_us` (`exec - fork == 1,000 µs` identically), and `host_pid` is non-monotonic in time.
  * **Decision & reason for next action:** Prune all 6 banned/zero-signal/redundant columns at load time and put code-level leakage guardrails in place before any feature engineering so identifiers can never enter a model.

* **Action 2 — Column Pruning, Whitelisted Loaders & Identifier Guardrails (`src/utils.py`, `src/main.py`):**
  * Dropped 6 columns at load time (`boot_id`, `host_pid`, `host_ppid`, `uid`, `argv`, `process_start_us`), leaving 4 plumbing-only identifier columns (`event_id`, `machine_id`, `process_key`, `parent_process_key`) and 3 behavioral/state columns (`event_type`, `executable`, `timestamp_us`).
  * Implemented line-by-line `json.loads` whitelisted loaders instead of `pd.read_json(..., lines=True)`, which lacks `usecols`, allocates 364k Python `list` objects for `argv`, and silently auto-converts `timestamp_us` to `datetime64[ns]` while leaving `process_start_us` as `int64`.
  * Enforced `FORBIDDEN_FEATURE_COLS` and structural whitelisting rather than brittle column-name prefixes (e.g., `no_training_`), and restricted `load_training_data()` strictly to `initial_processes.json` and `reference.events.jsonl`.
  * **Decision & reason for next action:** Raw events do not contain parent or deeper ancestry columns, so deterministic causal process-tree reconstruction is required before behavioral analysis or clustering.

* **Action 3 — Causal Process-Tree Reconstruction & Reference Machine Trees (`src/process_tree.py`, `machine_trees.json`):**
  * Replayed `initial_processes.json` and `reference.events.jsonl` in strict causal order keyed by `(machine_id, process_key)`, keeping **full executable paths** (e.g., `/usr/bin/sh` rather than basenames, preserving security-critical directory context like `/tmp/sh` vs. `/usr/bin/sh`) and attaching `parent_executable`, `grandparent_executable`, ordered `ancestry_path` (depths 1–4), and `parent_is_initial`.
  * Saved aggregated `/usr/bin/systemd`-rooted behavioral trees for all 30 hosts to `machine_trees.json`, uncovering 25 distinct fleet paths and exactly **3 tree topologies (`10 / 10 / 10`)**.
  * **Decision & reason for next action:** Before choosing clustering and anomaly features, audit `timestamp_us` to test whether wall-clock schedules or spawn latencies carry behavioral signal or should be used strictly for causal ordering and validation splitting.

* **Action 4 — Timestamp Signal Audit & Clean Chronological Holdout Split:**
  * Tested all 30 hosts individually on `34,182` independent root jobs: confirmed flat 24/7 uniform activity across every host (hour $\chi^2/\text{df}$ median `0.99`, minute median `0.96`, even for `cron`), uniform `91–109 ms` non-initial parent-to-child spawn latency across both `reference` and `development`, and constant `1,000 µs` `fork`-to-`exec` latency.
  * Excluded wall-clock and spawn-latency features as synthetic noise, and partitioned `reference` chronologically at `2026-11-06 00:00:00 UTC` into **Days 1–5** (`50,698` `exec`s for fitting) and **Days 6–7** (`20,132` `exec`s as guaranteed-clean validation/calibration; `0` processes span midnight), avoiding random row splits that break causal process chains.
  * **Decision & reason for next action:** Represent each machine by its continuous ordered `ancestry_path` distribution and choose a production-scalable clustering method to test whether the 3 tree topologies reflect the true $K$.

* **Action 5 — Machine Vectorization (`30 × 25`) & Production Clustering Algorithm Choice (`src/clustering.py`, `src/build_machine_vectors.py`):**
  * Built each host's continuous 25-dimensional ordered `ancestry_path` probability vector $\mathbf{p}_m$ ($\sum_j p_{m,j} = 1$). Continuous ordered probabilities were chosen over binary `0/1` presence (which is fragile to a single stray command flipping `0` to `1` and blind to frequency ratios like `systemd -> python3 -> sh` at `18.5%` on App/Media vs. `1.9%` on Cron/ETL) and over unordered `executable` bags (which lose parent-child direction, e.g. `python3 -> sh` vs. `cron -> sh -> python3`).
  * Selected **Hellinger K-Means** ($\mathbf{x}_m = \sqrt{\mathbf{p}_m}$, `k-means++`, `50` restarts, `seed = 42`) as the production clusterer:
    * Scales linearly ($O(N \cdot K \cdot D)$) to thousands of production hosts without an $O(N^2)$ distance matrix, and exposes explicit centroids (`fit()` / `predict()`) for onboarding newly provisioned hosts (with an out-of-distribution centroid distance check to flag genuinely new roles).
    * The square-root transform turns Euclidean distance into $\sqrt{2} \times \text{Hellinger distance}$—a bounded, zero-safe distribution metric tightly equivalent to JSD.
    * Rejected DBSCAN (can leave hosts unassigned as `-1` noise; fragile density at $N = 30$), full GMM (covariance overfitting when $N = 30 \approx D = 25$), and plain Multinomial EM (count-scale BIC over-splitting under benign per-host variance).
  * Exported the `30 × 25` Hellinger-transformed table to `benchmarks/paths_hellinger_dist_clustering_references.csv` (L2 norm `1.000000` per row).
  * **Decision & reason for next action:** Because K-Means requires pre-specifying $K$ and seeing 3 topologies alone is only a hypothesis (it could hide same-topology frequency sub-clusters or over-split nearly identical hosts), sweep $K = 2..8$ and inspect quantitative metrics and plots.

* **Action 6 — Hellinger K-Means Sweep ($K = 2..8$), Benchmark Plots & Choosing $K = 3$ (`src/audit_clustering.py`, `src/plot_clustering_benchmarks.py`):**
  * Swept $K = 2..8$ (saving `benchmarks/kmeans_result_per_k.csv` and zero-dependency vector SVGs in `benchmarks/kmeans_result_per_k_overview.svg`, `benchmarks/k_graphs_per_metric/`, and `benchmarks/kmeans_k3_clusters_2d_pca.svg`).
  * Confirmed **$K = 3$**: inertia drops **98.1%** from $K = 2$ (`7.4708`) to $K = 3$ (`0.1396`) and flattens at $K = 4$ (`0.1172`); silhouette peaks sharply at **`0.9226` (Hellinger) / `0.9080` (JSD)** vs. `0.7025` at $K = 4$; multi-view agreement (`ancestry_path`, `parent_child`, `executable`) and cross-day stability (`Days 1–3` vs. `Days 4–7`, and `Days 1–5` vs. all 7 days) all achieve **`ARI = 1.0000`**; 2D PCA captures **`99.1%` of total variance**.
  * **Decision & reason for next action:** Because $N = 30$ makes a `30 × 30` JSD matrix instantaneous (<1 ms), independently verify $K = 3$ and the K-Means assignments with a deterministic algorithm that requires no $K$ upfront.

* **Action 7 — Independent $K$ Verification via Hierarchical Clustering + JSD & Generating `machine_groups.csv` (`src/plot_hierarchical_check.py`):**
  * Ran deterministic **Agglomerative Hierarchical Clustering on pairwise JSD** (average and complete linkage), saving the dendrogram, merge-height cliff chart, and reordered `30 × 30` JSD heatmap to `benchmarks/hierarchial_clustering_to_check_k/`.
  * Both linkages produced their largest merge cliff going from `3` to `2` clusters (**6.7× jump** from `0.1287` to `0.8671` avg JSD; **4.4× empty margin** between within-group `0.022–0.196` and between-group `0.859–0.909`) and matched Hellinger K-Means with **`ARI = 1.0000`**.
  * Locked in $K = 3$ and generated `machine_groups.csv` (`10` Group 0 Cron/ETL, `10` Group 1 App/Media, `10` Group 2 Build/CI).
  * **Decision & reason for next action:** Design an explainable, strictly causal anomaly scorer incorporating parent-child and deeper ancestry—motivated by our information-theoretic audit showing `H(child)` drops from `3.61` bits to `1.74` bits given `parent` and another `0.97` bits to `0.77` bits given `grandparent`.

* **Action 8 — Anomaly-Model Choice, First Training (Nov 1–5) & Per-Group Threshold Calibration (Nov 6–7) (`src/anomaly_model.py`):**
  * Selected **Chain-Rule Tree Surprisal with Recursive Dirichlet Backoff** ($\beta = 1.0$, single hyperparameter):
    $$S_g(e_0, \dots, e_d) = \sum_{t=1}^{d} -\log_2 \hat{P}_g(e_t \mid e_0, \dots, e_{t-1}), \qquad \hat{P}_g(e_t \mid c) = \frac{\text{count}_g(c, e_t) + \beta \cdot \hat{P}_g(e_t \mid \text{suffix}(c))}{\text{count}_g(c) + \beta}$$
    counting initial-daemon root entries at $t = 1$ once per root job via `parent_is_initial`.
  * Chosen over multi-level additive surprisal (double-counts nested hops and requires arbitrary weights) and black-box Isolation Forest / One-Class SVM (random-seed variance, poor discrete zero-count calibration, opaque scores), while offering $O(d)$ streaming latency per event and zero unfair depth penalty (deeper normal hops in `reference` are ~100% deterministic, contributing ~`0` bits).
  * Fitted both Grouped ($K = 3$) and Single-Group Baseline ($K = 1$) on `reference` Days 1–5 (`50,698` `exec`s), calibrated independent per-group thresholds on clean holdout Days 6–7 (`20,132` `exec`s) via the identical label-free rule $\tau_g = \max(\text{holdout}_g) + 2.0\text{ bits}$ (requiring at least $4\times$ lower probability than the rarest clean holdout event, no fixed anomaly-rate assumption: $\tau_0 = 6.580$, $\tau_1 = 6.588$, $\tau_2 = 6.568$ bits; baseline $\tau_0 = 6.532$ bits; **`0` clean false alerts** for both), then refitted counts on all 7 `reference` days keeping $\tau_g$ frozen.
  * **Decision & reason for next action:** Right after first training, run automated rule-compliance tests before touching `development` or `evaluation`.

* **Action 9 — Automated Rule-Compliance Verification (`tests/test_invariants.py`):**
  * Verified 4 hard invariants before scoring unlabeled splits—all passed: 7-column forbidden-feature guardrail, bit-for-bit **identifier-invariance permutation test** (randomly replacing all `machine_id`, `process_key`, and `event_id` values and shuffling `initial_processes.json` across `20,132` holdout events + clustering `ARI = 1.0000`), strict causality prefix tests (10%, 50%, 90%), and frozen-model zero-mutation test.
  * **Decision & reason for next action:** Run both frozen models on `development.events.jsonl` (`20,272` `exec`s) strictly for design validation—comparing grouped vs. baseline, checking whether future alerts represent a new normal machine group or burst blind spots, and auditing `reason` readability.

* **Action 10 — Exploratory Evaluation, Drift Check & `reason` Upgrade on `development.events.jsonl` (`src/plot_development_scores.py`, `benchmarks/development_set/`):**
  * Grouped ($K = 3$) flagged **`183` alerts** (`0.903%`, `25.46–86.75` bits vs. non-alerts `0.90–4.60` bits — a **20.9-bit gap**) versus Baseline ($K = 1$) **`57` alerts** (`0.281%`, `57` overlap, `126` Grouped-only, `0` Baseline-only), exposing 3 exact anomaly classes (`22` globally unseen 1-hop, `35` globally unseen deeper-ancestry, `126` cross-group).
  * Tested the operational drift hypothesis (whether repeated alerts indicate a new normal machine group or rate spikes): per-machine `JSD(ref, dev) = 0.066–0.110` (every host retained >`98.5%` of its reference behavior) and flat volume/bursts (`dev/ref` rate `0.81–1.21`, 5-min bursts `4–6`), confirming no 4th normal group emerged and no sliding-window burst term is needed.
  * Upgraded `reason` strings in `src/anomaly_model.py` (using frozen `reference` counts only, zero change to scores/alerts, re-verified by `tests.test_invariants`) so every alert explicitly distinguishes **Cross-group anomaly** (naming the normal peer group), **Globally unseen parent->child**, and **Globally unseen deeper ancestry**, and labels $K = 1$ as `single-group baseline (K=1)`. Saved 2D PCA exec scatter plots (`82.6%` variance) and separate $K=3$/$K=1$ alert CSVs to `benchmarks/development_set/`.
  * **Decision & reason for next action:** With the model, thresholds, explanations, and invariants verified, run the frozen pipeline once on `evaluation.events.jsonl` (`30,354` `exec`s) to produce the final submission CSVs and verify deliverable contracts.

* **Action 11 — Final Evaluation Scoring, Drift Check & Contract Verification (`src/main.py`, `event_scores.csv`, `baseline_scores.csv`):**
  * Generated `event_scores.csv` and `baseline_scores.csv` (`30,354` rows each) and passed all 5 automated contract & evaluation prefix-causality tests (`python3 -m tests.test_invariants`: exact row counts, unique `event_id`s, finite scores, lowercase `true`/`false`, non-empty `reason`s, causality at 25% and 75% prefixes).
  * Verified no host switched roles or formed a 4th normal group in `evaluation` (`JSD(ref, eval) = 0.069–0.114`, `6–17` alerts/host `≤ 1.61%`, daily `eval/ref` rate `0.80–1.23`, 5-min bursts `4–6`).

---

## 2. Key Quantitative Evidence Tables

### A. Per-$K$ Clustering Summary (`benchmarks/kmeans_result_per_k.csv`)
| $K$ | K-Means Min Inertia | K-Means Sil (Hellinger) | K-Means Sil (JSD) | Hier Avg Sil (JSD) | Merge JSD ($K$ to $K-1$) | ARI (KM vs. Hier) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | `7.4708` | `0.6069` | `0.5956` | `0.5956` | `0.8841` | `1.0000` |
| **3** | **`0.1396`** | **`0.9226`** | **`0.9080`** | **`0.9080`** | **`0.8671`** | **`1.0000`** |
| 4 | `0.1172` | `0.7025` | `0.6931` | `0.7168` | `0.1287` | `0.9080` |
| 5 | `0.0979` | `0.5107` | `0.5055` | `0.5128` | `0.1140` | `0.6910` |
| 6 | `0.0805` | `0.3234` | `0.3231` | `0.4828` | `0.1011` | `0.5291` |

* **Group 0 — Cron / ETL (`10` hosts, `273–473` execs/day):** `cron->sh` (`23.5%`), `cron->sh->python3->gzip` (`12.0%`), `cron->sh->awk` (`11.6%`), `cron->python3->sort` (`10.9%`).
* **Group 1 — App / Media (`10` hosts, `240–371` execs/day):** `python3->sh` (`18.5%`), `python3->sh->node` (`16.0%`), `python3->convert` (`14.8%`), `python3->python3->convert` (`13.7%`).
* **Group 2 — Build / CI (`10` hosts, `283–452` execs/day):** `bash->git` (`11.8%`), `bash->make->gcc->as` (`11.6%`), `bash->sh->make->gcc` (`11.3%`).
* **Shared fleet background (all 30 hosts, 8 paths):** `sh->{find, gzip}`, `sshd->bash->{id, ps}`, `python3->sh->curl`.

### B. Label-Free Comparison: Grouped ($K = 3$) vs. Single-Group Baseline ($K = 1$)
| Evidence Metric | Grouped ($K = 3$) | Single-Group Baseline ($K = 1$) |
|---|---:|---:|
| Clean holdout false alerts (Nov 6–7, `20,132` execs) | **`0`** (`0.000%`) | **`0`** (`0.000%`) |
| `development` alerts (Nov 8–9, `20,272` execs) | **`183`** (`0.903%`) | **`57`** (`0.281%`) |
| `evaluation` alerts (Nov 10–12, `30,354` execs) | **`293`** (`0.965%`) | **`77`** (`0.254%`) |
| Overlap (Both alert) | `57` (dev) / `77` (eval) | `57` (dev) / `77` (eval) |
| Grouped ONLY (Baseline missed) | **`126` (dev) / `216` (eval)** | `0` |
| Baseline ONLY | `0` | `0` |

### C. Concrete `evaluation` Examples Changed by Grouping
| `event_id` | Host & Group | Ancestry Path | Grouped ($K = 3$) | Baseline ($K = 1$) | Explanation |
|---|---|---|---:|---:|---|
| `520211e6...` | `c0ebd22f..` (G0 Cron/ETL) | `systemd->bash->make->gcc->as` | **`86.75b` (ALERT)** | `3.62b` (normal) | Normal Build/CI chain (G2); unauthorized on Cron host |
| `ddaf3819...` | `a316c3bc..` (G1 App/Media) | `systemd->bash->make->gcc->as` | **`86.71b` (ALERT)** | `3.62b` (normal) | Compilation chain on App/Media host; masked in baseline |
| `aac50a41...` | `1a986b89..` (G2 Build/CI) | `systemd->cron->sh->python3->gzip` | **`68.95b` (ALERT)** | `3.51b` (normal) | Normal Cron/ETL pipeline (G0); unseen on Build peers |
| `db3c5c79...` | `c0ebd22f..` (G0 Cron/ETL) | `systemd->python3->sh->node` | **`54.53b` (ALERT)** | `3.28b` (normal) | Under `python3->sh`, Cron peers only run `curl`; `node` is G1-only |

---

## 3. Top Evaluation Findings, Suspected False Positives & Limitations

### Top Findings (`293` Evaluation Alerts)
* **Cross-group unauthorized role activity (`216` alerts — Grouped ONLY, `73.7%` of alerts):** Build/CI chains on Cron/App hosts (`47.9–86.7b`), Cron/ETL pipelines on Build/App hosts (`34.3–69.0b`), and App/Media `node`/`convert` chains on Cron/Build hosts (`28.4–60.5b`), all unseen (`0` times) on peer hosts in `reference`.
* **Globally unseen 1-hop `parent->child` (`29` alerts across `18/30` hosts — Both models):** `systemd->sshd->gcc` (e.g., `event_id=aff5f135...` on `ec9e0545..`, G1, `43.09b` Grouped / `30.83b` Baseline). Peers across all groups only spawn `bash` directly under `sshd`.
* **Globally unseen deeper ancestry (`48` alerts across `28/30` hosts — Both models):** `systemd->python3->sh->gzip` (e.g., `event_id=66d43a45...` on `7d2de933..`, G1, `28.80b` Grouped / `30.81b` Baseline). Every 1-hop edge (`systemd->python3`, `python3->sh`, `sh->gzip`) is normal fleet-wide; only deeper ancestry (`grandparent = python3`) exposes that `python3->sh` peers never spawn `gzip`.

### Suspected False Positives & Limitations
* **Suspected false positive — Fleet-wide `systemd->python3->sh->gzip` (`48` eval alerts across `28/30` hosts):** Although unseen in `reference`, it runs uniformly across nearly every host in all 3 groups (`10/10` G0, `8/10` G1, `10/10` G2, ~1–2× per host) using a routine compression binary. Without labels this cannot be confirmed, so it is flagged as a **suspected false positive** consistent with a newly rolled-out fleet compression job (while still warranting triage since archiving can precede exfiltration).
* **Multi-step chain alert amplification:** Event-level scoring fires 3 alerts (`make`, `gcc`, `as`) for a single unauthorized compile chain; production SOC deployment should correlate alerts per root process subtree.
* **Synthetic telemetry vs. real Linux scope:** Excluding `uid`, `argv`, wall-clock schedules, and spawn latencies was empirically justified here (zero signal), whereas real Linux deployments require command-line flags, `setuid` transitions, temporal schedules, and burst rates.
* **Frozen model under legitimate concept drift:** Keeping groups and counts frozen (per assignment rules) will alert on legitimate post-reference software rollouts until an operator-approved baseline refresh.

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
