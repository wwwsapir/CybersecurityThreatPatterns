# Presentation Slide Blueprint — Process Behaviour Anomaly Detection

*Derived strictly from `report.md` (19 slides total — within the `2 × 10 + 2 = 22` slide cap). Every slide separates **Big Letters** (main visual headline & bullets) from **Small Text** (concise explanation / decision rationale), ordered chronologically across Actions 1–10 followed by Results, Findings, Suspected False Positives, Limitations, and Reproduction.*

---

## Slide 1 — Title & Executive Summary
**Big Letters:**
* **Peer-Group Process Behaviour Anomaly Detection**
* **30** Linux hosts → **3** stable workloads (`10 / 10 / 10`): **Cron/ETL**, **App/Media**, **Build/CI**
* **Evaluation (`30,354` `exec`s):** **`293` alerts** (Grouped $K = 3$) vs. **`77` alerts** (Baseline $K = 1$)
* **`216` additional out-of-role alerts (`3.8×` total)** | Thresholds calibrated above clean holdout (Nov 6–7)

**Small Text:**
* Built with causal process-tree reconstruction, production-scalable Hellinger K-Means (cross-checked via deterministic Hierarchical Clustering + JSD), and a strictly causal Chain-Rule Tree Surprisal scorer in pure Python (`numpy` + `pandas` only).

---

## Slide 2 — Action 1: Dataset Schema, Data Types & Integrity Audit
**Big Letters:**
* Audited **100%** of all **5** files (`364,368` events + `150` initial processes; `5` identical roots/host)
* **0** nulls, **0** sort violations, **0** orphans, **0** cross-file carryover, strict 1:1:1 `fork → exec → exit`
* **Closed vocabulary:** exact same **16 `exec` binaries** across `reference`, `development`, and `evaluation`
* **Zero-signal / redundant fields:** `uid` (always `1000`), `argv` (unique 12-hex job IDs), `process_start_us` (constant offset from `exec`), `boot_id` (1:1 with `machine_id`)

**Small Text:**
* Auditing 100% of records first ensured feature choices came from measured evidence rather than real-Linux assumptions. It also surfaced synthetic-vs-Linux contradictions (non-monotonic `host_pid`, instant root→`1000` `uid` drop on `fork`, `argv` resetting to `[]` on `fork`, constant `fork→exec` delay).

---

## Slide 3 — Decision 1: What the Audit Implies for Modeling
**Big Letters:**
* Unseen binary names **cannot** detect anomalies (`0` new binaries in `development` / `evaluation`)
* Detection must rely on **process ancestry** and **peer-group context**
* Non-informative and synthetic-artifact columns must be **dropped before modeling**

**Small Text:**
* Because all 3 splits share the same 16 `exec` binaries and `argv` consists only of globally unique uniform random hex tokens, keeping `argv` or `uid` would only inject noise, and modeling around synthetic artifacts like non-monotonic PIDs would create brittle features.

---

## Slide 4 — Action 2 & Decision: Load-Time Column Pruning & Identifier Guardrails (`src/utils.py`)
**Big Letters:**
* **Dropped 6 columns at load time** (`13 → 7` loaded; `4` plumbing-only IDs, `3` behavioral/state)
* **Streaming `json.loads` loaders** (`event_id` index, `timestamp_us` exact `int64`)
* **Centralized guardrails:** `FORBIDDEN_FEATURE_COLS` + `assert_no_forbidden_features()`
* **Training loader locked** to `initial_processes.json` + `reference.events.jsonl` only

**Small Text:**
* Rejected renaming banned columns with a `no_training_` prefix (cosmetic only and forces awkward schema renaming) in favor of explicit whitelisting and keeping IDs physically outside model `fit()`/`score()` APIs. Avoided `pd.read_json(..., lines=True)`, which lacks `usecols`, allocates `364k` `argv` lists, and auto-converts `timestamp_us` to `datetime64[ns]`.

---

## Slide 5 — Action 3 & Decision: Causal Process-Tree Reconstruction (`src/process_tree.py`)
**Big Letters:**
* Seeded live tree state per `(machine_id, process_key)` from `initial_processes.json` (`150` roots)
* Replayed `fork → exec → exit` strictly chronologically (`70,830` `reference` `exec`s, depths `1–4`)
* Preserved **full executable paths** (`/usr/bin/...`), never stripped to basenames
* Exported `machine_trees.json`: **25 distinct paths** and **3 tree topologies (`10 / 10 / 10`)**

**Small Text:**
* Updating executables strictly on `exec` before children read them (and never using `exit` retroactively) guarantees zero future-information leakage. Keeping full paths preserves security-critical directory context (`/tmp/sh` vs. `/usr/bin/sh`). Seeing 3 tree topologies was treated strictly as a hypothesis to test quantitatively via continuous clustering.

---

## Slide 6 — Action 4 & Decision: Timestamp Audit & Chronological Holdout Split
**Big Letters:**
* Audited all **30** hosts individually on independent root jobs: **flat 24/7 uniform timing** (even `cron`)
* **Spawn latencies:** constant `fork → exec` delay and tight, unchanged parent→child delays in `reference` & `development`
* **Decision:** exclude clock & latency features; keep `timestamp_us` for ordering, splitting & drift checks
* **Chronological `reference` split (Nov 6 UTC cutoff, `0` processes cross midnight):**
  * **Fit:** Days 1–5 (`50,698` `exec`s, `71.6%`) | **Clean Holdout:** Days 6–7 (`20,132` `exec`s, `28.4%`)

**Small Text:**
* Testing independent root jobs prevented correlated multi-step children from inflating uniformity tests, and attaching child spawn delay to a parent would also violate causality. A chronological split (rather than random row splitting) preserves parent–child chains and provides the only guaranteed-normal calibration window since `development` and `evaluation` are unlabeled.

---

## Slide 7 — Action 5 (Part 1): Machine Vectorization (`30 × 25` Hellinger Vectors)
**Big Letters:**
* Aggregated all 7 `reference` days into a **`30 × 25` continuous probability matrix** over ordered `ancestry_path`s ($\sum p_{m,j} = 1$)
* Kept `machine_id` strictly as an index label outside the feature matrix
* Applied element-wise **$\sqrt{\mathbf{p}_m}$ Hellinger transform** (`benchmarks/paths_hellinger_dist_clustering_references.csv`)

**Small Text:**
* Continuous ordered probabilities beat binary `0/1` presence (fragile to a single stray command and blind to frequency ratios, such as `systemd → python3 → sh` running much more frequently on App/Media than Cron/ETL) and beat unordered `executable` unigrams (which lose parent–child direction). Taking $\sqrt{\mathbf{p}_m}$ maps Euclidean distance to Hellinger distance—bounded, zero-safe, and aligned with JSD.

---

## Slide 8 — Action 5 (Part 2): Production Clustering Algorithm Choice (`src/clustering.py`)
**Big Letters:**
* **Production clusterer:** **Hellinger K-Means** (`k-means++`, **`50` restarts**, `seed = 42`, pure `numpy`)
* **Why for production:** linear $O(N \cdot K \cdot D)$ scaling + explicit centroids (`fit` / `predict`) for onboarding new hosts
* **Independent $K$ check:** deterministic **Agglomerative Hierarchical Clustering + JSD** (no $K$ required upfront)

**Small Text:**
* Rejected Hierarchical + JSD as the production clusterer because its $O(N^2)$ pairwise matrix does not scale to large fleets and lacks native centroids (at $N = 30$, however, it runs fast and independently checks $K$). Rejected DBSCAN (unassigned noise hosts, fragile at $N = 30$), full GMM (covariance overfitting at $N = 30 \approx D = 25$), and Multinomial EM (BIC over-splitting). `50` `k-means++` restarts mitigate local minima.

---

## Slide 9 — Action 6 (Part 1): K-Means Sweep ($K = 2..8$) & Choosing $K = 3$
**Big Letters:**
* Swept `50`-restart Hellinger K-Means across **$K = 2..8$** (`benchmarks/kmeans_result_per_k.csv`)
* **Inertia elbow:** sharp **`-98.1%` drop** from $K = 2$ to **$K = 3$**, flat for $K \ge 4$
* **Silhouette peak:** highest at **$K = 3$ (`~0.92`)**, dropping steeply at $K = 4$
* **Stability & projection:** identical group assignments across feature views & day splits; 2D PCA captures **`99.1%` of variance**

**Small Text:**
* Continuous probability clustering ruled out both same-topology frequency sub-clusters ($K > 3$) and tiny-difference over-splitting ($K < 3$), while overlapping daily volumes confirmed no hidden rate sub-clusters. Built zero-dependency vector SVG charts instead of installing `matplotlib` globally.
* **Charts to embed:** `benchmarks/kmeans_result_per_k_overview.svg` and `benchmarks/kmeans_k3_clusters_2d_pca.svg`.

---

## Slide 10 — Action 6 (Part 2): Independent Hierarchical + JSD Check & The 3 Groups (`machine_groups.csv`)
**Big Letters:**
* Deterministic Hierarchical + JSD (average & complete linkage) confirmed **$K = 3$** independently
* **Abrupt `6.7×` merge-distance cliff** at `3 → 2` clusters with a wide empty gap between within- and between-group distances
* **Identical cluster assignments** to Hellinger K-Means
* **Exported `machine_groups.csv` (`30` rows, `10 / 10 / 10`):**
  * **G0 Cron/ETL** (`cron→sh→python3→gzip`, `awk`, `sort`) · **G1 App/Media** (`python3→sh→node`, `convert`) · **G2 Build/CI** (`bash→git`, `make→gcc→as`)

**Small Text:**
* All 30 hosts share 8 common fleet background paths (`sh→{find, gzip}`, `sshd→bash→{id, ps}`, `python3→sh→curl`), while workload paths cleanly separate the 3 groups. Cross-method agreement drops sharply for $K = 4..6$, confirming further splits only cut noise.
* **Charts to embed:** `benchmarks/hierarchial_clustering_to_check_k/dendrogram_jsd_average.svg` and `benchmarks/hierarchial_clustering_to_check_k/merge_heights_jsd.svg`.

---

## Slide 11 — Action 7 (Part 1): Anomaly-Scoring Model Choice (`src/anomaly_model.py`)
**Big Letters:**
* **Why deeper ancestry:** conditioning on parent and grandparent sharply reduces child uncertainty
* **Chosen model:** **Chain-Rule Tree Surprisal** with recursive Dirichlet backoff
  $$S_g(e_0, \dots, e_d) = \sum_{t=1}^{d} -\log_2 \hat{P}_g(e_t \mid e_0, \dots, e_{t-1})$$
* Counts initial-daemon root entry once per root job (`parent_is_initial`)
* Single smoothing parameter, $O(d)$ streaming latency, exact hop-level explanation

**Small Text:**
* Chosen over multi-level additive surprisal (double-counts nested transitions and needs arbitrary weights) and black-box Isolation Forest / One-Class SVM (seed variance, weak discrete zero-count calibration, opaque scores). Deeper normal hops in `reference` are nearly deterministic, avoiding unfair depth bias. Deferred adding a burst term until testing `development`.

---

## Slide 12 — Action 7 (Part 2): Training (Days 1–5), Calibration (Days 6–7) & 7-Day Refit
**Big Letters:**
* **Step 1 (Fit):** Fitted Grouped ($K = 3$) and Baseline ($K = 1$) strictly on `reference` **Days 1–5 (`50,698` `exec`s)**
* **Step 2 (Calibrate):** Set independent per-group thresholds on clean **Days 6–7 (`20,132` `exec`s)** above the highest normal holdout score with a fixed probability-ratio safety margin
* **Step 3 (Refit):** Refitted transition counts on **all 7 `reference` days (`70,830` `exec`s)** while keeping the calibrated thresholds locked

**Small Text:**
* No fixed anomaly-percentage assumption: an event alerts only when substantially less probable than the rarest normal holdout event. Per-group calibration prevents higher-entropy roles from dominating alerts, and the exact same function (`fit_and_calibrate_scorer`) calibrates both $K = 3$ and $K = 1$. Refitting on all 7 days uses 100% of normal reference data without relaxing calibration.

---

## Slide 13 — Action 8: Automated Assignment-Rule Invariant Tests (`tests/test_invariants.py`)
**Big Letters:**
* Ran automated behavioral tests **immediately after first training** (before touching `development` / `evaluation`)
* **Forbidden-feature guardrail:** all `7` banned identifier columns blocked with `ValueError`
* **Identifier invariance:** bit-for-bit identical scores, alerts & reasons under random ID permutation (`20,132` holdout events; identical clustering)
* **Strict causality & frozen model:** identical outputs at **`10%`, `50%`, `90%`** stream prefixes; `0` parameter mutations

**Small Text:**
* Code review alone can miss subtle leakage. Executable invariant tests turn `assignment.md`'s rules (`No identifiers as features`, `No future information`, `Frozen model`) into verified runtime guarantees while still permitting required live process-tree updates.

---

## Slide 14 — Action 9 (Part 1): Exploratory Evaluation on `development.events.jsonl`
**Big Letters:**
* Scored **`20,272` unlabeled `development` `exec`s** with both frozen 7-day models (zero training on `development`)
* **Grouped ($K = 3$):** **`183` alerts (`0.903%`)** | **Baseline ($K = 1$):** **`57` alerts (`0.281%`)**
* **`126` Grouped-only alerts** (`0` Baseline-only)
* **`20.9`-bit empty gap** between max normal (`4.60b`) and min alert (`25.46b`)

**Small Text:**
* Exported separate `K = 3` / `K = 1` alert CSVs and 2D PCA scatter plots of `development` `exec` events projected on reference-fitted 3D group-surprisal vectors (`benchmarks/development_set/`).
* **Charts to embed:** `benchmarks/development_set/development_exec_pca_2d_k3.svg` vs. `development_exec_pca_2d_k1.svg`.

---

## Slide 15 — Action 9 (Part 2): Drift/Burst Check & `reason` Upgrade (`development`)
**Big Letters:**
* **Hypothesis tested:** Could future alerts reflect a **4th normal workload**, role switching, or burst spikes?
* **Result:** Per-machine shift stayed very small (`JSD(ref, dev) ~0.07–0.11`), and daily volumes & burst counts matched `reference`
* **Decision:** Locked pure Chain-Rule Tree Surprisal (no burst term added)
* **Upgraded `reason` strings** strictly from frozen `reference` counts (`0` change to scores/alerts): labels Cross-group (naming peer role), Globally unseen 1-hop, Globally unseen deeper ancestry & `single-group baseline (K=1)`

**Small Text:**
* Ruling out a 4th normal group and burst blind spots justified keeping the model parsimonious rather than risking false alerts on normal daily volume jitter. Upgrading `reason` after auditing initial CSVs improved SOC triage readability while re-passing `tests.test_invariants` bit-for-bit.

---

## Slide 16 — Action 10: Final `evaluation` Scoring, Contract Verification & Drift Check (`src/main.py`)
**Big Letters:**
* Scored all **`30,354` `evaluation` `exec` events** (`event_scores.csv` & `baseline_scores.csv`)
* **All contract & causality tests PASSED:** exact row counts (`30` / `30,354` / `30,354`), unique `event_id`s, finite scores, lowercase `true`/`false`, non-empty `reason`s, plus **`25%` / `75%`** `evaluation` prefix causality
* **Role stability confirmed:** small shift (`JSD(ref, eval) ~0.07–0.11`), low per-host alert share, flat bursts

**Small Text:**
* Testing deliverable contracts and prefix causality directly on `evaluation.events.jsonl` ensured runtime correctness, and repeating the drift/burst check confirmed no host switched roles or formed a new normal group during Nov 10–12.

---

## Slide 17 — Result: Grouped ($K = 3$) vs. Single-Group Baseline ($K = 1$)
**Big Letters:**
* **Development (Nov 8–9):** **`183` vs. `57` alerts** (`126` Grouped-only, `0` Baseline-only)
* **Evaluation (Nov 10–12):** **`293` vs. `77` alerts** (**`216` Grouped-only, `3.8×`**, `0` Baseline-only)
* **Concrete `evaluation` score shifts caused by grouping:**
  * `systemd→bash→make→gcc→as` on G0 Cron (`520211e6...`): **`86.75b` (ALERT)** vs. `3.62b` (normal)
  * `systemd→cron→sh→python3→gzip` on G2 Build (`aac50a41...`): **`68.95b` (ALERT)** vs. `3.51b` (normal)
  * `systemd→python3→sh→node` on G0 Cron (`db3c5c79...`): **`54.53b` (ALERT)** vs. `3.28b` (normal)

**Small Text:**
* Both models used the exact same Chain-Rule Tree Surprisal algorithm and exact same clean-holdout calibration procedure (`0` alerts on clean Nov 6–7 for both)—so all `216` additional `evaluation` alerts come purely from peer-group context.

---

## Slide 18 — Result: Top Evaluation Findings (Ancestry & Peer Context)
**Big Letters:**
* **1. Cross-Group Out-of-Role Activity (`216` alerts, `73.7%` — Grouped ONLY):** Build compilers on Cron/App, Cron ETL on Build/App, App `node`/`convert` on Cron/Build (unseen on peers; sporadic, mixed across foreign roles)
* **2. Globally Unseen 1-Hop (`29` alerts, `18/30` hosts — Both):** `systemd → sshd → gcc` (`43.09b`; peers under `sshd` only run `bash`)
* **3. Globally Unseen Deeper Ancestry (`48` alerts, `28/30` hosts — Both):** `systemd → python3 → sh → gzip` (`28.80b`; 1-hop models miss all `48`)

**Small Text:**
* In Finding 3, every 1-hop edge (`systemd→python3`, `python3→sh`, `sh→gzip`) is normal fleet-wide—only conditioning on `grandparent = python3` exposes that `python3→sh` peers run `curl` (and `node` in G1), never `gzip`. Because `evaluation` is unlabeled, all findings are candidate anomalies pending owner verification.

---

## Slide 19 — Analysis: Suspected False Positives, Limitations & Reproduction
**Big Letters:**
* **Suspected False Positive:** `systemd → python3 → sh → gzip` (**`48` alerts across `28/30` hosts** uniformly across all 3 groups)
* **Limitations:** multi-step chain alert amplification (correlate per root subtree in SOC), real Linux needs `argv` flags / `setuid` / schedules / bursts, frozen models alert on legitimate drift until operator-approved refresh + OOD centroid checks
* **Reproduce (`numpy` + `pandas` only):** `python3 -m src.main` & `python3 -m tests.test_invariants`

**Small Text:**
* Without labels we cannot confirm whether `systemd → python3 → sh → gzip` is benign, so it is explicitly flagged as a *suspected* false positive consistent with a newly rolled-out fleet compression job (while still warranting triage since archiving can precede exfiltration).
