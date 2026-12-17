# Presentation Slide Blueprint — Process Behaviour Anomaly Detection

*One slide per decision and per action (action + result), ordered chronologically to match our exact workflow. Every slide separates **Big Letters** (main visual headline/bullets) from **Small Text** (concise technical explanation / footnote) and lists the exact chart file to embed where applicable.*

---

## Slide 1 — Title & Executive Takeaway
**Big Letters:**
* **Peer-Group Process Behaviour Anomaly Detection**
* **30** Linux hosts → **3** discovered workloads (`10 / 10 / 10`)
* **`293` alerts** (Grouped $K=3$) vs. **`77` alerts** (Baseline $K=1$) on `evaluation`
* **`0`** false alerts on clean holdout (`Nov 6–7`) | **`216`** cross-group anomalies surfaced (`3.8×` coverage)

**Small Text:**
* Production-oriented, strictly causal statistical pipeline built in pure Python (`numpy` + `pandas` only), verified by 5 automated rule-compliance tests (identifier invariance, prefix causality, frozen model, output contracts).

---

## Slide 2 — Action: Full Dataset Schema & Integrity Audit
**Big Letters:**
* Audited **100%** of all 5 files (`364,368` events + `150` initial processes)
* **0** nulls, **0** sort violations, **0** cross-file process carryover
* Closed vocabulary: **exact same 16 `exec` binaries** in `reference`, `development`, and `evaluation`
* Zero-signal fields found: `uid` (always `1000`), `argv` (random unique 12-hex job IDs), `process_start_us` (`exec - fork == 1 ms`)

**Small Text:**
* Every non-initial process follows a strict 1:1:1 `fork` / `exec` / `exit` lifecycle within its own file; `boot_id` is 1:1 with `machine_id`, and `host_pid` jumps non-monotonically in time (`29,147` times)—a synthetic artifact. Because `0` unseen binaries appear in `development`/`evaluation`, anomalies must be detected via process ancestry and peer-group context.

---

## Slide 3 — Decision: Load-Time Column Pruning & Leakage Prevention
**Big Letters:**
* **Drop 6 columns at load time** (`13 → 7` loaded; only `3` behavioral/state)
* **3-layer leakage defense:** load-time pruning + structural whitelist + permutation test
* **Rejected:** renaming forbidden columns with a `no_training_` prefix

**Small Text:**
* Dropped `boot_id`, `host_pid`, `host_ppid` (banned/redundant), `uid` (zero variance), `argv` (unique random tokens that would over-flag every event), and `process_start_us` (redundant with `timestamp_us`). A `no_training_` prefix is only cosmetic and encourages error-prone blacklisting; explicit whitelisting and keeping identifiers physically outside the model API are stronger guarantees.

---

## Slide 4 — Action: Whitelisted Loaders & Code Guardrails (`src/utils.py`, `src/main.py`)
**Big Letters:**
* Streamed JSONL via `json.loads` keeping only **7 columns**
* **4 plumbing-only IDs** (`event_id`, `machine_id`, `process_key`, `parent_process_key`) blocked by `FORBIDDEN_FEATURE_COLS`
* Training loader locked to **`initial_processes.json` + `reference.events.jsonl`** only

**Small Text:**
* Avoided `pd.read_json(..., lines=True)`, which lacks `usecols`, allocates 364k `argv` list objects, and auto-converts `timestamp_us` to `datetime64[ns]` while leaving `process_start_us` as `int64`. Verified clean loads (`212,490` reference events in `0.84s`, `timestamp_us` preserved as exact `int64`).

---

## Slide 5 — Action: Causal Process-Tree Reconstruction (`src/process_tree.py`, `machine_trees.json`)
**Big Letters:**
* Replayed `fork` / `exec` / `exit` causally from `initial_processes.json`
* Preserved **full paths** (`/usr/bin/...`), depths **1–4**
* Discovered **25 distinct paths** fleet-wide and **3 exact tree topologies (`10 / 10 / 10`)**

**Small Text:**
* Keyed the live tree defensively by `(machine_id, process_key)` and updated executables strictly on `exec` before children read them (zero future info). Preserving full paths rather than basenames reflects real security hygiene (`/tmp/sh` vs. `/usr/bin/sh`). Saved all 30 aggregated trees to `machine_trees.json` for inspection.

---

## Slide 6 — Action: Timestamp & Lifecycle Latency Audit
**Big Letters:**
* Tested **all 30 machines individually** on `34,182` independent root jobs
* **Hour-of-day:** $\chi^2 / \text{df}$ median **`0.99`** (flat 24/7 uniform)
* **Minute-of-hour:** $\chi^2 / \text{df}$ median **`0.96`** (even `cron` fires uniformly 0–59)
* **Spawn latencies:** `fork→exec = 1.000 ms` (constant); parent→child `= 91–109 ms` (ref & dev)

**Small Text:**
* Testing independent root jobs prevented correlated multi-step children from inflating $\chi^2$ statistics. Zero of 30 machines had silent hours, days, or minutes, and `development` contained zero spawn-latency outliers—proving wall-clock and per-process latency features are pure synthetic noise.

---

## Slide 7 — Decision: Excluding Clock Features & Chronological Holdout Split
**Big Letters:**
* Keep `timestamp_us` for **ordering, splitting & drift checks** — not clock features
* **Clean chronological split of `reference`:**
  * **Fit:** Days 1–5 (Nov 1–5) — **`50,698`** `exec`s (`71.6%`)
  * **Clean Holdout:** Days 6–7 (Nov 6–7) — **`20,132`** `exec`s (`28.4%`)
* **`0`** processes span the Nov 5 / Nov 6 midnight boundary

**Small Text:**
* Because `development` and `evaluation` are unlabeled mixtures, Nov 6–7 is the only way to measure true out-of-sample false positives and calibrate thresholds without in-sample optimism. A chronological split (not random row splitting) preserves parent-child process chains and mirrors production deployment.

---

## Slide 8 — Decision: Machine Representation (`30 × 25` Continuous Path Probabilities)
**Big Letters:**
* Each machine = **1 continuous 25-dim vector** $\mathbf{p}_m$ over ordered `ancestry_path`s ($\sum p_{m,j} = 1$)
* **Rejected binary (`0/1`) presence:** fragile to 1 stray command & blind to ratios
* **Rejected `executable` unigrams:** loses parent-child direction

**Small Text:**
* Example of direction loss in `reference`: `systemd -> python3 -> sh` (App/Media + curl) vs. `systemd -> cron -> sh -> python3` (Cron/ETL) share the same binaries in reverse order. Example of ratio signal: `systemd -> python3 -> sh` is `18.5%` on App/Media vs. `1.9%` on Cron/ETL—invisible to binary presence.

---

## Slide 9 — Decision: Production Clustering Choice (Hellinger K-Means + Hierarchical JSD Check)
**Big Letters:**
* **Production clusterer:** **Hellinger K-Means** ($\sqrt{\mathbf{p}_m}$, `k-means++`, `50` restarts)
* **Why for production:** scales linearly $O(N \cdot K \cdot D)$ + centroid onboarding for new hosts
* **$K$-validation check:** **Agglomerative Hierarchical Clustering + JSD** (deterministic, no $K$ upfront)

**Small Text:**
* Taking $\sqrt{\mathbf{p}_m}$ makes Euclidean distance equal $\sqrt{2} \times \text{Hellinger distance}$ (bounded, zero-safe, tightly equivalent to JSD). Rejected DBSCAN (unassigned `-1` noise hosts, fragile at $N=30$), full GMM (covariance overfitting at $N=30, D=25$), and plain Multinomial EM (count-scale BIC over-splitting). Hierarchical + JSD ($O(N^2)$ memory) doesn't scale to huge fleets, but at $N=30$ (<1 ms) it independently validates $K$ and rules out K-Means local minima.

---

## Slide 10 — Action: Hellinger Vector Export & K-Means Sweep ($K = 2..8$)
**Big Letters:**
* Exported `30 × 25` unit-norm Hellinger table (`L2 norm = 1.000000`)
* Ran 50-restart Hellinger K-Means across **$K = 2..8$**
* Recorded inertia, centroid distance, Hellinger/JSD silhouettes & ARI

**Small Text:**
* Built zero-dependency pure-`numpy` clustering and SVG plotting (avoiding global `pip install` outside a venv).
* **Visuals to embed:** `benchmarks/kmeans_result_per_k_overview.svg` (or individual charts from `benchmarks/k_graphs_per_metric/`).

---

## Slide 11 — Decision: Selecting $K = 3$ (Convergent Proof)
**Big Letters:**
* **Inertia elbow:** **`-98.1%`** drop from $K=2$ (`7.47`) to **$K=3$ (`0.14`)**, flat at $K=4$ (`0.12`)
* **Silhouette peak:** **`0.9226` (Hellinger) / `0.9080` (JSD)** vs. `0.70` at $K=4$
* **Stability & multi-view agreement:** **`ARI = 1.0000`** (`ancestry_path` vs. `parent_child` vs. `executable`; `Days 1–3` vs. `4–7`; `Days 1–5` vs. `1–7`)
* **2D PCA captures `99.1%` of total variance**

**Small Text:**
* Seeing 3 tree topologies in Slide 5 was only a hypothesis—continuous probabilities ruled out both same-topology frequency sub-clusters ($K>3$) and tiny-difference over-splitting ($K<3$).
* **Visual to embed:** `benchmarks/kmeans_k3_clusters_2d_pca.svg`.

---

## Slide 12 — Action: Independent Hierarchical + JSD Check & `machine_groups.csv`
**Big Letters:**
* **6.7× merge-height cliff** at `3 → 2` clusters (`0.1287 → 0.8671` avg JSD)
* **4.4× empty gap:** within-group JSD `0.022–0.196` vs. between-group `0.859–0.909`
* **`ARI = 1.0000`** between Hierarchical (avg & complete) and Hellinger K-Means
* **3 Groups (`10 / 10 / 10`):** **G0 Cron/ETL** · **G1 App/Media** · **G2 Build/CI**

**Small Text:**
* All 30 machines share 8 fleet background paths (`sh->{find,gzip}`, `sshd->bash->{id,ps}`, `python3->sh->curl`), while 17 workload paths are 100% disjoint across the 3 groups (overlapping daily rates `240–473` execs/day confirm no hidden rate sub-clusters). Exported `machine_groups.csv` (`30` rows).
* **Visuals to embed:** `benchmarks/hierarchial_clustering_to_check_k/dendrogram_jsd_average.svg` and `jsd_distance_heatmap.svg`.

---

## Slide 13 — Decision: Anomaly-Scoring Model Choice (Chain-Rule Tree Surprisal)
**Big Letters:**
* **Why deeper ancestry:** `H(child) = 3.61b` → given `parent`: `1.74b` → given `grandparent`: **`0.77b`** (`-0.97b` gain!)
* **Chosen model:** **Chain-Rule Tree Surprisal** with recursive Dirichlet backoff ($\beta = 1.0$)
  $$S_g = \sum_{t=1}^{d} -\log_2 \hat{P}_g(e_t \mid e_0, \dots, e_{t-1})$$
* **1 hyperparameter**, $O(d)$ streaming latency, exact hop-level `reason`

**Small Text:**
* Counts initial-daemon root entries ($t=1$) once per root job via `parent_is_initial` so wrong-role daemons are penalized at hop 1 without double-counting `systemd->sh`. Chosen over multi-level additive surprisal (double-counting + arbitrary weights) and Isolation Forest / One-Class SVM (seed variance, opaque scores, weak discrete zero-count calibration). Deeper normal hops in `reference` are ~100% deterministic (~0 bits), avoiding unfair depth bias.

---

## Slide 14 — Action: First Training (Nov 1–5) & Per-Group Threshold Calibration (Nov 6–7)
**Big Letters:**
* Fitted **Grouped ($K=3$)** & **Baseline ($K=1$)** strictly on Days 1–5 (`50,698` `exec`s)
* Calibrated independent per-group threshold on clean Days 6–7 (`20,132` `exec`s):
  $$\tau_g = \max(\text{clean\_holdout}_g) + 2.0\text{ bits}$$
* **Result:** $\tau_0 = 6.58$, $\tau_1 = 6.59$, $\tau_2 = 6.57$ bits | Baseline $\tau_0 = 6.53$ bits | **`0` clean false alerts**

**Small Text:**
* No fixed anomaly-percentage assumption: an event alerts only if it is at least $4\times$ ($2^2$) less probable than the rarest clean holdout event. Per-group calibration prevents higher-entropy roles from dominating alerts, and the exact same formula runs on the $K=1$ baseline. Transition counts were then refitted on all 7 `reference` days keeping $\tau_g$ fixed.

---

## Slide 15 — Action: Automated Rule-Compliance Verification (`tests/test_invariants.py`)
**Big Letters:**
* **4 / 4 Invariant Tests PASSED** right after first training
* **Identifier invariance:** bit-for-bit identical scores/alerts/reasons under random ID permutation (`20,132` events; clustering `ARI = 1.0000`)
* **Strict causality:** bit-for-bit identical at `10%`, `50%`, and `90%` stream prefixes
* **Frozen model & guardrail:** `0` parameter mutations; all `7` banned IDs blocked

**Small Text:**
* Automated invariant testing turns assignment rules into executable guarantees rather than manual promises—proving zero identifier leakage and zero future-information leakage by runtime behavior.

---

## Slide 16 — Action: Exploratory Evaluation on `development.events.jsonl` (`20,272` `exec`s)
**Big Letters:**
* **Grouped ($K=3$):** **`183` alerts** (`0.903%`) | **Baseline ($K=1$):** **`57` alerts** (`0.281%`)
* **`126` Grouped-only alerts** (`68.9%` missed by Baseline; `0` Baseline-only)
* **20.9-bit empty chasm** between max normal (`4.60b`) and min alert (`25.46b`)

**Small Text:**
* Strictly exploratory (zero training on `development`). Revealed 3 structural anomaly classes: `22` globally unseen 1-hop (`sshd->gcc`), `35` globally unseen deeper ancestry (`python3->sh->gzip`), and `126` cross-group role anomalies.
* **Visuals to embed:** `benchmarks/development_set/development_exec_pca_2d_k3.svg` vs. `development_exec_pca_2d_k1.svg` (2D PCA on 3D group-surprisal vectors, `82.6%` variance).

---

## Slide 17 — Action & Decision: Drift / New Normal Machine Group & Burst Check (`development`)
**Big Letters:**
* **Hypothesis tested:** Could repeated future alerts be a **4th normal workload** or burst spike?
* **Per-machine `JSD(ref, dev)`:** **`0.066–0.110`** (vs. `0.86–0.91` between roles)
* **Rate & bursts:** daily ratio `0.81–1.21` | 5-min bursts `4–6` (identical to `reference`)
* **Decision:** No 4th normal group, no burst blind spots → **lock pure Option A**

**Small Text:**
* Every host kept >`98.5%` of its `reference` role (`4–10` alerts out of `520–852` `exec`s/host). Ruling out rate/burst anomalies on `development` justified keeping the model parsimonious rather than adding a sliding-window rate term that would risk false alerts on benign ±15% daily jitter.

---

## Slide 18 — Action: Upgrading Analyst-Facing `reason` Strings (`src/anomaly_model.py`)
**Big Letters:**
* Initial CSV audit showed raw hop errors lacked **role & fleet context**
* Upgraded `reason` strictly from **frozen `reference` counts** (`0` change to scores/alerts)
* Now explicitly labels: **Cross-group (naming peer role)** · **Globally unseen 1-hop** · **Globally unseen deeper ancestry** · **`single-group baseline (K=1)`**

**Small Text:**
* Example output: *"Cross-group anomaly in group 0 (Cron/ETL): systemd->bash->make->gcc->as is unseen here (normal in group 2 (Build/CI); score=86.75b)."* Re-ran `tests.test_invariants` to confirm bit-for-bit invariance (including `reason` text) and regenerated `development_alert_vectors_k3.csv` / `k1.csv`.

---

## Slide 19 — Action: Final Evaluation Scoring & Contract/Drift Verification (`src/main.py`)
**Big Letters:**
* Scored all **`30,354` `evaluation` `exec` events** (`event_scores.csv` & `baseline_scores.csv`)
* **5 / 5 Contract & Causality Tests PASSED** (including `evaluation` `25%` / `75%` prefix causality)
* **Evaluation role stability verified:** `JSD(ref, eval) = 0.069–0.114` (`≤ 1.61%` alerts/host; flat bursts `4–6`)

**Small Text:**
* Automated contract checks verified exact row counts (`30` / `30,354` / `30,354`), unique `event_id` set equality, finite scores, strictly lowercase `true`/`false` booleans, and non-empty `reason` strings. No host switched roles or formed a new normal group during Nov 10–12.

---

## Slide 20 — Result: Grouped ($K=3$) vs. Single-Group Baseline ($K=1$)
**Big Letters:**
* **Holdout (Nov 6–7):** `0` vs. `0` false alerts
* **Development (Nov 8–9):** **`183`** vs. `57` (`126` Grouped-only, `3.2×`)
* **Evaluation (Nov 10–12):** **`293`** vs. `77` (**`216` Grouped-only, `3.8×`**, `0` Baseline-only)
* **Concrete score shifts:**
  * `systemd->bash->make->gcc->as` on G0 Cron (`520211e6...`): **`86.75b` (ALERT)** vs. `3.62b` (missed)
  * `systemd->cron->sh->python3->gzip` on G2 Build (`aac50a41...`): **`68.95b` (ALERT)** vs. `3.51b` (missed)
  * `systemd->python3->sh->node` on G0 Cron (`db3c5c79...`): **`54.53b` (ALERT)** vs. `3.28b` (missed)

**Small Text:**
* Both models used the exact same Chain-Rule Tree Surprisal algorithm and exact same `max(holdout) + 2.0 bits` calibration rule—so the `216` additional detections come purely from peer-group context, with zero cost in clean-holdout false positives.

---

## Slide 21 — Result: Top Evaluation Findings (Ancestry & Peer Context)
**Big Letters:**
* **1. Cross-Group Unauthorized Role Activity (`216` alerts, `73.7%` — Grouped ONLY)**
  * Build compilers on Cron/App hosts, Cron ETL on Build/App, App `node`/`convert` on Cron/Build (`0` times on peers in `reference`)
* **2. Globally Unseen 1-Hop (`29` alerts, `18/30` hosts — Both)**
  * `systemd -> sshd -> gcc` (`43.09b`; peers under `sshd` only run `bash`)
* **3. Globally Unseen Deeper Ancestry (`48` alerts, `28/30` hosts — Both)**
  * `systemd -> python3 -> sh -> gzip` (`28.80b`; **1-hop models miss all 48**)

**Small Text:**
* In Finding 3, every 1-hop edge (`systemd->python3`, `python3->sh`, `sh->gzip`) is normal across all 30 hosts—only conditioning on `grandparent = python3` exposes that `python3->sh` peers run `curl` (and `node` in G1), never `gzip`.

---

## Slide 22 — Analysis: Suspected False Positives, Limitations & Production Next Steps
**Big Letters:**
* **Suspected False Positive:** `systemd -> python3 -> sh -> gzip` (`48` alerts across `28/30` hosts)
* **SOC Triage Improvement:** Correlate multi-step alerts per root subtree (~`2–3×` fewer incidents)
* **Real-Linux Gaps:** Real hosts need `argv` flags, `setuid`, off-hours & burst signals
* **Drift Management:** Scheduled operator-approved baseline refresh + OOD centroid checks

**Small Text:**
* Because `evaluation` is unlabeled, `systemd -> python3 -> sh -> gzip` is explicitly called a *suspected* false positive (uniform fleet-wide occurrence of `gzip` looks like a newly deployed compression job, though archiving can also precede exfiltration). All results reproduce deterministically via `python3 -m src.main` and `python3 -m tests.test_invariants` with only `numpy` and `pandas`.
