# This is how I approached the AI to assist me with the assignment.

## This is the prompt I wrote to the instructions agent:

Act as a technical team lead who is hiring a first ML/AI expert for his cyber security team that currently contains only security researchers:

I received a home assignment task that I will later defend on an interview. They've recomended using AI to solve it and said it should probably take about two hours (so an AI is a must).
I want to use mainly Antigravity, but I can also access my gemini.
My question to you: How would you approach an AI (antigravity, etc.) to assist with the assignment, so you'll have the best chance of making good decisions to show your knowledge and intelligence. You also have experience in the material so you want to talk with the AI when making decisions and decide together.
In your anwer, also mention if a deep research using gemini, or any other action pre-using antigravity is recommended or not.
This is the README.md file content of the github repo where the assignment material is at:
(Don't do the assignment. Just answer the question I asked you)
"""
# Process behaviour assignment

You have synthetic process telemetry from a fleet of 30 Linux machines. Each machine runs one stable workload for the whole recording, but the workloads are not labelled. The same process chain can be normal on one kind of machine and suspicious on another.

**Your task:**

1. **Group** the machines by how they behave. The number of groups is not given: choose it and justify your choice.
2. **Learn** what is normal for each group from the reference data.
3. **Score** every exec event in the evaluation data against its own group's normal behaviour, taking parent–child relationships and deeper ancestry into account.
4. **Compare** your method with the same method fitted with all machines treated as one group.

The data is synthetic and loosely modelled on Linux runtime telemetry. It is not a recording of real hosts. Commands and arguments are illustrative; do not execute them. Use only the files in `dataset.zip`.

## The data

| File | Period (UTC) | Contents | Events | Exec events |
|---|---|---|---|---|
| `reference.events.jsonl` | Nov 1–7, 2026 | Normal activity only | 212,490 | 70,830 |
| `development.events.jsonl` | Nov 8–9, 2026 | Unlabelled mix of normal and anomalous activity | 60,816 | 20,272 |
| `evaluation.events.jsonl` | Nov 10–12, 2026 | Unlabelled mix of normal and anomalous activity | 91,062 | 30,354 |
| `initial_processes.json` | Before Nov 1 | The processes already running when recording starts: 5 per machine, 150 in total | – | – |
| `manifest.json` | – | Dataset metadata: format version, machine count, partition dates, timestamp unit, and the event type to score (`exec`) | – | – |

All files are in `dataset.zip`; unzip it first. Every file covers all 30 machines. Each `.jsonl` file is plain text with one JSON event per line, sorted by timestamp and then event ID.

### How to use each period

* **Reference:** fit everything here: machine groups, model parameters and the alert threshold. Use it in this order:
  1. Learn the machine groups. You may use all 7 days for this.
  2. Fit your model on the earlier days, and hold back the last days (for example Nov 6–7) to calibrate and check the threshold. There is no separate holdout file.
  3. You may then refit the model on all 7 days, keeping the same threshold rule.
* **Development:** explore it freely and use it to compare design choices. It contains anomalies, so don't treat it as clean training data.
* **Evaluation:** produce your final scores on it, and use the results to explain your findings.

### Event fields

| Field | Meaning |
|---|---|
| `event_id` | Unique record ID |
| `timestamp_us` | Event time, as integer Unix microseconds (UTC) |
| `machine_id` | Machine identity |
| `boot_id` | Boot identity (one boot per machine) |
| `event_type` | `fork`, `exec` or `exit` |
| `process_key` | Process identity, unique within a machine |
| `parent_process_key` | The parent's `process_key`; it appears in an earlier event or in `initial_processes.json` |
| `host_pid`, `host_ppid` | Process ID and parent process ID on the host |
| `process_start_us` | When the process was born |
| `executable` | Executable path at this event |
| `argv` | Command-line arguments, as a list |
| `uid` | User ID. Simplified in this synthetic data: user changes between parent and child are not modelled, so a child's `uid` can differ from its parent's (for example root `sshd` → user 1000) without meaning anything. |

Each new process has three events:
1. **fork:** the process is created. It still runs its parent's executable.
2. **exec:** it switches to its own executable. **These are the events you score.**
3. **exit:** it ends.

### Initial processes

`initial_processes.json` is a JSON array, not JSON lines. Each record has 9 fields:
* `machine_id`, `boot_id`, `process_key`, `parent_process_key`, `host_pid`, `host_ppid`, `process_start_us`, `executable`, `uid`.
* It has no `event_id`, `event_type`, `timestamp_us` or `argv`.

Each machine has one root process (`systemd`), marked by an empty `parent_process_key` and `host_ppid` 0. The initial processes stay alive for the whole recording and are the roots of every process tree.

Not every field carries useful signal. Finding out which ones do is part of the task.

### Loading example

```python
import json

with open("reference.events.jsonl") as f:
    for line in f:
        event = json.loads(line)
        if event["event_type"] == "exec":
            ...  # build features here
```

## Rules

* **No future information.** When scoring development or evaluation, an event's score may use the reference period plus events at or before its own timestamp. It may not use its later children, how long it lives, or any later event. (Fitting on the reference period may use all reference events.)
* **No identifiers as features.** Don't use machine IDs, boot IDs, process keys, event IDs or PID values as behavioural features. You may use them to join records, look up a machine's group and write outputs.
* **Frozen model.** Learn the groups and fit the model on the reference period, and keep both fixed for your main result. While scoring, keep updating the process tree (which processes exist, their parents and current executables); that is required, not learning. If you also try updating model parameters during development or evaluation, report it separately.
* **Justified threshold.** Choose an alert threshold and explain it. Don't assume that a fixed percentage of events is abnormal.

## What to submit

* Runnable code, with instructions to reproduce your results.
* `machine_groups.csv`, with columns `machine_id,group_id`: one row per machine (30 rows).
* `event_scores.csv`, with columns `event_id,anomaly_score,is_alert,reason`:
  * one row for every evaluation exec event (30,354 rows, each `event_id` exactly once);
  * `anomaly_score` is a finite number, and a higher score means more anomalous;
  * `is_alert` is `true` or `false`;
  * `reason` is a short human-readable explanation.
* `baseline_scores.csv`: the same format, produced by the single-group baseline.
* A short report covering:
  * how you chose the number of groups and the grouping, and what distinguishes the groups;
  * your method and threshold;
  * the comparison with the single-group baseline (see below);
  * your top findings, explained through process ancestry and peer machines;
  * suspected false positives and limitations.

**Comparing with the baseline.** Development and evaluation have no labels, so you cannot count true or false positives there. Compare the two methods on label-free evidence instead:
* false alerts on the held-back clean reference days;
* alert counts on development and evaluation;
* how much the two methods' alerts overlap;
* concrete examples whose score changes because of grouping.

Calibrate both methods' thresholds with the same procedure. Call alerts that look benign *suspected* false positives, since they can't be confirmed without labels.

Plan for about six hours. A well-reasoned statistical approach is enough.
"""

---

## This is its reply. The instructions:

Speaking as the team lead on the other side of the interview table: **my team is all security researchers, and you would be our first ML person.** That shapes everything I’m going to look for when you defend this.

I don’t care whether you used AI to write 90% of the Python — in fact, if they told you ~2 hours for a 6-hour-scoped assignment, they *expect* you to lean hard on AI for execution. What I *will* test in the defense is:
1. **Did you drive the AI, or did the AI drive you?** If you hand the README to Antigravity and say "solve it," you’ll get a generic pipeline you can’t defend when I push on a single design choice.
2. **Can you bridge ML rigor and security intuition?** My researchers don't want a black-box neural network that spits out `score = 0.94`. They want principled, explainable anomaly detection where you actually looked at the process trees, respected telemetry quirks, avoided data leakage, and can talk like a partner about false positives.

Here is how I would approach Gemini and Antigravity to nail both the build and the defense.

---

### 1. Pre-Antigravity: Should you run Gemini Deep Research (or anything else)?

**Skip Gemini Deep Research.** Here’s why:
* **Wrong altitude for a 2-hour window:** Deep Research will burn 10–15 minutes and hand you a survey of academic provenance-graph papers (GNNs, ShadeWatcher, Kairos, etc.). The README explicitly tells you *"A well-reasoned statistical approach is enough"* on 30 synthetic hosts. Over-engineering is a red flag for a first ML hire.
* **Solution-first bias:** Reading papers before inspecting synthetic data makes you try to shoehorn a complex method onto data whose actual structure you haven't seen yet. You want the **data** to dictate the model, not a literature review.

**What *is* worth 10 minutes before opening Antigravity:**
1. **Read the README like a lawyer and extract a "Hard Constraints & Traps" list.** There are several subtle landmines in this prompt that an autopilot AI routinely violates:
   * *Strict causality* (no future events, no process lifetime/exit info, no vocabulary/IDF/normalization fitted on dev/eval).
   * *No identifiers as features* (watch out for leaking PIDs/keys indirectly).
   * *Frozen model, live process tree* (stateful tracking from `initial_processes.json` through `fork` → `exec` → `exit`, including checking how trees carry across file boundaries).
   * *"Not every field carries useful signal"* (e.g., the explicit hint about `uid`) — blindly feeding every column into a model fails a quiet test in the assignment.
   * *Thresholding:* "Don't assume a fixed percentage of events is abnormal," calibrated on held-back clean reference days, using the **exact same procedure** for the single-group baseline.
2. **Optional 5-minute sparring in regular Gemini chat (not Deep Research):** Paste only the README and brainstorm *questions to ask the data* and 2–3 statistical modeling families + label-free calibration ideas. Treat it purely as a warm-up so you enter Antigravity with your own mental map.

---

### 2. How to Work with Antigravity (Co-Deciding, Not Delegating)

The biggest mistake candidates make with agentic IDEs is letting the agent jump straight to architecture and code. Instead, **treat Antigravity as a super-fast junior ML engineer + data analyst while you stay the Staff ML Lead.**

#### Set an explicit operating contract in your first prompt
Tell Antigravity upfront:
> *"Do not design or implement the solution yet. We will work in gated phases: (1) Data Audit & EDA, (2) Modeling & Calibration Decisions, (3) Implementation & Rule-Verification Tests, (4) Alert Triage & Report. At the end of each phase, stop, show me quantitative evidence and concrete options with trade-offs, and wait for my decision."*

In Antigravity, using `/plan` before writing pipeline code (and `/grill-me` when you want it to challenge your design choices) works great for enforcing this discipline.

---

#### Phase 1: Evidence-First EDA (~25–30 min) — *Let the data surprise you*
Use Antigravity to write quick, disposable inspection scripts that answer **your** hypotheses before choosing any algorithm:
* **Lifecycle & tree integrity:** Verify `initial_processes.json` linkage, `fork`→`exec`→`exit` ordering, orphan rates, and whether processes born in `reference` or `development` spawn children in `evaluation` (a classic edge case in causal streaming replay).
* **Field-by-field signal audit:** Remember the README's hint. Have Antigravity summarize distributions and mutual information/variation across machines for `executable`, `parent_executable`, deeper ancestry paths, `argv` patterns (flags vs. volatile tokens like paths/IPs/IDs), `uid`, and temporal cadence. You should personally inspect real raw event samples.
* **Natural cluster structure:** Don't ask Antigravity to "pick K." Ask it to compute pairwise machine similarities across *multiple* behavioral views (e.g., executable distributions, parent–child edge distributions, deeper chains) and show you similarity matrices, dendrograms, and stability metrics (e.g., do the same groups appear if you cluster on days 1–3 vs. days 4–7?).
* **Why this wins the defense:** When I ask *"Why 4 groups and not 5?"* or *"Why didn't you use `uid`?"*, you won't recite textbook theory — you'll cite specific facts you observed in the telemetry.

#### Phase 2: Co-Design by Forcing Trade-Offs (~15–20 min)
Never ask *"What's the best way to score exec events?"* That makes the AI pick one default and hide the alternatives. Instead, ask it to **steelman 2–3 distinct statistical approaches** across each core decision and debate them with it:
1. **Grouping:** Representation (unigrams vs. parent-child edges vs. TF-IDF / Jensen-Shannon / cosine) + clustering method + how you'll *validate* K without labels (silhouette/eigengap + cross-day stability + human-interpretable workload personas).
2. **Normal-behavior model & ancestry:** How to score `exec` using parent–child *and* deeper ancestry (e.g., Markov / variable-order ancestry backoff / smoothed conditional surprisal $-\log P$) and how to incorporate `argv` or temporal signals cleanly without over-flagging benign unseen arguments. Push Antigravity on **decomposability**: can each alert's score cleanly break down into a human-readable `reason` my security researchers will immediately understand?
3. **Threshold calibration (where most candidates get tripped up):** Debate principled label-free thresholding on the held-back clean days (Nov 6–7) — e.g., controlling an operational false-alert budget (alerts per machine-day) via empirical tail / conformal p-values / extreme-value margin, checking per-group score calibration (so one naturally noisier workload doesn't dominate alerts), and ensuring the **exact same rule** transfers cleanly to the single-group baseline.
4. **Red-team your own design:** Explicitly prompt Antigravity: *"Assume you're a strict reviewer looking for subtle rule violations — future-info leakage, identifier leakage, dev-set overfitting, or unfair baseline comparison. Critique our chosen design before we code."*

#### Phase 3: Clean Build + Automated Invariant Tests (~35–40 min)
Let Antigravity do the heavy lifting on modular, reproducible code — and immediately have it write **automated verification tests for the assignment rules**. As a hiring lead, seeing these tests tells me you think like a production ML engineer, not a notebook tinkerer:
* **Output contract checks:** Exact row counts (30 machines, 30,354 unique eval `event_id`s), finite scores, valid booleans, non-empty `reason`s.
* **Strict causality test:** Score a truncated prefix of evaluation up to timestamp $t$ and assert that event $t$'s score is *identical* to scoring the full file.
* **Identifier-invariance test:** Randomly permute `machine_id`, `process_key`, `event_id`, `host_pid`, `host_ppid` (preserving joins and group mapping) and assert scores do not change.
* **Frozen-model check:** Confirm zero parameter updates happen during dev/eval scoring.

#### Phase 4: Security-Analyst Triage & Storytelling (~30 min)
This is where you separate yourself from 90% of candidates who stop once the CSVs are generated. Have Antigravity generate a **human-readable triage dossier** for *you* to review:
* **Top alerts in dev and eval**, printed as full readable process ancestry chains (`systemd -> ... -> parent -> child [argv]`) alongside what peer machines in that same group *normally* do.
* **Baseline vs. Grouped diff table:** Concrete events where grouping *surfaced* a stealthy anomaly ("normal on workload A, rare on workload B") and concrete events where grouping *suppressed* a baseline false positive.
* **Every false alert on clean holdout days (Nov 6–7):** Inspect them directly so you understand your model's failure modes.
* **Suspected false positives in eval:** Identify alerts that look operationally benign (e.g., rare periodic maintenance or benign `argv` drift) — noting honestly that they are *suspected*, since there are no labels.

**For the report:** Write the outline and key conclusions *yourself* in bullet points based on what you saw in the triage dossier, then let Antigravity help polish clarity, tables, and figures. Never put a claim, number, or security interpretation in the report that you didn't personally verify against raw events.

---

### 3. One Final Trick Before the Interview (15 min)

Once your code and report are done (or the night before the defense), open a fresh Antigravity or Gemini session, feed it your report + core code + README, and prompt it:
> *"Act as a skeptical security research team lead interviewing me for the team's first ML role. Grill me with 10 tough, specific follow-up questions about my grouping choice, threshold calibration, edge cases, potential leakage, and suspected false positives — and push back when my answers are vague."*

If you can comfortably answer those pushbacks without reaching for the AI, you won't just look smart — you'll look like the exact senior ML partner a team of security researchers wants to hire.
