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
