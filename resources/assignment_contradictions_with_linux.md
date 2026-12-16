# Assignment Contradictions With Linux

**Important: This is a list of contradictions between the content of assignment.md file and the linux operating system. A rule for the readers: The assignment.md is always the one that you should go according to. But - if you encounter such a contradiction (whether written here or not), you should report it in your reply.**

* **Checking `host_pid`/`host_ppid` for signal (Direct conflict):** I suggested checking whether `host_pid` wraps around to confirm if `host_pid` and `host_ppid` are "pure noise." The assignment explicitly bans PID values as behavioral features under **No identifiers as features**, so you should not evaluate them as features at all.

* **Propagating scores across chains (Rule-violation risk):** I suggested "propagating or contextualizing ancestry scores" if anomalies occur in multi-step subtrees. Propagating scores *downward* (scoring a child using its past ancestors) is valid, but propagating scores *upward* (re-scoring a parent based on its later children) violates the **No future information** rule.

* **Multiple `exec`s per process and `fork`-without-`exec` (Already answered):** I suggested checking whether a single `process_key` emits multiple `exec` events or forks without calling `exec`. The assignment already states that each new process has three events (`fork`, `exec`, `exit`), and the data table shows total events are exactly 3x `exec` events in every file (`212,490 / 70,830`, `60,816 / 20,272`, and `91,062 / 30,354`).

* **Parent-before-child ordering (Already answered):** I suggested verifying whether sorting by `(timestamp_us, event_id)` guarantees parents appear before children. The assignment already guarantees both: every `.jsonl` file is pre-sorted by timestamp then event ID, and `parent_process_key` always appears in an earlier event or in `initial_processes.json`.