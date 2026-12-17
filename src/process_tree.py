"""Causal live process-tree reconstruction and per-machine behavioral tree summaries."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_MARKER = "<ROOT>"


def enrich_exec_events(
    initial_processes_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> pd.DataFrame:
    """Replay events causally and enrich every `exec` event with its process ancestry.

    Uses only initial_processes_df plus events at or before each event's timestamp
    (no future information). Returns a DataFrame indexed by `event_id` containing
    only `exec` rows with added columns:
      - parent_executable: immediate parent's executable at the time of exec
      - grandparent_executable: grandparent's executable (or '<ROOT>' if depth == 1)
      - ancestry_path: tuple of full executable paths from root ('/usr/bin/systemd') to self
      - depth: distance from root (1 = direct child of systemd)
    """
    # Live process table keyed by (machine_id, process_key) -> (parent_process_key, executable)
    live_procs: dict[tuple[str, str], tuple[str, str]] = {}
    initial_keys: set[tuple[str, str]] = set()
    for row in initial_processes_df.itertuples(index=False):
        key = (row.machine_id, row.process_key)
        live_procs[key] = (row.parent_process_key, row.executable)
        initial_keys.add(key)

    event_ids: list[str] = []
    timestamps: list[int] = []
    machines: list[str] = []
    executables: list[str] = []
    parent_executables: list[str] = []
    grandparent_executables: list[str] = []
    ancestry_paths: list[tuple[str, ...]] = []
    depths: list[int] = []
    parent_is_initial: list[bool] = []

    for row in events_df.itertuples(index=True):
        m = row.machine_id
        pk = (m, row.process_key)
        ppk_str = row.parent_process_key
        et = row.event_type

        if et == "fork":
            if (m, ppk_str) not in live_procs:
                raise KeyError(
                    f"Missing live parent {ppk_str!r} on machine {m!r} at fork {row.Index!r}"
                )
            live_procs[pk] = (ppk_str, row.executable)
        elif et == "exec":
            if pk not in live_procs:
                raise KeyError(
                    f"Exec before fork for process {row.process_key!r} on machine {m!r}"
                )
            # Update process's current executable before any children can read it.
            live_procs[pk] = (ppk_str, row.executable)

            # Walk ancestors strictly from live process state.
            chain = [row.executable]
            cur_ppk = ppk_str
            while cur_ppk != "":
                parent_node = live_procs.get((m, cur_ppk))
                if parent_node is None:
                    raise KeyError(
                        f"Broken ancestry at {cur_ppk!r} on machine {m!r} for event {row.Index!r}"
                    )
                next_ppk, cur_exe = parent_node
                chain.append(cur_exe)
                cur_ppk = next_ppk

            chain.reverse()
            ancestry = tuple(chain)

            event_ids.append(row.Index)
            timestamps.append(row.timestamp_us)
            machines.append(m)
            executables.append(row.executable)
            parent_executables.append(ancestry[-2])
            grandparent_executables.append(
                ancestry[-3] if len(ancestry) >= 3 else ROOT_MARKER
            )
            ancestry_paths.append(ancestry)
            depths.append(len(ancestry) - 1)
            parent_is_initial.append((m, ppk_str) in initial_keys)
        elif et == "exit":
            live_procs.pop(pk, None)
        else:
            raise ValueError(f"Unexpected event_type: {et!r}")

    df = pd.DataFrame(
        {
            "event_id": event_ids,
            "timestamp_us": timestamps,
            "machine_id": machines,
            "executable": executables,
            "parent_executable": parent_executables,
            "grandparent_executable": grandparent_executables,
            "ancestry_path": ancestry_paths,
            "depth": depths,
            "parent_is_initial": parent_is_initial,
        }
    )
    df["timestamp_us"] = df["timestamp_us"].astype("int64")
    df["depth"] = df["depth"].astype("int64")
    df["parent_is_initial"] = df["parent_is_initial"].astype(bool)
    return df.set_index("event_id", verify_integrity=True)


def _new_node(*, is_initial: bool = False) -> dict[str, Any]:
    return {
        "exec_count": 0,
        "is_initial": is_initial,
        "children": {},
    }


def _sort_tree_nodes(node_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        exe: {
            "exec_count": data["exec_count"],
            "is_initial": data["is_initial"],
            "children": _sort_tree_nodes(data["children"]),
        }
        for exe, data in sorted(node_map.items())
    }


def build_machine_trees(
    initial_processes_df: pd.DataFrame,
    exec_events_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Build an aggregated executable-ancestry tree (trie) for each machine.

    Each machine's tree is rooted at its initial processes (e.g. '/usr/bin/systemd')
    and accumulates `exec_count` along every observed ancestry path.
    """
    # Seed each machine's tree with its initial process hierarchy.
    init_lookup: dict[tuple[str, str], tuple[str, str]] = {
        (row.machine_id, row.process_key): (row.parent_process_key, row.executable)
        for row in initial_processes_df.itertuples(index=False)
    }

    trees: dict[str, dict[str, Any]] = {}
    for m in sorted(initial_processes_df["machine_id"].unique()):
        trees[m] = {
            "total_exec_events": 0,
            "distinct_ancestry_paths": 0,
            "tree": {},
        }

    for (m, pk), (ppk, exe) in init_lookup.items():
        chain = [exe]
        cur = ppk
        while cur != "":
            cur, cur_exe = init_lookup[(m, cur)]
            chain.append(cur_exe)
        chain.reverse()

        cursor = trees[m]["tree"]
        for i, node_exe in enumerate(chain):
            if node_exe not in cursor:
                cursor[node_exe] = _new_node(is_initial=True)
            elif i == len(chain) - 1:
                cursor[node_exe]["is_initial"] = True
            cursor = cursor[node_exe]["children"]

    # Accumulate exec event counts per ancestry path.
    distinct_paths: dict[str, set[tuple[str, ...]]] = {m: set() for m in trees}
    for row in exec_events_df.itertuples(index=False):
        m = row.machine_id
        path: tuple[str, ...] = row.ancestry_path
        trees[m]["total_exec_events"] += 1
        distinct_paths[m].add(path)

        cursor = trees[m]["tree"]
        for i, node_exe in enumerate(path):
            if node_exe not in cursor:
                cursor[node_exe] = _new_node(is_initial=False)
            if i == len(path) - 1:
                cursor[node_exe]["exec_count"] += 1
            cursor = cursor[node_exe]["children"]

    for m, info in trees.items():
        info["distinct_ancestry_paths"] = len(distinct_paths[m])
        info["tree"] = _sort_tree_nodes(info["tree"])

    return trees


def save_machine_trees(
    trees: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save aggregated per-machine behavioral trees as pretty-printed JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(trees, f, indent=2)
        f.write("\n")
    return out
