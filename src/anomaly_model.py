"""Chain-Rule Tree Surprisal anomaly detector with recursive Dirichlet backoff.

Strict identifier-leakage boundary:
  The model class `ChainRuleTreeScorer` accepts ONLY `(group_id, ancestry_path,
  parent_is_initial)` during fitting and `(group_id, ancestry_path)` during
  scoring. It never receives `machine_id`, `event_id`, `process_key`,
  `parent_process_key`, `boot_id`, `host_pid`, or `host_ppid`.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import assert_no_forbidden_features, utc_date_to_us

DEFAULT_CALIBRATION_CUTOFF_US: int = utc_date_to_us(2026, 11, 6)
DEFAULT_BETA: float = 1.0
DEFAULT_MARGIN_BITS: float = 2.0


def _short_exe(exe: str) -> str:
    return exe.rsplit("/", 1)[-1]


def _short_chain(chain: tuple[str, ...]) -> str:
    return "->".join(_short_exe(x) for x in chain)


class ChainRuleTreeScorer:
    """Group-aware chain-rule process-ancestry surprisal model (in bits).

    For an exec event with ancestry (e_0, e_1, ..., e_d) on a machine in group g:
        S_g = sum_{t=1..d} -log2 P_g(e_t | e_0, ..., e_{t-1})

    where conditional probabilities use recursive Dirichlet backoff (beta > 0):
        P_g(x | c) = (count_g(c, x) + beta * P_g(x | c[1:])) / (total_g(c) + beta)
    with base case (empty context):
        P_g(x | ()) = (count_g((), x) + beta / V) / (total_g(()) + beta)
    and V = |training_vocabulary| + 1 (reserving 1 slot for <UNSEEN>).
    """

    def __init__(self, beta: float = 1.0) -> None:
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}")
        self.beta = float(beta)
        self._ctx_counts: dict[int, dict[tuple[str, ...], Counter[str]]] = {}
        self._ctx_totals: dict[int, dict[tuple[str, ...], int]] = {}
        self._path_counts: dict[int, Counter[tuple[str, ...]]] = {}
        self._global_edges: set[tuple[str, str]] = set()
        self._group_labels: dict[int, str] = {}
        self._vocab_size: int = 1
        self._thresholds: dict[int, float] = {}
        self._is_fitted: bool = False

    def _record_transition(
        self,
        group_id: int,
        full_context: tuple[str, ...],
        target: str,
    ) -> None:
        """Record transition target under full_context and all its suffixes down to ()."""
        ctx_counts = self._ctx_counts[group_id]
        ctx_totals = self._ctx_totals[group_id]
        for start in range(len(full_context) + 1):
            suffix = full_context[start:]
            ctx_counts[suffix][target] += 1
            ctx_totals[suffix] += 1

    def fit(
        self,
        group_ids: Iterable[int],
        ancestry_paths: Iterable[tuple[str, ...]],
        parent_is_initial: Iterable[bool],
    ) -> "ChainRuleTreeScorer":
        """Fit per-group transition tables strictly on reference training events."""
        self._ctx_counts = defaultdict(lambda: defaultdict(Counter))
        self._ctx_totals = defaultdict(lambda: defaultdict(int))
        self._path_counts = defaultdict(Counter)
        self._global_edges = set()
        vocab: set[str] = set()

        for g_raw, path, p_init in zip(group_ids, ancestry_paths, parent_is_initial):
            g = int(g_raw)
            if len(path) < 2:
                raise ValueError(f"Expected ancestry_path length >= 2, got {path!r}")
            vocab.update(path)
            self._path_counts[g][path] += 1
            for t in range(1, len(path)):
                self._global_edges.add((path[t - 1], path[t]))

            # Record the exec event's own transition (e_0..e_{d-1}) -> e_d.
            self._record_transition(g, path[:-1], path[-1])

            # If this exec is a direct child of an initial daemon (depth == 2,
            # e.g. systemd -> cron -> sh), record the root-daemon entry
            # (systemd,) -> cron once per root job so hop t=1 is properly modeled.
            if p_init and len(path) == 3:
                self._record_transition(g, (path[0],), path[1])

        self._vocab_size = len(vocab) + 1  # +1 for <UNSEEN>
        # Freeze defaultdicts into plain dicts so scoring can never mutate model state.
        self._ctx_counts = {
            g: {ctx: Counter(cnts) for ctx, cnts in cmap.items()}
            for g, cmap in self._ctx_counts.items()
        }
        self._ctx_totals = {
            g: dict(tmap) for g, tmap in self._ctx_totals.items()
        }
        self._path_counts = {g: Counter(pc) for g, pc in self._path_counts.items()}
        self._group_labels = self._infer_group_labels()
        self._is_fitted = True
        return self

    def _infer_group_labels(self) -> dict[int, str]:
        """Assign clean human-readable labels strictly from each group's reference paths."""
        if len(self._path_counts) == 1:
            only_g = next(iter(self._path_counts))
            return {only_g: "single-group baseline (K=1)"}

        labels: dict[int, str] = {}
        for g, pc in sorted(self._path_counts.items()):
            top_path = pc.most_common(1)[0][0]
            joined = " -> ".join(top_path)
            if "/cron" in joined:
                labels[g] = f"group {g} (Cron/ETL)"
            elif "/node" in joined or "/convert" in joined or "/python3 -> /usr/bin/sh" in joined:
                labels[g] = f"group {g} (App/Media)"
            elif "/bash -> /usr/bin/git" in joined or "/make" in joined:
                labels[g] = f"group {g} (Build/CI)"
            else:
                labels[g] = f"group {g}"
        return labels

    def conditional_prob(
        self,
        group_id: int,
        context: tuple[str, ...],
        target: str,
    ) -> float:
        """Compute recursive Dirichlet backoff probability P_g(target | context)."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before scoring")
        g = int(group_id)
        ctx_counts = self._ctx_counts[g]
        ctx_totals = self._ctx_totals[g]

        # Base case: empty context ()
        base_total = ctx_totals.get((), 0)
        base_count = ctx_counts.get((), Counter()).get(target, 0)
        prob = (base_count + self.beta / self._vocab_size) / (base_total + self.beta)

        # Build up from shortest suffix (length 1) to full context
        for length in range(1, len(context) + 1):
            suffix = context[len(context) - length :]
            tot = ctx_totals.get(suffix, 0)
            if tot > 0:
                cnt = ctx_counts[suffix].get(target, 0)
                prob = (cnt + self.beta * prob) / (tot + self.beta)
            # If tot == 0, (0 + beta * prob) / (0 + beta) == prob exactly.
        return prob

    def score_ancestry(
        self,
        group_id: int,
        ancestry_path: tuple[str, ...],
        *,
        threshold: float | None = None,
    ) -> tuple[float, bool, str]:
        """Score one exec event's ancestry path and produce a human-readable reason.

        Returns (anomaly_score_bits, is_alert, reason).
        """
        g = int(group_id)
        hop_details: list[tuple[tuple[str, ...], str, float, int, int]] = []
        total_bits = 0.0

        for t in range(1, len(ancestry_path)):
            ctx = ancestry_path[:t]
            target = ancestry_path[t]
            p = self.conditional_prob(g, ctx, target)
            bits = -math.log2(p)
            total_bits += bits
            ctx_tot = self._ctx_totals[g].get(ctx, 0)
            ctx_cnt = self._ctx_counts[g].get(ctx, Counter()).get(target, 0)
            hop_details.append((ctx, target, bits, ctx_cnt, ctx_tot))

        thr = threshold if threshold is not None else self._thresholds.get(g)
        is_alert = bool(thr is not None and total_bits > thr)

        # Pick highest-surprisal hop for explanation
        worst_ctx, worst_target, worst_bits, worst_cnt, worst_tot = max(
            hop_details, key=lambda item: item[2]
        )
        path_cnt = self._path_counts[g].get(ancestry_path, 0)
        g_label = self._group_labels.get(g, f"group {g}")

        if is_alert:
            other_groups = [
                og
                for og, pc in sorted(self._path_counts.items())
                if og != g and pc.get(ancestry_path, 0) > 0
            ]
            unseen_1hop = [
                item
                for item in hop_details
                if (item[0][-1], item[1]) not in self._global_edges
            ]

            if path_cnt == 0 and other_groups:
                other_desc = ", ".join(
                    self._group_labels.get(og, f"group {og}") for og in other_groups
                )
                reason = (
                    f"Cross-group anomaly in {g_label}: {_short_chain(ancestry_path)} "
                    f"is unseen here (normal in {other_desc}; score={total_bits:.2f}b)"
                )
            elif path_cnt == 0 and unseen_1hop:
                u_ctx, u_target, _, _, u_tot = max(unseen_1hop, key=lambda item: item[2])
                p_short = _short_exe(u_ctx[-1])
                c_short = _short_exe(u_target)
                if u_tot > 0:
                    normal_kids = [
                        _short_exe(k)
                        for k, _ in self._ctx_counts[g][u_ctx].most_common(4)
                    ]
                    peer_note = f"{g_label} peers under {_short_chain(u_ctx)} run: {', '.join(normal_kids)}"
                else:
                    peer_note = f"prefix {_short_chain(u_ctx)} unseen in {g_label}"
                reason = (
                    f"Globally unseen parent->child {p_short}->{c_short} in "
                    f"{_short_chain(ancestry_path)} ({peer_note}; score={total_bits:.2f}b)"
                )
            elif path_cnt == 0:
                p_short = _short_exe(worst_ctx[-1])
                c_short = _short_exe(worst_target)
                if worst_tot > 0:
                    normal_kids = [
                        _short_exe(k)
                        for k, _ in self._ctx_counts[g][worst_ctx].most_common(4)
                    ]
                    peer_note = (
                        f"{p_short}->{c_short} exists elsewhere, but "
                        f"{_short_chain(worst_ctx)} only runs: {', '.join(normal_kids)}"
                    )
                else:
                    peer_note = f"prefix {_short_chain(worst_ctx)} unseen in {g_label}"
                reason = (
                    f"Globally unseen deeper ancestry {_short_chain(worst_ctx)} -> {c_short} "
                    f"in {g_label} ({peer_note}; score={total_bits:.2f}b)"
                )
            else:
                reason = (
                    f"Rare transition {_short_chain(worst_ctx)} -> {_short_exe(worst_target)} "
                    f"in {g_label} (seen {worst_cnt}/{worst_tot} in ref; score={total_bits:.2f}b)"
                )
        else:
            reason = (
                f"Normal for {g_label}: {_short_chain(ancestry_path)} "
                f"(seen {path_cnt}x in ref; score={total_bits:.2f}b)"
            )

        return total_bits, is_alert, reason

    def calibrate_thresholds(
        self,
        group_ids: Iterable[int],
        ancestry_paths: Iterable[tuple[str, ...]],
        *,
        margin_bits: float = 2.0,
    ) -> dict[int, float]:
        """Calibrate per-group alert threshold tau_g = max(clean_holdout_scores_g) + margin_bits."""
        by_group_max: dict[int, float] = {}
        for g_raw, path in zip(group_ids, ancestry_paths):
            g = int(g_raw)
            score, _, _ = self.score_ancestry(g, path, threshold=None)
            if g not in by_group_max or score > by_group_max[g]:
                by_group_max[g] = score

        self._thresholds = {g: mx + margin_bits for g, mx in by_group_max.items()}
        return dict(self._thresholds)

    @property
    def thresholds(self) -> dict[int, float]:
        return dict(self._thresholds)


def score_exec_dataframe(
    scorer: ChainRuleTreeScorer,
    exec_df: pd.DataFrame,
    machine_to_group: Mapping[str, int],
) -> pd.DataFrame:
    """Score an enriched exec DataFrame (indexed by event_id) using frozen group mappings.

    Returns a DataFrame with exact deliverable columns:
      ['event_id', 'anomaly_score', 'is_alert', 'reason']
    """
    assert_no_forbidden_features(["ancestry_path"])

    # Cache (group_id, ancestry_path) -> (score, is_alert, reason) since scoring is
    # a pure deterministic function of (group_id, ancestry_path) with zero mutable state.
    cache: dict[tuple[int, tuple[str, ...]], tuple[float, bool, str]] = {}

    event_ids: list[str] = []
    scores: list[float] = []
    alerts: list[bool] = []
    reasons: list[str] = []

    for event_id, machine_id, path in zip(
        exec_df.index,
        exec_df["machine_id"],
        exec_df["ancestry_path"],
    ):
        g = int(machine_to_group[machine_id])
        key = (g, path)
        res = cache.get(key)
        if res is None:
            res = scorer.score_ancestry(g, path)
            cache[key] = res
        event_ids.append(event_id)
        scores.append(res[0])
        alerts.append(res[1])
        reasons.append(res[2])

    return pd.DataFrame(
        {
            "event_id": event_ids,
            "anomaly_score": scores,
            "is_alert": alerts,
            "reason": reasons,
        }
    )


def fit_and_calibrate_scorer(
    reference_exec_df: pd.DataFrame,
    machine_to_group: Mapping[str, int],
    *,
    cutoff_us: int = DEFAULT_CALIBRATION_CUTOFF_US,
    beta: float = DEFAULT_BETA,
    margin_bits: float = DEFAULT_MARGIN_BITS,
    refit_all_reference: bool = True,
) -> tuple[ChainRuleTreeScorer, dict[str, object]]:
    """Follow assignment.md's exact reference workflow:

    1. Fit on earlier reference days (timestamp_us < cutoff_us, i.e. Nov 1-5).
    2. Calibrate per-group thresholds tau_g = max(holdout_g) + margin_bits on
       held-back clean days (timestamp_us >= cutoff_us, i.e. Nov 6-7) and record
       clean holdout false alerts.
    3. Optionally refit transition counts on all 7 reference days (Nov 1-7)
       while keeping the exact calibrated thresholds fixed.
    """
    assert_no_forbidden_features(["ancestry_path"])

    fit_df = reference_exec_df[reference_exec_df["timestamp_us"] < cutoff_us]
    cal_df = reference_exec_df[reference_exec_df["timestamp_us"] >= cutoff_us]

    scorer = ChainRuleTreeScorer(beta=beta)
    scorer.fit(
        (machine_to_group[m] for m in fit_df["machine_id"]),
        fit_df["ancestry_path"],
        fit_df["parent_is_initial"],
    )
    thresholds = scorer.calibrate_thresholds(
        (machine_to_group[m] for m in cal_df["machine_id"]),
        cal_df["ancestry_path"],
        margin_bits=margin_bits,
    )

    holdout_scored = score_exec_dataframe(scorer, cal_df, machine_to_group)
    holdout_false_alerts = int(holdout_scored["is_alert"].sum())
    holdout_max_by_group = {
        g: round(thr - margin_bits, 6) for g, thr in sorted(thresholds.items())
    }

    if refit_all_reference:
        final_scorer = ChainRuleTreeScorer(beta=beta)
        final_scorer.fit(
            (machine_to_group[m] for m in reference_exec_df["machine_id"]),
            reference_exec_df["ancestry_path"],
            reference_exec_df["parent_is_initial"],
        )
        final_scorer._thresholds = dict(thresholds)
        scorer = final_scorer

    summary: dict[str, object] = {
        "fit_events": len(fit_df),
        "holdout_events": len(cal_df),
        "holdout_false_alerts": holdout_false_alerts,
        "holdout_max_bits_by_group": holdout_max_by_group,
        "thresholds_by_group": {g: round(t, 6) for g, t in sorted(thresholds.items())},
        "margin_bits": margin_bits,
        "beta": beta,
        "refit_all_reference": refit_all_reference,
    }
    return scorer, summary


def save_event_scores(
    scores_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Validate deliverable schema and save event_scores.csv / baseline_scores.csv.

    Enforces exact columns ['event_id', 'anomaly_score', 'is_alert', 'reason'],
    unique event_ids, finite scores, lowercase 'true'/'false' booleans, and
    non-empty reasons.
    """
    expected_cols = ["event_id", "anomaly_score", "is_alert", "reason"]
    if list(scores_df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(scores_df.columns)}")
    if scores_df["event_id"].isna().any() or scores_df["event_id"].nunique() != len(scores_df):
        raise ValueError("event_id must be non-null and unique")

    score_vals = scores_df["anomaly_score"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(score_vals)):
        raise ValueError("anomaly_score contains non-finite values")

    reasons = scores_df["reason"].astype(str)
    if (reasons.str.strip() == "").any() or scores_df["reason"].isna().any():
        raise ValueError("reason must be non-empty for every row")

    out_df = pd.DataFrame(
        {
            "event_id": scores_df["event_id"].astype(str),
            "anomaly_score": score_vals,
            "is_alert": ["true" if bool(v) else "false" for v in scores_df["is_alert"]],
            "reason": reasons,
        }
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out, index=False, float_format="%.6f")
    return out
