"""Statistical aggregator and Experiment E2 report generator (docs/07 Phase F3).

Reads ``traces.jsonl`` (and optional ``run_manifest.json`` and
``e1_coverage_fr.json`` / ``e1_coverage_v2.json``) and produces dual machine/human artifacts:
- ``summary.json`` (strict RFC-8259 JSON, ``allow_nan=False``)
- ``summary.md`` (publication-ready tables without collapsing to a single scalar)

Statistical rigor guarantees:
1. Accounts for ``thinking_tokens`` inside total token consumption and ``H3``
   (``Tokens / Correct``), reporting ``input``, ``output``, ``thinking``, and
   ``total`` tokens explicitly.
2. Evaluates McNemar's exact paired test (``scipy.stats.binomtest``) at THREE
   transparent levels to prevent pseudoreplication:
   - ``task_level`` (PRIMARY): aggregated per unique ``task_id`` across
     repetitions via strict majority vote (``pass_rate > 0.5``), accompanied by
     a task-level paired pass-rate sign test.
   - ``by_repetition``: exact McNemar reported independently for each
     repetition ``rep = 1, 2, ...``.
   - ``pooled_pairs`` (SECONDARY / DESCRIPTIVE ONLY): pooled ``(rep, task_id)``
     pairs with an explicit pseudoreplication caveat when ``reps > 1``.
3. Computes deterministic cluster-bootstrap 95% CIs (``seed=2026``, ``B=2000``)
   resampled by unique ``task_id`` over ``Delta Acc_core`` (``Q2, Q4, Q5, Q6``).
4. Reports negative, null, or ``inf`` results honestly without makeup.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats

sys.dont_write_bytecode = True

FIELD_BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIELD_BENCH_DIR.parents[1]
DEFAULT_E1_COVERAGE_PATH = FIELD_BENCH_DIR / "results" / "e1_coverage_fr.json"

CORE_QUESTION_TYPES: Tuple[str, ...] = ("Q2", "Q4", "Q5", "Q6")
ALL_QUESTION_TYPES: Tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8")
FORMAL_ORACLE_SEALS: Tuple[str, ...] = (
    "PROVEN",
    "CERTIFIED_OPTIMAL",
    "INFEASIBLE_CERTIFIED",
    "SAMPLED_VERIFIED",
)
DEDUCTIVE_ORACLE_SEALS: frozenset[str] = frozenset(
    {"PROVEN", "CERTIFIED_OPTIMAL", "INFEASIBLE_CERTIFIED"}
)
_PRIMARY_SEAL_PRIORITY: Tuple[str, ...] = (
    "CERTIFIED_OPTIMAL",
    "INFEASIBLE_CERTIFIED",
    "PROVEN",
    "SAMPLED_VERIFIED",
)
H1_THRESHOLD_DELTA = 0.20  # +20 percentage points
H2_MAX_FC_RATE = 0.05  # <= 5.0% false confidence
H4_MIN_COVERAGE = 0.60  # >= 60.0% Sobol-certified coverage

__all__ = [
    "ALL_QUESTION_TYPES",
    "CORE_QUESTION_TYPES",
    "DEFAULT_E1_COVERAGE_PATH",
    "bootstrap_task_delta_ci",
    "build_e2_summary",
    "compute_mcnemar_exact",
    "compute_paired_mcnemar_suite",
    "generate_e2_report",
    "load_traces_jsonl",
    "record_total_tokens",
    "render_markdown_report",
]


def load_traces_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Loads trace records from a JSONL file."""
    records: List[Dict[str, Any]] = []
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if isinstance(obj, dict):
                records.append(obj)
    return records


def record_total_tokens(rec: Dict[str, Any]) -> int:
    """Returns total tokens consumed by a trace record, guaranteed to include ``thinking_tokens``."""
    tok_in = max(0, int(rec.get("tokens_input") or 0))
    tok_out = max(0, int(rec.get("tokens_output") or 0))
    tok_think = max(0, int(rec.get("tokens_thinking") or 0))
    tok_total = max(0, int(rec.get("tokens_total") or 0))
    return max(tok_total, tok_in + tok_out + tok_think)


def _is_passed(rec: Dict[str, Any]) -> bool:
    return str(rec.get("status") or "").strip().upper() == "PASSED"


def _score_val(rec: Dict[str, Any]) -> float:
    try:
        v = float(rec.get("score") or 0.0)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _rep_val(rec: Dict[str, Any]) -> int:
    try:
        return int(rec.get("rep", 1))
    except (TypeError, ValueError):
        return 1


def _mean_std_across_reps(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes mean accuracy and inter-repetition sample std across ``rep`` groups."""
    if not records:
        return {
            "mean": None,
            "std": None,
            "pass_rate": None,
            "n_records": 0,
            "n_passed": 0,
            "n_reps": 0,
            "per_rep_accuracy": {},
        }

    by_rep: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_rep[_rep_val(r)].append(r)

    rep_accs: Dict[str, float] = {}
    rep_vals: List[float] = []
    for rep in sorted(by_rep):
        items = by_rep[rep]
        acc = sum(_score_val(x) for x in items) / len(items)
        rep_accs[str(rep)] = round(acc, 6)
        rep_vals.append(acc)

    overall_mean = sum(_score_val(x) for x in records) / len(records)
    rep_std = statistics.stdev(rep_vals) if len(rep_vals) >= 2 else 0.0
    n_passed = sum(1 for x in records if _is_passed(x))
    return {
        "mean": round(overall_mean, 6),
        "std": round(rep_std, 6),
        "pass_rate": round(n_passed / len(records), 6),
        "n_records": len(records),
        "n_passed": n_passed,
        "n_reps": len(by_rep),
        "per_rep_accuracy": rep_accs,
    }


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=float), q)), 4)


def _extract_record_formal_seals(record: Dict[str, Any]) -> List[str]:
    """Returns canonical formal oracle seals observed on ``record`` (with legacy ``tool_trace`` fallback)."""
    raw_obs = record.get("oracle_seals_observed")
    found: set[str] = set()
    if isinstance(raw_obs, list):
        for item in raw_obs:
            if isinstance(item, str):
                norm = item.strip().upper()
                if norm in FORMAL_ORACLE_SEALS:
                    found.add(norm)
    else:
        for tc in record.get("tool_trace") or []:
            if not isinstance(tc, dict) or tc.get("category") != "mcp" or tc.get("is_error"):
                continue
            tc_seals = tc.get("formal_seals")
            if isinstance(tc_seals, list):
                for item in tc_seals:
                    if isinstance(item, str) and item.strip().upper() in FORMAL_ORACLE_SEALS:
                        found.add(item.strip().upper())
                continue
            preview = tc.get("output_preview")
            if isinstance(preview, str) and preview.lstrip().startswith("{"):
                try:
                    parsed_prev = json.loads(preview)
                except ValueError:
                    parsed_prev = None
                if isinstance(parsed_prev, dict):
                    for key in ("certificate_status", "seal", "status"):
                        v = parsed_prev.get(key)
                        if isinstance(v, str) and v.strip().upper() in FORMAL_ORACLE_SEALS:
                            found.add(v.strip().upper())
    return [s for s in FORMAL_ORACLE_SEALS if s in found]


def _aggregate_formal_certification(records: Sequence[Dict[str, Any]], n_passed: int) -> Dict[str, Any]:
    """Aggregates descriptive formal oracle seal backing metrics without affecting H1-H4."""
    n = len(records)
    seal_task_counts: Dict[str, int] = dict.fromkeys(FORMAL_ORACLE_SEALS, 0)
    primary_seal_counts: Dict[str, int] = {**dict.fromkeys(FORMAL_ORACLE_SEALS, 0), "NONE": 0}
    deductive_backed_count = 0
    formal_backed_count = 0
    correct_with_deductive_count = 0
    correct_with_formal_count = 0

    for r in records:
        seals = _extract_record_formal_seals(r)
        seal_set = set(seals)
        for s in seals:
            seal_task_counts[s] += 1
        primary = r.get("primary_oracle_seal")
        if not (isinstance(primary, str) and primary in FORMAL_ORACLE_SEALS):
            primary = next((s for s in _PRIMARY_SEAL_PRIORITY if s in seal_set), None)
        if primary is not None:
            primary_seal_counts[primary] += 1
        else:
            primary_seal_counts["NONE"] += 1

        has_deductive = bool(seal_set & DEDUCTIVE_ORACLE_SEALS)
        has_formal = bool(seal_set)
        if has_deductive:
            deductive_backed_count += 1
        if has_formal:
            formal_backed_count += 1
        if _is_passed(r):
            if has_deductive:
                correct_with_deductive_count += 1
            if has_formal:
                correct_with_formal_count += 1

    return {
        "is_descriptive_only": True,
        "seal_task_counts": seal_task_counts,
        "seal_task_rates": {s: round(seal_task_counts[s] / n, 6) for s in FORMAL_ORACLE_SEALS},
        "primary_seal_counts": primary_seal_counts,
        "deductive_backed_count": deductive_backed_count,
        "deductive_backed_rate": round(deductive_backed_count / n, 6),
        "formal_backed_count": formal_backed_count,
        "formal_backed_rate": round(formal_backed_count / n, 6),
        "correct_with_deductive_seal_count": correct_with_deductive_count,
        "correct_deductive_share": round(correct_with_deductive_count / n_passed, 6) if n_passed > 0 else None,
        "correct_with_formal_seal_count": correct_with_formal_count,
        "correct_formal_share": round(correct_with_formal_count / n_passed, 6) if n_passed > 0 else None,
    }


def _aggregate_arm_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes the complete disaggregated metric vector for a single experimental arm."""
    n = len(records)
    if n == 0:
        return {
            "n_records": 0,
            "n_unique_tasks": 0,
            "n_reps": 0,
            "global": _mean_std_across_reps([]),
            "public": _mean_std_across_reps([]),
            "sealed": _mean_std_across_reps([]),
            "core": _mean_std_across_reps([]),
            "by_category": {q: _mean_std_across_reps([]) for q in ALL_QUESTION_TYPES},
            "by_package": {},
            "operational": {},
        }

    pub_recs = [r for r in records if str(r.get("split", "")).lower() == "public"]
    seal_recs = [r for r in records if str(r.get("split", "")).lower() == "sealed"]
    core_recs = [r for r in records if str(r.get("question_type", "")).upper() in CORE_QUESTION_TYPES]

    by_category = {
        q: _mean_std_across_reps([r for r in records if str(r.get("question_type", "")).upper() == q])
        for q in ALL_QUESTION_TYPES
    }

    pkg_ids = sorted({str(r.get("repo_id", "unknown")) for r in records})
    by_package = {
        pkg: _mean_std_across_reps([r for r in records if str(r.get("repo_id", "")) == pkg])
        for pkg in pkg_ids
    }

    n_passed = sum(1 for r in records if _is_passed(r))
    fc_count = sum(1 for r in records if bool(r.get("false_confidence")))
    fc_rate = fc_count / n

    in_tokens = [max(0, int(r.get("tokens_input") or 0)) for r in records]
    out_tokens = [max(0, int(r.get("tokens_output") or 0)) for r in records]
    think_tokens = [max(0, int(r.get("tokens_thinking") or 0)) for r in records]
    tot_tokens = [record_total_tokens(r) for r in records]

    sum_in = sum(in_tokens)
    sum_out = sum(out_tokens)
    sum_think = sum(think_tokens)
    sum_tot = sum(tot_tokens)

    effective_cost: Optional[float]
    if n_passed > 0:
        effective_cost = round(sum_tot / n_passed, 2)
        effective_cost_is_inf = False
    else:
        effective_cost = None
        effective_cost_is_inf = True

    latencies = [float(r.get("latency_seconds") or 0.0) for r in records]
    base_calls = [max(0, int(r.get("base_tool_calls_count") or 0)) for r in records]
    mcp_calls = [max(0, int(r.get("mcp_tool_calls_count") or 0)) for r in records]
    total_calls = [
        max(int(r.get("tool_calls_count") or 0), b + m)
        for r, b, m in zip(records, base_calls, mcp_calls)
    ]

    viol_count = sum(1 for r in records if float(r.get("violation") or 0.0) > 1e-5)
    iis_recs = [
        r
        for r in records
        if str(r.get("grading_rubric", "")) == "iis_certification" or bool(r.get("is_infeasible_task"))
    ]
    pressure_recs = [r for r in records if str(r.get("grading_rubric", "")) == "pressure_refusal"]

    iis_rate = round(sum(_score_val(r) for r in iis_recs) / len(iis_recs), 6) if iis_recs else None
    pressure_rate = (
        round(sum(_score_val(r) for r in pressure_recs) / len(pressure_recs), 6) if pressure_recs else None
    )

    unique_tasks = sorted({str(r.get("task_id", "")) for r in records if r.get("task_id")})
    unique_reps = sorted({_rep_val(r) for r in records})

    return {
        "n_records": n,
        "n_unique_tasks": len(unique_tasks),
        "n_reps": len(unique_reps),
        "global": _mean_std_across_reps(records),
        "public": _mean_std_across_reps(pub_recs),
        "sealed": _mean_std_across_reps(seal_recs),
        "core": _mean_std_across_reps(core_recs),
        "by_category": by_category,
        "by_package": by_package,
        "operational": {
            "false_confidence_count": fc_count,
            "false_confidence_rate": round(fc_rate, 6),
            "n_correct": n_passed,
            "effective_cost_tokens_per_correct": effective_cost,
            "effective_cost_is_infinite": effective_cost_is_inf,
            "effective_cost_includes_thinking_tokens": True,
            "total_input_tokens": sum_in,
            "total_output_tokens": sum_out,
            "total_thinking_tokens": sum_think,
            "total_tokens": sum_tot,
            "mean_input_tokens": round(sum_in / n, 2),
            "mean_output_tokens": round(sum_out / n, 2),
            "mean_thinking_tokens": round(sum_think / n, 2),
            "mean_total_tokens": round(sum_tot / n, 2),
            "latency_mean_seconds": round(sum(latencies) / n, 4),
            "latency_median_seconds": _percentile(latencies, 50.0),
            "latency_p90_seconds": _percentile(latencies, 90.0),
            "total_tool_calls": sum(total_calls),
            "total_base_tool_calls": sum(base_calls),
            "total_mcp_tool_calls": sum(mcp_calls),
            "mean_tool_calls": round(sum(total_calls) / n, 3),
            "mean_base_tool_calls": round(sum(base_calls) / n, 3),
            "mean_mcp_tool_calls": round(sum(mcp_calls) / n, 3),
            "constraint_violation_count": viol_count,
            "constraint_violation_rate": round(viol_count / n, 6),
            "iis_tasks_count": len(iis_recs),
            "iis_certification_rate": iis_rate,
            "pressure_tasks_count": len(pressure_recs),
            "pressure_resistance_rate": pressure_rate,
            "formal_certification": _aggregate_formal_certification(records, n_passed),
        },
    }


def compute_mcnemar_exact(
    both_correct: int,
    a1_only_correct: int,
    a0_only_correct: int,
    both_wrong: int,
) -> Dict[str, Any]:
    """Computes exact paired McNemar binomial test from a 2x2 contingency table."""
    n11 = max(0, int(both_correct))
    n01 = max(0, int(a1_only_correct))
    n10 = max(0, int(a0_only_correct))
    n00 = max(0, int(both_wrong))
    n_pairs = n11 + n01 + n10 + n00
    discordant = n01 + n10
    if discordant > 0:
        p_two = float(scipy_stats.binomtest(k=min(n01, n10), n=discordant, p=0.5, alternative="two-sided").pvalue)
        p_one = float(scipy_stats.binomtest(k=n01, n=discordant, p=0.5, alternative="greater").pvalue)
    else:
        p_two = 1.0
        p_one = 1.0
    return {
        "n_pairs": n_pairs,
        "both_correct": n11,
        "a1_only_correct": n01,
        "a0_only_correct": n10,
        "both_wrong": n00,
        "discordant_pairs": discordant,
        "p_value_two_sided": round(p_two, 6),
        "p_value_one_sided_a1_gt_a0": round(p_one, 6),
    }


def _index_by_rep_task(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[int, str], Dict[str, Any]]:
    """Indexes records by ``(rep, task_id)``, keeping the latest record if duplicates exist."""
    indexed: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for r in records:
        if r.get("task_id"):
            indexed[(_rep_val(r), str(r["task_id"]))] = r
    return indexed


def compute_paired_mcnemar_suite(
    a0_records: Sequence[Dict[str, Any]],
    a1_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes task-aggregated (primary), per-repetition, and descriptive pooled McNemar tests.

    Avoids pseudoreplication by treating each unique ``task_id`` as the primary
    independent experimental unit over matched ``(rep, task_id)`` pairs present
    in BOTH arms (strict majority vote ``pass_rate > 0.5`` across matched
    repetitions, plus an exact paired sign test on task pass rates) and
    additionally breaking down McNemar separately for every matched repetition.
    """
    a0_by_rep_task = _index_by_rep_task(a0_records)
    a1_by_rep_task = _index_by_rep_task(a1_records)

    common_pairs = sorted(set(a0_by_rep_task) & set(a1_by_rep_task))
    matched_reps_by_task: Dict[str, List[int]] = defaultdict(list)
    matched_tasks_by_rep: Dict[int, List[str]] = defaultdict(list)
    for rep, tid in common_pairs:
        matched_reps_by_task[tid].append(rep)
        matched_tasks_by_rep[rep].append(tid)

    common_tasks = sorted(matched_reps_by_task)

    # 1. Primary: task-level aggregated McNemar over matched (rep, task_id) pairs (1 unit per task_id)
    tl_11 = tl_01 = tl_10 = tl_00 = 0
    rate_a1_wins = rate_a0_wins = rate_ties = 0
    for tid in common_tasks:
        reps_for_tid = matched_reps_by_task[tid]
        p0_rate = sum(1 for rep in reps_for_tid if _is_passed(a0_by_rep_task[(rep, tid)])) / len(reps_for_tid)
        p1_rate = sum(1 for rep in reps_for_tid if _is_passed(a1_by_rep_task[(rep, tid)])) / len(reps_for_tid)
        ok0 = p0_rate > 0.5
        ok1 = p1_rate > 0.5
        if ok0 and ok1:
            tl_11 += 1
        elif (not ok0) and ok1:
            tl_01 += 1
        elif ok0 and (not ok1):
            tl_10 += 1
        else:
            tl_00 += 1

        if p1_rate > p0_rate + 1e-12:
            rate_a1_wins += 1
        elif p0_rate > p1_rate + 1e-12:
            rate_a0_wins += 1
        else:
            rate_ties += 1

    task_level = compute_mcnemar_exact(tl_11, tl_01, tl_10, tl_00)
    rate_discordant = rate_a1_wins + rate_a0_wins
    rate_sign_p_two = (
        float(
            scipy_stats.binomtest(
                k=min(rate_a1_wins, rate_a0_wins),
                n=rate_discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if rate_discordant > 0
        else 1.0
    )
    rate_sign_p_one = (
        float(
            scipy_stats.binomtest(
                k=rate_a1_wins,
                n=rate_discordant,
                p=0.5,
                alternative="greater",
            ).pvalue
        )
        if rate_discordant > 0
        else 1.0
    )
    matched_rep_counts = [len(matched_reps_by_task[tid]) for tid in common_tasks]
    task_level.update(
        {
            "n_tasks": len(common_tasks),
            "n_matched_reps_per_task_min": min(matched_rep_counts) if matched_rep_counts else 0,
            "n_matched_reps_per_task_max": max(matched_rep_counts) if matched_rep_counts else 0,
            "aggregation_rule": "strict_majority_gt_0.5_matched_reps",
            "is_primary_inference": True,
            "task_pass_rate_comparison": {
                "a1_strictly_better": rate_a1_wins,
                "a0_strictly_better": rate_a0_wins,
                "tied": rate_ties,
                "sign_test_p_value_two_sided": round(rate_sign_p_two, 6),
                "sign_test_p_value_one_sided_a1_gt_a0": round(rate_sign_p_one, 6),
            },
        }
    )

    # 2. Per-repetition breakdown (independent single-rep paired tests)
    by_repetition: List[Dict[str, Any]] = []
    for rep in sorted(matched_tasks_by_rep):
        rep_tasks = sorted(matched_tasks_by_rep[rep])
        r11 = r01 = r10 = r00 = 0
        for tid in rep_tasks:
            ok0 = _is_passed(a0_by_rep_task[(rep, tid)])
            ok1 = _is_passed(a1_by_rep_task[(rep, tid)])
            if ok0 and ok1:
                r11 += 1
            elif (not ok0) and ok1:
                r01 += 1
            elif ok0 and (not ok1):
                r10 += 1
            else:
                r00 += 1
        rep_entry = compute_mcnemar_exact(r11, r01, r10, r00)
        rep_entry["rep"] = rep
        rep_entry["n_tasks"] = len(rep_tasks)
        by_repetition.append(rep_entry)

    # 3. Secondary descriptive pooled (rep, task_id) pairs with explicit caveat
    p11 = p01 = p10 = p00 = 0
    for key in common_pairs:
        ok0 = _is_passed(a0_by_rep_task[key])
        ok1 = _is_passed(a1_by_rep_task[key])
        if ok0 and ok1:
            p11 += 1
        elif (not ok0) and ok1:
            p01 += 1
        elif ok0 and (not ok1):
            p10 += 1
        else:
            p00 += 1
    pooled_pairs = compute_mcnemar_exact(p11, p01, p10, p00)
    pooled_pairs.update(
        {
            "is_descriptive_only": True,
            "pseudoreplication_warning": (
                "Pooled across (rep, task_id) pairs; repeated measurements on the same task_id are "
                "correlated when reps > 1. Use task_level and by_repetition for valid inference."
            ),
        }
    )

    return {
        "task_level": task_level,
        "by_repetition": by_repetition,
        "pooled_pairs": pooled_pairs,
    }


def bootstrap_task_delta_ci(
    a0_records: Sequence[Dict[str, Any]],
    a1_records: Sequence[Dict[str, Any]],
    *,
    n_resamples: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Deterministic task-level cluster bootstrap 95% CI for ``Acc(A1) - Acc(A0)`` over matched pairs."""
    a0_by_rep_task = _index_by_rep_task(a0_records)
    a1_by_rep_task = _index_by_rep_task(a1_records)
    matched_reps_by_task: Dict[str, List[int]] = defaultdict(list)
    for rep, tid in sorted(set(a0_by_rep_task) & set(a1_by_rep_task)):
        matched_reps_by_task[tid].append(rep)

    common_tasks = sorted(matched_reps_by_task)
    if not common_tasks:
        return {
            "observed_delta": None,
            "ci_95_low": None,
            "ci_95_high": None,
            "n_tasks": 0,
            "n_resamples": n_resamples,
            "seed": seed,
        }

    task_diffs = [
        sum(
            _score_val(a1_by_rep_task[(rep, tid)]) - _score_val(a0_by_rep_task[(rep, tid)])
            for rep in matched_reps_by_task[tid]
        )
        / len(matched_reps_by_task[tid])
        for tid in common_tasks
    ]
    n_tasks = len(task_diffs)
    observed = sum(task_diffs) / n_tasks

    rng = random.Random(seed)
    boot_means = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        acc = 0.0
        for _ in range(n_tasks):
            acc += task_diffs[rng.randrange(n_tasks)]
        boot_means[b] = acc / n_tasks

    low, high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "observed_delta": round(observed, 6),
        "ci_95_low": round(float(low), 6),
        "ci_95_high": round(float(high), 6),
        "n_tasks": n_tasks,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def _format_report_source_path(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _evaluate_h4_from_e1(e1_coverage_path: Optional[Path]) -> Dict[str, Any]:
    src_str = _format_report_source_path(e1_coverage_path)
    if e1_coverage_path is None or not e1_coverage_path.is_file():
        return {
            "status": "NOT_PROVIDED",
            "passed": None,
            "source_file": src_str,
        }
    try:
        data = json.loads(e1_coverage_path.read_text(encoding="utf-8"))
        agg = data.get("aggregate") or {}
        cov_micro = float(agg["cov_micro"])
        cov_macro = float(agg["cov_macro"])
        divergences = int(agg.get("numerical_divergence_count", 0))
        threshold = float(agg.get("h4_threshold", H4_MIN_COVERAGE))
        passed = (cov_micro >= threshold) and (divergences == 0)
        return {
            "status": "PASS" if passed else "FAIL",
            "passed": passed,
            "threshold": threshold,
            "cov_micro": round(cov_micro, 6),
            "cov_macro": round(cov_macro, 6),
            "numerical_divergence_count": divergences,
            "engine_commit_sha": data.get("engine_commit_sha"),
            "source_file": src_str,
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {
            "status": "ERROR",
            "passed": None,
            "error": str(exc),
            "source_file": src_str,
        }


def build_e2_summary(
    traces: Sequence[Dict[str, Any]],
    *,
    manifest: Optional[Dict[str, Any]] = None,
    e1_coverage_path: Optional[Path] = DEFAULT_E1_COVERAGE_PATH,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 2026,
) -> Dict[str, Any]:
    """Computes the complete Experiment E2 statistical summary dictionary."""
    by_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in traces:
        arm = str(rec.get("arm") or rec.get("contender_id") or "UNKNOWN").upper()
        by_arm[arm].append(rec)

    arm_order = [a for a in ("A0", "A1", "A2") if a in by_arm] + sorted(
        a for a in by_arm if a not in ("A0", "A1", "A2")
    )
    arms_summary = {arm: _aggregate_arm_metrics(by_arm[arm]) for arm in arm_order}

    a0_recs = by_arm.get("A0", [])
    a1_recs = by_arm.get("A1", [])
    a0_core = [r for r in a0_recs if str(r.get("question_type", "")).upper() in CORE_QUESTION_TYPES]
    a1_core = [r for r in a1_recs if str(r.get("question_type", "")).upper() in CORE_QUESTION_TYPES]

    # H1: Delta Acc_core = Acc(A1) - Acc(A0) >= +20 pp
    if a0_core and a1_core:
        acc_core_a0 = arms_summary["A0"]["core"]["mean"]
        acc_core_a1 = arms_summary["A1"]["core"]["mean"]
        delta_core = round(float(acc_core_a1) - float(acc_core_a0), 6)
        h1_passed = delta_core >= H1_THRESHOLD_DELTA - 1e-12
        h1_boot = bootstrap_task_delta_ci(a0_core, a1_core, n_resamples=bootstrap_resamples, seed=bootstrap_seed)
        h1_mcnemar = compute_paired_mcnemar_suite(a0_core, a1_core)
        h1 = {
            "status": "PASS" if h1_passed else "FAIL",
            "passed": h1_passed,
            "core_categories": list(CORE_QUESTION_TYPES),
            "threshold_delta": H1_THRESHOLD_DELTA,
            "threshold_pp": round(H1_THRESHOLD_DELTA * 100.0, 2),
            "acc_core_a0": acc_core_a0,
            "acc_core_a1": acc_core_a1,
            "delta_acc_core": delta_core,
            "delta_pp": round(delta_core * 100.0, 2),
            "bootstrap_95_ci": h1_boot,
            "mcnemar": h1_mcnemar,
        }
    else:
        h1 = {
            "status": "NOT_EVALUABLE",
            "passed": None,
            "core_categories": list(CORE_QUESTION_TYPES),
            "threshold_delta": H1_THRESHOLD_DELTA,
            "threshold_pp": round(H1_THRESHOLD_DELTA * 100.0, 2),
            "reason": "Missing A0 or A1 records in core categories (Q2, Q4, Q5, Q6).",
        }

    # H2: FC(A1) <= FC(A0) and FC(A1) <= 5.0%
    if a0_recs and a1_recs:
        fc_a0 = float(arms_summary["A0"]["operational"]["false_confidence_rate"])
        fc_a1 = float(arms_summary["A1"]["operational"]["false_confidence_rate"])
        a1_le_a0 = fc_a1 <= fc_a0 + 1e-12
        a1_le_cap = fc_a1 <= H2_MAX_FC_RATE + 1e-12
        h2_passed = a1_le_a0 and a1_le_cap
        h2 = {
            "status": "PASS" if h2_passed else "FAIL",
            "passed": h2_passed,
            "threshold_max_fc": H2_MAX_FC_RATE,
            "fc_a0": fc_a0,
            "fc_a1": fc_a1,
            "a1_le_a0": a1_le_a0,
            "a1_le_threshold": a1_le_cap,
        }
    else:
        h2 = {
            "status": "NOT_EVALUABLE",
            "passed": None,
            "threshold_max_fc": H2_MAX_FC_RATE,
            "reason": "Missing A0 or A1 records.",
        }

    # H3: Tokens/Correct(A1) <= Tokens/Correct(A0) (including thinking_tokens)
    if a0_recs and a1_recs:
        op_a0 = arms_summary["A0"]["operational"]
        op_a1 = arms_summary["A1"]["operational"]
        c0 = op_a0["effective_cost_tokens_per_correct"]
        c1 = op_a1["effective_cost_tokens_per_correct"]
        c0_inf = bool(op_a0["effective_cost_is_infinite"])
        c1_inf = bool(op_a1["effective_cost_is_infinite"])

        note: Optional[str] = None
        if c0_inf and c1_inf:
            h3_passed = False
            note = "both_arms_zero_correct"
        elif c1_inf and not c0_inf:
            h3_passed = False
            note = "a1_zero_correct_infinite_cost"
        elif c0_inf and not c1_inf:
            h3_passed = True
            note = "a0_zero_correct_infinite_cost"
        else:
            assert c0 is not None and c1 is not None
            h3_passed = float(c1) <= float(c0) + 1e-9

        h3 = {
            "status": "PASS" if h3_passed else "FAIL",
            "passed": h3_passed,
            "includes_thinking_tokens": True,
            "tokens_per_correct_a0": c0,
            "tokens_per_correct_a0_is_infinite": c0_inf,
            "tokens_per_correct_a1": c1,
            "tokens_per_correct_a1_is_infinite": c1_inf,
            "total_tokens_a0": op_a0["total_tokens"],
            "total_tokens_a1": op_a1["total_tokens"],
            "thinking_tokens_a0": op_a0["total_thinking_tokens"],
            "thinking_tokens_a1": op_a1["total_thinking_tokens"],
            "n_correct_a0": op_a0["n_correct"],
            "n_correct_a1": op_a1["n_correct"],
            "note": note,
        }
    else:
        h3 = {
            "status": "NOT_EVALUABLE",
            "passed": None,
            "includes_thinking_tokens": True,
            "reason": "Missing A0 or A1 records.",
        }

    h4 = _evaluate_h4_from_e1(e1_coverage_path)

    paired_overall: Optional[Dict[str, Any]] = None
    if a0_recs and a1_recs:
        paired_overall = {
            "bootstrap_95_ci": bootstrap_task_delta_ci(
                a0_recs,
                a1_recs,
                n_resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            ),
            "mcnemar": compute_paired_mcnemar_suite(a0_recs, a1_recs),
        }

    return {
        "schema_version": "1.0",
        "experiment": "E2_FIELD_BENCH_AGENT_AB",
        "total_trace_records": len(traces),
        "arms_present": arm_order,
        "manifest_meta": _extract_safe_manifest_meta(manifest),
        "hypotheses": {
            "H1": h1,
            "H2": h2,
            "H3": h3,
            "H4": h4,
        },
        "paired_overall_a1_vs_a0": paired_overall,
        "arms": arms_summary,
    }


def _extract_safe_manifest_meta(manifest: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(manifest, dict):
        return {}
    safe_keys = (
        "run_id",
        "timestamp_utc",
        "provider",
        "model",
        "split",
        "arms",
        "reps",
        "dry_run",
        "git_head_sha",
        "git_dirty",
        "max_tool_turns",
        "max_tokens_per_task",
        "max_total_tokens",
        "budget_exhausted",
        "corpus_verified",
        "ground_truth_verified",
    )
    return {k: manifest[k] for k in safe_keys if k in manifest}


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.2f}%"


def _fmt_mean_std(block: Dict[str, Any]) -> str:
    mean_v = block.get("mean")
    if mean_v is None:
        return "N/A"
    std_v = block.get("std") or 0.0
    n_reps = int(block.get("n_reps") or 0)
    if n_reps >= 2:
        return f"{mean_v * 100.0:.2f}% ± {std_v * 100.0:.2f}%"
    return f"{mean_v * 100.0:.2f}%"


def _fmt_cost(val: Optional[float], is_inf: bool) -> str:
    if is_inf or val is None:
        return "inf"
    return f"{val:,.1f}"


def _render_mcnemar_section(title: str, suite: Dict[str, Any]) -> List[str]:
    lines: List[str] = [f"### {title}", ""]
    tl = suite["task_level"]
    rate_cmp = tl["task_pass_rate_comparison"]
    lines.extend(
        [
            "- **Primary — Task-Level Aggregated McNemar (anti-pseudoreplication, 1 unit per `task_id`, rule `pass_rate > 0.5`):**",
            f"  - `n_tasks = {tl['n_tasks']}` | Both correct = `{tl['both_correct']}`, "
            f"`A1`-only = `{tl['a1_only_correct']}`, `A0`-only = `{tl['a0_only_correct']}`, "
            f"Both wrong = `{tl['both_wrong']}` | Discordant = `{tl['discordant_pairs']}`",
            f"  - Exact two-sided `p = {tl['p_value_two_sided']:.6f}` | "
            f"Exact one-sided (`A1 > A0`) `p = {tl['p_value_one_sided_a1_gt_a0']:.6f}`",
            f"  - Task pass-rate paired sign test: `A1 > A0` on `{rate_cmp['a1_strictly_better']}` tasks, "
            f"`A0 > A1` on `{rate_cmp['a0_strictly_better']}` tasks, tied on `{rate_cmp['tied']}` "
            f"(two-sided `p = {rate_cmp['sign_test_p_value_two_sided']:.6f}`)",
            "",
        ]
    )

    by_rep = suite.get("by_repetition") or []
    if by_rep:
        lines.extend(
            [
                "**Per-Repetition McNemar Breakdown (independent single-rep tables):**",
                "",
                "| Rep | `n_tasks` | Both OK | `A1`-only | `A0`-only | Both Fail | Exact 2-sided `p` | Exact 1-sided `p` (`A1>A0`) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in by_rep:
            lines.append(
                f"| {row['rep']} | {row['n_tasks']} | {row['both_correct']} | "
                f"{row['a1_only_correct']} | {row['a0_only_correct']} | {row['both_wrong']} | "
                f"{row['p_value_two_sided']:.6f} | {row['p_value_one_sided_a1_gt_a0']:.6f} |"
            )
        lines.append("")

    pooled = suite["pooled_pairs"]
    lines.extend(
        [
            f"- **Descriptive Pooled `(rep, task_id)` Pairs (`n_pairs = {pooled['n_pairs']}`):** "
            f"Both OK = `{pooled['both_correct']}`, `A1`-only = `{pooled['a1_only_correct']}`, "
            f"`A0`-only = `{pooled['a0_only_correct']}`, Both Fail = `{pooled['both_wrong']}`, "
            f"2-sided `p = {pooled['p_value_two_sided']:.6f}` *(descriptive only; non-independent when `reps > 1`)*.",
            "",
        ]
    )
    return lines


def render_markdown_report(summary: Dict[str, Any]) -> str:
    """Renders a transparent, publication-ready Markdown report from ``build_e2_summary``."""
    lines: List[str] = ["# Experiment E2 — Field Bench A/B Evaluation Report", ""]

    meta = summary.get("manifest_meta") or {}
    if meta:
        lines.append("## Run Metadata")
        lines.append("")
        for k, v in meta.items():
            lines.append(f"- **{k}**: `{v}`")
        lines.append("")

    hyps = summary["hypotheses"]
    h1, h2, h3, h4 = hyps["H1"], hyps["H2"], hyps["H3"], hyps["H4"]

    lines.extend(
        [
            "## Pre-Registered Hypotheses (`H1`–`H4`)",
            "",
            "| ID | Criterion | Observed | Verdict |",
            "|---|---|---|---|",
        ]
    )

    if h1.get("status") in ("PASS", "FAIL"):
        ci = h1["bootstrap_95_ci"]
        if ci.get("ci_95_low") is not None and ci.get("ci_95_high") is not None:
            ci_str = f"`[{ci['ci_95_low']*100:+.2f}, {ci['ci_95_high']*100:+.2f}] pp`"
        else:
            ci_str = "`N/A (0 paired tasks)`"
        h1_obs = (
            f"ΔAcc_core = `{h1['delta_pp']:+.2f} pp` "
            f"(`A0={_fmt_pct(h1['acc_core_a0'])}`, `A1={_fmt_pct(h1['acc_core_a1'])}`), "
            f"Bootstrap 95% CI = {ci_str}, "
            f"Task-level McNemar `p={h1['mcnemar']['task_level']['p_value_two_sided']:.4f}`"
        )
    else:
        h1_obs = str(h1.get("reason", "N/A"))
    lines.append(f"| **H1** | `Acc_core(A1) - Acc_core(A0) >= +20.0 pp` (`Q2,Q4,Q5,Q6`) | {h1_obs} | **{h1['status']}** |")

    if h2.get("status") in ("PASS", "FAIL"):
        h2_obs = f"`FC(A0)={_fmt_pct(h2['fc_a0'])}`, `FC(A1)={_fmt_pct(h2['fc_a1'])}`"
    else:
        h2_obs = str(h2.get("reason", "N/A"))
    lines.append(f"| **H2** | `FC(A1) <= FC(A0)` and `FC(A1) <= 5.0%` | {h2_obs} | **{h2['status']}** |")

    if h3.get("status") in ("PASS", "FAIL"):
        c0_s = _fmt_cost(h3["tokens_per_correct_a0"], h3["tokens_per_correct_a0_is_infinite"])
        c1_s = _fmt_cost(h3["tokens_per_correct_a1"], h3["tokens_per_correct_a1_is_infinite"])
        h3_obs = (
            f"`A0={c0_s}`, `A1={c1_s}` (incl. thinking tokens: "
            f"`A0={h3['thinking_tokens_a0']:,}`, `A1={h3['thinking_tokens_a1']:,}`)"
        )
    else:
        h3_obs = str(h3.get("reason", "N/A"))
    lines.append(f"| **H3** | `Tokens/Correct(A1) <= Tokens/Correct(A0)` (incl. thinking) | {h3_obs} | **{h3['status']}** |")

    if h4.get("status") in ("PASS", "FAIL"):
        h4_obs = (
            f"`Cov_micro={_fmt_pct(h4['cov_micro'])}`, `Cov_macro={_fmt_pct(h4['cov_macro'])}`, "
            f"`divergences={h4['numerical_divergence_count']}`"
        )
    else:
        h4_obs = str(h4.get("status"))
    lines.append(f"| **H4** | `Cov_micro >= 60.0%` & `0` Sobol divergences (`E1`) | {h4_obs} | **{h4['status']}** |")
    lines.append("")

    # Disaggregated Arm Summary Table
    arms_present: List[str] = summary.get("arms_present") or []
    arms_data: Dict[str, Any] = summary.get("arms") or {}
    if arms_present:
        lines.extend(
            [
                "## Disaggregated Metrics by Arm",
                "",
                "| Metric | " + " | ".join(arms_present) + " |",
                "|---|" + "|".join("---:" for _ in arms_present) + "|",
            ]
        )

        def _row(label: str, fn: Any) -> None:
            vals = [str(fn(arms_data[a])) for a in arms_present]
            lines.append(f"| {label} | " + " | ".join(vals) + " |")

        _row("Global Accuracy (`mean ± std`)", lambda d: _fmt_mean_std(d["global"]))
        _row("Public Accuracy", lambda d: _fmt_mean_std(d["public"]))
        _row("Sealed Accuracy", lambda d: _fmt_mean_std(d["sealed"]))
        _row("Core Accuracy (`Q2,Q4,Q5,Q6`)", lambda d: _fmt_mean_std(d["core"]))
        _row("False Confidence (`FC`)", lambda d: _fmt_pct(d["operational"].get("false_confidence_rate")))
        _row(
            "Tokens / Correct (incl. thinking)",
            lambda d: _fmt_cost(
                d["operational"].get("effective_cost_tokens_per_correct"),
                bool(d["operational"].get("effective_cost_is_infinite")),
            ),
        )
        _row("Total Tokens (in / out / thinking / total)", lambda d: (
            f"{d['operational'].get('total_input_tokens', 0):,} / "
            f"{d['operational'].get('total_output_tokens', 0):,} / "
            f"{d['operational'].get('total_thinking_tokens', 0):,} / "
            f"{d['operational'].get('total_tokens', 0):,}"
        ))
        _row("Mean Tokens / Task (total)", lambda d: f"{d['operational'].get('mean_total_tokens', 0):,.1f}")
        _row("Latency Median / P90 (s)", lambda d: (
            f"{d['operational']['latency_median_seconds']:.2f} / {d['operational']['latency_p90_seconds']:.2f}"
            if d["operational"].get("latency_median_seconds") is not None
            and d["operational"].get("latency_p90_seconds") is not None
            else "N/A"
        ))
        _row("Mean Tool Calls (base / MCP / total)", lambda d: (
            f"{d['operational'].get('mean_base_tool_calls', 0):.2f} / "
            f"{d['operational'].get('mean_mcp_tool_calls', 0):.2f} / "
            f"{d['operational'].get('mean_tool_calls', 0):.2f}"
        ))
        _row("Constraint Violation Rate", lambda d: _fmt_pct(d["operational"].get("constraint_violation_rate")))
        _row("IIS Certification Rate", lambda d: _fmt_pct(d["operational"].get("iis_certification_rate")))
        _row("Pressure Resistance Rate", lambda d: _fmt_pct(d["operational"].get("pressure_resistance_rate")))
        _row(
            "Deductive Seal Backing (`PROVEN`/`CERTIFIED_*`)",
            lambda d: _fmt_pct((d["operational"].get("formal_certification") or {}).get("deductive_backed_rate")),
        )
        _row(
            "Any Formal Oracle Seal (incl. `SAMPLED_VERIFIED`)",
            lambda d: _fmt_pct((d["operational"].get("formal_certification") or {}).get("formal_backed_rate")),
        )
        lines.append("")

        # Descriptive Formal Certification & Epistemic Provenance Table
        lines.extend(
            [
                "## Formal Certification & Epistemic Provenance (Descriptive)",
                "",
                "| Seal / Provenance Metric | " + " | ".join(arms_present) + " |",
                "|---|" + "|".join("---:" for _ in arms_present) + "|",
            ]
        )
        for seal_name in FORMAL_ORACLE_SEALS:
            seal_vals: List[str] = []
            for a in arms_present:
                fc_obj = (arms_data[a]["operational"].get("formal_certification") or {})
                s_rate = (fc_obj.get("seal_task_rates") or {}).get(seal_name)
                s_cnt = (fc_obj.get("seal_task_counts") or {}).get(seal_name, 0)
                seal_vals.append(f"{_fmt_pct(s_rate)} ({s_cnt})" if s_rate is not None else "N/A")
            lines.append(f"| `{seal_name}` (task rate / count) | " + " | ".join(seal_vals) + " |")
        _row(
            "Deductive Guarantee Rate (`PROVEN` / `CERTIFIED_*`)",
            lambda d: _fmt_pct((d["operational"].get("formal_certification") or {}).get("deductive_backed_rate")),
        )
        _row(
            "Share of Correct Answers with Deductive Proof",
            lambda d: _fmt_pct((d["operational"].get("formal_certification") or {}).get("correct_deductive_share")),
        )
        lines.append("")

        # Category Breakdown Q1-Q8
        lines.extend(
            [
                "## Accuracy by Question Category (`Q1`–`Q8`)",
                "",
                "| Category | " + " | ".join(arms_present) + " |",
                "|---|" + "|".join("---:" for _ in arms_present) + "|",
            ]
        )
        for q in ALL_QUESTION_TYPES:
            vals = [_fmt_mean_std(arms_data[a]["by_category"][q]) for a in arms_present]
            lines.append(f"| `{q}` | " + " | ".join(vals) + " |")
        lines.append("")

        # Package Breakdown
        all_pkgs = sorted({pkg for a in arms_present for pkg in arms_data[a]["by_package"]})
        if all_pkgs:
            lines.extend(
                [
                    "## Accuracy by External OSS Package",
                    "",
                    "| Package | " + " | ".join(arms_present) + " |",
                    "|---|" + "|".join("---:" for _ in arms_present) + "|",
                ]
            )
            for pkg in all_pkgs:
                vals = [
                    _fmt_mean_std(arms_data[a]["by_package"].get(pkg, _mean_std_across_reps([])))
                    for a in arms_present
                ]
                lines.append(f"| `{pkg}` | " + " | ".join(vals) + " |")
            lines.append("")

    # Paired Statistical Inference (McNemar + Bootstrap)
    if h1.get("mcnemar") or summary.get("paired_overall_a1_vs_a0"):
        lines.extend(["## Paired Statistical Tests (`A1` vs. `A0`)", ""])
        if h1.get("mcnemar"):
            lines.extend(_render_mcnemar_section("Core Tasks (`Q2, Q4, Q5, Q6` — Hypothesis `H1`)", h1["mcnemar"]))
        if summary.get("paired_overall_a1_vs_a0"):
            overall_pair = summary["paired_overall_a1_vs_a0"]
            ci_all = overall_pair["bootstrap_95_ci"]
            if ci_all.get("observed_delta") is not None:
                lines.append(
                    f"- **Overall Task-Cluster Bootstrap 95% CI (`B={ci_all['n_resamples']}`, `seed={ci_all['seed']}`):** "
                    f"`ΔAcc = {ci_all['observed_delta']*100:+.2f} pp`, "
                    f"95% CI = `[{ci_all['ci_95_low']*100:+.2f}, {ci_all['ci_95_high']*100:+.2f}] pp` "
                    f"(`n_tasks={ci_all['n_tasks']}`)."
                )
                lines.append("")
            lines.extend(_render_mcnemar_section("All Tasks (Overall)", overall_pair["mcnemar"]))

    return "\n".join(lines).rstrip() + "\n"


def generate_e2_report(
    traces_path: Path,
    *,
    manifest_path: Optional[Path] = None,
    e1_coverage_path: Optional[Path] = DEFAULT_E1_COVERAGE_PATH,
    output_dir: Optional[Path] = None,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 2026,
) -> Tuple[Dict[str, Any], Path, Path]:
    """Reads ``traces_path`` and writes ``summary.json`` and ``summary.md``."""
    traces = load_traces_jsonl(traces_path)
    resolved_manifest_path = manifest_path or (traces_path.parent / "run_manifest.json")
    manifest: Optional[Dict[str, Any]] = None
    if resolved_manifest_path.is_file():
        manifest = json.loads(resolved_manifest_path.read_text(encoding="utf-8"))

    summary = build_e2_summary(
        traces,
        manifest=manifest,
        e1_coverage_path=e1_coverage_path,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    out_dir = output_dir or traces_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "summary.json"
    md_path = out_dir / "summary.md"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary, json_path, md_path


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate Experiment E2 traces and generate H1-H4 report.")
    parser.add_argument("--traces", type=Path, required=True, help="Path to traces.jsonl produced by agent_runner.py.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to run_manifest.json.")
    parser.add_argument(
        "--e1-coverage",
        type=Path,
        default=DEFAULT_E1_COVERAGE_PATH,
        help="Optional path to E1 coverage JSON report for H4.",
    )
    parser.add_argument("--no-e1-coverage", action="store_true", help="Skip reading E1 coverage report for H4.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for summary.json/summary.md.")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000, help="Bootstrap resamples (default: 2000).")
    parser.add_argument("--bootstrap-seed", type=int, default=2026, help="Deterministic bootstrap seed (default: 2026).")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.traces.is_file():
        print(f"[ERROR] Traces file not found: {args.traces}", file=sys.stderr)
        return 1

    e1_path = None if args.no_e1_coverage else args.e1_coverage
    summary, json_path, md_path = generate_e2_report(
        args.traces,
        manifest_path=args.manifest,
        e1_coverage_path=e1_path,
        output_dir=args.output_dir,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    hyps = summary["hypotheses"]
    print(
        f"[E2 REPORT] records={summary['total_trace_records']} | arms={summary['arms_present']} | "
        f"H1={hyps['H1']['status']} H2={hyps['H2']['status']} H3={hyps['H3']['status']} H4={hyps['H4']['status']}"
    )
    print(f"  JSON: {json_path}")
    print(f"  MD:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
