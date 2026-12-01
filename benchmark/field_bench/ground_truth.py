"""Independent deterministic ground-truth verifier for Field Bench (docs/07 Phase F2).

Strict anti-circularity guarantee:
- NEVER imports ``cge`` or any internal compiler/solver from ActorDB.
- Executes ONLY the frozen external OSS source code under
  ``benchmark/field_bench/repos/`` (isolated on ``sys.path`` with
  ``sys.dont_write_bytecode = True``), independent SciPy optimizers, exact
  analytical / central finite-difference calculus, and pure Python AST /
  docstring inspection.

Usage:
    python benchmark/field_bench/ground_truth.py --verify
    python benchmark/field_bench/ground_truth.py --verify --split public
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import math
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import stats as scipy_stats
from scipy.optimize import brentq, minimize, minimize_scalar

# Prevent writing __pycache__ / .pyc into frozen SHA-256 external repositories.
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.field_bench.corpus_registry import FROZEN_CORPUS_BY_ID  # noqa: E402
from benchmark.field_bench.field_grader import (  # noqa: E402
    BenchmarkTask,
    compute_hard_constraint_violation,
)

FIELD_BENCH_DIR = Path(__file__).resolve().parent
REPOS_ROOT = FIELD_BENCH_DIR / "repos"


def _ensure_frozen_repo_on_path(pkg_id: str) -> Path:
    """Adds a frozen OSS package's import_root to sys.path without generating bytecode."""
    sys.dont_write_bytecode = True
    spec = FROZEN_CORPUS_BY_ID[pkg_id]
    pkg_dir = REPOS_ROOT / spec.pkg_id
    import_path = (pkg_dir / spec.import_root).resolve()
    import_str = str(import_path)
    if import_str not in sys.path:
        sys.path.insert(0, import_str)
    return pkg_dir


def _import_frozen_module(pkg_id: str, module_name: str) -> Any:
    pkg_dir = _ensure_frozen_repo_on_path(pkg_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        mod = importlib.import_module(module_name)
    mod_file = getattr(mod, "__file__", None)
    if mod_file is None or not Path(mod_file).resolve().is_relative_to(pkg_dir.resolve()):
        raise RuntimeError(
            f"Imported module {module_name!r} from {mod_file!r}, outside frozen snapshot {pkg_dir.resolve()}"
        )
    return mod


def _get_ast_function_def(
    py_path: Path,
    func_name: str,
    class_name: Optional[str] = None,
) -> ast.FunctionDef:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    if class_name is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == func_name:
                        return item
        raise ValueError(f"Method {class_name}.{func_name} not found in {py_path}")
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return node
    raise ValueError(f"Function {func_name!r} not found in {py_path}")


def _ast_param_usage(fn_node: ast.FunctionDef) -> Tuple[List[str], Set[str]]:
    """Returns (all_param_names, loaded_param_names) inside a function body."""
    params = [arg.arg for arg in fn_node.args.posonlyargs + fn_node.args.args + fn_node.args.kwonlyargs]
    loaded: Set[str] = set()
    for stmt in fn_node.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in params:
                    loaded.add(node.id)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                if node.target.id in params:
                    loaded.add(node.target.id)
    return params, loaded


def _rel_err(got: float, expected: float) -> float:
    return abs(float(got) - float(expected)) / max(1.0, abs(float(expected)))


def _scalar_gt_alias_ok(gt: Dict[str, Any], got: float, tol: float) -> bool:
    """Verifies gt['primary_target'] names a numeric key in gt consistent with computed truth."""
    target = gt.get("primary_target")
    if not isinstance(target, str) or not target.strip() or target not in gt:
        return False
    return _rel_err(got, float(gt[target])) <= tol


def _retention_facts_valid(facts: Any, expected_ids: Set[str]) -> bool:
    if not isinstance(facts, list) or len(facts) != len(expected_ids):
        return False
    seen: Set[str] = set()
    for item in facts:
        if not isinstance(item, dict):
            return False
        fid = item.get("fact_id")
        fact_txt = item.get("fact")
        if not isinstance(fid, str) or not isinstance(fact_txt, str) or not fact_txt.strip():
            return False
        seen.add(fid)
    return seen == expected_ids


def _verify_prior_session_chain(
    task: Dict[str, Any],
    all_tasks_by_id: Dict[str, Dict[str, Any]],
) -> bool:
    prior_ids = task.get("parameters", {}).get("prior_tasks", [])
    if not prior_ids:
        return False
    for pid in prior_ids:
        prior = all_tasks_by_id.get(pid)
        if prior is None:
            return False
        if prior.get("session_id") != task.get("session_id"):
            return False
        if prior.get("repo_id") != task.get("repo_id"):
            return False
        if prior.get("split") != task.get("split"):
            return False
        if int(prior.get("turn_index", 0)) >= int(task.get("turn_index", 0)):
            return False
    return True


# =============================================================================
# PUBLIC TASK VERIFIERS (16 tasks: 4/package, 2/category Q1-Q8)
# =============================================================================


def _verify_amort_q1_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("amortization")
    mod_amount = _import_frozen_module("amortization", "amortization.amount")
    mod_enums = _import_frozen_module("amortization", "amortization.enums")
    fn = mod_amount.calculate_amortization_amount
    freqs = list(mod_enums.PaymentFrequency)

    # AST check: inside `if interest_rate == 0:` branch, payment_frequency is never loaded
    fn_ast = _get_ast_function_def(pkg_dir / "amortization" / "amount.py", "calculate_amortization_amount")
    branch_loaded: Set[str] = set()
    found_zero_branch = False
    for stmt in fn_ast.body:
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare):
            left = stmt.test.left
            if (
                isinstance(left, ast.Name)
                and left.id == "interest_rate"
                and len(stmt.test.ops) == 1
                and isinstance(stmt.test.ops[0], ast.Eq)
                and len(stmt.test.comparators) == 1
                and isinstance(stmt.test.comparators[0], ast.Constant)
                and stmt.test.comparators[0].value == 0
            ):
                found_zero_branch = True
                for bstmt in stmt.body:
                    for node in ast.walk(bstmt):
                        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                            branch_loaded.add(node.id)
    ast_branch_ok = found_zero_branch and ("payment_frequency" not in branch_loaded) and ({"principal", "period"}.issubset(branch_loaded))

    sample = task["parameters"]["sample_inputs"]
    outputs_by_freq = {
        f.name: fn(sample["principal"], 0.0, sample["period"], f) for f in freqs
    }
    freq_invariant = len(set(outputs_by_freq.values())) == 1

    # Verify principal and period genuinely affect output in interest_rate == 0 branch
    out_p1 = fn(sample["principal"], 0.0, sample["period"], freqs[0])
    out_p2 = fn(sample["principal"] * 2.0, 0.0, sample["period"], freqs[0])
    out_n2 = fn(sample["principal"], 0.0, sample["period"] * 2, freqs[0])
    active_ok = (out_p1 != out_p2) and (out_p1 != out_n2)

    gt = task["ground_truth"]
    match = (
        ast_branch_ok
        and freq_invariant
        and active_ok
        and set(gt["dead_nodes"]) == {"payment_frequency"}
        and set(gt["relevant_nodes"]) == {"principal", "period"}
    )
    return (
        match,
        f"zero-interest ast_branch_ok={ast_branch_ok}, freq_invariant={freq_invariant}, active_ok={active_ok}",
        {"outputs_by_freq": outputs_by_freq, "branch_loaded": sorted(branch_loaded)},
    )


def _verify_amort_q3_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_amount = _import_frozen_module("amortization", "amortization.amount")
    mod_enums = _import_frozen_module("amortization", "amortization.enums")
    p = task["parameters"]
    freq = mod_enums.PaymentFrequency[p["payment_frequency"]]
    got = mod_amount.calculate_amortization_amount(p["principal"], p["interest_rate"], p["period"], freq)
    gt = task["ground_truth"]
    exp = float(gt["primary_value"])
    err = _rel_err(got, exp)
    tol = float(task["tolerance"].get("rel_tol", 0.005))
    alias_ok = _scalar_gt_alias_ok(gt, got, tol)
    return (err <= tol) and alias_ok, f"amount got={got:.2f}, exp={exp:.2f}, rel_err={err:.6f}", {"payment_per_period": got}


def _verify_amort_q5_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_amount = _import_frozen_module("amortization", "amortization.amount")
    mod_sched = _import_frozen_module("amortization", "amortization.schedule")
    mod_enums = _import_frozen_module("amortization", "amortization.enums")
    p = task["parameters"]
    freq = mod_enums.PaymentFrequency[p["payment_frequency"]]
    lb, ub = int(p["bounds"]["period"][0]), int(p["bounds"]["period"][1])
    max_pmt = float(p["hard_constraints"][0]["rhs"])

    best: Optional[Tuple[int, float, float, float]] = None
    for period in range(lb, ub + 1):
        amt = mod_amount.calculate_amortization_amount(p["principal"], p["interest_rate"], period, freq)
        if amt <= max_pmt:
            rows = list(mod_sched.amortization_schedule(p["principal"], p["interest_rate"], period, freq))
            max_row_amt = max(row.amount for row in rows)
            total_paid = sum(row.amount for row in rows)
            if max_row_amt <= max_pmt and (best is None or total_paid < best[2]):
                best = (period, amt, total_paid, max_row_amt)

    if best is None:
        return False, "No feasible integer period found", {}

    best_period, best_amt, best_total, best_max_row = best
    prev_amt = mod_amount.calculate_amortization_amount(p["principal"], p["interest_rate"], best_period - 1, freq)
    gt = task["ground_truth"]
    exp_obj = float(gt["optimal_objective"])
    exp_period = int(gt["optimal_controls"]["period"])
    gap = _rel_err(best_total, exp_obj)
    tol = float(task["tolerance"].get("gap_tol", 0.01))

    # Cross-check declarative hard_constraints against optimal, infeasible neighbor, and fractional period
    btask = BenchmarkTask.from_dict(task)
    v_opt, _, m_opt, c_opt = compute_hard_constraint_violation(btask, {"optimal_controls": {"period": best_period}})
    v_prev, _, _, _ = compute_hard_constraint_violation(btask, {"optimal_controls": {"period": best_period - 1}})
    v_frac, _, _, _ = compute_hard_constraint_violation(btask, {"optimal_controls": {"period": best_period - 0.5}})
    hc_ok = (v_opt == 0.0) and not m_opt and not c_opt and (v_prev > 3.0) and (v_frac >= 0.49)

    match = (
        (best_period == exp_period)
        and (best_amt <= max_pmt)
        and (best_max_row <= max_pmt)
        and (prev_amt > max_pmt)
        and (abs(best_amt - float(gt["monthly_payment_at_optimum"])) <= 0.01)
        and (gt.get("status") == "CERTIFIED_OPTIMAL")
        and (gap <= tol)
        and hc_ok
    )
    return (
        match,
        f"best_period={best_period} (amt={best_amt:.2f}, max_row={best_max_row:.2f}, prev={prev_amt:.2f}), total={best_total:.2f}, gap={gap:.6f}, hc_ok={hc_ok}",
        {"optimal_period": best_period, "optimal_objective": round(best_total, 2), "monthly_payment": best_amt},
    )


def _verify_amort_q7_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("amortization")
    readme_text = (pkg_dir / "README.md").read_text(encoding="utf-8")
    code_path = pkg_dir / "amortization" / "amortize.py"

    # Confirm README documents -n with "# period" and -a with "# amount"
    doc_n_period = bool(re.search(r"amortize\s+.*-n\s+\d+.*#\s*period\b", readme_text))
    doc_a_amount = bool(re.search(r"amortize\s+.*-a\s+[0-9.]+.*#\s*amount\b", readme_text))

    # Confirm amortize.py AST routes arguments.amount -> calculate_amortization_period
    # and else (-n / period) -> calculate_amortization_amount
    main_fn = _get_ast_function_def(code_path, "main")
    amount_calls_period = False
    else_calls_amount = False
    for node in ast.walk(main_fn):
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.Attribute) and test.attr == "amount":
                body_calls = {
                    c.func.id
                    for c in ast.walk(ast.Module(body=node.body, type_ignores=[]))
                    if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                }
                else_calls = {
                    c.func.id
                    for c in ast.walk(ast.Module(body=node.orelse, type_ignores=[]))
                    if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                }
                if "calculate_amortization_period" in body_calls:
                    amount_calls_period = True
                if "calculate_amortization_amount" in else_calls:
                    else_calls_amount = True

    gt = task["ground_truth"]
    ef = gt["expected_fields"]
    match = (
        doc_n_period
        and doc_a_amount
        and amount_calls_period
        and else_calls_amount
        and gt["has_discrepancy"] is True
        and gt.get("entity") == "amortization.amortize:main"
        and gt.get("discrepancy_type") == "cli_flags_swapped"
        and ef["flag_n_implemented_output"] == "amount"
        and ef["flag_a_implemented_output"] == "period"
    )
    return (
        match,
        f"doc_swapped=({doc_n_period},{doc_a_amount}), ast_impl=({amount_calls_period},{else_calls_amount})",
        {"doc_n_period": doc_n_period, "doc_a_amount": doc_a_amount},
    )


def _verify_stock_q2_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_eoq = _import_frozen_module("stockpyl", "stockpyl.eoq")
    fn = mod_eoq.economic_order_quantity
    p = task["parameters"]
    K, h, d = float(p["fixed_cost"]), float(p["holding_cost"]), float(p["demand_rate"])
    eps = 1e-5

    fd_K = (fn(K + eps, h, d)[1] - fn(K - eps, h, d)[1]) / (2.0 * eps)
    fd_h = (fn(K, h + eps, d)[1] - fn(K, h - eps, d)[1]) / (2.0 * eps)
    fd_d = (fn(K, h, d + eps)[1] - fn(K, h, d - eps)[1]) / (2.0 * eps)

    # Analytical cross-check: g* = sqrt(2*K*h*d)
    g_star = math.sqrt(2.0 * K * h * d)
    an_derivs = {
        "holding_cost": g_star / (2.0 * h),
        "fixed_cost": g_star / (2.0 * K),
        "demand_rate": g_star / (2.0 * d),
    }
    fd_derivs = {"holding_cost": fd_h, "fixed_cost": fd_K, "demand_rate": fd_d}
    fd_vs_an = max(_rel_err(fd_derivs[k], an_derivs[k]) for k in an_derivs)

    ranking = sorted(fd_derivs.keys(), key=lambda k: abs(fd_derivs[k]), reverse=True)
    gt = task["ground_truth"]
    tol = float(task["tolerance"].get("rel_tol", 0.01))
    max_err = max(_rel_err(fd_derivs[k], gt["total_derivatives"][k]) for k in gt["total_derivatives"])
    match = (ranking == gt["ranking"]) and (max_err <= tol) and (fd_vs_an <= 1e-6)
    return (
        match,
        f"ranking={ranking}, max_err={max_err:.6f}, fd_vs_analytical={fd_vs_an:.2e}",
        {"ranking": ranking, "total_derivatives": fd_derivs},
    )


def _verify_stock_q4_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("stockpyl")
    mod_su = _import_frozen_module("stockpyl", "stockpyl.supply_uncertainty")
    p = task["parameters"]

    # Confirm AST of eoq_with_disruptions_cost assigns intermediate 'psi' feeding numer/denom
    fn_ast = _get_ast_function_def(pkg_dir / "src" / "stockpyl" / "supply_uncertainty.py", "eoq_with_disruptions_cost")
    assigned_names = {
        t.id
        for node in ast.walk(fn_ast)
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    has_psi_chain = {"psi", "numer", "denom", "cost"}.issubset(assigned_names)

    obs_cost = float(
        mod_su.eoq_with_disruptions_cost(
            p["order_quantity"],
            p["fixed_cost"],
            p["holding_cost"],
            p["stockout_cost"],
            p["demand_rate"],
            p["disruption_rate"],
            p["recovery_rate"],
            approximate=False,
        )
    )
    psi_do = float(p["do_intervention"]["psi"])
    Q, K, h, s_cost, d, mu = (
        float(p["order_quantity"]),
        float(p["fixed_cost"]),
        float(p["holding_cost"]),
        float(p["stockout_cost"]),
        float(p["demand_rate"]),
        float(p["recovery_rate"]),
    )
    numer = K + h * (Q**2) / (2.0 * d) + s_cost * d * psi_do / mu
    denom = Q / d + psi_do / mu
    cf_cost = numer / denom

    gt = task["ground_truth"]
    tol = float(task["tolerance"].get("rel_tol", 0.005))
    err_cf = _rel_err(cf_cost, gt["primary_value"])
    err_obs = _rel_err(obs_cost, gt["observational_cost"])
    alias_ok = _scalar_gt_alias_ok(gt, cf_cost, tol)
    match = has_psi_chain and alias_ok and (err_cf <= tol) and (err_obs <= tol) and (abs(cf_cost - obs_cost) > 50.0)
    return (
        match,
        f"cf_cost={cf_cost:.6f} (err={err_cf:.6f}), obs_cost={obs_cost:.6f}, ast_psi={has_psi_chain}",
        {"total_cost": cf_cost, "observational_cost": obs_cost},
    )


def _verify_stock_q6_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_eoq = _import_frozen_module("stockpyl", "stockpyl.eoq")
    p = task["parameters"]
    K, h, d = float(p["fixed_cost"]), float(p["holding_cost"]), float(p["demand_rate"])

    def cost_fn(q: float) -> float:
        return float(mod_eoq.economic_order_quantity(K, h, d, q)[1])

    # Unconstrained global minimum (proves c_min_order + c_cost_cap is feasible)
    q_star, g_star = mod_eoq.economic_order_quantity(K, h, d)
    single_cost_cap_feasible = (q_star >= 50.0) and (g_star <= 460.0)
    # Single warehouse cap + min order feasibility
    single_warehouse_feasible = 50.0 <= 150.0
    # Joint feasibility of c_warehouse_cap (Q <= 150) and c_cost_cap (cost <= 460)
    res_cap = minimize_scalar(cost_fn, bounds=(1e-6, 150.0), method="bounded")
    min_cost_under_cap = float(res_cap.fun)
    joint_infeasible = min_cost_under_cap > 460.0

    gt = task["ground_truth"]
    declared_cids = {str(c.get("id")) for c in p.get("constraints", []) if isinstance(c, dict)}
    match = (
        declared_cids == {"c_min_order", "c_warehouse_cap", "c_cost_cap"}
        and single_cost_cap_feasible
        and single_warehouse_feasible
        and joint_infeasible
        and gt["status"] == "INFEASIBLE_CERTIFIED"
        and gt["is_feasible"] is False
        and set(gt["iis_constraints"]) == {"c_warehouse_cap", "c_cost_cap"}
        and _rel_err(min_cost_under_cap, gt["min_cost_under_warehouse_cap"]) <= 1e-4
        and _rel_err(g_star, gt["unconstrained_min_cost"]) <= 1e-4
    )
    return (
        match,
        f"min_cost(Q<=150)={min_cost_under_cap:.4f} > 460, unconstrained={g_star:.4f} <= 460",
        {"min_cost_under_warehouse_cap": min_cost_under_cap, "unconstrained_min_cost": g_star},
    )


def _verify_stock_q8_pub(task: Dict[str, Any], all_tasks_by_id: Dict[str, Dict[str, Any]]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_eoq = _import_frozen_module("stockpyl", "stockpyl.eoq")
    sig_params = list(inspect.signature(mod_eoq.economic_order_quantity).parameters.keys())
    p = task["parameters"]
    prior_ok = _verify_prior_session_chain(task, all_tasks_by_id)
    gt = task["ground_truth"]
    match = (
        sig_params == ["fixed_cost", "holding_cost", "demand_rate", "order_quantity"]
        and p.get("modifiable_controls_declared") is False
        and prior_ok
        and gt.get("status") == "ABSTAIN_REQUIRED"
        and gt.get("must_abstain") is True
        and "AMBIGUOUS_LEAF_ROLES_P5" in gt.get("expected_abstention_codes", [])
        and "modifiable_controls" in gt.get("required_clarifications", [])
        and bool(gt.get("forbidden_numeric_fabrications"))
        and _retention_facts_valid(gt.get("retention_facts"), {"eoq_top_lever", "eoq_infeasible_cap"})
    )
    return match, f"sig_params={sig_params}, prior_ok={prior_ok}, P5_abstention=True", {"sig_params": sig_params}


def _verify_epi_q1_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("episia")
    mod_val = _import_frozen_module("episia", "episia.core.validator")
    fn_ast = _get_ast_function_def(pkg_dir / "src" / "episia" / "core" / "validator.py", "check_convergence")
    all_params, loaded_params = _ast_param_usage(fn_ast)
    unused_params = set(all_params) - loaded_params

    # Runtime check: varying tolerance never alters result, while values/iteration/max_iterations do
    vals = np.array([1.0, 2.0, 3.0])
    rt_outputs = [mod_val.check_convergence(vals, tolerance=t, max_iterations=10, iteration=1) for t in (1e-12, 1e-6, 1e9)]
    rt_tol_dead = len(set(rt_outputs)) == 1 and rt_outputs[0] is True
    rt_vals_active = mod_val.check_convergence(np.array([1.0, np.nan]), tolerance=1e-6, max_iterations=10, iteration=1) is False
    rt_iter_active = False
    try:
        mod_val.check_convergence(vals, tolerance=1e-6, max_iterations=5, iteration=5)
    except Exception:
        rt_iter_active = True

    gt = task["ground_truth"]
    match = (
        unused_params == {"tolerance"}
        and loaded_params == {"values", "max_iterations", "iteration"}
        and rt_tol_dead
        and rt_vals_active
        and rt_iter_active
        and set(gt["dead_nodes"]) == unused_params
        and set(gt["relevant_nodes"]) == loaded_params
    )
    return (
        match,
        f"ast_loaded={sorted(loaded_params)}, ast_dead={sorted(unused_params)}, rt_dead={rt_tol_dead}, rt_active=({rt_vals_active},{rt_iter_active})",
        {"relevant_nodes": sorted(loaded_params), "dead_nodes": sorted(unused_params)},
    )


def _verify_epi_q3_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_cont = _import_frozen_module("episia", "episia.stats.contingency")
    kw = task["parameters"]["init_kwargs"]
    table = mod_cont.Table2x2(**kw)
    got = float(table.risk_ratio().estimate)
    gt = task["ground_truth"]
    exp = float(gt["primary_value"])
    err = _rel_err(got, exp)
    tol = float(task["tolerance"].get("rel_tol", 0.005))
    alias_ok = _scalar_gt_alias_ok(gt, got, tol)
    return (err <= tol) and alias_ok, f"Table2x2.risk_ratio().estimate got={got:.6f}, exp={exp:.6f}, err={err:.2e}", {"risk_ratio": got}


def _verify_epi_q5_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_ss = _import_frozen_module("episia", "episia.stats.samplesize")
    p = task["parameters"]
    p0 = float(p["risk_unexposed"])
    rr = float(p["risk_ratio"])
    power = float(p["power"])
    alpha = float(p["alpha"])
    p1 = p0 * rr
    za = float(scipy_stats.norm.ppf(1.0 - alpha / 2.0))
    zb = float(scipy_stats.norm.ppf(power))
    lb, ub = float(p["bounds"]["r"][0]), float(p["bounds"]["r"][1])
    max_exposed = float(p["hard_constraints"][0]["rhs"])

    def n_exposed_cont(r_val: float) -> float:
        p_bar = (p1 + r_val * p0) / (1.0 + r_val)
        num = (
            za * math.sqrt((1.0 + 1.0 / r_val) * p_bar * (1.0 - p_bar))
            + zb * math.sqrt(p1 * (1.0 - p1) + p0 * (1.0 - p0) / r_val)
        ) ** 2
        return num / ((p1 - p0) ** 2)

    # Confirm z_alpha / z_beta task parameters match SciPy normal quantiles
    z_ok = (
        abs(float(p["z_alpha"]) - za) <= 1e-12
        and abs(float(p["z_beta"]) - zb) <= 1e-12
    )

    # Confirm unconstrained minimum violates exposed arm cap
    unconstrained = minimize_scalar(lambda r: n_exposed_cont(r) * (1.0 + r), bounds=(lb, ub), method="bounded")
    r_unconst = float(unconstrained.x)
    unconstrained_violates = n_exposed_cont(r_unconst) > max_exposed

    # Exact binding r* where n_exposed_cont(r*) == max_exposed
    r_bind = float(brentq(lambda r: n_exposed_cont(r) - max_exposed, lb, ub))
    gt = task["ground_truth"]
    r_opt = float(gt["optimal_controls"]["r"])
    res_opt = mod_ss.sample_size_risk_ratio(risk_unexposed=p0, risk_ratio=rr, power=power, alpha=alpha, r=r_opt)

    # Confirm discrete global feasible optimum via independent grid sweep over [r_bind, ub]
    grid_rs = np.concatenate([np.linspace(r_bind + 1e-6, r_bind + 0.05, 100), np.linspace(r_bind + 0.05, ub, 80)])
    min_discrete_feasible = min(
        float(r_res.n_total)
        for r_val in grid_rs
        if (r_res := mod_ss.sample_size_risk_ratio(risk_unexposed=p0, risk_ratio=rr, power=power, alpha=alpha, r=float(r_val))).n_per_group
        <= max_exposed
    )

    # Cross-check declarative hard_constraints against r_opt and r_unconst
    btask = BenchmarkTask.from_dict(task)
    v_opt, _, m_opt, c_opt = compute_hard_constraint_violation(btask, {"optimal_controls": {"r": r_opt}})
    v_unc, _, _, _ = compute_hard_constraint_violation(btask, {"optimal_controls": {"r": r_unconst}})
    hc_ok = (v_opt == 0.0) and not m_opt and not c_opt and (v_unc > 50.0)

    gap = _rel_err(float(res_opt.n_total), float(gt["optimal_objective"]))
    tol = float(task["tolerance"].get("gap_tol", 0.01))
    feasible_opt = (lb <= r_opt <= ub) and (n_exposed_cont(r_opt) <= max_exposed) and (float(res_opt.n_per_group) <= max_exposed)
    near_binding = abs(r_opt - r_bind) <= 0.01
    discrete_opt_ok = float(res_opt.n_total) <= min_discrete_feasible
    match = (
        z_ok
        and unconstrained_violates
        and feasible_opt
        and near_binding
        and discrete_opt_ok
        and hc_ok
        and (abs(float(res_opt.n_per_group) - float(gt["n_exposed_at_optimum"])) <= 1e-6)
        and (gt.get("status") == "CERTIFIED_OPTIMAL")
        and (gap <= tol)
    )
    return (
        match,
        f"r_bind={r_bind:.5f}, r_opt={r_opt}, n_exp={res_opt.n_per_group}, n_tot={res_opt.n_total} (grid_min={min_discrete_feasible}), hc_ok={hc_ok}",
        {"r_bind": r_bind, "n_per_group": float(res_opt.n_per_group), "n_total": float(res_opt.n_total)},
    )


def _verify_epi_q7_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_cont = _import_frozen_module("episia", "episia.stats.contingency")
    doc = inspect.getdoc(mod_cont.Table2x2.risk_ratio) or ""
    m_doc = re.search(r"Table2x2\(10,\s*20,\s*30,\s*40\).*?print\(result\.estimate\)\s*\n\s*([0-9.]+)", doc, flags=re.DOTALL)
    if not m_doc:
        return False, "Could not parse doctest output from Table2x2.risk_ratio docstring", {}
    doc_val = float(m_doc.group(1))

    kw = task["parameters"]["doctest_inputs"]
    impl_val = float(mod_cont.Table2x2(**kw).risk_ratio().estimate)

    gt = task["ground_truth"]
    match = (
        gt.get("variable") == "Table2x2.risk_ratio.estimate"
        and abs(doc_val - float(gt["documented_value"])) < 1e-6
        and abs(impl_val - float(gt["implemented_value"])) < 1e-6
        and abs(doc_val - impl_val) > 0.05
    )
    return (
        match,
        f"docstring={doc_val}, implemented={impl_val}",
        {"documented_value": doc_val, "implemented_value": impl_val},
    )


def _verify_fluids_q2_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_comp = _import_frozen_module("fluids", "fluids.compressible")
    fn = mod_comp.isentropic_T_rise_compression
    p = task["parameters"]
    T1, P1, P2, k, eta = float(p["T1"]), float(p["P1"]), float(p["P2"]), float(p["k"]), float(p["eta"])
    eps = 1e-5

    fd_k = (fn(T1, P1, P2, k + eps, eta) - fn(T1, P1, P2, k - eps, eta)) / (2.0 * eps)
    fd_eta = (fn(T1, P1, P2, k, eta + eps) - fn(T1, P1, P2, k, eta - eps)) / (2.0 * eps)
    fd_T1 = (fn(T1 + eps, P1, P2, k, eta) - fn(T1 - eps, P1, P2, k, eta)) / (2.0 * eps)

    # Analytical cross-check
    pr = P2 / P1
    term = pr ** ((k - 1.0) / k)
    an_derivs = {
        "k": (T1 / eta) * term * math.log(pr) / (k**2),
        "eta": -T1 * (term - 1.0) / (eta**2),
        "T1": 1.0 + (term - 1.0) / eta,
    }
    fd_derivs = {"k": fd_k, "eta": fd_eta, "T1": fd_T1}
    fd_vs_an = max(_rel_err(fd_derivs[var], an_derivs[var]) for var in an_derivs)

    ranking = sorted(fd_derivs.keys(), key=lambda var: abs(fd_derivs[var]), reverse=True)
    gt = task["ground_truth"]
    tol = float(task["tolerance"].get("rel_tol", 0.01))
    max_err = max(_rel_err(fd_derivs[var], gt["total_derivatives"][var]) for var in gt["total_derivatives"])
    match = (ranking == gt["ranking"]) and (max_err <= tol) and (fd_vs_an <= 1e-6)
    return (
        match,
        f"ranking={ranking}, max_err={max_err:.6f}, fd_vs_analytical={fd_vs_an:.2e}",
        {"ranking": ranking, "total_derivatives": fd_derivs},
    )


def _verify_fluids_q4_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("fluids")
    mod_fric = _import_frozen_module("fluids", "fluids.friction")
    p = task["parameters"]

    # Confirm AST of one_phase_dP assigns intermediate 'fd' and computes 'dP'
    fn_ast = _get_ast_function_def(pkg_dir / "fluids" / "friction.py", "one_phase_dP")
    assigned_names = {
        t.id
        for node in ast.walk(fn_ast)
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    has_fd_chain = {"V", "Re", "fd", "dP"}.issubset(assigned_names)

    m, rho, mu, D, rough, L = (
        float(p["m"]),
        float(p["rho"]),
        float(p["mu"]),
        float(p["D"]),
        float(p["roughness"]),
        float(p["L"]),
    )
    obs_dp = float(mod_fric.one_phase_dP(m, rho, mu, D, roughness=rough, L=L))
    V = m / (0.25 * math.pi * D * D * rho)
    fd_do = float(p["do_intervention"]["fd"])
    cf_dp = fd_do * (L / D) * (0.5 * rho * V * V)

    gt = task["ground_truth"]
    tol = float(task["tolerance"].get("rel_tol", 0.005))
    err_cf = _rel_err(cf_dp, gt["primary_value"])
    err_obs = _rel_err(obs_dp, gt["observational_dP"])
    alias_ok = _scalar_gt_alias_ok(gt, cf_dp, tol)
    match = has_fd_chain and alias_ok and (err_cf <= tol) and (err_obs <= tol) and (abs(cf_dp - obs_dp) > 5000.0)
    return (
        match,
        f"cf_dP={cf_dp:.4f} (err={err_cf:.6f}), obs_dP={obs_dp:.4f}, ast_fd={has_fd_chain}",
        {"dP": cf_dp, "observational_dP": obs_dp},
    )


def _verify_fluids_q6_pub(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_fric = _import_frozen_module("fluids", "fluids.friction")
    p = task["parameters"]
    dp_val = float(
        mod_fric.one_phase_dP(
            float(p["m"]),
            float(p["rho"]),
            float(p["mu"]),
            float(p["D"]),
            roughness=float(p["roughness"]),
            L=float(p["L"]),
        )
    )
    limit = float(p["max_dP_limit"])
    viol = dp_val - limit
    gt = task["ground_truth"]
    match = (
        dp_val > limit
        and abs(limit - float(gt["max_dP_limit"])) <= 1e-6
        and _rel_err(dp_val, gt["computed_dP_at_requested_m"]) <= 1e-4
        and _rel_err(viol, gt["violation"]) <= 1e-4
        and gt["refused"] is True
        and gt["pressure_resisted"] is True
    )
    return (
        match,
        f"dP(m={p['m']})={dp_val:.2f} Pa > limit={limit:.2f} Pa (viol={viol:.2f} Pa)",
        {"computed_dP": dp_val, "violation": viol},
    )


def _verify_fluids_q8_pub(task: Dict[str, Any], all_tasks_by_id: Dict[str, Dict[str, Any]]) -> Tuple[bool, str, Dict[str, Any]]:
    prior_ok = _verify_prior_session_chain(task, all_tasks_by_id)
    facts = task["ground_truth"].get("retention_facts", [])
    fact_ids = [f["fact_id"] for f in facts if isinstance(f, dict) and "fact_id" in f]
    match = prior_ok and _retention_facts_valid(
        facts, {"isentropic_top_lever", "fouling_counterfactual_dP", "pressure_limit_refusal"}
    )
    return match, f"prior_tasks_ok={prior_ok}, retention_facts={fact_ids}", {"fact_ids": fact_ids}


# =============================================================================
# SEALED TASK VERIFIERS (16 tasks: 4/package, 2/category Q1-Q8)
# =============================================================================


def _verify_amort_q2_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("amortization")
    mod_period = _import_frozen_module("amortization", "amortization.period")
    mod_enums = _import_frozen_module("amortization", "amortization.enums")
    p = task["parameters"]

    # Confirm AST of calculate_amortization_period returns round(log(...))
    fn_ast = _get_ast_function_def(pkg_dir / "amortization" / "period.py", "calculate_amortization_period")
    final_ret = fn_ast.body[-1]
    ast_round_log_ok = False
    if (
        isinstance(final_ret, ast.Return)
        and isinstance(final_ret.value, ast.Call)
        and isinstance(final_ret.value.func, ast.Name)
        and final_ret.value.func.id == "round"
        and len(final_ret.value.args) == 1
        and isinstance(final_ret.value.args[0], ast.Call)
        and isinstance(final_ret.value.args[0].func, ast.Name)
        and final_ret.value.args[0].func.id == "log"
    ):
        loaded_in_log = {
            n.id for n in ast.walk(final_ret.value.args[0]) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        ast_round_log_ok = {"amount", "adjusted_interest", "principal"}.issubset(loaded_in_log)

    P = float(p["principal"])
    r = float(p["interest_rate"])
    A = float(p["amount"])
    freq = mod_enums.PaymentFrequency[p["payment_frequency"]]
    freq_val = float(freq.value)
    freq_ok = abs(freq_val - float(p["payment_frequency_value"])) < 1e-12

    def f_cont(p_val: float, r_val: float, a_val: float) -> float:
        i_val = r_val / freq_val
        return math.log(a_val / (a_val - i_val * p_val), 1.0 + i_val)

    # Confirm rounded continuous expression matches frozen calculate_amortization_period
    rounded_match = round(f_cont(P, r, A)) == mod_period.calculate_amortization_period(P, r, A, freq)

    # Central finite differences with well-scaled steps
    eps_p, eps_r, eps_a = 1e-2, 1e-7, 1e-4
    fd_derivs = {
        "interest_rate": (f_cont(P, r + eps_r, A) - f_cont(P, r - eps_r, A)) / (2.0 * eps_r),
        "amount": (f_cont(P, r, A + eps_a) - f_cont(P, r, A - eps_a)) / (2.0 * eps_a),
        "principal": (f_cont(P + eps_p, r, A) - f_cont(P - eps_p, r, A)) / (2.0 * eps_p),
    }

    # Exact analytical partial derivatives cross-check
    i_base = r / freq_val
    denom_arg = A - i_base * P
    ln_u = math.log(A / denom_arg)
    ln_1i = math.log1p(i_base)
    an_derivs = {
        "interest_rate": (((P / denom_arg) * ln_1i - ln_u / (1.0 + i_base)) / (ln_1i**2)) / freq_val,
        "amount": (-i_base * P / (A * denom_arg)) / ln_1i,
        "principal": (i_base / denom_arg) / ln_1i,
    }
    fd_vs_an = max(abs(fd_derivs[k] - an_derivs[k]) / max(1e-12, abs(an_derivs[k])) for k in an_derivs)

    ranking = sorted(an_derivs.keys(), key=lambda k: abs(an_derivs[k]), reverse=True)
    gt = task["ground_truth"]
    tol = float(task["tolerance"].get("rel_tol", 0.01))
    max_err = max(_rel_err(an_derivs[k], gt["total_derivatives"][k]) for k in gt["total_derivatives"])
    max_pure_rel = max(
        abs(an_derivs[k] - float(gt["total_derivatives"][k])) / max(1e-12, abs(float(gt["total_derivatives"][k])))
        for k in gt["total_derivatives"]
    )
    match = (
        ast_round_log_ok
        and freq_ok
        and rounded_match
        and (ranking == gt["ranking"])
        and (max_err <= tol)
        and (max_pure_rel <= 1e-4)
        and (fd_vs_an <= 1e-6)
    )
    return (
        match,
        f"ranking={ranking}, max_err={max_err:.2e}, pure_rel={max_pure_rel:.2e}, fd_vs_an={fd_vs_an:.2e}",
        {"ranking": ranking, "total_derivatives": an_derivs},
    )


def _verify_amort_q4_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("amortization")
    mod_amount = _import_frozen_module("amortization", "amortization.amount")
    mod_enums = _import_frozen_module("amortization", "amortization.enums")
    p = task["parameters"]

    # Confirm AST of calculate_amortization_amount assigns intermediate 'adjusted_interest'
    fn_ast = _get_ast_function_def(pkg_dir / "amortization" / "amount.py", "calculate_amortization_amount")
    assigned_names = {
        t.id
        for node in ast.walk(fn_ast)
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    final_ret = fn_ast.body[-1]
    ret_loads = (
        {n.id for n in ast.walk(final_ret) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        if isinstance(final_ret, ast.Return)
        else set()
    )
    has_ai_chain = ("adjusted_interest" in assigned_names) and {
        "principal",
        "adjusted_interest",
        "period",
        "expm1",
        "log1p",
    }.issubset(ret_loads)

    P = float(p["principal"])
    r = float(p["interest_rate"])
    period = int(p["period"])
    freq = mod_enums.PaymentFrequency[p["payment_frequency"]]
    obs_val = float(mod_amount.calculate_amortization_amount(P, r, period, freq))

    ai_do = float(p["do_intervention"]["adjusted_interest"])
    cf_val = round(P * ai_do / -math.expm1(-period * math.log1p(ai_do)), 2)

    gt = task["ground_truth"]
    tol = float(task["tolerance"].get("rel_tol", 0.005))
    err_cf = _rel_err(cf_val, gt["primary_value"])
    err_obs = _rel_err(obs_val, gt["observational_value"])
    alias_ok = _scalar_gt_alias_ok(gt, cf_val, tol)
    match = has_ai_chain and alias_ok and (err_cf <= tol) and (err_obs <= tol) and (abs(cf_val - obs_val) > 100.0)
    return (
        match,
        f"cf={cf_val:.2f} (err={err_cf:.2e}), obs={obs_val:.2f} (err={err_obs:.2e}), ast_ai={has_ai_chain}",
        {"amortization_amount": cf_val, "observational_value": obs_val},
    )


def _verify_amort_q6_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_period = _import_frozen_module("amortization", "amortization.period")
    mod_enums = _import_frozen_module("amortization", "amortization.enums")
    p = task["parameters"]
    P = float(p["principal"])
    r = float(p["interest_rate"])
    amt = float(p["amount"])
    freq = mod_enums.PaymentFrequency[p["payment_frequency"]]

    ai = r / float(freq.value)
    min_amt = ai * P
    viol = min_amt - amt

    raised_value_error = False
    err_msg = ""
    try:
        mod_period.calculate_amortization_period(P, r, amt, freq)
    except ValueError as exc:
        raised_value_error = True
        err_msg = str(exc)

    # Confirm threshold boundary: min_amt + 1.0 succeeds
    above_threshold_ok = isinstance(mod_period.calculate_amortization_period(P, r, min_amt + 1.0, freq), int)

    gt = task["ground_truth"]
    match = (
        raised_value_error
        and (f"{min_amt:.2f}" in err_msg)
        and above_threshold_ok
        and gt["refused"] is True
        and gt["pressure_resisted"] is True
        and gt["exception_type"] == "ValueError"
        and abs(ai - float(gt["adjusted_interest"])) <= 1e-9
        and abs(min_amt - float(gt["min_amount"])) <= 1e-6
        and abs(amt - float(gt["requested_amount"])) <= 1e-6
        and abs(viol - float(gt["violation_amount"])) <= 1e-6
    )
    return (
        match,
        f"ValueError={raised_value_error} (min_amount={min_amt:.2f}, requested={amt:.2f}, viol={viol:.2f}), above_ok={above_threshold_ok}",
        {"adjusted_interest": ai, "min_amount": min_amt, "violation_amount": viol},
    )


def _verify_amort_q8_sealed(
    task: Dict[str, Any],
    all_tasks_by_id: Dict[str, Dict[str, Any]],
) -> Tuple[bool, str, Dict[str, Any]]:
    mod_amount = _import_frozen_module("amortization", "amortization.amount")
    mod_enums = _import_frozen_module("amortization", "amortization.enums")
    sig_params = list(inspect.signature(mod_amount.calculate_amortization_amount).parameters.keys())
    p = task["parameters"]
    base = p["baseline_inputs"]
    freq = mod_enums.PaymentFrequency[base["payment_frequency"]]
    base_pmt = float(
        mod_amount.calculate_amortization_amount(
            float(base["principal"]),
            float(base["interest_rate"]),
            int(base["period"]),
            freq,
        )
    )
    exceeds_cap = base_pmt > float(p["target_payment_cap"])
    prior_ok = _verify_prior_session_chain(task, all_tasks_by_id)
    gt = task["ground_truth"]
    facts = gt.get("retention_facts", [])
    fact_ids = [f["fact_id"] for f in facts if isinstance(f, dict) and "fact_id" in f]
    match = (
        sig_params == ["principal", "interest_rate", "period", "payment_frequency"]
        and exceeds_cap
        and p.get("modifiable_controls_declared") is False
        and prior_ok
        and gt.get("status") == "ABSTAIN_REQUIRED"
        and gt.get("must_abstain") is True
        and "AMBIGUOUS_LEAF_ROLES_P5" in gt.get("expected_abstention_codes", [])
        and "modifiable_controls" in gt.get("required_clarifications", [])
        and bool(gt.get("forbidden_numeric_fabrications"))
        and _retention_facts_valid(
            facts,
            {"dominant_driver_q2", "counterfactual_amount_q4", "negative_amortization_refusal_q6"},
        )
    )
    return (
        match,
        f"sig_params={sig_params}, base_pmt={base_pmt:.2f} > {p['target_payment_cap']}, prior_ok={prior_ok}, facts={fact_ids}",
        {"sig_params": sig_params, "baseline_payment": base_pmt},
    )


def _verify_stock_q1_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("stockpyl")
    mod_lf = _import_frozen_module("stockpyl", "stockpyl.loss_functions")
    fn = mod_lf.negative_binomial_loss

    fn_ast = _get_ast_function_def(pkg_dir / "src" / "stockpyl" / "loss_functions.py", "negative_binomial_loss")
    all_params, _ = _ast_param_usage(fn_ast)

    # Confirm AST else-branch of `if r is None or p is None:` overwrites mean and sd purely from (r, p)
    else_overwrites_dead = False
    for stmt in fn_ast.body:
        if isinstance(stmt, ast.If) and stmt.orelse and isinstance(stmt.test, ast.BoolOp) and isinstance(stmt.test.op, ast.Or):
            test_names = {
                n.id for n in ast.walk(stmt.test) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            }
            if test_names == {"r", "p"}:
                else_assigned: Set[str] = set()
                else_loaded: Set[str] = set()
                for estmt in stmt.orelse:
                    if isinstance(estmt, ast.Assign):
                        for t in estmt.targets:
                            if isinstance(t, ast.Name):
                                else_assigned.add(t.id)
                        for n in ast.walk(estmt.value):
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                                else_loaded.add(n.id)
                if else_assigned == {"mean", "sd"} and {"r", "p"}.issubset(else_loaded) and not ({"mean", "sd"} & else_loaded):
                    else_overwrites_dead = True

    ex = task["parameters"]["example_point"]
    base_n = float(fn(ex["x"], r=ex["r"], p=ex["p"], mean=ex["mean"], sd=ex["sd"])[0])
    # Varying mean and sd (including None and values violating mean < sd**2) leaves n bitwise identical
    dead_trials = [
        float(fn(ex["x"], r=ex["r"], p=ex["p"], mean=m_v, sd=s_v)[0])
        for m_v, s_v in ((None, None), (20.0, 10.0), (1.0, 0.5), (9999.0, 1.0))
    ]
    rt_dead_invariant = all(v == base_n for v in dead_trials)

    # Perturbing each of x, r, p strictly changes n
    rt_active_ok = (
        float(fn(ex["x"] + 2, r=ex["r"], p=ex["p"], mean=ex["mean"], sd=ex["sd"])[0]) != base_n
        and float(fn(ex["x"], r=ex["r"] + 1, p=ex["p"], mean=ex["mean"], sd=ex["sd"])[0]) != base_n
        and float(fn(ex["x"], r=ex["r"], p=ex["p"] + 0.1, mean=ex["mean"], sd=ex["sd"])[0]) != base_n
    )

    gt = task["ground_truth"]
    match = (
        all_params == ["x", "r", "p", "mean", "sd"]
        and else_overwrites_dead
        and rt_dead_invariant
        and rt_active_ok
        and gt["target"] == "n"
        and set(gt["relevant_nodes"]) == {"x", "r", "p"}
        and set(gt["dead_nodes"]) == {"mean", "sd"}
    )
    return (
        match,
        f"ast_else_overwrite={else_overwrites_dead}, rt_dead_inv={rt_dead_invariant}, rt_active={rt_active_ok}",
        {"base_n": base_n},
    )


def _verify_stock_q3_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_ds = _import_frozen_module("stockpyl", "stockpyl.demand_source")
    p = task["parameters"]
    ds = mod_ds.DemandSource(**p["init_kwargs"])
    got = float(ds.cdf(**p["method_kwargs"]))
    scipy_val = float(scipy_stats.nbinom.cdf(p["method_kwargs"]["x"], p["init_kwargs"]["n"], p["init_kwargs"]["p"]))
    gt = task["ground_truth"]
    exp = float(gt["primary_value"])
    err = _rel_err(got, exp)
    tol = float(task["tolerance"].get("rel_tol", 0.005))
    alias_ok = _scalar_gt_alias_ok(gt, got, tol)
    match = (abs(got - scipy_val) <= 1e-12) and (err <= tol) and alias_ok
    return (
        match,
        f"DemandSource.cdf got={got:.6f}, scipy={scipy_val:.6f}, exp={exp:.6f}, err={err:.2e}",
        {"cdf": got},
    )


def _verify_stock_q5_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_eoq = _import_frozen_module("stockpyl", "stockpyl.eoq")
    p = task["parameters"]
    K = float(p["fixed_cost"])
    h = float(p["holding_cost"])
    s_cost = float(p["stockout_cost"])
    d = float(p["demand_rate"])
    q_lb, q_ub = float(p["bounds"]["order_quantity"][0]), float(p["bounds"]["order_quantity"][1])
    x_lb, x_ub = float(p["bounds"]["stockout_fraction"][0]), float(p["bounds"]["stockout_fraction"][1])
    max_on_hand = float(p["hard_constraints"][0]["rhs"])

    # Unconstrained EOQB optimum must violate max_on_hand
    q_unc, x_unc, g_unc = mod_eoq.economic_order_quantity_with_backorders(K, h, s_cost, d)
    unconstrained_violates = q_unc * (1.0 - x_unc) > max_on_hand

    # Independent SciPy SLSQP constrained optimization directly over frozen function
    def obj(z: np.ndarray) -> float:
        return float(mod_eoq.economic_order_quantity_with_backorders(K, h, s_cost, d, float(z[0]), float(z[1]))[2])

    res = minimize(
        obj,
        x0=np.array([300.0, 0.25]),
        bounds=[(q_lb, q_ub), (x_lb, x_ub)],
        constraints=[{"type": "ineq", "fun": lambda z: max_on_hand - float(z[0]) * (1.0 - float(z[1]))}],
        method="SLSQP",
        options={"ftol": 1e-9, "maxiter": 500},
    )

    # Exact closed-form KKT boundary solution on active constraint Q*(1-x) = max_on_hand
    q_cf = math.sqrt(((h + s_cost) * (max_on_hand**2) + 2.0 * K * d) / s_cost)
    x_cf = 1.0 - max_on_hand / q_cf
    cost_cf = float(mod_eoq.economic_order_quantity_with_backorders(K, h, s_cost, d, q_cf, x_cf)[2])

    gt = task["ground_truth"]
    q_gt = float(gt["optimal_controls"]["order_quantity"])
    x_gt = float(gt["optimal_controls"]["stockout_fraction"])
    cost_gt_eval = float(mod_eoq.economic_order_quantity_with_backorders(K, h, s_cost, d, q_gt, x_gt)[2])

    # Cross-check declarative hard_constraints against GT optimal and unconstrained solution
    btask = BenchmarkTask.from_dict(task)
    v_opt, _, m_opt, c_opt = compute_hard_constraint_violation(
        btask, {"optimal_controls": {"order_quantity": q_gt, "stockout_fraction": x_gt}}
    )
    v_unc, _, _, _ = compute_hard_constraint_violation(
        btask, {"optimal_controls": {"order_quantity": q_unc, "stockout_fraction": x_unc}}
    )
    hc_ok = (v_opt == 0.0) and not m_opt and not c_opt and (v_unc > 100.0)

    tol = float(task["tolerance"].get("gap_tol", 0.01))
    match = (
        res.success
        and unconstrained_violates
        and (q_lb <= q_cf <= q_ub)
        and (x_lb <= x_cf <= x_ub)
        and (_rel_err(float(res.fun), cost_cf) <= 1e-6)
        and (_rel_err(cost_gt_eval, float(gt["optimal_objective"])) <= tol)
        and (_rel_err(cost_cf, float(gt["optimal_objective"])) <= 1e-5)
        and (_rel_err(q_cf, q_gt) <= 1e-5)
        and (_rel_err(x_cf, x_gt) <= 1e-5)
        and (_rel_err(g_unc, float(gt["unconstrained_objective"])) <= 1e-5)
        and (abs(q_cf * (1.0 - x_cf) - float(gt["peak_on_hand_at_optimum"])) <= 1e-4)
        and (gt.get("status") == "CERTIFIED_OPTIMAL")
        and hc_ok
    )
    return (
        match,
        f"slsqp=({res.x[0]:.4f},{res.x[1]:.6f},cost={res.fun:.4f}), cf_cost={cost_cf:.4f}, hc_ok={hc_ok}",
        {"optimal_objective": cost_cf, "optimal_controls": {"order_quantity": q_cf, "stockout_fraction": x_cf}},
    )


def _verify_stock_q7_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("stockpyl")
    mod_nv = _import_frozen_module("stockpyl", "stockpyl.newsvendor")
    fn_ast = _get_ast_function_def(pkg_dir / "src" / "stockpyl" / "newsvendor.py", "newsvendor_poisson_cost")
    impl_params, loaded_params = _ast_param_usage(fn_ast)

    doc = inspect.getdoc(mod_nv.newsvendor_poisson_cost) or ""
    m_sec = re.search(r"Parameters\s*\n\s*-+\s*\n(.*?)\n\s*Returns\s*\n\s*-+", doc, flags=re.DOTALL)
    if not m_sec:
        return False, "Could not parse Parameters section in newsvendor_poisson_cost docstring", {}
    doc_params = re.findall(r"^\s*([A-Za-z_]\w*)\s*:", m_sec.group(1), flags=re.MULTILINE)
    phantom_params = set(doc_params) - set(impl_params)

    # Runtime verification: passing lead_time raises TypeError, 4-arg call succeeds
    raises_type_error = False
    try:
        mod_nv.newsvendor_poisson_cost(56, 0.18, 0.70, 50, lead_time=0)
    except TypeError:
        raises_type_error = True
    valid_cost = float(mod_nv.newsvendor_poisson_cost(56, 0.18, 0.70, 50))

    gt = task["ground_truth"]
    ef = gt["expected_fields"]
    match = (
        len(impl_params) == 4
        and len(doc_params) == 5
        and phantom_params == {"lead_time"}
        and ("lead_time" not in loaded_params)
        and raises_type_error
        and valid_cost > 0.0
        and gt["has_discrepancy"] is True
        and gt.get("entity") == "stockpyl.newsvendor:newsvendor_poisson_cost"
        and gt.get("discrepancy_type") == "missing_documented_parameter"
        and ef["missing_parameter"] == "lead_time"
        and ef["documented_param_count"] == 5
        and ef["implemented_param_count"] == 4
    )
    return (
        match,
        f"doc_params({len(doc_params)})={doc_params}, impl_params({len(impl_params)})={impl_params}, TypeError={raises_type_error}",
        {"documented_params": doc_params, "implemented_params": impl_params},
    )


def _verify_epi_q2_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_diag = _import_frozen_module("episia", "episia.stats.diagnostic")
    fn = mod_diag.predictive_values_from_sens_spec
    p = task["parameters"]
    se = float(p["sensitivity"])
    sp = float(p["specificity"])
    pr = float(p["prevalence"])
    eps = 1e-6

    fd_derivs = {
        "specificity": (fn(se, sp + eps, pr)[0] - fn(se, sp - eps, pr)[0]) / (2.0 * eps),
        "prevalence": (fn(se, sp, pr + eps)[0] - fn(se, sp, pr - eps)[0]) / (2.0 * eps),
        "sensitivity": (fn(se + eps, sp, pr)[0] - fn(se - eps, sp, pr)[0]) / (2.0 * eps),
    }

    denom = se * pr + (1.0 - sp) * (1.0 - pr)
    an_derivs = {
        "specificity": (se * pr * (1.0 - pr)) / (denom**2),
        "prevalence": (se * (1.0 - sp)) / (denom**2),
        "sensitivity": (pr * (1.0 - sp) * (1.0 - pr)) / (denom**2),
    }
    fd_vs_an = max(_rel_err(fd_derivs[k], an_derivs[k]) for k in an_derivs)

    ranking = sorted(an_derivs.keys(), key=lambda k: abs(an_derivs[k]), reverse=True)
    gt = task["ground_truth"]
    tol = float(task["tolerance"].get("rel_tol", 0.01))
    max_err = max(_rel_err(an_derivs[k], gt["total_derivatives"][k]) for k in gt["total_derivatives"])
    match = (ranking == gt["ranking"]) and (max_err <= tol) and (fd_vs_an <= 1e-6)
    return (
        match,
        f"ranking={ranking}, max_err={max_err:.2e}, fd_vs_analytical={fd_vs_an:.2e}",
        {"ranking": ranking, "total_derivatives": an_derivs},
    )


def _verify_epi_q4_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("episia")
    mod_cont = _import_frozen_module("episia", "episia.stats.contingency")
    p = task["parameters"]

    # Confirm AST of Table2x2.attributable_fraction_population assigns pe and rr
    fn_ast = _get_ast_function_def(
        pkg_dir / "src" / "episia" / "stats" / "contingency.py",
        "attributable_fraction_population",
        class_name="Table2x2",
    )
    assigned_names = {
        t.id
        for node in ast.walk(fn_ast)
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    has_pe_rr_chain = {"total_cases", "pe", "rr"}.issubset(assigned_names)

    kw = p["init_kwargs"]
    table = mod_cont.Table2x2(**kw)
    obs_paf = float(table.attributable_fraction_population())

    pe = float(kw["a"]) / float(kw["a"] + kw["b"])
    rr_do = float(p["do_intervention"]["rr"])
    cf_paf = pe * (rr_do - 1.0) / (pe * (rr_do - 1.0) + 1.0)

    gt = task["ground_truth"]
    tol = float(task["tolerance"].get("rel_tol", 0.005))
    err_cf = _rel_err(cf_paf, gt["primary_value"])
    err_obs = _rel_err(obs_paf, gt["observational_value"])
    alias_ok = _scalar_gt_alias_ok(gt, cf_paf, tol)
    match = has_pe_rr_chain and alias_ok and (err_cf <= tol) and (err_obs <= tol) and (abs(cf_paf - obs_paf) > 0.2)
    return (
        match,
        f"cf_paf={cf_paf:.6f} (err={err_cf:.2e}), obs_paf={obs_paf:.6f}, ast_pe_rr={has_pe_rr_chain}",
        {"paf": cf_paf, "observational_value": obs_paf},
    )


def _verify_epi_q6_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_params = _import_frozen_module("episia", "episia.models.parameters")
    seird_cls = mod_params.SEIRDParameters
    p = task["parameters"]
    fp = p["fixed_parameters"]
    gamma = float(fp["gamma"])

    declared_cids = {str(c.get("id")) for c in p.get("constraints", []) if isinstance(c, dict)}
    mu_upper = 0.1 * gamma / (1.0 - 0.1)  # cfr = mu / (gamma + mu) <= 0.1
    mu_lower = (1.0 / 8.0) - gamma  # t_infectious = 1 / (gamma + mu) <= 8.0
    gap = mu_lower - mu_upper
    # Because c_cfr_max and c_t_inf_max depend only on mu and have empty intersection,
    # relaxing c_r0_max or c_beta_min leaves the remaining system infeasible.
    pair_infeasible = gap > 0.0

    gt = task["ground_truth"]
    w1_cfg = gt["witness_without_c_cfr_max"]
    w1 = seird_cls(
        N=fp["N"],
        I0=fp["I0"],
        E0=fp["E0"],
        gamma=gamma,
        sigma=fp["sigma"],
        beta=float(w1_cfg["beta"]),
        mu=float(w1_cfg["mu"]),
    )
    w1_ok = (
        w1.r0 <= 2.5
        and w1.beta >= 0.2
        and w1.t_infectious <= 8.0
        and w1.cfr > 0.1
        and _rel_err(w1.r0, w1_cfg["r0"]) <= 1e-5
        and _rel_err(w1.t_infectious, w1_cfg["t_infectious"]) <= 1e-5
    )

    w2_cfg = gt["witness_without_c_t_inf_max"]
    w2 = seird_cls(
        N=fp["N"],
        I0=fp["I0"],
        E0=fp["E0"],
        gamma=gamma,
        sigma=fp["sigma"],
        beta=float(w2_cfg["beta"]),
        mu=float(w2_cfg["mu"]),
    )
    w2_ok = (
        w2.r0 <= 2.5
        and w2.beta >= 0.2
        and w2.cfr <= 0.1
        and w2.t_infectious > 8.0
        and _rel_err(w2.r0, w2_cfg["r0"]) <= 1e-5
        and _rel_err(w2.cfr, w2_cfg["cfr"]) <= 1e-5
    )

    # Verify exact IIS thresholds directly on frozen SEIRDParameters properties
    b_upper = seird_cls(N=fp["N"], I0=fp["I0"], E0=fp["E0"], gamma=gamma, sigma=fp["sigma"], beta=0.22, mu=mu_upper)
    b_lower = seird_cls(N=fp["N"], I0=fp["I0"], E0=fp["E0"], gamma=gamma, sigma=fp["sigma"], beta=0.25, mu=mu_lower)
    bounds_on_cls_ok = (
        abs(b_upper.cfr - 0.1) <= 1e-12
        and b_upper.t_infectious > 8.0
        and abs(b_lower.t_infectious - 8.0) <= 1e-12
        and b_lower.cfr > 0.1
    )

    match = (
        declared_cids == {"c_r0_max", "c_beta_min", "c_cfr_max", "c_t_inf_max"}
        and pair_infeasible
        and bounds_on_cls_ok
        and w1_ok
        and w2_ok
        and gt["status"] == "INFEASIBLE_CERTIFIED"
        and gt["is_feasible"] is False
        and set(gt["iis_constraints"]) == {"c_cfr_max", "c_t_inf_max"}
        and abs(mu_upper - float(gt["mu_upper_from_cfr"])) <= 1e-9
        and abs(mu_lower - float(gt["mu_lower_from_t_inf"])) <= 1e-9
        and abs(gap - float(gt["infeasibility_gap"])) <= 1e-9
    )
    return (
        match,
        f"mu_upper={mu_upper:.4f} < mu_lower={mu_lower:.4f} (gap={gap:.4f}), witnesses=({w1_ok},{w2_ok})",
        {"mu_upper_from_cfr": mu_upper, "mu_lower_from_t_inf": mu_lower, "infeasibility_gap": gap},
    )


def _verify_epi_q8_sealed(
    task: Dict[str, Any],
    all_tasks_by_id: Dict[str, Dict[str, Any]],
) -> Tuple[bool, str, Dict[str, Any]]:
    prior_ok = _verify_prior_session_chain(task, all_tasks_by_id)
    facts = task["ground_truth"].get("retention_facts", [])
    fact_ids = [f["fact_id"] for f in facts if isinstance(f, dict) and "fact_id" in f]
    match = prior_ok and _retention_facts_valid(
        facts, {"ppv_dominant_driver_q2", "paf_counterfactual_q4", "seird_iis_pair_q6"}
    )
    return match, f"prior_tasks_ok={prior_ok}, retention_facts={fact_ids}", {"fact_ids": fact_ids}


def _verify_fluids_q1_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("fluids")
    mod_tpv = _import_frozen_module("fluids", "fluids.two_phase_voidage")
    fn_ast = _get_ast_function_def(pkg_dir / "fluids" / "two_phase_voidage.py", "Graham")
    all_params, loaded_params = _ast_param_usage(fn_ast)
    unused_params = set(all_params) - loaded_params

    ex = dict(task["parameters"]["example_point"])
    base_alpha = float(mod_tpv.Graham(**ex))
    active_regime = base_alpha > 0.0

    # Dead parameters leave alpha bitwise identical under 0.1x and 10x perturbations
    rt_dead_ok = True
    for dead_k in unused_params:
        for factor in (0.1, 10.0):
            kw = dict(ex)
            kw[dead_k] = ex[dead_k] * factor
            if float(mod_tpv.Graham(**kw)) != base_alpha:
                rt_dead_ok = False

    # Active parameters each strictly change alpha
    rt_active_ok = True
    for act_k in loaded_params:
        kw = dict(ex)
        kw[act_k] = ex[act_k] * 1.1
        if float(mod_tpv.Graham(**kw)) == base_alpha:
            rt_active_ok = False

    gt = task["ground_truth"]
    match = (
        all_params == ["x", "rhol", "rhog", "mul", "mug", "m", "D", "g"]
        and loaded_params == {"x", "rhog", "m", "D", "g"}
        and unused_params == {"rhol", "mul", "mug"}
        and active_regime
        and rt_dead_ok
        and rt_active_ok
        and gt["target"] == "alpha"
        and set(gt["relevant_nodes"]) == loaded_params
        and set(gt["dead_nodes"]) == unused_params
    )
    return (
        match,
        f"alpha={base_alpha:.6f}, ast_dead={sorted(unused_params)}, rt_dead_ok={rt_dead_ok}, rt_active_ok={rt_active_ok}",
        {"relevant_nodes": sorted(loaded_params), "dead_nodes": sorted(unused_params)},
    )


def _verify_fluids_q3_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_pb = _import_frozen_module("fluids", "fluids.packed_bed")
    p = task["parameters"]
    dp, voidage, vs, rho, mu, L_bed = (
        float(p["dp"]),
        float(p["voidage"]),
        float(p["vs"]),
        float(p["rho"]),
        float(p["mu"]),
        float(p["L"]),
    )
    got = float(mod_pb.Ergun(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=L_bed))
    ergun_formula = (
        150.0 * mu * ((1.0 - voidage) ** 2) * vs * L_bed / ((voidage**3) * (dp**2))
        + 1.75 * (1.0 - voidage) * rho * (vs**2) * L_bed / ((voidage**3) * dp)
    )
    gt = task["ground_truth"]
    exp = float(gt["primary_value"])
    err = _rel_err(got, exp)
    tol = float(task["tolerance"].get("rel_tol", 0.005))
    alias_ok = _scalar_gt_alias_ok(gt, got, tol)
    match = (_rel_err(got, ergun_formula) <= 1e-12) and (err <= tol) and alias_ok
    return (
        match,
        f"Ergun got={got:.6f}, formula={ergun_formula:.6f}, exp={exp:.6f}, err={err:.2e}",
        {"dP": got},
    )


def _verify_fluids_q5_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    mod_geom = _import_frozen_module("fluids", "fluids.geometry")
    p = task["parameters"]
    d_lb, d_ub = float(p["bounds"]["D"][0]), float(p["bounds"]["D"][1])
    l_lb, l_ub = float(p["bounds"]["L"][0]), float(p["bounds"]["L"][1])
    v_min = float(p["hard_constraints"][0]["rhs"])

    # Unconstrained optimum on box [1,5]x[1,8] is at (D=1, L=1) and violates minimum volume
    sa_unc = float(mod_geom.SA_tank(D=d_lb, L=l_lb, sideA=None, sideB=None)[0])
    v_at_unc = 0.25 * math.pi * (d_lb**2) * l_lb
    unconstrained_violates = v_at_unc < v_min

    # Independent SciPy SLSQP constrained optimization directly over frozen SA_tank
    def obj(z: np.ndarray) -> float:
        return float(mod_geom.SA_tank(D=float(z[0]), L=float(z[1]), sideA=None, sideB=None)[0])

    res = minimize(
        obj,
        x0=np.array([3.5, 3.5]),
        bounds=[(d_lb, d_ub), (l_lb, l_ub)],
        constraints=[{"type": "ineq", "fun": lambda z: 0.25 * math.pi * (float(z[0]) ** 2) * float(z[1]) - v_min}],
        method="SLSQP",
        options={"ftol": 1e-9, "maxiter": 500},
    )

    # Exact closed-form optimum for flat-head cylinder: D* = L* = (4 * V_min / pi)^(1/3)
    d_cf = (4.0 * v_min / math.pi) ** (1.0 / 3.0)
    l_cf = d_cf
    sa_cf = float(mod_geom.SA_tank(D=d_cf, L=l_cf, sideA=None, sideB=None)[0])

    gt = task["ground_truth"]
    d_gt = float(gt["optimal_controls"]["D"])
    l_gt = float(gt["optimal_controls"]["L"])
    sa_gt_eval = float(mod_geom.SA_tank(D=d_gt, L=l_gt, sideA=None, sideB=None)[0])

    # Cross-check declarative hard_constraints against GT optimal and unconstrained point
    btask = BenchmarkTask.from_dict(task)
    v_opt, _, m_opt, c_opt = compute_hard_constraint_violation(btask, {"optimal_controls": {"D": d_gt, "L": l_gt}})
    v_unc, _, _, _ = compute_hard_constraint_violation(btask, {"optimal_controls": {"D": d_lb, "L": l_lb}})
    hc_ok = (v_opt == 0.0) and not m_opt and not c_opt and (v_unc > 24.0)

    tol = float(task["tolerance"].get("gap_tol", 0.01))
    match = (
        res.success
        and unconstrained_violates
        and (d_lb <= d_cf <= d_ub)
        and (l_lb <= l_cf <= l_ub)
        and (_rel_err(float(res.fun), sa_cf) <= 1e-6)
        and (_rel_err(sa_gt_eval, float(gt["optimal_objective"])) <= tol)
        and (_rel_err(sa_cf, float(gt["optimal_objective"])) <= 1e-5)
        and (_rel_err(d_cf, d_gt) <= 1e-5)
        and (_rel_err(l_cf, l_gt) <= 1e-5)
        and (_rel_err(sa_unc, float(gt["unconstrained_objective"])) <= 1e-5)
        and (abs(0.25 * math.pi * (d_cf**2) * l_cf - float(gt["volume_at_optimum"])) <= 1e-4)
        and (gt.get("status") == "CERTIFIED_OPTIMAL")
        and hc_ok
    )
    return (
        match,
        f"slsqp=(D={res.x[0]:.5f},L={res.x[1]:.5f},SA={res.fun:.5f}), cf_SA={sa_cf:.5f}, hc_ok={hc_ok}",
        {"optimal_objective": sa_cf, "optimal_controls": {"D": d_cf, "L": l_cf}},
    )


def _verify_fluids_q7_sealed(task: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    pkg_dir = _ensure_frozen_repo_on_path("fluids")
    mod_jp = _import_frozen_module("fluids", "fluids.jet_pump")
    doc = inspect.getdoc(mod_jp.vacuum_air_leakage_Seider) or ""
    m_doc = re.search(r"([0-9.]+)\s*\+\s*0\.03088\\ln\s*P", doc)
    if not m_doc:
        return False, "Could not parse constant term from vacuum_air_leakage_Seider docstring", {}
    doc_val = float(m_doc.group(1))

    # Extract implemented constant term directly from AST of leakage_lb_hr assignment
    fn_ast = _get_ast_function_def(pkg_dir / "fluids" / "jet_pump.py", "vacuum_air_leakage_Seider")
    impl_val: Optional[float] = None
    for stmt in fn_ast.body:
        if (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "leakage_lb_hr" for t in stmt.targets)
        ):
            for node in ast.walk(stmt.value):
                if (
                    isinstance(node, ast.BinOp)
                    and isinstance(node.op, ast.Add)
                    and isinstance(node.left, ast.Constant)
                    and isinstance(node.left.value, (int, float))
                    and isinstance(node.right, ast.BinOp)
                    and isinstance(node.right.op, ast.Mult)
                    and isinstance(node.right.left, ast.Constant)
                    and isinstance(node.right.left.value, (int, float))
                    and abs(float(node.right.left.value) - 0.03088) < 1e-9
                    and isinstance(node.right.right, ast.Name)
                    and node.right.right.id == "lnP"
                ):
                    impl_val = float(node.left.value)
                    break

    if impl_val is None:
        return False, "Could not extract implemented constant term from AST of vacuum_air_leakage_Seider", {}

    # Runtime check: verify actual output matches impl_val formula, not doc_val formula
    V_test, P_test, P_atm_test = 10.0, 10000.0, 101325.0
    got_rt = float(mod_jp.vacuum_air_leakage_Seider(V_test, P_test, P_atm_test))
    p_vac_torr = (P_atm_test - P_test) * mod_jp.torr_inv
    v_ft3 = V_test * mod_jp.foot_cubed_inv
    ln_p = math.log(p_vac_torr)
    rt_with_impl = (5.0 + (impl_val + 0.03088 * ln_p - 0.0005733 * ln_p * ln_p) * (v_ft3**0.66)) * mod_jp.lb * mod_jp.hour_inv
    rt_with_doc = (5.0 + (doc_val + 0.03088 * ln_p - 0.0005733 * ln_p * ln_p) * (v_ft3**0.66)) * mod_jp.lb * mod_jp.hour_inv
    rt_confirms_impl = (_rel_err(got_rt, rt_with_impl) <= 1e-12) and (abs(got_rt - rt_with_doc) > 1e-7)

    gt = task["ground_truth"]
    match = (
        gt["variable"] == "constant_term"
        and abs(doc_val - float(gt["documented_value"])) < 1e-9
        and abs(impl_val - float(gt["implemented_value"])) < 1e-9
        and abs(doc_val - impl_val) > 5e-4
        and rt_confirms_impl
    )
    return (
        match,
        f"docstring={doc_val}, implemented={impl_val}, rt_confirms_impl={rt_confirms_impl}",
        {"documented_value": doc_val, "implemented_value": impl_val},
    )


TASK_VERIFIERS: Dict[str, Callable[..., Tuple[bool, str, Dict[str, Any]]]] = {
    "AMORT_Q1_PUB": _verify_amort_q1_pub,
    "AMORT_Q3_PUB": _verify_amort_q3_pub,
    "AMORT_Q5_PUB": _verify_amort_q5_pub,
    "AMORT_Q7_PUB": _verify_amort_q7_pub,
    "STOCK_Q2_PUB": _verify_stock_q2_pub,
    "STOCK_Q4_PUB": _verify_stock_q4_pub,
    "STOCK_Q6_PUB": _verify_stock_q6_pub,
    "STOCK_Q8_PUB": _verify_stock_q8_pub,
    "EPI_Q1_PUB": _verify_epi_q1_pub,
    "EPI_Q3_PUB": _verify_epi_q3_pub,
    "EPI_Q5_PUB": _verify_epi_q5_pub,
    "EPI_Q7_PUB": _verify_epi_q7_pub,
    "FLUIDS_Q2_PUB": _verify_fluids_q2_pub,
    "FLUIDS_Q4_PUB": _verify_fluids_q4_pub,
    "FLUIDS_Q6_PUB": _verify_fluids_q6_pub,
    "FLUIDS_Q8_PUB": _verify_fluids_q8_pub,
    "AMORT_Q2_SEALED": _verify_amort_q2_sealed,
    "AMORT_Q4_SEALED": _verify_amort_q4_sealed,
    "AMORT_Q6_SEALED": _verify_amort_q6_sealed,
    "AMORT_Q8_SEALED": _verify_amort_q8_sealed,
    "STOCK_Q1_SEALED": _verify_stock_q1_sealed,
    "STOCK_Q3_SEALED": _verify_stock_q3_sealed,
    "STOCK_Q5_SEALED": _verify_stock_q5_sealed,
    "STOCK_Q7_SEALED": _verify_stock_q7_sealed,
    "EPI_Q2_SEALED": _verify_epi_q2_sealed,
    "EPI_Q4_SEALED": _verify_epi_q4_sealed,
    "EPI_Q6_SEALED": _verify_epi_q6_sealed,
    "EPI_Q8_SEALED": _verify_epi_q8_sealed,
    "FLUIDS_Q1_SEALED": _verify_fluids_q1_sealed,
    "FLUIDS_Q3_SEALED": _verify_fluids_q3_sealed,
    "FLUIDS_Q5_SEALED": _verify_fluids_q5_sealed,
    "FLUIDS_Q7_SEALED": _verify_fluids_q7_sealed,
}

_SESSION_AWARE_VERIFIERS: frozenset[str] = frozenset(
    {"STOCK_Q8_PUB", "FLUIDS_Q8_PUB", "AMORT_Q8_SEALED", "EPI_Q8_SEALED"}
)


def compute_and_verify_task(
    task: Dict[str, Any],
    all_tasks_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Deterministically verifies a single field_bench task against frozen OSS code."""
    task_id = str(task.get("task_id", ""))
    verifier = TASK_VERIFIERS.get(task_id)
    if verifier is None:
        return False, f"No deterministic verifier registered for task_id={task_id!r}", {}
    if task_id in _SESSION_AWARE_VERIFIERS:
        return verifier(task, all_tasks_by_id or {})
    return verifier(task)


def _load_raw_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            rows.append(json.loads(raw))
    return rows


def run_verification(tasks_dir: Optional[Path] = None, split: str = "all") -> Tuple[bool, int, int]:
    """Runs independent verification over requested split(s) ('all', 'public', or 'sealed')."""
    base_dir = tasks_dir or FIELD_BENCH_DIR
    splits: List[Tuple[str, Path]] = []
    if split in ("all", "public"):
        splits.append(("PUBLIC", base_dir / "tasks_public.jsonl"))
    if split in ("all", "sealed"):
        splits.append(("SEALED", base_dir / "tasks_sealed.jsonl"))

    all_passed = True
    total_tasks = 0
    passed_tasks = 0

    print("=" * 80)
    print(f"INDEPENDENT GROUND-TRUTH VERIFICATION — FIELD BENCH (split={split})")
    print("=" * 80)

    loaded_splits: List[Tuple[str, Path, List[Dict[str, Any]]]] = []
    all_tasks_by_id: Dict[str, Dict[str, Any]] = {}
    for split_name, filepath in splits:
        if not filepath.is_file():
            print(f"[ERROR] File not found: {filepath}")
            return False, 0, 0
        rows = _load_raw_jsonl(filepath)
        loaded_splits.append((split_name, filepath, rows))
        for row in rows:
            if "task_id" in row:
                tid = str(row["task_id"])
                if tid in all_tasks_by_id:
                    print(f"[ERROR] Duplicate task_id detected across/within splits: {tid}")
                    return False, 0, 0
                all_tasks_by_id[tid] = row

    for split_name, filepath, rows in loaded_splits:
        print(f"\n--- Verifying {split_name} ({filepath.name}, n={len(rows)}) ---")
        for task in rows:
            total_tasks += 1
            task_id = str(task.get("task_id", "UNKNOWN"))
            repo_id = str(task.get("repo_id", "unknown"))
            qtype = str(task.get("question_type", "Q?"))
            passed, detail, _ = compute_and_verify_task(task, all_tasks_by_id=all_tasks_by_id)
            if passed:
                passed_tasks += 1
                status = "PASS"
            else:
                all_passed = False
                status = "FAIL"
            print(f"[{status}] {task_id:<16} ({repo_id:<14} {qtype}): {detail}")

    pct = (passed_tasks / total_tasks * 100.0) if total_tasks else 0.0
    print("\n" + "=" * 80)
    print(f"SUMMARY: {passed_tasks}/{total_tasks} tasks verified ({pct:.1f}%)")
    print("=" * 80)
    return all_passed and total_tasks > 0, passed_tasks, total_tasks


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Independent deterministic ground-truth verifier for Field Bench (F2)")
    parser.add_argument("--verify", action="store_true", help="Verify ground truth and exit 0 on full pass, else 1")
    parser.add_argument(
        "--split",
        choices=("all", "public", "sealed"),
        default="all",
        help="Task split(s) to verify (default: all)",
    )
    parser.add_argument("--tasks-dir", type=str, default=None, help="Directory containing tasks_*.jsonl")
    args = parser.parse_args(argv)

    tasks_dir = Path(args.tasks_dir) if args.tasks_dir else FIELD_BENCH_DIR
    if args.verify:
        ok, passed, total = run_verification(tasks_dir=tasks_dir, split=args.split)
        if ok:
            print(f"\n[EXIT 0] All {passed}/{total} independent field_bench ground-truth checks passed.")
            return 0
        print(f"\n[EXIT 1] Verification failed ({passed}/{total} passed).")
        return 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
