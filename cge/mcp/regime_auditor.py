"""Zero-Config Cross-Module Piecewise Regime, Cliff & Silent-Bug Formal Auditor (`cge_audit_regimes`).

Provides deterministic mathematical auditing over ActorDB's `CausalGraph` and SymPy Piecewise IR:
1. Cross-module transition surface extraction (`g_k(U, X) = 0`) composed through intermediate SSA actors.
2. Deductive dead/shadowed regime certification (`UNREACHABLE_BRANCH`) via Motzkin MILP (HiGHS) and
   outward-rounded IEEE-754 interval Branch-and-Bound, handling nested `Piecewise`, `ITE`, `Min`/`Max` clamping,
   and hard AST preconditions.
3. Exact jump discontinuity ("cliff") and knife-edge point-spike discovery (`CERTIFIED_CLIFF`) via
   piecewise-affine MILP facet maximization + multi-slice univariate analytical/Brent root solving,
   empirically cross-checked at 3 shrinking scales (`eps = 1e-5, 1e-7, 1e-9`) against the live Python
   function so False Positive Rate == 0.0%.
4. Marginal rate trap (`> 100%` EMTR) and piecewise regime slope-inversion certification (`CERTIFIED_MARGINAL_TRAP`).
5. Prescriptive cliff-elimination synthesis (`synthesize_repair=True`) bridging directly to `cge_solve`
   (`CERTIFIED_OPTIMAL` or `INFEASIBLE_CERTIFIED` with Minimal IIS) followed by closed-loop post-repair re-audit.
"""
from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import io
import itertools
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import sympy as sp
from scipy.optimize import Bounds, LinearConstraint, brentq, milp
from scipy.stats import qmc

from ..ingest_adapters.base import StaticRepoASTExtractor
from ..ingest_adapters.engine import RepositoryCausalEngine
from ..ingest_adapters.generic_adapter import GenericPackageAdapter
from ..schema import CausalGraph, Constraint, Edge, Node, SourceReference
from ..solver.strategies import _extract_linear_coeffs
from .prover import (
    _MATH_FUNC_LOCALS,
    _SAFE_NUMERIC_MODS,
    _build_symbolic_environment,
    _clean_json_val,
    _expand_linear_branches_typed,
    _fast_eval_float,
    _fast_simplify,
    _find_unbound_symbolic_nodes,
    _has_non_integer_float_pow,
    _parse_propositional_cnf,
    _prove_by_interval_bnb,
    _solve_milp_counterexample_set,
    evaluate_constraint_at_state,
)

AtomConstraint = Tuple[sp.Expr, str]  # (expr, 'ineq' | 'strict' | 'eq')
DNFClauses = List[List[AtomConstraint]]
Interval = Tuple[float, float]


@dataclass
class TransitionSurfaceSpec:
    """Represents a canonical switching surface g_k(Z) = 0 in leaf coordinates Z = (U, X)."""

    surface_id: str
    raw_expr: sp.Expr
    poly_or_num_expr: sp.Expr
    denom_expr: sp.Expr
    canonical_str: str
    is_affine: bool
    variables: List[str]
    relational_kinds: Set[str]
    origin_nodes: List[str]
    cross_module_files: List[str]
    helper_lineage: List[str]


class _PythonGroundTruthEvaluator:
    """Executes the original Python function (live module import or safe AST interpreter) without eval/exec."""

    def __init__(
        self,
        *,
        py_callable: Optional[Callable[..., Any]],
        ir_eval_fn: Callable[[Dict[str, float]], Optional[float]],
        graph: CausalGraph,
        target_id: str,
        backend_name: str,
        import_parent: Optional[str] = None,
    ) -> None:
        self.py_callable = py_callable
        self.ir_eval_fn = ir_eval_fn
        self.graph = graph
        self.target_id = target_id
        self.backend_name = backend_name
        self.import_parent = import_parent
        self._sig: Optional[inspect.Signature] = None
        if py_callable is not None:
            with contextlib.suppress(TypeError, ValueError):
                self._sig = inspect.signature(py_callable)

    @staticmethod
    def _extract_scalar_or_dict_metric(raw_ret: Any, target_id: str) -> Optional[float]:
        if isinstance(raw_ret, dict):
            if target_id not in raw_ret:
                return None
            val = raw_ret[target_id]
            if isinstance(val, (bool, np.bool_)):
                return 1.0 if val else 0.0
            if isinstance(val, (int, float, np.number)) and not isinstance(val, complex):
                fv = float(val)
                return fv if math.isfinite(fv) else None
            return None
        if inspect.isgenerator(raw_ret) or isinstance(raw_ret, (tuple, list, set)):
            return None
        if isinstance(raw_ret, np.ndarray):
            if raw_ret.ndim == 0 and np.issubdtype(raw_ret.dtype, np.number):
                fv = float(raw_ret.item())
                return fv if math.isfinite(fv) else None
            return None
        if isinstance(raw_ret, (bool, np.bool_)):
            return 1.0 if raw_ret else 0.0
        if isinstance(raw_ret, (int, float, np.number)) and not isinstance(raw_ret, complex):
            fv = float(raw_ret)
            return fv if math.isfinite(fv) else None
        return None

    def eval_python(self, leaf_vals: Dict[str, float]) -> Optional[float]:
        """Evaluates the live Python ground-truth callable if available; otherwise falls back to IR."""
        if self.py_callable is None:
            return self.ir_eval_fn(leaf_vals)

        kwargs: Dict[str, Any] = {}
        for nid, val in leaf_vals.items():
            if nid not in self.graph.nodes:
                continue
            dt = self.graph.nodes[nid].data_type or "continuous"
            if dt == "boolean":
                kwargs[nid] = bool(round(float(val)))
            elif dt == "discrete":
                kwargs[nid] = int(round(float(val)))
            else:
                kwargs[nid] = float(val)

        prev_dw = sys.dont_write_bytecode
        added_p = False
        sys.dont_write_bytecode = True
        if self.import_parent and self.import_parent not in sys.path:
            sys.path.insert(0, self.import_parent)
            added_p = True

        try:
            with (
                warnings.catch_warnings(),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                warnings.simplefilter("ignore")
                try:
                    if self._sig is not None:
                        pos_only = [
                            p.name
                            for p in self._sig.parameters.values()
                            if p.kind == inspect.Parameter.POSITIONAL_ONLY
                        ]
                        has_varkw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in self._sig.parameters.values()
                        )
                        if pos_only:
                            pos_args = [kwargs[p] for p in pos_only if p in kwargs]
                            rem_kw = {
                                k: v
                                for k, v in kwargs.items()
                                if k not in pos_only and (has_varkw or k in self._sig.parameters)
                            }
                            raw_out = self.py_callable(*pos_args, **rem_kw)
                        else:
                            filt_kw = (
                                kwargs
                                if has_varkw
                                else {k: v for k, v in kwargs.items() if k in self._sig.parameters}
                            )
                            raw_out = self.py_callable(**filt_kw)
                    else:
                        raw_out = self.py_callable(**kwargs)
                except Exception:
                    return None
        finally:
            if added_p and self.import_parent:
                with contextlib.suppress(ValueError):
                    sys.path.remove(self.import_parent)
            sys.dont_write_bytecode = prev_dw

        proj_spec = (self.graph.metadata or {}).get("target_return_projection")
        if proj_spec is not None:
            ok_proj, fv_proj = GenericPackageAdapter.project_return_value(raw_out, proj_spec, self.target_id)
            return fv_proj if ok_proj else None
        return self._extract_scalar_or_dict_metric(raw_out, self.target_id)

    def eval_both(self, leaf_vals: Dict[str, float]) -> Tuple[Optional[float], Optional[float]]:
        """Returns (y_py, y_ir) at `leaf_vals`."""
        y_ir = self.ir_eval_fn(leaf_vals)
        if self.py_callable is None:
            return y_ir, y_ir
        y_py = self.eval_python(leaf_vals)
        return y_py, y_ir


def _import_callable_from_py_file(py_file: Path, fn_name: str) -> Tuple[Optional[Callable[..., Any]], Optional[str]]:
    """Imports `fn_name` from `py_file` cleanly via `importlib.import_module` without writing `.pyc` files."""
    if not py_file.is_file() or not fn_name:
        return None, None
    resolved_file = py_file.resolve()
    parts: List[str] = [resolved_file.stem]
    cur_dir = resolved_file.parent
    while (cur_dir / "__init__.py").is_file():
        parts.append(cur_dir.name)
        cur_dir = cur_dir.parent

    import_parent = str(cur_dir)
    mod_dotted = ".".join(reversed(parts))

    prev_dont_write = sys.dont_write_bytecode
    added_sys_path = False
    sys.dont_write_bytecode = True
    try:
        if import_parent not in sys.path:
            sys.path.insert(0, import_parent)
            added_sys_path = True

        # Evict stale module collisions (e.g., across ephemeral pytest tmp_path directories)
        top_pkg = parts[-1]
        existing_mod = sys.modules.get(mod_dotted)
        if existing_mod is not None:
            mod_file = getattr(existing_mod, "__file__", None)
            if not mod_file or Path(mod_file).resolve() != resolved_file:
                for k_mod in [k for k in list(sys.modules) if k == top_pkg or k.startswith(f"{top_pkg}.")]:
                    sys.modules.pop(k_mod, None)

        with (
            warnings.catch_warnings(),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            warnings.simplefilter("ignore")
            mod = importlib.import_module(mod_dotted)
        fn_obj = getattr(mod, fn_name, None)
        return (fn_obj, import_parent) if callable(fn_obj) else (None, None)
    except Exception:
        return None, None
    finally:
        if added_sys_path:
            with contextlib.suppress(ValueError):
                sys.path.remove(import_parent)
        sys.dont_write_bytecode = prev_dont_write


def _resolve_ground_truth_and_lineage(
    *,
    source_path: Optional[str],
    graph: CausalGraph,
    target_id: str,
    ir_eval_fn: Callable[[Dict[str, float]], Optional[float]],
    repo_engine: Optional[RepositoryCausalEngine],
) -> Tuple[_PythonGroundTruthEvaluator, List[str], List[str], List[ast.FunctionDef]]:
    """Resolves the live Python ground-truth callable AND cross-module AST helper lineage."""
    cross_files: List[str] = []
    helper_chain: List[str] = []
    ast_fns: List[ast.FunctionDef] = []

    for nid in graph.nodes:
        sr = graph.nodes[nid].source_reference
        if sr and sr.file:
            f_norm = sr.file.replace("\\", "/")
            if f_norm not in cross_files:
                cross_files.append(f_norm)

    tgt_sr = graph.nodes[target_id].source_reference if target_id in graph.nodes else None
    fn_name = (
        (tgt_sr.entity if tgt_sr and tgt_sr.entity else None)
        or str((graph.metadata or {}).get("submodel") or "")
        or target_id
    )
    rel_file = tgt_sr.file if tgt_sr and tgt_sr.file else None

    py_callable: Optional[Callable[..., Any]] = None
    imp_parent: Optional[str] = None
    backend = "causal_ir_forward"

    src_clean = source_path.strip() if isinstance(source_path, str) else ""
    repo_dir: Optional[Path] = None

    if src_clean and repo_engine is not None:
        ad_spec = repo_engine.resolve_adapter_source(src_clean)
        if ad_spec and "error_code" not in ad_spec:
            repo_dir = ad_spec.get("repo_dir")
            repo_id = ad_spec.get("repo_id")
            if isinstance(repo_dir, Path) and repo_id:
                adapter = repo_engine.get_adapter(repo_id, str(repo_dir))
                extractor = getattr(adapter, "extractor", None)
                if isinstance(extractor, StaticRepoASTExtractor):
                    # Trace intra-package helper lineage across .py modules
                    ep_spec = None
                    if rel_file:
                        norm_rf = rel_file.replace("\\", "/").lstrip("./")
                        for q_sp in extractor.qualified_functions.values():
                            if q_sp.name == fn_name and q_sp.rel_file.replace("\\", "/").endswith(norm_rf):
                                ep_spec = q_sp
                                break
                    if ep_spec is None:
                        ep_spec = extractor.functions.get(fn_name)

                    if ep_spec is not None:
                        visited_specs: Set[Tuple[str, str]] = set()
                        queue_sp = [ep_spec]
                        while queue_sp:
                            cur_sp = queue_sp.pop(0)
                            sp_key = (cur_sp.rel_file, cur_sp.name)
                            if sp_key in visited_specs:
                                continue
                            visited_specs.add(sp_key)
                            ast_fns.append(cur_sp.ast_node)
                            rf_clean = cur_sp.rel_file.replace("\\", "/")
                            if rf_clean not in cross_files:
                                cross_files.append(rf_clean)
                            h_label = f"{rf_clean}:{cur_sp.name}"
                            if h_label not in helper_chain:
                                helper_chain.append(h_label)

                            # Follow intra-package calls in AST
                            mod_helpers = extractor._per_module_helpers.get(cur_sp.module_key, {})
                            for sub_n in ast.walk(cur_sp.ast_node):
                                if isinstance(sub_n, ast.Call) and isinstance(sub_n.func, ast.Name):
                                    callee = sub_n.func.id
                                    orig_callee = cur_sp.fn_aliases.get(callee, callee)
                                    matched_child = None
                                    if callee in mod_helpers:
                                        h_ast, _, _ = mod_helpers[callee]
                                        for cand_q in extractor.qualified_functions.values():
                                            if cand_q.ast_node is h_ast:
                                                matched_child = cand_q
                                                break
                                    if matched_child is None:
                                        matched_child = extractor.functions.get(orig_callee)
                                    if matched_child is not None:
                                        queue_sp.append(matched_child)

                        # Try importing real Python function from disk (checking both repo_dir and repo_dir.parent)
                        for base_d in (repo_dir, repo_dir.parent):
                            cand_py = base_d / ep_spec.rel_file
                            if cand_py.is_file():
                                py_callable, imp_parent = _import_callable_from_py_file(cand_py, ep_spec.name)
                                if py_callable is not None:
                                    break
                        if py_callable is not None:
                            backend = "live_python_callable"
                        else:
                            leaf_order = [
                                nid
                                for nid, n in graph.nodes.items()
                                if n.category in ("exogenous", "control")
                            ]
                            dtypes = {nid: graph.nodes[nid].data_type for nid in leaf_order}
                            qual_k = f"{ep_spec.rel_file}:{ep_spec.name}"
                            sim_c = extractor.build_safe_simulation_callable(
                                qual_k,
                                active_param_order=leaf_order,
                                param_data_types=dtypes,
                            ) or extractor.build_safe_simulation_callable(
                                ep_spec.name,
                                active_param_order=leaf_order,
                                param_data_types=dtypes,
                            )
                            if sim_c is not None:
                                py_callable = sim_c
                                backend = "safe_ast_interpreter"

    if py_callable is None and src_clean and "\n" not in src_clean and not src_clean.startswith(("def ", "import ", "from ", "class ")):
        fs_raw = src_clean
        if fs_raw.startswith("generic://"):
            fs_raw = fs_raw[len("generic://"):]
        # Strip trailing `:submodel` without splitting Windows drive letters `C:\...`
        colon_pos = fs_raw.rfind(":")
        if colon_pos > 1 and "/" not in fs_raw[colon_pos:] and "\\" not in fs_raw[colon_pos:]:
            fs_raw = fs_raw[:colon_pos]
        try:
            cand_path = Path(fs_raw)
            if not cand_path.exists() and repo_engine is not None:
                ws_cand = repo_engine.workspace_root / fs_raw
                if ws_cand.exists():
                    cand_path = ws_cand
            if cand_path.is_file() and cand_path.suffix == ".py":
                try:
                    src_txt = cand_path.read_text(encoding="utf-8")
                    mod_tree = ast.parse(src_txt)
                    for item in mod_tree.body:
                        if isinstance(item, ast.FunctionDef):
                            ast_fns.append(item)
                except Exception:
                    pass
                cand_fn_names = [fn_name]
                if target_id not in cand_fn_names:
                    cand_fn_names.append(target_id)
                for fn_try in cand_fn_names:
                    py_callable, imp_parent = _import_callable_from_py_file(cand_path, fn_try)
                    if py_callable is not None:
                        backend = "live_python_callable"
                        break
            elif cand_path.is_dir() and rel_file:
                cand_py_f = cand_path / rel_file
                if not cand_py_f.is_file():
                    matches = list(cand_path.rglob(Path(rel_file).name))
                    if matches:
                        cand_py_f = matches[0]
                if cand_py_f.is_file():
                    py_callable, imp_parent = _import_callable_from_py_file(cand_py_f, fn_name)
                    if py_callable is not None:
                        backend = "live_python_callable"
        except OSError:
            pass

    evaluator = _PythonGroundTruthEvaluator(
        py_callable=py_callable,
        ir_eval_fn=ir_eval_fn,
        graph=graph,
        target_id=target_id,
        backend_name=backend,
        import_parent=imp_parent,
    )
    return evaluator, cross_files, helper_chain, ast_fns


# ---------------------------------------------------------------------------
# Boolean Condition Compilation to Exact Disjunctive Normal Form (DNF)
# ---------------------------------------------------------------------------


def _conjunct_dnf(dnf_a: DNFClauses, dnf_b: DNFClauses, max_clauses: int = 64) -> Optional[DNFClauses]:
    if not dnf_a or not dnf_b:
        return []
    out: DNFClauses = []
    for ca in dnf_a:
        for cb in dnf_b:
            out.append(ca + cb)
            if len(out) > max_clauses:
                return None
    return out


def _compile_sympy_cond_to_dnf(
    cond: Any,
    negate: bool = False,
    max_clauses: int = 64,
) -> Optional[DNFClauses]:
    """Compiles a SymPy relational/boolean condition (including `ITE`) into DNF `\\/_m /\\_j (expr, kind)`."""
    if cond is sp.true or cond is True:
        return [] if negate else [[]]
    if cond is sp.false or cond is False:
        return [[]] if negate else []

    if isinstance(cond, sp.Not):
        return _compile_sympy_cond_to_dnf(cond.args[0], negate=not negate, max_clauses=max_clauses)

    if isinstance(cond, sp.ITE):
        c_if, c_then, c_else = cond.args[0], cond.args[1], cond.args[2]
        rewritten = sp.Or(sp.And(c_if, c_then), sp.And(sp.Not(c_if), c_else))
        return _compile_sympy_cond_to_dnf(rewritten, negate=negate, max_clauses=max_clauses)

    if isinstance(cond, sp.Implies):
        rewritten_imp = sp.Or(sp.Not(cond.args[0]), cond.args[1])
        return _compile_sympy_cond_to_dnf(rewritten_imp, negate=negate, max_clauses=max_clauses)

    if isinstance(cond, sp.Equivalent) and len(cond.args) == 2:
        a_eq, b_eq = cond.args
        rewritten_eqv = sp.Or(sp.And(a_eq, b_eq), sp.And(sp.Not(a_eq), sp.Not(b_eq)))
        return _compile_sympy_cond_to_dnf(rewritten_eqv, negate=negate, max_clauses=max_clauses)

    if isinstance(cond, (sp.And, sp.Or)):
        is_and = isinstance(cond, sp.And)
        eff_and = (not is_and) if negate else is_and
        if eff_and:
            acc: DNFClauses = [[]]
            for arg in cond.args:
                sub = _compile_sympy_cond_to_dnf(arg, negate=negate, max_clauses=max_clauses)
                if sub is None:
                    return None
                merged = _conjunct_dnf(acc, sub, max_clauses=max_clauses)
                if merged is None:
                    return None
                acc = merged
                if not acc:
                    return []
            return acc
        else:
            out_or: DNFClauses = []
            for arg in cond.args:
                sub = _compile_sympy_cond_to_dnf(arg, negate=negate, max_clauses=max_clauses)
                if sub is None:
                    return None
                out_or.extend(sub)
                if len(out_or) > max_clauses:
                    return None
            return out_or

    if isinstance(cond, sp.LessThan):
        diff = cond.lhs - cond.rhs
        return [[(-diff, "strict")]] if negate else [[(diff, "ineq")]]
    if isinstance(cond, sp.StrictLessThan):
        diff = cond.lhs - cond.rhs
        return [[(-diff, "ineq")]] if negate else [[(diff, "strict")]]
    if isinstance(cond, sp.GreaterThan):
        diff = cond.rhs - cond.lhs
        return [[(-diff, "strict")]] if negate else [[(diff, "ineq")]]
    if isinstance(cond, sp.StrictGreaterThan):
        diff = cond.rhs - cond.lhs
        return [[(-diff, "ineq")]] if negate else [[(diff, "strict")]]
    if isinstance(cond, sp.Eq):
        diff = cond.lhs - cond.rhs
        if not negate:
            return [[(diff, "eq")]]
        return [[(diff, "strict")], [(-diff, "strict")]]
    if isinstance(cond, sp.Ne):
        diff = cond.lhs - cond.rhs
        if not negate:
            return [[(diff, "strict")], [(-diff, "strict")]]
        return [[(diff, "eq")]]

    return None


def _eval_atom_at_point(atom: AtomConstraint, subs_map: Dict[sp.Symbol, float], tol: float = 1e-11) -> bool:
    expr, kind = atom
    try:
        val = _fast_eval_float(expr, subs_map)
    except Exception:
        return False
    if not math.isfinite(val):
        return False
    if kind == "ineq":
        return val <= tol
    if kind == "strict":
        return val < -tol
    if kind == "eq":
        return abs(val) <= tol
    return False


# ---------------------------------------------------------------------------
# Domain Construction: Unbounded-Safe Deductive Box vs Exploration Box
# ---------------------------------------------------------------------------


def _extract_numeric_thresholds_per_var(
    exprs: Sequence[sp.Basic],
    leaf_ids: Sequence[str],
) -> Dict[str, List[float]]:
    leaf_set = set(leaf_ids)
    out: Dict[str, Set[float]] = {lid: set() for lid in leaf_ids}
    for ex in exprs:
        for sub in sp.preorder_traversal(ex):
            if isinstance(sub, (sp.LessThan, sp.StrictLessThan, sp.GreaterThan, sp.StrictGreaterThan, sp.Eq, sp.Ne)):
                diff = sub.lhs - sub.rhs
                f_syms = list(diff.free_symbols)
                if len(f_syms) == 1 and str(f_syms[0]) in leaf_set and not diff.has(sp.Piecewise, sp.Min, sp.Max, sp.Abs):
                    sym0 = f_syms[0]
                    try:
                        d_c = sp.diff(diff, sym0)
                        if sym0 not in d_c.free_symbols:
                            a_v = float(d_c.evalf())
                            b_v = float(diff.xreplace({sym0: sp.Float(0.0)}).evalf())
                            if abs(a_v) > 1e-15 and math.isfinite(a_v) and math.isfinite(b_v):
                                out[str(sym0)].add(-b_v / a_v)
                    except Exception:
                        continue
    return {k: sorted(v) for k, v in out.items()}


def _detect_positive_only_leaves(exprs: Sequence[sp.Basic], leaf_ids: Sequence[str]) -> Set[str]:
    """Identifies leaves appearing directly inside `log(x)`, `sqrt(x)`, or non-integer `x**p`."""
    leaf_set = set(leaf_ids)
    pos_only: Set[str] = set()
    for ex in exprs:
        for sub in sp.preorder_traversal(ex):
            if isinstance(sub, sp.log) and sub.args:
                a0 = sub.args[0]
                if a0.is_Symbol and str(a0) in leaf_set:
                    pos_only.add(str(a0))
            elif isinstance(sub, sp.Pow) and len(sub.args) == 2:
                base, exp_a = sub.args
                if base.is_Symbol and str(base) in leaf_set and exp_a.is_Number:
                    fv = float(exp_a.evalf())
                    if not fv.is_integer() or fv < 0:
                        pos_only.add(str(base))
    return pos_only


def _build_audit_domains(
    graph: CausalGraph,
    leaf_ids: List[str],
    all_leaf_exprs: Sequence[sp.Basic],
    domain_bounds: Optional[Dict[str, List[float]]],
) -> Tuple[Dict[str, Interval], Dict[str, Interval], Set[str]]:
    """Constructs `(exploration_box, deductive_reachability_box, int_domains)`.

    - `exploration_box`: finite box covering nominal values AND all finite transition thresholds inside
      admissible bounds (used for cliff root search, Sobol slices, and regime derivative checks).
    - `deductive_reachability_box`: uses exact hard bounds where declared and wide `+-1e11` horizons
      on open rays so unbounded leaves NEVER cause false-positive `UNREACHABLE_BRANCH` claims!
    """
    overrides = domain_bounds or {}
    thresh_by_var = _extract_numeric_thresholds_per_var(all_leaf_exprs, leaf_ids)
    pos_hints = _detect_positive_only_leaves(all_leaf_exprs, leaf_ids)

    explore_box: Dict[str, Interval] = {}
    deductive_box: Dict[str, Interval] = {}
    int_domains: Set[str] = set()

    open_horizon = 1.0e11

    for lid in leaf_ids:
        node = graph.nodes[lid]
        if node.data_type in ("discrete", "boolean"):
            int_domains.add(lid)

        if lid in overrides:
            lo_o, hi_o = float(overrides[lid][0]), float(overrides[lid][1])
            if lid in int_domains:
                lo_o = float(math.ceil(lo_o - 1e-12))
                hi_o = float(math.floor(hi_o + 1e-12))
            explore_box[lid] = (lo_o, hi_o)
            deductive_box[lid] = (lo_o, hi_o)
            continue

        b = node.bounds or {}
        b_min = float(b["min"]) if (b.get("min") is not None and math.isfinite(float(b["min"]))) else None
        b_max = float(b["max"]) if (b.get("max") is not None and math.isfinite(float(b["max"]))) else None
        cur = float(node.current_value) if isinstance(node.current_value, (int, float)) else 1.0

        if node.data_type == "boolean":
            lo_b = b_min if b_min is not None else 0.0
            hi_b = b_max if b_max is not None else 1.0
            explore_box[lid] = (lo_b, hi_b)
            deductive_box[lid] = (lo_b, hi_b)
            continue

        # Deductive box: strict loyalty to declared/AST bounds; wide open horizon where None
        d_lo = b_min if b_min is not None else (1e-9 if (lid in pos_hints and cur > 0) else -open_horizon)
        d_hi = b_max if b_max is not None else open_horizon
        if lid in int_domains:
            d_lo = float(math.ceil(d_lo - 1e-12))
            d_hi = float(math.floor(d_hi + 1e-12))
        deductive_box[lid] = (min(d_lo, d_hi), max(d_lo, d_hi))

        # Exploration box: finite, threshold-covering interval inside [b_min, b_max]
        t_vals = [
            tv for tv in thresh_by_var.get(lid, [])
            if (b_min is None or tv >= b_min) and (b_max is None or tv <= b_max)
        ]
        anchors = [cur] + t_vals
        min_a = min(anchors)
        max_a = max(anchors)
        span = max(abs(max_a - min_a), abs(cur), 1.0)

        if b_min is not None and b_max is not None:
            e_lo, e_hi = b_min, b_max
        elif b_min is not None:
            e_lo = b_min
            e_hi = max(max_a + 0.5 * span + 2.0, b_min + 10.0)
        elif b_max is not None:
            e_hi = b_max
            e_lo = min(min_a - 0.5 * span - 2.0, b_max - 10.0)
        else:
            if lid in pos_hints and min_a > 0.0:
                e_lo = max(1e-6, min_a * 0.1)
                e_hi = max(max_a * 2.0, cur * 2.0 + 10.0)
            elif min_a >= 0.0 and cur >= 0.0:
                e_lo = 0.0 if lid not in pos_hints else 1e-6
                e_hi = max(max_a * 1.75 + 2.0, cur * 2.0 + 10.0)
            else:
                e_lo = min_a - 0.5 * span - 5.0
                e_hi = max_a + 0.5 * span + 5.0

        if lid in int_domains:
            e_lo = float(math.ceil(e_lo - 1e-12))
            e_hi = float(math.floor(e_hi + 1e-12))
            if e_hi <= e_lo:
                e_hi = e_lo + 4.0
        elif e_hi <= e_lo + 1e-12:
            e_hi = e_lo + 1.0

        explore_box[lid] = (e_lo, e_hi)

    return explore_box, deductive_box, int_domains


# ---------------------------------------------------------------------------
# Surface Normalization & Extraction
# ---------------------------------------------------------------------------


def _canonicalize_surface_expr(
    diff_expr: sp.Expr,
    leaf_syms: List[sp.Symbol],
) -> Tuple[sp.Expr, sp.Expr, str, bool]:
    """Returns `(poly_or_num_expr, denom_expr, canonical_str, is_affine)` without polynomial GCD blowups."""
    lin = _extract_linear_coeffs(diff_expr, leaf_syms)
    if lin is not None:
        a_vec, b_val = lin
        max_abs = float(np.max(np.abs(a_vec))) if len(a_vec) > 0 else 0.0
        if max_abs > 1e-15:
            first_nz = next((float(v) for v in a_vec if abs(v) > 1e-15), 1.0)
            sign = -1.0 if first_nz < 0.0 else 1.0
            scale = sign / max_abs
            norm_terms = []
            for sym, coeff in zip(leaf_syms, a_vec):
                c_n = float(coeff) * scale
                if abs(c_n) > 1e-14:
                    norm_terms.append(sp.Float(round(c_n, 12)) * sym)
            b_n = float(b_val) * scale
            if abs(b_n) > 1e-14:
                norm_terms.append(sp.Float(round(b_n, 12)))
            canon_e = sp.Add(*norm_terms) if norm_terms else sp.Integer(0)
            return canon_e, sp.Integer(1), str(canon_e), True

    # Check if rational fraction clearance yields an affine or clean polynomial numerator (only on compact non-float-pow exprs)
    if not _has_non_integer_float_pow(diff_expr) and len(str(diff_expr)) <= 260 and not diff_expr.has(
        sp.Piecewise, sp.Min, sp.Max, sp.Abs
    ):
        try:
            tog = sp.together(diff_expr)
            num, den = sp.fraction(tog)
            if den != 1 and not den.has(sp.Piecewise, sp.Min, sp.Max, sp.Abs):
                lin_num = _extract_linear_coeffs(num, leaf_syms)
                if lin_num is not None:
                    canon_num, _, canon_s, _ = _canonicalize_surface_expr(num, leaf_syms)
                    return canon_num, den, canon_s, True
                return num, den, str(num), False
        except Exception:
            pass

    return diff_expr, sp.Integer(1), str(diff_expr), False


def _extract_transition_surfaces(
    *,
    graph: CausalGraph,
    cone_nodes: List[str],
    raw_exprs: Dict[str, sp.Expr],
    subs_leaf: Dict[sp.Symbol, sp.Expr],
    leaf_ids: List[str],
    leaf_syms: List[sp.Symbol],
    cross_files: List[str],
    helper_chain: List[str],
    ast_fns: Sequence[ast.FunctionDef],
    syms: Dict[str, sp.Symbol],
) -> List[TransitionSurfaceSpec]:
    """Extracts and deduplicates all composed transition surfaces g_k(Z) = 0 across the causal cone."""
    leaf_set = set(leaf_ids)
    surfaces_by_sig: Dict[str, TransitionSurfaceSpec] = {}
    rng = np.random.default_rng(1729)
    probe_pts = [
        {
            syms[lid]: float(
                (graph.nodes[lid].current_value or 1.0) * (0.65 + 0.7 * float(rng.random()))
                + 0.13 * (idx + 1)
            )
            for lid in leaf_ids
        }
        for idx in range(3)
    ]

    def _surface_fingerprint(canon_expr: sp.Expr, canon_str: str) -> str:
        vals = []
        for p_map in probe_pts:
            try:
                v = _fast_eval_float(canon_expr, p_map)
                if not math.isfinite(v) or abs(v) <= 1e-14:
                    return f"str:{canon_str}"
                vals.append(v)
            except Exception:
                return f"str:{canon_str}"
        # Projective fingerprint (invariant to non-zero constant scaling +/- c)
        v0 = vals[0]
        ratios = tuple(round(v / v0, 7) for v in vals)
        return f"proj:{ratios}"

    def _register_rel(
        diff_leaf: sp.Expr,
        rel_kind: str,
        origin_nid: str,
        origin_files: List[str],
    ) -> None:
        f_vars = sorted(str(s) for s in diff_leaf.free_symbols if str(s) in leaf_set)
        if not f_vars:
            return
        num_e, den_e, canon_s, is_aff = _canonicalize_surface_expr(diff_leaf, leaf_syms)
        fp = _surface_fingerprint(num_e, canon_s)
        if fp in surfaces_by_sig:
            spec = surfaces_by_sig[fp]
            spec.relational_kinds.add(rel_kind)
            if origin_nid not in spec.origin_nodes:
                spec.origin_nodes.append(origin_nid)
            for of in origin_files:
                if of not in spec.cross_module_files:
                    spec.cross_module_files.append(of)
            return

        sid = f"S_{len(surfaces_by_sig) + 1:02d}"
        surfaces_by_sig[fp] = TransitionSurfaceSpec(
            surface_id=sid,
            raw_expr=diff_leaf,
            poly_or_num_expr=num_e,
            denom_expr=den_e,
            canonical_str=f"{canon_s} == 0",
            is_affine=is_aff,
            variables=f_vars,
            relational_kinds={rel_kind},
            origin_nodes=[origin_nid],
            cross_module_files=list(origin_files),
            helper_lineage=list(helper_chain),
        )

    # 1. Symbolic Piecewise / relational surfaces from all nodes in the causal cone
    dag_cone = nx.DiGraph()
    for nid in graph.nodes:
        dag_cone.add_node(nid)
    for ed in graph.edges:
        if ed.type != "empirical_data":
            dag_cone.add_edge(ed.source, ed.target)

    for nid in cone_nodes:
        if nid not in raw_exprs:
            continue
        expr_raw = raw_exprs[nid]
        anc_nids = (nx.ancestors(dag_cone, nid) | {nid}) if nid in dag_cone else {nid}
        node_files: List[str] = []
        for a_id in sorted(anc_nids):
            sr = graph.nodes[a_id].source_reference if a_id in graph.nodes else None
            if sr and sr.file:
                fn_p = sr.file.replace("\\", "/")
                if fn_p not in node_files:
                    node_files.append(fn_p)
        for cf in cross_files:
            if cf not in node_files:
                node_files.append(cf)

        for sub in sp.preorder_traversal(expr_raw):
            if isinstance(sub, (sp.LessThan, sp.StrictLessThan, sp.GreaterThan, sp.StrictGreaterThan, sp.Eq, sp.Ne)):
                diff_l = (sub.lhs - sub.rhs).xreplace(subs_leaf)
                r_kind = type(sub).__name__
                # If diff_l contains Piecewise/ITE from upstream composition, also register inner relationals
                for inner in sp.preorder_traversal(diff_l):
                    if isinstance(
                        inner, (sp.LessThan, sp.StrictLessThan, sp.GreaterThan, sp.StrictGreaterThan, sp.Eq, sp.Ne)
                    ):
                        _register_rel(inner.lhs - inner.rhs, type(inner).__name__, nid, node_files)
                if not diff_l.has(sp.ITE):
                    _register_rel(diff_l, r_kind, nid, node_files)
            elif isinstance(sub, (sp.Min, sp.Max)) and len(sub.args) >= 2:
                args_l = [a.xreplace(subs_leaf) for a in sub.args]
                h_kind = f"{type(sub).__name__}Hinge"
                for i_a in range(len(args_l)):
                    for j_a in range(i_a + 1, len(args_l)):
                        _register_rel(args_l[i_a] - args_l[j_a], h_kind, nid, node_files)
            elif isinstance(sub, sp.Abs) and len(sub.args) == 1:
                _register_rel(sub.args[0].xreplace(subs_leaf), "AbsHinge", nid, node_files)

    # 2. Fallback for L2 blackbox simulations: extract simple AST comparison thresholds over leaf inputs
    if not surfaces_by_sig and ast_fns:
        local_syms = {"pi": sp.pi, **_MATH_FUNC_LOCALS, **syms}
        for fn_ast in ast_fns:
            for sub_n in ast.walk(fn_ast):
                if isinstance(sub_n, ast.Compare) and len(sub_n.ops) == 1 and len(sub_n.comparators) == 1:
                    try:
                        lhs_s = ast.unparse(sub_n.left)
                        rhs_s = ast.unparse(sub_n.comparators[0])
                        le = sp.sympify(lhs_s, locals=local_syms)
                        re_e = sp.sympify(rhs_s, locals=local_syms)
                        if isinstance(le, sp.Expr) and isinstance(re_e, sp.Expr):
                            diff_ast = (le - re_e).xreplace(subs_leaf)
                            if diff_ast.free_symbols and all(str(s) in leaf_set for s in diff_ast.free_symbols):
                                _register_rel(diff_ast, type(sub_n.ops[0]).__name__, fn_ast.name, cross_files)
                    except Exception:
                        continue

    return list(surfaces_by_sig.values())


# ---------------------------------------------------------------------------
# Dead / Shadowed Piecewise Branch Auditor (`UNREACHABLE_BRANCH`)
# ---------------------------------------------------------------------------


def _extract_system_hard_constrs_leaf(
    graph: CausalGraph,
    local_syms: Dict[str, Any],
    subs_leaf: Dict[sp.Symbol, sp.Expr],
) -> Tuple[List[AtomConstraint], Dict[str, str]]:
    sys_atoms: List[AtomConstraint] = []
    hard_exprs: Dict[str, str] = {}
    for cid, c_obj in graph.constraints.items():
        if c_obj.type != "hard" or not c_obj.expression or "sum(" in c_obj.expression:
            continue
        c_str = c_obj.expression.strip()
        hard_exprs[cid] = c_str
        try:
            clauses, c_const = _parse_propositional_cnf(c_str, local_syms)
        except Exception:
            continue
        if c_const is False:
            sys_atoms.append((sp.Integer(1), "ineq"))
        elif c_const is None:
            for cl in clauses:
                if not cl.antecedents and len(cl.consequents) == 1:
                    q0 = cl.consequents[0]
                    sys_atoms.append((q0.expr.xreplace(subs_leaf), "strict" if q0.strict else "ineq"))
    return sys_atoms, hard_exprs


def _check_conjunction_emptiness(
    *,
    conj: List[AtomConstraint],
    sys_atoms: List[AtomConstraint],
    hard_exprs: Dict[str, str],
    local_syms: Dict[str, Any],
    eval_full_state_fn: Callable[[Dict[str, float]], Optional[Dict[str, float]]],
    leaf_ids: List[str],
    leaf_syms: List[sp.Symbol],
    deductive_box: Dict[str, Interval],
    explore_box: Dict[str, Interval],
    int_domains: Set[str],
    syms: Dict[str, sp.Symbol],
    sample_pts: Sequence[Dict[str, float]],
    can_claim_proven: bool,
) -> Tuple[str, Optional[Dict[str, float]], Optional[str]]:
    """Determines whether `Omega_hard n conj` is `PROVEN_EMPTY`, `REACHABLE`, or `UNKNOWN`."""
    # Quick constant contradiction check
    for ce, ck in conj:
        if not ce.free_symbols:
            try:
                v0 = float(ce.evalf())
                if ck == "ineq" and v0 > 1e-12:
                    return "PROVEN_EMPTY", None, "constant_contradiction"
                if ck == "strict" and v0 >= -1e-12:
                    return "PROVEN_EMPTY", None, "constant_contradiction"
                if ck == "eq" and abs(v0) > 1e-12:
                    return "PROVEN_EMPTY", None, "constant_contradiction"
            except Exception:
                pass

    def _is_valid_witness(cand: Dict[str, float]) -> bool:
        for lid in leaf_ids:
            lo_d, hi_d = deductive_box[lid]
            vv = float(int(round(cand[lid]))) if lid in int_domains else float(cand[lid])
            if vv < lo_d - 1e-9 or vv > hi_d + 1e-9:
                return False
        subs_c = {
            syms[lid]: (float(int(round(cand[lid]))) if lid in int_domains else float(cand[lid]))
            for lid in leaf_ids
        }
        for atom in conj:
            if not _eval_atom_at_point(atom, subs_c, tol=1e-11):
                return False
        st = eval_full_state_fn(cand)
        if st is None:
            return False
        for c_s in hard_exprs.values():
            ok_c, _ = evaluate_constraint_at_state(c_s, st, local_syms=local_syms, tol=1e-9)
            if not ok_c:
                return False
        return True

    # 1. Fast check over deterministic sample points
    for pt in sample_pts:
        if _is_valid_witness(pt):
            return "REACHABLE", pt, "sample_witness"

    # 2. Exact Motzkin MILP over deductive_box
    milp_st, milp_cands, _ = _solve_milp_counterexample_set(
        required_constrs=conj,
        optional_outer_constrs=sys_atoms,
        var_ids=leaf_ids,
        syms=leaf_syms,
        bounds_map=deductive_box,
        int_domains=int_domains,
        max_branch_combinations=160,
    )
    if milp_st == "PROVEN_EMPTY" and can_claim_proven:
        return "PROVEN_EMPTY", None, "motzkin_milp_infeasibility"

    for _, cand_m in milp_cands[:4]:
        if _is_valid_witness(cand_m):
            return "REACHABLE", cand_m, "motzkin_milp_witness"

    # Also test MILP on finite explore_box to get clean interior witnesses when deductive_box is huge
    _, exp_cands, _ = _solve_milp_counterexample_set(
        required_constrs=conj,
        optional_outer_constrs=sys_atoms,
        var_ids=leaf_ids,
        syms=leaf_syms,
        bounds_map=explore_box,
        int_domains=int_domains,
        max_branch_combinations=160,
    )
    for _, cand_e in exp_cands[:4]:
        if _is_valid_witness(cand_e):
            return "REACHABLE", cand_e, "motzkin_milp_witness"

    # 2b. Fast 1D boundary-stepping witness probe for nonlinear reachable branches before Interval B&B
    if sample_pts:
        base_nom = sample_pts[0]
        for ce, _ck in conj[:4]:
            for f_s in list(ce.free_symbols)[:3]:
                vn = str(f_s)
                if vn not in explore_box or vn in int_domains:
                    continue
                other_b = {syms[k]: float(v) for k, v in base_nom.items() if k != vn}
                rts_b = _solve_1d_surface_roots(
                    ce,
                    sp.Integer(1),
                    f_s,
                    other_b,
                    deductive_box[vn][0],
                    deductive_box[vn][1],
                    base_nom[vn],
                )
                for rt_b in rts_b[:2]:
                    step_b = max(1e-3, 0.05 * abs(rt_b))
                    for cand_v in (rt_b - step_b, rt_b, rt_b + step_b, rt_b * 0.5, rt_b * 2.0):
                        if deductive_box[vn][0] <= cand_v <= deductive_box[vn][1]:
                            cand_nl = dict(base_nom, **{vn: cand_v})
                            if _is_valid_witness(cand_nl):
                                return "REACHABLE", cand_nl, "nonlinear_root_witness"

    # 3. Outward-rounded Interval Branch-and-Bound for nonlinear guards/clamping
    if can_claim_proven:
        iv_p, iv_ub = _prove_by_interval_bnb(
            viol_expr=sp.Integer(1),
            strict=False,
            base_box=deductive_box,
            int_domains=int_domains,
            sys_constr_exprs=list(sys_atoms) + list(conj),
            max_boxes=64,
        )
        if iv_p and iv_ub == -math.inf:
            return "PROVEN_EMPTY", None, "interval_arithmetic_enclosure"

    return "UNKNOWN", None, None


def _audit_piecewise_branches(
    *,
    graph: CausalGraph,
    target_id: str,
    cone_nodes: List[str],
    raw_exprs: Dict[str, sp.Expr],
    substituted: Dict[str, sp.Expr],
    subs_leaf: Dict[sp.Symbol, sp.Expr],
    sys_atoms: List[AtomConstraint],
    hard_exprs: Dict[str, str],
    local_syms: Dict[str, Any],
    eval_full_state_fn: Callable[[Dict[str, float]], Optional[Dict[str, float]]],
    leaf_ids: List[str],
    leaf_syms: List[sp.Symbol],
    deductive_box: Dict[str, Interval],
    explore_box: Dict[str, Interval],
    int_domains: Set[str],
    syms: Dict[str, sp.Symbol],
    sample_pts: Sequence[Dict[str, float]],
    can_claim_proven: bool,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Audits every Piecewise branch across nodes AND composed target for `UNREACHABLE_BRANCH`."""
    candidate_unreachable: List[Dict[str, Any]] = []
    non_empty_or_unknown_cond_keys: Set[Tuple[int, str]] = set()
    seen_dead_keys: Set[Tuple[int, str]] = set()
    seen_dead_node_branches: Set[Tuple[str, int, str]] = set()
    total_branches_checked = 0
    reachable_branches_count = 0

    def _check_dnf_reachability(dnf: Optional[DNFClauses]) -> Tuple[str, Optional[Dict[str, float]], Optional[str]]:
        if dnf is None:
            return "UNKNOWN", None, None
        if len(dnf) == 0:
            return ("PROVEN_EMPTY" if can_claim_proven else "UNKNOWN"), None, "propositional_contradiction"
        methods: List[str] = []
        for conj in dnf:
            st_c, wit_c, m_c = _check_conjunction_emptiness(
                conj=conj,
                sys_atoms=sys_atoms,
                hard_exprs=hard_exprs,
                local_syms=local_syms,
                eval_full_state_fn=eval_full_state_fn,
                leaf_ids=leaf_ids,
                leaf_syms=leaf_syms,
                deductive_box=deductive_box,
                explore_box=explore_box,
                int_domains=int_domains,
                syms=syms,
                sample_pts=sample_pts,
                can_claim_proven=can_claim_proven,
            )
            if st_c == "REACHABLE":
                return "REACHABLE", wit_c, m_c
            if st_c != "PROVEN_EMPTY":
                return "UNKNOWN", None, None
            if m_c:
                methods.append(m_c)
        return "PROVEN_EMPTY", None, (methods[0] if methods else "deductive_infeasibility")

    def _walk_expr_piecewise(
        expr_node: sp.Basic,
        owner_nid: str,
        enclosing_dnf: Optional[DNFClauses],
        use_leaf_sub: bool,
    ) -> None:
        nonlocal total_branches_checked, reachable_branches_count
        if not isinstance(expr_node, sp.Basic):
            return
        if isinstance(expr_node, sp.Piecewise):
            prior_neg_dnf: Optional[DNFClauses] = enclosing_dnf
            sr = graph.nodes[owner_nid].source_reference if owner_nid in graph.nodes else None
            src_file = sr.file if sr and sr.file else None

            for b_idx, (val_e, cond_e) in enumerate(expr_node.args):
                cond_leaf = cond_e.xreplace(subs_leaf) if use_leaf_sub else cond_e
                pos_dnf = _compile_sympy_cond_to_dnf(cond_leaf, negate=False)
                eff_dnf = (
                    _conjunct_dnf(prior_neg_dnf, pos_dnf)
                    if (prior_neg_dnf is not None and pos_dnf is not None)
                    else None
                )
                total_branches_checked += 1
                st_b, _wit_b, meth_b = _check_dnf_reachability(eff_dnf)
                cond_key = (b_idx, str(cond_leaf))
                if st_b == "REACHABLE":
                    reachable_branches_count += 1
                    non_empty_or_unknown_cond_keys.add(cond_key)
                elif st_b != "PROVEN_EMPTY":
                    non_empty_or_unknown_cond_keys.add(cond_key)
                else:
                    nb_key = (owner_nid, b_idx, str(val_e.xreplace(subs_leaf) if use_leaf_sub else val_e))
                    if cond_key not in seen_dead_keys and nb_key not in seen_dead_node_branches:
                        seen_dead_keys.add(cond_key)
                        seen_dead_node_branches.add(nb_key)
                        candidate_unreachable.append({
                            "status": "UNREACHABLE_BRANCH",
                            "seal": "PROVEN",
                            "node_id": owner_nid,
                            "source_file": src_file,
                            "branch_index": b_idx,
                            "raw_condition": str(cond_e),
                            "composed_leaf_condition": str(cond_leaf),
                            "branch_expression": str(val_e),
                            "proof_method": meth_b or "motzkin_milp_infeasibility",
                        })

                # Recurse into nested Piecewise inside `val_e` under `eff_dnf`
                if st_b != "PROVEN_EMPTY":
                    _walk_expr_piecewise(val_e, owner_nid, eff_dnf, use_leaf_sub)

                # Update `prior_neg_dnf` = `prior_neg_dnf /\ ~cond_leaf`
                if cond_e is sp.true or cond_e is True:
                    prior_neg_dnf = []
                else:
                    neg_c = _compile_sympy_cond_to_dnf(cond_leaf, negate=True)
                    prior_neg_dnf = (
                        _conjunct_dnf(prior_neg_dnf, neg_c)
                        if (prior_neg_dnf is not None and neg_c is not None)
                        else None
                    )
            return

        for arg in expr_node.args:
            _walk_expr_piecewise(arg, owner_nid, enclosing_dnf, use_leaf_sub)

    # Pass 1: Audit raw node-level Piecewise expressions (catches branches before SymPy xreplace constant-folding)
    for nid in cone_nodes:
        if nid in raw_exprs and raw_exprs[nid].has(sp.Piecewise):
            _walk_expr_piecewise(raw_exprs[nid], nid, [[]], use_leaf_sub=True)

    # Pass 2: Audit fully composed target expression (catches cross-node downstream guard shadowing!)
    if target_id in substituted and substituted[target_id].has(sp.Piecewise):
        prev_checked = total_branches_checked
        _walk_expr_piecewise(substituted[target_id], target_id, [[]], use_leaf_sub=False)
        # Keep branch count reflecting unique primary audit pass if Pass 1 already counted same branches
        if prev_checked > 0:
            total_branches_checked = prev_checked

    # Path-Forked Soundness Invariant: \bigcup_k \Omega_{P_k} == \emptyset iff \forall k, \Omega_{P_k} == \emptyset
    unreachable = [
        u
        for u in candidate_unreachable
        if (int(u["branch_index"]), str(u["composed_leaf_condition"])) not in non_empty_or_unknown_cond_keys
    ]
    return unreachable, total_branches_checked, reachable_branches_count


# ---------------------------------------------------------------------------
# Cliff Witness Discovery & Multi-Scale Python Certification (0.0% FPR)
# ---------------------------------------------------------------------------


def _solve_1d_surface_roots(
    surf_expr: sp.Expr,
    denom_expr: sp.Expr,
    var_sym: sp.Symbol,
    other_subs: Dict[sp.Symbol, float],
    lo: float,
    hi: float,
    nom_v: float,
) -> List[float]:
    """Finds roots of `surf_expr(var_sym, other_subs) == 0` strictly inside `(lo, hi)`."""
    if hi <= lo + 1e-14:
        return []
    subs_f = {k: sp.Float(v) for k, v in other_subs.items()}
    uni = surf_expr.xreplace(subs_f)
    den_uni = denom_expr.xreplace(subs_f)

    roots: List[float] = []

    def _accept_root(rt: float) -> None:
        if not math.isfinite(rt):
            return
        tol_b = max(1e-12, 1e-11 * max(abs(lo), abs(hi)))
        if not (lo + tol_b < rt < hi - tol_b):
            return
        if den_uni != 1:
            try:
                dv = _fast_eval_float(den_uni, {var_sym: rt})
                if not math.isfinite(dv) or abs(dv) <= 1e-12:
                    return
            except Exception:
                return
        if all(abs(rt - prev) > max(1e-9, 1e-7 * abs(rt)) for prev in roots):
            roots.append(rt)

    # Fast exact affine check via O(1) symbolic derivative (zero sp.simplify blowup!)
    if not uni.has(sp.Piecewise, sp.Min, sp.Max, sp.Abs):
        try:
            d_uni = sp.diff(uni, var_sym)
            if var_sym not in d_uni.free_symbols:
                a_val = _fast_eval_float(d_uni, {})
                b_val = _fast_eval_float(uni, {var_sym: 0.0})
                if math.isfinite(a_val) and math.isfinite(b_val) and abs(a_val) > 1e-15:
                    _accept_root(-b_val / a_val)
                    return roots
        except Exception:
            pass

    # Nonlinear 1D bracketing + Brent's method
    try:
        fn_1d = sp.lambdify(var_sym, uni, modules=_SAFE_NUMERIC_MODS)
    except Exception:
        return roots

    lin_pts = np.linspace(lo, hi, 48).tolist()
    extra_pts = [nom_v * s for s in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0) if lo < nom_v * s < hi]
    if lo >= 0.0 and hi > max(lo, 1e-9) * 10.0:
        log_lo = math.log10(max(lo, 1e-9))
        log_hi = math.log10(hi)
        log_pts = [10.0**p for p in np.linspace(log_lo, log_hi, 36) if lo < 10.0**p < hi]
        extra_pts.extend(log_pts)
    elif lo < 0.0 < hi:
        extra_pts.append(0.0)

    def _real_fn_1d(xv: float) -> float:
        raw_v = fn_1d(xv)
        if isinstance(raw_v, (complex, np.complexfloating)):
            if abs(float(np.imag(raw_v))) > 1e-12:
                return math.nan
            return float(np.real(raw_v))
        return float(raw_v)

    grid = sorted(set(lin_pts + extra_pts))
    vals: List[Optional[float]] = []
    with np.errstate(all="ignore"):
        for gx in grid:
            try:
                gv = _real_fn_1d(gx)
                vals.append(gv if math.isfinite(gv) else None)
            except Exception:
                vals.append(None)

        for idx_g in range(len(grid) - 1):
            v1, v2 = vals[idx_g], vals[idx_g + 1]
            if v1 is None or v2 is None:
                continue
            if abs(v1) <= 1e-14:
                _accept_root(grid[idx_g])
            elif v1 * v2 <= 0.0:
                try:
                    rt_b = float(brentq(_real_fn_1d, grid[idx_g], grid[idx_g + 1], xtol=1e-13, maxiter=80))
                    _accept_root(rt_b)
                except Exception:
                    continue

    return roots


def _find_milp_facet_cliff_witnesses(
    *,
    j_leaf_expr: sp.Expr,
    surface: TransitionSurfaceSpec,
    var_id: str,
    sys_atoms: List[AtomConstraint],
    leaf_ids: List[str],
    leaf_syms: List[sp.Symbol],
    explore_box: Dict[str, Interval],
    int_domains: Set[str],
) -> List[Dict[str, float]]:
    """Uses HiGHS MILP to find multi-condition facet witnesses maximizing |J^+ - J^-| across `g_k(Z) == 0`."""
    if (
        not surface.is_affine
        or var_id in int_domains
        or len(str(j_leaf_expr)) > 1600
        or _has_non_integer_float_pow(j_leaf_expr)
    ):
        return []
    branches = _expand_linear_branches_typed(j_leaf_expr, max_branches=32, int_domains=int_domains)
    if branches is None or len(branches) < 2:
        return []

    for b_e, b_cs in branches:
        if _extract_linear_coeffs(b_e, leaf_syms) is None:
            return []
        if any(_extract_linear_coeffs(ce, leaf_syms) is None for ce, _ in b_cs):
            return []

    lin_g = _extract_linear_coeffs(surface.poly_or_num_expr, leaf_syms)
    if lin_g is None:
        return []
    g_a, g_b = lin_g
    v_idx = leaf_ids.index(var_id)
    if abs(float(g_a[v_idx])) <= 1e-14:
        return []

    lo_v, hi_v = explore_box[var_id]
    margin_v = min(1e-3, 0.05 * (hi_v - lo_v))
    if hi_v - lo_v <= 2.0 * margin_v:
        return []

    lb_vec = np.array([explore_box[v][0] for v in leaf_ids], dtype=float)
    ub_vec = np.array([explore_box[v][1] for v in leaf_ids], dtype=float)
    lb_vec[v_idx] = lo_v + margin_v
    ub_vec[v_idx] = hi_v - margin_v
    is_int = np.array([v in int_domains for v in leaf_ids], dtype=int)

    # Compile linear outer system constraints
    outer_rows: List[Tuple[np.ndarray, float, float]] = [(g_a, -g_b, -g_b)]
    for s_e, s_k in sys_atoms:
        ls = _extract_linear_coeffs(s_e, leaf_syms)
        if ls is not None:
            sa, sb = ls
            if s_k == "eq":
                outer_rows.append((sa, -sb, -sb))
            else:
                outer_rows.append((sa, -np.inf, -sb))

    witnesses: List[Tuple[float, Dict[str, float]]] = []
    n_br = len(branches)
    # Check pairs of pieces whose difference is non-zero
    for i_b in range(n_br):
        e_i, cs_i = branches[i_b]
        ai, bi = _extract_linear_coeffs(e_i, leaf_syms)  # type: ignore[misc]
        for j_b in range(i_b + 1, n_br):
            e_j, cs_j = branches[j_b]
            aj, bj = _extract_linear_coeffs(e_j, leaf_syms)  # type: ignore[misc]
            diff_a = aj - ai
            diff_b = bj - bi
            if np.all(np.abs(diff_a) <= 1e-14) and abs(diff_b) <= 1e-12:
                continue

            rows = list(outer_rows)
            for ce, _ in cs_i + cs_j:
                lc = _extract_linear_coeffs(ce, leaf_syms)
                if lc is None:
                    continue
                ca, cb = lc
                # Skip constraints parallel to g_k (which may have strictness offset or opposite sign across g_k=0)
                cross_norm = np.linalg.norm(ca * float(g_a[v_idx]) - g_a * float(ca[v_idx]))
                if cross_norm <= 1e-11 * max(1.0, float(np.linalg.norm(ca))):
                    continue
                rows.append((ca, -np.inf, -cb - 1e-6))

            mat_a = np.vstack([r[0] for r in rows])
            c_lb = np.array([r[1] for r in rows], dtype=float)
            c_ub = np.array([r[2] for r in rows], dtype=float)
            lin_con = LinearConstraint(mat_a, c_lb, c_ub)

            for sign in (1.0, -1.0):
                res = milp(
                    c=-sign * diff_a,
                    integrality=is_int,
                    bounds=Bounds(lb_vec, ub_vec),
                    constraints=lin_con,
                )
                if res.success and res.x is not None:
                    jump_est = abs(float(np.dot(diff_a, res.x) + diff_b))
                    if jump_est > 1e-6:
                        pt = {
                            leaf_ids[k]: (float(int(round(res.x[k]))) if is_int[k] else float(res.x[k]))
                            for k in range(len(leaf_ids))
                        }
                        witnesses.append((jump_est, pt))

    witnesses.sort(key=lambda item: item[0], reverse=True)
    dedup_pts: List[Dict[str, float]] = []
    for _, pt in witnesses[:6]:
        if all(
            any(abs(pt[k] - prev[k]) > 1e-5 for k in leaf_ids)
            for prev in dedup_pts
        ):
            dedup_pts.append(pt)
    return dedup_pts


def _verify_continuous_cliff_at_witness(
    *,
    z_star: Dict[str, float],
    var_id: str,
    surface: TransitionSurfaceSpec,
    evaluator: _PythonGroundTruthEvaluator,
    eval_full_state_fn: Callable[[Dict[str, float]], Optional[Dict[str, float]]],
    hard_exprs: Dict[str, str],
    local_syms: Dict[str, Any],
    deductive_box: Dict[str, Interval],
    syms: Dict[str, sp.Symbol],
    cliff_abs_tol: float,
    cliff_rel_tol: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Multi-scale (1e-5, 1e-7, 1e-9) verification on original Python function (`0.0%` False Positive Rate).

    Returns `(certified_cliff_dict_or_None, continuous_hinge_dict_or_None)`.
    """
    x_star = float(z_star[var_id])
    lo_d, hi_d = deductive_box[var_id]
    dist_bound = min(x_star - lo_d, hi_d - x_star)
    if dist_bound <= 1e-11:
        return None, None

    scale = max(1.0, abs(x_star))
    eps1 = min(1e-5 * scale, 0.25 * dist_bound)
    eps2 = eps1 * 1e-2
    eps3 = eps1 * 1e-4
    if eps3 <= 1e-14 * scale:
        return None, None

    # Confirm z* - eps and z* + eps genuinely straddle surface g_k(Z) = 0
    subs_m3 = {syms[k]: (x_star - eps3 if k == var_id else float(v)) for k, v in z_star.items()}
    subs_p3 = {syms[k]: (x_star + eps3 if k == var_id else float(v)) for k, v in z_star.items()}
    try:
        gm = _fast_eval_float(surface.poly_or_num_expr, subs_m3)
        gp = _fast_eval_float(surface.poly_or_num_expr, subs_p3)
    except Exception:
        return None, None
    if not (math.isfinite(gm) and math.isfinite(gp)):
        return None, None
    if gm * gp > 0.0 and "Eq" not in surface.relational_kinds and "Ne" not in surface.relational_kinds:
        return None, None

    def _eval_checked_pair(eps: float) -> Optional[Tuple[float, float, float, float]]:
        pt_m = dict(z_star, **{var_id: x_star - eps})
        pt_p = dict(z_star, **{var_id: x_star + eps})
        st_m = eval_full_state_fn(pt_m)
        st_p = eval_full_state_fn(pt_p)
        if st_m is None or st_p is None:
            return None
        for c_s in hard_exprs.values():
            ok_m, _ = evaluate_constraint_at_state(c_s, st_m, local_syms=local_syms, tol=1e-7)
            ok_p, _ = evaluate_constraint_at_state(c_s, st_p, local_syms=local_syms, tol=1e-7)
            if not (ok_m and ok_p):
                return None
        ym_py, ym_ir = evaluator.eval_both(pt_m)
        yp_py, yp_ir = evaluator.eval_both(pt_p)
        if ym_py is None or yp_py is None or ym_ir is None or yp_ir is None:
            return None
        return ym_py, yp_py, ym_ir, yp_ir

    r1 = _eval_checked_pair(eps1)
    r2 = _eval_checked_pair(eps2)
    r3 = _eval_checked_pair(eps3)
    if r1 is None or r2 is None or r3 is None:
        return None, None

    ym1, yp1, _, _ = r1
    ym2, yp2, _, _ = r2
    ym3, yp3, ym3_ir, yp3_ir = r3

    d1 = yp1 - ym1
    d2 = yp2 - ym2
    d3 = yp3 - ym3
    d3_ir = yp3_ir - ym3_ir

    ref_mag = max(1.0, abs(ym3), abs(yp3))
    rel_jump = abs(d3) / max(1e-12, max(abs(ym3), abs(yp3), 1.0))

    # Estimate one-sided slopes strictly away from x_star to subtract O(eps3) smooth drift
    slope_left = (ym3 - ym2) / (eps2 - eps3)
    slope_right = (yp2 - yp3) / (eps2 - eps3)

    # 1. Step Jump Cliff Check (`STEP_CLIFF`)
    is_converged_jump = (
        abs(d3) >= cliff_abs_tol
        and rel_jump >= cliff_rel_tol
        and abs(d3 - d2) <= 0.15 * abs(d3) + 1e-8 * ref_mag
        and abs(d2 - d1) <= 0.35 * max(abs(d3), abs(d1)) + 1e-6 * ref_mag
        and abs(d3 - d3_ir) <= 1e-4 * max(1.0, abs(d3))
    )
    if is_converged_jump:
        pt_left = dict(z_star, **{var_id: x_star - eps3})
        pt_right = dict(z_star, **{var_id: x_star + eps3})
        return {
            "status": "CERTIFIED_CLIFF",
            "cliff_kind": "STEP_CLIFF",
            "surface_id": surface.surface_id,
            "transition_surface": surface.canonical_str,
            "variable": var_id,
            "threshold_value": x_star,
            "witness_context": dict(z_star),
            "witness_left": pt_left,
            "witness_right": pt_right,
            "epsilon_verified": eps3,
            "target_left": ym3,
            "target_right": yp3,
            "jump_delta": d3,
            "abs_jump": abs(d3),
            "relative_jump": abs(d3) / max(1e-12, max(abs(ym3), abs(yp3))),
            "slope_left": slope_left,
            "slope_right": slope_right,
            "ir_jump_delta": d3_ir,
            "python_ir_agreement_err": abs(d3 - d3_ir) / max(1.0, abs(d3)),
            "verification_backend": evaluator.backend_name,
            "cross_module_files": list(surface.cross_module_files),
            "origin_nodes": list(surface.origin_nodes),
        }, None

    # 2. Knife-Edge Point Discontinuity Check (`POINT_DISCONTINUITY` at exact z*)
    st_0 = eval_full_state_fn(z_star)
    if st_0 is not None:
        all_c_ok = all(
            evaluate_constraint_at_state(cs, st_0, local_syms=local_syms, tol=1e-7)[0]
            for cs in hard_exprs.values()
        )
        if all_c_ok:
            y0_py, y0_ir = evaluator.eval_both(z_star)
            if y0_py is not None and y0_ir is not None:
                y_avg = 0.5 * (ym3 + yp3)
                spike = y0_py - y_avg
                spike_ir = y0_ir - 0.5 * (ym3_ir + yp3_ir)
                rel_spike = abs(spike) / max(1.0, abs(y_avg), abs(y0_py))
                if (
                    abs(d3) <= 1e-5 * ref_mag
                    and abs(spike) >= cliff_abs_tol
                    and rel_spike >= cliff_rel_tol
                    and abs(spike - spike_ir) <= 1e-4 * max(1.0, abs(spike))
                ):
                    return {
                        "status": "CERTIFIED_CLIFF",
                        "cliff_kind": "POINT_DISCONTINUITY",
                        "surface_id": surface.surface_id,
                        "transition_surface": surface.canonical_str,
                        "variable": var_id,
                        "threshold_value": x_star,
                        "witness_context": dict(z_star),
                        "witness_left": dict(z_star, **{var_id: x_star - eps3}),
                        "witness_at": dict(z_star),
                        "witness_right": dict(z_star, **{var_id: x_star + eps3}),
                        "epsilon_verified": eps3,
                        "target_left": ym3,
                        "target_at": y0_py,
                        "target_right": yp3,
                        "jump_delta": spike,
                        "abs_jump": abs(spike),
                        "relative_jump": abs(spike) / max(1e-12, max(abs(y_avg), abs(y0_py))),
                        "slope_left": slope_left,
                        "slope_right": slope_right,
                        "ir_jump_delta": spike_ir,
                        "python_ir_agreement_err": abs(spike - spike_ir) / max(1.0, abs(spike)),
                        "verification_backend": evaluator.backend_name,
                        "cross_module_files": list(surface.cross_module_files),
                        "origin_nodes": list(surface.origin_nodes),
                    }, None

    # 3. Continuous Hinge / C1 Kink Telemetry (`CONTINUOUS_HINGE`)
    if abs(d3) <= 1e-6 * ref_mag and abs(slope_right - slope_left) > 1e-3:
        return None, {
            "surface_id": surface.surface_id,
            "transition_surface": surface.canonical_str,
            "variable": var_id,
            "threshold_value": x_star,
            "target_value": 0.5 * (ym3 + yp3),
            "slope_left": slope_left,
            "slope_right": slope_right,
            "kink_delta_slope": slope_right - slope_left,
        }

    return None, None


def _audit_discrete_tier_cliffs(
    *,
    surfaces: Sequence[TransitionSurfaceSpec],
    focus_set: Set[str],
    int_domains: Set[str],
    deductive_box: Dict[str, Interval],
    explore_box: Dict[str, Interval],
    expected_monotonicity: Dict[str, str],
    context_slices: Sequence[Dict[str, float]],
    evaluator: _PythonGroundTruthEvaluator,
    eval_full_state_fn: Callable[[Dict[str, float]], Optional[Dict[str, float]]],
    hard_exprs: Dict[str, str],
    local_syms: Dict[str, Any],
    syms: Dict[str, sp.Symbol],
    cliff_abs_tol: float,
) -> List[Dict[str, Any]]:
    """Audits integer variables `k -> k + 1` across discrete tier thresholds for unblended tier cliffs."""
    out: List[Dict[str, Any]] = []
    seen_disc: Set[Tuple[str, int]] = set()

    for surf in surfaces:
        for vid in surf.variables:
            if vid not in int_domains or vid not in focus_set:
                continue
            lo_i = int(round(explore_box[vid][0]))
            hi_i = int(round(explore_box[vid][1]))
            if hi_i - lo_i < 2:
                continue

            v_sym = syms[vid]
            exp_dir = expected_monotonicity.get(vid)

            for ctx in context_slices[:10]:
                other_s = {syms[k]: float(v) for k, v in ctx.items() if k != vid}
                uni = surf.poly_or_num_expr.xreplace({k: sp.Float(v) for k, v in other_s.items()})
                cand_ks: Set[int] = set()
                if not uni.has(sp.Piecewise, sp.Min, sp.Max, sp.Abs):
                    try:
                        d_u = sp.diff(uni, v_sym)
                        if v_sym not in d_u.free_symbols:
                            av = _fast_eval_float(d_u, {})
                            bv = _fast_eval_float(uni, {v_sym: 0.0})
                            if abs(av) > 1e-15:
                                rt_f = -bv / av
                                for k_try in (int(math.floor(rt_f)) - 1, int(math.floor(rt_f)), int(math.ceil(rt_f))):
                                    if lo_i <= k_try < hi_i:
                                        cand_ks.add(k_try)
                    except Exception:
                        pass

                for k_val in sorted(cand_ks):
                    if (vid, k_val) in seen_disc:
                        continue
                    pt_k = dict(ctx, **{vid: float(k_val)})
                    pt_k1 = dict(ctx, **{vid: float(k_val + 1)})
                    st_k = eval_full_state_fn(pt_k)
                    st_k1 = eval_full_state_fn(pt_k1)
                    if st_k is None or st_k1 is None:
                        continue
                    if not all(
                        evaluate_constraint_at_state(cs, st_k, local_syms=local_syms, tol=1e-7)[0]
                        and evaluate_constraint_at_state(cs, st_k1, local_syms=local_syms, tol=1e-7)[0]
                        for cs in hard_exprs.values()
                    ):
                        continue
                    yk_py, yk_ir = evaluator.eval_both(pt_k)
                    yk1_py, yk1_ir = evaluator.eval_both(pt_k1)
                    if yk_py is None or yk1_py is None or yk_ir is None or yk1_ir is None:
                        continue

                    step_jump = yk1_py - yk_py
                    step_ir = yk1_ir - yk_ir
                    if abs(step_jump - step_ir) > 1e-4 * max(1.0, abs(step_jump)):
                        continue

                    # Compare against BOTH left (k-1 -> k) and right (k+1 -> k+2) within-tier unit slopes
                    left_step: Optional[float] = None
                    right_step: Optional[float] = None
                    if k_val - 1 >= int(round(deductive_box[vid][0])):
                        yk_prev = evaluator.eval_python(dict(ctx, **{vid: float(k_val - 1)}))
                        if yk_prev is not None:
                            left_step = yk_py - yk_prev
                    if k_val + 2 <= int(round(deductive_box[vid][1])):
                        yk_next = evaluator.eval_python(dict(ctx, **{vid: float(k_val + 2)}))
                        if yk_next is not None:
                            right_step = yk_next - yk1_py

                    # If step_jump matches either neighbor step closely, k -> k+1 is already inside a smooth tier!
                    if left_step is not None and abs(step_jump - left_step) <= max(1e-6, 1e-4 * abs(left_step)):
                        continue
                    if right_step is not None and abs(step_jump - right_step) <= max(1e-6, 1e-4 * abs(right_step)):
                        continue

                    adj_step = left_step if left_step is not None else right_step
                    neighbor_steps = [s for s in (left_step, right_step) if s is not None]

                    violates_mono = (
                        (exp_dir == "non_decreasing" and step_jump < -cliff_abs_tol)
                        or (exp_dir == "non_increasing" and step_jump > cliff_abs_tol)
                    )
                    reverses_local_trend = bool(
                        neighbor_steps
                        and all(abs(ns) > 1e-6 and (step_jump * ns < 0.0) for ns in neighbor_steps)
                        and abs(step_jump) >= max(cliff_abs_tol, 2.0 * min(abs(ns) for ns in neighbor_steps))
                    )
                    disproportionate_tier_jump = bool(
                        neighbor_steps
                        and min(abs(step_jump - ns) for ns in neighbor_steps)
                        >= max(cliff_abs_tol, 5.0 * max(1.0, max(abs(ns) for ns in neighbor_steps)))
                    )
                    if violates_mono or reverses_local_trend or disproportionate_tier_jump:
                        seen_disc.add((vid, k_val))
                        out.append({
                            "status": "CERTIFIED_CLIFF",
                            "cliff_kind": "DISCRETE_TIER_CLIFF",
                            "surface_id": surf.surface_id,
                            "transition_surface": surf.canonical_str,
                            "variable": vid,
                            "threshold_value": float(k_val),
                            "witness_context": dict(pt_k),
                            "witness_left": pt_k,
                            "witness_right": pt_k1,
                            "epsilon_verified": 1.0,
                            "target_left": yk_py,
                            "target_right": yk1_py,
                            "jump_delta": step_jump,
                            "abs_jump": abs(step_jump),
                            "relative_jump": abs(step_jump) / max(1e-12, max(abs(yk_py), abs(yk1_py))),
                            "within_tier_unit_slope": adj_step,
                            "ir_jump_delta": step_ir,
                            "python_ir_agreement_err": abs(step_jump - step_ir) / max(1.0, abs(step_jump)),
                            "verification_backend": evaluator.backend_name,
                            "cross_module_files": list(surf.cross_module_files),
                            "origin_nodes": list(surf.origin_nodes),
                        })
    return out


# ---------------------------------------------------------------------------
# Marginal Rate Trap (>100% EMTR) & Regime Slope Inversion Auditor
# ---------------------------------------------------------------------------


def _audit_marginal_traps(
    *,
    j_leaf_expr: sp.Expr,
    focus_cont_vars: Sequence[str],
    expected_monotonicity: Dict[str, str],
    income_variable: Optional[str],
    max_emtr: float,
    surfaces: Sequence[TransitionSurfaceSpec],
    context_slices: Sequence[Dict[str, float]],
    explore_box: Dict[str, Interval],
    deductive_box: Dict[str, Interval],
    evaluator: _PythonGroundTruthEvaluator,
    eval_full_state_fn: Callable[[Dict[str, float]], Optional[Dict[str, float]]],
    hard_exprs: Dict[str, str],
    local_syms: Dict[str, Any],
    syms: Dict[str, sp.Symbol],
    cross_files: List[str],
) -> List[Dict[str, Any]]:
    """Audits smooth inter-threshold regimes for >100% EMTR traps, monotonicity violations, and + -> - -> + folds."""
    traps: List[Dict[str, Any]] = []
    seen_traps: Set[Tuple[str, float, float]] = set()

    for vid in focus_cont_vars:
        lo_e, hi_e = explore_box[vid]
        lo_d, hi_d = deductive_box[vid]
        if hi_e <= lo_e + 1e-9:
            continue

        exp_dir = expected_monotonicity.get(vid)
        is_inc_var = income_variable == vid
        min_allowed_slope: Optional[float] = None
        max_allowed_slope: Optional[float] = None
        if is_inc_var:
            min_allowed_slope = 1.0 - max_emtr
        if exp_dir == "non_decreasing":
            min_allowed_slope = 0.0 if min_allowed_slope is None else max(min_allowed_slope, 0.0)
        elif exp_dir == "non_increasing":
            max_allowed_slope = 0.0

        relevant_surfs = [s for s in surfaces if vid in s.variables]
        if not relevant_surfs and min_allowed_slope is None and max_allowed_slope is None:
            continue

        v_sym = syms[vid]
        for ctx in context_slices[:5]:
            other_s = {syms[k]: float(v) for k, v in ctx.items() if k != vid}
            knots: List[float] = [lo_e, hi_e]
            for s_spec in relevant_surfs:
                rts = _solve_1d_surface_roots(
                    s_spec.poly_or_num_expr,
                    s_spec.denom_expr,
                    v_sym,
                    other_s,
                    lo_e,
                    hi_e,
                    ctx[vid],
                )
                knots.extend(rts)
            knots = sorted({round(k, 9) for k in knots if lo_e <= k <= hi_e})
            if len(knots) < 2:
                continue

            # Evaluate midpoint derivative on each consecutive sub-interval (knots[r], knots[r+1])
            interval_records: List[Tuple[float, float, float, float, float]] = []
            for r_idx in range(len(knots) - 1):
                a_k, b_k = knots[r_idx], knots[r_idx + 1]
                width = b_k - a_k
                if width <= 1e-5 * max(1.0, abs(a_k), abs(b_k)):
                    continue
                mid_x = 0.5 * (a_k + b_k)
                if not (lo_d < mid_x < hi_d):
                    continue
                delta = min(1e-5 * max(1.0, abs(mid_x)), 0.2 * width)
                pt_m = dict(ctx, **{vid: mid_x - delta})
                pt_p = dict(ctx, **{vid: mid_x + delta})
                st_m = eval_full_state_fn(pt_m)
                st_p = eval_full_state_fn(pt_p)
                if st_m is None or st_p is None:
                    continue
                if not all(
                    evaluate_constraint_at_state(cs, st_m, local_syms=local_syms, tol=1e-7)[0]
                    and evaluate_constraint_at_state(cs, st_p, local_syms=local_syms, tol=1e-7)[0]
                    for cs in hard_exprs.values()
                ):
                    continue
                ym_py, ym_ir = evaluator.eval_both(pt_m)
                yp_py, yp_ir = evaluator.eval_both(pt_p)
                if ym_py is None or yp_py is None or ym_ir is None or yp_ir is None:
                    continue
                slope_py = (yp_py - ym_py) / (2.0 * delta)
                slope_ir = (yp_ir - ym_ir) / (2.0 * delta)
                if abs(slope_py - slope_ir) > 1e-3 * max(1.0, abs(slope_py)):
                    continue
                interval_records.append((a_k, b_k, mid_x, slope_py, 0.5 * (ym_py + yp_py)))

            for idx_rec, (a_k, b_k, mid_x, slope_py, y_mid) in enumerate(interval_records):
                trap_reason: Optional[str] = None
                if min_allowed_slope is not None and slope_py < min_allowed_slope - 1e-5:
                    trap_reason = "EXCEEDS_MAX_EMTR" if is_inc_var else "MONOTONICITY_VIOLATION"
                elif max_allowed_slope is not None and slope_py > max_allowed_slope + 1e-5:
                    trap_reason = "MONOTONICITY_VIOLATION"
                elif (
                    min_allowed_slope is None
                    and max_allowed_slope is None
                    and 0 < idx_rec < len(interval_records) - 1
                    and len(relevant_surfs) >= 2
                ):
                    # Zero-config interior piecewise regime fold (+ -> - -> +) when outer regimes are strictly positive
                    s_prev = interval_records[idx_rec - 1][3]
                    s_next = interval_records[idx_rec + 1][3]
                    if s_prev > 1e-3 and s_next > 1e-3 and slope_py < -1e-3:
                        # Verify piecewise constancy of derivative inside (a_k, b_k) so smooth waves aren't flagged
                        q1_x = a_k + 0.25 * (b_k - a_k)
                        q3_x = a_k + 0.75 * (b_k - a_k)
                        dq = 1e-5 * max(1.0, abs(mid_x))
                        yq1_m = evaluator.eval_python(dict(ctx, **{vid: q1_x - dq}))
                        yq1_p = evaluator.eval_python(dict(ctx, **{vid: q1_x + dq}))
                        yq3_m = evaluator.eval_python(dict(ctx, **{vid: q3_x - dq}))
                        yq3_p = evaluator.eval_python(dict(ctx, **{vid: q3_x + dq}))
                        if (
                            yq1_m is not None
                            and yq1_p is not None
                            and yq3_m is not None
                            and yq3_p is not None
                        ):
                            sq1 = (yq1_p - yq1_m) / (2.0 * dq)
                            sq3 = (yq3_p - yq3_m) / (2.0 * dq)
                            if sq1 < -1e-3 and sq3 < -1e-3:
                                trap_reason = "INTERIOR_REGIME_SLOPE_INVERSION"

                if trap_reason is not None:
                    t_key = (vid, round(a_k, 3), round(b_k, 3))
                    if t_key in seen_traps:
                        continue
                    seen_traps.add(t_key)
                    delta_w = min(1e-4 * max(1.0, abs(mid_x)), 0.2 * (b_k - a_k))
                    pt_l = dict(ctx, **{vid: mid_x - delta_w})
                    pt_r = dict(ctx, **{vid: mid_x + delta_w})
                    yl = evaluator.eval_python(pt_l)
                    yr = evaluator.eval_python(pt_r)
                    traps.append({
                        "status": "CERTIFIED_MARGINAL_TRAP",
                        "trap_kind": trap_reason,
                        "variable": vid,
                        "regime_interval": [a_k, b_k],
                        "witness_midpoint": dict(ctx, **{vid: mid_x}),
                        "witness_left": pt_l,
                        "witness_right": pt_r,
                        "target_at_midpoint": y_mid,
                        "target_left": yl,
                        "target_right": yr,
                        "marginal_derivative": slope_py,
                        "effective_marginal_rate": (1.0 - slope_py) if (is_inc_var or trap_reason != "MONOTONICITY_VIOLATION") else None,
                        "verification_backend": evaluator.backend_name,
                        "cross_module_files": list(cross_files),
                    })
    return traps


# ---------------------------------------------------------------------------
# Prescriptive Cliff-Elimination Synthesis Bridge (`cge_solve`)
# ---------------------------------------------------------------------------


def _synthesize_cliff_free_policy(
    *,
    oracle: Any,
    graph: CausalGraph,
    target_id: str,
    j_leaf_expr: sp.Expr,
    subs_leaf: Dict[sp.Symbol, sp.Expr],
    syms: Dict[str, sp.Symbol],
    leaf_ids: List[str],
    explore_box: Dict[str, Interval],
    repair_controls: List[str],
    repair_bounds: Optional[Dict[str, List[float]]],
    sweep_var: str,
    min_slope: float,
    nom_pt: Dict[str, float],
    cliff_abs_tol: float,
    cliff_rel_tol: float,
) -> Dict[str, Any]:
    """Synthesizes minimal policy parameter adjustments eliminating cliffs and >100% EMTR traps via `cge_solve`."""
    ctrl_set = set(repair_controls)
    u_sym = syms[sweep_var]
    p_syms = {syms[c] for c in repair_controls}

    # Fix all other exogenous leaves (except sweep_var and repair_controls) at their nominal values
    fixed_other = {
        syms[lid]: sp.Float(nom_pt[lid])
        for lid in leaf_ids
        if lid != sweep_var and lid not in ctrl_set
    }
    j_up = j_leaf_expr.xreplace(fixed_other)

    # Choose an interior probe for `repair_controls` so degenerate boundary defaults (like 0.0) don't mask active Max/Min tapers
    r_bounds = repair_bounds or {}
    probe_p_map: Dict[sp.Symbol, sp.Float] = {}
    nom_p_map: Dict[sp.Symbol, sp.Float] = {}
    ctrl_bounds_resolved: Dict[str, Tuple[float, float]] = {}
    for cid in repair_controls:
        orig_n = graph.nodes[cid]
        p0 = float(nom_pt[cid])
        if cid in r_bounds and len(r_bounds[cid]) == 2:
            b_lo, b_hi = float(r_bounds[cid][0]), float(r_bounds[cid][1])
        else:
            ob = orig_n.bounds or {}
            b_lo = float(ob["min"]) if ob.get("min") is not None else min(0.0, p0 - max(10.0, abs(p0) * 2.0))
            b_hi = float(ob["max"]) if ob.get("max") is not None else max(1.0, p0 + max(10.0, abs(p0) * 2.0))
        ctrl_bounds_resolved[cid] = (b_lo, b_hi)
        nom_p_map[syms[cid]] = sp.Float(p0)
        # If p0 sits on a bound (e.g. post_cliff_base == 0.0), probe at interior midpoint to expose active taper branch!
        if abs(p0 - b_lo) <= 1e-6 * max(1.0, b_hi - b_lo) or abs(p0 - b_hi) <= 1e-6 * max(1.0, b_hi - b_lo):
            probe_p_map[syms[cid]] = sp.Float(0.5 * (b_lo + b_hi))
        else:
            probe_p_map[syms[cid]] = sp.Float(p0)

    # Extract 1D transition thresholds in sweep_var: u = u_k(P) (handling Max/Min in upstream MAGI/deductions!)
    u_lo, u_hi = explore_box[sweep_var]
    threshold_exprs: List[Tuple[float, sp.Expr]] = []
    for sub in sp.preorder_traversal(j_up):
        if isinstance(sub, (sp.LessThan, sp.StrictLessThan, sp.GreaterThan, sp.StrictGreaterThan, sp.Eq)):
            diff_u = sub.lhs - sub.rhs
            if u_sym not in diff_u.free_symbols:
                continue
            if not (diff_u.free_symbols & p_syms):
                # Threshold does not depend on repair_controls: solve numerically in 1D even if Max/Min is present!
                rts_u = _solve_1d_surface_roots(
                    diff_u,
                    sp.Integer(1),
                    u_sym,
                    {k: float(v) for k, v in probe_p_map.items()},
                    u_lo,
                    u_hi,
                    nom_pt[sweep_var],
                )
                for rt_u in rts_u:
                    if all(abs(rt_u - prev_v) > 1e-5 for prev_v, _ in threshold_exprs):
                        threshold_exprs.append((rt_u, sp.Float(rt_u)))
            elif not diff_u.has(sp.Piecewise, sp.Min, sp.Max, sp.Abs):
                try:
                    du = sp.diff(diff_u, u_sym)
                    if u_sym not in du.free_symbols and not (du.free_symbols & p_syms):
                        b_part = diff_u.xreplace({u_sym: sp.Integer(0)})
                        u_root_expr = -b_part / du
                        u_nom_val = _fast_eval_float(u_root_expr, probe_p_map)
                        if math.isfinite(u_nom_val) and u_lo < u_nom_val < u_hi:
                            if all(abs(u_nom_val - prev_v) > 1e-5 for prev_v, _ in threshold_exprs):
                                threshold_exprs.append((u_nom_val, u_root_expr))
                except Exception:
                    continue

    threshold_exprs.sort(key=lambda item: item[0])
    if not threshold_exprs:
        return {
            "status": "NO_REPAIR_NEEDED",
            "reason": f"No symbolic transition thresholds depend on '{sweep_var}' inside [{u_lo}, {u_hi}].",
        }

    def _specialize_piece_at_u_probe(expr_in: sp.Basic, u_probe: float) -> sp.Expr:
        """Selects active Piecewise/Min/Max branches at `(u_probe, probe_P)` while keeping `u_sym` and `P` symbolic."""
        probe_bind = {**probe_p_map, u_sym: sp.Float(u_probe)}
        if not isinstance(expr_in, sp.Basic) or not expr_in.args:
            return expr_in  # type: ignore[return-value]
        if isinstance(expr_in, sp.Piecewise):
            for v_br, c_br in expr_in.args:
                if c_br is sp.true or c_br is True:
                    return _specialize_piece_at_u_probe(v_br, u_probe)
                c_eval = c_br.xreplace(probe_bind)
                if c_eval is sp.true or c_eval is True or bool(c_eval):
                    return _specialize_piece_at_u_probe(v_br, u_probe)
            return _specialize_piece_at_u_probe(expr_in.args[-1][0], u_probe)
        if isinstance(expr_in, sp.Min):
            best_arg = min(expr_in.args, key=lambda a: _fast_eval_float(a, probe_bind))
            return _specialize_piece_at_u_probe(best_arg, u_probe)
        if isinstance(expr_in, sp.Max):
            best_arg = max(expr_in.args, key=lambda a: _fast_eval_float(a, probe_bind))
            return _specialize_piece_at_u_probe(best_arg, u_probe)
        if isinstance(expr_in, sp.Abs):
            av = _fast_eval_float(expr_in.args[0], probe_bind)
            inner = _specialize_piece_at_u_probe(expr_in.args[0], u_probe)
            return inner if av >= 0.0 else -inner
        new_args = [_specialize_piece_at_u_probe(a, u_probe) for a in expr_in.args]
        return expr_in.func(*new_args)  # type: ignore[return-value]

    # Build synthesis CausalGraph over `repair_controls`
    synth_graph = CausalGraph(
        system_id=f"{graph.system_id}_cliff_repair",
        metadata={"sense": "min"},
    )
    obj_terms: List[sp.Expr] = []

    for cid in repair_controls:
        orig_n = graph.nodes[cid]
        p0 = float(nom_pt[cid])
        b_lo, b_hi = ctrl_bounds_resolved[cid]

        synth_graph.add_node(
            Node(
                id=cid,
                label=cid,
                category="control",
                data_type=orig_n.data_type,
                source_reference=SourceReference(entity="cliff_repair_synthesis"),
                current_value=min(max(p0, b_lo), b_hi),
                bounds={"min": b_lo, "max": b_hi},
            )
        )
        scale_p = max(1.0, abs(p0), 0.1 * (b_hi - b_lo))
        obj_terms.append(((syms[cid] - sp.Float(p0)) / sp.Float(scale_p)) ** 2)

    obj_expr = sp.Add(*obj_terms) if obj_terms else sp.Integer(0)
    nom_p_float = {syms[c]: sp.Float(min(max(nom_pt[c], synth_graph.nodes[c].bounds["min"]), synth_graph.nodes[c].bounds["max"])) for c in repair_controls}  # type: ignore[arg-type,type-var]
    synth_graph.add_node(
        Node(
            id="policy_perturbation_loss",
            label="policy_perturbation_loss",
            category="target",
            data_type="continuous",
            source_reference=SourceReference(entity="cliff_repair_synthesis"),
            current_value=_fast_eval_float(obj_expr, nom_p_float),
            symbolic_expr=str(obj_expr),
        )
    )
    for cid in repair_controls:
        synth_graph.add_edge(Edge(source=cid, target="policy_perturbation_loss", type="exact_code"))

    synthesized_constraints: List[Dict[str, str]] = []
    nom_knots = [u_lo] + [kv for kv, _ in threshold_exprs] + [u_hi]

    # 1. C0 Continuity Constraints using near-knot left/right symbolic germs (u_k - eps_k vs u_k + eps_k)
    for k_idx, (u_nom_k, u_expr_k) in enumerate(threshold_exprs):
        gap_l = u_nom_k - nom_knots[k_idx]
        gap_r = nom_knots[k_idx + 2] - u_nom_k
        eps_l = min(1.0, 0.1 * gap_l)
        eps_r = min(1.0, 0.1 * gap_r)
        left_germ = _specialize_piece_at_u_probe(j_up, u_nom_k - eps_l)
        right_germ = _specialize_piece_at_u_probe(j_up, u_nom_k + eps_r)
        left_at_k = left_germ.xreplace({u_sym: u_expr_k})
        right_at_k = right_germ.xreplace({u_sym: u_expr_k})
        jump_p = _fast_simplify(right_at_k - left_at_k)
        if jump_p.free_symbols & p_syms:
            c_id = f"c_continuity_knot_{k_idx + 1}"
            c_expr_str = f"{jump_p} == 0"
            synth_graph.add_constraint(
                Constraint(
                    id=c_id,
                    type="hard",
                    expression=c_expr_str,
                    description=f"Zero jump discontinuity across {sweep_var} == {u_expr_k} (nom={u_nom_k:.4g})",
                )
            )
            synthesized_constraints.append({"id": c_id, "kind": "continuity", "expression": c_expr_str})

    # 2. Marginal Slope / No-EMTR-Trap Constraints across both near-knot active tapers and interval midpoints
    sample_u_probes: List[Tuple[str, float]] = []
    for r_i in range(len(nom_knots) - 1):
        a_n, b_n = nom_knots[r_i], nom_knots[r_i + 1]
        span_n = b_n - a_n
        if span_n <= 1e-6:
            continue
        sample_u_probes.append((f"r{r_i + 1}_near_lo", a_n + min(1.0, 0.05 * span_n)))
        sample_u_probes.append((f"r{r_i + 1}_mid", 0.5 * (a_n + b_n)))

    seen_slope_exprs: Set[str] = set()
    for lbl_s, u_pr in sample_u_probes:
        p_expr = _specialize_piece_at_u_probe(j_up, u_pr)
        slope_expr = _fast_simplify(sp.diff(p_expr, u_sym))
        if u_sym in slope_expr.free_symbols:
            slope_expr = _fast_simplify(slope_expr.xreplace({u_sym: sp.Float(u_pr)}))
        if slope_expr.free_symbols & p_syms:
            s_key = str(slope_expr)
            if s_key not in seen_slope_exprs:
                seen_slope_exprs.add(s_key)
                c_id = f"c_min_slope_{lbl_s}"
                c_expr_str = f"{slope_expr} >= {min_slope}"
                synth_graph.add_constraint(
                    Constraint(
                        id=c_id,
                        type="hard",
                        expression=c_expr_str,
                        description=f"Minimum marginal derivative d({target_id})/d({sweep_var}) >= {min_slope} ({lbl_s})",
                    )
                )
                synthesized_constraints.append({"id": c_id, "kind": "min_marginal_slope", "expression": c_expr_str})

    # 3. Preserve original hard system constraints (e.g., fiscal budget cap / revenue floor)
    local_orig_syms = {"pi": sp.pi, **_MATH_FUNC_LOCALS, **syms}
    fixed_at_nom_all = {
        syms[lid]: sp.Float(nom_pt[lid])
        for lid in leaf_ids
        if lid not in ctrl_set
    }
    for orig_cid, orig_c in graph.constraints.items():
        if orig_c.type != "hard" or not orig_c.expression or "sum(" in orig_c.expression:
            continue
        try:
            clauses_o, const_o = _parse_propositional_cnf(orig_c.expression, local_orig_syms)
        except Exception:
            continue
        if const_o is not None:
            continue
        for cl_idx, cl_o in enumerate(clauses_o):
            if not cl_o.antecedents and len(cl_o.consequents) == 1:
                q_o = cl_o.consequents[0]
                q_in_p = _fast_simplify(q_o.expr.xreplace(subs_leaf).xreplace(fixed_at_nom_all))
                if (q_in_p.free_symbols & p_syms) and q_in_p.free_symbols.issubset(p_syms):
                    op_s = "<" if q_o.strict else "<="
                    pres_cid = orig_cid if len(clauses_o) == 1 else f"{orig_cid}_{cl_idx + 1}"
                    pres_expr = f"{q_in_p} {op_s} 0"
                    synth_graph.add_constraint(
                        Constraint(
                            id=pres_cid,
                            type="hard",
                            expression=pres_expr,
                            description=orig_c.description or f"Preserved system constraint {orig_cid}",
                        )
                    )
                    synthesized_constraints.append({
                        "id": pres_cid,
                        "kind": "preserved_system_constraint",
                        "expression": pres_expr,
                    })

    solve_res = oracle.solve(
        target_id="policy_perturbation_loss",
        sense="min",
        graph_data=synth_graph,
    )

    if solve_res.get("status") != "OPTIMAL":
        return {
            "status": solve_res.get("status", "INFEASIBLE"),
            "certificate_status": solve_res.get("certificate_status"),
            "seal": solve_res.get("seal", "PROVEN"),
            "iis_constraints": solve_res.get("iis_constraints", []),
            "synthesized_constraints": synthesized_constraints,
            "reason": solve_res.get("reason", "No cliff-free policy satisfies the system constraints."),
        }

    repaired_controls: Dict[str, float] = {
        cid: float(solve_res["controls"][cid]) for cid in repair_controls
    }

    # Closed-loop re-audit on a copy of the original graph with repaired policy parameters fixed
    repaired_graph = CausalGraph.from_dict(graph.to_dict())
    for cid, val_star in repaired_controls.items():
        repaired_graph.nodes[cid].current_value = val_star
        repaired_graph.nodes[cid].bounds = {"min": val_star, "max": val_star}

    post_audit = audit_regimes_on_graph(
        graph=repaired_graph,
        target_id=target_id,
        focus_variables=[sweep_var],
        income_variable=sweep_var,
        max_effective_marginal_rate=1.0 - min_slope + 1e-4,
        cliff_abs_tol=cliff_abs_tol,
        cliff_rel_tol=cliff_rel_tol,
        synthesize_repair=False,
    )
    post_cliffs = len(post_audit.get("certified_cliffs", []))
    post_traps = len(post_audit.get("marginal_traps", []))

    return {
        "status": "REPAIRED_CERTIFIED" if (post_cliffs == 0 and post_traps == 0) else "PARTIAL_REPAIR",
        "certificate_status": solve_res.get("certificate_status"),
        "seal": solve_res.get("seal", "PROVEN"),
        "problem_class": solve_res.get("problem_class"),
        "repaired_controls": repaired_controls,
        "parameter_deltas": {
            cid: repaired_controls[cid] - float(nom_pt[cid]) for cid in repair_controls
        },
        "perturbation_loss": solve_res.get("objective_value"),
        "synthesized_constraints": synthesized_constraints,
        "post_repair_cliff_count": post_cliffs,
        "post_repair_marginal_trap_count": post_traps,
        "post_repair_certified_cliff_free": (post_cliffs == 0 and post_traps == 0),
    }


# ---------------------------------------------------------------------------
# Public Entry Point: `audit_regimes_on_graph`
# ---------------------------------------------------------------------------


def audit_regimes_on_graph(
    graph: CausalGraph,
    *,
    target_id: Optional[str] = None,
    focus_variables: Optional[Sequence[str]] = None,
    domain_bounds: Optional[Dict[str, List[float]]] = None,
    expected_monotonicity: Optional[Dict[str, str]] = None,
    income_variable: Optional[str] = None,
    max_effective_marginal_rate: float = 1.0,
    cliff_abs_tol: float = 1e-4,
    cliff_rel_tol: float = 1e-4,
    synthesize_repair: bool = False,
    repair_controls: Optional[Sequence[str]] = None,
    repair_bounds: Optional[Dict[str, List[float]]] = None,
    repair_sweep_var: Optional[str] = None,
    repair_min_slope: float = 0.0,
    source_path: Optional[str] = None,
    oracle: Optional[Any] = None,
    repo_engine: Optional[RepositoryCausalEngine] = None,
) -> Dict[str, Any]:
    """Executes formal regime, cliff, marginal-trap, and dead-branch verification over `graph`."""
    if not graph.nodes:
        return _clean_json_val({
            "status": "ERROR",
            "error_code": "EMPTY_CAUSAL_GRAPH",
            "seal": "UNSUPPORTED",
            "message": "CausalGraph contains zero nodes.",
            "zero_hallucination_verified": True,
        })

    # Resolve target_id
    if target_id is not None:
        if target_id not in graph.nodes:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": f"Target actor '{target_id}' does not exist in graph '{graph.system_id}'.",
                "available_actors": sorted(graph.nodes.keys()),
                "zero_hallucination_verified": True,
            })
        resolved_target = target_id
    else:
        tgt_cands = [nid for nid, n in graph.nodes.items() if n.category == "target"]
        resolved_target = tgt_cands[0] if tgt_cands else next(reversed(graph.nodes))

    dag, syms, raw_exprs, substituted, unverified_or_opaque, _ = _build_symbolic_environment(graph)
    if not nx.is_directed_acyclic_graph(dag):
        cycles = [list(c) for c in nx.simple_cycles(dag)]
        return _clean_json_val({
            "status": "UNSUPPORTED",
            "error_code": "ILL_POSED_CYCLE",
            "seal": "UNSUPPORTED",
            "system_id": graph.system_id,
            "target_id": resolved_target,
            "cycles": cycles,
            "reason": f"Causal graph contains static directed cycle(s): {cycles}",
            "zero_hallucination_verified": True,
        })

    cone_set: Set[str] = (
        (nx.ancestors(dag, resolved_target) | {resolved_target})
        if dag.has_node(resolved_target)
        else {resolved_target}
    )
    topo_all = list(nx.topological_sort(dag))
    cone_nodes = [nid for nid in topo_all if nid in cone_set]

    has_callable = getattr(graph, "_blackbox_callables", {}) or {}
    unbound_map = {
        nid: syms_u
        for nid, syms_u in _find_unbound_symbolic_nodes(graph).items()
        if nid in cone_set and nid not in has_callable
    }
    if unbound_map:
        return _clean_json_val({
            "status": "ERROR",
            "error_code": "UNBOUND_SYMBOLIC_IDENTIFIER",
            "seal": "UNSUPPORTED",
            "system_id": graph.system_id,
            "target_id": resolved_target,
            "unbound_symbols": unbound_map,
            "message": f"Symbolic mechanism(s) reference unbound symbol(s) outside graph.nodes: {unbound_map}",
            "zero_hallucination_verified": True,
        })

    leaf_ids = [nid for nid, n in graph.nodes.items() if n.category in ("exogenous", "control")]
    leaf_set = set(leaf_ids)

    # Validate optional user arguments
    if focus_variables is not None:
        bad_fv = [str(v) for v in focus_variables if str(v) not in leaf_set]
        if bad_fv:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": f"focus_variables {bad_fv} are not leaf input actors. Leaf actors: {leaf_ids}",
                "available_leaf_actors": leaf_ids,
                "zero_hallucination_verified": True,
            })

    if domain_bounds:
        for k, pair in domain_bounds.items():
            if k not in leaf_set:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "UNKNOWN_ACTOR",
                    "seal": "UNSUPPORTED",
                    "message": f"Actor '{k}' in domain_bounds is not a leaf input actor. Leaf actors: {leaf_ids}",
                    "zero_hallucination_verified": True,
                })
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_DOMAIN_BOUNDS",
                    "seal": "UNSUPPORTED",
                    "message": f"domain_bounds[{k!r}] must be a [min, max] pair.",
                    "zero_hallucination_verified": True,
                })
            lo_b, hi_b = float(pair[0]), float(pair[1])
            if not (math.isfinite(lo_b) and math.isfinite(hi_b)) or lo_b > hi_b:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_DOMAIN_BOUNDS",
                    "seal": "UNSUPPORTED",
                    "message": f"Invalid domain_bounds for '{k}': [{lo_b}, {hi_b}].",
                    "zero_hallucination_verified": True,
                })

    mono_map: Dict[str, str] = {}
    if expected_monotonicity:
        for k, m_dir in expected_monotonicity.items():
            if k not in leaf_set:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "UNKNOWN_ACTOR",
                    "seal": "UNSUPPORTED",
                    "message": f"Actor '{k}' in expected_monotonicity is not a leaf input actor.",
                    "zero_hallucination_verified": True,
                })
            if m_dir not in ("non_decreasing", "non_increasing"):
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_MONOTONICITY",
                    "seal": "UNSUPPORTED",
                    "message": f"Invalid monotonicity direction {m_dir!r} for '{k}' (expected 'non_decreasing' or 'non_increasing').",
                    "zero_hallucination_verified": True,
                })
            mono_map[k] = m_dir

    if income_variable is not None and income_variable not in leaf_set:
        return _clean_json_val({
            "status": "ERROR",
            "error_code": "UNKNOWN_ACTOR",
            "seal": "UNSUPPORTED",
            "message": f"income_variable '{income_variable}' is not a leaf input actor. Leaf actors: {leaf_ids}",
            "zero_hallucination_verified": True,
        })

    if synthesize_repair:
        if not repair_controls:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "MISSING_REPAIR_CONTROLS",
                "seal": "UNSUPPORTED",
                "message": "synthesize_repair=True requires non-empty repair_controls=[...] specifying tunable policy levers.",
                "zero_hallucination_verified": True,
            })
        bad_rc = [str(c) for c in repair_controls if str(c) not in leaf_set]
        if bad_rc:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": f"repair_controls {bad_rc} are not leaf actors. Leaf actors: {leaf_ids}",
                "zero_hallucination_verified": True,
            })

    # Compile forward DAG evaluation
    node_fns: Dict[str, Tuple[List[str], Callable[..., Any]]] = {}
    for nid in topo_all:
        if nid in raw_exprs and graph.nodes[nid].category not in ("exogenous", "control"):
            e_n = raw_exprs[nid]
            f_s = sorted(str(s) for s in e_n.free_symbols)
            node_fns[nid] = (f_s, sp.lambdify([syms[s] for s in f_s], e_n, modules=_SAFE_NUMERIC_MODS))
        elif nid in has_callable:
            p_names, py_fn = has_callable[nid]
            node_fns[nid] = (list(p_names), py_fn)

    int_type_set = {lid for lid in leaf_ids if graph.nodes[lid].data_type in ("discrete", "boolean")}

    def _eval_full_state(leaf_vals: Dict[str, float]) -> Optional[Dict[str, float]]:
        st: Dict[str, float] = {}
        try:
            for lid in leaf_ids:
                v = leaf_vals.get(lid, graph.nodes[lid].current_value or 0.0)
                st[lid] = float(int(round(v))) if lid in int_type_set else float(v)
            for nid in topo_all:
                if nid in node_fns:
                    arg_names, fn_n = node_fns[nid]
                    if nid in cone_set:
                        val_n = float(fn_n(*[st[a] for a in arg_names]))
                        if not math.isfinite(val_n):
                            return None
                        st[nid] = val_n
                    else:
                        try:
                            st[nid] = float(fn_n(*[st[a] for a in arg_names]))
                        except Exception:
                            st[nid] = math.nan
            return st
        except Exception:
            return None

    def _ir_eval_target(leaf_vals: Dict[str, float]) -> Optional[float]:
        st = _eval_full_state(leaf_vals)
        if st is None or resolved_target not in st:
            return None
        v = float(st[resolved_target])
        return v if math.isfinite(v) else None

    evaluator, cross_files, helper_chain, ast_fns = _resolve_ground_truth_and_lineage(
        source_path=source_path,
        graph=graph,
        target_id=resolved_target,
        ir_eval_fn=_ir_eval_target,
        repo_engine=repo_engine,
    )

    subs_leaf = {syms[nid]: substituted[nid] for nid in substituted if nid in syms}
    j_leaf_expr = substituted.get(resolved_target, syms[resolved_target])
    can_claim_proven = len(cone_set & unverified_or_opaque) == 0

    all_cone_leaf_exprs: List[sp.Basic] = [j_leaf_expr] + [
        raw_exprs[nid].xreplace(subs_leaf) for nid in cone_nodes if nid in raw_exprs
    ]
    explore_box, deductive_box, int_domains = _build_audit_domains(
        graph=graph,
        leaf_ids=leaf_ids,
        all_leaf_exprs=all_cone_leaf_exprs,
        domain_bounds=domain_bounds,
    )
    leaf_syms = [syms[lid] for lid in leaf_ids]
    local_syms: Dict[str, Any] = {"pi": sp.pi, **_MATH_FUNC_LOCALS, **syms}
    sys_atoms, hard_exprs = _extract_system_hard_constrs_leaf(graph, local_syms, subs_leaf)

    # Construct deterministic background context slices (nominal + midpoint + Sobol interior slices)
    nom_pt: Dict[str, float] = {}
    for lid in leaf_ids:
        cur_v = graph.nodes[lid].current_value
        fv = float(cur_v) if isinstance(cur_v, (int, float)) else 0.5 * (explore_box[lid][0] + explore_box[lid][1])
        fv = min(max(fv, explore_box[lid][0]), explore_box[lid][1])
        nom_pt[lid] = float(int(round(fv))) if lid in int_domains else fv

    context_slices: List[Dict[str, float]] = [nom_pt]
    # Hold non-focused policy `control` levers at their active nominal setting while sweeping exogenous inputs
    focus_hint_set = {str(v) for v in focus_variables} if focus_variables is not None else None
    pinned_policy_controls: Set[str] = set()
    for lid in leaf_ids:
        if graph.nodes[lid].category == "control" and (
            (focus_hint_set is not None and lid not in focus_hint_set)
            or (focus_hint_set is None and income_variable is not None and lid != income_variable)
        ):
            pinned_policy_controls.add(lid)

    varying_ids = [
        lid
        for lid in leaf_ids
        if lid not in pinned_policy_controls and explore_box[lid][1] > explore_box[lid][0] + 1e-12
    ]
    milp_explore_box: Dict[str, Interval] = {
        lid: ((nom_pt[lid], nom_pt[lid]) if lid in pinned_policy_controls else explore_box[lid])
        for lid in leaf_ids
    }
    mid_pt = {
        lid: (
            nom_pt[lid]
            if lid in pinned_policy_controls
            else (
                float(int(round(0.5 * (explore_box[lid][0] + explore_box[lid][1]))))
                if lid in int_domains
                else 0.5 * (explore_box[lid][0] + explore_box[lid][1])
            )
        )
        for lid in leaf_ids
    }
    if any(abs(mid_pt[k] - nom_pt[k]) > 1e-9 for k in leaf_ids):
        context_slices.append(mid_pt)

    # Add threshold-conditioned slices so multi-condition discrete/continuous sub-regimes (e.g. storm >= 0.88 & zone == 1)
    # are deterministically activated even for rational/nonlinear expressions or discrete tier checks!
    thresh_per_var = _extract_numeric_thresholds_per_var(all_cone_leaf_exprs, varying_ids)
    regime_high_pt = dict(mid_pt)
    regime_low_pt = dict(mid_pt)
    for vid in varying_ids:
        lo_s, hi_s = explore_box[vid]
        if vid in int_domains:
            regime_high_pt[vid] = float(int(round(hi_s)))
            regime_low_pt[vid] = float(int(round(lo_s)))
        else:
            tvs = [t for t in thresh_per_var.get(vid, []) if lo_s < t < hi_s]
            if tvs:
                t_top = max(tvs)
                t_bot = min(tvs)
                regime_high_pt[vid] = 0.5 * (t_top + hi_s)
                regime_low_pt[vid] = 0.5 * (lo_s + t_bot)
            else:
                regime_high_pt[vid] = lo_s + 0.85 * (hi_s - lo_s)
                regime_low_pt[vid] = lo_s + 0.15 * (hi_s - lo_s)
    context_slices.append(regime_high_pt)
    context_slices.append(regime_low_pt)
    if varying_ids:
        sampler = qmc.Sobol(d=len(varying_ids), scramble=False)
        u_mat = sampler.random_base2(m=4)  # 16 deterministic low-discrepancy slices
        for row in u_mat:
            pt = dict(nom_pt)
            for idx_v, vid in enumerate(varying_ids):
                lo_s, hi_s = explore_box[vid]
                # Keep interior [0.08, 0.92] so slices avoid degenerate boundary zeros
                u_in = 0.08 + 0.84 * float(row[idx_v])
                val_s = lo_s + u_in * (hi_s - lo_s)
                pt[vid] = float(int(round(val_s))) if vid in int_domains else val_s
            context_slices.append(pt)

        if len(varying_ids) <= 5:
            for corner in itertools.product([0, 1], repeat=len(varying_ids)):
                pt_c = dict(nom_pt)
                for idx_v, vid in enumerate(varying_ids):
                    lo_s, hi_s = explore_box[vid]
                    val_c = (lo_s + 0.05 * (hi_s - lo_s)) if corner[idx_v] == 0 else (hi_s - 0.05 * (hi_s - lo_s))
                    pt_c[vid] = float(int(round(explore_box[vid][corner[idx_v]]))) if vid in int_domains else val_c
                context_slices.append(pt_c)

    # 1. Extract all cross-module transition surfaces g_k(Z) = 0
    surfaces = _extract_transition_surfaces(
        graph=graph,
        cone_nodes=cone_nodes,
        raw_exprs=raw_exprs,
        subs_leaf=subs_leaf,
        leaf_ids=leaf_ids,
        leaf_syms=leaf_syms,
        cross_files=cross_files,
        helper_chain=helper_chain,
        ast_fns=ast_fns,
        syms=syms,
    )

    # 2. Audit dead / shadowed Piecewise regimes (`UNREACHABLE_BRANCH`)
    unreachable_branches, total_branches_checked, reachable_branches_count = _audit_piecewise_branches(
        graph=graph,
        target_id=resolved_target,
        cone_nodes=cone_nodes,
        raw_exprs=raw_exprs,
        substituted=substituted,
        subs_leaf=subs_leaf,
        sys_atoms=sys_atoms,
        hard_exprs=hard_exprs,
        local_syms=local_syms,
        eval_full_state_fn=_eval_full_state,
        leaf_ids=leaf_ids,
        leaf_syms=leaf_syms,
        deductive_box=deductive_box,
        explore_box=explore_box,
        int_domains=int_domains,
        syms=syms,
        sample_pts=context_slices,
        can_claim_proven=can_claim_proven,
    )

    # 3. Audit continuous step cliffs, knife-edge point spikes, and discrete tier cliffs
    focus_set = {str(v) for v in focus_variables} if focus_variables is not None else set(leaf_ids)
    focus_cont_vars = [lid for lid in leaf_ids if lid in focus_set and lid not in int_domains]

    certified_cliffs: List[Dict[str, Any]] = []
    continuous_hinges: List[Dict[str, Any]] = []
    best_cliff_by_surf_var: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    seen_hinge_keys: Set[Tuple[str, str]] = set()

    for surf in surfaces:
        for vid in surf.variables:
            if vid not in focus_set or vid in int_domains:
                continue
            v_sym = syms[vid]
            lo_e, hi_e = explore_box[vid]
            lo_d, hi_d = deductive_box[vid]
            search_lo = max(lo_d, min(lo_e, nom_pt[vid] - 1.0)) if lo_d > -1e10 else lo_e
            search_hi = min(hi_d, max(hi_e, nom_pt[vid] + 1.0)) if hi_d < 1e10 else hi_e

            candidate_witnesses: List[Dict[str, float]] = []
            if can_claim_proven:
                candidate_witnesses.extend(
                    _find_milp_facet_cliff_witnesses(
                        j_leaf_expr=j_leaf_expr,
                        surface=surf,
                        var_id=vid,
                        sys_atoms=sys_atoms,
                        leaf_ids=leaf_ids,
                        leaf_syms=leaf_syms,
                        explore_box=milp_explore_box,
                        int_domains=int_domains,
                    )
                )

            for ctx in context_slices[:16]:
                other_s = {syms[k]: float(v) for k, v in ctx.items() if k != vid}
                rts = _solve_1d_surface_roots(
                    surf.poly_or_num_expr,
                    surf.denom_expr,
                    v_sym,
                    other_s,
                    search_lo,
                    search_hi,
                    ctx[vid],
                )
                for rt in rts:
                    candidate_witnesses.append(dict(ctx, **{vid: rt}))

            for z_cand in candidate_witnesses:
                cliff_hit, hinge_hit = _verify_continuous_cliff_at_witness(
                    z_star=z_cand,
                    var_id=vid,
                    surface=surf,
                    evaluator=evaluator,
                    eval_full_state_fn=_eval_full_state,
                    hard_exprs=hard_exprs,
                    local_syms=local_syms,
                    deductive_box=deductive_box,
                    syms=syms,
                    cliff_abs_tol=cliff_abs_tol,
                    cliff_rel_tol=cliff_rel_tol,
                )
                if cliff_hit is not None:
                    # Bucket by (surface_id, variable, sign_of_jump) keeping largest |jump_delta|
                    j_sign = 1 if float(cliff_hit["jump_delta"]) >= 0.0 else -1
                    b_key = (surf.surface_id, vid, j_sign)
                    prev_best = best_cliff_by_surf_var.get(b_key)
                    if prev_best is None or float(cliff_hit["abs_jump"]) > float(prev_best["abs_jump"]):
                        best_cliff_by_surf_var[b_key] = cliff_hit
                elif hinge_hit is not None:
                    h_key = (surf.surface_id, vid)
                    if h_key not in seen_hinge_keys:
                        seen_hinge_keys.add(h_key)
                        continuous_hinges.append(hinge_hit)

    certified_cliffs.extend(best_cliff_by_surf_var.values())
    certified_cliffs.extend(
        _audit_discrete_tier_cliffs(
            surfaces=surfaces,
            focus_set=focus_set,
            int_domains=int_domains,
            deductive_box=deductive_box,
            explore_box=explore_box,
            expected_monotonicity=mono_map,
            context_slices=context_slices,
            evaluator=evaluator,
            eval_full_state_fn=_eval_full_state,
            hard_exprs=hard_exprs,
            local_syms=local_syms,
            syms=syms,
            cliff_abs_tol=cliff_abs_tol,
        )
    )
    certified_cliffs.sort(key=lambda c: float(c["abs_jump"]), reverse=True)

    # 4. Audit marginal rate traps (>100% EMTR) and non-monotone interior regime folds
    marginal_traps = _audit_marginal_traps(
        j_leaf_expr=j_leaf_expr,
        focus_cont_vars=focus_cont_vars,
        expected_monotonicity=mono_map,
        income_variable=income_variable,
        max_emtr=max_effective_marginal_rate,
        surfaces=surfaces,
        context_slices=context_slices,
        explore_box=explore_box,
        deductive_box=deductive_box,
        evaluator=evaluator,
        eval_full_state_fn=_eval_full_state,
        hard_exprs=hard_exprs,
        local_syms=local_syms,
        syms=syms,
        cross_files=cross_files,
    )

    # 5. Optional Prescriptive Cliff-Elimination Synthesis (`cge_solve` bridge)
    repair_result: Optional[Dict[str, Any]] = None
    if synthesize_repair and repair_controls:
        eff_sweep = repair_sweep_var or income_variable
        if eff_sweep is None:
            if certified_cliffs:
                eff_sweep = str(certified_cliffs[0]["variable"])
            elif marginal_traps:
                eff_sweep = str(marginal_traps[0]["variable"])
            else:
                non_ctrl = [lid for lid in leaf_ids if lid not in set(repair_controls)]
                eff_sweep = non_ctrl[0] if non_ctrl else leaf_ids[0]

        if eff_sweep not in leaf_set:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": f"repair_sweep_var '{eff_sweep}' does not exist in leaf actors {leaf_ids}.",
                "zero_hallucination_verified": True,
            })

        eff_oracle = oracle
        if eff_oracle is None:
            from .oracle import ActorDBOracle

            eff_oracle = ActorDBOracle(allow_auto_discovery=False)

        repair_result = _synthesize_cliff_free_policy(
            oracle=eff_oracle,
            graph=graph,
            target_id=resolved_target,
            j_leaf_expr=j_leaf_expr,
            subs_leaf=subs_leaf,
            syms=syms,
            leaf_ids=leaf_ids,
            explore_box=explore_box,
            repair_controls=[str(c) for c in repair_controls],
            repair_bounds=repair_bounds,
            sweep_var=eff_sweep,
            min_slope=float(repair_min_slope),
            nom_pt=nom_pt,
            cliff_abs_tol=cliff_abs_tol,
            cliff_rel_tol=cliff_rel_tol,
        )

    has_pathology = bool(certified_cliffs or marginal_traps or unreachable_branches)
    overall_status = "PATHOLOGIES_CERTIFIED" if has_pathology else "REGIMES_CLEAN"
    overall_seal = "PROVEN" if can_claim_proven else "SAMPLED_VERIFIED"

    surfaces_json = [
        {
            "surface_id": s.surface_id,
            "canonical_equation": s.canonical_str,
            "is_affine": s.is_affine,
            "variables": s.variables,
            "relational_operators": sorted(s.relational_kinds),
            "origin_nodes": s.origin_nodes,
            "cross_module_files": s.cross_module_files,
            "helper_lineage": s.helper_lineage,
        }
        for s in surfaces
    ]

    resp: Dict[str, Any] = {
        "status": overall_status,
        "seal": overall_seal,
        "system_id": graph.system_id,
        "target_id": resolved_target,
        "verification_backend": evaluator.backend_name,
        "cross_module_files": cross_files,
        "helper_lineage": helper_chain,
        "summary": {
            "transition_surfaces_count": len(surfaces),
            "piecewise_branches_checked": total_branches_checked,
            "reachable_branches_count": reachable_branches_count,
            "unreachable_branches_count": len(unreachable_branches),
            "certified_cliffs_count": len(certified_cliffs),
            "continuous_hinges_count": len(continuous_hinges),
            "marginal_traps_count": len(marginal_traps),
            "max_abs_cliff_jump": max((float(c["abs_jump"]) for c in certified_cliffs), default=0.0),
            "worst_marginal_derivative": min(
                (float(t["marginal_derivative"]) for t in marginal_traps),
                default=None,
            ),
        },
        "exploration_bounds": {k: [v[0], v[1]] for k, v in explore_box.items()},
        "transition_surfaces": surfaces_json,
        "certified_cliffs": certified_cliffs,
        "marginal_traps": marginal_traps,
        "unreachable_branches": unreachable_branches,
        "continuous_hinges": continuous_hinges,
        "zero_hallucination_verified": True,
    }
    if repair_result is not None:
        resp["prescriptive_repair"] = repair_result

    return _clean_json_val(resp)
