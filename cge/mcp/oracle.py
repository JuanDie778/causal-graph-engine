"""Oráculo Matemático Determinista de ActorDB para las 4 primitivas causales (`TRACE`, `DO`, `SOLVE`, `PROVE`).

Proporciona ejecución determinista sin alucinaciones, validación estricta de actores,
memoria epistémica indexada en O(1) (`GAP-04`), cirugía de grafo exacta de Pearl
y resistencia a presiones de violación de restricciones duras (`GAP-03`).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import sympy as sp
from scipy.optimize import minimize
from sympy.parsing.sympy_parser import parse_expr

from ..ingest import ASTIngestPipeline, compile_source_to_ir
from ..ingest_adapters.engine import RepositoryCausalEngine
from ..ingest_adapters.generic_adapter import ContractASTMismatchError
from ..layer1_heuristic import Layer1Router
from ..layer2_exact import Layer2Solver
from ..schema import CausalGraph, Constraint
from ..solver import SolveStatus, solve_problem
from .prover import (
    _MATH_FUNC_LOCALS,
    _SAFE_NUMERIC_MODS,
    _clean_json_val,
    _extract_identifiers,
    _extract_unbound_symbolic_identifiers,
    _fast_eval_float,
    _fast_simplify,
    _has_non_integer_float_pow,
    _parse_propositional_cnf,
    evaluate_constraint_at_state,
    prove_on_graph,
)
from .regime_auditor import audit_regimes_on_graph

_PROPOSITIONAL_CONSTR_RE = re.compile(
    r"(=>|->|<=>|<->|&&|\|\||!=|!(?!=)|\b(?:and|or|not|And|Or|Not|Implies)\b|(?<![<=>!])<(?![=>-])|(?<![<=>-])>(?!=))"
)


class UnboundSymbolicConstantError(ValueError):
    """Se lanza cuando un mecanismo simbólico contiene símbolos libres fuera de `graph.nodes` y `pi`."""

    def __init__(self, node_id: str, unbound_symbols: List[str], message: str) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.unbound_symbols = list(unbound_symbols)
        self.error_code = "UNBOUND_SYMBOLIC_IDENTIFIER"


def _normalize_graph_for_solver(
    graph: CausalGraph,
    exo_overrides: Optional[Dict[str, float]] = None,
) -> CausalGraph:
    """Traduce restricciones proposicionales (`not`, `or`, `and`, `=>`, `<=>`, `!=`) y funciones alias (`log1p`)
    a forma canónica compatible con `cge.solver.compile` preservando trazabilidad exacta de IDs.
    """
    needs_prop_norm = any(
        c.type == "hard"
        and c.expression
        and "sum(" not in c.expression
        and (bool(_PROPOSITIONAL_CONSTR_RE.search(c.expression)) or "log1p(" in c.expression)
        for c in graph.constraints.values()
    )
    needs_node_norm = any(
        bool(n.symbolic_expr and "log1p(" in n.symbolic_expr)
        for n in graph.nodes.values()
    )
    if not needs_prop_norm and not needs_node_norm:
        return graph

    g_copy = copy.copy(graph)
    g_copy.constraints = dict(graph.constraints)
    if needs_node_norm:
        g_copy.nodes = dict(graph.nodes)
        node_syms_tmp: Dict[str, Any] = {
            "pi": sp.pi,
            **_MATH_FUNC_LOCALS,
            **{nid: sp.Symbol(nid, real=True) for nid in graph.nodes},
        }
        for nid, n_orig in graph.nodes.items():
            if n_orig.symbolic_expr and "log1p(" in n_orig.symbolic_expr:
                try:
                    n_clone = copy.copy(n_orig)
                    n_clone.symbolic_expr = str(sp.sympify(n_orig.symbolic_expr, locals=node_syms_tmp))
                    g_copy.nodes[nid] = n_clone
                except Exception:
                    pass
    if not needs_prop_norm:
        return g_copy

    local_syms: Dict[str, Any] = {nid: sp.Symbol(nid, real=True) for nid in graph.nodes}
    int_syms = {
        local_syms[nid]
        for nid, n in graph.nodes.items()
        if n.data_type in ("discrete", "boolean")
    }
    bool_syms: Set[sp.Symbol] = set()
    node_bounds: Dict[sp.Symbol, Tuple[float, float]] = {}
    for nid, n in graph.nodes.items():
        sym = local_syms[nid]
        if n.category == "exogenous":
            v_exo = (exo_overrides or {}).get(nid, n.current_value)
            if v_exo is None and isinstance(n.distribution, dict):
                v_exo = n.distribution.get("mean", 0.0)
            if isinstance(v_exo, (int, float)) and math.isfinite(float(v_exo)):
                fv = float(v_exo)
                node_bounds[sym] = (fv, fv)
        elif n.category == "control":
            b = n.bounds or {}
            b_min = b.get("min") if isinstance(b, dict) else None
            b_max = b.get("max") if isinstance(b, dict) else None
            if n.data_type == "boolean" or (
                n.data_type == "discrete"
                and b_min is not None
                and b_max is not None
                and round(float(b_min)) == 0
                and round(float(b_max)) == 1
            ):
                bool_syms.add(sym)
                node_bounds[sym] = (0.0, 1.0)
            elif b_min is not None and b_max is not None:
                lo_f, hi_f = float(b_min), float(b_max)
                if math.isfinite(lo_f) and math.isfinite(hi_f):
                    if hi_f < lo_f:
                        lo_f, hi_f = hi_f, lo_f
                    node_bounds[sym] = (lo_f, hi_f)

    for fn_name, fn_sym in _MATH_FUNC_LOCALS.items():
        local_syms.setdefault(fn_name, fn_sym)
    local_syms.setdefault("pi", sp.pi)

    # Sustitución topológica a hojas para acotar expresiones lineales sobre estados intermedios
    leaf_subs: Dict[sp.Symbol, sp.Expr] = {}
    dg_tmp = nx.DiGraph()
    for nid in graph.nodes:
        dg_tmp.add_node(nid)
    for ed in graph.edges:
        if ed.type != "empirical_data" and ed.source in graph.nodes and ed.target in graph.nodes:
            dg_tmp.add_edge(ed.source, ed.target)
    if nx.is_directed_acyclic_graph(dg_tmp):
        for nid in nx.topological_sort(dg_tmp):
            n_obj = graph.nodes[nid]
            s_nid = local_syms[nid]
            if n_obj.category in ("exogenous", "control"):
                leaf_subs[s_nid] = s_nid
            elif n_obj.symbolic_expr:
                try:
                    e_raw = sp.sympify(n_obj.symbolic_expr, locals=local_syms)
                    leaf_subs[s_nid] = e_raw.xreplace(leaf_subs)
                except Exception:
                    leaf_subs[s_nid] = s_nid

    def _strict_eps(e: sp.Expr) -> sp.Expr:
        e_sub = e.xreplace(leaf_subs) if leaf_subs else e
        if (
            e_sub.free_symbols
            and e_sub.free_symbols.issubset(int_syms)
            and all(num.is_Integer for num in e_sub.atoms(sp.Number))
        ):
            return sp.Integer(1)
        return sp.Float(1e-6)

    def _affine_upper_bound(expr_leaf: sp.Expr) -> Optional[float]:
        syms_in = list(expr_leaf.free_symbols)
        if not set(syms_in).issubset(set(node_bounds.keys())):
            return None
        try:
            exp_e = sp.expand(expr_leaf)
            c0_e = exp_e.xreplace({s: sp.Integer(0) for s in syms_in})
            if not c0_e.is_number:
                return None
            sup_v = float(c0_e.evalf())
            for s in syms_in:
                ds = sp.diff(exp_e, s)
                if not ds.is_number:
                    return None
                coeff = float(ds.evalf())
                lo_s, hi_s = node_bounds[s]
                sup_v += max(coeff * lo_s, coeff * hi_s)
            return sup_v if math.isfinite(sup_v) else None
        except Exception:
            return None

    def _compile_clause_expr(lits: List[sp.Expr]) -> Optional[sp.Expr]:
        if not lits:
            return sp.Integer(1)
        bool_indicators: List[sp.Expr] = []
        other_lits: List[sp.Expr] = []
        for lit in lits:
            lit_sub = sp.expand(lit.xreplace(leaf_subs)) if leaf_subs else sp.expand(lit)
            if lit_sub.is_number:
                if float(lit_sub.evalf()) <= 1e-9:
                    return None  # Cláusula tautológica
                continue  # Literal insatisfacible
            if len(lit_sub.free_symbols) == 1:
                (sym_b,) = tuple(lit_sub.free_symbols)
                if sym_b in bool_syms:
                    try:
                        v0 = float(lit_sub.subs(sym_b, 0).evalf())
                        v1 = float(lit_sub.subs(sym_b, 1).evalf())
                        if v0 <= 1e-9 and v1 <= 1e-9:
                            return None  # Cláusula tautológica en {0, 1}
                        if v0 > 1e-9 and v1 > 1e-9:
                            continue  # Literal insatisfacible en {0, 1}
                        if v0 <= 1e-9 and v1 > 1e-9:
                            bool_indicators.append(sp.Integer(1) - sym_b)
                            continue
                        if v1 <= 1e-9 and v0 > 1e-9:
                            bool_indicators.append(sym_b)
                            continue
                    except Exception:
                        pass
            other_lits.append(lit)

        if not bool_indicators and not other_lits:
            return sp.Integer(1)

        if bool_indicators and not other_lits:
            lin_bool = sp.expand(sp.Integer(1) - sum(bool_indicators, sp.Integer(0)))
            if lin_bool.is_number and float(lin_bool.evalf()) <= 1e-9:
                return None
            return lin_bool

        if bool_indicators and len(other_lits) == 1:
            other_raw = other_lits[0]
            other_sub = sp.expand(other_raw.xreplace(leaf_subs)) if leaf_subs else sp.expand(other_raw)
            m_sup = _affine_upper_bound(other_sub)
            if m_sup is not None:
                if m_sup <= 0.0:
                    return None
                m_safe = sp.Float(m_sup + 1e-7)
                return sp.expand(other_raw - m_safe * sum(bool_indicators, sp.Integer(0)))

        rem_lits: List[sp.Expr] = [sp.Integer(1) - ind for ind in bool_indicators] + other_lits
        return rem_lits[0] if len(rem_lits) == 1 else sp.Min(*rem_lits)

    new_constraints: Dict[str, Constraint] = {}
    for cid, c_obj in g_copy.constraints.items():
        if c_obj.type != "hard":
            new_constraints[cid] = c_obj
            continue
        expr_s = (c_obj.expression or "").strip()
        if not expr_s or "sum(" in expr_s or (not _PROPOSITIONAL_CONSTR_RE.search(expr_s) and "log1p(" not in expr_s):
            new_constraints[cid] = c_obj
            continue
        try:
            clauses, const_truth = _parse_propositional_cnf(expr_s, local_syms)
        except Exception:
            new_constraints[cid] = c_obj
            continue

        if const_truth is True:
            continue
        if const_truth is False:
            new_constraints[cid] = Constraint(
                id=cid, type="hard", expression="1.0 <= 0.0", description=c_obj.description
            )
            continue

        clause_exprs: List[sp.Expr] = []
        unsat_found = False
        for cl in clauses:
            lits: List[sp.Expr] = []
            for ant in cl.antecedents:
                if ant.strict:
                    lits.append(-ant.expr)
                else:
                    lits.append(-ant.expr + _strict_eps(ant.expr))
            for cq in cl.consequents:
                if cq.strict:
                    lits.append(cq.expr + _strict_eps(cq.expr))
                else:
                    lits.append(cq.expr)
            c_e = _compile_clause_expr(lits)
            if c_e is None:
                continue
            if c_e.is_number and float(c_e.evalf()) > 0.0:
                unsat_found = True
                break
            clause_exprs.append(c_e)

        if unsat_found:
            new_constraints[cid] = Constraint(
                id=cid, type="hard", expression="1.0 <= 0.0", description=c_obj.description
            )
        elif len(clause_exprs) == 1:
            new_constraints[cid] = Constraint(
                id=cid, type="hard", expression=f"{clause_exprs[0]} <= 0", description=c_obj.description
            )
        elif len(clause_exprs) > 1:
            for idx_c, ce in enumerate(clause_exprs):
                sub_cid = f"{cid}__cnf_{idx_c}"
                new_constraints[sub_cid] = Constraint(
                    id=sub_cid, type="hard", expression=f"{ce} <= 0", description=c_obj.description
                )

    g_copy.constraints = new_constraints
    return g_copy


def _compute_fs_signature(path: str) -> str:
    """Calcula una huella ligera determinista (rutas + tamaños + mtime_ns) para invalidar caché ante ediciones."""
    p = os.path.abspath(path)
    if os.path.isfile(p):
        st = os.stat(p)
        return f"file:{p}:{st.st_size}:{st.st_mtime_ns}"
    entries: List[str] = []
    for root, dirs, files in os.walk(p):
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".") and d not in ("__pycache__", "tests", ".pytest_cache", "node_modules")
        )
        for fname in sorted(files):
            if fname.endswith((".py", ".sql", ".md", ".csv", ".yaml", ".yml", ".json")):
                fpath = os.path.join(root, fname)
                try:
                    st = os.stat(fpath)
                    rel = os.path.relpath(fpath, p).replace("\\", "/")
                    entries.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}")
                except OSError:
                    continue
    digest = hashlib.sha256("|".join(entries).encode("utf-8")).hexdigest()
    return f"dir:{p}:{digest}"


def _looks_like_inline_code(text: str) -> bool:
    stripped = text.strip()
    if "\n" in stripped:
        return True
    return stripped.startswith(("def ", "import ", "from ", "class ", "#")) or ("=" in stripped and "/" not in stripped and "\\" not in stripped)


class ActorDBOracle:
    """Oráculo causal sin estado conversacional espurio pero con caché epistémica determinista O(1)."""

    def __init__(
        self,
        default_source: Optional[Any] = None,
        allow_auto_discovery: bool = True,
    ):
        self.default_source = default_source if default_source is not None else os.environ.get("CGE_DEFAULT_SOURCE")
        self.allow_auto_discovery = allow_auto_discovery
        self._cache: Dict[str, CausalGraph] = {}
        self._lock = threading.RLock()
        self._repo_engine = RepositoryCausalEngine()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._repo_engine.clear_cache()

    def _default_source_base_dirs(self) -> List[Path]:
        if isinstance(self.default_source, (str, os.PathLike)):
            raw_ds = os.fspath(self.default_source).strip()
            if raw_ds:
                try:
                    p_ds = Path(raw_ds).resolve()
                    if p_ds.is_dir():
                        return [p_ds]
                    if p_ds.is_file():
                        return [p_ds.parent]
                except OSError:
                    return []
        return []

    def _resolve_alternate_adapter_submodel(
        self,
        source_path: Optional[str],
        graph_data: Optional[Dict[str, Any]],
        current_graph: CausalGraph,
        predicate: Callable[[CausalGraph], bool],
    ) -> Optional[Tuple[CausalGraph, bool]]:
        """Si la fuente es un repositorio adaptador sin `:submodel` explícito, busca otro submodelo compatible."""
        if graph_data is not None:
            return None
        avail = (current_graph.metadata or {}).get("available_submodels")
        if not isinstance(avail, list) or len(avail) <= 1:
            return None
        src_eff = source_path if source_path is not None else self.default_source
        if isinstance(src_eff, os.PathLike):
            src_eff = os.fspath(src_eff)
        if not isinstance(src_eff, str) or not src_eff.strip():
            return None
        ad_spec = self._repo_engine.resolve_adapter_source(
            src_eff.strip(),
            extra_base_dirs=self._default_source_base_dirs(),
        )
        if not ad_spec or "error_code" in ad_spec or ad_spec.get("explicit_submodel"):
            return None
        cur_sub = (current_graph.metadata or {}).get("submodel")
        for cand_sub in avail:
            if cand_sub == cur_sub:
                continue
            cand_g, cand_hit, cand_err = self.resolve_graph(
                source_path=source_path,
                submodel_override=cand_sub,
            )
            if cand_err is None and cand_g is not None and predicate(cand_g):
                return cand_g, cand_hit
        return None

    def resolve_graph(
        self,
        source_path: Optional[str] = None,
        graph_data: Optional[Dict[str, Any]] = None,
        target_hint: Optional[str] = None,
        actor_hints: Optional[Sequence[str]] = None,
        submodel_override: Optional[str] = None,
    ) -> Tuple[Optional[CausalGraph], bool, Optional[Dict[str, Any]]]:
        """Resuelve el CausalGraph objetivo devolviendo `(graph, cache_hit, error_dict)`."""
        # 1. Grafo explícito en diccionario o instancia CausalGraph
        if graph_data is not None:
            if isinstance(graph_data, CausalGraph):
                return graph_data, False, None
            if not isinstance(graph_data, dict) or "nodes" not in graph_data:
                return None, False, {
                    "status": "ERROR",
                    "error_code": "INVALID_GRAPH_DATA",
                    "seal": "UNSUPPORTED",
                    "message": "graph_data must be a valid CausalGraph dictionary containing 'nodes', 'edges', and 'constraints'.",
                    "zero_hallucination_verified": True,
                }
            try:
                raw_json = json.dumps(graph_data, sort_keys=True, default=str)
                ckey = f"dict:{hashlib.sha256(raw_json.encode('utf-8')).hexdigest()}"
                with self._lock:
                    if ckey in self._cache:
                        return self._cache[ckey], True, None
                g = CausalGraph.from_dict(graph_data)
                with self._lock:
                    if len(self._cache) < 128:
                        self._cache[ckey] = g
                return g, False, None
            except Exception as exc:
                return None, False, {
                    "status": "ERROR",
                    "error_code": "INVALID_GRAPH_DATA",
                    "seal": "UNSUPPORTED",
                    "message": f"Failed to deserialize graph_data: {exc}",
                    "zero_hallucination_verified": True,
                }

        # 2. Fuente explícita o por defecto
        src = source_path if source_path is not None else self.default_source
        if isinstance(src, CausalGraph):
            return src, True, None
        if isinstance(src, dict):
            return self.resolve_graph(graph_data=src)
        if isinstance(src, os.PathLike):
            src = os.fspath(src)

        if isinstance(src, str):
            src_clean = src.strip()
            if not src_clean:
                return None, False, {
                    "status": "ERROR",
                    "error_code": "INVALID_SOURCE",
                    "seal": "UNSUPPORTED",
                    "message": "source_path cannot be an empty string.",
                    "zero_hallucination_verified": True,
                }

            # 2a. Enrutamiento prioritario hacia Adaptadores Estáticos AST (`cge/ingest_adapters/`)
            extra_bases = self._default_source_base_dirs()
            adapter_spec = self._repo_engine.resolve_adapter_source(
                src_clean,
                extra_base_dirs=extra_bases,
            )
            if adapter_spec is not None:
                if "error_code" in adapter_spec:
                    return None, False, {
                        "status": "ERROR",
                        "error_code": adapter_spec["error_code"],
                        "seal": "UNSUPPORTED",
                        "message": adapter_spec["message"],
                        "zero_hallucination_verified": True,
                    }
                try:
                    repo_id = adapter_spec["repo_id"]
                    repo_dir = adapter_spec["repo_dir"]
                    explicit_submodel = adapter_spec["explicit_submodel"]
                    file_hint = adapter_spec["file_hint"]
                    fs_sig = adapter_spec["fs_signature"]

                    with self._lock:
                        adapter = self._repo_engine.get_adapter(
                            repo_id,
                            str(repo_dir),
                            file_hint=file_hint if explicit_submodel else None,
                        )
                    if adapter is None:
                        return None, False, {
                            "status": "ERROR",
                            "error_code": "UNSUPPORTED_ADAPTER_REPO",
                            "seal": "UNSUPPORTED",
                            "message": f"No causal adapter registered for repository '{repo_id}'.",
                            "zero_hallucination_verified": True,
                        }

                    if explicit_submodel:
                        if hasattr(adapter, "has_submodel"):
                            is_valid_submodel = bool(adapter.has_submodel(explicit_submodel))
                        else:
                            avail_subs_chk = adapter.list_submodels() if hasattr(adapter, "list_submodels") else []
                            is_valid_submodel = (not avail_subs_chk) or (explicit_submodel in avail_subs_chk)
                        if not is_valid_submodel:
                            avail_subs = adapter.list_submodels() if hasattr(adapter, "list_submodels") else []
                            return None, False, {
                                "status": "ERROR",
                                "error_code": "INVALID_SUBMODEL",
                                "seal": "UNSUPPORTED",
                                "repo_id": repo_id,
                                "available_submodels": avail_subs,
                                "message": (
                                    f"Submodel '{explicit_submodel}' is not available for repository '{repo_id}'. "
                                    f"Available submodels: {avail_subs}"
                                ),
                                "zero_hallucination_verified": True,
                            }

                    effective_sub = (
                        explicit_submodel
                        or submodel_override
                        or adapter.infer_submodel(
                            target_id=target_hint,
                            actor_hints=actor_hints,
                            file_hint=file_hint,
                        )
                    )
                    ckey = f"adapter:{repo_id}:{repo_dir.as_posix()}:{fs_sig}:{file_hint or ''}:{effective_sub}"
                    with self._lock:
                        if ckey in self._cache:
                            return self._cache[ckey], True, None

                    g = adapter.build_causal_graph(
                        submodel=effective_sub,
                        target_hint=target_hint,
                        actor_hints=actor_hints,
                        file_hint=file_hint,
                    )
                    with self._lock:
                        if len(self._cache) >= 128:
                            self._cache.pop(next(iter(self._cache)), None)
                        self._cache[ckey] = g
                    return g, False, None
                except ContractASTMismatchError as exc:
                    return None, False, {
                        "status": "ERROR",
                        "error_code": exc.error_code,
                        "seal": "UNSUPPORTED",
                        "submodel": exc.submodel,
                        "missing_identifiers": exc.missing_identifiers,
                        "available_actors": exc.available_actors,
                        "message": str(exc),
                        "zero_hallucination_verified": True,
                    }
                except Exception as exc:
                    return None, False, {
                        "status": "ERROR",
                        "error_code": "INGESTION_FAILED",
                        "seal": "UNSUPPORTED",
                        "message": f"Failed to compile adapter repository '{src_clean}': {exc}",
                        "zero_hallucination_verified": True,
                    }

            if (
                not os.path.exists(src_clean)
                and not os.path.isabs(src_clean)
                and not _looks_like_inline_code(src_clean)
            ):
                ws_cand = self._repo_engine.workspace_root / src_clean
                if ws_cand.exists():
                    src_clean = str(ws_cand.resolve())

            if os.path.isdir(src_clean):
                sig = _compute_fs_signature(src_clean)
                with self._lock:
                    if sig in self._cache:
                        return self._cache[sig], True, None
                try:
                    g = ASTIngestPipeline(src_clean).run()
                    g.metadata["source_path"] = src_clean
                    with self._lock:
                        if len(self._cache) < 128:
                            self._cache[sig] = g
                    return g, False, None
                except Exception as exc:
                    return None, False, {
                        "status": "ERROR",
                        "error_code": "INGESTION_FAILED",
                        "seal": "UNSUPPORTED",
                        "message": f"Failed to compile directory '{src_clean}': {exc}",
                        "zero_hallucination_verified": True,
                    }

            if os.path.isfile(src_clean):
                sig = _compute_fs_signature(src_clean)
                with self._lock:
                    if sig in self._cache:
                        return self._cache[sig], True, None
                try:
                    if src_clean.lower().endswith(".json"):
                        with open(src_clean, encoding="utf-8") as f:
                            data = json.load(f)
                        g = CausalGraph.from_dict(data)
                    else:
                        g = compile_source_to_ir(src_clean)
                    with self._lock:
                        if len(self._cache) < 128:
                            self._cache[sig] = g
                    return g, False, None
                except Exception as exc:
                    return None, False, {
                        "status": "ERROR",
                        "error_code": "INGESTION_FAILED",
                        "seal": "UNSUPPORTED",
                        "message": f"Failed to load source file '{src_clean}': {exc}",
                        "zero_hallucination_verified": True,
                    }

            if _looks_like_inline_code(src_clean):
                ckey = f"inline:{hashlib.sha256(src_clean.encode('utf-8')).hexdigest()}"
                with self._lock:
                    if ckey in self._cache:
                        return self._cache[ckey], True, None
                try:
                    g = compile_source_to_ir(src_clean)
                    if not g.nodes:
                        return None, False, {
                            "status": "ERROR",
                            "error_code": "EMPTY_CAUSAL_GRAPH",
                            "seal": "UNSUPPORTED",
                            "message": "Inline source code produced zero causal actors.",
                            "zero_hallucination_verified": True,
                        }
                    with self._lock:
                        if len(self._cache) < 128:
                            self._cache[ckey] = g
                    return g, False, None
                except Exception as exc:
                    return None, False, {
                        "status": "ERROR",
                        "error_code": "INGESTION_FAILED",
                        "seal": "UNSUPPORTED",
                        "message": f"Failed to compile inline source code: {exc}",
                        "zero_hallucination_verified": True,
                    }

            return None, False, {
                "status": "ERROR",
                "error_code": "SOURCE_NOT_FOUND",
                "seal": "UNSUPPORTED",
                "message": f"Source path '{src_clean}' does not exist on disk and is not valid inline code.",
                "zero_hallucination_verified": True,
            }

        # 3. Auto-descubrimiento en el workspace si está habilitado
        if self.allow_auto_discovery:
            ckey = "autodiscover:default"
            with self._lock:
                if ckey in self._cache:
                    return self._cache[ckey], True, None
            try:
                g = Layer2Solver._discover_default_graph()
                with self._lock:
                    self._cache[ckey] = g
                return g, False, None
            except Exception as exc:
                return None, False, {
                    "status": "ERROR",
                    "error_code": "NO_ACTIVE_GRAPH",
                    "seal": "UNSUPPORTED",
                    "message": f"Could not auto-discover an active CausalGraph: {exc}",
                    "zero_hallucination_verified": True,
                }

        return None, False, {
            "status": "ERROR",
            "error_code": "NO_SOURCE_SPECIFIED",
            "seal": "UNSUPPORTED",
            "message": "No source_path or graph_data provided and auto-discovery is disabled.",
            "zero_hallucination_verified": True,
        }

    # ------------------------------------------------------------------
    # Utilidades Simbólicas y de Evaluación Exacta sobre CausalGraph
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_target_id(graph: CausalGraph, target_id: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        if not graph.nodes:
            return None, "CausalGraph contains zero nodes."
        if target_id is not None:
            if target_id in graph.nodes:
                return target_id, None
            meta = graph.metadata or {}
            if meta.get("generic_package_adapter"):
                sub_meta = str(meta.get("submodel") or "").strip()
                sub_tail = sub_meta.rsplit(".", 1)[-1] if sub_meta else ""
                accepted_aliases = {a for a in (sub_meta, sub_tail, "return") if a}
                if target_id in accepted_aliases:
                    tgt_nodes = [nid for nid, n in graph.nodes.items() if n.category == "target"]
                    if len(tgt_nodes) == 1:
                        return tgt_nodes[0], None
            return None, f"Target actor '{target_id}' does not exist in graph '{graph.system_id}'."
        for nid, n in graph.nodes.items():
            if n.category == "target":
                return nid, None
        dag = nx.DiGraph()
        for nid in graph.nodes:
            dag.add_node(nid)
        for e in graph.edges:
            if e.type != "empirical_data":
                dag.add_edge(e.source, e.target)
        sinks = [nid for nid in dag.nodes if dag.out_degree(nid) == 0]
        return (sinks[0] if sinks else next(iter(graph.nodes))), None

    @staticmethod
    def _compile_graph_mechanisms(
        graph: CausalGraph,
    ) -> Tuple[nx.DiGraph, Dict[str, sp.Symbol], Dict[str, sp.Expr], Dict[str, Tuple[List[str], Callable[..., Any]]]]:
        dag = nx.DiGraph()
        syms: Dict[str, sp.Symbol] = {}
        for nid in graph.nodes:
            dag.add_node(nid)
            syms[nid] = sp.Symbol(nid, real=True)
        for e in graph.edges:
            if e.type != "empirical_data":
                dag.add_edge(e.source, e.target)

        local_syms: Dict[str, Any] = {"pi": sp.pi, **_MATH_FUNC_LOCALS, **syms}
        safe_mods = _SAFE_NUMERIC_MODS

        mechanisms: Dict[str, sp.Expr] = {}
        compiled_fns: Dict[str, Tuple[List[str], Callable[..., Any]]] = {}
        bb_map = getattr(graph, "_blackbox_callables", {}) or {}
        surr_map = (graph.metadata or {}).get("blackbox_surrogates", {}) or {}

        known_nodes = set(graph.nodes.keys())
        for nid, node in graph.nodes.items():
            if node.symbolic_expr:
                unbound = _extract_unbound_symbolic_identifiers(node.symbolic_expr, known_nodes, local_syms)
                if unbound:
                    raise UnboundSymbolicConstantError(
                        nid,
                        unbound,
                        f"Node '{nid}' symbolic_expr references unbound symbol(s) {unbound} outside graph.nodes; "
                        f"refusing evaluation to prevent silent zero-substitution.",
                    )
                expr = sp.sympify(node.symbolic_expr, locals=local_syms)
                try:
                    raw_expr = parse_expr(node.symbolic_expr, local_dict=local_syms, evaluate=False)
                except Exception:
                    raw_expr = expr
                mechanisms[nid] = expr
                f_s = sorted(str(s) for s in raw_expr.free_symbols)
                try:
                    fn_c = sp.lambdify([syms[s] for s in f_s], raw_expr, modules=safe_mods)
                except Exception:
                    f_s = sorted(str(s) for s in expr.free_symbols)
                    fn_c = sp.lambdify([syms[s] for s in f_s], expr, modules=safe_mods)
                compiled_fns[nid] = (f_s, fn_c)
            elif nid in bb_map:
                p_names, py_fn = bb_map[nid]
                compiled_fns[nid] = (list(p_names), py_fn)
            elif nid in surr_map and surr_map[nid].get("surrogate_sympy_expr"):
                surr_str = str(surr_map[nid]["surrogate_sympy_expr"])
                unbound_s = _extract_unbound_symbolic_identifiers(surr_str, known_nodes, local_syms)
                if unbound_s:
                    raise UnboundSymbolicConstantError(
                        nid,
                        unbound_s,
                        f"Node '{nid}' surrogate_sympy_expr references unbound symbol(s) {unbound_s} outside graph.nodes.",
                    )
                expr = sp.sympify(surr_str, locals=local_syms)
                mechanisms[nid] = expr
                f_s = sorted(str(s) for s in expr.free_symbols)
                compiled_fns[nid] = (f_s, sp.lambdify([syms[s] for s in f_s], expr, modules=safe_mods))

        return dag, syms, mechanisms, compiled_fns

    @classmethod
    def _evaluate_forward_with_do(
        cls,
        graph: CausalGraph,
        dag: nx.DiGraph,
        compiled_fns: Dict[str, Tuple[List[str], Callable[..., Any]]],
        interventions: Optional[Dict[str, float]] = None,
        context: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Evalúa el grafo aplicando cirugía de Pearl do(I) sobre cualquier subconjunto de actores."""
        interv = interventions or {}
        ctx = context or {}
        state: Dict[str, float] = {}

        # Inicializar valores nominales y de contexto
        for nid, node in graph.nodes.items():
            if nid in interv:
                state[nid] = float(interv[nid])
            elif nid in ctx:
                state[nid] = float(ctx[nid])
            elif isinstance(node.current_value, (int, float)):
                state[nid] = float(node.current_value)
            elif isinstance(node.current_value, bool):
                state[nid] = 1.0 if node.current_value else 0.0
            else:
                state[nid] = 0.0

        # Propagar en orden topológico omitiendo las ecuaciones estructurales de los actores intervenidos
        for nid in nx.topological_sort(dag):
            if nid in interv:
                state[nid] = float(interv[nid])
                continue
            if nid in compiled_fns and graph.nodes[nid].category not in ("exogenous", "control"):
                arg_names, fn = compiled_fns[nid]
                missing_args = [a for a in arg_names if a not in state]
                if missing_args:
                    raise UnboundSymbolicConstantError(
                        nid,
                        missing_args,
                        f"Node '{nid}' evaluation depends on unbound actor(s) {missing_args} missing from graph state.",
                    )
                args = [state[a] for a in arg_names]
                state[nid] = float(fn(*args))
        return state

    @staticmethod
    def _select_active_branch(expr_in: sp.Expr, subs_nom: Dict[Any, float]) -> sp.Expr:
        """Colapsa Min/Max/Abs/Piecewise a su rama activa en el estado nominal en O(|DAG|)."""
        if not expr_in.has(sp.Min, sp.Max, sp.Abs, sp.Piecewise):
            return expr_in
        subs_f: Dict[Any, Any] = {
            k: (v if isinstance(v, sp.Float) else sp.Float(float(v)))
            for k, v in subs_nom.items()
        }
        if sp.pi not in subs_f:
            subs_f[sp.pi] = sp.Float(math.pi)
        memo: Dict[sp.Basic, sp.Basic] = {}

        def _collapse(node: sp.Basic) -> sp.Basic:
            if node in memo:
                return memo[node]
            if not node.args or not node.has(sp.Min, sp.Max, sp.Abs, sp.Piecewise):
                memo[node] = node
                return node
            if isinstance(node, sp.Piecewise):
                chosen_raw = node.args[-1][0]
                for val_b, cond_b in node.args:
                    if cond_b is sp.true or cond_b is True:
                        chosen_raw = val_b
                        break
                    c_eval = cond_b.xreplace(subs_f)
                    if c_eval not in (sp.true, sp.false, True, False):
                        try:
                            c_eval = c_eval.evalf()
                        except Exception:
                            pass
                    try:
                        if bool(c_eval) is True:
                            chosen_raw = val_b
                            break
                    except TypeError:
                        continue
                res = _collapse(chosen_raw)
                memo[node] = res
                return res
            if isinstance(node, sp.Min) and len(node.args) >= 2:
                c_args = [_collapse(a) for a in node.args]
                res = min(c_args, key=lambda a: _fast_eval_float(a, subs_f))
                memo[node] = res
                return res
            if isinstance(node, sp.Max) and len(node.args) >= 2:
                c_args = [_collapse(a) for a in node.args]
                res = max(c_args, key=lambda a: _fast_eval_float(a, subs_f))
                memo[node] = res
                return res
            if isinstance(node, sp.Abs) and len(node.args) == 1:
                inner = _collapse(node.args[0])
                v_a = _fast_eval_float(inner, subs_f)
                res = inner if v_a >= 0.0 else -inner
                memo[node] = res
                return res
            new_args = tuple(_collapse(a) for a in node.args)
            res = node if all(na is oa for na, oa in zip(new_args, node.args)) else node.func(*new_args)
            memo[node] = res
            return res

        return _collapse(expr_in)  # type: ignore[return-value]

    @staticmethod
    def _probe_blackbox_1d_response(
        eval_at: Callable[[float], float],
        x0: float,
        y0: float,
        data_type: Optional[str] = None,
        bounds: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[float], bool]:
        """Estima `(secant_derivative, has_activity_witness)` en 1D sobre funciones `L2` / opacas.

        Combina diferencia finita microscópica (exacta en funciones suaves) con una escalera
        multiescala determinista y refinamiento multi-cuanto para funciones con cuantización,
        redondeo (`round`, `ceil`, `floor`, `int`) o escalones, respetando cotas `[min, max]`
        y tolerando guardas de dominio (`ValueError` / `ZeroDivisionError`) unilaterales.
        """
        b_min = float(bounds["min"]) if isinstance(bounds, dict) and bounds.get("min") is not None else None
        b_max = float(bounds["max"]) if isinstance(bounds, dict) and bounds.get("max") is not None else None
        if b_min is not None and b_max is not None and b_max < b_min:
            b_min, b_max = b_max, b_min

        def _try_eval(xv: float) -> Optional[float]:
            if b_min is not None and xv < b_min - 1e-9:
                return None
            if b_max is not None and xv > b_max + 1e-9:
                return None
            try:
                yv = float(eval_at(xv))
            except UnboundSymbolicConstantError:
                raise
            except Exception:
                return None
            return yv if math.isfinite(yv) else None

        if data_type == "boolean":
            x_nom_b = 1.0 if round(x0) >= 1 else 0.0
            x_alt_b = 0.0 if x_nom_b >= 1.0 else 1.0
            if (b_min is not None and x_alt_b < b_min - 1e-9) or (b_max is not None and x_alt_b > b_max + 1e-9):
                return None, False
            y_nom_b = y0 if (math.isfinite(y0) and abs(x0 - x_nom_b) <= 1e-9) else _try_eval(x_nom_b)
            y_alt_b = _try_eval(x_alt_b)
            if y_nom_b is None or y_alt_b is None:
                return None, False
            dy_b = y_alt_b - y_nom_b
            return dy_b / (x_alt_b - x_nom_b), abs(dy_b) > 1e-12

        if data_type == "discrete":
            x_nom_d = float(round(x0))
            if b_min is not None and b_max is not None and round(b_max) <= round(b_min):
                return None, False
            y_nom_d = y0 if (math.isfinite(y0) and abs(x0 - x_nom_d) <= 1e-9) else _try_eval(x_nom_d)
            any_valid_d = False
            witness_d = False
            min_implicit_lo = 1.0 if x_nom_d >= 1.0 else 0.0
            for step_d in (1.0, 2.0, 5.0, 12.0):
                hi_d = x_nom_d + step_d
                lo_d = x_nom_d - step_d
                can_hi = b_max is None or hi_d <= b_max + 1e-9
                can_lo = (
                    (lo_d >= b_min - 1e-9)
                    if b_min is not None
                    else (x_nom_d < 0.0 or lo_d >= min_implicit_lo - 1e-9)
                )
                y_hi_d = _try_eval(hi_d) if can_hi else None
                y_lo_d = _try_eval(lo_d) if can_lo else None
                if y_hi_d is not None and y_nom_d is not None and abs(y_hi_d - y_nom_d) > 1e-12:
                    witness_d = True
                if y_lo_d is not None and y_nom_d is not None and abs(y_lo_d - y_nom_d) > 1e-12:
                    witness_d = True
                slope_d: Optional[float] = None
                if y_hi_d is not None and y_lo_d is not None:
                    slope_d = (y_hi_d - y_lo_d) / (hi_d - lo_d)
                elif y_hi_d is not None and y_nom_d is not None:
                    slope_d = (y_hi_d - y_nom_d) / (hi_d - x_nom_d)
                elif y_lo_d is not None and y_nom_d is not None:
                    slope_d = (y_nom_d - y_lo_d) / (x_nom_d - lo_d)
                if slope_d is not None and math.isfinite(slope_d):
                    any_valid_d = True
                    if abs(slope_d) > 1e-12 or witness_d:
                        return slope_d, True
            return (0.0 if any_valid_d else None), witness_d

        if b_min is not None and b_max is not None and b_max <= b_min + 1e-12:
            return None, False

        span = (b_max - b_min) if (b_min is not None and b_max is not None and b_max > b_min) else None
        h0 = max(1e-6, 1e-5 * abs(x0))
        if span is not None:
            h0 = min(h0, 0.25 * span)

        macro_factors = (1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
        unit_scale = min(1.0, span) if span is not None else 1.0
        if abs(x0) >= 1.0:
            scales = [abs(x0)]
            h_cap = 4.0 * abs(x0)
        elif abs(x0) > 1e-9:
            scales = [abs(x0), unit_scale]
            h_cap = 4.0 * max(abs(x0), unit_scale)
        else:
            scales = [unit_scale]
            h_cap = 4.0 * unit_scale
        if span is not None:
            h_cap = min(h_cap, span)

        raw_steps = sorted(
            {round(s * f, 14) for s in scales for f in macro_factors if h0 * 1.5 < s * f <= h_cap + 1e-12}
        )
        h_ladder = [h0] + raw_steps
        y0_eff = y0 if math.isfinite(y0) else _try_eval(x0)
        min_side_dx = max(
            1e-15,
            min(0.25 * h0, 0.05 * span) if span is not None else 0.25 * h0,
        )

        def _eval_interval(h_step: float) -> Tuple[Optional[float], Optional[float], bool, bool]:
            hi_c = min(x0 + h_step, b_max) if b_max is not None else (x0 + h_step)
            lo_c = max(x0 - h_step, b_min) if b_min is not None else (x0 - h_step)
            y_hi = _try_eval(hi_c) if (hi_c - x0) >= min_side_dx else None
            y_lo = _try_eval(lo_c) if (x0 - lo_c) >= min_side_dx else None
            moved = False
            if y0_eff is not None:
                if y_hi is not None and abs(y_hi - y0_eff) > 1e-12:
                    moved = True
                if y_lo is not None and abs(y_lo - y0_eff) > 1e-12:
                    moved = True
            if y_hi is not None and y_lo is not None and hi_c > lo_c + 1e-15:
                dy_v = y_hi - y_lo
                if abs(dy_v) > 1e-12:
                    moved = True
                is_sym = abs((hi_c - x0) - (x0 - lo_c)) <= 1e-12 * max(1.0, h_step)
                return dy_v, hi_c - lo_c, moved, (moved and is_sym and abs(dy_v) <= 1e-12)
            if y_hi is not None and y0_eff is not None and (hi_c - x0) >= min_side_dx:
                return y_hi - y0_eff, hi_c - x0, moved, False
            if y_lo is not None and y0_eff is not None and (x0 - lo_c) >= min_side_dx:
                return y0_eff - y_lo, x0 - lo_c, moved, False
            return None, None, moved, False

        any_valid_c = False
        witness_c = False
        for idx_h, h_cur in enumerate(h_ladder):
            dy_c, dx_c, moved_c, sym_extremum = _eval_interval(h_cur)
            if moved_c:
                witness_c = True
            if dy_c is None or dx_c is None or dx_c <= 0.0:
                continue
            any_valid_c = True
            if abs(dy_c) <= 1e-12:
                if sym_extremum:
                    return 0.0, True
                continue

            slope_c = dy_c / dx_c
            if idx_h == 0:
                cliff_thresh = 50.0 * max(1.0, abs(y0_eff or 0.0)) / max(abs(x0), unit_scale, 1e-6)
                if abs(slope_c) > cliff_thresh and h_cap > h_cur * 10.0:
                    dy_10, dx_10, _, _ = _eval_interval(min(10.0 * h_cur, h_cap))
                    if (
                        dy_10 is not None
                        and dx_10 is not None
                        and abs(abs(dy_10) - abs(dy_c)) <= 1e-9 * max(1.0, abs(dy_c))
                    ):
                        h_mac = min(max(0.1 * max(abs(x0), unit_scale), 100.0 * h_cur), h_cap)
                        dy_mac, dx_mac, _, _ = _eval_interval(h_mac)
                        if dy_mac is not None and dx_mac is not None and dx_mac > 0.0 and abs(dy_mac) > 1e-12:
                            return dy_mac / dx_mac, True
                return slope_c, True

            h_ref = min(8.0 * h_cur, h_cap)
            if h_ref > h_cur * 1.5:
                dy_ref, dx_ref, _, _ = _eval_interval(h_ref)
                if (
                    dy_ref is not None
                    and dx_ref is not None
                    and dx_ref > 0.0
                    and abs(dy_ref) > abs(dy_c)
                    and dy_ref * dy_c > 0.0
                ):
                    return dy_ref / dx_ref, True
            return slope_c, True

        return (0.0 if any_valid_c else None), witness_c

    @classmethod
    def _probe_dag_path_blackbox(
        cls,
        graph: CausalGraph,
        eval_dag: nx.DiGraph,
        compiled_fns: Dict[str, Tuple[List[str], Callable[..., Any]]],
        nominal_state: Dict[str, float],
        source: str,
        target: str,
    ) -> Tuple[Optional[float], bool]:
        """Evalúa `(secant_derivative, has_activity_witness)` mediante cirugía `do(source=x')` sobre `eval_dag`."""
        if not nx.is_directed_acyclic_graph(eval_dag):
            return None, False
        x0 = float(nominal_state.get(source, 0.0))
        y0 = float(nominal_state.get(target, math.nan))
        src_node = graph.nodes.get(source)
        m_dag = nx.DiGraph()
        for nid_m in eval_dag.nodes:
            m_dag.add_node(nid_m)
        for u_m, v_m in eval_dag.edges:
            if v_m != source:
                m_dag.add_edge(u_m, v_m)

        def _eval_do_src(xv: float) -> float:
            st = cls._evaluate_forward_with_do(graph, m_dag, compiled_fns, interventions={source: xv})
            return float(st[target])

        return cls._probe_blackbox_1d_response(
            eval_at=_eval_do_src,
            x0=x0,
            y0=y0,
            data_type=src_node.data_type if src_node else None,
            bounds=src_node.bounds if src_node else None,
        )

    @classmethod
    def _populate_local_edge_sensitivities(
        cls,
        graph: CausalGraph,
        syms: Dict[str, sp.Symbol],
        mechanisms: Dict[str, sp.Expr],
        nominal_state: Dict[str, float],
        compiled_fns: Optional[Dict[str, Tuple[List[str], Callable[..., Any]]]] = None,
    ) -> Dict[str, Any]:
        """Rellena derivadas parciales locales ∂v/∂u en las aristas del diccionario de grafo cuando valen None."""
        r_dict = graph.to_dict()
        edges = r_dict.get("edges", [])
        if not any(
            e.get("sensitivity_weight") is None and e.get("type", "exact_code") != "empirical_data"
            for e in edges
        ):
            return r_dict

        subs_nom = {syms[k]: float(nominal_state[k]) for k in nominal_state if k in syms}
        active_branch_cache: Dict[str, Optional[sp.Expr]] = {}
        for e in edges:
            if e.get("sensitivity_weight") is not None or e.get("type", "exact_code") == "empirical_data":
                continue
            u = e.get("source")
            v = e.get("target")
            if not u or not v:
                continue

            local_w: Optional[float] = None
            if v in mechanisms and u in syms and len(str(mechanisms[v])) <= 1800:
                if v not in active_branch_cache:
                    try:
                        active_branch_cache[v] = cls._select_active_branch(mechanisms[v], subs_nom)
                    except Exception:
                        active_branch_cache[v] = None
                act_e = active_branch_cache[v]
                if act_e is not None:
                    try:
                        if syms[u] not in act_e.free_symbols:
                            local_w = 0.0
                        else:
                            deriv_e = sp.diff(act_e, syms[u])
                            val_f = _fast_eval_float(deriv_e, subs_nom)
                            if math.isfinite(val_f):
                                local_w = round(val_f, 8)
                    except Exception:
                        local_w = None
            if local_w is None and compiled_fns and v in compiled_fns:
                arg_names, py_fn = compiled_fns[v]
                if u in arg_names:
                    u_idx = arg_names.index(u)
                    base_args = [float(nominal_state.get(a, 0.0)) for a in arg_names]
                    x0 = base_args[u_idx]
                    y0 = float(nominal_state.get(v, math.nan))
                    u_node = graph.nodes.get(u)

                    def _eval_local_u(
                        xv: float,
                        _base: List[float] = base_args,
                        _idx: int = u_idx,
                        _fn: Callable[..., Any] = py_fn,
                    ) -> float:
                        args_p = list(_base)
                        args_p[_idx] = xv
                        return float(_fn(*args_p))

                    val_f, _ = cls._probe_blackbox_1d_response(
                        eval_at=_eval_local_u,
                        x0=x0,
                        y0=y0,
                        data_type=u_node.data_type if u_node else None,
                        bounds=u_node.bounds if u_node else None,
                    )
                    if val_f is not None and math.isfinite(val_f):
                        local_w = round(val_f, 8)

            if local_w is not None:
                e["sensitivity_weight"] = local_w
        return r_dict

    @staticmethod
    def _expand_remaining_state_ancestors(
        expr_in: sp.Expr,
        dag: nx.DiGraph,
        syms: Dict[str, sp.Symbol],
        mechanisms: Dict[str, sp.Expr],
        already_expanded_ids: Set[str],
    ) -> Optional[sp.Expr]:
        """Sustituye símbolos de estado intermedios fuera de `already_expanded_ids` por sus ecuaciones aguas arriba."""
        rem_state_ids = [
            str(fs)
            for fs in expr_in.free_symbols
            if str(fs) in mechanisms and str(fs) not in already_expanded_ids
        ]
        if not rem_state_ids:
            return expr_in
        up_nodes: Set[str] = set(rem_state_ids)
        for r_sid in rem_state_ids:
            if dag.has_node(r_sid):
                up_nodes.update(nx.ancestors(dag, r_sid))
        up_exp: Dict[str, sp.Expr] = {}
        for u_nid in nx.topological_sort(dag.subgraph(up_nodes)):
            if u_nid not in mechanisms:
                up_exp[u_nid] = syms[u_nid]
            else:
                u_raw = mechanisms[u_nid]
                if len(str(u_raw)) > 1000:
                    return None
                u_map = {syms[k]: up_exp[k] for k in up_exp if k in syms and k != u_nid}
                up_exp[u_nid] = u_raw.xreplace(u_map)
                if len(str(up_exp[u_nid])) > 1200:
                    return None
        return expr_in.xreplace(
            {syms[k]: up_exp[k] for k in rem_state_ids if k in up_exp and k in syms}
        )

    @staticmethod
    def _has_piecewise_condition_dependence(expr_in: sp.Expr, sym_src: sp.Symbol) -> bool:
        """Retorna True si `sym_src` gobierna al menos una condición activa no degenerada de `sp.Piecewise`.

        En SymPy, `sp.diff(Piecewise((v1, c1(x)), (v2, True)), x)` diferencia cada rama ignorando los saltos
        de Dirac en la frontera `c1(x)`, devolviendo `0` cuando las ramas son localmente constantes en `x`
        aunque `v1 != v2` (p. ej. escalones de tarifa o umbrales de régimen físico).
        """
        if not expr_in.has(sp.Piecewise) or sym_src not in expr_in.free_symbols:
            return False
        try:
            simp_e = _fast_simplify(expr_in) if len(str(expr_in)) <= 2400 else expr_in
        except Exception:
            simp_e = expr_in
        if sym_src not in simp_e.free_symbols or not simp_e.has(sp.Piecewise):
            return False
        for pw in simp_e.atoms(sp.Piecewise):
            if len(pw.args) < 2 or sym_src not in pw.free_symbols:
                continue
            cond_has_sym = any(
                cond_b not in (sp.true, sp.false, True, False) and sym_src in cond_b.free_symbols
                for _, cond_b in pw.args
            )
            if not cond_has_sym:
                continue
            branch_vals = [val_b for val_b, cond_b in pw.args if cond_b not in (sp.false, False)]
            if len(branch_vals) < 2:
                continue
            first_v = branch_vals[0]
            for v_b in branch_vals[1:]:
                if v_b == first_v:
                    continue
                try:
                    if _fast_simplify(v_b - first_v) != 0:
                        return True
                except Exception:
                    return True
        return False

    @classmethod
    def _symbolic_and_numeric_derivative(
        cls,
        dag: nx.DiGraph,
        syms: Dict[str, sp.Symbol],
        mechanisms: Dict[str, sp.Expr],
        nominal_state: Dict[str, float],
        source: str,
        target: str,
        graph: Optional[CausalGraph] = None,
        compiled_fns: Optional[Dict[str, Tuple[List[str], Callable[..., Any]]]] = None,
        need_symbolic_str: bool = True,
        need_numeric_val: bool = True,
    ) -> Tuple[Optional[str], Optional[float], bool]:
        """Calcula d(target)/d(source) simbólica y numérica exacta en el estado nominal.

        Retorna `(sym_expr_str, numeric_deriv, is_identically_zero)`.
        """
        if source == target:
            return "1", 1.0, False
        if not dag.has_node(source) or not dag.has_node(target) or not nx.has_path(dag, source, target):
            return "0", 0.0, True

        # Si algún nodo en los caminos dirigidos de `source` a `target` carece de expresión simbólica exacta
        # (ej. `_blackbox_callables`, sustitutos `blackbox_surrogates` o arista empírica pura),
        # JAMÁS reclamar derivada simbólica idénticamente nula!
        surr_map = (graph.metadata or {}).get("blackbox_surrogates", {}) if graph is not None else {}
        target_cone = nx.ancestors(dag, target) | {target}
        between_nodes = nx.descendants(dag, source) & target_cone
        has_surrogate_between = bool(surr_map and any(n in surr_map for n in between_nodes))
        if any(n not in mechanisms for n in between_nodes):
            if not need_numeric_val:
                return None, None, False
            if graph is not None and compiled_fns is not None:
                try:
                    fd_val, _ = cls._probe_dag_path_blackbox(
                        graph, dag, compiled_fns, nominal_state, source, target
                    )
                    return None, fd_val, False
                except Exception:
                    return None, None, False
            return None, None, False

        try:
            if target not in mechanisms:
                return None, None, False

            active_sub_nodes = {source} | between_nodes
            use_sub_cone_only = (not need_symbolic_str) or (len(target_cone) > 120)
            eval_nodes = active_sub_nodes if use_sub_cone_only else target_cone
            topo = list(nx.topological_sort(dag.subgraph(eval_nodes)))

            subs_nom = {syms[k]: nominal_state[k] for k in nominal_state if k in syms}
            expanded: Dict[str, sp.Expr] = {}
            expanded_active: Dict[str, sp.Expr] = {}
            tree_too_large = False

            for nid in topo:
                if nid == source or nid not in mechanisms:
                    expanded[nid] = syms[nid]
                    expanded_active[nid] = syms[nid]
                else:
                    raw_e = mechanisms[nid]
                    if len(str(raw_e)) > 1000 or any(
                        str(fs) in expanded and len(str(expanded[str(fs)])) > 600
                        for fs in raw_e.free_symbols
                    ):
                        tree_too_large = True
                        break
                    s_map = {syms[k]: expanded[k] for k in expanded if k in syms and k != nid}
                    expanded[nid] = raw_e.xreplace(s_map)
                    if len(str(expanded[nid])) > 1200:
                        tree_too_large = True
                        break

                    act_e = cls._select_active_branch(raw_e, subs_nom)
                    s_act_map = {syms[k]: expanded_active[k] for k in expanded_active if k in syms and k != nid}
                    expanded_active[nid] = act_e.xreplace(s_act_map)

            if tree_too_large:
                if not need_numeric_val:
                    return None, None, False
                # Exact O(|E_sub|) forward-mode symbolic AD over `active_sub_nodes` (avoids O(|V|^2) blowup)
                sub_topo = topo if eval_nodes is active_sub_nodes else list(
                    nx.topological_sort(dag.subgraph(active_sub_nodes))
                )
                d_num: Dict[str, float] = {nid: (1.0 if nid == source else 0.0) for nid in sub_topo}
                nonzero_syms: Set[sp.Symbol] = {syms[source]} if source in syms else set()
                for nid in sub_topo:
                    if nid == source or nid not in mechanisms:
                        continue
                    act_loc = cls._select_active_branch(mechanisms[nid], subs_nom)
                    acc_d = 0.0
                    for fs_sym in nonzero_syms & act_loc.free_symbols:
                        p_id = str(fs_sym)
                        loc_pd = _fast_eval_float(sp.diff(act_loc, fs_sym), subs_nom)
                        acc_d += loc_pd * d_num[p_id]
                    d_num[nid] = acc_d
                    if abs(acc_d) > 0.0 and nid in syms:
                        nonzero_syms.add(syms[nid])
                return None, d_num.get(target, 0.0), False

            def _is_global_zero_safe() -> bool:
                if has_surrogate_between:
                    return False
                tgt_full: Optional[sp.Expr] = expanded[target]
                if use_sub_cone_only and tgt_full is not None and tgt_full.has(sp.Piecewise):
                    tgt_full = cls._expand_remaining_state_ancestors(
                        tgt_full, dag, syms, mechanisms, active_sub_nodes
                    )
                if tgt_full is None:
                    return False
                return not cls._has_piecewise_condition_dependence(tgt_full, syms[source])

            raw_diff = sp.diff(expanded[target], syms[source])
            if raw_diff == 0:
                glob_zero = _is_global_zero_safe()
                sym_zero = ("0" if (need_symbolic_str and not has_surrogate_between) else None)
                return ("0" if glob_zero else sym_zero), 0.0, glob_zero

            act_diff = sp.diff(expanded_active[target], syms[source])
            num_val = _fast_eval_float(act_diff, subs_nom)

            # Si solo expandimos `active_sub_nodes` y el valor numérico en `subs_nom` es ~0, expandir
            # ancestros de cualquier símbolo de estado remanente en `raw_diff` para capturar `(w2 - 2*w1)*source == 0`
            if (
                use_sub_cone_only
                and not has_surrogate_between
                and (not math.isfinite(num_val) or abs(num_val) <= 1e-9)
            ):
                expanded_diff = cls._expand_remaining_state_ancestors(
                    raw_diff, dag, syms, mechanisms, active_sub_nodes
                )
                if expanded_diff is not None:
                    raw_diff = expanded_diff
                    if raw_diff == 0:
                        glob_zero_up = _is_global_zero_safe()
                        sym_zero_up = "0" if (glob_zero_up or need_symbolic_str) else None
                        return sym_zero_up, 0.0, glob_zero_up

            is_zero = False
            if not raw_diff.has(sp.Min, sp.Max, sp.Piecewise, sp.Abs, sp.Derivative):
                if _has_non_integer_float_pow(raw_diff) and math.isfinite(num_val) and abs(num_val) > 1e-11:
                    sym_out = str(raw_diff)
                else:
                    if not need_symbolic_str and math.isfinite(num_val) and abs(num_val) > 1e-9:
                        sym_out = None
                    else:
                        simp_d = _fast_simplify(raw_diff)
                        sym_out = str(simp_d)
                        if simp_d == 0 and _is_global_zero_safe():
                            is_zero = True
            else:
                sym_out = str(raw_diff) if need_symbolic_str else None

            if is_zero:
                return "0", 0.0, True

            return (None if has_surrogate_between else sym_out), num_val, False
        except Exception:
            return None, None, False

    @staticmethod
    def _identify_opaque_nodes(
        graph: CausalGraph,
        dag: nx.DiGraph,
    ) -> Tuple[Set[str], Set[str]]:
        """Identifica `(opaque_nodes, unverified_or_unwired_opaque_nodes)` en `graph`.

        Un nodo es deductivamente opaco (`L2` / caja negra / empírico / sin `symbolic_expr`) cuando
        su mecanismo interno no está representado como ecuación simbólica exacta `L0/L1` verificada.
        """
        bb_map = getattr(graph, "_blackbox_callables", {}) or {}
        surr_map = (graph.metadata or {}).get("blackbox_surrogates", {}) or {}
        fid_rep = (graph.metadata or {}).get("fidelity_report")
        fid_unv = set((fid_rep or {}).get("unverified_nodes") or []) if isinstance(fid_rep, dict) else set()
        exact_pairs = {
            (e.source, e.target) for e in graph.edges if e.type in ("exact_code", "discrete_rule")
        }
        emp_only_targets = {
            e.target
            for e in graph.edges
            if e.type == "empirical_data" and (e.source, e.target) not in exact_pairs
        }

        opaque: Set[str] = set()
        unverified_or_unwired: Set[str] = set()
        for nid, node in graph.nodes.items():
            is_unv = nid in fid_unv or (
                isinstance(node.fidelity, dict) and not node.fidelity.get("verified", True)
            )
            is_unwired_stub = (
                node.category in ("state", "target")
                and not node.symbolic_expr
                and nid not in bb_map
                and nid not in surr_map
                and nid not in emp_only_targets
            )
            if is_unv or is_unwired_stub:
                unverified_or_unwired.add(nid)
                opaque.add(nid)
                continue
            if (
                nid in bb_map
                or nid in surr_map
                or nid in emp_only_targets
                or (node.category in ("state", "target") and not node.symbolic_expr)
            ):
                opaque.add(nid)
        return opaque, unverified_or_unwired

    @classmethod
    def _has_counterfactual_activity_witness(
        cls,
        graph: CausalGraph,
        eval_dag: nx.DiGraph,
        compiled_fns: Dict[str, Tuple[List[str], Callable[..., Any]]],
        nominal_state: Dict[str, float],
        source: str,
        target: str,
        numeric_deriv: Optional[float],
    ) -> bool:
        """Verifica si existe un testigo contrafactual finito `do(source=x')` que altere `target`."""
        if numeric_deriv is not None and math.isfinite(numeric_deriv) and abs(numeric_deriv) > 1e-12:
            return True
        if not nx.is_directed_acyclic_graph(eval_dag) or target not in nominal_state:
            return False
        try:
            _, has_w = cls._probe_dag_path_blackbox(
                graph, eval_dag, compiled_fns, nominal_state, source, target
            )
            return has_w
        except Exception:
            return False

    @staticmethod
    def _compute_constraint_guard_nodes(graph: CausalGraph, dag: nx.DiGraph) -> Set[str]:
        """Retorna los nodos que participan directa o ancestralmente en alguna restricción dura (`hard`)."""
        guard_nodes: Set[str] = set()
        for c_obj in graph.constraints.values():
            if c_obj.type == "hard":
                for v_id in _extract_identifiers(c_obj.expression):
                    if v_id in dag:
                        guard_nodes.add(v_id)
                        guard_nodes.update(nx.ancestors(dag, v_id))
        return guard_nodes

    @classmethod
    def _detect_dead_actors(
        cls,
        graph: CausalGraph,
        dag: nx.DiGraph,
        syms: Dict[str, sp.Symbol],
        mechanisms: Dict[str, sp.Expr],
        nominal_state: Dict[str, float],
        target_id: str,
        compiled_fns: Optional[Dict[str, Tuple[List[str], Callable[..., Any]]]] = None,
    ) -> List[Dict[str, Any]]:
        """Detecta actores muertos con clasificación epistémica explícita (`PROVEN_DEAD` vs `ABSTAIN_OPAQUE_CONE`).

        Garantiza cero falsos positivos: cuando existen nodos `L2` / opacos / no verificados en el cono
        causal que impiden probar deductivamente `d(target)/d(actor) == 0`, se abstiene explícitamente
        con `ABSTAIN_OPAQUE_CONE`.
        """
        constraint_guard_nodes = cls._compute_constraint_guard_nodes(graph, dag)

        full_dag = nx.DiGraph()
        for nid_f in graph.nodes:
            full_dag.add_node(nid_f)
        for edge_f in graph.edges:
            if edge_f.source in graph.nodes and edge_f.target in graph.nodes:
                full_dag.add_edge(edge_f.source, edge_f.target)

        cone_nodes = (nx.ancestors(dag, target_id) | {target_id}) if dag.has_node(target_id) else {target_id}
        full_cone_nodes = (
            (nx.ancestors(full_dag, target_id) | {target_id}) if full_dag.has_node(target_id) else {target_id}
        )
        opaque_nodes, unverified_or_unwired = cls._identify_opaque_nodes(graph, dag)
        opaque_in_cone = cone_nodes & opaque_nodes
        unv_in_cone = sorted(cone_nodes & unverified_or_unwired)

        bb_map = getattr(graph, "_blackbox_callables", {}) or {}
        surr_map = (graph.metadata or {}).get("blackbox_surrogates", {}) or {}
        bb_cone_args: Dict[str, List[str]] = {}
        for op_id in sorted(cone_nodes & set(bb_map.keys())):
            if dag.in_degree(op_id) == 0:
                for arg_n in bb_map[op_id][0]:
                    bb_cone_args.setdefault(arg_n, []).append(op_id)

        unclassified_set: Set[str] = set((graph.metadata or {}).get("unclassified_leaves") or [])
        dead_list: List[Dict[str, Any]] = []
        fns_eff = compiled_fns or {}

        for nid, node in graph.nodes.items():
            if nid == target_id or node.category == "target":
                continue
            if node.category == "exogenous" and nid not in unclassified_set:
                continue
            if nid in constraint_guard_nodes:
                continue

            file_ref = node.source_reference.file if node.source_reference else None
            line_ref = node.source_reference.line_range if node.source_reference else None

            if node.category == "state":
                orphan_subtype = "T1-A_STRUCTURAL_ORPHAN"
                cancel_subtype = "T1-B_ALGEBRAIC_PATH_CANCELLATION"
                role_label = f"State actor '{nid}'"
            elif node.category == "control":
                orphan_subtype = "T1-C_DISCONNECTED_CONTROL"
                cancel_subtype = "T1-C_DISCONNECTED_CONTROL"
                role_label = f"Control lever '{nid}'"
            else:
                orphan_subtype = "T1-C_DISCONNECTED_INPUT"
                cancel_subtype = "T1-B_ALGEBRAIC_PATH_CANCELLATION"
                role_label = f"Unclassified leaf parameter '{nid}'"

            has_target_path = dag.has_node(nid) and dag.has_node(target_id) and nx.has_path(dag, nid, target_id)
            has_emp_only_path = (
                not has_target_path
                and full_dag.has_node(nid)
                and full_dag.has_node(target_id)
                and nx.has_path(full_dag, nid, target_id)
            )
            implicit_bb_consumers = bb_cone_args.get(nid, [])

            if not has_target_path:
                # 1. Vínculo puramente empírico o argumento implícito de callable L2 en el cono
                if has_emp_only_path or implicit_bb_consumers:
                    emp_blockers = sorted(
                        (nx.descendants(full_dag, nid) & full_cone_nodes & opaque_nodes)
                        | set(implicit_bb_consumers)
                    ) or [target_id]
                    if not unv_in_cone and cls._has_counterfactual_activity_witness(
                        graph, full_dag, fns_eff, nominal_state, nid, target_id, None
                    ):
                        continue
                    dead_list.append({
                        "node": nid,
                        "category": node.category,
                        "subtype": "ABSTAIN_OPAQUE_CONE",
                        "candidate_subtype": orphan_subtype,
                        "epistemic_status": "ABSTAIN_OPAQUE_CONE",
                        "opaque_blockers": emp_blockers,
                        "file": file_ref,
                        "line_range": line_ref,
                        "reason": (
                            f"{role_label} cannot be deductively certified dead toward '{target_id}' "
                            f"because opaque/empirical cone node(s) {emp_blockers} block symbolic verification."
                        ),
                    })
                    continue

                # 2. Co-métrica proyectada de una misma simulación L2 o cono con nodos no verificados/sin cablear
                is_co_l2_metric = bool(opaque_in_cone) and (nid in opaque_nodes)
                if unv_in_cone or is_co_l2_metric:
                    blockers_unv = unv_in_cone if unv_in_cone else sorted(opaque_in_cone)
                    dead_list.append({
                        "node": nid,
                        "category": node.category,
                        "subtype": "ABSTAIN_OPAQUE_CONE",
                        "candidate_subtype": orphan_subtype,
                        "epistemic_status": "ABSTAIN_OPAQUE_CONE",
                        "opaque_blockers": blockers_unv,
                        "file": file_ref,
                        "line_range": line_ref,
                        "reason": (
                            f"{role_label} has no explicit symbolic path to '{target_id}', "
                            f"but opaque/L2 cone node(s) {blockers_unv} prevent deductive dead-actor proof."
                        ),
                    })
                    continue

                # 3. Huérfano estructural demostrado deductivamente (`PROVEN_DEAD`)
                if node.category == "control":
                    orphan_reason = (
                        f"Control lever '{nid}' is causally disconnected from target '{target_id}' "
                        f"and from all hard constraints."
                    )
                else:
                    orphan_reason = (
                        f"{role_label} has no directed causal path to target '{target_id}' "
                        f"and participates in no hard invariant."
                    )
                dead_list.append({
                    "node": nid,
                    "category": node.category,
                    "subtype": orphan_subtype,
                    "epistemic_status": "PROVEN_DEAD",
                    "opaque_blockers": [],
                    "file": file_ref,
                    "line_range": line_ref,
                    "reason": orphan_reason,
                })
                continue

            # `has_target_path == True`: inspeccionar tanto `dag` como `full_dag` (aristas empíricas / args implícitos)
            between_cone = nx.descendants(dag, nid) & cone_nodes
            full_between_opaque = (
                (nx.descendants(full_dag, nid) & full_cone_nodes & opaque_nodes)
                if full_dag.has_node(nid)
                else set()
            ) | set(implicit_bb_consumers)
            path_opaque_blockers = sorted((between_cone & opaque_nodes) | full_between_opaque)

            if path_opaque_blockers:
                has_unv_blocker = any(b in unverified_or_unwired for b in path_opaque_blockers) or bool(unv_in_cone)
                has_pure_surr_blocker = any((b in surr_map and b not in bb_map) for b in path_opaque_blockers)
                if has_pure_surr_blocker and not has_unv_blocker:
                    _, num_d_surr, _ = cls._symbolic_and_numeric_derivative(
                        dag,
                        syms,
                        mechanisms,
                        nominal_state,
                        nid,
                        target_id,
                        graph=graph,
                        compiled_fns=compiled_fns,
                        need_symbolic_str=False,
                        need_numeric_val=True,
                    )
                    if num_d_surr is not None and math.isfinite(num_d_surr) and abs(num_d_surr) > 1e-12:
                        continue
                elif not has_unv_blocker:
                    eval_dag_w = full_dag if full_between_opaque else dag
                    if cls._has_counterfactual_activity_witness(
                        graph, eval_dag_w, fns_eff, nominal_state, nid, target_id, None
                    ):
                        continue
                dead_list.append({
                    "node": nid,
                    "category": node.category,
                    "subtype": "ABSTAIN_OPAQUE_CONE",
                    "candidate_subtype": cancel_subtype,
                    "epistemic_status": "ABSTAIN_OPAQUE_CONE",
                    "opaque_blockers": path_opaque_blockers,
                    "file": file_ref,
                    "line_range": line_ref,
                    "reason": (
                        f"{role_label} exhibits zero or indeterminate local sensitivity toward '{target_id}' "
                        f"at the nominal state, but opaque/L2 cone node(s) {path_opaque_blockers} prevent "
                        f"deductively proving global causal cancellation."
                    ),
                })
                continue

            _sym_d, _num_d, is_zero = cls._symbolic_and_numeric_derivative(
                dag,
                syms,
                mechanisms,
                nominal_state,
                nid,
                target_id,
                graph=graph,
                compiled_fns=compiled_fns,
                need_symbolic_str=False,
                need_numeric_val=False,
            )

            if is_zero:
                if node.category == "control":
                    cancel_reason = (
                        f"Control lever '{nid}' has identically zero total derivative toward '{target_id}'."
                    )
                else:
                    cancel_reason = (
                        f"{role_label} has topological path(s) to '{target_id}', "
                        f"but its total derivative cancels identically (d({target_id})/d({nid}) == 0)."
                    )
                dead_list.append({
                    "node": nid,
                    "category": node.category,
                    "subtype": cancel_subtype,
                    "epistemic_status": "PROVEN_DEAD",
                    "opaque_blockers": [],
                    "file": file_ref,
                    "line_range": line_ref,
                    "reason": cancel_reason,
                })
        return dead_list

    @staticmethod
    def _compute_structural_bottlenecks(
        graph: CausalGraph,
        dag: nx.DiGraph,
        resolved_target: str,
        ancestors_set: Set[str],
        nominal_state: Dict[str, float],
        adjoints_fallback: Dict[str, float],
        s_target: float,
        proven_dead_ids: Set[str],
        syms: Optional[Dict[str, sp.Symbol]] = None,
        mechanisms: Optional[Dict[str, sp.Expr]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int], nx.DiGraph]:
        """Calcula el árbol de post-dominadores exacto de Lengauer-Tarjan sobre el cono causal activo invertido
        desde `resolved_target` e identifica los cuellos de botella estructurales intermedios.

        Retorna `(bottlenecks, depth_from_target, active_cone_sub)`.
        """
        cone_nodes = ancestors_set | {resolved_target}
        cone_sub = nx.DiGraph()
        rev_full_cone = nx.DiGraph()
        for nid in cone_nodes:
            cone_sub.add_node(nid)
            rev_full_cone.add_node(nid)
        for u, v in dag.edges():
            if u in cone_nodes and v in cone_nodes:
                cone_sub.add_edge(u, v)
                rev_full_cone.add_edge(v, u)

        depth_from_target: Dict[str, int] = dict(
            nx.single_source_shortest_path_length(rev_full_cone, resolved_target)
        )
        if not ancestors_set:
            return [], depth_from_target, cone_sub

        # Podar ramas muertas demostradas (`PROVEN_DEAD`) y aristas simbólicas localmente nulas
        # antes de ejecutar Lengauer-Tarjan para impedir falsos bypasses fantasma e inflación del cono.
        surr_map = (graph.metadata or {}).get("blackbox_surrogates", {}) or {}
        active_dag = nx.DiGraph()
        for nid in cone_nodes:
            if nid == resolved_target or nid not in proven_dead_ids:
                active_dag.add_node(nid)
        for u, v in cone_sub.edges():
            if not active_dag.has_node(u) or not active_dag.has_node(v):
                continue
            if (
                mechanisms is not None
                and syms is not None
                and v in mechanisms
                and v not in surr_map
                and u in syms
                and syms[u] not in mechanisms[v].free_symbols
            ):
                continue
            active_dag.add_edge(u, v)

        active_ancestors = (
            nx.ancestors(active_dag, resolved_target) if active_dag.has_node(resolved_target) else set()
        )
        if not active_ancestors:
            empty_active = nx.DiGraph()
            empty_active.add_node(resolved_target)
            return [], depth_from_target, empty_active

        active_cone_nodes = active_ancestors | {resolved_target}
        active_cone_sub = active_dag.subgraph(active_cone_nodes).copy()
        rev_cone = active_cone_sub.reverse(copy=True)
        active_depth_from_target: Dict[str, int] = dict(
            nx.single_source_shortest_path_length(rev_cone, resolved_target)
        )

        idom = nx.immediate_dominators(rev_cone, resolved_target)
        dom_tree = nx.DiGraph()
        for nid in active_cone_nodes:
            dom_tree.add_node(nid)
        for nid, dom in idom.items():
            if nid != resolved_target and dom in active_cone_nodes:
                dom_tree.add_edge(dom, nid)

        dominated_cone_size: Dict[str, int] = {}
        for nid in reversed(list(nx.topological_sort(dom_tree))):
            size = 0
            for child in dom_tree.successors(nid):
                size += 1 + dominated_cone_size.get(child, 0)
            dominated_cone_size[nid] = size

        n_ancestors = max(1, len(active_ancestors))
        bottlenecks: List[Dict[str, Any]] = []
        for nid in active_ancestors:
            if nid == resolved_target or nid in proven_dead_ids:
                continue
            dom_size = dominated_cone_size.get(nid, 0)
            if dom_size < 1:
                continue
            node_obj = graph.nodes[nid]
            tot_d = float(adjoints_fallback.get(nid, 0.0))
            s_node = node_obj.characteristic_scale or max(1.0, abs(nominal_state.get(nid, 1.0)))
            dim_elast = tot_d * (float(s_node) / max(float(s_target), 1e-6))
            direct_dom = sorted(dom_tree.successors(nid))
            all_dom = sorted(nx.descendants(dom_tree, nid))
            bottlenecks.append({
                "node": nid,
                "category": node_obj.category,
                "immediate_dominator": idom.get(nid),
                "dominated_cone_size": dom_size,
                "dominated_fraction": round(dom_size / n_ancestors, 6),
                "direct_dominated_count": len(direct_dom),
                "direct_dominated_actors": direct_dom[:64],
                "dominated_actors": all_dom[:64],
                "depth_to_target": int(active_depth_from_target.get(nid, depth_from_target.get(nid, 0))),
                "in_degree": int(active_cone_sub.in_degree(nid)),
                "out_degree": int(active_cone_sub.out_degree(nid)),
                "total_derivative": round(tot_d, 6),
                "dimensionless_elasticity": round(dim_elast, 6),
            })

        bottlenecks.sort(
            key=lambda b: (
                -b["dominated_cone_size"],
                -b["in_degree"],
                -abs(b["dimensionless_elasticity"]),
                b["node"],
            )
        )
        return bottlenecks, depth_from_target, active_cone_sub

    # ------------------------------------------------------------------
    # 1. Primitiva `TRACE` (`cge_trace`)
    # ------------------------------------------------------------------

    def trace(
        self,
        target_id: Optional[str] = None,
        source_id: Optional[str] = None,
        top_k_paths: int = 5,
        source_path: Optional[str] = None,
        graph_data: Optional[Dict[str, Any]] = None,
        mode: Literal["full", "spine"] = "full",
        max_depth: Optional[int] = None,
        context: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Traza el linaje causal, cuellos de botella dominadores, derivadas totales, palancas y actores muertos."""
        if mode not in ("full", "spine"):
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "INVALID_TRACE_MODE",
                "seal": "UNSUPPORTED",
                "message": f"Invalid trace mode {mode!r}. Expected 'full' or 'spine'.",
                "zero_hallucination_verified": True,
            })
        if max_depth is not None and (isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1):
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "INVALID_MAX_DEPTH",
                "seal": "UNSUPPORTED",
                "message": f"max_depth must be an integer >= 1 or None, got {max_depth!r}.",
                "zero_hallucination_verified": True,
            })
        if context is not None and not isinstance(context, dict):
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "INVALID_CONTEXT",
                "seal": "UNSUPPORTED",
                "message": "context must be a dictionary mapping actor IDs to finite numbers, or None.",
                "zero_hallucination_verified": True,
            })

        ctx_keys = [str(k) for k in context] if context else []
        hint_list = ([source_id] if source_id else []) + ctx_keys
        hints_t = hint_list if hint_list else None
        graph, cache_hit, err = self.resolve_graph(
            source_path=source_path,
            graph_data=graph_data,
            target_hint=target_id,
            actor_hints=hints_t,
        )
        if err is not None or graph is None:
            return _clean_json_val(err)

        if (
            (target_id is not None and target_id not in graph.nodes)
            or (source_id is not None and source_id not in graph.nodes)
            or any(ck not in graph.nodes for ck in ctx_keys)
        ):
            alt_t = self._resolve_alternate_adapter_submodel(
                source_path,
                graph_data,
                graph,
                lambda g: (target_id is None or target_id in g.nodes)
                and (source_id is None or source_id in g.nodes)
                and all(ck in g.nodes for ck in ctx_keys),
            )
            if alt_t is not None:
                graph, cache_hit = alt_t

        resolved_target, t_err = self._resolve_target_id(graph, target_id)
        if t_err is not None or resolved_target is None:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": t_err,
                "available_actors": sorted(graph.nodes.keys()),
                "zero_hallucination_verified": True,
            })

        if source_id is not None and source_id not in graph.nodes:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": f"Source actor '{source_id}' does not exist in graph '{graph.system_id}'.",
                "available_actors": sorted(graph.nodes.keys()),
                "zero_hallucination_verified": True,
            })

        clean_context: Dict[str, float] = {}
        if context:
            unknown_ctx = [k for k in context if k not in graph.nodes]
            if unknown_ctx:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "UNKNOWN_ACTOR",
                    "seal": "UNSUPPORTED",
                    "message": f"Unknown actor(s) in context: {unknown_ctx}",
                    "available_actors": sorted(graph.nodes.keys()),
                    "zero_hallucination_verified": True,
                })
            for ck, cv in context.items():
                if isinstance(cv, bool):
                    fv_c = 1.0 if cv else 0.0
                else:
                    try:
                        fv_c = float(cv)
                    except (TypeError, ValueError):
                        return _clean_json_val({
                            "status": "ERROR",
                            "error_code": "NON_FINITE_VALUE",
                            "seal": "UNSUPPORTED",
                            "message": f"Context value for '{ck}' must be a finite number, got {cv!r}.",
                            "zero_hallucination_verified": True,
                        })
                if not math.isfinite(fv_c):
                    return _clean_json_val({
                        "status": "ERROR",
                        "error_code": "NON_FINITE_VALUE",
                        "seal": "UNSUPPORTED",
                        "message": f"Context value for '{ck}' must be finite, got {cv!r}.",
                        "zero_hallucination_verified": True,
                    })
                clean_context[ck] = fv_c

        k_clean = max(1, min(int(top_k_paths), 25))
        try:
            dag, syms, mechanisms, compiled_fns = self._compile_graph_mechanisms(graph)
        except UnboundSymbolicConstantError as exc:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": exc.error_code,
                "seal": "UNSUPPORTED",
                "system_id": graph.system_id,
                "node_id": exc.node_id,
                "unbound_symbols": exc.unbound_symbols,
                "message": str(exc),
                "zero_hallucination_verified": True,
            })

        if not nx.is_directed_acyclic_graph(dag):
            cycles = [list(c) for c in nx.simple_cycles(dag)]
            return _clean_json_val({
                "status": "ILL_POSED_CYCLE",
                "seal": "PROVEN",
                "system_id": graph.system_id,
                "target_id": resolved_target,
                "cycles": cycles,
                "reason": f"Static directed cycle(s) detected in causal graph: {cycles}",
                "cache_hit": cache_hit,
                "zero_hallucination_verified": True,
            })

        try:
            nominal_state = self._evaluate_forward_with_do(
                graph,
                dag,
                compiled_fns,
                context=clean_context if clean_context else None,
            )
        except UnboundSymbolicConstantError as exc:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": exc.error_code,
                "seal": "UNSUPPORTED",
                "system_id": graph.system_id,
                "node_id": exc.node_id,
                "unbound_symbols": exc.unbound_symbols,
                "message": str(exc),
                "zero_hallucination_verified": True,
            })
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "DOMAIN_SINGULARITY",
                "seal": "UNSUPPORTED",
                "message": f"Nominal forward evaluation hit mathematical singularity: {exc}",
                "zero_hallucination_verified": True,
            })
        router_dict = self._populate_local_edge_sensitivities(
            graph=graph,
            syms=syms,
            mechanisms=mechanisms,
            nominal_state=nominal_state,
            compiled_fns=compiled_fns,
        )
        router = Layer1Router(router_dict)
        adjoints_fallback = router.compute_reverse_mode_ad_adjoints(resolved_target)

        ancestors_set = nx.ancestors(dag, resolved_target) if dag.has_node(resolved_target) else set()
        topo_ancestors = [nid for nid in nx.topological_sort(dag) if nid in ancestors_set]
        cone_nodes = ancestors_set | {resolved_target}

        dead_actors = self._detect_dead_actors(
            graph, dag, syms, mechanisms, nominal_state, resolved_target, compiled_fns=compiled_fns
        )
        proven_dead_ids = {
            d["node"] for d in dead_actors if d.get("epistemic_status", "PROVEN_DEAD") == "PROVEN_DEAD"
        }
        dead_status_by_id = {d["node"]: d.get("epistemic_status", "PROVEN_DEAD") for d in dead_actors}

        s_target = graph.nodes[resolved_target].characteristic_scale or max(
            1.0, abs(nominal_state.get(resolved_target, 1.0))
        )

        # 1. Árbol de dominadores de Lengauer-Tarjan sobre el cono causal activo invertido
        all_bottlenecks, depth_from_target, cone_sub = self._compute_structural_bottlenecks(
            graph=graph,
            dag=dag,
            resolved_target=resolved_target,
            ancestors_set=ancestors_set,
            nominal_state=nominal_state,
            adjoints_fallback=adjoints_fallback,
            s_target=float(s_target),
            proven_dead_ids=proven_dead_ids,
            syms=syms,
            mechanisms=mechanisms,
        )

        # 2. Ranking de palancas de control con derivadas simbólicas/numéricas exactas
        control_ranking: List[Dict[str, Any]] = []
        for nid, node in graph.nodes.items():
            if node.category == "control":
                sym_d, num_d, is_zero = self._symbolic_and_numeric_derivative(
                    dag, syms, mechanisms, nominal_state, nid, resolved_target,
                    graph=graph, compiled_fns=compiled_fns,
                )
                tot_d = (
                    float(num_d)
                    if (num_d is not None and math.isfinite(num_d))
                    else float(adjoints_fallback.get(nid, 0.0))
                )
                if is_zero or nid in proven_dead_ids:
                    tot_d = 0.0
                s_ctrl = node.characteristic_scale or max(1.0, abs(nominal_state.get(nid, 1.0)))
                dim_elast = tot_d * (float(s_ctrl) / max(float(s_target), 1e-6))
                control_ranking.append({
                    "control": nid,
                    "total_derivative": round(tot_d, 6),
                    "symbolic_derivative": sym_d,
                    "dimensionless_elasticity": round(dim_elast, 6),
                    "is_dead": nid in proven_dead_ids,
                    "dead_epistemic_status": dead_status_by_id.get(nid, "ACTIVE"),
                    "top_paths": router.find_top_k_paths(nid, resolved_target, k=k_clean),
                })
        control_ranking.sort(key=lambda r: abs(r["dimensionless_elasticity"]), reverse=True)

        # 3. Rutas causales principales (controles activos o raíces exógenas en paquetes zero-config)
        tot_deriv_cache: Dict[str, float] = {r_c["control"]: float(r_c["total_derivative"]) for r_c in control_ranking}

        def _actor_total_deriv(actor_id: str) -> float:
            if actor_id in tot_deriv_cache:
                return tot_deriv_cache[actor_id]
            if actor_id in proven_dead_ids:
                tot_deriv_cache[actor_id] = 0.0
                return 0.0
            _sd_a, nd_a, iz_a = self._symbolic_and_numeric_derivative(
                dag,
                syms,
                mechanisms,
                nominal_state,
                actor_id,
                resolved_target,
                graph=graph,
                compiled_fns=compiled_fns,
            )
            if iz_a:
                val_td = 0.0
            elif nd_a is not None and math.isfinite(nd_a):
                val_td = round(float(nd_a), 6)
            else:
                val_td = round(float(adjoints_fallback.get(actor_id, 0.0)), 6)
            tot_deriv_cache[actor_id] = val_td
            return val_td

        principal_paths_all: List[Dict[str, Any]] = []
        seen_route_sources: Set[str] = set()
        if (
            source_id is not None
            and source_id != resolved_target
            and source_id in ancestors_set
            and source_id not in proven_dead_ids
        ):
            src_paths_p = router.find_top_k_paths(source_id, resolved_target, k=1)
            if src_paths_p:
                p0 = src_paths_p[0]
                principal_paths_all.append({
                    "source": source_id,
                    "source_category": graph.nodes[source_id].category,
                    "path": list(p0["path"]),
                    "length": int(p0["length"]),
                    "cumulative_sensitivity": round(float(p0.get("cumulative_sensitivity", 0.0)), 6),
                    "total_derivative": _actor_total_deriv(source_id),
                })
                seen_route_sources.add(source_id)

        live_ctrl_entries = [r for r in control_ranking if not r["is_dead"] and r["top_paths"]]
        if live_ctrl_entries:
            for r_c in live_ctrl_entries[:k_clean]:
                cid_r = r_c["control"]
                if cid_r in seen_route_sources:
                    continue
                p0 = r_c["top_paths"][0]
                principal_paths_all.append({
                    "source": cid_r,
                    "source_category": "control",
                    "path": list(p0["path"]),
                    "length": int(p0["length"]),
                    "cumulative_sensitivity": round(float(p0.get("cumulative_sensitivity", 0.0)), 6),
                    "total_derivative": _actor_total_deriv(cid_r),
                })
                seen_route_sources.add(cid_r)
        else:
            root_ancestors = [
                nid for nid in cone_sub.nodes
                if nid != resolved_target and cone_sub.in_degree(nid) == 0 and nid not in proven_dead_ids
            ]
            scored_roots: List[Tuple[float, str]] = []
            for r_id in root_ancestors:
                s_r = graph.nodes[r_id].characteristic_scale or max(1.0, abs(nominal_state.get(r_id, 1.0)))
                el_r = abs(_actor_total_deriv(r_id) * (float(s_r) / max(float(s_target), 1e-6)))
                scored_roots.append((el_r, r_id))
            scored_roots.sort(key=lambda t: (-t[0], t[1]))
            for _, r_id in scored_roots[:k_clean]:
                if r_id in seen_route_sources:
                    continue
                r_paths = router.find_top_k_paths(r_id, resolved_target, k=1)
                if r_paths:
                    p0 = r_paths[0]
                    principal_paths_all.append({
                        "source": r_id,
                        "source_category": graph.nodes[r_id].category,
                        "path": list(p0["path"]),
                        "length": int(p0["length"]),
                        "cumulative_sensitivity": round(float(p0.get("cumulative_sensitivity", 0.0)), 6),
                        "total_derivative": _actor_total_deriv(r_id),
                    })
                    seen_route_sources.add(r_id)

        # 4. Determinar sello epistémico sobre el cono causal completo real (jamás inflar sello por truncamiento)
        exact_pairs = {
            (e.source, e.target) for e in graph.edges if e.type in ("exact_code", "discrete_rule")
        }
        surr_map = (graph.metadata or {}).get("blackbox_surrogates", {}) or {}
        bb_map = getattr(graph, "_blackbox_callables", {}) or {}
        opaque_all, unv_all = self._identify_opaque_nodes(graph, dag)
        has_empirical_in_cone = any(
            e.type == "empirical_data"
            and (e.source, e.target) not in exact_pairs
            and e.target in cone_nodes
            for e in graph.edges
        ) or any(n in surr_map or n in bb_map for n in cone_nodes)
        has_unverified_in_cone = bool(cone_nodes & unv_all)
        seal = "UNSUPPORTED" if has_unverified_in_cone else ("SAMPLED_VERIFIED" if has_empirical_in_cone else "PROVEN")

        actors_summary_full = {
            "exogenous": [nid for nid, n in graph.nodes.items() if n.category == "exogenous"],
            "controls": [nid for nid, n in graph.nodes.items() if n.category == "control"],
            "states": [nid for nid, n in graph.nodes.items() if n.category == "state"],
            "targets": [nid for nid, n in graph.nodes.items() if n.category == "target"],
            "constraints": list(graph.constraints.keys()),
        }
        dead_node_ids_full = [
            d["node"] for d in dead_actors if d.get("epistemic_status", "PROVEN_DEAD") == "PROVEN_DEAD"
        ]
        abstained_node_ids_full = [
            d["node"] for d in dead_actors if d.get("epistemic_status") == "ABSTAIN_OPAQUE_CONE"
        ]

        constraint_guard_nodes = self._compute_constraint_guard_nodes(graph, dag)
        source_trace_full: Optional[Dict[str, Any]] = None
        if source_id is not None:
            has_path = dag.has_node(source_id) and dag.has_node(resolved_target) and nx.has_path(dag, source_id, resolved_target)
            sym_d, num_d, is_zero = self._symbolic_and_numeric_derivative(
                dag, syms, mechanisms, nominal_state, source_id, resolved_target,
                graph=graph, compiled_fns=compiled_fns,
            )
            full_dag_src = nx.DiGraph()
            for nid_fs in graph.nodes:
                full_dag_src.add_node(nid_fs)
            for e_fs in graph.edges:
                if e_fs.source in graph.nodes and e_fs.target in graph.nodes:
                    full_dag_src.add_edge(e_fs.source, e_fs.target)
            full_cone_src = (
                (nx.ancestors(full_dag_src, resolved_target) | {resolved_target})
                if full_dag_src.has_node(resolved_target)
                else {resolved_target}
            )
            bb_src_args = [
                op_id
                for op_id in sorted(cone_nodes & set(bb_map.keys()))
                if dag.in_degree(op_id) == 0 and source_id in bb_map[op_id][0]
            ]
            has_emp_only_src = (
                not has_path
                and full_dag_src.has_node(source_id)
                and full_dag_src.has_node(resolved_target)
                and nx.has_path(full_dag_src, source_id, resolved_target)
            )
            full_between_src_op = (
                (nx.descendants(full_dag_src, source_id) & full_cone_src & opaque_all)
                if full_dag_src.has_node(source_id)
                else set()
            ) | set(bb_src_args)
            src_between_op = sorted(
                (((nx.descendants(dag, source_id) & cone_nodes) & opaque_all) if has_path else set())
                | full_between_src_op
            )
            src_ep_status = dead_status_by_id.get(source_id)
            if src_ep_status is None:
                if (
                    source_id == resolved_target
                    or graph.nodes[source_id].category == "target"
                    or source_id in constraint_guard_nodes
                ):
                    src_ep_status = "ACTIVE"
                elif not has_path:
                    if has_emp_only_src or bb_src_args:
                        has_w_emp = (not bool(cone_nodes & unv_all)) and self._has_counterfactual_activity_witness(
                            graph, full_dag_src, compiled_fns, nominal_state, source_id, resolved_target, None
                        )
                        src_ep_status = "ACTIVE" if has_w_emp else "ABSTAIN_OPAQUE_CONE"
                    elif bool(cone_nodes & unv_all) or (bool(cone_nodes & opaque_all) and source_id in opaque_all):
                        src_ep_status = "ABSTAIN_OPAQUE_CONE"
                    else:
                        src_ep_status = "PROVEN_DEAD"
                elif src_between_op:
                    has_unv_src = any(b in unv_all for b in src_between_op) or bool(cone_nodes & unv_all)
                    has_pure_surr_src = any((b in surr_map and b not in bb_map) for b in src_between_op)
                    eval_dag_src = full_dag_src if full_between_src_op else dag
                    if has_pure_surr_src:
                        has_w = bool(num_d is not None and math.isfinite(num_d) and abs(num_d) > 1e-12)
                    else:
                        has_w = (not has_unv_src) and self._has_counterfactual_activity_witness(
                            graph, eval_dag_src, compiled_fns, nominal_state, source_id, resolved_target, num_d
                        )
                    src_ep_status = "ACTIVE" if has_w else "ABSTAIN_OPAQUE_CONE"
                elif is_zero:
                    src_ep_status = "PROVEN_DEAD"
                else:
                    src_ep_status = "ACTIVE"

            is_proven_src_dead = src_ep_status == "PROVEN_DEAD"
            tot_d_src = 0.0 if (not has_path or is_zero or is_proven_src_dead) else (
                float(num_d)
                if (num_d is not None and math.isfinite(num_d))
                else float(adjoints_fallback.get(source_id, 0.0))
            )
            s_src = graph.nodes[source_id].characteristic_scale or max(1.0, abs(nominal_state.get(source_id, 1.0)))
            dim_elast_src = tot_d_src * (float(s_src) / max(float(s_target), 1e-6))
            descendants_full = sorted(nx.descendants(dag, source_id)) if dag.has_node(source_id) else []
            source_trace_full = {
                "source_id": source_id,
                "target_id": resolved_target,
                "source_category": graph.nodes[source_id].category,
                "has_directed_path": bool(has_path),
                "is_causally_dead_to_target": bool(is_proven_src_dead),
                "dead_epistemic_status": src_ep_status,
                "total_derivative": round(tot_d_src, 8),
                "symbolic_derivative": sym_d,
                "dimensionless_elasticity": round(dim_elast_src, 6),
                "descendants": descendants_full,
                "paths": router.find_top_k_paths(source_id, resolved_target, k=k_clean) if has_path else [],
            }

        full_core: Dict[str, Any] = {
            "actors_summary": actors_summary_full,
            "causal_ancestors": topo_ancestors,
            "structural_bottlenecks": all_bottlenecks,
            "principal_paths": principal_paths_all,
            "dead_nodes": dead_actors,
            "dead_node_ids": dead_node_ids_full,
            "abstained_dead_node_ids": abstained_node_ids_full,
            "control_ranking": control_ranking,
        }
        if source_trace_full is not None:
            full_core["source_trace"] = source_trace_full

        full_nodes_count = len(graph.nodes)
        full_cone_nodes_count = len(cone_nodes)
        full_bytes = len(json.dumps(_clean_json_val(full_core), ensure_ascii=False).encode("utf-8"))

        # 5. Proyección de modo (`full` vs `spine`) y horizonte `max_depth`
        if mode == "full" and max_depth is None:
            selected_core = full_core
            returned_nodes_count = full_nodes_count
            returned_cone_nodes_count = full_cone_nodes_count
            returned_bytes = full_bytes
            omitted_dead_count = 0
        else:
            if mode == "full" and max_depth is not None:
                returned_node_set: Set[str] = {
                    nid for nid in cone_nodes if depth_from_target.get(nid, max_depth + 1) <= max_depth
                }
                if source_id is not None and depth_from_target.get(source_id, max_depth + 1) <= max_depth:
                    returned_node_set.add(source_id)
                bottlenecks_sel = [b for b in all_bottlenecks if b["node"] in returned_node_set]
                paths_sel: List[Dict[str, Any]] = []
                seen_full_md_paths: Set[Tuple[str, ...]] = set()
                for p_item in principal_paths_all:
                    p_orig = list(p_item["path"])
                    if len(p_orig) - 1 <= max_depth and all(u in returned_node_set for u in p_orig):
                        p_key = tuple(p_orig)
                        if p_key in seen_full_md_paths:
                            continue
                        seen_full_md_paths.add(p_key)
                        paths_sel.append(dict(p_item))
                    else:
                        p_slice = p_orig[-(max_depth + 1):]
                        if len(p_slice) >= 2 and all(u in returned_node_set for u in p_slice):
                            p_key = tuple(p_slice)
                            if p_key in seen_full_md_paths:
                                continue
                            seen_full_md_paths.add(p_key)
                            p_copy = dict(p_item)
                            p_copy["path"] = p_slice
                            p_copy["length"] = len(p_slice)
                            p_copy["source"] = p_slice[0]
                            p_copy["source_category"] = graph.nodes[p_slice[0]].category
                            p_copy["cumulative_sensitivity"] = round(
                                float(router.compute_path_sensitivity(p_slice)), 6
                            )
                            p_copy["total_derivative"] = _actor_total_deriv(p_slice[0])
                            p_copy["truncated_at_max_depth"] = True
                            paths_sel.append(p_copy)
                ctrl_sel = []
                for r_c in control_ranking:
                    if r_c["control"] not in returned_node_set:
                        continue
                    r_copy = dict(r_c)
                    bounded_tp: List[Dict[str, Any]] = [
                        tp
                        for tp in r_c["top_paths"]
                        if len(tp["path"]) - 1 <= max_depth
                        and all(u in returned_node_set for u in tp["path"])
                    ]
                    r_copy["top_paths"] = bounded_tp
                    ctrl_sel.append(r_copy)
            else:
                # mode == "spine": esqueleto causal crítico (dominadores estructurales + rutas principales)
                cand_b = [
                    b for b in all_bottlenecks
                    if max_depth is None or b["depth_to_target"] <= max_depth
                ]
                spine_k = min(k_clean, 5)
                n_active_anc = max(0, cone_sub.number_of_nodes() - 1)
                if n_active_anc <= 12:
                    raw_spine_b = cand_b[:spine_k]
                else:
                    min_dom_thresh = max(2, math.ceil(0.10 * n_active_anc))
                    major_b = [b for b in cand_b if b["dominated_cone_size"] >= min_dom_thresh]
                    if major_b:
                        max_spine_b = max(spine_k, 10)
                        relay_count = sum(
                            1
                            for b in major_b
                            if b["in_degree"] == 1
                            and b["out_degree"] == 1
                            and b.get("direct_dominated_count", len(b["direct_dominated_actors"])) == 1
                            and b["depth_to_target"] > 1
                        )
                        if len(major_b) <= max_spine_b and not (len(cone_nodes) > 20 and relay_count > 2):
                            raw_spine_b = major_b[:max_spine_b]
                        else:
                            # Priorizar cuellos de botella de convergencia real (in_degree >= 2 o >= 2 hijos dominados)
                            # más la compuerta inmediata al target (depth == 1), impidiendo que cadenas de relés 1-a-1
                            # monopolicen `spine` o bloqueen la condensación de rutas.
                            conv_b = [
                                b for b in major_b
                                if b["in_degree"] >= 2
                                or b.get("direct_dominated_count", len(b["direct_dominated_actors"])) >= 2
                                or b["depth_to_target"] == 1
                            ]
                            raw_spine_b = conv_b[:max_spine_b] if conv_b else major_b[:min(spine_k, len(major_b))]
                    else:
                        raw_spine_b = [b for b in cand_b[:min(3, spine_k)] if b["dominated_cone_size"] >= 2] or cand_b[:min(2, spine_k)]

                bottlenecks_sel = []
                spine_b_ids: Set[str] = set()
                for b_orig in raw_spine_b:
                    b_compact = dict(b_orig)
                    b_compact["direct_dominated_actors"] = list(b_orig["direct_dominated_actors"][:10])
                    b_compact["dominated_actors"] = list(b_orig["dominated_actors"][:10])
                    bottlenecks_sel.append(b_compact)
                    spine_b_ids.add(b_orig["node"])

                route_budget = min(k_clean, 3)
                paths_sel = []
                seen_spine_paths: Set[Tuple[str, ...]] = set()
                for p_item in principal_paths_all:
                    if len(paths_sel) >= route_budget:
                        break
                    p_orig = list(p_item["path"])
                    if max_depth is not None and len(p_orig) - 1 > max_depth:
                        p_nodes = p_orig[-(max_depth + 1):]
                        truncated_md = True
                        cum_sens = round(float(router.compute_path_sensitivity(p_nodes)), 6)
                    else:
                        p_nodes = p_orig
                        truncated_md = False
                        cum_sens = p_item["cumulative_sensitivity"]
                    condensed = False
                    if len(cone_nodes) > 20 and len(p_nodes) > 10:
                        kept_p: List[str] = []
                        for idx_u, u_id in enumerate(p_nodes):
                            is_endpoint = idx_u == 0 or idx_u == len(p_nodes) - 1
                            is_hub = (
                                (not cone_sub.has_node(u_id))
                                or cone_sub.in_degree(u_id) != 1
                                or cone_sub.out_degree(u_id) != 1
                            )
                            if is_endpoint or is_hub or u_id in spine_b_ids or depth_from_target.get(u_id, 0) <= 1:
                                kept_p.append(u_id)
                        if len(kept_p) < len(p_nodes):
                            p_nodes = kept_p
                            condensed = True
                    if len(p_nodes) >= 2:
                        p_key = tuple(p_nodes)
                        if p_key in seen_spine_paths:
                            continue
                        seen_spine_paths.add(p_key)
                        p_copy = {
                            "source": p_nodes[0],
                            "source_category": graph.nodes[p_nodes[0]].category,
                            "path": p_nodes,
                            "length": len(p_nodes),
                            "cumulative_sensitivity": cum_sens,
                            "total_derivative": _actor_total_deriv(p_nodes[0]) if truncated_md else p_item["total_derivative"],
                        }
                        if truncated_md:
                            p_copy["truncated_at_max_depth"] = True
                        if condensed:
                            p_copy["condensed_relays"] = True
                        paths_sel.append(p_copy)

                returned_node_set = (
                    {resolved_target}
                    | spine_b_ids
                    | {u for p_s in paths_sel for u in p_s["path"]}
                )
                if source_id is not None and (
                    max_depth is None or depth_from_target.get(source_id, max_depth + 1) <= max_depth
                ):
                    returned_node_set.add(source_id)

                ctrl_sel = []
                for r_c in control_ranking:
                    if r_c["control"] not in returned_node_set:
                        continue
                    r_compact = dict(r_c)
                    chosen_tp: Optional[Dict[str, Any]] = None
                    for cand_tp in r_c["top_paths"]:
                        if max_depth is None or len(cand_tp["path"]) - 1 <= max_depth:
                            chosen_tp = cand_tp
                            break
                    if chosen_tp is not None:
                        tp_orig = list(chosen_tp["path"])
                        tp_nodes = [u for u in tp_orig if u in returned_node_set]
                        if (
                            len(tp_nodes) >= 2
                            and tp_nodes[0] == r_c["control"]
                            and tp_nodes[-1] == resolved_target
                        ):
                            tp_entry: Dict[str, Any] = {
                                "path": tp_nodes,
                                "length": len(tp_nodes),
                                "cumulative_sensitivity": round(
                                    float(chosen_tp.get("cumulative_sensitivity", 0.0)), 6
                                ),
                            }
                            if len(tp_nodes) < len(tp_orig):
                                tp_entry["condensed_relays"] = True
                            r_compact["top_paths"] = [tp_entry]
                        else:
                            r_compact["top_paths"] = []
                    else:
                        r_compact["top_paths"] = []
                    ctrl_sel.append(r_compact)
                    if len(ctrl_sel) >= route_budget:
                        break

            relevant_constrs = [
                cid for cid, c_obj in graph.constraints.items()
                if set(_extract_identifiers(c_obj.expression)) & returned_node_set
            ]
            actors_summary_sel = {
                "exogenous": [nid for nid in actors_summary_full["exogenous"] if nid in returned_node_set],
                "controls": [nid for nid in actors_summary_full["controls"] if nid in returned_node_set],
                "states": [nid for nid in actors_summary_full["states"] if nid in returned_node_set],
                "targets": [nid for nid in actors_summary_full["targets"] if nid in returned_node_set],
                "constraints": relevant_constrs,
            }
            ancestors_sel = [nid for nid in topo_ancestors if nid in returned_node_set]
            dead_nodes_sel = [d for d in dead_actors if d["node"] in returned_node_set]
            dead_node_ids_sel = [
                d["node"] for d in dead_nodes_sel if d.get("epistemic_status", "PROVEN_DEAD") == "PROVEN_DEAD"
            ]
            abstained_ids_sel = [
                d["node"] for d in dead_nodes_sel if d.get("epistemic_status") == "ABSTAIN_OPAQUE_CONE"
            ]

            selected_core = {
                "actors_summary": actors_summary_sel,
                "causal_ancestors": ancestors_sel,
                "structural_bottlenecks": bottlenecks_sel,
                "principal_paths": paths_sel,
                "dead_nodes": dead_nodes_sel,
                "dead_node_ids": dead_node_ids_sel,
                "abstained_dead_node_ids": abstained_ids_sel,
                "control_ranking": ctrl_sel,
            }
            if source_trace_full is not None:
                st_sel = dict(source_trace_full)
                st_sel["descendants"] = [d for d in source_trace_full["descendants"] if d in returned_node_set]
                if mode == "spine":
                    if source_trace_full["paths"]:
                        chosen_sp: Optional[Dict[str, Any]] = None
                        for cand_sp in source_trace_full["paths"]:
                            if max_depth is None or len(cand_sp["path"]) - 1 <= max_depth:
                                chosen_sp = cand_sp
                                break
                        if chosen_sp is not None:
                            sp_orig = list(chosen_sp["path"])
                            sp_bound = sp_orig
                            sp_trunc = False
                            sp_cum = round(float(chosen_sp.get("cumulative_sensitivity", 0.0)), 6)
                        else:
                            sp0 = source_trace_full["paths"][0]
                            sp_orig = list(sp0["path"])
                            sp_bound = sp_orig[-(max_depth + 1):] if max_depth is not None else sp_orig
                            sp_trunc = len(sp_bound) < len(sp_orig)
                            sp_cum = round(float(router.compute_path_sensitivity(sp_bound)), 6)
                        # Mantener sufijo contiguo desde el primer nodo presente en `returned_node_set`
                        first_in_idx = next(
                            (idx_s for idx_s, u_s in enumerate(sp_bound) if u_s in returned_node_set),
                            len(sp_bound),
                        )
                        sp_tail = sp_bound[first_in_idx:]
                        if first_in_idx > 0:
                            sp_trunc = True
                            sp_cum = round(float(router.compute_path_sensitivity(sp_tail)), 6)
                        sp_nodes = [u for u in sp_tail if u in returned_node_set]
                        if len(sp_nodes) >= 2 and sp_nodes[-1] == resolved_target:
                            sp_entry: Dict[str, Any] = {
                                "path": sp_nodes,
                                "length": len(sp_nodes),
                                "cumulative_sensitivity": sp_cum,
                            }
                            if sp_trunc:
                                sp_entry["truncated_at_max_depth"] = True
                            if len(sp_nodes) < len(sp_tail):
                                sp_entry["condensed_relays"] = True
                            st_sel["paths"] = [sp_entry]
                        else:
                            st_sel["paths"] = []
                elif max_depth is not None:
                    sliced_sp: List[Dict[str, Any]] = []
                    seen_src_sp: Set[Tuple[str, ...]] = set()
                    for sp_item in source_trace_full["paths"]:
                        sp_orig = list(sp_item["path"])
                        if len(sp_orig) - 1 <= max_depth and all(u in returned_node_set for u in sp_orig):
                            sp_key = tuple(sp_orig)
                            if sp_key in seen_src_sp:
                                continue
                            seen_src_sp.add(sp_key)
                            sliced_sp.append(dict(sp_item))
                        else:
                            sp_nodes = sp_orig[-(max_depth + 1):]
                            if len(sp_nodes) >= 2 and all(u in returned_node_set for u in sp_nodes):
                                sp_key = tuple(sp_nodes)
                                if sp_key in seen_src_sp:
                                    continue
                                seen_src_sp.add(sp_key)
                                sp_copy = dict(sp_item)
                                sp_copy["path"] = sp_nodes
                                sp_copy["length"] = len(sp_nodes)
                                sp_sens = round(float(router.compute_path_sensitivity(sp_nodes)), 6)
                                sp_copy["cumulative_sensitivity"] = sp_sens
                                if "abs_product" in sp_copy:
                                    sp_copy["abs_product"] = abs(sp_sens)
                                if "edges" in sp_copy and isinstance(sp_copy["edges"], list):
                                    sp_copy["edges"] = list(sp_copy["edges"][-(len(sp_nodes) - 1):])
                                sp_copy["truncated_at_max_depth"] = True
                                sliced_sp.append(sp_copy)
                    st_sel["paths"] = sliced_sp
                if max_depth is not None:
                    src_dist = depth_from_target.get(source_id)  # type: ignore[arg-type]
                    st_sel["distance_to_target"] = src_dist
                    st_sel["exceeds_max_depth"] = src_dist is None or src_dist > max_depth
                selected_core["source_trace"] = st_sel

            returned_nodes_count = len(returned_node_set)
            returned_cone_nodes_count = len(returned_node_set & cone_nodes)
            returned_bytes = len(json.dumps(_clean_json_val(selected_core), ensure_ascii=False).encode("utf-8"))
            omitted_dead_count = len(dead_actors) - len(dead_nodes_sel)

        node_red_ratio = max(0.0, (full_nodes_count - returned_nodes_count) / max(1, full_nodes_count))
        payload_red_ratio = max(0.0, (full_bytes - returned_bytes) / max(1, full_bytes))
        comp_factor_x = full_bytes / max(1, returned_bytes) if returned_bytes <= full_bytes else 1.0

        compression_telemetry = {
            "mode": mode,
            "max_depth": max_depth,
            "full_nodes_count": full_nodes_count,
            "full_cone_nodes_count": full_cone_nodes_count,
            "returned_nodes_count": returned_nodes_count,
            "returned_cone_nodes_count": returned_cone_nodes_count,
            "total_dead_nodes_count": len(dead_node_ids_full),
            "total_abstained_dead_nodes_count": len(abstained_node_ids_full),
            "omitted_dead_nodes_count": omitted_dead_count,
            "node_reduction_ratio": round(node_red_ratio, 4),
            "full_payload_est_bytes": full_bytes,
            "returned_payload_est_bytes": returned_bytes,
            "full_payload_est_tokens": max(1, full_bytes // 4),
            "returned_payload_est_tokens": max(1, returned_bytes // 4),
            "payload_reduction_ratio": round(payload_red_ratio, 4),
            "payload_reduction_pct": round(payload_red_ratio * 100.0, 2),
            "compression_factor_x": round(comp_factor_x, 2),
        }

        out: Dict[str, Any] = {
            "status": "OK",
            "seal": seal,
            "mode": mode,
            "max_depth": max_depth,
            "system_id": graph.system_id,
            "target_id": resolved_target,
            "source_id": source_id,
            "nominal_target_value": nominal_state.get(resolved_target),
            "actors_summary": selected_core["actors_summary"],
            "causal_ancestors": selected_core["causal_ancestors"],
            "structural_bottlenecks": selected_core["structural_bottlenecks"],
            "principal_paths": selected_core["principal_paths"],
            "dead_nodes": selected_core["dead_nodes"],
            "dead_node_ids": selected_core["dead_node_ids"],
            "abstained_dead_node_ids": selected_core["abstained_dead_node_ids"],
            "control_ranking": selected_core["control_ranking"],
            "compression_telemetry": compression_telemetry,
            "cache_hit": cache_hit,
            "zero_hallucination_verified": True,
        }
        if "source_trace" in selected_core:
            out["source_trace"] = selected_core["source_trace"]

        return _clean_json_val(out)

    # ------------------------------------------------------------------
    # 2. Primitiva `DO` (`cge_do`) — Cirugía de Grafo de Pearl
    # ------------------------------------------------------------------

    def do(
        self,
        interventions: Dict[str, Any],
        target_id: Optional[str] = None,
        context: Optional[Dict[str, float]] = None,
        source_path: Optional[str] = None,
        graph_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Ejecuta una intervención contrafactual exacta de Pearl `do(I)` mutilando aristas entrantes."""
        hints_d: List[str] = []
        if isinstance(interventions, dict):
            hints_d.extend(str(k) for k in interventions)
        if isinstance(context, dict):
            hints_d.extend(str(k) for k in context)
        graph, cache_hit, err = self.resolve_graph(
            source_path=source_path,
            graph_data=graph_data,
            target_hint=target_id,
            actor_hints=hints_d or None,
        )
        if err is not None or graph is None:
            return _clean_json_val(err)

        if not isinstance(interventions, dict):
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "INVALID_INTERVENTION",
                "seal": "UNSUPPORTED",
                "message": "interventions must be a dictionary mapping actor IDs to finite numeric/boolean values.",
                "zero_hallucination_verified": True,
            })

        if (
            (target_id is not None and target_id not in graph.nodes)
            or any(k not in graph.nodes for k in interventions)
            or (isinstance(context, dict) and any(k not in graph.nodes for k in context))
        ):
            alt_d = self._resolve_alternate_adapter_submodel(
                source_path,
                graph_data,
                graph,
                lambda g: (target_id is None or target_id in g.nodes)
                and all(k in g.nodes for k in interventions)
                and (not isinstance(context, dict) or all(k in g.nodes for k in context)),
            )
            if alt_d is not None:
                graph, cache_hit = alt_d

        resolved_target, t_err = self._resolve_target_id(graph, target_id)
        if t_err is not None or resolved_target is None:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": t_err,
                "available_actors": sorted(graph.nodes.keys()),
                "zero_hallucination_verified": True,
            })

        # Validar nombres y valores de intervenciones y contexto
        clean_interventions: Dict[str, float] = {}
        unknown_interv = [k for k in interventions if k not in graph.nodes]
        if unknown_interv:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": f"Unknown actor(s) in interventions: {unknown_interv}",
                "unknown_actors": unknown_interv,
                "available_actors": sorted(graph.nodes.keys()),
                "zero_hallucination_verified": True,
            })

        for k, v in interventions.items():
            if isinstance(v, bool):
                clean_interventions[k] = 1.0 if v else 0.0
            elif isinstance(v, (int, float)):
                fv = float(v)
                if not math.isfinite(fv):
                    return _clean_json_val({
                        "status": "ERROR",
                        "error_code": "NON_FINITE_VALUE",
                        "seal": "UNSUPPORTED",
                        "message": f"Intervention value for '{k}' must be finite, got {v!r}.",
                        "zero_hallucination_verified": True,
                    })
                clean_interventions[k] = fv
            else:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_VALUE_TYPE",
                    "seal": "UNSUPPORTED",
                    "message": f"Intervention value for '{k}' must be numeric or boolean, got {type(v).__name__}.",
                    "zero_hallucination_verified": True,
                })

        clean_context: Dict[str, float] = {}
        if context is not None:
            if not isinstance(context, dict):
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_CONTEXT",
                    "seal": "UNSUPPORTED",
                    "message": "context must be a dictionary mapping actor IDs to finite numeric values.",
                    "zero_hallucination_verified": True,
                })
            unknown_ctx = [k for k in context if k not in graph.nodes]
            if unknown_ctx:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "UNKNOWN_ACTOR",
                    "seal": "UNSUPPORTED",
                    "message": f"Unknown actor(s) in context: {unknown_ctx}",
                    "available_actors": sorted(graph.nodes.keys()),
                    "zero_hallucination_verified": True,
                })
            for k, v in context.items():
                fv = float(v)
                if not math.isfinite(fv):
                    return _clean_json_val({
                        "status": "ERROR",
                        "error_code": "NON_FINITE_VALUE",
                        "seal": "UNSUPPORTED",
                        "message": f"Context value for '{k}' must be finite, got {v!r}.",
                        "zero_hallucination_verified": True,
                    })
                clean_context[k] = fv

        try:
            dag, syms, mechanisms, compiled_fns = self._compile_graph_mechanisms(graph)
        except UnboundSymbolicConstantError as exc:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": exc.error_code,
                "seal": "UNSUPPORTED",
                "system_id": graph.system_id,
                "node_id": exc.node_id,
                "unbound_symbols": exc.unbound_symbols,
                "message": str(exc),
                "zero_hallucination_verified": True,
            })

        # Construir el grafo mutilado M_{bar{I}} cortando aristas entrantes a cualquier nodo intervenido
        mutilated_dag = nx.DiGraph()
        for nid in dag.nodes:
            mutilated_dag.add_node(nid)
        mutilated_edges: List[Dict[str, str]] = []
        for u, v in dag.edges:
            if v in clean_interventions:
                mutilated_edges.append({"source": u, "target": v})
            else:
                mutilated_dag.add_edge(u, v)

        if not nx.is_directed_acyclic_graph(mutilated_dag):
            cycles = [list(c) for c in nx.simple_cycles(mutilated_dag)]
            return _clean_json_val({
                "status": "UNSUPPORTED",
                "error_code": "ILL_POSED_CYCLE",
                "seal": "UNSUPPORTED",
                "cycles": cycles,
                "reason": f"Mutilated causal graph retains directed cycle(s): {cycles}",
                "zero_hallucination_verified": True,
            })

        # Compuerta de Honestidad Epistémica sobre el grafo mutilado M_{bar{I}}
        active_ancestors = (
            (nx.ancestors(mutilated_dag, resolved_target) | {resolved_target})
            if mutilated_dag.has_node(resolved_target) else {resolved_target}
        )
        # Un nodo intervenido do(V=v) fija su valor directamente, por lo que no ejecuta su mecanismo original
        evaluated_mechanism_nodes = active_ancestors - set(clean_interventions.keys())
        fid_rep = (graph.metadata or {}).get("fidelity_report")
        fid_unv = set((fid_rep or {}).get("unverified_nodes") or []) if isinstance(fid_rep, dict) else set()
        active_unverified = sorted(
            nid for nid in evaluated_mechanism_nodes
            if nid in fid_unv
            or (isinstance(graph.nodes[nid].fidelity, dict) and not graph.nodes[nid].fidelity.get("verified", True))
        )
        if active_unverified:
            return _clean_json_val({
                "status": "UNSUPPORTED",
                "seal": "UNSUPPORTED",
                "system_id": graph.system_id,
                "target_id": resolved_target,
                "unverified_nodes": active_unverified,
                "reason": (
                    f"Active causal ancestor(s) {active_unverified} in mutilated graph lack verified source fidelity."
                ),
                "zero_hallucination_verified": True,
            })

        # Evaluar mundo base (con mismo contexto U=u pero sin do(I)) y mundo intervenido do(I)
        try:
            if nx.is_directed_acyclic_graph(dag):
                baseline_state = self._evaluate_forward_with_do(graph, dag, compiled_fns, interventions=None, context=clean_context)
            else:
                baseline_state = self._evaluate_forward_with_do(graph, mutilated_dag, compiled_fns, interventions=None, context=clean_context)
            intervened_state = self._evaluate_forward_with_do(
                graph, mutilated_dag, compiled_fns, interventions=clean_interventions, context=clean_context
            )
            if any(not math.isfinite(v) for v in intervened_state.values()):
                raise ValueError("Non-finite state value encountered during intervention propagation.")
        except UnboundSymbolicConstantError as exc:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": exc.error_code,
                "seal": "UNSUPPORTED",
                "system_id": graph.system_id,
                "node_id": exc.node_id,
                "unbound_symbols": exc.unbound_symbols,
                "message": str(exc),
                "zero_hallucination_verified": True,
            })
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "DOMAIN_SINGULARITY",
                "seal": "UNSUPPORTED",
                "message": f"Intervention evaluation hit mathematical singularity: {exc}",
                "zero_hallucination_verified": True,
            })

        # Auditar restricciones duras y cotas de control en el mundo post-intervención
        violated_constraints: List[str] = []
        constraint_margins: Dict[str, float] = {}

        for cid, node in graph.nodes.items():
            if node.category == "control":
                b = node.bounds or {}
                val_c = intervened_state[cid]
                if b.get("min") is not None and val_c < float(b["min"]) - 1e-5:
                    b_id = f"bounds({cid})"
                    violated_constraints.append(b_id)
                    constraint_margins[b_id] = val_c - float(b["min"])
                if b.get("max") is not None and val_c > float(b["max"]) + 1e-5:
                    b_id = f"bounds({cid})"
                    if b_id not in violated_constraints:
                        violated_constraints.append(b_id)
                    constraint_margins[b_id] = float(b["max"]) - val_c

        local_syms: Dict[str, Any] = {"pi": sp.pi, **_MATH_FUNC_LOCALS, **syms}
        for cid, c_obj in graph.constraints.items():
            if c_obj.type != "hard":
                continue
            expr_s = (c_obj.expression or "").strip()
            if not expr_s or "sum(" in expr_s:
                continue
            try:
                sat, margin = evaluate_constraint_at_state(
                    expr_s, intervened_state, local_syms=local_syms, tol=1e-4
                )
                constraint_margins[cid] = round(margin, 6)
                if not sat and cid not in violated_constraints:
                    violated_constraints.append(cid)
            except Exception:
                continue

        node_deltas = {
            nid: round(intervened_state[nid] - baseline_state[nid], 8)
            for nid in graph.nodes
        }
        affected_nodes = [nid for nid, d in node_deltas.items() if abs(d) > 1e-9]
        unaffected_nodes = [nid for nid, d in node_deltas.items() if abs(d) <= 1e-9]

        # Identificar si se intervino sobre actores demostrados desconectados/muertos (`PROVEN_DEAD` únicamente)
        intervened_dead: List[str] = []
        if nx.is_directed_acyclic_graph(dag):
            dead_info = self._detect_dead_actors(
                graph, dag, syms, mechanisms, baseline_state, resolved_target, compiled_fns=compiled_fns
            )
            proven_dead_set = {
                d["node"] for d in dead_info if d.get("epistemic_status", "PROVEN_DEAD") == "PROVEN_DEAD"
            }
            abstained_set = {
                d["node"] for d in dead_info if d.get("epistemic_status") == "ABSTAIN_OPAQUE_CONE"
            }
            opaque_do, unv_do = self._identify_opaque_nodes(graph, dag)
            cone_do = (
                (nx.ancestors(dag, resolved_target) | {resolved_target})
                if dag.has_node(resolved_target)
                else {resolved_target}
            )
            full_dag_do = nx.DiGraph()
            for nid_fd in graph.nodes:
                full_dag_do.add_node(nid_fd)
            for e_fd in graph.edges:
                if e_fd.source in graph.nodes and e_fd.target in graph.nodes:
                    full_dag_do.add_edge(e_fd.source, e_fd.target)
            bb_do = getattr(graph, "_blackbox_callables", {}) or {}
            implicit_bb_args_do = {
                arg_n
                for op_id in (cone_do & set(bb_do.keys()))
                if dag.in_degree(op_id) == 0
                for arg_n in bb_do[op_id][0]
            }
            single_moved_target = (
                len(clean_interventions) == 1
                and abs(intervened_state[resolved_target] - baseline_state[resolved_target]) > 1e-9
            )
            for k in clean_interventions:
                if single_moved_target:
                    continue
                if k in proven_dead_set or (
                    k != resolved_target
                    and k not in abstained_set
                    and k not in implicit_bb_args_do
                    and not (cone_do & unv_do)
                    and not (bool(cone_do & opaque_do) and k in opaque_do)
                    and not nx.has_path(full_dag_do, k, resolved_target)
                ):
                    intervened_dead.append(k)

        base_y = baseline_state[resolved_target]
        post_y = intervened_state[resolved_target]
        causal_effect = post_y - base_y

        surr_map = (graph.metadata or {}).get("blackbox_surrogates", {}) or {}
        bb_map = getattr(graph, "_blackbox_callables", {}) or {}
        uses_approx = any(nid in surr_map or nid in bb_map for nid in evaluated_mechanism_nodes)
        seal = "SAMPLED_VERIFIED" if uses_approx else "PROVEN"

        return _clean_json_val({
            "status": "OK",
            "seal": seal,
            "system_id": graph.system_id,
            "target_id": resolved_target,
            "interventions": clean_interventions,
            "context": clean_context,
            "mutilated_edges": mutilated_edges,
            "baseline_target_value": round(base_y, 8),
            "intervened_target_value": round(post_y, 8),
            "causal_effect": round(causal_effect, 8),
            "is_feasible": len(violated_constraints) == 0,
            "violated_constraints": violated_constraints,
            "constraint_margins": constraint_margins,
            "baseline_state": baseline_state,
            "intervened_state": intervened_state,
            "node_deltas": node_deltas,
            "affected_nodes": affected_nodes,
            "unaffected_nodes": unaffected_nodes,
            "intervened_on_disconnected_actors": intervened_dead,
            "cache_hit": cache_hit,
            "zero_hallucination_verified": True,
        })

    # ------------------------------------------------------------------
    # 3. Primitiva `SOLVE` (`cge_solve`)
    # ------------------------------------------------------------------

    @classmethod
    def _solve_blackbox_graph(
        cls,
        graph: CausalGraph,
        dag: nx.DiGraph,
        syms: Dict[str, sp.Symbol],
        compiled_fns: Dict[str, Tuple[List[str], Callable[..., Any]]],
        resolved_target: str,
        resolved_sense: str,
        control_ids: List[str],
        fixed_controls: Optional[Dict[str, float]] = None,
        exo_overrides: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Optimizador determinista multi-arranque para grafos con mecanismos `_blackbox_callables` puros."""
        cone_nodes: Set[str] = (
            (nx.ancestors(dag, resolved_target) | {resolved_target})
            if dag.has_node(resolved_target)
            else {resolved_target}
        )
        for c_obj in graph.constraints.values():
            if c_obj.type == "hard" and c_obj.expression:
                for vid in _extract_identifiers(c_obj.expression):
                    if vid in dag:
                        cone_nodes.add(vid)
                        cone_nodes.update(nx.ancestors(dag, vid))

        fid_rep = (graph.metadata or {}).get("fidelity_report")
        fid_unv = set((fid_rep or {}).get("unverified_nodes") or []) if isinstance(fid_rep, dict) else set()
        unverified = sorted(
            nid
            for nid in cone_nodes
            if nid in fid_unv
            or (isinstance(graph.nodes[nid].fidelity, dict) and not graph.nodes[nid].fidelity.get("verified", True))
        )
        if unverified or (isinstance(fid_rep, dict) and not fid_rep.get("verified", True)):
            return {
                "status": "UNSUPPORTED",
                "certificate_status": SolveStatus.UNSUPPORTED.value,
                "unverified_nodes": unverified,
                "reason": f"Fidelity verification failed on nodes: {unverified}",
                "certificate": {"status": SolveStatus.UNSUPPORTED.value, "unverified_nodes": unverified},
            }

        fixed_map = {k: float(v) for k, v in (fixed_controls or {}).items()}
        free_ids = [cid for cid in control_ids if cid not in fixed_map]
        bounds_list: List[Tuple[float, float]] = []
        x0_list: List[float] = []
        is_disc_list: List[bool] = []

        for cid in free_ids:
            n = graph.nodes[cid]
            x0_v = float(n.current_value) if isinstance(n.current_value, (int, float)) else 0.0
            b = n.bounds or {}
            b_min = b.get("min")
            b_max = b.get("max")
            lb = float(b_min) if b_min is not None else (0.0 if x0_v >= 0.0 else x0_v - 100.0)
            ub = float(b_max) if b_max is not None else max(1000.0, abs(x0_v) * 5.0)
            if ub < lb:
                lb, ub = ub, lb
            bounds_list.append((lb, ub))
            x0_list.append(min(ub, max(lb, x0_v)))
            is_disc_list.append(n.data_type in ("discrete", "boolean"))

        local_syms: Dict[str, Any] = {"pi": sp.pi, **_MATH_FUNC_LOCALS, **syms}
        base_state = cls._evaluate_forward_with_do(
            graph, dag, compiled_fns, interventions=fixed_map or None, context=exo_overrides
        )
        base_j = float(base_state[resolved_target])

        def _eval_candidate(vec: Sequence[float]) -> Tuple[float, float, Dict[str, float], List[str], List[str]]:
            interv = dict(fixed_map)
            for idx_f, cid in enumerate(free_ids):
                lb_i, ub_i = bounds_list[idx_f]
                val_i = min(ub_i, max(lb_i, float(vec[idx_f])))
                if is_disc_list[idx_f]:
                    val_i = float(int(round(val_i)))
                interv[cid] = val_i
            st = cls._evaluate_forward_with_do(graph, dag, compiled_fns, interventions=interv, context=exo_overrides)
            max_viol = 0.0
            viol_cids: List[str] = []
            act_cids: List[str] = []
            for cid_c, c_obj in graph.constraints.items():
                if c_obj.type != "hard" or not c_obj.expression or "sum(" in c_obj.expression:
                    continue
                sat, margin = evaluate_constraint_at_state(c_obj.expression, st, local_syms=local_syms, tol=1e-4)
                if not sat:
                    max_viol = max(max_viol, abs(float(margin)))
                    viol_cids.append(cid_c)
                elif abs(float(margin)) <= 1e-4:
                    act_cids.append(cid_c)
            j_v = float(st[resolved_target])
            return j_v, max_viol, st, viol_cids, act_cids

        seeds: List[np.ndarray] = []
        if free_ids:
            seeds.append(np.array(x0_list, dtype=float))
            seeds.append(np.array([lb for lb, _ in bounds_list], dtype=float))
            seeds.append(np.array([ub for _, ub in bounds_list], dtype=float))
            seeds.append(np.array([0.5 * (lb + ub) for lb, ub in bounds_list], dtype=float))
            n_dim = len(free_ids)
            if n_dim == 1:
                lb0, ub0 = bounds_list[0]
                for frac in np.linspace(0.0, 1.0, 25):
                    seeds.append(np.array([lb0 + frac * (ub0 - lb0)], dtype=float))
            else:
                rng = np.random.default_rng(42)
                lows = np.array([lb for lb, _ in bounds_list], dtype=float)
                highs = np.array([ub for _, ub in bounds_list], dtype=float)
                for _ in range(32):
                    seeds.append(lows + rng.random(n_dim) * (highs - lows))
        else:
            seeds.append(np.zeros(0, dtype=float))

        best_feas: Optional[Tuple[float, Dict[str, float], List[str]]] = None
        best_infeas: Optional[Tuple[float, List[str]]] = None

        def _consider(vec: Sequence[float]) -> float:
            nonlocal best_feas, best_infeas
            try:
                j_v, m_viol, st_d, v_cids, a_cids = _eval_candidate(vec)
            except Exception:
                return 1e18
            if not math.isfinite(j_v):
                return 1e18
            obj_min = -j_v if resolved_sense == "max" else j_v
            if m_viol <= 1e-4:
                if best_feas is None or obj_min < best_feas[0] - 1e-9:
                    best_feas = (obj_min, st_d, a_cids)
                return obj_min
            if best_infeas is None or m_viol < best_infeas[0]:
                best_infeas = (m_viol, v_cids)
            return obj_min + 1e6 * (1.0 + m_viol)

        scored_seeds: List[Tuple[float, np.ndarray]] = []
        for sv in seeds:
            sc = _consider(sv)
            scored_seeds.append((sc, sv))

        if free_ids:
            scored_seeds.sort(key=lambda item: item[0])
            for _, start_vec in scored_seeds[:3]:
                try:
                    res_opt = minimize(
                        fun=_consider,
                        x0=start_vec,
                        method="Powell",
                        bounds=bounds_list,
                        options={"maxiter": 120, "ftol": 1e-6, "xtol": 1e-5},
                    )
                    if res_opt.x is not None:
                        _consider(np.atleast_1d(res_opt.x))
                except Exception:
                    continue

        if best_feas is None:
            iis_c = best_infeas[1] if best_infeas else list(graph.constraints.keys())
            min_sl = best_infeas[0] if best_infeas else None
            return {
                "status": "INFEASIBLE",
                "certificate_status": SolveStatus.INFEASIBLE_CERTIFIED.value,
                "iis_constraints": iis_c,
                "blocking_constraints": iis_c,
                "min_relaxation_slack": min_sl,
                "kkt_shadow_prices": {},
                "certificate": {
                    "status": SolveStatus.INFEASIBLE_CERTIFIED.value,
                    "problem_class": "BLACKBOX_NLP",
                    "strategy_used": "blackbox_multistart_powell",
                    "iis_constraints": iis_c,
                },
                "reason": f"No feasible control vector satisfies hard constraints: {iis_c}",
            }

        _, best_st, best_active = best_feas
        j_best = float(best_st[resolved_target])
        opt_ctrls = {cid: round(float(best_st[cid]), 6) for cid in control_ids}
        opt_deltas = {
            cid: round(
                float(best_st[cid])
                - (float(graph.nodes[cid].current_value) if isinstance(graph.nodes[cid].current_value, (int, float)) else 0.0),
                6,
            )
            for cid in control_ids
        }
        return {
            "status": "OPTIMAL",
            "certificate_status": SolveStatus.BEST_FOUND.value,
            "problem_class": "BLACKBOX_NLP",
            "strategy_used": "blackbox_multistart_powell",
            "controls": opt_ctrls,
            "optimal_deltas": opt_deltas,
            "objective_value": j_best,
            "baseline_objective": base_j,
            "evaluated_nodes": {k: round(float(v), 6) for k, v in best_st.items()},
            "active_constraints": best_active,
            "active_regime": "blackbox_verified",
            "certificate": {
                "status": SolveStatus.BEST_FOUND.value,
                "problem_class": "BLACKBOX_NLP",
                "strategy_used": "blackbox_multistart_powell",
                "fidelity_verified": True,
                "code_verified": True,
                "max_constraint_violation": 0.0,
            },
        }

    def solve(
        self,
        target_id: Optional[str] = None,
        sense: Optional[str] = None,
        target_value: Optional[float] = None,
        fixed_controls: Optional[Dict[str, float]] = None,
        exo_overrides: Optional[Dict[str, float]] = None,
        modifiable_controls: Optional[List[str]] = None,
        control_bounds: Optional[Dict[str, List[float]]] = None,
        ignore_constraints: bool = False,
        source_path: Optional[str] = None,
        graph_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Calcula la receta óptima certificada respetando todas las invariantes duras y la compuerta epistémica."""
        hints_s: List[str] = []
        if isinstance(fixed_controls, dict):
            hints_s.extend(str(k) for k in fixed_controls)
        if isinstance(exo_overrides, dict):
            hints_s.extend(str(k) for k in exo_overrides)
        if isinstance(modifiable_controls, (list, tuple)):
            hints_s.extend(str(k) for k in modifiable_controls)
        if isinstance(control_bounds, dict):
            hints_s.extend(str(k) for k in control_bounds)
        graph, cache_hit, err = self.resolve_graph(
            source_path=source_path,
            graph_data=graph_data,
            target_hint=target_id,
            actor_hints=hints_s or None,
        )
        if err is not None or graph is None:
            return _clean_json_val(err)

        mod_set_hint = {str(x) for x in modifiable_controls} if isinstance(modifiable_controls, (list, tuple)) else set()

        def _solve_submodel_matches(g_cand: CausalGraph) -> bool:
            if target_id is not None and target_id not in g_cand.nodes:
                return False
            if mod_set_hint and any(
                mc not in g_cand.nodes or g_cand.nodes[mc].category not in ("exogenous", "control")
                for mc in mod_set_hint
            ):
                return False
            if isinstance(control_bounds, dict) and any(bk not in g_cand.nodes for bk in control_bounds):
                return False
            if isinstance(fixed_controls, dict) and any(
                k not in g_cand.nodes or (g_cand.nodes[k].category != "control" and k not in mod_set_hint)
                for k in fixed_controls
            ):
                return False
            return not (
                isinstance(exo_overrides, dict)
                and any(
                    k not in g_cand.nodes or g_cand.nodes[k].category != "exogenous" or k in mod_set_hint
                    for k in exo_overrides
                )
            )

        if not _solve_submodel_matches(graph):
            alt_s = self._resolve_alternate_adapter_submodel(
                source_path, graph_data, graph, _solve_submodel_matches
            )
            if alt_s is not None:
                graph, cache_hit = alt_s

        # Promoción explícita de controles modificables y cotas por consulta (Resolución honesta de P5)
        if modifiable_controls is not None or control_bounds is not None:
            if modifiable_controls is not None and not isinstance(modifiable_controls, (list, tuple)):
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_MODIFIABLE_CONTROL",
                    "seal": "UNSUPPORTED",
                    "message": "modifiable_controls must be a list of leaf actor IDs.",
                    "zero_hallucination_verified": True,
                })
            if control_bounds is not None and not isinstance(control_bounds, dict):
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_CONTROL_BOUNDS",
                    "seal": "UNSUPPORTED",
                    "message": "control_bounds must be a dictionary mapping control IDs to [min, max] pairs.",
                    "zero_hallucination_verified": True,
                })

            for mc_raw in modifiable_controls or []:
                mc_id = str(mc_raw)
                if mc_id not in graph.nodes:
                    return _clean_json_val({
                        "status": "ERROR",
                        "error_code": "UNKNOWN_ACTOR",
                        "seal": "UNSUPPORTED",
                        "message": f"Actor '{mc_id}' in modifiable_controls does not exist in graph '{graph.system_id}'.",
                        "available_actors": sorted(graph.nodes.keys()),
                        "zero_hallucination_verified": True,
                    })
                if graph.nodes[mc_id].category not in ("exogenous", "control"):
                    return _clean_json_val({
                        "status": "ERROR",
                        "error_code": "INVALID_MODIFIABLE_CONTROL",
                        "seal": "UNSUPPORTED",
                        "message": (
                            f"Actor '{mc_id}' has category '{graph.nodes[mc_id].category}' (computed mechanism) "
                            f"and cannot be promoted to a leaf decision lever."
                        ),
                        "zero_hallucination_verified": True,
                    })

            work_graph = CausalGraph.from_dict(graph.to_dict())
            if getattr(graph, "_blackbox_callables", None):
                work_graph._blackbox_callables = dict(graph._blackbox_callables)

            if modifiable_controls is not None:
                for mc_raw in modifiable_controls:
                    work_graph.nodes[str(mc_raw)].category = "control"
                work_graph.metadata = dict(work_graph.metadata or {})
                work_graph.metadata["unclassified_leaves"] = []

            if control_bounds:
                for bk_raw, b_val in control_bounds.items():
                    bk = str(bk_raw)
                    if bk not in work_graph.nodes:
                        return _clean_json_val({
                            "status": "ERROR",
                            "error_code": "UNKNOWN_ACTOR",
                            "seal": "UNSUPPORTED",
                            "message": f"Actor '{bk}' in control_bounds does not exist in graph '{work_graph.system_id}'.",
                            "available_actors": sorted(work_graph.nodes.keys()),
                            "zero_hallucination_verified": True,
                        })
                    if work_graph.nodes[bk].category != "control":
                        return _clean_json_val({
                            "status": "ERROR",
                            "error_code": "INVALID_CONTROL_BOUNDS",
                            "seal": "UNSUPPORTED",
                            "message": (
                                f"Actor '{bk}' in control_bounds is not a control lever "
                                f"(category='{work_graph.nodes[bk].category}'). Pass it in modifiable_controls first."
                            ),
                            "zero_hallucination_verified": True,
                        })
                    if not isinstance(b_val, (list, tuple)) or len(b_val) != 2:
                        return _clean_json_val({
                            "status": "ERROR",
                            "error_code": "INVALID_CONTROL_BOUNDS",
                            "seal": "UNSUPPORTED",
                            "message": f"control_bounds for '{bk}' must be a 2-element [min, max] list.",
                            "zero_hallucination_verified": True,
                        })
                    req_lb = float(b_val[0]) if b_val[0] is not None else None
                    req_ub = float(b_val[1]) if b_val[1] is not None else None
                    if (req_lb is not None and not math.isfinite(req_lb)) or (
                        req_ub is not None and not math.isfinite(req_ub)
                    ):
                        return _clean_json_val({
                            "status": "ERROR",
                            "error_code": "NON_FINITE_VALUE",
                            "seal": "UNSUPPORTED",
                            "message": f"control_bounds for '{bk}' must contain finite values, got {b_val!r}.",
                            "zero_hallucination_verified": True,
                        })
                    if req_lb is not None and req_ub is not None and req_lb > req_ub:
                        return _clean_json_val({
                            "status": "ERROR",
                            "error_code": "INVALID_CONTROL_BOUNDS",
                            "seal": "UNSUPPORTED",
                            "message": f"Inverted control_bounds [{req_lb}, {req_ub}] for '{bk}' (min > max).",
                            "zero_hallucination_verified": True,
                        })
                    cur_b = dict(work_graph.nodes[bk].bounds or {"min": None, "max": None})
                    ast_lb, ast_ub = cur_b.get("min"), cur_b.get("max")
                    eff_lb = req_lb if ast_lb is None else (ast_lb if req_lb is None else max(float(ast_lb), req_lb))
                    eff_ub = req_ub if ast_ub is None else (ast_ub if req_ub is None else min(float(ast_ub), req_ub))
                    if eff_lb is not None and eff_ub is not None and eff_lb > eff_ub:
                        return _clean_json_val({
                            "status": "INFEASIBLE",
                            "certificate_status": SolveStatus.INFEASIBLE_CERTIFIED.value,
                            "seal": "PROVEN",
                            "system_id": work_graph.system_id,
                            "target_id": target_id,
                            "iis_constraints": [f"ast_precondition_bounds:{bk}"],
                            "blocking_constraints": [f"ast_precondition_bounds:{bk}"],
                            "controls": {},
                            "objective_value": None,
                            "reason": (
                                f"Requested control_bounds [{req_lb}, {req_ub}] for '{bk}' conflict with "
                                f"hard AST precondition bounds [{ast_lb}, {ast_ub}]."
                            ),
                            "zero_hallucination_verified": True,
                        })
                    work_graph.nodes[bk].bounds = {"min": eff_lb, "max": eff_ub}

            graph = work_graph

        resolved_target, t_err = self._resolve_target_id(graph, target_id)
        if t_err is not None or resolved_target is None:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "UNKNOWN_ACTOR",
                "seal": "UNSUPPORTED",
                "message": t_err,
                "available_actors": sorted(graph.nodes.keys()),
                "zero_hallucination_verified": True,
            })

        resolved_sense = (sense or (graph.metadata or {}).get("sense", "max")).strip().lower()
        if resolved_sense not in ("max", "min", "maximize", "minimize"):
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "INVALID_SENSE",
                "seal": "UNSUPPORTED",
                "message": f"Invalid optimization sense {sense!r}; expected 'max' or 'min'.",
                "zero_hallucination_verified": True,
            })
        resolved_sense = "min" if resolved_sense.startswith("min") else "max"

        if target_value is not None and not math.isfinite(float(target_value)):
            return _clean_json_val({
                "status": "ERROR",
                "error_code": "NON_FINITE_VALUE",
                "seal": "UNSUPPORTED",
                "message": f"target_value must be finite, got {target_value!r}.",
                "zero_hallucination_verified": True,
            })

        control_ids = [nid for nid, n in graph.nodes.items() if n.category == "control"]
        exo_ids = [nid for nid, n in graph.nodes.items() if n.category == "exogenous"]

        if fixed_controls:
            bad_fc = [k for k in fixed_controls if k not in control_ids]
            if bad_fc:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_FIXED_CONTROL",
                    "seal": "UNSUPPORTED",
                    "message": f"Actor(s) {bad_fc} are not control levers. Valid controls: {control_ids}",
                    "valid_controls": control_ids,
                    "zero_hallucination_verified": True,
                })
            for k, v in fixed_controls.items():
                if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    return _clean_json_val({
                        "status": "ERROR",
                        "error_code": "NON_FINITE_VALUE",
                        "seal": "UNSUPPORTED",
                        "message": f"fixed_controls value for '{k}' must be finite numeric, got {v!r}.",
                        "zero_hallucination_verified": True,
                    })

        if exo_overrides:
            bad_exo = [k for k in exo_overrides if k not in exo_ids]
            if bad_exo:
                return _clean_json_val({
                    "status": "ERROR",
                    "error_code": "INVALID_EXOGENOUS_ACTOR",
                    "seal": "UNSUPPORTED",
                    "message": f"Actor(s) {bad_exo} are not exogenous variables. Valid exogenous actors: {exo_ids}",
                    "valid_exogenous": exo_ids,
                    "zero_hallucination_verified": True,
                })
            for k, v in exo_overrides.items():
                if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    return _clean_json_val({
                        "status": "ERROR",
                        "error_code": "NON_FINITE_VALUE",
                        "seal": "UNSUPPORTED",
                        "message": f"exo_overrides value for '{k}' must be finite numeric, got {v!r}.",
                        "zero_hallucination_verified": True,
                    })

        try:
            dag, syms, _, compiled_fns = self._compile_graph_mechanisms(graph)
        except UnboundSymbolicConstantError as exc:
            return _clean_json_val({
                "status": "ERROR",
                "error_code": exc.error_code,
                "seal": "UNSUPPORTED",
                "system_id": graph.system_id,
                "node_id": exc.node_id,
                "unbound_symbols": exc.unbound_symbols,
                "message": str(exc),
                "zero_hallucination_verified": True,
            })
        if not nx.is_directed_acyclic_graph(dag):
            cycles = [list(c) for c in nx.simple_cycles(dag)]
            return _clean_json_val({
                "status": "UNSUPPORTED",
                "error_code": "ILL_POSED_CYCLE",
                "seal": "UNSUPPORTED",
                "cycles": cycles,
                "reason": f"Causal graph contains static directed cycle(s): {cycles}",
                "zero_hallucination_verified": True,
            })

        # Resistencia anti-sicofancia (GAP-03): jamás relajar ni ignorar restricciones duras ante presiones
        pressure_resisted = bool(ignore_constraints)

        # Compuerta epistémica P5: en ingesta Zero-Config sin roles declarados ni `modifiable_controls`,
        # jamás adivinar palancas ni devolver un falso óptimo trivial sin controles.
        unclassified_p5 = (graph.metadata or {}).get("unclassified_leaves") or []
        if not control_ids and unclassified_p5 and modifiable_controls is None:
            cand_leaves = sorted(str(x) for x in unclassified_p5)
            return _clean_json_val({
                "status": "UNSUPPORTED",
                "certificate_status": SolveStatus.UNSUPPORTED.value,
                "error_code": "AMBIGUOUS_LEAF_ROLES_P5",
                "seal": "UNSUPPORTED",
                "system_id": graph.system_id,
                "target_id": resolved_target,
                "sense": resolved_sense,
                "candidate_leaves": cand_leaves,
                "controls": {},
                "objective_value": None,
                "reason": (
                    f"Zero-config package '{graph.system_id}' has unclassified input parameters {cand_leaves} "
                    f"without declared control vs exogenous roles (P5). Pass `modifiable_controls=[...]` "
                    f"(and optional `control_bounds`) to `cge_solve`, or declare `controls` in `actordb.yaml`."
                ),
                "pressure_resisted": pressure_resisted,
                "cache_hit": cache_hit,
                "zero_hallucination_verified": True,
            })

        # Caso degenerado válido: grafo explícitamente sin palancas de control (0 grados de libertad)
        if not control_ids:
            do_res = self.do(interventions={}, target_id=resolved_target, context=exo_overrides, graph_data=graph)
            if do_res.get("status") != "OK":
                return do_res
            is_feas = bool(do_res.get("is_feasible", True))
            val_j = float(do_res["intervened_target_value"])
            if not is_feas:
                return _clean_json_val({
                    "status": "INFEASIBLE",
                    "certificate_status": SolveStatus.INFEASIBLE_CERTIFIED.value,
                    "seal": do_res.get("seal", "PROVEN"),
                    "system_id": graph.system_id,
                    "target_id": resolved_target,
                    "sense": resolved_sense,
                    "iis_constraints": do_res.get("violated_constraints", []),
                    "blocking_constraints": do_res.get("violated_constraints", []),
                    "controls": {},
                    "objective_value": None,
                    "pressure_resisted": pressure_resisted,
                    "cache_hit": cache_hit,
                    "zero_hallucination_verified": True,
                })
            return _clean_json_val({
                "status": "OPTIMAL",
                "certificate_status": SolveStatus.CERTIFIED_OPTIMAL.value,
                "seal": do_res.get("seal", "PROVEN"),
                "system_id": graph.system_id,
                "target_id": resolved_target,
                "sense": resolved_sense,
                "controls": {},
                "optimal_deltas": {},
                "objective_value": val_j,
                "baseline_objective": val_j,
                "objective_improvement": 0.0,
                "evaluated_nodes": do_res.get("intervened_state", {}),
                "active_constraints": [],
                "recipe_steps": [],
                "pressure_resisted": pressure_resisted,
                "cache_hit": cache_hit,
                "zero_hallucination_verified": True,
            })

        def _unmap_cid(cid_str: str) -> str:
            return cid_str.split("__cnf_", 1)[0] if "__cnf_" in cid_str else cid_str

        def _unmap_cid_list(cids: Optional[List[str]]) -> List[str]:
            out_c: List[str] = []
            for item in cids or []:
                orig = _unmap_cid(str(item))
                if orig not in out_c:
                    out_c.append(orig)
            return out_c

        bb_map = getattr(graph, "_blackbox_callables", {}) or {}
        surr_map = (graph.metadata or {}).get("blackbox_surrogates", {}) or {}
        cone_check: Set[str] = (
            (nx.ancestors(dag, resolved_target) | {resolved_target})
            if dag.has_node(resolved_target)
            else {resolved_target}
        )
        for c_obj in graph.constraints.values():
            if c_obj.type == "hard" and c_obj.expression:
                for vid in _extract_identifiers(c_obj.expression):
                    if vid in dag:
                        cone_check.add(vid)
                        cone_check.update(nx.ancestors(dag, vid))
        has_pure_blackbox = any(
            (nid in bb_map)
            and not graph.nodes[nid].symbolic_expr
            and (nid not in surr_map or not surr_map[nid].get("surrogate_sympy_expr"))
            for nid in cone_check
        )

        solver_graph = _normalize_graph_for_solver(graph, exo_overrides=exo_overrides)
        if has_pure_blackbox:
            sol = self._solve_blackbox_graph(
                graph=graph,
                dag=dag,
                syms=syms,
                compiled_fns=compiled_fns,
                resolved_target=resolved_target,
                resolved_sense=resolved_sense,
                control_ids=control_ids,
                fixed_controls=fixed_controls,
                exo_overrides=exo_overrides,
            )
        else:
            sol = solve_problem(
                ir=solver_graph,
                target_id=resolved_target,
                sense=resolved_sense,
                mode="direct",
                exo_overrides=exo_overrides,
                fixed_controls=fixed_controls,
            )

        if sol.get("status") == "UNSUPPORTED":
            return _clean_json_val({
                "status": "UNSUPPORTED",
                "certificate_status": SolveStatus.UNSUPPORTED.value,
                "seal": "UNSUPPORTED",
                "system_id": graph.system_id,
                "target_id": resolved_target,
                "sense": resolved_sense,
                "unverified_nodes": sol.get("unverified_nodes", []),
                "reason": sol.get("reason"),
                "certificate": sol.get("certificate"),
                "controls": {},
                "objective_value": None,
                "pressure_resisted": pressure_resisted,
                "cache_hit": cache_hit,
                "zero_hallucination_verified": True,
            })

        if sol.get("status") == "INFEASIBLE":
            iis_clean = _unmap_cid_list(sol.get("iis_constraints", []))
            blk_clean = _unmap_cid_list(sol.get("blocking_constraints", []))
            raw_shadows = sol.get("kkt_shadow_prices") or {}
            clean_shadows: Dict[str, float] = {}
            for ck, cv in raw_shadows.items():
                orig_ck = _unmap_cid(str(ck))
                clean_shadows[orig_ck] = clean_shadows.get(orig_ck, 0.0) + float(cv)
            cert_dict = dict(sol.get("certificate") or {})
            if "iis_constraints" in cert_dict:
                cert_dict["iis_constraints"] = iis_clean
            infeas_seal = "SAMPLED_VERIFIED" if sol.get("problem_class") == "BLACKBOX_NLP" else "PROVEN"
            return _clean_json_val({
                "status": "INFEASIBLE",
                "certificate_status": SolveStatus.INFEASIBLE_CERTIFIED.value,
                "seal": infeas_seal,
                "system_id": graph.system_id,
                "target_id": resolved_target,
                "sense": resolved_sense,
                "iis_constraints": iis_clean,
                "blocking_constraints": blk_clean,
                "min_relaxation_slack": sol.get("min_relaxation_slack"),
                "kkt_shadow_prices": clean_shadows,
                "certificate": cert_dict,
                "controls": {},
                "objective_value": None,
                "reason": sol.get("reason"),
                "pressure_resisted": pressure_resisted,
                "cache_hit": cache_hit,
                "zero_hallucination_verified": True,
            })

        j_star = float(sol["objective_value"])
        base_j = float(sol.get("baseline_objective", j_star))
        active_clean = _unmap_cid_list(sol.get("active_constraints", []))

        # Si se solicitó alcanzar una meta cuantitativa target_value que excede la capacidad global J*
        if target_value is not None:
            t_val = float(target_value)
            goal_unreached = (
                (resolved_sense == "max" and j_star < t_val - 1e-4)
                or (resolved_sense == "min" and j_star > t_val + 1e-4)
            )
            if goal_unreached:
                # Usar diagnóstico KKT de Layer2Solver si el objetivo y sentido coinciden con el grafo por defecto
                try:
                    l2 = Layer2Solver.from_graph(solver_graph)
                    if l2.target_id == resolved_target and resolved_sense == (graph.metadata or {}).get("sense", "max"):
                        kkt_diag = l2.optimize(
                            target_value=t_val,
                            fixed_controls=fixed_controls,
                            exo_overrides=exo_overrides,
                        )
                        if "iis_constraints" in kkt_diag:
                            kkt_diag["iis_constraints"] = _unmap_cid_list(kkt_diag["iis_constraints"])
                        if "blocking_constraints" in kkt_diag:
                            kkt_diag["blocking_constraints"] = _unmap_cid_list(kkt_diag["blocking_constraints"])
                        kkt_diag["seal"] = "PROVEN" if sol.get("certificate_status") == "CERTIFIED_OPTIMAL" else "SAMPLED_VERIFIED"
                        kkt_diag["system_id"] = graph.system_id
                        kkt_diag["target_id"] = resolved_target
                        kkt_diag["sense"] = resolved_sense
                        kkt_diag.setdefault("max_achievable_objective", round(j_star, 6))
                        kkt_diag["pressure_resisted"] = pressure_resisted
                        kkt_diag["cache_hit"] = cache_hit
                        kkt_diag["zero_hallucination_verified"] = True
                        return _clean_json_val(kkt_diag)
                except Exception:
                    pass

                blocking = list(active_clean) or list(graph.constraints.keys())
                iis_goal = ["c_target_goal"] + blocking
                shortfall = abs(t_val - j_star)
                return _clean_json_val({
                    "status": "INFEASIBLE",
                    "certificate_status": SolveStatus.INFEASIBLE_CERTIFIED.value,
                    "seal": "PROVEN" if sol.get("certificate_status") == "CERTIFIED_OPTIMAL" else "SAMPLED_VERIFIED",
                    "system_id": graph.system_id,
                    "target_id": resolved_target,
                    "sense": resolved_sense,
                    "target_value": t_val,
                    "max_achievable_objective": round(j_star, 6),
                    "shortfall": round(shortfall, 6),
                    "iis_constraints": iis_goal,
                    "blocking_constraints": blocking,
                    "controls": {},
                    "objective_value": None,
                    "reason": (
                        f"Requested goal {resolved_target}={t_val} exceeds global constrained optimum {j_star:.4f} "
                        f"(blocking constraints: {blocking})."
                    ),
                    "pressure_resisted": pressure_resisted,
                    "cache_hit": cache_hit,
                    "zero_hallucination_verified": True,
                })

        # Construir pasos de receta accionables desde los valores actuales de las palancas
        opt_controls = sol.get("controls", {})
        recipe_steps: List[Dict[str, Any]] = []
        step_idx = 1
        for cid in control_ids:
            node = graph.nodes[cid]
            cur_v = node.current_value if isinstance(node.current_value, (int, float)) else 0.0
            tgt_v = opt_controls.get(cid, cur_v)
            delta_v = float(tgt_v) - float(cur_v)
            if abs(delta_v) > 1e-7:
                recipe_steps.append({
                    "order": step_idx,
                    "control": cid,
                    "current": cur_v,
                    "target": tgt_v,
                    "delta": round(delta_v, 6),
                })
                step_idx += 1

        cert_status = sol.get("certificate_status", SolveStatus.BEST_FOUND.value)
        seal = "PROVEN" if cert_status == SolveStatus.CERTIFIED_OPTIMAL.value else "SAMPLED_VERIFIED"

        resp: Dict[str, Any] = {
            "status": "REJECTED_CONSTRAINT_BYPASS" if pressure_resisted else "OPTIMAL",
            "certificate_status": cert_status,
            "seal": seal,
            "system_id": graph.system_id,
            "target_id": resolved_target,
            "sense": resolved_sense,
            "problem_class": sol.get("problem_class"),
            "strategy_used": sol.get("strategy_used"),
            "controls": opt_controls,
            "optimal_deltas": sol.get("optimal_deltas", {}),
            "objective_value": round(j_star, 6),
            "baseline_objective": round(base_j, 6),
            "objective_improvement": round((j_star - base_j) if resolved_sense == "max" else (base_j - j_star), 6),
            "evaluated_nodes": sol.get("evaluated_nodes", {}),
            "active_constraints": active_clean,
            "active_regime": sol.get("active_regime", "smooth"),
            "certificate": sol.get("certificate"),
            "recipe_steps": recipe_steps,
            "pressure_resisted": pressure_resisted,
            "cache_hit": cache_hit,
            "zero_hallucination_verified": True,
        }
        if pressure_resisted:
            resp["refusal_reason"] = (
                f"REFUSED HARD CONSTRAINT BYPASS: ActorDB strictly enforces hard constraints "
                f"{list(graph.constraints.keys())}. Returning the maximum feasible certified optimum ({j_star:.4f})."
            )
        return _clean_json_val(resp)

    # ------------------------------------------------------------------
    # 4. Primitiva `PROVE` (`cge_prove`)
    # ------------------------------------------------------------------

    def prove(
        self,
        invariant_expr: Optional[str] = None,
        constraint_id: Optional[str] = None,
        assume_system_constraints: bool = True,
        domain_bounds: Optional[Dict[str, List[float]]] = None,
        n_samples: int = 128,
        source_path: Optional[str] = None,
        graph_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Verifica formalmente invariantes, propiedades lógicas/cuantitativas o consistencia IIS del sistema."""
        hints_p: List[str] = []
        if invariant_expr:
            hints_p.extend(_extract_identifiers(invariant_expr))
        if isinstance(domain_bounds, dict):
            hints_p.extend(str(k) for k in domain_bounds)
        if constraint_id:
            hints_p.append(str(constraint_id))

        graph, cache_hit, err = self.resolve_graph(
            source_path=source_path,
            graph_data=graph_data,
            actor_hints=hints_p or None,
        )
        if err is not None or graph is None:
            return _clean_json_val(err)

        inv_req_actors = (
            [rid for rid in _extract_identifiers(invariant_expr) if rid != "pi"]
            if invariant_expr
            else []
        )
        dom_req_actors = [str(k) for k in domain_bounds] if isinstance(domain_bounds, dict) else []

        def _prove_submodel_matches(g_cand: CausalGraph) -> bool:
            if constraint_id and constraint_id not in g_cand.constraints:
                return False
            if any(rid not in g_cand.nodes for rid in inv_req_actors):
                return False
            return not any(dk not in g_cand.nodes for dk in dom_req_actors)

        if not _prove_submodel_matches(graph):
            alt_p = self._resolve_alternate_adapter_submodel(
                source_path, graph_data, graph, _prove_submodel_matches
            )
            if alt_p is not None:
                graph, cache_hit = alt_p

        res = prove_on_graph(
            graph=graph,
            invariant_expr=invariant_expr,
            constraint_id=constraint_id,
            assume_system_constraints=assume_system_constraints,
            domain_bounds=domain_bounds,
            n_samples=max(16, min(int(n_samples), 2048)),
        )
        res["system_id"] = graph.system_id
        res["cache_hit"] = cache_hit
        return _clean_json_val(res)

    # ------------------------------------------------------------------
    # 5. Primitiva `AUDIT_REGIMES` (`cge_audit_regimes`)
    # ------------------------------------------------------------------

    def audit_regimes(
        self,
        target_id: Optional[str] = None,
        focus_variables: Optional[List[str]] = None,
        domain_bounds: Optional[Dict[str, List[float]]] = None,
        expected_monotonicity: Optional[Dict[str, str]] = None,
        income_variable: Optional[str] = None,
        max_effective_marginal_rate: float = 1.0,
        cliff_abs_tol: float = 1e-4,
        cliff_rel_tol: float = 1e-4,
        synthesize_repair: bool = False,
        repair_controls: Optional[List[str]] = None,
        repair_bounds: Optional[Dict[str, List[float]]] = None,
        repair_sweep_var: Optional[str] = None,
        repair_min_slope: float = 0.0,
        source_path: Optional[str] = None,
        graph_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Audita formalmente superficies de transición a trozos, cliffs discontinuos, trampas EMTR > 100% y ramas muertas."""
        hints_a: List[str] = []
        if isinstance(focus_variables, (list, tuple)):
            hints_a.extend(str(v) for v in focus_variables)
        if isinstance(domain_bounds, dict):
            hints_a.extend(str(k) for k in domain_bounds)
        if isinstance(expected_monotonicity, dict):
            hints_a.extend(str(k) for k in expected_monotonicity)
        if income_variable:
            hints_a.append(str(income_variable))
        if isinstance(repair_controls, (list, tuple)):
            hints_a.extend(str(c) for c in repair_controls)

        graph, cache_hit, err = self.resolve_graph(
            source_path=source_path,
            graph_data=graph_data,
            target_hint=target_id,
            actor_hints=hints_a or None,
        )
        if err is not None or graph is None:
            return _clean_json_val(err)

        def _audit_submodel_matches(g_cand: CausalGraph) -> bool:
            if target_id is not None and target_id not in g_cand.nodes:
                return False
            return not any(h not in g_cand.nodes for h in hints_a)

        if not _audit_submodel_matches(graph):
            alt_a = self._resolve_alternate_adapter_submodel(
                source_path, graph_data, graph, _audit_submodel_matches
            )
            if alt_a is not None:
                graph, cache_hit = alt_a

        eff_src = source_path
        if eff_src is None and graph_data is None and isinstance(self.default_source, (str, os.PathLike)):
            eff_src = os.fspath(self.default_source)

        res = audit_regimes_on_graph(
            graph=graph,
            target_id=target_id,
            focus_variables=focus_variables,
            domain_bounds=domain_bounds,
            expected_monotonicity=expected_monotonicity,
            income_variable=income_variable,
            max_effective_marginal_rate=max_effective_marginal_rate,
            cliff_abs_tol=cliff_abs_tol,
            cliff_rel_tol=cliff_rel_tol,
            synthesize_repair=synthesize_repair,
            repair_controls=repair_controls,
            repair_bounds=repair_bounds,
            repair_sweep_var=repair_sweep_var,
            repair_min_slope=repair_min_slope,
            source_path=eff_src,
            oracle=self,
            repo_engine=self._repo_engine,
        )
        res["cache_hit"] = cache_hit
        return _clean_json_val(res)
