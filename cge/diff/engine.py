"""Motor de Causal Diff (`cge/diff/engine.py`) para CI/CD y Gobernanza Causal en ActorDB.

Compara formalmente dos estados de un sistema (`base` M_0 vs `head` M_1) y diagnostica:
1. Regresiones de invariantes (roturas de conservación T2, relajación o eliminación de restricciones
   duras, violaciones nominales/universales, colapso de factibilidad con IIS, discrepancias doc-código T3,
   regresiones epistémicas de fidelidad y ciclos algebraicos mal planteados Lambda=0).
2. Alteraciones de optimalidad de políticas (degradación o mejora de J* respetando max/min, desplazamiento
   de palancas óptimas X*, evaluación cruzada de arrepentimiento/factibilidad de X*_base sobre M_1 y trampas T4).
3. Adición o desconexión de actores muertos (huérfanos estructurales T1-A, cancelaciones algebraicas T1-B
   y palancas de control desconectadas T1-C).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import networkx as nx
import sympy as sp

from ..audit import SystemAuditor
from ..ingest import ASTIngestPipeline, compile_source_to_ir
from ..ingest_adapters.engine import GENERIC_PACKAGE_REPO_ID, RepositoryCausalEngine
from ..mcp.oracle import ActorDBOracle, _looks_like_inline_code
from ..mcp.prover import (
    _MATH_FUNC_LOCALS,
    _clean_json_val,
    _compute_leaf_bounds,
    _extract_identifiers,
    evaluate_constraint_at_state,
    prove_on_graph,
)
from ..schema import CausalGraph, Edge, Node, SourceReference


class CausalDiffError(ValueError):
    """Excepción formal emitida ante entradas o referencias Git inválidas en Causal Diff."""


class DiffVerdict(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass
class CausalDiffReport:
    """Informe formal determinista de diferencias causales Delta M = M_head - M_base."""

    base_system_id: str
    head_system_id: str
    verdict: str
    has_regressions: bool
    is_semantically_equivalent: bool
    summary: Dict[str, Any]
    invariant_regressions: List[Dict[str, Any]] = field(default_factory=list)
    invariants_fixed: List[Dict[str, Any]] = field(default_factory=list)
    policy_optimality: Dict[str, Any] = field(default_factory=dict)
    dead_nodes: Dict[str, Any] = field(default_factory=dict)
    structural_diff: Dict[str, Any] = field(default_factory=dict)
    epistemic_diff: Dict[str, Any] = field(default_factory=dict)
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    git_metadata: Optional[Dict[str, Any]] = None

    @property
    def policy_diff(self) -> Dict[str, Any]:
        return self.policy_optimality

    @property
    def dead_nodes_diff(self) -> Dict[str, Any]:
        return self.dead_nodes

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "base_system_id": self.base_system_id,
            "head_system_id": self.head_system_id,
            "verdict": self.verdict,
            "has_regressions": bool(self.has_regressions),
            "is_semantically_equivalent": bool(self.is_semantically_equivalent),
            "summary": self.summary,
            "invariant_regressions": self.invariant_regressions,
            "invariants_fixed": self.invariants_fixed,
            "policy_optimality": self.policy_optimality,
            "dead_nodes": self.dead_nodes,
            "structural_diff": self.structural_diff,
            "epistemic_diff": self.epistemic_diff,
            "diagnostics": self.diagnostics,
        }
        if self.git_metadata is not None:
            d["git_metadata"] = self.git_metadata
        return _clean_json_val(d)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        lines = [
            f"# Causal Diff Report (`{self.base_system_id}` -> `{self.head_system_id}`)",
            f"- **Verdict:** `{self.verdict}`",
            f"- **Has Regressions:** `{self.has_regressions}`",
            f"- **Semantically Equivalent:** `{self.is_semantically_equivalent}`",
        ]
        if self.git_metadata:
            lines.append(
                f"- **Git Refs:** `{self.git_metadata.get('base_ref')}` ({str(self.git_metadata.get('base_commit', ''))[:8]}) "
                f"-> `{self.git_metadata.get('head_ref')}` ({str(self.git_metadata.get('head_commit', ''))[:8]})"
            )
        lines.append("")
        lines.append("## 1. Invariant Regressions")
        if not self.invariant_regressions:
            lines.append("- None detected.")
        else:
            for item in self.invariant_regressions:
                lines.append(f"- **[{item.get('severity', 'critical').upper()}] `{item.get('code')}`**: {item.get('reason')}")

        lines.append("")
        lines.append("## 2. Policy Optimality")
        po = self.policy_optimality
        lines.append(
            f"- **Target (`{po.get('sense', 'max')}` `{po.get('target_id')}`):** "
            f"`{po.get('base_status')}` ({po.get('base_optimal_value')}) -> "
            f"`{po.get('head_status')}` ({po.get('head_optimal_value')}) "
            f"[direction: `{po.get('direction')}`, policy_changed: `{po.get('policy_changed')}`]"
        )

        lines.append("")
        lines.append("## 3. Dead Nodes")
        added_dn = self.dead_nodes.get("added_dead_nodes", [])
        if not added_dn:
            lines.append("- Zero dead actors added.")
        else:
            for dn in added_dn:
                lines.append(f"- **`{dn['node']}`** (`{dn['subtype']}`, `{dn['origin']}`): {dn['reason']}")
        return "\n".join(lines)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.to_dict()


_IGNORED_DIFF_DIRS = frozenset({
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "node_modules", ".agents",
})


def _is_link_or_junction(p: Path) -> bool:
    """Detecta enlaces simbólicos o junctions NTFS para delegar de forma segura al camino completo."""
    try:
        return p.is_symlink() or bool(hasattr(p, "is_junction") and p.is_junction())
    except OSError:
        return True


def _directories_byte_identical(dir_a: Path, dir_b: Path) -> bool:
    """Verifica equivalencia exacta byte a byte (subdirectorios + rutas relativas + SHA-256) entre dos directorios."""
    if not dir_a.is_dir() or not dir_b.is_dir():
        return False

    def _scan_tree(root_dir: Path) -> Optional[Tuple[Set[str], Dict[str, Tuple[Path, int]]]]:
        rel_dirs: Set[str] = set()
        out_files: Dict[str, Tuple[Path, int]] = {}
        for cur_root, dirs, files in os.walk(root_dir, followlinks=False):
            kept_dirs = sorted(d for d in dirs if d not in _IGNORED_DIFF_DIRS)
            for d in kept_dirs:
                dpath = Path(cur_root) / d
                if _is_link_or_junction(dpath):
                    return None
                rel_dirs.add(dpath.relative_to(root_dir).as_posix())
            dirs[:] = kept_dirs
            for fname in sorted(files):
                if fname.lower().endswith((".pyc", ".pyo")):
                    continue
                fpath = Path(cur_root) / fname
                if _is_link_or_junction(fpath):
                    return None
                rel = fpath.relative_to(root_dir).as_posix()
                out_files[rel] = (fpath, fpath.stat().st_size)
        return rel_dirs, out_files

    try:
        scan_a = _scan_tree(dir_a)
        scan_b = _scan_tree(dir_b)
        if scan_a is None or scan_b is None:
            return False
        dirs_a, map_a = scan_a
        dirs_b, map_b = scan_b
        if dirs_a != dirs_b or len(map_a) != len(map_b):
            return False
        for rel, (pa, size_a) in map_a.items():
            entry_b = map_b.get(rel)
            if entry_b is None or entry_b[1] != size_a:
                return False
            if hashlib.sha256(pa.read_bytes()).digest() != hashlib.sha256(entry_b[0].read_bytes()).digest():
                return False
        return True
    except OSError:
        return False


def _changed_rel_py_files(dir_a: Path, dir_b: Path) -> Set[str]:
    """Devuelve las rutas POSIX relativas de archivos `.py` añadidos, eliminados o modificados entre `dir_a` y `dir_b`."""
    if not dir_a.is_dir() or not dir_b.is_dir():
        return set()

    def _collect_py(root_dir: Path) -> Dict[str, Tuple[Path, int]]:
        out: Dict[str, Tuple[Path, int]] = {}
        for cur_root, dirs, files in os.walk(root_dir, followlinks=False):
            dirs[:] = sorted(
                d for d in dirs if d not in _IGNORED_DIFF_DIRS and not _is_link_or_junction(Path(cur_root) / d)
            )
            for fname in sorted(files):
                if not fname.lower().endswith(".py"):
                    continue
                fpath = Path(cur_root) / fname
                if _is_link_or_junction(fpath):
                    continue
                rel = fpath.relative_to(root_dir).as_posix()
                try:
                    out[rel] = (fpath, fpath.stat().st_size)
                except OSError:
                    continue
        return out

    map_a = _collect_py(dir_a)
    map_b = _collect_py(dir_b)
    changed: Set[str] = (set(map_a.keys()) ^ set(map_b.keys()))
    for rel in set(map_a.keys()) & set(map_b.keys()):
        pa, sz_a = map_a[rel]
        pb, sz_b = map_b[rel]
        if sz_a != sz_b:
            changed.add(rel)
            continue
        try:
            if hashlib.sha256(pa.read_bytes()).digest() != hashlib.sha256(pb.read_bytes()).digest():
                changed.add(rel)
        except OSError:
            changed.add(rel)
    return changed


def _resolve_identical_dir_mode(
    base: Union[CausalGraph, Dict[str, Any], str, Path],
    head: Union[CausalGraph, Dict[str, Any], str, Path],
) -> Tuple[bool, bool]:
    """Evalúa equivalencia SHA-256 byte a byte e identidad de nombre/enrutamiento entre directorios `base` y `head`.

    Retorna `(same_dir_bytes, same_dir_identity)`:
    - `same_dir_bytes`: ambos directorios existen, coinciden byte a byte (incluyendo subdirectorios) y enrutan
      exactamente al mismo adaptador.
    - `same_dir_identity`: además comparten tanto `Path.resolve().name` como `os.path.basename(os.path.normpath(...))`
      sin enlaces simbólicos/junctions ni alias `.`/`..`, garantizando `base_system_id == head_system_id` y rutas
      relativas idénticas sin requerir doble compilación.
    """
    if not isinstance(base, (str, Path)) or not isinstance(head, (str, Path)):
        return False, False
    base_s = str(base).strip()
    head_s = str(head).strip()
    if not base_s or not head_s or not os.path.isdir(base_s) or not os.path.isdir(head_s):
        return False, False
    base_p = Path(base_s)
    head_p = Path(head_s)
    if not _directories_byte_identical(base_p, head_p):
        return False, False

    base_res = base_p.resolve()
    head_res = head_p.resolve()
    repo_eng = RepositoryCausalEngine()
    spec_b = repo_eng.resolve_adapter_source(base_s)
    spec_h = repo_eng.resolve_adapter_source(head_s)
    if (spec_b is None) != (spec_h is None):
        return False, False
    if spec_b is not None and spec_h is not None:
        if "error_code" in spec_b or "error_code" in spec_h:
            return False, False
        if (
            spec_b.get("repo_id") != spec_h.get("repo_id")
            or spec_b.get("explicit_submodel") != spec_h.get("explicit_submodel")
            or spec_b.get("file_hint") != spec_h.get("file_hint")
        ):
            return False, False
        if Path(spec_b["repo_dir"]).resolve() != base_res or Path(spec_h["repo_dir"]).resolve() != head_res:
            return False, False

    raw_name_b = os.path.basename(os.path.normpath(base_s))
    raw_name_h = os.path.basename(os.path.normpath(head_s))
    same_identity = (
        base_res.name == head_res.name
        and raw_name_b == raw_name_h
        and raw_name_b not in ("", ".", "..")
        and not _is_link_or_junction(base_p)
        and not _is_link_or_junction(head_p)
    )
    return True, same_identity


def load_causal_graph(
    source: Union[CausalGraph, Dict[str, Any], str, Path],
    entrypoint: Optional[str] = None,
    system_id: Optional[str] = None,
) -> CausalGraph:
    """Normaliza cualquier representación válida (CausalGraph, dict, ruta o código Python) a `CausalGraph`."""
    if isinstance(source, CausalGraph):
        return source
    if isinstance(source, dict):
        if "nodes" not in source:
            raise CausalDiffError("Dictionary input is missing required 'nodes' key.")
        try:
            g = CausalGraph.from_dict(source)
            if system_id:
                g.system_id = system_id
            return g
        except Exception as exc:
            raise CausalDiffError(f"Invalid CausalGraph dictionary: {exc}") from exc

    if isinstance(source, (str, Path)):
        s = str(source).strip()
        if not s:
            raise CausalDiffError("Source string cannot be empty.")
        if entrypoint is None and s.rfind(":") > 1 and not _looks_like_inline_code(s):
            p_cand, fn_cand = s.rsplit(":", 1)
            if fn_cand.isidentifier() and os.path.exists(p_cand):
                s = p_cand
                entrypoint = fn_cand

        repo_eng = RepositoryCausalEngine()
        adapter_spec = repo_eng.resolve_adapter_source(s)
        if adapter_spec is not None:
            if "error_code" in adapter_spec:
                raise CausalDiffError(adapter_spec["message"])
            try:
                adapter = repo_eng.get_adapter(adapter_spec["repo_id"], str(adapter_spec["repo_dir"]))
                if adapter is None:
                    raise CausalDiffError(f"No causal adapter registered for '{adapter_spec['repo_id']}'.")
                sub_sel = adapter_spec["explicit_submodel"]
                f_hint = adapter_spec["file_hint"]
                if sub_sel is None and entrypoint:
                    ep_s = entrypoint.strip()
                    if ":" in ep_s:
                        f_part, fn_part = ep_s.rsplit(":", 1)
                        if fn_part.isidentifier() and (
                            f_part.lower().endswith(".py") or "/" in f_part or "\\" in f_part
                        ):
                            f_hint = f_hint or f_part
                            sub_sel = fn_part
                    if sub_sel is None:
                        avail = adapter.list_submodels() if hasattr(adapter, "list_submodels") else []
                        ext_obj = getattr(adapter, "extractor", None)
                        ext_fns = getattr(ext_obj, "functions", {}) if ext_obj is not None else {}
                        ext_qfns = getattr(ext_obj, "qualified_functions", {}) if ext_obj is not None else {}
                        if ep_s in avail or ep_s in ext_fns or ep_s in ext_qfns:
                            sub_sel = ep_s
                        elif ep_s.lower().endswith(".py") or "/" in ep_s or "\\" in ep_s:
                            f_hint = ep_s
                        else:
                            sub_sel = ep_s
                g = adapter.build_causal_graph(submodel=sub_sel, file_hint=f_hint)
                if system_id:
                    g.system_id = system_id
                return g
            except CausalDiffError:
                raise
            except Exception as exc:
                raise CausalDiffError(f"Failed to compile adapter source '{s}': {exc}") from exc

        if os.path.isdir(s):
            g = ASTIngestPipeline(s, entrypoint=entrypoint).run()
            if system_id:
                g.system_id = system_id
            g.metadata["source_path"] = s
            return g
        if os.path.isfile(s):
            if s.lower().endswith(".json"):
                with open(s, encoding="utf-8") as f:
                    data = json.load(f)
                g = CausalGraph.from_dict(data)
                if system_id:
                    g.system_id = system_id
                return g
            g = compile_source_to_ir(s, entrypoint=entrypoint, system_id=system_id)
            return g
        if _looks_like_inline_code(s):
            g = compile_source_to_ir(s, entrypoint=entrypoint, system_id=system_id)
            if not g.nodes:
                raise CausalDiffError("Inline source code produced an empty CausalGraph (0 nodes).")
            return g
        raise CausalDiffError(f"Source path '{s}' does not exist on disk and is not valid inline Python code.")

    raise CausalDiffError(f"Unsupported graph source type: {type(source).__name__}")


def _are_symbolic_exprs_equivalent(expr_a: Optional[str], expr_b: Optional[str]) -> bool:
    """Determina si dos expresiones simbólicas son algebraicamente idénticas aunque difieran sintácticamente."""
    if expr_a is None and expr_b is None:
        return True
    if expr_a is None or expr_b is None:
        return False
    sa = expr_a.strip()
    sb = expr_b.strip()
    if sa == sb:
        return True

    names = set(_extract_identifiers(sa)) | set(_extract_identifiers(sb))
    local_syms: Dict[str, Any] = {
        "pi": sp.pi,
        **_MATH_FUNC_LOCALS,
        **{n: (sp.pi if n == "pi" else sp.Symbol(n, real=True)) for n in names},
    }
    try:
        ea = sp.sympify(sa, locals=local_syms)
        eb = sp.sympify(sb, locals=local_syms)
        if ea == eb:
            return True
        free_syms = sorted(ea.free_symbols | eb.free_symbols, key=str)
        if not free_syms:
            return abs(float(ea.evalf()) - float(eb.evalf())) <= 1e-12

        # Falsificación numérica rápida O(|DAG|) antes de invocar simplificación simbólica costosa
        for base_pt in (0.37, 0.83, 1.79, 3.47):
            subs_f = {
                sym_i: sp.Float(base_pt + 0.29 * idx_s, 30)
                for idx_s, sym_i in enumerate(free_syms)
            }
            subs_f[sp.pi] = sp.pi.evalf(30)
            try:
                va_c = ea.xreplace(subs_f).evalf(30)
                vb_c = eb.xreplace(subs_f).evalf(30)
                if va_c.is_real and vb_c.is_real and va_c.is_finite and vb_c.is_finite:
                    va_f = float(va_c)
                    vb_f = float(vb_c)
                    if abs(va_f - vb_f) > 1e-7 * max(1.0, abs(va_f), abs(vb_f)):
                        return False
            except Exception:
                continue

        diff = ea - eb
        if not diff.has(sp.Piecewise, sp.Min, sp.Max):
            if len(sa) + len(sb) <= 800:
                simp = sp.simplify(diff)
                if simp == 0:
                    return True
                if simp.is_Number and abs(float(simp.evalf())) <= 1e-12:
                    return True
        elif diff.count(sp.Piecewise) <= 3 and len(sa) + len(sb) <= 600:
            folded = sp.simplify(sp.piecewise_fold(diff))
            if folded == 0:
                return True
        if len(sa) + len(sb) <= 600 and bool(ea.equals(eb)):
            return True
    except Exception:
        return False
    return False


def _substitute_graph_target_to_leaves(graph: CausalGraph, target_id: str) -> Optional[str]:
    """Sustituye nodos `state` simbólicos intermedios hacia las hojas del DAG cuando no hay cajas negras."""
    if target_id not in graph.nodes:
        return None
    if getattr(graph, "_blackbox_callables", None):
        return None
    dag = nx.DiGraph()
    for nid in graph.nodes:
        dag.add_node(nid)
    for ed in graph.edges:
        if ed.type != "empirical_data" and ed.source in graph.nodes and ed.target in graph.nodes:
            dag.add_edge(ed.source, ed.target)
    if not nx.is_directed_acyclic_graph(dag):
        return None
    cone = {target_id} | nx.ancestors(dag, target_id)
    local_syms: Dict[str, Any] = {
        "pi": sp.pi,
        **_MATH_FUNC_LOCALS,
        **{nid: (sp.pi if nid == "pi" else sp.Symbol(nid, real=True)) for nid in cone},
    }
    subs_map: Dict[sp.Symbol, sp.Expr] = {}
    try:
        for nid in nx.topological_sort(dag):
            if nid not in cone:
                continue
            n_obj = graph.nodes[nid]
            sym_n = local_syms[nid]
            if n_obj.category in ("exogenous", "control"):
                subs_map[sym_n] = sym_n
            else:
                if not n_obj.symbolic_expr:
                    return None
                parsed = sp.sympify(n_obj.symbolic_expr, locals=local_syms)
                subs_map[sym_n] = parsed.xreplace(subs_map)
        t_expr = subs_map.get(local_syms[target_id])
        return str(t_expr) if t_expr is not None else None
    except Exception:
        return None


def _are_leaf_substituted_targets_equivalent(
    base_graph: CausalGraph,
    head_graph: CausalGraph,
    b_target: str,
    h_target: str,
) -> bool:
    """Comprueba equivalencia simbólica exacta en términos de hojas para inmunidad ante refactorización SSA."""
    eb = _substitute_graph_target_to_leaves(base_graph, b_target)
    eh = _substitute_graph_target_to_leaves(head_graph, h_target)
    if eb is None or eh is None:
        return False
    if eb == eh:
        return True
    if len(eb) > 600 or len(eh) > 600:
        return False
    return _are_symbolic_exprs_equivalent(eb, eh)


def _build_domain_leaf_probes(
    base_graph: CausalGraph,
    head_graph: CausalGraph,
    shared_leaves: List[str],
) -> List[Dict[str, float]]:
    """Construye asignaciones deterministas multi-escala, asimétricas y cercanas a frontera sobre hojas compartidas."""
    if not shared_leaves:
        return [{}]
    b_map, int_doms = _compute_leaf_bounds(base_graph, shared_leaves)
    _, h_int_doms = _compute_leaf_bounds(head_graph, shared_leaves)
    all_int_doms = int_doms | h_int_doms
    unclassified_set = set((base_graph.metadata or {}).get("unclassified_leaves") or []) | set(
        (head_graph.metadata or {}).get("unclassified_leaves") or []
    )

    eff_bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    box_ranges: Dict[str, Tuple[float, float]] = {}
    nom_p: Dict[str, float] = {}

    for lid in shared_leaves:
        nb = base_graph.nodes[lid]
        nh = head_graph.nodes[lid]
        bb = nb.bounds or {}
        hb = nh.bounds or {}
        mins = [float(x) for x in (bb.get("min"), hb.get("min")) if x is not None]
        maxs = [float(x) for x in (bb.get("max"), hb.get("max")) if x is not None]
        eff_lo = max(mins) if mins else None
        eff_hi = min(maxs) if maxs else None
        eff_bounds[lid] = (eff_lo, eff_hi)

        lo_b, hi_b = b_map[lid]
        cur = (
            float(nb.current_value)
            if isinstance(nb.current_value, (int, float)) and math.isfinite(float(nb.current_value))
            else 0.5 * (lo_b + hi_b)
        )
        if eff_lo is not None and cur < eff_lo:
            cur = eff_lo + (1.0 if lid in all_int_doms else 0.25)
        if eff_hi is not None and cur > eff_hi:
            cur = eff_hi - (1.0 if lid in all_int_doms else 0.25)
        if nb.data_type == "boolean" or nh.data_type == "boolean":
            cur = 1.0 if cur >= 0.5 else 0.0
        elif lid in all_int_doms:
            cur = float(int(round(cur)))
        nom_p[lid] = cur

        if nb.data_type == "boolean" or nh.data_type == "boolean":
            box_ranges[lid] = (
                eff_lo if eff_lo is not None else 0.0,
                eff_hi if eff_hi is not None else 1.0,
            )
        elif lid in unclassified_set and abs(hi_b - lo_b) <= 1e-12:
            if eff_lo is not None and eff_hi is not None and eff_hi > eff_lo:
                lo_r, hi_r = eff_lo, eff_hi
            elif eff_lo is not None:
                span = max(10.0, abs(cur) * 4.0, abs(eff_lo) * 2.0)
                lo_r, hi_r = eff_lo, max(eff_lo + 2.0, cur + span)
            elif eff_hi is not None:
                span = max(10.0, abs(cur) * 4.0, abs(eff_hi) * 2.0)
                lo_r = max(1e-3, 0.05 * cur) if cur > 0.0 else (cur - span)
                hi_r = max(lo_r + 1e-3, eff_hi)
            else:
                if cur > 0.0:
                    lo_r, hi_r = max(1e-3, 0.05 * cur), max(20.0, cur * 20.0)
                elif cur < 0.0:
                    lo_r, hi_r = cur * 5.0, min(-1e-3, 0.1 * cur)
                else:
                    lo_r, hi_r = -10.0, 10.0
            if lid in all_int_doms:
                lo_r = float(math.ceil(lo_r))
                hi_r = float(math.ceil(max(lo_r + 1.0, hi_r)))
            box_ranges[lid] = (min(lo_r, hi_r), max(lo_r, hi_r))
        else:
            lo_r = max(lo_b, eff_lo) if eff_lo is not None else lo_b
            hi_r = min(hi_b, eff_hi) if eff_hi is not None else hi_b
            if hi_r < lo_r:
                lo_r, hi_r = lo_b, hi_b
            box_ranges[lid] = (lo_r, hi_r)

    def _clamp_val(lid: str, raw_v: float) -> float:
        eff_lo, eff_hi = eff_bounds[lid]
        v = raw_v
        if eff_lo is not None and v < eff_lo:
            v = eff_lo
        if eff_hi is not None and v > eff_hi:
            v = eff_hi
        if base_graph.nodes[lid].data_type == "boolean" or head_graph.nodes[lid].data_type == "boolean":
            return 1.0 if v >= 0.5 else 0.0
        if lid in all_int_doms:
            iv = float(int(round(v)))
            if eff_lo is not None and iv < eff_lo:
                iv = float(math.ceil(eff_lo))
            if eff_hi is not None and iv > eff_hi:
                iv = float(math.floor(eff_hi))
            return iv
        return float(v)

    probes: List[Dict[str, float]] = [dict(nom_p)]
    probes.append({lid: _clamp_val(lid, box_ranges[lid][0]) for lid in shared_leaves})
    probes.append({lid: _clamp_val(lid, box_ranges[lid][1]) for lid in shared_leaves})

    for frac in (0.13, 0.29, 0.51, 0.73, 0.89):
        pt_f: Dict[str, float] = {}
        for idx_l, lid in enumerate(shared_leaves):
            lo_l, hi_l = box_ranges[lid]
            u_l = ((frac + 0.29 * idx_l) % 0.88) + 0.06
            pt_f[lid] = _clamp_val(lid, lo_l + u_l * (hi_l - lo_l))
        probes.append(pt_f)

    if any(lid in unclassified_set for lid in shared_leaves):
        scale_banks = (
            (0.07, 0.19, 0.43),
            (0.37, 1.73, 0.61),
            (2.7, 7.9, 4.3),
            (19.0, 61.0, 31.0),
            (250.0, 830.0, 410.0),
            (25000.0, 65000.0, 42000.0),
        )
        for bank in scale_banks:
            pt_s: Dict[str, float] = {}
            for idx_l, lid in enumerate(shared_leaves):
                if lid not in unclassified_set:
                    pt_s[lid] = nom_p[lid]
                    continue
                mult = bank[idx_l % len(bank)]
                anchor = nom_p[lid] if abs(nom_p[lid]) > 1e-9 else 1.0
                pt_s[lid] = _clamp_val(lid, anchor * mult)
            probes.append(pt_s)

    for lid in shared_leaves:
        if lid in all_int_doms:
            continue
        eff_lo, eff_hi = eff_bounds[lid]
        if eff_lo is not None and math.isfinite(eff_lo):
            for eps in (1e-16, 1e-12, 1e-8):
                cand_v = eff_lo + eps
                if eff_hi is None or cand_v <= eff_hi:
                    pt_eps = dict(nom_p)
                    pt_eps[lid] = cand_v
                    probes.append(pt_eps)
        if eff_hi is not None and math.isfinite(eff_hi):
            for eps in (1e-12, 1e-8):
                cand_v = eff_hi - eps
                if eff_lo is None or cand_v >= eff_lo:
                    pt_eps = dict(nom_p)
                    pt_eps[lid] = cand_v
                    probes.append(pt_eps)

    deduped: List[Dict[str, float]] = []
    seen_keys: Set[Tuple[Tuple[str, float], ...]] = set()
    for p in probes:
        key = tuple((k, p[k]) for k in shared_leaves)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(p)
    return deduped


def _analyze_static_cycles(graph: CausalGraph) -> List[Dict[str, Any]]:
    """Detecta y clasifica ciclos en el grafo estático por su retardo causal Lambda(C) y bien-planteamiento."""
    dag = nx.DiGraph()
    edge_lags: Dict[Tuple[str, str], int] = {}
    for nid in graph.nodes:
        dag.add_node(nid)
    for e in graph.edges:
        if e.type != "empirical_data":
            dag.add_edge(e.source, e.target)
            lag_val = int((e.exact_mechanism or {}).get("lag", 0) or 0)
            edge_lags[(e.source, e.target)] = lag_val

    if nx.is_directed_acyclic_graph(dag):
        return []

    out_cycles: List[Dict[str, Any]] = []
    local_syms: Dict[str, Any] = {
        "pi": sp.pi,
        **_MATH_FUNC_LOCALS,
        **{nid: sp.Symbol(nid, real=True) for nid in graph.nodes},
    }

    for cyc in nx.simple_cycles(dag):
        cyc_list = list(cyc)
        total_lag = 0
        for idx in range(len(cyc_list)):
            u = cyc_list[idx]
            v = cyc_list[(idx + 1) % len(cyc_list)]
            total_lag += edge_lags.get((u, v), 0)

        if total_lag >= 1:
            out_cycles.append({
                "nodes": cyc_list,
                "total_lag": total_lag,
                "classification": "DYNAMIC_MEMORY_CYCLE",
                "is_ill_posed": False,
            })
            continue

        # Lazo algebraico simultáneo Lambda(C) == 0: auditar matriz Jacobiana I - J_H
        classification = "ILL_POSED_CYCLE"
        is_ill_posed = True
        try:
            z_syms = [local_syms[n] for n in cyc_list]
            residuals = []
            all_have_expr = True
            for n in cyc_list:
                s_expr = graph.nodes[n].symbolic_expr
                if not s_expr:
                    all_have_expr = False
                    break
                h_expr = sp.sympify(s_expr, locals=local_syms)
                residuals.append(local_syms[n] - h_expr)
            if all_have_expr and residuals:
                jac = sp.Matrix(residuals).jacobian(z_syms)
                det_j = sp.simplify(jac.det())
                if det_j == 0:
                    classification = "ILL_POSED_CYCLE"
                    is_ill_posed = True
                elif det_j.is_Number and abs(float(det_j.evalf())) > 1e-9:
                    # Incluso con equilibrio algebraico único, un grafo sin solver implícito requiere flag explícito
                    classification = "ALGEBRAIC_EQUILIBRIUM_CYCLE"
                    is_ill_posed = True
                else:
                    classification = "LOCAL_EQUILIBRIUM_NONUNIQUE_RISK"
                    is_ill_posed = True
        except Exception:
            classification = "ILL_POSED_CYCLE"
            is_ill_posed = True

        out_cycles.append({
            "nodes": cyc_list,
            "total_lag": 0,
            "classification": classification,
            "is_ill_posed": is_ill_posed,
        })
    return out_cycles


def _rename_expr_identifiers(expr_str: str, mapping: Dict[str, str]) -> str:
    if not mapping:
        return expr_str
    return re.sub(
        r"(?<![0-9.])\b([A-Za-z_][A-Za-z0-9_]*)\b",
        lambda m: mapping.get(m.group(1), m.group(1)),
        expr_str,
    )


def _compare_constraint_strength(
    base_graph: CausalGraph,
    head_graph: CausalGraph,
    base_expr_str: str,
    head_expr_str: str,
) -> Dict[str, Any]:
    """Compara formalmente dos restricciones duras (lineales, no lineales o proposicionales).

    Construye un grafo causal conjunto de comparación y verifica mediante `prove_on_graph`
    (SymPy + Motzkin MILP + Interval B&B + búsqueda adversarial QMC/L-BFGS-B) ambas implicaciones
    `(head) => (base)` y `(base) => (head)` sobre la unión exacta del dominio admisible y, si ambas
    son no vinculantes en la caja base pero difieren algebraicamente, sondea una caja extendida
    siempre que no cruce singularidades de dominio fuera de las cotas declaradas.
    """
    if base_expr_str.strip() == head_expr_str.strip():
        return {"relation": "equivalent", "is_weakened": False, "witness": None}

    if "sum(" in base_expr_str or "sum(" in head_expr_str:
        return {"relation": "modified", "is_weakened": True, "witness": None}

    def _build_dag(g: CausalGraph) -> nx.DiGraph:
        d = nx.DiGraph()
        for nid in g.nodes:
            d.add_node(nid)
        for e in g.edges:
            if e.type != "empirical_data":
                d.add_edge(e.source, e.target)
        return d

    b_dag = _build_dag(base_graph)
    h_dag = _build_dag(head_graph)
    if not nx.is_directed_acyclic_graph(b_dag) or not nx.is_directed_acyclic_graph(h_dag):
        if _are_symbolic_exprs_equivalent(base_expr_str, head_expr_str):
            return {"relation": "equivalent", "is_weakened": False, "witness": None}
        return {"relation": "modified", "is_weakened": True, "witness": None}

    b_ids = set(_extract_identifiers(base_expr_str))
    h_ids = set(_extract_identifiers(head_expr_str))

    b_cone: Set[str] = set()
    for nid in b_ids:
        if nid in b_dag:
            b_cone.add(nid)
            b_cone |= nx.ancestors(b_dag, nid)

    h_cone: Set[str] = set()
    for nid in h_ids:
        if nid in h_dag:
            h_cone.add(nid)
            h_cone |= nx.ancestors(h_dag, nid)

    sr = SourceReference(file="<constraint_diff>", entity="cmp", line_range=[1, 1])
    cmp_graph = CausalGraph(system_id="__constraint_strength_cmp__")

    b_map: Dict[str, str] = {}
    h_map: Dict[str, str] = {}

    for nid in b_cone:
        nb = base_graph.nodes[nid]
        if nb.category in ("state", "target") and nb.symbolic_expr:
            b_map[nid] = f"__base_{nid}"
    for nid in h_cone:
        nh = head_graph.nodes[nid]
        if nh.category in ("state", "target") and nh.symbolic_expr:
            h_map[nid] = f"__head_{nid}"

    # Detectar si alguna expresión involucra log/sqrt para no cruzar a reales negativos al ampliar cotas
    all_expr_texts = [base_expr_str, head_expr_str]
    for nid in b_cone:
        if base_graph.nodes[nid].symbolic_expr:
            all_expr_texts.append(base_graph.nodes[nid].symbolic_expr)
    for nid in h_cone:
        if head_graph.nodes[nid].symbolic_expr:
            all_expr_texts.append(head_graph.nodes[nid].symbolic_expr)
    has_pos_domain_fn = any(("sqrt(" in t or "log(" in t or "log1p(" in t) for t in all_expr_texts)

    # Hojas exógenas que cambiaron de valor/cota entre base y head se separan para fidelidad exacta
    shared_exo_candidates = {
        nid for nid in (b_cone & h_cone)
        if base_graph.nodes[nid].category == "exogenous" and head_graph.nodes[nid].category == "exogenous"
    }
    for nid in shared_exo_candidates:
        nb = base_graph.nodes[nid]
        nh = head_graph.nodes[nid]
        if (nb.bounds or {}) != (nh.bounds or {}) or nb.current_value != nh.current_value:
            b_map[nid] = f"__base_{nid}"
            h_map[nid] = f"__head_{nid}"

    def _widen_bounds(lo: float, hi: float, is_bool: bool, is_int: bool) -> Tuple[float, float]:
        if is_bool:
            return 0.0, 1.0
        span = max(20.0, hi - lo)
        w_lo = lo - span
        w_hi = hi + span
        if has_pos_domain_fn and lo >= 0.0:
            w_lo = max(0.5 * lo, 1e-6 if lo > 0.0 else 0.0)
        if is_int:
            w_lo = float(math.floor(w_lo))
            w_hi = float(math.ceil(w_hi))
        return w_lo, w_hi

    widened_bounds_override: Dict[str, List[float]] = {}

    # Añadir hojas compartidas (controles, exógenos sin cambio y símbolos libres) con unión exacta de cotas
    all_leaf_candidates = (
        {nid for nid in b_cone if nid not in b_map}
        | {nid for nid in h_cone if nid not in h_map}
        | {nid for nid in (b_ids | h_ids) if nid not in b_cone and nid not in h_cone}
    )
    for v in sorted(all_leaf_candidates):
        nb = base_graph.nodes.get(v)
        nh = head_graph.nodes.get(v)
        if nb is None and nh is None:
            cmp_graph.add_node(Node(
                id=v, label=v, category="control", data_type="continuous",
                source_reference=sr, current_value=0.0, bounds={"min": -1000.0, "max": 1000.0},
            ))
            widened_bounds_override[v] = [-1000.0, 1000.0]
            continue

        # Si es exógeno constante idéntico (lo == hi), preservar constante exacta sin abrir +-100
        if (
            (nb is None or nb.category == "exogenous")
            and (nh is None or nh.category == "exogenous")
        ):
            ref_g = head_graph if nh is not None else base_graph
            ref_n = nh if nh is not None else nb
            b_tmp, _ = _compute_leaf_bounds(ref_g, [v])
            lo_e, hi_e = b_tmp[v]
            if abs(hi_e - lo_e) <= 1e-12:
                cmp_graph.add_node(Node(
                    id=v, label=v, category="exogenous", data_type=ref_n.data_type,
                    source_reference=sr, current_value=lo_e, bounds={"min": lo_e, "max": hi_e},
                ))
                continue

        los: List[float] = []
        his: List[float] = []
        is_int = False
        is_bool = False
        dtype = "continuous"
        if nb is not None:
            bb, ib = _compute_leaf_bounds(base_graph, [v])
            los.append(bb[v][0])
            his.append(bb[v][1])
            is_int = is_int or (v in ib)
            is_bool = is_bool or (nb.data_type == "boolean")
            dtype = nb.data_type
        if nh is not None:
            bh, ih = _compute_leaf_bounds(head_graph, [v])
            los.append(bh[v][0])
            his.append(bh[v][1])
            is_int = is_int or (v in ih)
            is_bool = is_bool or (nh.data_type == "boolean")
            dtype = nh.data_type

        exact_lo, exact_hi = min(los), max(his)
        w_lo, w_hi = _widen_bounds(exact_lo, exact_hi, is_bool=is_bool, is_int=is_int)
        widened_bounds_override[v] = [w_lo, w_hi]
        mid = 0.5 * (exact_lo + exact_hi)
        if is_int:
            mid = float(round(mid))
        cmp_graph.add_node(Node(
            id=v, label=v, category="control", data_type=dtype,
            source_reference=sr, current_value=mid, bounds={"min": exact_lo, "max": exact_hi},
        ))

    # Añadir hojas exógenas separadas y nodos de estado prefijados para base y head
    for prefix_map, g_src, dag_src, cone_src in (
        (b_map, base_graph, b_dag, b_cone),
        (h_map, head_graph, h_dag, h_cone),
    ):
        for nid in nx.topological_sort(dag_src):
            if nid not in prefix_map:
                continue
            mapped_id = prefix_map[nid]
            n_obj = g_src.nodes[nid]
            if n_obj.category == "exogenous":
                b_tmp, _ = _compute_leaf_bounds(g_src, [nid])
                lo_e, hi_e = b_tmp[nid]
                cmp_graph.add_node(Node(
                    id=mapped_id, label=mapped_id, category="exogenous", data_type=n_obj.data_type,
                    source_reference=sr,
                    current_value=float(n_obj.current_value) if isinstance(n_obj.current_value, (int, float)) else lo_e,
                    bounds={"min": lo_e, "max": hi_e},
                ))
            else:
                renamed_expr = _rename_expr_identifiers(n_obj.symbolic_expr or "0.0", prefix_map)
                cmp_graph.add_node(Node(
                    id=mapped_id, label=mapped_id, category="state", data_type=n_obj.data_type,
                    source_reference=sr, symbolic_expr=renamed_expr,
                ))
                for pred in dag_src.predecessors(nid):
                    if pred in cone_src:
                        pred_mapped = prefix_map.get(pred, pred)
                        if pred_mapped in cmp_graph.nodes:
                            cmp_graph.add_edge(Edge(source=pred_mapped, target=mapped_id, type="exact_code"))

    b_formula = _rename_expr_identifiers(base_expr_str, b_map)
    h_formula = _rename_expr_identifiers(head_expr_str, h_map)

    def _classify_pair(r_rel: Dict[str, Any], r_tig: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        st_r = r_rel.get("status")
        st_t = r_tig.get("status")
        if st_r in ("ERROR", "UNSUPPORTED") or st_t in ("ERROR", "UNSUPPORTED"):
            return None
        adm_new = st_r == "FALSIFIED"
        forb_old = st_t == "FALSIFIED"
        raw_w = r_rel.get("counterexample")
        clean_w = (
            {k: v for k, v in raw_w.items() if not k.startswith("__base_") and not k.startswith("__head_")}
            if isinstance(raw_w, dict)
            else None
        )
        if st_r == "PROVEN" and st_t == "PROVEN":
            return {"relation": "equivalent", "is_weakened": False, "witness": None}
        if adm_new and not forb_old:
            return {"relation": "weakened", "is_weakened": True, "witness": clean_w}
        if forb_old and not adm_new:
            return {"relation": "tightened", "is_weakened": False, "witness": None}
        if adm_new and forb_old:
            return {"relation": "shifted", "is_weakened": True, "witness": clean_w}
        return {"relation": "modified", "is_weakened": False, "witness": None}

    res_relax = prove_on_graph(
        cmp_graph,
        invariant_expr=f"({h_formula}) => ({b_formula})",
        assume_system_constraints=False,
        n_samples=128,
    )
    res_tight = prove_on_graph(
        cmp_graph,
        invariant_expr=f"({b_formula}) => ({h_formula})",
        assume_system_constraints=False,
        n_samples=128,
    )

    exact_cls = _classify_pair(res_relax, res_tight)
    if exact_cls is None:
        return {"relation": "modified", "is_weakened": True, "witness": None}

    if exact_cls["relation"] == "equivalent" and widened_bounds_override:
        if not (not b_map and not h_map and _are_symbolic_exprs_equivalent(base_expr_str, head_expr_str)):
            res_w_relax = prove_on_graph(
                cmp_graph,
                invariant_expr=f"({h_formula}) => ({b_formula})",
                assume_system_constraints=False,
                domain_bounds=widened_bounds_override,
                n_samples=128,
            )
            res_w_tight = prove_on_graph(
                cmp_graph,
                invariant_expr=f"({b_formula}) => ({h_formula})",
                assume_system_constraints=False,
                domain_bounds=widened_bounds_override,
                n_samples=128,
            )
            w_cls = _classify_pair(res_w_relax, res_w_tight)
            if w_cls is not None and w_cls["relation"] != "equivalent":
                return w_cls

    return exact_cls


class CausalDiffEngine:
    """Motor determinista de comparación diferencial de grafos causales (ActorDB Causal Diff)."""

    def __init__(
        self,
        optimality_tol: float = 1e-3,
        lever_shift_tol: float = 1e-4,
        fail_on_dead_nodes: bool = True,
    ):
        self.optimality_tol = float(optimality_tol)
        self.lever_shift_tol = float(lever_shift_tol)
        self.fail_on_dead_nodes = bool(fail_on_dead_nodes)
        self._oracle = ActorDBOracle(allow_auto_discovery=False)

    def _resolve_multi_submodel_adapter_pair(
        self,
        base: Union[CausalGraph, Dict[str, Any], str, Path],
        head: Union[CausalGraph, Dict[str, Any], str, Path],
        entrypoint: Optional[str],
    ) -> Optional[List[Tuple[str, CausalGraph, CausalGraph]]]:
        """Si `base` y `head` son el mismo repositorio adaptador multi-submodelo sin submodelo explícito, carga todos sus submodelos."""
        if entrypoint is not None or not isinstance(base, (str, Path)) or not isinstance(head, (str, Path)):
            return None
        sb_str = str(base).strip()
        sh_str = str(head).strip()
        if not sb_str or not sh_str:
            return None
        repo_eng = RepositoryCausalEngine()
        spec_b = repo_eng.resolve_adapter_source(sb_str)
        spec_h = repo_eng.resolve_adapter_source(sh_str)
        if (
            not spec_b
            or not spec_h
            or "error_code" in spec_b
            or "error_code" in spec_h
            or spec_b.get("repo_id") != spec_h.get("repo_id")
            or spec_b.get("explicit_submodel") is not None
            or spec_h.get("explicit_submodel") is not None
            or spec_b.get("file_hint") is not None
            or spec_h.get("file_hint") is not None
        ):
            return None
        adapter_b = repo_eng.get_adapter(spec_b["repo_id"], str(spec_b["repo_dir"]))
        try:
            adapter_h = repo_eng.get_adapter(spec_h["repo_id"], str(spec_h["repo_dir"]))
        except SyntaxError:
            adapter_h = None
        avail_subs_b = adapter_b.list_submodels() if (adapter_b and hasattr(adapter_b, "list_submodels")) else []
        avail_subs_h = adapter_h.list_submodels() if (adapter_h and hasattr(adapter_h, "list_submodels")) else []
        shared_subs = [s for s in avail_subs_b if s in avail_subs_h]

        is_zero_cfg_generic = bool(
            adapter_b is not None
            and spec_b.get("repo_id") == GENERIC_PACKAGE_REPO_ID
            and spec_h.get("repo_id") == GENERIC_PACKAGE_REPO_ID
            and getattr(adapter_b, "sidecar", None) is None
            and (adapter_h is None or getattr(adapter_h, "sidecar", None) is None)
        )

        if not is_zero_cfg_generic:
            if len(shared_subs) <= 1:
                return None
            pairs: List[Tuple[str, CausalGraph, CausalGraph]] = []
            for sub_name in shared_subs:
                gb_sub = load_causal_graph(base, entrypoint=sub_name)
                gh_sub = load_causal_graph(head, entrypoint=sub_name)
                pairs.append((sub_name, gb_sub, gh_sub))
            return pairs

        dir_b = Path(spec_b["repo_dir"])
        dir_h = Path(spec_h["repo_dir"])
        changed_py = _changed_rel_py_files(dir_b, dir_h)
        ext_b = getattr(adapter_b, "extractor", None)
        ext_h = getattr(adapter_h, "extractor", None)
        fns_b = getattr(ext_b, "functions", {}) if ext_b is not None else {}
        fns_h = getattr(ext_h, "functions", {}) if ext_h is not None else {}

        def _norm_fn_rel(raw_rel: Any, root_d: Path) -> str:
            norm = str(raw_rel or "").replace("\\", "/").lstrip("./")
            pref = f"{root_d.name}/"
            if norm.startswith(pref) and not (root_d / norm).exists():
                return norm[len(pref):]
            return norm

        syntax_broken_rel_files: Set[str] = set()
        for rel_p in changed_py:
            hp = dir_h / rel_p
            if hp.is_file():
                try:
                    ast.parse(hp.read_text(encoding="utf-8", errors="replace"), filename=str(hp))
                except SyntaxError:
                    syntax_broken_rel_files.add(rel_p)

        # Propagación exacta del cono de cambio AST (constantes usadas + cuerpos AST + llamadores transitivos)
        init_changed = any(p.endswith("__init__.py") for p in changed_py)
        dc_changed = getattr(adapter_b, "_dataclass_defaults", {}) != getattr(adapter_h, "_dataclass_defaults", {})
        body_modified_fns: Set[str] = set()
        const_modified_fns: Set[str] = set()
        for fn_n in set(fns_b.keys()) & set(fns_h.keys()):
            sb_fn = fns_b[fn_n]
            sh_fn = fns_h[fn_n]
            rel_b = _norm_fn_rel(getattr(sb_fn, "rel_file", ""), dir_b)
            if rel_b not in changed_py:
                continue
            if ast.dump(sb_fn.ast_node, include_attributes=False) != ast.dump(
                sh_fn.ast_node, include_attributes=False
            ):
                body_modified_fns.add(fn_n)
                continue
            cb_map = getattr(sb_fn, "module_constants", {}) or {}
            ch_map = getattr(sh_fn, "module_constants", {}) or {}
            diff_consts = {
                k_c for k_c in (set(cb_map) | set(ch_map)) - {"__all__", "__doc__"}
                if type(cb_map.get(k_c)) is not type(ch_map.get(k_c))
                or repr(cb_map.get(k_c)) != repr(ch_map.get(k_c))
            }
            if diff_consts and any(
                isinstance(n_id, ast.Name) and n_id.id in diff_consts
                for n_id in ast.walk(sb_fn.ast_node)
            ):
                const_modified_fns.add(fn_n)

        affected_fns: Set[str] = set()
        if init_changed or dc_changed:
            affected_fns = set(fns_b.keys()) | set(fns_h.keys())
        else:
            affected_fns = set(body_modified_fns) | set(const_modified_fns) | (set(fns_b.keys()) ^ set(fns_h.keys()))

            for fn_n, sb_fn in fns_b.items():
                rel_b = _norm_fn_rel(getattr(sb_fn, "rel_file", ""), dir_b)
                if rel_b in syntax_broken_rel_files:
                    affected_fns.add(fn_n)

            # Cierre transitivo hacia llamadores en ambos grafos de llamadas estáticos
            callers_of: Dict[str, Set[str]] = {}
            for fn_map in (fns_b, fns_h):
                known_names = set(fn_map.keys())
                for caller_n, caller_sp in fn_map.items():
                    aliases = getattr(caller_sp, "fn_aliases", {}) or {}
                    for sub_node in ast.walk(caller_sp.ast_node):
                        if not isinstance(sub_node, ast.Call):
                            continue
                        callee_n: Optional[str] = None
                        if isinstance(sub_node.func, ast.Name):
                            callee_n = aliases.get(sub_node.func.id, sub_node.func.id)
                        elif isinstance(sub_node.func, ast.Attribute):
                            callee_n = sub_node.func.attr
                        if callee_n and callee_n in known_names and callee_n != caller_n:
                            callers_of.setdefault(callee_n, set()).add(caller_n)

            worklist = list(affected_fns)
            is_large_pkg = len(fns_b) > 25
            while worklist:
                cur_fn = worklist.pop()
                if is_large_pkg:
                    sp_cur = fns_b.get(cur_fn)
                    if (
                        sp_cur is not None
                        and not cur_fn.startswith("_")
                        and adapter_b._has_value_return(sp_cur.ast_node)
                    ):
                        # En librerías científicas masivas (>25 funciones), auditar directamente la función pública
                        # modificada evita recompilar decenas de dispatchers aguas arriba innecesariamente.
                        continue
                for parent_fn in callers_of.get(cur_fn, ()):
                    if parent_fn not in affected_fns:
                        affected_fns.add(parent_fn)
                        worklist.append(parent_fn)

        direct_changed_fns: List[str] = []
        for fn_name, spec_fn in fns_b.items():
            if fn_name.startswith("_") or not adapter_b._has_value_return(spec_fn.ast_node):
                continue
            rel_f = _norm_fn_rel(getattr(spec_fn, "rel_file", ""), dir_b)
            if (
                rel_f in changed_py
                and fn_name in affected_fns
                and (fn_name in fns_h or rel_f in syntax_broken_rel_files)
            ):
                direct_changed_fns.append(fn_name)

        if changed_py and affected_fns:
            candidate_subs = list(
                dict.fromkeys(direct_changed_fns + [s for s in shared_subs if s in affected_fns])
            )
        elif changed_py and not affected_fns:
            # Solo comentarios o formato cambiaron: validar un único submodelo compilable representativo
            candidate_subs = list(dict.fromkeys(shared_subs[:3] + [
                fn_n for fn_n, sp_f in fns_b.items()
                if not fn_n.startswith("_")
                and adapter_b._has_value_return(sp_f.ast_node)
                and _norm_fn_rel(getattr(sp_f, "rel_file", ""), dir_b) in changed_py
                and fn_n in fns_h
            ][:2]))
        else:
            candidate_subs = list(shared_subs)

        if len(shared_subs) <= 1 and len(candidate_subs) <= 1 and candidate_subs == shared_subs:
            return None

        if len(fns_b) > 25 and len(candidate_subs) > 3:
            direct_changed_set = set(direct_changed_fns)

            def _sub_cost(fn_id: str) -> Tuple[int, int, int]:
                if fn_id in body_modified_fns or fn_id in const_modified_fns:
                    prio = 0
                elif fn_id in direct_changed_set:
                    prio = 1
                else:
                    prio = 2
                sp_f = fns_b.get(fn_id)
                if sp_f is None:
                    return (prio, 99, 99)
                defs_f = getattr(sp_f, "defaults", {}) or {}
                none_cnt = sum(1 for v_d in defs_f.values() if v_d is None)
                return (prio, none_cnt, len(getattr(sp_f, "params", ())))

            candidate_subs = sorted(candidate_subs, key=_sub_cost)

        zc_pairs: List[Tuple[str, CausalGraph, CausalGraph]] = []
        for sub_name in candidate_subs:
            try:
                gb_sub = load_causal_graph(base, entrypoint=sub_name)
            except CausalDiffError:
                continue
            try:
                gh_sub = load_causal_graph(head, entrypoint=sub_name)
            except CausalDiffError as exc_h:
                gh_sub = copy.deepcopy(gb_sub)
                b_tgt, _ = self._oracle._resolve_target_id(gb_sub, None)
                deg_nid = b_tgt or (next(iter(gh_sub.nodes.keys())) if gh_sub.nodes else None)
                reason_s = f"Submodel '{sub_name}' failed causal compilation in head: {exc_h}"
                if deg_nid and deg_nid in gh_sub.nodes:
                    gh_sub.nodes[deg_nid].fidelity = {"verified": False, "reason": reason_s}
                    gh_sub.metadata = dict(gh_sub.metadata or {})
                    gh_sub.metadata["fidelity_report"] = {
                        "unverified_nodes": [deg_nid],
                        "unverified_reasons": {deg_nid: reason_s},
                    }
            zc_pairs.append((sub_name, gb_sub, gh_sub))
            if changed_py and not affected_fns and len(zc_pairs) >= 1:
                break
            if len(fns_b) > 25 and len(zc_pairs) >= 5:
                break

        return zc_pairs if zc_pairs else None

    @staticmethod
    def _has_any_structural_change(sdiff: Dict[str, Any]) -> bool:
        return bool(
            sdiff.get("nodes_added")
            or sdiff.get("nodes_removed")
            or sdiff.get("nodes_semantically_modified")
            or sdiff.get("edges_added")
            or sdiff.get("edges_removed")
            or sdiff.get("constraints_added")
            or sdiff.get("constraints_removed")
            or sdiff.get("constraints_semantically_modified")
        )

    def _merge_submodel_reports(
        self,
        sub_reports: List[Tuple[str, CausalDiffReport]],
        git_metadata: Optional[Dict[str, Any]],
    ) -> CausalDiffReport:
        rank_map = {DiffVerdict.FAIL.value: 2, DiffVerdict.WARN.value: 1, DiffVerdict.PASS.value: 0}
        ordered = sorted(
            sub_reports,
            key=lambda item: (
                rank_map.get(item[1].verdict, 0),
                len(item[1].invariant_regressions),
                int(bool(item[1].policy_optimality.get("is_regression"))),
            ),
            reverse=True,
        )
        _, primary = ordered[0]

        merged_inv_regs: List[Dict[str, Any]] = []
        merged_inv_fixed: List[Dict[str, Any]] = []
        merged_diags: List[Dict[str, Any]] = []
        merged_added_dead: List[Dict[str, Any]] = []
        merged_removed_dead: List[str] = []

        sdiff_merged = dict(primary.structural_diff)
        for list_k in (
            "nodes_added",
            "nodes_removed",
            "nodes_semantically_modified",
            "constraints_added",
            "constraints_removed",
            "constraints_semantically_modified",
        ):
            seen_items: List[str] = []
            for _, rep in sub_reports:
                for val_it in rep.structural_diff.get(list_k, []):
                    if val_it not in seen_items:
                        seen_items.append(val_it)
            sdiff_merged[list_k] = seen_items
        sdiff_merged["changed_submodels"] = [s for s, _ in sub_reports]

        for sub_n, rep in sub_reports:
            for ir_item in rep.invariant_regressions:
                tagged = dict(ir_item)
                tagged.setdefault("submodel", sub_n)
                merged_inv_regs.append(tagged)
            for if_item in rep.invariants_fixed:
                tagged_f = dict(if_item)
                tagged_f.setdefault("submodel", sub_n)
                merged_inv_fixed.append(tagged_f)
            for dg_item in rep.diagnostics:
                tagged_d = dict(dg_item)
                tagged_d.setdefault("submodel", sub_n)
                merged_diags.append(tagged_d)
            for dn_item in rep.dead_nodes.get("added_dead_nodes", []):
                tagged_dn = dict(dn_item)
                tagged_dn.setdefault("submodel", sub_n)
                merged_added_dead.append(tagged_dn)
            for r_id in rep.dead_nodes.get("removed_dead_node_ids", []):
                if r_id not in merged_removed_dead:
                    merged_removed_dead.append(r_id)

        has_regs = any(rep.has_regressions for _, rep in sub_reports)
        is_sem_eq = all(rep.is_semantically_equivalent for _, rep in sub_reports)
        verdict = ordered[0][1].verdict

        crit_cnt = sum(1 for d in merged_diags if d.get("severity") == "critical")
        warn_cnt = sum(1 for d in merged_diags if d.get("severity") == "warning")
        info_cnt = sum(1 for d in merged_diags if d.get("severity") == "info")

        dead_merged = dict(primary.dead_nodes)
        dead_merged["added_dead_nodes"] = merged_added_dead
        dead_merged["removed_dead_node_ids"] = merged_removed_dead

        summary = {
            "verdict": verdict,
            "has_regressions": has_regs,
            "is_semantically_equivalent": is_sem_eq,
            "changed_submodels": [s for s, _ in sub_reports],
            "critical_count": crit_cnt,
            "warning_count": warn_cnt,
            "info_count": info_cnt,
            "invariant_regressions_count": len(merged_inv_regs),
            "dead_nodes_added_count": len(merged_added_dead),
            "dead_nodes_removed_count": len(merged_removed_dead),
            "policy_is_regression": any(bool(r.policy_optimality.get("is_regression")) for _, r in sub_reports),
            "policy_changed": any(bool(r.policy_optimality.get("policy_changed")) for _, r in sub_reports),
            "old_policy_became_infeasible": any(
                bool(r.policy_optimality.get("old_policy_became_infeasible")) for _, r in sub_reports
            ),
        }
        return CausalDiffReport(
            base_system_id=primary.base_system_id,
            head_system_id=primary.head_system_id,
            verdict=verdict,
            has_regressions=has_regs,
            is_semantically_equivalent=is_sem_eq,
            summary=summary,
            invariant_regressions=merged_inv_regs,
            invariants_fixed=merged_inv_fixed,
            policy_optimality=primary.policy_optimality,
            dead_nodes=dead_merged,
            structural_diff=sdiff_merged,
            epistemic_diff=primary.epistemic_diff,
            diagnostics=merged_diags,
            git_metadata=git_metadata,
        )

    def diff(
        self,
        base: Union[CausalGraph, Dict[str, Any], str, Path],
        head: Union[CausalGraph, Dict[str, Any], str, Path],
        entrypoint: Optional[str] = None,
        git_metadata: Optional[Dict[str, Any]] = None,
    ) -> CausalDiffReport:
        """Compara `base` (antes) contra `head` (después) y retorna un `CausalDiffReport` formal."""
        same_dir_bytes, same_dir_identity = _resolve_identical_dir_mode(base, head)
        can_skip_multi_submodels = same_dir_identity or (
            same_dir_bytes
            and not any(p.name.lower() == "__init__.py" and p.is_file() for p in Path(str(base).strip()).iterdir())
        )
        submodel_pairs = (
            None
            if can_skip_multi_submodels
            else self._resolve_multi_submodel_adapter_pair(base, head, entrypoint)
        )
        if submodel_pairs is not None:
            changed_pairs = [
                (sub_n, gb_s, gh_s)
                for sub_n, gb_s, gh_s in submodel_pairs
                if self._has_any_structural_change(self._compute_structural_diff(gb_s, gh_s))
                or bool(self._compute_epistemic_diff(gb_s, gh_s)["newly_unverified_nodes"])
                or str((gb_s.metadata or {}).get("sense", "max")).lower()
                != str((gh_s.metadata or {}).get("sense", "max")).lower()
            ]
            if len(changed_pairs) == 1:
                _, gb_one, gh_one = changed_pairs[0]
                return self.diff(gb_one, gh_one, git_metadata=git_metadata)
            if len(changed_pairs) > 1:
                sub_reps = [
                    (sub_n, self.diff(gb_s, gh_s, git_metadata=git_metadata))
                    for sub_n, gb_s, gh_s in changed_pairs
                ]
                return self._merge_submodel_reports(sub_reps, git_metadata=git_metadata)

        try:
            base_graph = load_causal_graph(base, entrypoint=entrypoint)
            head_graph = base_graph if same_dir_identity else load_causal_graph(head, entrypoint=entrypoint)
        except CausalDiffError:
            if submodel_pairs:
                _, base_graph, head_graph = submodel_pairs[0]
            else:
                raise

        diagnostics: List[Dict[str, Any]] = []
        invariant_regressions: List[Dict[str, Any]] = []
        invariants_fixed: List[Dict[str, Any]] = []

        # ------------------------------------------------------------------
        # 1. Diff Estructural y Equivalencia Simbólica de Mecanismos
        # ------------------------------------------------------------------
        structural_diff = self._compute_structural_diff(base_graph, head_graph)
        for mod_item in structural_diff.get("nodes_modified", []):
            bb_chg = (mod_item.get("changes") or {}).get("blackbox_mechanism")
            if isinstance(bb_chg, dict) and not bb_chg.get("equivalent", True):
                diagnostics.append({
                    "code": "BLACKBOX_MECHANISM_MODIFIED",
                    "category": "structural_diff",
                    "severity": "warning",
                    "node": mod_item["node"],
                    "witness": bb_chg.get("witness"),
                    "reason": (
                        f"Blackbox mechanism for actor '{mod_item['node']}' diverges numerically "
                        f"between base and head ({bb_chg.get('witness')})."
                    ),
                })

        # ------------------------------------------------------------------
        # 2. Diff Epistémico / Fidelidad
        # ------------------------------------------------------------------
        epistemic_diff = self._compute_epistemic_diff(base_graph, head_graph)

        reuse_base_evals = (base_graph is head_graph) or (
            same_dir_bytes
            and list(base_graph.nodes.keys()) == list(head_graph.nodes.keys())
            and not structural_diff["nodes_added"]
            and not structural_diff["nodes_removed"]
            and not structural_diff["nodes_modified"]
            and not structural_diff["edges_added"]
            and not structural_diff["edges_removed"]
            and not structural_diff["constraints_added"]
            and not structural_diff["constraints_removed"]
            and not structural_diff["constraints_modified"]
            and epistemic_diff["base_unverified_nodes"] == epistemic_diff["head_unverified_nodes"]
            and str((base_graph.metadata or {}).get("sense", "max")).lower()
            == str((head_graph.metadata or {}).get("sense", "max")).lower()
            and (base_graph.metadata or {}).get("unclassified_leaves")
            == (head_graph.metadata or {}).get("unclassified_leaves")
            and (base_graph.metadata or {}).get("roles_inferred")
            == (head_graph.metadata or {}).get("roles_inferred")
            and (base_graph.metadata or {}).get("conservation_checks", [])
            == (head_graph.metadata or {}).get("conservation_checks", [])
            and (base_graph.metadata or {}).get("doc_discrepancies", [])
            == (head_graph.metadata or {}).get("doc_discrepancies", [])
            and (base_graph.metadata or {}).get("local_optimizers", [])
            == (head_graph.metadata or {}).get("local_optimizers", [])
        )

        base_cycles = _analyze_static_cycles(base_graph)
        head_cycles = base_cycles if reuse_base_evals else _analyze_static_cycles(head_graph)
        base_cycle_sets = {frozenset(c["nodes"]) for c in base_cycles if c["is_ill_posed"]}
        new_ill_cycles = [c for c in head_cycles if c["is_ill_posed"] and frozenset(c["nodes"]) not in base_cycle_sets]
        structural_diff["cycles_in_base"] = base_cycles
        structural_diff["cycles_in_head"] = head_cycles
        structural_diff["new_ill_posed_cycles"] = new_ill_cycles

        for cyc in new_ill_cycles:
            reg = {
                "code": "ILL_POSED_CYCLE_INTRODUCED",
                "category": "invariant_regression",
                "severity": "critical",
                "nodes": cyc["nodes"],
                "classification": cyc["classification"],
                "reason": (
                    f"Simultaneous causal cycle {cyc['nodes']} (total lag Lambda=0, {cyc['classification']}) "
                    f"introduced in head graph."
                ),
            }
            invariant_regressions.append(reg)
            diagnostics.append(reg)

        base_is_dag = len([c for c in base_cycles if c["total_lag"] == 0]) == 0
        head_is_dag = len([c for c in head_cycles if c["total_lag"] == 0]) == 0

        for unv_nid in epistemic_diff["newly_unverified_nodes"]:
            reg = {
                "code": "EPISTEMIC_FIDELITY_REGRESSION",
                "category": "invariant_regression",
                "severity": "critical",
                "node": unv_nid,
                "reason": (
                    f"Actor '{unv_nid}' degraded from verified fidelity in base to unverified in head "
                    f"({epistemic_diff['head_unverified_reasons'].get(unv_nid, 'impure or divergent mechanism')})."
                ),
            }
            invariant_regressions.append(reg)
            diagnostics.append(reg)

        # ------------------------------------------------------------------
        # 3. Auditoría de Nodos Muertos (T1-A, T1-B, T1-C)
        # ------------------------------------------------------------------
        dead_nodes_diff = self._compute_dead_nodes_diff(
            base_graph, head_graph, base_is_dag, head_is_dag, reuse_base_evals=reuse_base_evals
        )
        for dn in dead_nodes_diff["added_dead_nodes"]:
            sev = "critical" if self.fail_on_dead_nodes else "warning"
            diag = {
                "code": "DEAD_NODE_ADDED",
                "category": "dead_node",
                "severity": sev,
                "node": dn["node"],
                "subtype": dn["subtype"],
                "origin": dn["origin"],
                "reason": dn["reason"],
            }
            diagnostics.append(diag)

        # ------------------------------------------------------------------
        # 4. Auditoría de Regresiones de Invariantes (Conservación T2, C, T3, IIS)
        # ------------------------------------------------------------------
        inv_regs, inv_fixed = self._compute_invariant_regressions(
            base_graph, head_graph, base_is_dag, head_is_dag, reuse_base_evals=reuse_base_evals
        )
        invariant_regressions.extend(inv_regs)
        invariants_fixed.extend(inv_fixed)
        diagnostics.extend(inv_regs)

        # ------------------------------------------------------------------
        # 5. Alteración de Optimalidad de Políticas (J*, X*, Regret Cruzado, T4)
        # ------------------------------------------------------------------
        policy_optimality = self._compute_policy_optimality_diff(
            base_graph, head_graph, base_is_dag, head_is_dag, reuse_base_evals=reuse_base_evals
        )
        if policy_optimality.get("status_regressed"):
            # Si el espacio factible colapsó a INFEASIBLE en head cuando base era factible, registrarlo también como regresión de invariantes/factibilidad
            if policy_optimality.get("head_status") == "INFEASIBLE" and policy_optimality.get("base_status") == "OPTIMAL":
                already = any(r.get("code") == "FEASIBLE_SPACE_COLLAPSED" for r in invariant_regressions)
                if not already:
                    f_reg = {
                        "code": "FEASIBLE_SPACE_COLLAPSED",
                        "category": "invariant_regression",
                        "severity": "critical",
                        "iis_constraints": policy_optimality.get("head_iis_constraints", []),
                        "reason": (
                            f"Admissible feasible space collapsed from OPTIMAL in base to INFEASIBLE in head "
                            f"(Minimal IIS: {policy_optimality.get('head_iis_constraints', [])})."
                        ),
                    }
                    invariant_regressions.append(f_reg)
                    diagnostics.append(f_reg)

        if policy_optimality.get("is_regression"):
            p_diag = {
                "code": "POLICY_OPTIMALITY_REGRESSION",
                "category": "policy_optimality",
                "severity": "critical",
                "target_id": policy_optimality.get("target_id"),
                "base_optimal_value": policy_optimality.get("base_optimal_value"),
                "head_optimal_value": policy_optimality.get("head_optimal_value"),
                "objective_delta": policy_optimality.get("objective_delta"),
                "reason": policy_optimality.get("summary_reason", "Optimal policy degraded in head."),
            }
            diagnostics.append(p_diag)

        if policy_optimality.get("old_policy_became_infeasible"):
            viol_list = (policy_optimality.get("base_policy_in_head") or {}).get("violated_constraints", [])
            diagnostics.append({
                "code": "PREVIOUS_POLICY_RENDERED_INFEASIBLE",
                "category": "policy_optimality",
                "severity": "critical",
                "target_id": policy_optimality.get("target_id"),
                "control_deltas": policy_optimality.get("control_deltas"),
                "objective_delta": policy_optimality.get("objective_delta"),
                "violated_constraints": viol_list,
                "reason": (
                    f"Previously optimal policy {policy_optimality.get('base_optimal_controls')} became INFEASIBLE in head "
                    f"(violates {viol_list})."
                ),
            })
        elif not policy_optimality.get("is_regression") and policy_optimality.get("policy_changed"):
            diagnostics.append({
                "code": "POLICY_OPTIMALITY_SHIFTED",
                "category": "policy_optimality",
                "severity": "warning",
                "target_id": policy_optimality.get("target_id"),
                "control_deltas": policy_optimality.get("control_deltas"),
                "objective_delta": policy_optimality.get("objective_delta"),
                "reason": policy_optimality.get("summary_reason", "Optimal policy shifted between base and head."),
            })

        diagnostics.extend(policy_optimality.get("local_optima_regressions", []))

        # ------------------------------------------------------------------
        # 6. Síntesis del Veredicto y Equivalencia Semántica
        # ------------------------------------------------------------------
        has_dead_reg = bool(dead_nodes_diff["added_dead_nodes"]) and self.fail_on_dead_nodes
        has_policy_reg = bool(policy_optimality.get("is_regression")) or bool(policy_optimality.get("old_policy_became_infeasible"))
        has_inv_reg = len(invariant_regressions) > 0

        has_regressions = bool(has_inv_reg or has_policy_reg or has_dead_reg)

        is_semantically_equivalent = bool(
            not structural_diff["nodes_added"]
            and not structural_diff["nodes_removed"]
            and not structural_diff["nodes_semantically_modified"]
            and not structural_diff["constraints_added"]
            and not structural_diff["constraints_removed"]
            and not structural_diff["constraints_semantically_modified"]
            and not has_regressions
            and not policy_optimality.get("policy_changed")
            and not dead_nodes_diff["added_dead_nodes"]
            and not dead_nodes_diff["removed_dead_node_ids"]
        )

        critical_count = sum(1 for d in diagnostics if d.get("severity") == "critical")
        warning_count = sum(1 for d in diagnostics if d.get("severity") == "warning")
        info_count = sum(1 for d in diagnostics if d.get("severity") == "info")

        if has_regressions or critical_count > 0:
            verdict = DiffVerdict.FAIL.value
        elif warning_count > 0 or bool(dead_nodes_diff["added_dead_nodes"]) or bool(policy_optimality.get("policy_changed")):
            verdict = DiffVerdict.WARN.value
        else:
            verdict = DiffVerdict.PASS.value

        summary = {
            "verdict": verdict,
            "has_regressions": has_regressions,
            "is_semantically_equivalent": is_semantically_equivalent,
            "critical_count": critical_count,
            "warning_count": warning_count,
            "info_count": info_count,
            "invariant_regressions_count": len(invariant_regressions),
            "dead_nodes_added_count": len(dead_nodes_diff["added_dead_nodes"]),
            "dead_nodes_removed_count": len(dead_nodes_diff["removed_dead_node_ids"]),
            "policy_is_regression": bool(policy_optimality.get("is_regression")),
            "policy_changed": bool(policy_optimality.get("policy_changed")),
            "old_policy_became_infeasible": bool(policy_optimality.get("old_policy_became_infeasible")),
        }

        return CausalDiffReport(
            base_system_id=base_graph.system_id,
            head_system_id=head_graph.system_id,
            verdict=verdict,
            has_regressions=has_regressions,
            is_semantically_equivalent=is_semantically_equivalent,
            summary=summary,
            invariant_regressions=invariant_regressions,
            invariants_fixed=invariants_fixed,
            policy_optimality=policy_optimality,
            dead_nodes=dead_nodes_diff,
            structural_diff=structural_diff,
            epistemic_diff=epistemic_diff,
            diagnostics=diagnostics,
            git_metadata=git_metadata,
        )

    def diff_git(
        self,
        repo_path: Union[str, Path],
        base_ref: str = "HEAD~1",
        head_ref: str = "HEAD",
        subpath: Optional[str] = None,
        entrypoint: Optional[str] = None,
    ) -> CausalDiffReport:
        """Ejecuta Causal Diff entre dos revisiones Git (`base_ref` vs `head_ref` o `'WORKTREE'`)."""
        from .git_integration import diff_git_revisions
        return diff_git_revisions(
            repo_path=repo_path,
            base_ref=base_ref,
            head_ref=head_ref,
            subpath=subpath,
            entrypoint=entrypoint,
            engine=self,
        )

    # ------------------------------------------------------------------
    # Sub-analizadores Internos
    # ------------------------------------------------------------------

    def _are_blackbox_nodes_equivalent(
        self,
        base_graph: CausalGraph,
        head_graph: CausalGraph,
        nid: str,
        probe_states: Optional[List[Dict[str, float]]] = None,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Compara determinísticamente mecanismos `_blackbox_callables` de `nid` sobre puntos de prueba del dominio."""
        bb_b = getattr(base_graph, "_blackbox_callables", {}) or {}
        bb_h = getattr(head_graph, "_blackbox_callables", {}) or {}
        if nid not in bb_b and nid not in bb_h:
            return True, None
        if (nid in bb_b) != (nid in bb_h):
            return False, {"reason": "callable_presence_changed"}
        args_b, fn_b = bb_b[nid]
        args_h, fn_h = bb_h[nid]
        if list(args_b) != list(args_h):
            return False, {"reason": "callable_signature_changed", "base_args": list(args_b), "head_args": list(args_h)}

        if probe_states is None:
            shared_leaves = sorted(
                lid
                for lid in (set(base_graph.nodes) & set(head_graph.nodes))
                if base_graph.nodes[lid].category in ("exogenous", "control")
                and head_graph.nodes[lid].category in ("exogenous", "control")
            )
            leaf_probes = _build_domain_leaf_probes(base_graph, head_graph, shared_leaves)
            dag_b, _, _, fns_b = self._oracle._compile_graph_mechanisms(base_graph)
            probe_states = []
            if nx.is_directed_acyclic_graph(dag_b):
                for lp in leaf_probes:
                    try:
                        st_p = self._oracle._evaluate_forward_with_do(base_graph, dag_b, fns_b, interventions=lp)
                        probe_states.append(st_p)
                    except Exception:
                        continue

        for st_probe in probe_states or []:
            if not all(a in st_probe for a in args_b):
                continue
            arg_tuple = [float(st_probe[a]) for a in args_b]
            err_b = False
            err_h = False
            vb = math.nan
            vh = math.nan
            try:
                vb = float(fn_b(*arg_tuple))
            except Exception:
                err_b = True
            try:
                vh = float(fn_h(*arg_tuple))
            except Exception:
                err_h = True
            if err_b != err_h:
                return False, {
                    "args": dict(zip(args_b, arg_tuple, strict=True)),
                    "base_error": err_b,
                    "head_error": err_h,
                }
            if not err_b:
                if math.isfinite(vb) != math.isfinite(vh):
                    return False, {
                        "args": dict(zip(args_b, arg_tuple, strict=True)),
                        "base_value": vb,
                        "head_value": vh,
                    }
                if math.isfinite(vb) and abs(vb - vh) > 1e-6 * max(1.0, abs(vb), abs(vh)):
                    return False, {
                        "args": {k_a: round(v_a, 6) for k_a, v_a in zip(args_b, arg_tuple, strict=True)},
                        "base_value": round(vb, 6),
                        "head_value": round(vh, 6),
                    }
        return True, None

    def _compute_structural_diff(
        self, base_graph: CausalGraph, head_graph: CausalGraph
    ) -> Dict[str, Any]:
        b_nodes = set(base_graph.nodes.keys())
        h_nodes = set(head_graph.nodes.keys())

        nodes_added = sorted(h_nodes - b_nodes)
        nodes_removed = sorted(b_nodes - h_nodes)
        nodes_modified: List[Dict[str, Any]] = []
        nodes_semantically_modified: List[str] = []

        bb_present = bool(
            getattr(base_graph, "_blackbox_callables", None) or getattr(head_graph, "_blackbox_callables", None)
        )
        cached_bb_probes: Optional[List[Dict[str, float]]] = None

        for nid in sorted(b_nodes & h_nodes):
            nb = base_graph.nodes[nid]
            nh = head_graph.nodes[nid]
            changes: Dict[str, Any] = {}
            sem_changed = False

            if nb.category != nh.category:
                changes["category"] = {"base": nb.category, "head": nh.category}
                sem_changed = True
            if nb.data_type != nh.data_type:
                changes["data_type"] = {"base": nb.data_type, "head": nh.data_type}
                sem_changed = True
            if (nb.bounds or {}) != (nh.bounds or {}):
                changes["bounds"] = {"base": nb.bounds, "head": nh.bounds}
                sem_changed = True
            if nb.current_value != nh.current_value and nb.category in ("exogenous", "control"):
                changes["current_value"] = {"base": nb.current_value, "head": nh.current_value}
                sem_changed = True
            if (nb.symbolic_expr or "") != (nh.symbolic_expr or ""):
                alg_eq = _are_symbolic_exprs_equivalent(nb.symbolic_expr, nh.symbolic_expr)
                changes["symbolic_expr"] = {
                    "base": nb.symbolic_expr,
                    "head": nh.symbolic_expr,
                    "algebraically_equivalent": alg_eq,
                }
                if not alg_eq:
                    sem_changed = True
            elif bb_present and nb.symbolic_expr is None and nh.symbolic_expr is None:
                bb_b_map = getattr(base_graph, "_blackbox_callables", {}) or {}
                bb_h_map = getattr(head_graph, "_blackbox_callables", {}) or {}
                if nid in bb_b_map or nid in bb_h_map:
                    if cached_bb_probes is None:
                        shared_leaves = sorted(
                            lid
                            for lid in (b_nodes & h_nodes)
                            if base_graph.nodes[lid].category in ("exogenous", "control")
                            and head_graph.nodes[lid].category in ("exogenous", "control")
                        )
                        leaf_probes = _build_domain_leaf_probes(base_graph, head_graph, shared_leaves)
                        dag_b, _, _, fns_b = self._oracle._compile_graph_mechanisms(base_graph)
                        cached_bb_probes = []
                        if nx.is_directed_acyclic_graph(dag_b):
                            for lp in leaf_probes:
                                try:
                                    cached_bb_probes.append(
                                        self._oracle._evaluate_forward_with_do(base_graph, dag_b, fns_b, interventions=lp)
                                    )
                                except Exception:
                                    continue
                    bb_eq, bb_wit = self._are_blackbox_nodes_equivalent(
                        base_graph, head_graph, nid, probe_states=cached_bb_probes
                    )
                    if not bb_eq:
                        changes["blackbox_mechanism"] = {
                            "equivalent": False,
                            "witness": bb_wit,
                        }
                        sem_changed = True

            if changes:
                nodes_modified.append({
                    "node": nid,
                    "semantically_changed": sem_changed,
                    "changes": changes,
                })
                if sem_changed:
                    nodes_semantically_modified.append(nid)

        b_edges = {(e.source, e.target, e.type) for e in base_graph.edges}
        h_edges = {(e.source, e.target, e.type) for e in head_graph.edges}
        edges_added = [{"source": u, "target": v, "type": t} for u, v, t in sorted(h_edges - b_edges)]
        edges_removed = [{"source": u, "target": v, "type": t} for u, v, t in sorted(b_edges - h_edges)]

        b_cids = set(base_graph.constraints.keys())
        h_cids = set(head_graph.constraints.keys())
        constraints_added = sorted(h_cids - b_cids)
        constraints_removed = sorted(b_cids - h_cids)
        constraints_modified: List[Dict[str, Any]] = []
        constraints_semantically_modified: List[str] = []

        for cid in sorted(b_cids & h_cids):
            cb = base_graph.constraints[cid]
            ch = head_graph.constraints[cid]
            if cb.expression.strip() != ch.expression.strip() or cb.type != ch.type:
                cmp_info = _compare_constraint_strength(base_graph, head_graph, cb.expression, ch.expression)
                is_eq = (cb.type == ch.type) and (cmp_info["relation"] == "equivalent")
                constraints_modified.append({
                    "constraint_id": cid,
                    "base_type": cb.type,
                    "head_type": ch.type,
                    "base_expression": cb.expression,
                    "head_expression": ch.expression,
                    "relation": cmp_info["relation"],
                    "is_weakened": bool(cmp_info["is_weakened"] or (cb.type == "hard" and ch.type == "soft")),
                    "witness": cmp_info.get("witness"),
                })
                if not is_eq:
                    constraints_semantically_modified.append(cid)

        return {
            "nodes_added": nodes_added,
            "nodes_removed": nodes_removed,
            "nodes_modified": nodes_modified,
            "nodes_semantically_modified": nodes_semantically_modified,
            "edges_added": edges_added,
            "edges_removed": edges_removed,
            "constraints_added": constraints_added,
            "constraints_removed": constraints_removed,
            "constraints_modified": constraints_modified,
            "constraints_semantically_modified": constraints_semantically_modified,
        }

    def _compute_epistemic_diff(
        self, base_graph: CausalGraph, head_graph: CausalGraph
    ) -> Dict[str, Any]:
        def _extract_unverified(g: CausalGraph) -> Tuple[Set[str], Dict[str, str]]:
            unv: Set[str] = set()
            reasons: Dict[str, str] = {}
            fid_rep = (g.metadata or {}).get("fidelity_report")
            if isinstance(fid_rep, dict):
                for nid in fid_rep.get("unverified_nodes") or []:
                    unv.add(nid)
                for nid, r in (fid_rep.get("unverified_reasons") or {}).items():
                    reasons[nid] = str(r)
            for nid, node in g.nodes.items():
                if isinstance(node.fidelity, dict) and not node.fidelity.get("verified", True):
                    unv.add(nid)
                    if node.fidelity.get("reason"):
                        reasons.setdefault(nid, str(node.fidelity["reason"]))
            return unv, reasons

        b_unv, _ = _extract_unverified(base_graph)
        h_unv, h_reasons = _extract_unverified(head_graph)
        newly_unverified = sorted(h_unv - b_unv)
        newly_verified = sorted(b_unv - h_unv)
        return {
            "base_unverified_nodes": sorted(b_unv),
            "head_unverified_nodes": sorted(h_unv),
            "newly_unverified_nodes": newly_unverified,
            "newly_verified_nodes": newly_verified,
            "head_unverified_reasons": h_reasons,
        }

    def _compute_dead_nodes_diff(
        self,
        base_graph: CausalGraph,
        head_graph: CausalGraph,
        base_is_dag: bool,
        head_is_dag: bool,
        reuse_base_evals: bool = False,
    ) -> Dict[str, Any]:
        base_dead_map: Dict[str, Dict[str, Any]] = {}
        head_dead_map: Dict[str, Dict[str, Any]] = {}

        if base_is_dag and base_graph.nodes:
            tr_b = self._oracle.trace(graph_data=base_graph)
            if tr_b.get("status") == "OK":
                for d in tr_b.get("dead_nodes", []):
                    if d.get("epistemic_status", "PROVEN_DEAD") == "PROVEN_DEAD":
                        base_dead_map[d["node"]] = d

        if reuse_base_evals or (base_graph is head_graph):
            head_dead_map = dict(base_dead_map)
        elif head_is_dag and head_graph.nodes:
            tr_h = self._oracle.trace(graph_data=head_graph)
            if tr_h.get("status") == "OK":
                for d in tr_h.get("dead_nodes", []):
                    if d.get("epistemic_status", "PROVEN_DEAD") == "PROVEN_DEAD":
                        head_dead_map[d["node"]] = d

        added_dead_nodes: List[Dict[str, Any]] = []
        for nid in sorted(set(head_dead_map.keys()) - set(base_dead_map.keys())):
            info = dict(head_dead_map[nid])
            info["origin"] = "newly_added_actor" if nid not in base_graph.nodes else "disconnected_existing_actor"
            added_dead_nodes.append(info)

        removed_dead_ids = sorted(set(base_dead_map.keys()) - set(head_dead_map.keys()))

        return {
            "base_dead_nodes": sorted(base_dead_map.keys()),
            "head_dead_nodes": sorted(head_dead_map.keys()),
            "added_dead_nodes": added_dead_nodes,
            "added_dead_node_ids": [d["node"] for d in added_dead_nodes],
            "removed_dead_node_ids": removed_dead_ids,
            "has_new_dead_nodes": len(added_dead_nodes) > 0,
        }

    def _compute_invariant_regressions(
        self,
        base_graph: CausalGraph,
        head_graph: CausalGraph,
        base_is_dag: bool,
        head_is_dag: bool,
        reuse_base_evals: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if reuse_base_evals or (base_graph is head_graph):
            return [], []
        regressions: List[Dict[str, Any]] = []
        fixed: List[Dict[str, Any]] = []

        # 1. Invariantes de Conservación (T2: conservation_checks)
        b_cons_viol = {
            (chk.get("constraint_id", "c_ledger"), chk.get("function", "")): chk
            for chk in (base_graph.metadata or {}).get("conservation_checks", [])
            if not chk.get("is_balanced", True)
        }
        h_cons_viol = {
            (chk.get("constraint_id", "c_ledger"), chk.get("function", "")): chk
            for chk in (head_graph.metadata or {}).get("conservation_checks", [])
            if not chk.get("is_balanced", True)
        }
        for key, chk in h_cons_viol.items():
            if key not in b_cons_viol:
                regressions.append({
                    "code": "CONSERVATION_INVARIANT_BROKEN",
                    "category": "invariant_regression",
                    "severity": "critical",
                    "constraint_id": key[0],
                    "function": key[1],
                    "file": chk.get("file"),
                    "symbolic_residual": chk.get("symbolic_residual"),
                    "reason": (
                        f"Conservation invariant '{key[0]}' broken in function '{key[1]}' "
                        f"with symbolic residual R = {chk.get('symbolic_residual')} != 0."
                    ),
                })
        for key in b_cons_viol:
            if key not in h_cons_viol:
                fixed.append({
                    "code": "CONSERVATION_INVARIANT_RESTORED",
                    "constraint_id": key[0],
                    "function": key[1],
                    "reason": f"Previously unbalanced conservation check '{key[0]}' in '{key[1]}' is now balanced.",
                })

        # 2. Eliminación o debilitamiento/relajación de restricciones duras declaradas en C
        for cid, cb in base_graph.constraints.items():
            if cb.type != "hard":
                continue
            if cid not in head_graph.constraints:
                regressions.append({
                    "code": "HARD_CONSTRAINT_REMOVED",
                    "category": "invariant_regression",
                    "severity": "critical",
                    "constraint_id": cid,
                    "base_expression": cb.expression,
                    "reason": f"Hard invariant/constraint '{cid}' ({cb.expression}) was removed in head.",
                })
            else:
                ch = head_graph.constraints[cid]
                if ch.type != "hard":
                    regressions.append({
                        "code": "HARD_CONSTRAINT_DOWNGRADED",
                        "category": "invariant_regression",
                        "severity": "critical",
                        "constraint_id": cid,
                        "base_expression": cb.expression,
                        "reason": f"Hard constraint '{cid}' was downgraded from 'hard' to '{ch.type}' in head.",
                    })
                elif cb.expression.strip() != ch.expression.strip():
                    cmp_c = _compare_constraint_strength(base_graph, head_graph, cb.expression, ch.expression)
                    if cmp_c["is_weakened"]:
                        regressions.append({
                            "code": "HARD_CONSTRAINT_WEAKENED",
                            "category": "invariant_regression",
                            "severity": "critical",
                            "constraint_id": cid,
                            "base_expression": cb.expression,
                            "head_expression": ch.expression,
                            "relation": cmp_c["relation"],
                            "witness": cmp_c.get("witness"),
                            "reason": (
                                f"Hard constraint '{cid}' was {cmp_c['relation']} from '{cb.expression}' "
                                f"to '{ch.expression}', admitting previously forbidden operating states."
                            ),
                        })

        # 2b. Relajación o eliminación de cotas duras en palancas de control (X_BOUNDS)
        for nid in sorted(set(base_graph.nodes.keys()) & set(head_graph.nodes.keys())):
            nb = base_graph.nodes[nid]
            nh = head_graph.nodes[nid]
            if nb.category != "control" or nh.category != "control":
                continue
            b_bounds = nb.bounds or {}
            h_bounds = nh.bounds or {}
            b_min, b_max = b_bounds.get("min"), b_bounds.get("max")
            h_min, h_max = h_bounds.get("min"), h_bounds.get("max")
            min_relaxed = (b_min is not None) and (h_min is None or float(h_min) < float(b_min) - 1e-9)
            max_relaxed = (b_max is not None) and (h_max is None or float(h_max) > float(b_max) + 1e-9)
            if min_relaxed or max_relaxed:
                regressions.append({
                    "code": "CONTROL_BOUNDS_WEAKENED",
                    "category": "invariant_regression",
                    "severity": "critical",
                    "node": nid,
                    "base_bounds": b_bounds,
                    "head_bounds": h_bounds,
                    "reason": (
                        f"Hard control box bounds on '{nid}' were relaxed from {b_bounds} in base "
                        f"to {h_bounds} in head, expanding the admissible action space."
                    ),
                })

        # 3. Violaciones de restricciones duras en el estado nominal actual (`do({})`)
        base_nom_viol: Set[str] = set()
        if base_is_dag and base_graph.nodes:
            b_nom = self._oracle.do(interventions={}, graph_data=base_graph)
            if b_nom.get("status") == "OK":
                base_nom_viol = set(b_nom.get("violated_constraints", []))

        if head_is_dag and head_graph.nodes:
            h_nom = self._oracle.do(interventions={}, graph_data=head_graph)
            if h_nom.get("status") == "OK":
                head_nom_viol = set(h_nom.get("violated_constraints", []))
                margins_h = h_nom.get("constraint_margins", {})
                for v_cid in sorted(head_nom_viol - base_nom_viol):
                    regressions.append({
                        "code": "NOMINAL_INVARIANT_VIOLATION",
                        "category": "invariant_regression",
                        "severity": "critical",
                        "constraint_id": v_cid,
                        "margin": margins_h.get(v_cid),
                        "reason": (
                            f"Nominal operating state in head violates hard constraint '{v_cid}' "
                            f"(safety margin = {margins_h.get(v_cid)})."
                        ),
                    })
                for f_cid in sorted(base_nom_viol - head_nom_viol):
                    fixed.append({
                        "code": "NOMINAL_INVARIANT_RESTORED",
                        "constraint_id": f_cid,
                        "reason": f"Hard constraint '{f_cid}' violated in base nominal state is now satisfied in head.",
                    })

        # 4. Invariantes universales sobre estados/shocks exógenos falsificadas en head pero válidas en base
        if head_is_dag and head_graph.nodes:
            control_set_h = {nid for nid, n in head_graph.nodes.items() if n.category == "control"}
            for cid, ch in head_graph.constraints.items():
                if ch.type != "hard" or "sum(" in (ch.expression or ""):
                    continue
                vars_in_c = set(_extract_identifiers(ch.expression))
                # Auditar leyes sobre estados / variables exógenas (ej. conservación, saldos >= 0, SLAs)
                is_state_or_exo_law = bool(vars_in_c) and not vars_in_c.issubset(control_set_h)
                if not is_state_or_exo_law:
                    continue
                # Verificar sobre el dominio admisible Omega_C de head
                p_head = prove_on_graph(head_graph, constraint_id=cid, assume_system_constraints=True, n_samples=64)
                if p_head.get("status") == "FALSIFIED":
                    was_falsified_in_base = False
                    if base_is_dag and cid in base_graph.constraints:
                        p_base = prove_on_graph(base_graph, constraint_id=cid, assume_system_constraints=True, n_samples=64)
                        was_falsified_in_base = (p_base.get("status") == "FALSIFIED")
                    if not was_falsified_in_base:
                        already_nom = any(
                            r.get("code") == "NOMINAL_INVARIANT_VIOLATION" and r.get("constraint_id") == cid
                            for r in regressions
                        )
                        if not already_nom:
                            regressions.append({
                                "code": "STATE_INVARIANT_FALSIFIED",
                                "category": "invariant_regression",
                                "severity": "critical",
                                "constraint_id": cid,
                                "expression": ch.expression,
                                "counterexample": p_head.get("counterexample"),
                                "violation_magnitude": p_head.get("violation_magnitude"),
                                "reason": (
                                    f"Hard state invariant '{cid}' ({ch.expression}) is falsified in head "
                                    f"at witness {p_head.get('counterexample')}."
                                ),
                            })

        # 5. Discrepancias Normativas Documentación vs Código (T3)
        b_t3 = {
            (d.get("node"), d.get("doc_file")): d
            for d in (base_graph.metadata or {}).get("doc_discrepancies", [])
        }
        h_t3 = {
            (d.get("node"), d.get("doc_file")): d
            for d in (head_graph.metadata or {}).get("doc_discrepancies", [])
        }
        for key, d_item in h_t3.items():
            prev = b_t3.get(key)
            if prev is None or (prev.get("code_value") != d_item.get("code_value")) or (prev.get("doc_value") != d_item.get("doc_value")):
                regressions.append({
                    "code": "DOC_CODE_DISCREPANCY_INTRODUCED",
                    "category": "invariant_regression",
                    "severity": "critical",
                    "node": d_item.get("node"),
                    "doc_file": d_item.get("doc_file"),
                    "doc_value": d_item.get("doc_value"),
                    "code_value": d_item.get("code_value"),
                    "reason": (d_item.get("details") or {}).get(
                        "reason",
                        f"Normative documentation vs code discrepancy introduced on actor '{d_item.get('node')}'.",
                    ),
                })

        # 6. Contratos funcionales Zero-Config (P5 sin sidecar y sin palancas `control`):
        #    auditar relajación de precondiciones AST, singularidades introducidas y deriva matemática del target.
        is_zero_cfg_functional = (
            bool((base_graph.metadata or {}).get("generic_package_adapter"))
            and bool((head_graph.metadata or {}).get("generic_package_adapter"))
            and not bool((base_graph.metadata or {}).get("sidecar_loaded"))
            and not bool((head_graph.metadata or {}).get("sidecar_loaded"))
            and not any(n.category == "control" for n in base_graph.nodes.values())
            and not any(n.category == "control" for n in head_graph.nodes.values())
        )
        if is_zero_cfg_functional:
            shared_exo_leaves = sorted(
                lid
                for lid in (set(base_graph.nodes.keys()) & set(head_graph.nodes.keys()))
                if base_graph.nodes[lid].category == "exogenous"
                and head_graph.nodes[lid].category == "exogenous"
            )
            for lid in shared_exo_leaves:
                nb_l = base_graph.nodes[lid]
                nh_l = head_graph.nodes[lid]
                b_bnds = nb_l.bounds or {}
                h_bnds = nh_l.bounds or {}
                b_min, b_max = b_bnds.get("min"), b_bnds.get("max")
                h_min, h_max = h_bnds.get("min"), h_bnds.get("max")
                min_rel = (b_min is not None) and (h_min is None or float(h_min) < float(b_min) - 1e-9)
                max_rel = (b_max is not None) and (h_max is None or float(h_max) > float(b_max) + 1e-9)
                if min_rel or max_rel:
                    regressions.append({
                        "code": "PRECONDITION_BOUNDS_WEAKENED",
                        "category": "invariant_regression",
                        "severity": "critical",
                        "node": lid,
                        "base_bounds": b_bnds,
                        "head_bounds": h_bnds,
                        "reason": (
                            f"Input precondition bounds on parameter '{lid}' were relaxed or removed "
                            f"from {b_bnds} in base to {h_bnds} in head."
                        ),
                    })

            if base_is_dag and head_is_dag and base_graph.nodes and head_graph.nodes:
                b_target, _ = self._oracle._resolve_target_id(base_graph, None)
                h_target, _ = self._oracle._resolve_target_id(head_graph, None)
                if b_target is not None and h_target is not None and b_target == h_target:
                    sym_leaf_eq = _are_leaf_substituted_targets_equivalent(
                        base_graph, head_graph, b_target, h_target
                    )
                    leaf_probes = _build_domain_leaf_probes(base_graph, head_graph, shared_exo_leaves)
                    dag_b, _, _, fns_b = self._oracle._compile_graph_mechanisms(base_graph)
                    dag_h, _, _, fns_h = self._oracle._compile_graph_mechanisms(head_graph)

                    b_hard_constrs = [c for c in base_graph.constraints.values() if c.type == "hard"]
                    h_hard_constrs = [c for c in head_graph.constraints.values() if c.type == "hard"]
                    leaf_set = set(shared_exo_leaves)
                    h_leaf_constrs = [
                        c for c in h_hard_constrs if set(_extract_identifiers(c.expression)).issubset(leaf_set)
                    ]

                    singularity_witness: Optional[Dict[str, Any]] = None
                    drift_witness: Optional[Dict[str, Any]] = None

                    for lp in leaf_probes:
                        in_box = True
                        for lid, lv in lp.items():
                            for g_chk in (base_graph, head_graph):
                                bc = g_chk.nodes[lid].bounds or {}
                                if bc.get("min") is not None and lv < float(bc["min"]) - 1e-12:
                                    in_box = False
                                    break
                                if bc.get("max") is not None and lv > float(bc["max"]) + 1e-12:
                                    in_box = False
                                    break
                            if not in_box:
                                break
                        if not in_box:
                            continue

                        if any(not evaluate_constraint_at_state(c.expression, lp, tol=1e-9)[0] for c in h_leaf_constrs):
                            continue

                        try:
                            st_b = self._oracle._evaluate_forward_with_do(base_graph, dag_b, fns_b, interventions=lp)
                            vb = float(st_b[b_target])
                        except Exception:
                            continue
                        if not math.isfinite(vb):
                            continue
                        if any(not evaluate_constraint_at_state(c.expression, st_b, tol=1e-7)[0] for c in b_hard_constrs):
                            continue

                        try:
                            st_h = self._oracle._evaluate_forward_with_do(head_graph, dag_h, fns_h, interventions=lp)
                            vh = float(st_h[h_target])
                        except Exception as exc_h:
                            if isinstance(exc_h, ArithmeticError) or "domain" in str(exc_h).lower():
                                if singularity_witness is None:
                                    singularity_witness = {
                                        "args": dict(lp),
                                        "base_value": round(vb, 8),
                                        "head_error": f"{type(exc_h).__name__}: {exc_h}",
                                    }
                            continue

                        if any(
                            c.id not in base_graph.constraints
                            and not evaluate_constraint_at_state(c.expression, st_h, tol=1e-7)[0]
                            for c in h_hard_constrs
                        ):
                            continue

                        if not math.isfinite(vh):
                            if singularity_witness is None:
                                singularity_witness = {
                                    "args": dict(lp),
                                    "base_value": round(vb, 8),
                                    "head_value": str(vh),
                                }
                            continue

                        if not sym_leaf_eq and abs(vh - vb) > 1e-6 * max(1.0, abs(vb), abs(vh)):
                            rel_d = abs(vh - vb) / max(1.0, abs(vb))
                            if drift_witness is None or rel_d > float(drift_witness.get("relative_delta", 0.0)):
                                drift_witness = {
                                    "args": {k_p: round(v_p, 8) for k_p, v_p in lp.items()},
                                    "base_value": round(vb, 8),
                                    "head_value": round(vh, 8),
                                    "abs_delta": round(abs(vh - vb), 8),
                                    "relative_delta": round(rel_d, 8),
                                }

                    if singularity_witness is not None:
                        regressions.append({
                            "code": "DOMAIN_SINGULARITY_INTRODUCED",
                            "category": "invariant_regression",
                            "severity": "critical",
                            "node": h_target,
                            "witness": singularity_witness,
                            "reason": (
                                f"Target mechanism '{h_target}' introduced an unguarded numerical singularity "
                                f"in head where base evaluates finitely ({singularity_witness})."
                            ),
                        })
                    if drift_witness is not None:
                        regressions.append({
                            "code": "MECHANISM_OUTPUT_DRIFT",
                            "category": "invariant_regression",
                            "severity": "critical",
                            "node": h_target,
                            "witness": drift_witness,
                            "reason": (
                                f"Zero-Config mechanism '{h_target}' diverges mathematically between base "
                                f"({drift_witness['base_value']}) and head ({drift_witness['head_value']}) "
                                f"at admissible input {drift_witness['args']}."
                            ),
                        })

        return regressions, fixed

    def _compute_policy_optimality_diff(
        self,
        base_graph: CausalGraph,
        head_graph: CausalGraph,
        base_is_dag: bool,
        head_is_dag: bool,
        reuse_base_evals: bool = False,
    ) -> Dict[str, Any]:
        base_sense = str((base_graph.metadata or {}).get("sense", "max")).lower()
        head_sense = str((head_graph.metadata or {}).get("sense", "max")).lower()
        base_sense = "min" if base_sense.startswith("min") else "max"
        head_sense = "min" if head_sense.startswith("min") else "max"

        b_target, _ = self._oracle._resolve_target_id(base_graph, None)
        h_target, _ = self._oracle._resolve_target_id(head_graph, None)

        sol_b = (
            self._oracle.solve(target_id=b_target, sense=base_sense, graph_data=base_graph)
            if (base_is_dag and b_target is not None)
            else {"status": "UNSUPPORTED", "controls": {}, "objective_value": None}
        )
        sol_h = (
            sol_b
            if (reuse_base_evals or (base_graph is head_graph))
            else (
                self._oracle.solve(target_id=h_target, sense=head_sense, graph_data=head_graph)
                if (head_is_dag and h_target is not None)
                else {"status": "UNSUPPORTED", "controls": {}, "objective_value": None}
            )
        )

        b_status = sol_b.get("status", "UNSUPPORTED")
        h_status = sol_h.get("status", "UNSUPPORTED")
        b_cert = sol_b.get("certificate_status")
        h_cert = sol_h.get("certificate_status")
        b_val = sol_b.get("objective_value")
        h_val = sol_h.get("objective_value")
        b_ctrls = sol_b.get("controls") or {}
        h_ctrls = sol_h.get("controls") or {}

        status_regressed = (b_status == "OPTIMAL" and h_status != "OPTIMAL")
        cert_degraded = (
            b_status == "OPTIMAL"
            and h_status == "OPTIMAL"
            and b_cert == "CERTIFIED_OPTIMAL"
            and h_cert != "CERTIFIED_OPTIMAL"
        )
        sense_changed = (base_sense != head_sense)
        target_changed = (b_target != h_target)

        obj_delta: Optional[float] = None
        rel_obj_delta: Optional[float] = None
        direction = "incomparable"
        is_regression = bool(status_regressed or cert_degraded)

        if b_status == "OPTIMAL" and h_status == "OPTIMAL" and b_val is not None and h_val is not None:
            if not sense_changed and not target_changed:
                obj_delta = float(h_val) - float(b_val)
                rel_obj_delta = obj_delta / max(1.0, abs(float(b_val)))
                if abs(obj_delta) <= self.optimality_tol:
                    direction = "unchanged"
                elif head_sense == "max":
                    if obj_delta < -self.optimality_tol:
                        direction = "degraded"
                        is_regression = True
                    else:
                        direction = "improved"
                else:  # head_sense == "min"
                    if obj_delta > self.optimality_tol:
                        direction = "degraded"
                        is_regression = True
                    else:
                        direction = "improved"
            else:
                direction = "sense_or_target_changed"
        elif status_regressed:
            direction = "status_regressed"
        elif b_status != "OPTIMAL" and h_status == "OPTIMAL":
            direction = "status_improved"

        # Desplazamiento de las palancas óptimas X*
        shared_ctrls = sorted(set(b_ctrls.keys()) & set(h_ctrls.keys()))
        ctrl_deltas: Dict[str, float] = {
            cid: round(float(h_ctrls[cid]) - float(b_ctrls[cid]), 6)
            for cid in shared_ctrls
        }
        policy_shifted = bool(
            any(abs(d) > self.lever_shift_tol for d in ctrl_deltas.values())
            or (set(b_ctrls.keys()) != set(h_ctrls.keys()) and b_status == "OPTIMAL" and h_status == "OPTIMAL")
        )

        # Evaluación cruzada: ¿Qué ocurre si aplicamos la política óptima anterior X*_base en el nuevo grafo head?
        base_policy_in_head: Optional[Dict[str, Any]] = None
        old_policy_became_infeasible = False
        if b_status == "OPTIMAL" and b_ctrls and head_is_dag and h_target is not None:
            shared_interventions = {cid: b_ctrls[cid] for cid in shared_ctrls if cid in head_graph.nodes}
            if shared_interventions:
                cross_do = self._oracle.do(
                    interventions=shared_interventions,
                    target_id=h_target,
                    graph_data=head_graph,
                )
                if cross_do.get("status") == "OK":
                    cross_feas = bool(cross_do.get("is_feasible", True))
                    cross_j = float(cross_do["intervened_target_value"])
                    regret = None
                    if h_val is not None:
                        regret = (float(h_val) - cross_j) if head_sense == "max" else (cross_j - float(h_val))
                        regret = round(max(0.0, regret), 6)
                    old_policy_became_infeasible = not cross_feas
                    base_policy_in_head = {
                        "evaluated_controls": shared_interventions,
                        "is_feasible": cross_feas,
                        "violated_constraints": cross_do.get("violated_constraints", []),
                        "objective_value": round(cross_j, 6),
                        "regret_vs_head_optimum": regret,
                    }

        # Auditar optimizadores locales miopes (T4)
        local_optima_regressions: List[Dict[str, Any]] = []
        if (
            not reuse_base_evals
            and base_graph is not head_graph
            and head_is_dag
            and head_graph.nodes
            and (head_graph.metadata or {}).get("local_optimizers")
        ):
            try:
                h_t4 = [d for d in SystemAuditor(graph=head_graph).audit_all() if d.get("id") == "T4"]
                b_t4_map = {}
                if base_is_dag and base_graph.nodes and (base_graph.metadata or {}).get("local_optimizers"):
                    b_t4_map = {
                        d.get("function"): float(d.get("bilevel_loss", 0.0))
                        for d in SystemAuditor(graph=base_graph).audit_all()
                        if d.get("id") == "T4"
                    }
                for d4 in h_t4:
                    fn_name = d4.get("function")
                    loss_h = float(d4.get("bilevel_loss", 0.0))
                    loss_b = b_t4_map.get(fn_name)
                    if loss_b is None or loss_h > loss_b + self.optimality_tol:
                        is_regression = True
                        local_optima_regressions.append({
                            "code": "LOCAL_OPTIMA_TRAP_REGRESSION",
                            "category": "policy_optimality",
                            "severity": "critical",
                            "function": fn_name,
                            "bilevel_loss": loss_h,
                            "previous_bilevel_loss": loss_b,
                            "reason": (d4.get("details") or {}).get(
                                "reason", f"Myopic local optimizer '{fn_name}' causes bilevel loss {loss_h:.2f}."
                            ),
                        })
            except Exception:
                pass

        b_active = set(sol_b.get("active_constraints") or [])
        h_active = set(sol_h.get("active_constraints") or [])
        active_added = sorted(h_active - b_active)
        active_removed = sorted(b_active - h_active)

        policy_changed = bool(
            is_regression
            or policy_shifted
            or direction in ("improved", "degraded", "status_improved", "sense_or_target_changed")
            or sense_changed
            or target_changed
            or old_policy_became_infeasible
        )

        if status_regressed:
            summary_reason = f"Solver status regressed from {b_status} to {h_status}."
        elif direction == "degraded" and obj_delta is not None:
            summary_reason = (
                f"Optimal {head_sense} objective '{h_target}' degraded from {b_val:.4f} to {h_val:.4f} "
                f"(delta = {obj_delta:+.4f})."
            )
        elif old_policy_became_infeasible:
            summary_reason = (
                f"Previously optimal policy {b_ctrls} became INFEASIBLE in head "
                f"(violates {base_policy_in_head['violated_constraints'] if base_policy_in_head else []})."
            )
        elif policy_shifted:
            summary_reason = f"Optimal control policy shifted ({ctrl_deltas}) with objective direction '{direction}'."
        else:
            summary_reason = f"Policy optimality status '{direction}'."

        return {
            "target_id": h_target,
            "base_target_id": b_target,
            "sense": head_sense,
            "base_sense": base_sense,
            "sense_changed": sense_changed,
            "target_changed": target_changed,
            "base_status": b_status,
            "head_status": h_status,
            "base_certificate_status": b_cert,
            "head_certificate_status": h_cert,
            "status_regressed": status_regressed,
            "certificate_degraded": cert_degraded,
            "base_optimal_value": b_val,
            "head_optimal_value": h_val,
            "objective_delta": round(obj_delta, 6) if obj_delta is not None else None,
            "relative_objective_delta": round(rel_obj_delta, 6) if rel_obj_delta is not None else None,
            "direction": direction,
            "is_regression": is_regression,
            "policy_shifted": policy_shifted,
            "policy_changed": policy_changed,
            "old_policy_became_infeasible": old_policy_became_infeasible,
            "base_optimal_controls": b_ctrls,
            "head_optimal_controls": h_ctrls,
            "control_deltas": ctrl_deltas,
            "base_policy_in_head": base_policy_in_head,
            "active_constraints_added": active_added,
            "active_constraints_removed": active_removed,
            "head_iis_constraints": sol_h.get("iis_constraints", []),
            "local_optima_regressions": local_optima_regressions,
            "summary_reason": summary_reason,
        }


def diff_graphs(
    base_graph: Union[CausalGraph, Dict[str, Any]],
    head_graph: Union[CausalGraph, Dict[str, Any]],
    optimality_tol: float = 1e-3,
    fail_on_dead_nodes: bool = True,
) -> CausalDiffReport:
    """Función directa de alto nivel para comparar dos grafos causales."""
    engine = CausalDiffEngine(optimality_tol=optimality_tol, fail_on_dead_nodes=fail_on_dead_nodes)
    return engine.diff(base=base_graph, head=head_graph)


def diff_sources(
    base_source: Union[CausalGraph, Dict[str, Any], str, Path],
    head_source: Union[CausalGraph, Dict[str, Any], str, Path],
    entrypoint: Optional[str] = None,
    optimality_tol: float = 1e-3,
    fail_on_dead_nodes: bool = True,
) -> CausalDiffReport:
    """Compara cualesquiera dos artefactos causales (directorios, archivos `.py`/`.json`, código inline o grafos)."""
    engine = CausalDiffEngine(optimality_tol=optimality_tol, fail_on_dead_nodes=fail_on_dead_nodes)
    return engine.diff(base=base_source, head=head_source, entrypoint=entrypoint)
