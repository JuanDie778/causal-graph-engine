"""Deterministic Zero-Config Coverage Probe for External OSS Packages (docs/07 Phase F1 / Experiment E1).

Audits `GenericPackageAdapter` as-is (without `actordb.yaml` and without modifying `cge/`) across the
4 frozen OSS packages in `benchmark/field_bench/repos/`:
  1. Static AST census of all public functions (`not name.startswith("_")`), transparently separating
     non-quantitative helpers (`NO_RETURN_VALUE`, `ZERO_ARITY`, `VISUALIZATION_OR_CLI_HELPER`) and OOP class methods.
  2. Zero-Config compilation via `GenericPackageAdapter` into `L0_L1_SYMBOLIC` or `L2_SAFE_AST_SIMULATION`,
     detecting cross-module name shadowing (`COMPILE_NAME_SHADOWED_ACROSS_MODULES`) and classifying all failures.
  3. Empirical Sobol fidelity check (N=64 deterministic points) comparing `ActorDBOracle` graph evaluation
     against the real imported Python function from the frozen upstream package (`max_rel_err <= 1e-6`),
     isolated inside a persistent worker subprocess with a hard per-function OS timeout (`3.0s`) so unbounded
     upstream loops or pathological symbolic expressions can never hang the probe.

Usage:
    python benchmark/field_bench/coverage_probe.py --output-dir benchmark/field_bench/results
    python benchmark/field_bench/coverage_probe.py --verify-report benchmark/field_bench/results/e1_coverage_v0.json
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib
import inspect
import io
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import qmc

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.field_bench.corpus_registry import (  # noqa: E402
    FROZEN_CORPUS_BY_ID,
    FROZEN_CORPUS_V0,
    FrozenRepoSpec,
)
from benchmark.field_bench.freeze_corpus import REPOS_ROOT, verify_corpus  # noqa: E402
from cge.ingest_adapters.base import StaticRepoASTExtractor  # noqa: E402
from cge.ingest_adapters.generic_adapter import GenericPackageAdapter  # noqa: E402
from cge.mcp.oracle import ActorDBOracle  # noqa: E402
from cge.schema import CausalGraph  # noqa: E402

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
SOBOL_BASE_SAMPLES = 64
MIN_VALID_SOBOL_POINTS = 8
FIDELITY_REL_TOL = 1e-6
PER_FUNCTION_HARD_TIMEOUT_SEC = 3.5

_NON_QUANT_DIR_PARTS = {"viz", "plots", "plotting", "cli", "themes", "reporting"}
_NON_QUANT_FN_PREFIXES = (
    "plot_",
    "draw_",
    "show_",
    "print_",
    "format_",
    "save_",
    "load_",
    "read_",
    "write_",
    "export_",
    "to_html",
    "to_markdown",
    "to_json",
    "from_json",
    "set_theme",
    "get_theme",
)

# Structured failure taxonomy codes
TAXONOMY_CODES: Tuple[str, ...] = (
    "COMPILE_NAME_SHADOWED_ACROSS_MODULES",
    "COMPILE_EXTERNAL_CALL_UNSUPPORTED",
    "COMPILE_O2_STATE_OR_OBJECT_ATTR",
    "COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION",
    "COMPILE_NON_NUMERIC_PARAM_DEFAULT",
    "COMPILE_NOMINAL_GUARD_TRIGGERED",
    "COMPILE_OTHER_ERROR",
    "ORIG_IMPORT_ERROR",
    "FIDELITY_NON_SCALAR_RETURN",
    "FIDELITY_INSUFFICIENT_DOMAIN_POINTS",
    "FIDELITY_NUMERICAL_DIVERGENCE",
    "FIDELITY_EVAL_TIMEOUT",
)


@dataclass
class FunctionProbeRecord:
    """Per-function outcome in Experiment E1."""

    pkg_id: str
    module_import: str
    rel_file: str
    fn_name: str
    lineno: int
    arity: int
    is_discovered_root: bool
    compilation_status: str  # L0_L1_SYMBOLIC | L2_SAFE_AST_SIMULATION | COMPILE_FAILED
    epistemic_seal: Optional[str]
    certified: bool
    failure_code: Optional[str]
    failure_detail: Optional[str]
    valid_sobol_points: int
    attempted_sobol_points: int
    max_rel_error: Optional[float]
    elapsed_ms: float


def _has_non_none_return(fn_node: ast.FunctionDef) -> bool:
    for sub in ast.walk(fn_node):
        if sub is not fn_node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(sub, ast.Return) and sub.value is not None:
            if not (isinstance(sub.value, ast.Constant) and sub.value.value is None):
                return True
    return False


def _has_yield(fn_node: ast.FunctionDef) -> bool:
    for sub in ast.walk(fn_node):
        if sub is not fn_node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(sub, (ast.Yield, ast.YieldFrom)):
            return True
    return False


def _classify_non_quantitative_exclusion(
    rel_pkg_posix: str,
    fn_node: ast.FunctionDef,
) -> Optional[str]:
    """Deterministic AST filter for pure visualization, CLI, I/O, or void/0-arg utilities."""
    parts_low = {pt.lower() for pt in Path(rel_pkg_posix).parts}
    fname_low = Path(rel_pkg_posix).stem.lower()
    fn_low = fn_node.name.lower()

    if fname_low in ("__main__", "cli", "_version", "version"):
        return "CLI_OR_VERSION_MODULE"
    if parts_low & _NON_QUANT_DIR_PARTS:
        return "VISUALIZATION_OR_CLI_MODULE"
    if fn_low == "main" or fn_low.startswith(_NON_QUANT_FN_PREFIXES):
        return "VISUALIZATION_OR_IO_FUNCTION_NAME"

    all_args = (
        list(getattr(fn_node.args, "posonlyargs", []))
        + list(fn_node.args.args)
        + list(fn_node.args.kwonlyargs)
    )
    user_args = [a.arg for a in all_args if a.arg not in ("self", "cls")]
    if len(user_args) == 0 and fn_node.args.vararg is None:
        return "ZERO_ARITY"

    if not _has_non_none_return(fn_node) and not _has_yield(fn_node):
        return "NO_RETURN_VALUE"

    return None


def classify_compilation_failure(fn_node: ast.FunctionDef, exc: BaseException) -> str:
    """Deterministically maps an AST + exception pair into a canonical E1 failure code."""
    msg = f"{type(exc).__name__}: {exc}"
    msg_low = msg.lower()

    if _has_yield(fn_node) or "unknown submodel" in msg_low:
        return "COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION"

    # Explicit AST interpreter rejection messages from _SafeSimulationASTInterpreter (cge/ingest_adapters/base.py)
    if "disallowed call in safe ast simulation" in msg_low or "disallowed identifier" in msg_low:
        return "COMPILE_EXTERNAL_CALL_UNSUPPORTED"
    if "unsupported ast expression in safe simulation: attribute" in msg_low or (
        "unsupported assignment target" in msg_low and "attribute" in msg_low
    ):
        return "COMPILE_O2_STATE_OR_OBJECT_ATTR"
    if any(
        phrase in msg_low
        for phrase in (
            "unsupported comparison operator",
            "unsupported ast statement",
            "unsupported ast expression in safe simulation",
            "unsupported binary/augmented operator",
            "unsupported unary operator",
            "unsupported augassign target",
            "tuple unpacking length mismatch",
            "step budget",
            "maximum helper call depth",
            "recursion",
        )
    ):
        return "COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION"
    if "unsupported attribute" in msg_low or "unsupported method" in msg_low:
        if any(
            tok in msg_low
            for tok in ("'np'", "'numpy'", "'scipy'", "'pd'", "'pandas'", "'nx'", "'networkx'", "'stats'", "'optimize'")
        ):
            return "COMPILE_EXTERNAL_CALL_UNSUPPORTED"
        return "COMPILE_O2_STATE_OR_OBJECT_ATTR"
    if isinstance(exc, NameError) or "unknown identifier" in msg_low or "unsupported callable" in msg_low:
        return "COMPILE_EXTERNAL_CALL_UNSUPPORTED"

    if isinstance(exc, (TypeError, KeyError, IndexError, AttributeError)):
        return "COMPILE_NON_NUMERIC_PARAM_DEFAULT"

    if isinstance(exc, (ValueError, ZeroDivisionError, OverflowError, AssertionError)):
        if (
            "returned none" in msg_low
            or "zero numeric" in msg_low
            or "unsupported return type" in msg_low
            or "unsupported symbolic return value" in msg_low
        ):
            return "COMPILE_NON_NUMERIC_PARAM_DEFAULT"
        return "COMPILE_NOMINAL_GUARD_TRIGGERED"

    return "COMPILE_OTHER_ERROR"


def _git_head_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "UNKNOWN"


def _build_sampling_intervals(
    graph: CausalGraph,
    leaf_ids: Sequence[str],
) -> Dict[str, Tuple[float, float]]:
    """Constructs deterministic finite sampling boxes [lo, hi] for each leaf actor."""
    intervals: Dict[str, Tuple[float, float]] = {}
    for nid in leaf_ids:
        node = graph.nodes[nid]
        dt = node.data_type or "continuous"
        nom = float(node.current_value) if node.current_value is not None else 1.0
        b = node.bounds if isinstance(node.bounds, dict) else {}
        b_min = b.get("min")
        b_max = b.get("max")
        lo = float(b_min) if (b_min is not None and math.isfinite(float(b_min))) else None
        hi = float(b_max) if (b_max is not None and math.isfinite(float(b_max))) else None

        if dt == "boolean":
            intervals[nid] = (0.0, 1.0)
            continue

        n_low = nid.lower()
        is_prob_or_rate = any(
            tok in n_low
            for tok in ("rate", "interest", "prob", "alpha", "beta", "gamma", "sigma", "fraction", "ratio", "efficiency")
        )

        if lo is not None and hi is not None and hi > lo:
            span = min(hi - lo, max(1.0, abs(nom) * 2.0))
            center = min(max(nom, lo + 0.1 * span), hi - 0.1 * span)
            s_lo = max(lo + 1e-4 * span, center - 0.45 * span)
            s_hi = min(hi - 1e-4 * span, center + 0.45 * span)
            if s_hi <= s_lo:
                s_lo, s_hi = lo, hi
        elif lo is not None:
            if is_prob_or_rate and lo >= 0.0 and nom < 1.0:
                s_lo = max(lo + 1e-3, 0.05)
                s_hi = 0.95
            elif dt == "discrete":
                base = max(int(math.ceil(lo)), max(1, int(round(nom))))
                s_lo = float(max(int(math.ceil(lo)), max(1, base - 2)))
                s_hi = float(base + 8)
            else:
                anchor = max(abs(nom), abs(lo) + 1.0, 1.0)
                s_lo = max(lo + 1e-3, nom * 0.5 if nom > lo else lo + 0.1 * anchor)
                s_hi = max(s_lo + 0.5, nom * 1.5 if nom > lo else lo + 2.0 * anchor)
        elif hi is not None:
            span = max(abs(nom), 1.0)
            s_hi = hi - 1e-3
            s_lo = min(s_hi - 0.5, nom - 1.5 * span)
        else:
            if is_prob_or_rate and 0.0 < abs(nom) < 1.0:
                s_lo, s_hi = 0.05, 0.95
            elif dt == "discrete":
                base = max(1, int(round(nom))) if nom >= 0 else int(round(nom))
                s_lo, s_hi = float(max(1, base - 2)), float(base + 8)
            elif abs(nom) > 1e-6:
                lo_c = nom * 0.5
                hi_c = nom * 1.5
                s_lo, s_hi = (min(lo_c, hi_c), max(lo_c, hi_c))
                if s_lo <= 0.0 < nom:
                    s_lo = max(1e-3, nom * 0.25)
            else:
                s_lo, s_hi = 0.25, 4.0

        if s_hi <= s_lo:
            s_hi = s_lo + 1.0
        intervals[nid] = (float(s_lo), float(s_hi))

    return intervals


def _extract_scalar_or_dict_target(raw_ret: Any, target_id: str) -> Tuple[bool, Optional[float], Optional[str]]:
    """Extracts finite float scalar from original Python return value matching GenericPackageAdapter semantics."""
    if isinstance(raw_ret, dict):
        if target_id not in raw_ret:
            return False, None, "FIDELITY_NON_SCALAR_RETURN"
        val = raw_ret[target_id]
        if isinstance(val, (bool, int, float, np.number)) and not isinstance(val, complex):
            fv = (1.0 if val else 0.0) if isinstance(val, (bool, np.bool_)) else float(val)
            return (True, fv, None) if math.isfinite(fv) else (False, None, "NON_FINITE")
        return False, None, "FIDELITY_NON_SCALAR_RETURN"

    if inspect.isgenerator(raw_ret) or isinstance(raw_ret, (tuple, list, set)):
        return False, None, "FIDELITY_NON_SCALAR_RETURN"

    if isinstance(raw_ret, np.ndarray):
        if raw_ret.ndim == 0 and np.issubdtype(raw_ret.dtype, np.number):
            fv = float(raw_ret.item())
            return (True, fv, None) if math.isfinite(fv) else (False, None, "NON_FINITE")
        return False, None, "FIDELITY_NON_SCALAR_RETURN"

    if isinstance(raw_ret, (bool, np.bool_)):
        return True, (1.0 if raw_ret else 0.0), None

    if isinstance(raw_ret, (int, float, np.number)) and not isinstance(raw_ret, complex):
        fv = float(raw_ret)
        return (True, fv, None) if math.isfinite(fv) else (False, None, "NON_FINITE")

    return False, None, "FIDELITY_NON_SCALAR_RETURN"


def verify_sobol_fidelity(
    oracle: ActorDBOracle,
    graph: CausalGraph,
    orig_fn: Callable[..., Any],
    n_samples: int = SOBOL_BASE_SAMPLES,
) -> Tuple[bool, Optional[str], Optional[str], int, int, Optional[float], Optional[str]]:
    """Evaluates compiled CausalGraph vs real Python `orig_fn` over deterministic Sobol samples."""
    target_nodes = [nid for nid, n in graph.nodes.items() if n.category == "target"]
    if not target_nodes:
        return False, "COMPILE_OTHER_ERROR", "Compiled graph has zero target nodes.", 0, 0, None, None
    target_id = target_nodes[0]

    leaf_ids = [nid for nid, n in graph.nodes.items() if n.category in ("exogenous", "control")]
    if not leaf_ids:
        return False, "COMPILE_OTHER_ERROR", "Compiled graph has zero leaf input nodes.", 0, 0, None, None

    try:
        sig = inspect.signature(orig_fn)
    except (TypeError, ValueError) as exc:
        return False, "ORIG_IMPORT_ERROR", f"Cannot inspect signature: {exc}", 0, 0, None, None

    for pname, param in sig.parameters.items():
        if (
            param.kind == inspect.Parameter.KEYWORD_ONLY
            and param.default is inspect.Parameter.empty
            and pname not in graph.nodes
        ):
            return (
                False,
                "COMPILE_NON_NUMERIC_PARAM_DEFAULT",
                f"Required keyword-only parameter '{pname}' missing from extracted leaves.",
                0,
                0,
                None,
                None,
            )

    dag, _syms, _mechs, compiled_fns = oracle._compile_graph_mechanisms(graph)
    intervals = _build_sampling_intervals(graph, leaf_ids)
    dim = len(leaf_ids)

    sampler = qmc.Sobol(d=dim, scramble=False)
    m_pow = int(math.ceil(math.log2(max(8, n_samples))))
    unit_pts = sampler.random_base2(m=m_pow)

    nom_vec = np.array(
        [float(graph.nodes[nid].current_value or 1.0) for nid in leaf_ids],
        dtype=float,
    )
    candidate_vectors: List[np.ndarray] = [nom_vec]
    for row in unit_pts:
        vec = np.array(
            [
                intervals[nid][0] + float(row[j]) * (intervals[nid][1] - intervals[nid][0])
                for j, nid in enumerate(leaf_ids)
            ],
            dtype=float,
        )
        candidate_vectors.append(vec)

    unit_local = qmc.Sobol(d=dim, scramble=False).random_base2(m=5)
    for row in unit_local:
        vec_loc = np.array(
            [
                (nom_vec[j] * (0.9 + 0.2 * float(row[j]))) if abs(nom_vec[j]) > 1e-6 else (0.05 + 0.9 * float(row[j]))
                for j in range(dim)
            ],
            dtype=float,
        )
        candidate_vectors.append(vec_loc)

    # Determine epistemic seal deterministically from compilation tier
    comp_tier = str((graph.metadata or {}).get("compilation_tier") or "")
    inferred_seal = "PROVEN" if comp_tier == "L0_L1_SYMBOLIC" else "SAMPLED_VERIFIED"

    valid_points = 0
    attempted = 0
    non_scalar_hits = 0
    max_rel_err = 0.0
    worst_detail: Optional[str] = None
    verified_seal: Optional[str] = None
    t_budget_start = time.perf_counter()

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        for vec in candidate_vectors:
            if valid_points >= n_samples:
                break
            if (time.perf_counter() - t_budget_start) > 1.8 and valid_points >= MIN_VALID_SOBOL_POINTS:
                break
            if (time.perf_counter() - t_budget_start) > 2.5:
                break

            attempted += 1
            py_kwargs: Dict[str, Any] = {}
            ir_interventions: Dict[str, float] = {}

            for j, nid in enumerate(leaf_ids):
                dt = graph.nodes[nid].data_type or "continuous"
                raw_v = float(vec[j])
                if dt == "boolean":
                    b_val = bool(raw_v >= 0.5)
                    py_kwargs[nid] = b_val
                    ir_interventions[nid] = 1.0 if b_val else 0.0
                elif dt == "discrete":
                    i_val = int(round(raw_v))
                    py_kwargs[nid] = i_val
                    ir_interventions[nid] = float(i_val)
                else:
                    py_kwargs[nid] = raw_v
                    ir_interventions[nid] = raw_v

            try:
                pos_only = [
                    p.name for p in sig.parameters.values() if p.kind == inspect.Parameter.POSITIONAL_ONLY
                ]
                if pos_only:
                    pos_vals = [py_kwargs[p] for p in pos_only if p in py_kwargs]
                    rem_kw = {k: v for k, v in py_kwargs.items() if k not in pos_only and k in sig.parameters}
                    orig_raw = orig_fn(*pos_vals, **rem_kw)
                else:
                    filtered_kw = {k: v for k, v in py_kwargs.items() if k in sig.parameters}
                    orig_raw = orig_fn(**filtered_kw)
            except (ValueError, ZeroDivisionError, OverflowError, ArithmeticError, AssertionError):
                continue
            except TypeError as exc:
                return False, "COMPILE_NON_NUMERIC_PARAM_DEFAULT", f"Original TypeError: {exc}", 0, attempted, None, None
            except Exception as exc:
                if valid_points == 0 and attempted >= 8:
                    return (
                        False,
                        "COMPILE_EXTERNAL_CALL_UNSUPPORTED",
                        f"Original runtime error ({type(exc).__name__}): {exc}",
                        0,
                        attempted,
                        None,
                        None,
                    )
                continue

            ok_scalar, y_orig, kind_err = _extract_scalar_or_dict_target(orig_raw, target_id)
            if not ok_scalar or y_orig is None:
                if kind_err == "FIDELITY_NON_SCALAR_RETURN":
                    non_scalar_hits += 1
                    if non_scalar_hits >= 2:
                        return (
                            False,
                            "FIDELITY_NON_SCALAR_RETURN",
                            f"Original returned {type(orig_raw).__name__} instead of scalar/numeric-dict.",
                            0,
                            attempted,
                            None,
                            None,
                        )
                continue

            try:
                ir_state = oracle._evaluate_forward_with_do(
                    graph, dag, compiled_fns, interventions=ir_interventions, context=None
                )
                y_ir = float(ir_state[target_id])
                if not math.isfinite(y_ir):
                    continue
                verified_seal = inferred_seal
            except Exception as exc:
                return (
                    False,
                    "FIDELITY_NUMERICAL_DIVERGENCE",
                    f"IR evaluation failed on valid domain point: {exc}",
                    valid_points,
                    attempted,
                    None,
                    verified_seal,
                )

            rel_err = abs(y_ir - y_orig) / max(1.0, abs(y_orig))
            valid_points += 1
            if rel_err > max_rel_err:
                max_rel_err = rel_err
                worst_detail = f"y_ir={y_ir:.9g} vs y_orig={y_orig:.9g} (rel_err={rel_err:.3e}) at {ir_interventions}"

    if non_scalar_hits > 0 and valid_points == 0:
        return (
            False,
            "FIDELITY_NON_SCALAR_RETURN",
            "Original function returned non-scalar structure across tested inputs.",
            0,
            attempted,
            None,
            verified_seal,
        )

    if valid_points < MIN_VALID_SOBOL_POINTS:
        return (
            False,
            "FIDELITY_INSUFFICIENT_DOMAIN_POINTS",
            f"Only {valid_points}/{attempted} Sobol points satisfied domain guards (min={MIN_VALID_SOBOL_POINTS}).",
            valid_points,
            attempted,
            max_rel_err if valid_points > 0 else None,
            verified_seal,
        )

    if max_rel_err > FIDELITY_REL_TOL:
        return (
            False,
            "FIDELITY_NUMERICAL_DIVERGENCE",
            worst_detail or f"max_rel_err={max_rel_err:.3e} > {FIDELITY_REL_TOL:.1e}",
            valid_points,
            attempted,
            max_rel_err,
            verified_seal,
        )

    return True, None, None, valid_points, attempted, max_rel_err, verified_seal


class _PackageWorkerClient:
    """Persistent subprocess worker per package with a hard OS kill-switch per function."""

    def __init__(self, pkg_id: str, repos_root: Path) -> None:
        self.pkg_id = pkg_id
        self.repos_root = repos_root
        self._proc: Optional[subprocess.Popen[str]] = None
        self._out_queue: queue.Queue[str] = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        self._out_queue = queue.Queue()
        self._proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-pkg",
                self.pkg_id,
                "--repos-root",
                str(self.repos_root),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        assert self._proc.stdout is not None
        stdout_pipe = self._proc.stdout

        def _reader() -> None:
            for line in stdout_pipe:
                self._out_queue.put(line)

        self._reader_thread = threading.Thread(target=_reader, daemon=True)
        self._reader_thread.start()

        # Wait up to 30s for cold worker initialization READY banner
        ready_line = self._out_queue.get(timeout=30.0)
        msg = json.loads(ready_line)
        if msg.get("status") != "READY":
            raise RuntimeError(f"Worker failed to initialize for {self.pkg_id}: {msg}")

    def evaluate(self, mod_import: str, fn_name: str, timeout_sec: float = PER_FUNCTION_HARD_TIMEOUT_SEC) -> Dict[str, Any]:
        self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None
        req = json.dumps({"mod_import": mod_import, "fn_name": fn_name}) + "\n"
        try:
            self._proc.stdin.write(req)
            self._proc.stdin.flush()
            resp_line = self._out_queue.get(timeout=timeout_sec)
            return json.loads(resp_line)
        except (queue.Empty, BrokenPipeError, OSError, json.JSONDecodeError):
            self.close()
            return {
                "certified": False,
                "compilation_status": "L2_OR_SYM_TIMEOUT",
                "epistemic_seal": None,
                "failure_code": "FIDELITY_EVAL_TIMEOUT",
                "failure_detail": f"Exceeded hard OS subprocess timeout ({timeout_sec:.1f}s) during evaluation.",
                "valid_sobol_points": 0,
                "attempted_sobol_points": 0,
                "max_rel_error": None,
            }

    def close(self) -> None:
        if self._proc is not None:
            with contextlib.suppress(Exception):
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            self._proc = None


def _run_worker_loop(pkg_id: str, repos_root: Path) -> int:
    """Child process loop: initializes GenericPackageAdapter once and serves per-function Sobol requests."""
    sys.dont_write_bytecode = True
    warnings.simplefilter("ignore")
    spec = FROZEN_CORPUS_BY_ID[pkg_id]
    pkg_repo_dir = repos_root / spec.pkg_id
    import_root_dir = (pkg_repo_dir / Path(spec.import_root)).resolve()
    if str(import_root_dir) not in sys.path:
        sys.path.insert(0, str(import_root_dir))

    real_stdout = sys.stdout
    # Redirect stray prints from imported third-party modules away from JSON protocol pipe
    sys.stdout = io.StringIO()
    try:
        adapter = GenericPackageAdapter(str(pkg_repo_dir))
        oracle = ActorDBOracle(allow_auto_discovery=False)
        module_cache: Dict[str, Any] = {}
        real_stdout.write(json.dumps({"status": "READY", "pkg_id": pkg_id}) + "\n")
        real_stdout.flush()

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            mod_import = req["mod_import"]
            fn_name = req["fn_name"]

            try:
                graph = adapter._compile_submodel_graph(fn_name)
                comp_tier = str((graph.metadata or {}).get("compilation_tier") or "UNKNOWN")
            except Exception as exc:
                fn_spec = adapter.extractor.functions.get(fn_name)
                f_code = (
                    classify_compilation_failure(fn_spec.ast_node, exc)
                    if fn_spec is not None
                    else "COMPILE_OTHER_ERROR"
                )
                resp = {
                    "compilation_status": "COMPILE_FAILED",
                    "epistemic_seal": None,
                    "certified": False,
                    "failure_code": f_code,
                    "failure_detail": f"{type(exc).__name__}: {str(exc)[:220]}",
                    "valid_sobol_points": 0,
                    "attempted_sobol_points": 0,
                    "max_rel_error": None,
                }
                real_stdout.write(json.dumps(resp) + "\n")
                real_stdout.flush()
                continue

            try:
                if mod_import not in module_cache:
                    module_cache[mod_import] = importlib.import_module(mod_import)
                orig_fn = getattr(module_cache[mod_import], fn_name)
            except Exception as exc:
                resp = {
                    "compilation_status": comp_tier,
                    "epistemic_seal": None,
                    "certified": False,
                    "failure_code": "ORIG_IMPORT_ERROR",
                    "failure_detail": f"{type(exc).__name__}: {str(exc)[:220]}",
                    "valid_sobol_points": 0,
                    "attempted_sobol_points": 0,
                    "max_rel_error": None,
                }
                real_stdout.write(json.dumps(resp) + "\n")
                real_stdout.flush()
                continue

            cert, f_code, f_detail, n_valid, n_att, max_err, seal = verify_sobol_fidelity(
                oracle=oracle,
                graph=graph,
                orig_fn=orig_fn,
                n_samples=SOBOL_BASE_SAMPLES,
            )
            resp = {
                "compilation_status": comp_tier,
                "epistemic_seal": seal,
                "certified": cert,
                "failure_code": f_code,
                "failure_detail": f_detail,
                "valid_sobol_points": n_valid,
                "attempted_sobol_points": n_att,
                "max_rel_error": round(float(max_err), 12) if max_err is not None else None,
            }
            real_stdout.write(json.dumps(resp) + "\n")
            real_stdout.flush()
    finally:
        sys.stdout = real_stdout
    return 0


def probe_single_package(spec: FrozenRepoSpec, repos_root: Path = REPOS_ROOT) -> Dict[str, Any]:
    """Runs the complete E1 Zero-Config audit on a single frozen OSS package."""
    pkg_repo_dir = repos_root / spec.pkg_id
    pkg_code_dir = pkg_repo_dir / Path(spec.package_subdir)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        py_files = sorted(
            p
            for p in pkg_code_dir.rglob("*.py")
            if "__pycache__" not in p.parts
            and p.name != "__init__.py"
            and not StaticRepoASTExtractor._is_test_module(p, pkg_repo_dir)
        )

        all_public_defs: List[Tuple[Path, str, str, ast.FunctionDef]] = []
        excluded_non_quant: List[Dict[str, Any]] = []
        oop_public_methods_count = 0
        oop_public_classes_count = 0

        for py_path in py_files:
            rel_pkg = py_path.relative_to(pkg_code_dir).as_posix()
            rel_repo = py_path.relative_to(pkg_repo_dir).as_posix()
            mod_suffix = rel_pkg[:-3].replace("/", ".")
            mod_import = f"{spec.top_module}.{mod_suffix}"
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

            for stmt in tree.body:
                if isinstance(stmt, ast.FunctionDef) and not stmt.name.startswith("_"):
                    excl_reason = _classify_non_quantitative_exclusion(rel_pkg, stmt)
                    if excl_reason is not None:
                        excluded_non_quant.append(
                            {
                                "fn_name": stmt.name,
                                "rel_file": rel_repo,
                                "lineno": stmt.lineno,
                                "reason": excl_reason,
                            }
                        )
                    else:
                        all_public_defs.append((py_path, rel_repo, mod_import, stmt))
                elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
                    pub_methods = [
                        m
                        for m in stmt.body
                        if isinstance(m, ast.FunctionDef) and not m.name.startswith("_") and _has_non_none_return(m)
                    ]
                    if pub_methods:
                        oop_public_classes_count += 1
                        oop_public_methods_count += len(pub_methods)

        adapter = GenericPackageAdapter(str(pkg_repo_dir))
        discovered_roots: Set[str] = set(adapter.list_submodels())

    records: List[FunctionProbeRecord] = []
    worker = _PackageWorkerClient(spec.pkg_id, repos_root=repos_root)
    try:
        for _py_path, rel_repo, mod_import, fn_node in all_public_defs:
            t0 = time.perf_counter()
            fn_name = fn_node.name
            all_args = (
                list(getattr(fn_node.args, "posonlyargs", []))
                + list(fn_node.args.args)
                + list(fn_node.args.kwonlyargs)
            )
            arity = len([a.arg for a in all_args if a.arg not in ("self", "cls")])

            ext_spec = adapter.extractor.functions.get(fn_name)
            expected_rel_suffix = f"{pkg_repo_dir.name}/{rel_repo}"
            is_shadowed = ext_spec is None or ext_spec.rel_file != expected_rel_suffix
            is_root = (not is_shadowed) and (fn_name in discovered_roots)

            if is_shadowed:
                records.append(
                    FunctionProbeRecord(
                        pkg_id=spec.pkg_id,
                        module_import=mod_import,
                        rel_file=rel_repo,
                        fn_name=fn_name,
                        lineno=fn_node.lineno,
                        arity=arity,
                        is_discovered_root=False,
                        compilation_status="COMPILE_FAILED",
                        epistemic_seal=None,
                        certified=False,
                        failure_code="COMPILE_NAME_SHADOWED_ACROSS_MODULES",
                        failure_detail=(
                            f"Function '{fn_name}' in '{rel_repo}' shadowed in extractor.functions "
                            f"by '{ext_spec.rel_file if ext_spec else 'NONE'}'."
                        ),
                        valid_sobol_points=0,
                        attempted_sobol_points=0,
                        max_rel_error=None,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                )
                continue

            # Fast in-process compile check first; only invoke isolated worker when compilation succeeds!
            try:
                graph = adapter._compile_submodel_graph(fn_name)
                comp_tier = str((graph.metadata or {}).get("compilation_tier") or "UNKNOWN")
            except Exception as exc:
                f_code = classify_compilation_failure(fn_node, exc)
                records.append(
                    FunctionProbeRecord(
                        pkg_id=spec.pkg_id,
                        module_import=mod_import,
                        rel_file=rel_repo,
                        fn_name=fn_name,
                        lineno=fn_node.lineno,
                        arity=arity,
                        is_discovered_root=is_root,
                        compilation_status="COMPILE_FAILED",
                        epistemic_seal=None,
                        certified=False,
                        failure_code=f_code,
                        failure_detail=f"{type(exc).__name__}: {str(exc)[:220]}",
                        valid_sobol_points=0,
                        attempted_sobol_points=0,
                        max_rel_error=None,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                )
                continue

            res = worker.evaluate(mod_import=mod_import, fn_name=fn_name)
            final_comp = (
                comp_tier if res.get("compilation_status") == "L2_OR_SYM_TIMEOUT" else str(res["compilation_status"])
            )
            records.append(
                FunctionProbeRecord(
                    pkg_id=spec.pkg_id,
                    module_import=mod_import,
                    rel_file=rel_repo,
                    fn_name=fn_name,
                    lineno=fn_node.lineno,
                    arity=arity,
                    is_discovered_root=is_root,
                    compilation_status=final_comp,
                    epistemic_seal=res.get("epistemic_seal"),
                    certified=bool(res.get("certified")),
                    failure_code=res.get("failure_code"),
                    failure_detail=res.get("failure_detail"),
                    valid_sobol_points=int(res.get("valid_sobol_points", 0)),
                    attempted_sobol_points=int(res.get("attempted_sobol_points", 0)),
                    max_rel_error=res.get("max_rel_error"),
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            )
    finally:
        worker.close()

    n_quant = len(records)
    n_compiled = sum(1 for r in records if r.compilation_status != "COMPILE_FAILED")
    n_sym = sum(1 for r in records if r.compilation_status == "L0_L1_SYMBOLIC")
    n_l2 = sum(1 for r in records if r.compilation_status == "L2_SAFE_AST_SIMULATION")
    n_cert = sum(1 for r in records if r.certified)
    n_cert_sym = sum(1 for r in records if r.certified and r.compilation_status == "L0_L1_SYMBOLIC")
    n_cert_l2 = sum(1 for r in records if r.certified and r.compilation_status == "L2_SAFE_AST_SIMULATION")

    root_records = [r for r in records if r.is_discovered_root]
    n_roots = len(root_records)
    n_roots_cert = sum(1 for r in root_records if r.certified)

    fail_counts = Counter(r.failure_code for r in records if not r.certified and r.failure_code)

    return {
        "pkg_id": spec.pkg_id,
        "domain": spec.domain,
        "upstream_repo": spec.upstream_repo,
        "commit_sha": spec.commit_sha,
        "spdx_license": spec.spdx_license,
        "modules_scanned": len(py_files),
        "quantitative_public_entrypoints": n_quant,
        "excluded_non_quantitative_count": len(excluded_non_quant),
        "oop_public_classes_count": oop_public_classes_count,
        "oop_public_methods_count": oop_public_methods_count,
        "discovered_roots_count": n_roots,
        "compiled_count": n_compiled,
        "compiled_l0_l1_symbolic": n_sym,
        "compiled_l2_safe_ast": n_l2,
        "certified_count": n_cert,
        "certified_l0_l1_symbolic": n_cert_sym,
        "certified_l2_safe_ast": n_cert_l2,
        "certified_roots_count": n_roots_cert,
        "compile_rate": round(n_compiled / n_quant, 6) if n_quant > 0 else 0.0,
        "cov_verified": round(n_cert / n_quant, 6) if n_quant > 0 else 0.0,
        "cov_discovered_roots": round(n_roots_cert / n_roots, 6) if n_roots > 0 else 0.0,
        "failure_taxonomy": dict(sorted(fail_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "excluded_non_quantitative": excluded_non_quant,
        "records": [asdict(r) for r in records],
    }


def _build_baseline_comparison(summary: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    """Computes deterministic `v0 -> vX` deltas against a saved baseline report."""
    b_agg = baseline.get("aggregate", {})
    c_agg = summary["aggregate"]
    b_pkgs = {p["pkg_id"]: p for p in baseline.get("packages", [])}

    per_pkg: Dict[str, Dict[str, Any]] = {}
    for pkg in summary["packages"]:
        pid = pkg["pkg_id"]
        bp = b_pkgs.get(pid, {})
        b_cert = int(bp.get("certified_count", 0))
        c_cert = int(pkg["certified_count"])
        b_cov = float(bp.get("cov_verified", 0.0))
        c_cov = float(pkg["cov_verified"])
        per_pkg[pid] = {
            "v0_certified": b_cert,
            "current_certified": c_cert,
            "delta_certified": c_cert - b_cert,
            "v0_cov": round(b_cov, 6),
            "current_cov": round(c_cov, 6),
            "delta_cov_pp": round((c_cov - b_cov) * 100.0, 2),
        }

    b_tax = b_agg.get("failure_taxonomy", {})
    c_tax = c_agg.get("failure_taxonomy", {})
    all_codes = list(dict.fromkeys(list(b_tax.keys()) + list(c_tax.keys())))
    tax_deltas = {
        code: {
            "v0": int(b_tax.get(code, 0)),
            "current": int(c_tax.get(code, 0)),
            "delta": int(c_tax.get(code, 0)) - int(b_tax.get(code, 0)),
        }
        for code in all_codes
    }

    b_micro = float(b_agg.get("cov_micro", 0.0))
    c_micro = float(c_agg["cov_micro"])
    b_macro = float(b_agg.get("cov_macro", 0.0))
    c_macro = float(c_agg["cov_macro"])
    b_roots = float(b_agg.get("cov_discovered_roots_micro", 0.0))
    c_roots = float(c_agg["cov_discovered_roots_micro"])
    b_div = int(b_agg.get("numerical_divergence_count", 0))
    c_div = int(c_agg["numerical_divergence_count"])

    return {
        "baseline_tag": str(baseline.get("tag", "v0")),
        "baseline_engine_commit_sha": str(baseline.get("engine_commit_sha", "UNKNOWN")),
        "v0_total_certified": int(b_agg.get("total_certified", 0)),
        "current_total_certified": int(c_agg["total_certified"]),
        "delta_total_certified": int(c_agg["total_certified"]) - int(b_agg.get("total_certified", 0)),
        "v0_cov_micro": round(b_micro, 6),
        "current_cov_micro": round(c_micro, 6),
        "delta_cov_micro_pp": round((c_micro - b_micro) * 100.0, 2),
        "v0_cov_macro": round(b_macro, 6),
        "current_cov_macro": round(c_macro, 6),
        "delta_cov_macro_pp": round((c_macro - b_macro) * 100.0, 2),
        "v0_cov_discovered_roots_micro": round(b_roots, 6),
        "current_cov_discovered_roots_micro": round(c_roots, 6),
        "delta_cov_discovered_roots_pp": round((c_roots - b_roots) * 100.0, 2),
        "v0_numerical_divergence_count": b_div,
        "current_numerical_divergence_count": c_div,
        "delta_numerical_divergence_count": c_div - b_div,
        "per_package": per_pkg,
        "failure_taxonomy_delta": tax_deltas,
    }


def render_markdown_report(summary: Dict[str, Any]) -> str:
    """Renders the human-readable Markdown report `e1_coverage_<tag>.md`."""
    tag = str(summary.get("tag") or "v0")
    agg = summary["aggregate"]
    motor_label = (
        "Motor evaluado (`cge/` intacto):"
        if tag == "v0"
        else f"Motor evaluado (`{tag}` — `cge/ingest_adapters` + `cge/mcp`):"
    )
    lines: List[str] = [
        f"# Experimento `E1` (`{tag}`) — Cobertura Zero-Config Determinista en Código OSS Externo",
        "",
        f"- **{motor_label}** `{summary['engine_commit_sha'][:12]}`",
        f"- **Tolerancia Sobol exigida:** `max_rel_err <= {summary['fidelity_rel_tol']:.0e}` "
        f"(mínimo `{summary['min_valid_sobol_points']}` puntos válidos de `{summary['sobol_base_samples']}`)",
        "- **Umbral pre-registrado `H4` (`docs/07` §6):** `Cov >= 60.0%`",
        f"- **Resultado `Cov_micro` (agregado funciones):** "
        f"**`{agg['cov_micro'] * 100:.2f}%`** (`{agg['total_certified']} / {agg['total_quantitative_entrypoints']}`) "
        f"— `{'PASS' if agg['h4_micro_pass'] else 'BELOW_THRESHOLD'}`",
        f"- **Resultado `Cov_macro` (media equiponderada por paquete):** "
        f"**`{agg['cov_macro'] * 100:.2f}%`** — `{'PASS' if agg['h4_macro_pass'] else 'BELOW_THRESHOLD'}`",
        f"- **Cobertura sobre raíces auto-descubiertas (`list_submodels()`):** "
        f"**`{agg['cov_discovered_roots_micro'] * 100:.2f}%`** "
        f"(`{agg['total_certified_roots']} / {agg['total_discovered_roots']}`)",
        f"- **Divergencias numéricas silenciosas (`FIDELITY_NUMERICAL_DIVERGENCE`):** "
        f"**`{agg['numerical_divergence_count']}`**",
    ]

    comp = summary.get("baseline_comparison")
    if isinstance(comp, dict):
        b_tag = comp.get("baseline_tag", "v0")
        lines.extend(
            [
                "",
                f"## 0. Comparativa Explícita `{b_tag} -> {tag}`",
                "",
                f"| Métrica | `{b_tag}` (línea base) | `{tag}` (actual) | Delta (`{b_tag} -> {tag}`) |",
                "|---|---:|---:|---:|",
                f"| `Cov_micro` (global) | {comp['v0_cov_micro'] * 100:.2f}% ({comp['v0_total_certified']}/{agg['total_quantitative_entrypoints']}) | "
                f"**{comp['current_cov_micro'] * 100:.2f}%** ({comp['current_total_certified']}/{agg['total_quantitative_entrypoints']}) | "
                f"**{comp['delta_cov_micro_pp']:+.2f} pp** ({comp['delta_total_certified']:+d} fns) |",
                f"| `Cov_macro` (equiponderado) | {comp['v0_cov_macro'] * 100:.2f}% | "
                f"**{comp['current_cov_macro'] * 100:.2f}%** | **{comp['delta_cov_macro_pp']:+.2f} pp** |",
                f"| `Cov` raíces `list_submodels()` | {comp['v0_cov_discovered_roots_micro'] * 100:.2f}% | "
                f"**{comp['current_cov_discovered_roots_micro'] * 100:.2f}%** | **{comp['delta_cov_discovered_roots_pp']:+.2f} pp** |",
                f"| `FIDELITY_NUMERICAL_DIVERGENCE` | {comp['v0_numerical_divergence_count']} | "
                f"**{comp['current_numerical_divergence_count']}** | **{comp['delta_numerical_divergence_count']:+d}** |",
                "",
                f"| Paquete (`pkg_id`) | `{b_tag}` Certificados (`Cov`) | `{tag}` Certificados (`Cov`) | Delta `Cov` |",
                "|---|---:|---:|---:|",
            ]
        )
        for pkg in summary["packages"]:
            pid = pkg["pkg_id"]
            pp = comp.get("per_package", {}).get(pid, {})
            n_q = pkg["quantitative_public_entrypoints"]
            lines.append(
                f"| `{pid}` | {pp.get('v0_certified', 0)}/{n_q} ({pp.get('v0_cov', 0.0) * 100:.2f}%) | "
                f"**{pp.get('current_certified', 0)}/{n_q} ({pp.get('current_cov', 0.0) * 100:.2f}%)** | "
                f"**{pp.get('delta_cov_pp', 0.0):+.2f} pp** ({pp.get('delta_certified', 0):+d}) |"
            )

    lines.extend(
        [
            "",
            "## 1. Resultados por Paquete (`R-real-externo`)",
            "",
            "| Paquete (`pkg_id`) | Dominio | Módulos `.py` | Entrypoints cuantitativos | Compilados (`L0/L1` + `L2`) | Certificados Sobol (`<= 1e-6`) | `Cov` verificado | Raíces `list_submodels()` cert. | Métodos OOP públicos (fuera de top-level) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for pkg in summary["packages"]:
        comp_str = (
            f"{pkg['compiled_count']} ({pkg['compiled_l0_l1_symbolic']} sym + {pkg['compiled_l2_safe_ast']} L2)"
        )
        cert_str = (
            f"{pkg['certified_count']} ({pkg['certified_l0_l1_symbolic']} sym + {pkg['certified_l2_safe_ast']} L2)"
        )
        roots_str = (
            f"{pkg['certified_roots_count']}/{pkg['discovered_roots_count']} "
            f"({pkg['cov_discovered_roots'] * 100:.1f}%)"
        )
        lines.append(
            f"| `{pkg['pkg_id']}` | `{pkg['domain']}` | {pkg['modules_scanned']} | "
            f"{pkg['quantitative_public_entrypoints']} | {comp_str} | {cert_str} | "
            f"**{pkg['cov_verified'] * 100:.2f}%** | {roots_str} | "
            f"{pkg['oop_public_methods_count']} ({pkg['oop_public_classes_count']} clases) |"
        )

    lines.extend(
        [
            "",
            "## 2. Taxonomía Empírica de Fallos (Pareto Global sobre Entrypoints No Certificados)",
            "",
            "| Código de fallo | Conteo | % sobre fallos | % sobre corpus total |",
            "|---|---:|---:|---:|",
        ]
    )

    total_q = max(1, agg["total_quantitative_entrypoints"])
    total_fail = max(1, total_q - agg["total_certified"])
    for code, cnt in agg["failure_taxonomy"].items():
        lines.append(
            f"| `{code}` | {cnt} | {cnt / total_fail * 100:.1f}% | {cnt / total_q * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Desglose de Fallos por Paquete",
            "",
        ]
    )
    for pkg in summary["packages"]:
        lines.append(f"### `{pkg['pkg_id']}` (`{pkg['upstream_repo']}@{pkg['commit_sha'][:12]}`)")
        if not pkg["failure_taxonomy"]:
            lines.append("- `0` fallos registrados.")
        else:
            for code, cnt in pkg["failure_taxonomy"].items():
                lines.append(f"- `{code}`: **{cnt}**")
        lines.append("")

    div_records = [
        r
        for pkg in summary["packages"]
        for r in pkg["records"]
        if r["failure_code"] == "FIDELITY_NUMERICAL_DIVERGENCE"
    ]
    lines.append("## 4. Auditoría de Divergencias Semánticas (`FIDELITY_NUMERICAL_DIVERGENCE`)")
    lines.append("")
    if not div_records:
        lines.append(
            "- **Cero divergencias numéricas detectadas:** todo entrypoint escalar con muestras suficientes "
            "en su dominio válido coincidió con el código Python original dentro de `<= 1e-6`."
        )
    else:
        for dr in div_records:
            lines.append(
                f"- `{dr['pkg_id']}::{dr['module_import']}.{dr['fn_name']}` ({dr['compilation_status']}): "
                f"`max_rel_error={dr['max_rel_error']}` — {dr['failure_detail']}"
            )
    lines.append("")
    return "\n".join(lines)


def run_full_probe(repos_root: Path = REPOS_ROOT, tag: str = "v0") -> Dict[str, Any]:
    ok, errs = verify_corpus(repos_root)
    if not ok:
        raise RuntimeError(f"Corpus provenance verification failed before E1 probe: {errs}")

    t_start = time.perf_counter()
    pkg_reports: List[Dict[str, Any]] = []
    for idx, spec in enumerate(FROZEN_CORPUS_V0, start=1):
        t_p = time.perf_counter()
        print(f"[{idx}/{len(FROZEN_CORPUS_V0)}] Probing {spec.pkg_id} ({spec.upstream_repo})...", flush=True)
        pkg_rep = probe_single_package(spec, repos_root=repos_root)
        print(
            f"    -> done in {time.perf_counter() - t_p:.2f}s | "
            f"quant={pkg_rep['quantitative_public_entrypoints']} | "
            f"compiled={pkg_rep['compiled_count']} | "
            f"certified={pkg_rep['certified_count']} ({pkg_rep['cov_verified'] * 100:.2f}%)",
            flush=True,
        )
        pkg_reports.append(pkg_rep)

    tot_q = sum(p["quantitative_public_entrypoints"] for p in pkg_reports)
    tot_comp = sum(p["compiled_count"] for p in pkg_reports)
    tot_sym = sum(p["compiled_l0_l1_symbolic"] for p in pkg_reports)
    tot_l2 = sum(p["compiled_l2_safe_ast"] for p in pkg_reports)
    tot_cert = sum(p["certified_count"] for p in pkg_reports)
    tot_cert_sym = sum(p["certified_l0_l1_symbolic"] for p in pkg_reports)
    tot_cert_l2 = sum(p["certified_l2_safe_ast"] for p in pkg_reports)
    tot_roots = sum(p["discovered_roots_count"] for p in pkg_reports)
    tot_cert_roots = sum(p["certified_roots_count"] for p in pkg_reports)
    tot_excl = sum(p["excluded_non_quantitative_count"] for p in pkg_reports)
    tot_oop_methods = sum(p["oop_public_methods_count"] for p in pkg_reports)

    cov_micro = round(tot_cert / tot_q, 6) if tot_q > 0 else 0.0
    cov_macro = round(sum(p["cov_verified"] for p in pkg_reports) / len(pkg_reports), 6) if pkg_reports else 0.0
    cov_roots_micro = round(tot_cert_roots / tot_roots, 6) if tot_roots > 0 else 0.0

    global_failures: Counter[str] = Counter()
    for p in pkg_reports:
        for k, v in p["failure_taxonomy"].items():
            global_failures[k] += int(v)

    clean_tag = tag.strip() or "v0"
    return {
        "schema_version": "1.0",
        "experiment": f"E1_ZERO_CONFIG_COVERAGE_{clean_tag.upper()}",
        "tag": clean_tag,
        "engine_commit_sha": _git_head_sha(),
        "sobol_base_samples": SOBOL_BASE_SAMPLES,
        "min_valid_sobol_points": MIN_VALID_SOBOL_POINTS,
        "fidelity_rel_tol": FIDELITY_REL_TOL,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "aggregate": {
            "packages_count": len(pkg_reports),
            "total_quantitative_entrypoints": tot_q,
            "total_excluded_non_quantitative": tot_excl,
            "total_oop_public_methods": tot_oop_methods,
            "total_discovered_roots": tot_roots,
            "total_compiled": tot_comp,
            "total_compiled_l0_l1_symbolic": tot_sym,
            "total_compiled_l2_safe_ast": tot_l2,
            "total_certified": tot_cert,
            "total_certified_l0_l1_symbolic": tot_cert_sym,
            "total_certified_l2_safe_ast": tot_cert_l2,
            "total_certified_roots": tot_cert_roots,
            "compile_rate_micro": round(tot_comp / tot_q, 6) if tot_q > 0 else 0.0,
            "cov_micro": cov_micro,
            "cov_macro": cov_macro,
            "cov_discovered_roots_micro": cov_roots_micro,
            "h4_threshold": 0.60,
            "h4_micro_pass": cov_micro >= 0.60,
            "h4_macro_pass": cov_macro >= 0.60,
            "numerical_divergence_count": int(global_failures.get("FIDELITY_NUMERICAL_DIVERGENCE", 0)),
            "failure_taxonomy": dict(sorted(global_failures.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "packages": pkg_reports,
    }


def verify_saved_report(report_path: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not report_path.is_file():
        return False, [f"Report JSON not found: {report_path}"]
    data = json.loads(report_path.read_text(encoding="utf-8"))
    agg = data.get("aggregate", {})
    pkgs = data.get("packages", [])
    if len(pkgs) != len(FROZEN_CORPUS_V0):
        errors.append(f"Expected {len(FROZEN_CORPUS_V0)} packages, found {len(pkgs)}")
    for p in pkgs:
        recs = p.get("records", [])
        if len(recs) != p.get("quantitative_public_entrypoints"):
            errors.append(f"[{p.get('pkg_id')}] Record count mismatch.")
        for r in recs:
            if not r.get("certified") and r.get("failure_code") not in TAXONOMY_CODES:
                errors.append(f"[{p.get('pkg_id')}::{r.get('fn_name')}] Invalid failure_code: {r.get('failure_code')}")
    if agg.get("total_quantitative_entrypoints", 0) <= 0:
        errors.append("Total quantitative entrypoints must be > 0.")
    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Run or verify E1 Zero-Config coverage probe (docs/07 F1 / F1.5).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory for E1 JSON/MD output.")
    parser.add_argument("--tag", type=str, default="v0", help="Report version tag (e.g. 'v0' or 'v1').")
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional baseline JSON for v0->vX comparison (defaults to <output-dir>/e1_coverage_v0.json when tag != v0).",
    )
    parser.add_argument("--verify-report", type=Path, default=None, help="Verify an existing e1_coverage_<tag>.json file.")
    parser.add_argument("--worker-pkg", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--repos-root", type=Path, default=REPOS_ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_pkg is not None:
        return _run_worker_loop(args.worker_pkg, args.repos_root)

    if args.verify_report is not None:
        ok, errs = verify_saved_report(args.verify_report)
        if not ok:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print(f"[OK] Verified E1 report schema and invariants: {args.verify_report}")
        return 0

    clean_tag = (args.tag or "v0").strip()
    if not clean_tag.replace("_", "").replace("-", "").isalnum():
        print(f"[FAIL] Invalid --tag: {clean_tag!r}", file=sys.stderr)
        return 1

    summary = run_full_probe(repos_root=args.repos_root, tag=clean_tag)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_path = args.baseline_json
    if baseline_path is None and clean_tag != "v0":
        cand_v0 = out_dir / "e1_coverage_v0.json"
        if cand_v0.is_file():
            baseline_path = cand_v0
    if baseline_path is not None and baseline_path.is_file():
        baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
        summary["baseline_comparison"] = _build_baseline_comparison(summary, baseline_data)

    json_path = out_dir / f"e1_coverage_{clean_tag}.json"
    md_path = out_dir / f"e1_coverage_{clean_tag}.md"

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")

    agg = summary["aggregate"]
    print(f"=== E1 ZERO-CONFIG COVERAGE PROBE ({clean_tag}) — elapsed {summary['elapsed_seconds']:.2f}s ===")
    for p in summary["packages"]:
        print(
            f"  {p['pkg_id']:14s} | quant={p['quantitative_public_entrypoints']:4d} | "
            f"compiled={p['compiled_count']:4d} ({p['compiled_l0_l1_symbolic']:3d} sym + {p['compiled_l2_safe_ast']:3d} L2) | "
            f"certified={p['certified_count']:4d} | Cov={p['cov_verified'] * 100:6.2f}% | "
            f"roots={p['certified_roots_count']}/{p['discovered_roots_count']}"
        )
    print(
        f"TOTAL: quant={agg['total_quantitative_entrypoints']} | certified={agg['total_certified']} | "
        f"Cov_micro={agg['cov_micro'] * 100:.2f}% | Cov_macro={agg['cov_macro'] * 100:.2f}% | "
        f"divergences={agg['numerical_divergence_count']}"
    )
    print(f"Saved JSON -> {json_path}")
    print(f"Saved MD   -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
