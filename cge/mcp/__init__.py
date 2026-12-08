"""Servidor MCP Causal de ActorDB (`cge.mcp`): herramientas `cge_trace`, `cge_do`, `cge_solve`, `cge_prove`, `cge_audit_regimes`."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from .oracle import ActorDBOracle
from .prover import prove_on_graph
from .regime_auditor import audit_regimes_on_graph

SERVER_INSTRUCTIONS = (
    "ActorDB Causal Oracle (`cge_trace`, `cge_do`, `cge_solve`, `cge_prove`, `cge_audit_regimes`). "
    "`source_path` accepts `'pkg.mod:fn'`, `'pkg.mod:Class.method'`, `'path/mod.py:fn'`, or `'.:fn'`. "
    "Use `mode='spine'` in `cge_trace` on large graphs; pass `modifiable_controls` (and `control_bounds`) "
    "to `cge_solve` without `actordb.yaml`."
)

default_oracle: ActorDBOracle = ActorDBOracle()


def cge_trace(
    target_id: Optional[str] = None,
    source_id: Optional[str] = None,
    top_k_paths: int = 5,
    source_path: Optional[str] = None,
    graph_data: Optional[Dict[str, Any]] = None,
    mode: Literal["full", "spine"] = "full",
    max_depth: Optional[int] = None,
) -> Dict[str, Any]:
    return default_oracle.trace(
        target_id=target_id,
        source_id=source_id,
        top_k_paths=top_k_paths,
        source_path=source_path,
        graph_data=graph_data,
        mode=mode,
        max_depth=max_depth,
    )


def cge_do(
    interventions: Dict[str, Any],
    target_id: Optional[str] = None,
    context: Optional[Dict[str, float]] = None,
    source_path: Optional[str] = None,
    graph_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return default_oracle.do(
        interventions=interventions,
        target_id=target_id,
        context=context,
        source_path=source_path,
        graph_data=graph_data,
    )


def cge_solve(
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
    return default_oracle.solve(
        target_id=target_id,
        sense=sense,
        target_value=target_value,
        fixed_controls=fixed_controls,
        exo_overrides=exo_overrides,
        modifiable_controls=modifiable_controls,
        control_bounds=control_bounds,
        ignore_constraints=ignore_constraints,
        source_path=source_path,
        graph_data=graph_data,
    )


def cge_prove(
    invariant_expr: Optional[str] = None,
    constraint_id: Optional[str] = None,
    assume_system_constraints: bool = True,
    domain_bounds: Optional[Dict[str, List[float]]] = None,
    n_samples: int = 128,
    source_path: Optional[str] = None,
    graph_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return default_oracle.prove(
        invariant_expr=invariant_expr,
        constraint_id=constraint_id,
        assume_system_constraints=assume_system_constraints,
        domain_bounds=domain_bounds,
        n_samples=n_samples,
        source_path=source_path,
        graph_data=graph_data,
    )


def cge_audit_regimes(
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
    return default_oracle.audit_regimes(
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
        source_path=source_path,
        graph_data=graph_data,
    )


def __getattr__(name: str) -> Any:
    if name in ("create_mcp_server", "mcp"):
        from . import server as _server

        return getattr(_server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "SERVER_INSTRUCTIONS",
    "ActorDBOracle",
    "audit_regimes_on_graph",
    "cge_audit_regimes",
    "cge_do",
    "cge_prove",
    "cge_solve",
    "cge_trace",
    "create_mcp_server",
    "default_oracle",
    "mcp",
    "prove_on_graph",
]
