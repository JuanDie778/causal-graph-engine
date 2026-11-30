"""Servidor MCP Causal de ActorDB (`cge.mcp`): herramientas `cge_trace`, `cge_do`, `cge_solve`, `cge_prove`."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from .oracle import ActorDBOracle
from .prover import prove_on_graph

SERVER_INSTRUCTIONS = (
    "ActorDB Causal Mathematical Oracle (Zero-Hallucination Engine). "
    "Use `cge_trace` to inspect causal lineage, total derivatives, and dead nodes (T1); "
    "`cge_do` to execute Pearlian counterfactual interventions do(X=x) with graph surgery; "
    "`cge_solve` to compute certified optimal policies under hard constraints (or Minimal IIS if infeasible); "
    "and `cge_prove` to formally verify invariants (`PROVEN`, `SAMPLED_VERIFIED`, or `FALSIFIED` with exact "
    "counterexample). `source_path` accepts any multi-module Python package directory (with optional `actordb.yaml` "
    "declarative sidecar or `generic://<dir>[:submodel]`), specialized adapter IDs (`supplychainpy_mini`, "
    "`economic_dispatch`, `loan_tax_engine`, `quantecon_cournot_solow`, `epidemiology_seir`), `:submodel` selectors, "
    "`.py` modules, JSON IR files, or inline Python source. On zero-config packages without `actordb.yaml`, pass "
    "`modifiable_controls` (and optional `control_bounds`) to `cge_solve` to specify decision levers without "
    "hallucination."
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
    "cge_do",
    "cge_prove",
    "cge_solve",
    "cge_trace",
    "create_mcp_server",
    "default_oracle",
    "mcp",
    "prove_on_graph",
]
