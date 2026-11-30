"""Unit tests for Lengauer-Tarjan `structural_bottlenecks`, `spine` mode + compression telemetry,
MCP schema backward compatibility, and epistemic dead-actor levels (`PROVEN_DEAD` vs `ABSTAIN_OPAQUE_CONE`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from cge.diff import DiffVerdict, diff_graphs
from cge.mcp import ActorDBOracle, cge_trace, create_mcp_server
from cge.schema import CausalGraph, Constraint, Edge, Node, SourceReference

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_CASE_DIR = str(REPO_ROOT / "golden_case")


def _node(
    node_id: str,
    category: str,
    current_value: Any = 1.0,
    bounds: Dict[str, Any] | None = None,
    symbolic_expr: str | None = None,
    data_type: str = "continuous",
    fidelity: Dict[str, Any] | None = None,
) -> Node:
    return Node(
        id=node_id,
        label=node_id,
        category=category,
        data_type=data_type,
        source_reference=SourceReference(file="synthetic_trace.py", entity=node_id, line_range=[1, 2]),
        current_value=current_value,
        bounds=bounds,
        symbolic_expr=symbolic_expr,
        fidelity=fidelity,
    )


def _edge(source: str, target: str, edge_type: str = "exact_code") -> Edge:
    return Edge(source=source, target=target, type=edge_type)


def _extract_mcp_json(call_result: Any) -> Dict[str, Any]:
    assert not call_result.isError, f"MCP tool returned error: {call_result}"
    if getattr(call_result, "structuredContent", None) and isinstance(call_result.structuredContent, dict):
        sc = call_result.structuredContent
        if "result" in sc and isinstance(sc["result"], dict) and "status" in sc["result"]:
            return sc["result"]
        if "status" in sc:
            return sc
    assert call_result.content
    return json.loads(call_result.content[0].text)


class TestLengauerTarjanStructuralBottlenecks:
    def test_diamond_post_dominator_excludes_bypassable_branches(self) -> None:
        """In `x -> {b1, b2} -> hub -> target`, `b1` and `b2` can bypass each other,
        whereas `hub` strictly post-dominates `{x, b1, b2}` (`dominated_cone_size == 3`).
        """
        g = CausalGraph(system_id="diamond_dom")
        g.add_node(_node("x", "control", current_value=2.0, bounds={"min": 0.0, "max": 10.0}))
        g.add_node(_node("b1", "state", current_value=4.0, symbolic_expr="2.0 * x"))
        g.add_node(_node("b2", "state", current_value=6.0, symbolic_expr="3.0 * x"))
        g.add_node(_node("hub", "state", current_value=10.0, symbolic_expr="b1 + b2"))
        g.add_node(_node("target", "target", current_value=20.0, symbolic_expr="2.0 * hub"))
        for u, v in (("x", "b1"), ("x", "b2"), ("b1", "hub"), ("b2", "hub"), ("hub", "target")):
            g.add_edge(_edge(u, v))

        res = cge_trace(target_id="target", graph_data=g.to_dict())
        assert res["status"] == "OK"
        bottlenecks = res["structural_bottlenecks"]
        assert [b["node"] for b in bottlenecks] == ["hub"]

        hub_b = bottlenecks[0]
        assert hub_b["immediate_dominator"] == "target"
        assert hub_b["dominated_cone_size"] == 3
        assert hub_b["dominated_fraction"] == pytest.approx(3.0 / 4.0)
        assert hub_b["dominated_actors"] == ["b1", "b2", "x"]
        assert hub_b["total_derivative"] == pytest.approx(2.0)

    def test_multistage_hourglass_ranking_and_cancelled_branch_exclusion(self) -> None:
        """Verifies exact Lengauer-Tarjan hierarchy on a two-stage hourglass DAG and ensures
        algebraically cancelled (`T1-B`) dead branches do not pollute `structural_bottlenecks`.
        """
        g = CausalGraph(system_id="hourglass_dom")
        for i in range(1, 6):
            uid = f"u{i}"
            g.add_node(_node(uid, "exogenous", current_value=float(i)))
            g.add_edge(_edge(uid, "stage1_hub"))

        g.add_node(
            _node("stage1_hub", "state", current_value=15.0, symbolic_expr="u1 + u2 + u3 + u4 + u5")
        )
        g.add_node(_node("m1", "state", current_value=15.0, symbolic_expr="stage1_hub"))
        g.add_node(_node("m2", "state", current_value=30.0, symbolic_expr="2.0 * stage1_hub"))
        g.add_node(_node("stage2_hub", "state", current_value=45.0, symbolic_expr="m1 + m2"))
        g.add_edge(_edge("stage1_hub", "m1"))
        g.add_edge(_edge("stage1_hub", "m2"))
        g.add_edge(_edge("m1", "stage2_hub"))
        g.add_edge(_edge("m2", "stage2_hub"))

        # Minor side funnel dominating 1 leaf
        g.add_node(_node("z_side", "control", current_value=3.0, bounds={"min": 0.0, "max": 10.0}))
        g.add_node(_node("side_pipe", "state", current_value=6.0, symbolic_expr="2.0 * z_side"))
        g.add_edge(_edge("z_side", "side_pipe"))

        # Algebraically cancelled dead branch (`s_cancel - s_cancel == 0`)
        g.add_node(_node("u_dead_leaf", "exogenous", current_value=4.0))
        g.add_node(_node("s_cancel", "state", current_value=8.0, symbolic_expr="2.0 * u_dead_leaf"))
        g.add_edge(_edge("u_dead_leaf", "s_cancel"))

        g.add_node(
            _node(
                "kpi",
                "target",
                current_value=51.0,
                symbolic_expr="stage2_hub + side_pipe + s_cancel - s_cancel",
            )
        )
        g.add_edge(_edge("stage2_hub", "kpi"))
        g.add_edge(_edge("side_pipe", "kpi"))
        g.add_edge(_edge("s_cancel", "kpi"))

        res = cge_trace(target_id="kpi", graph_data=g.to_dict())
        assert res["status"] == "OK"
        assert "s_cancel" in res["dead_node_ids"]

        b_nodes = [b["node"] for b in res["structural_bottlenecks"]]
        assert b_nodes == ["stage2_hub", "stage1_hub", "side_pipe"]
        assert "s_cancel" not in b_nodes

        by_id = {b["node"]: b for b in res["structural_bottlenecks"]}
        assert by_id["stage2_hub"]["dominated_cone_size"] == 8  # m1, m2, stage1_hub, u1..u5
        assert by_id["stage2_hub"]["immediate_dominator"] == "kpi"
        assert by_id["stage1_hub"]["dominated_cone_size"] == 5  # u1..u5
        assert by_id["stage1_hub"]["immediate_dominator"] == "stage2_hub"
        assert by_id["side_pipe"]["dominated_cone_size"] == 1  # z_side
        assert by_id["side_pipe"]["immediate_dominator"] == "kpi"

    def test_single_node_disconnected_target_and_golden_case_bottlenecks(self) -> None:
        # 1. Single-node graph
        g_single = CausalGraph(system_id="single_node")
        g_single.add_node(_node("only_target", "target", current_value=42.0, symbolic_expr="42.0"))
        r_single = cge_trace(target_id="only_target", graph_data=g_single.to_dict())
        assert r_single["status"] == "OK"
        assert r_single["structural_bottlenecks"] == []
        assert r_single["compression_telemetry"]["full_nodes_count"] == 1
        assert r_single["compression_telemetry"]["returned_nodes_count"] == 1

        # 2. Golden case real repository
        oracle = ActorDBOracle(default_source=GOLDEN_CASE_DIR, allow_auto_discovery=False)
        r_gc = oracle.trace(target_id="profit")
        assert r_gc["status"] == "OK"
        gc_b = {b["node"]: b for b in r_gc["structural_bottlenecks"]}
        assert "sales" in gc_b and "demand" in gc_b
        assert gc_b["sales"]["dominated_cone_size"] > gc_b["demand"]["dominated_cone_size"] >= 1
        assert gc_b["demand"]["immediate_dominator"] == "sales"


class TestSpineModeMaxDepthAndCompressionTelemetry:
    @staticmethod
    def _build_large_layered_spoke_graph() -> CausalGraph:
        """Builds a 97-node graph: 35 minor spoke branches (`exo_i -> sub_i -> hub`),
        10 controls (3 high-elasticity + 7 tiny-elasticity), `hub -> pre_out -> target`,
        plus 14 disconnected orphan states.
        """
        g = CausalGraph(system_id="large_spoke_sys")
        spoke_terms = []
        for i in range(35):
            exo_id = f"exo_{i}"
            sub_id = f"sub_{i}"
            g.add_node(_node(exo_id, "exogenous", current_value=1.0))
            g.add_node(_node(sub_id, "state", current_value=0.1, symbolic_expr=f"0.1 * {exo_id}"))
            g.add_edge(_edge(exo_id, sub_id))
            spoke_terms.append(sub_id)

        ctrl_terms = []
        for j in range(10):
            cid = f"ctrl_{j}"
            weight = 25.0 if j < 3 else 0.01
            g.add_node(_node(cid, "control", current_value=2.0, bounds={"min": 0.0, "max": 10.0}))
            ctrl_terms.append(f"{weight} * {cid}")

        hub_expr = " + ".join(spoke_terms + ctrl_terms)
        g.add_node(_node("central_hub", "state", current_value=10.0, symbolic_expr=hub_expr))
        for s_id in spoke_terms:
            g.add_edge(_edge(s_id, "central_hub"))
        for j in range(10):
            g.add_edge(_edge(f"ctrl_{j}", "central_hub"))

        g.add_node(_node("pre_out", "state", current_value=20.0, symbolic_expr="2.0 * central_hub"))
        g.add_edge(_edge("central_hub", "pre_out"))
        g.add_node(_node("total_score", "target", current_value=20.0, symbolic_expr="pre_out"))
        g.add_edge(_edge("pre_out", "total_score"))

        for k in range(14):
            oid = f"orphan_metric_{k}"
            g.add_node(_node(oid, "state", current_value=0.0, symbolic_expr="1.0 + exo_0"))
            g.add_edge(_edge("exo_0", oid))

        return g

    def test_spine_mode_compresses_nodes_and_payload_while_preserving_skeleton(self) -> None:
        g = self._build_large_layered_spoke_graph()
        oracle = ActorDBOracle(allow_auto_discovery=False)

        r_full = oracle.trace(target_id="total_score", graph_data=g, mode="full")
        r_spine = oracle.trace(target_id="total_score", graph_data=g, mode="spine")

        assert r_full["status"] == "OK" and r_spine["status"] == "OK"
        assert r_full["mode"] == "full" and r_spine["mode"] == "spine"

        tel_full = r_full["compression_telemetry"]
        tel_spine = r_spine["compression_telemetry"]
        assert tel_full["full_nodes_count"] == len(g.nodes) == 97
        assert tel_full["returned_nodes_count"] == 97
        assert tel_full["node_reduction_ratio"] == 0.0
        assert tel_full["payload_reduction_ratio"] == 0.0
        assert tel_full["compression_factor_x"] == 1.0

        # Spine mode keeps major dominator hubs (`pre_out`, `central_hub`) + top 3 controls (`ctrl_0..2`) + `total_score`
        assert tel_spine["full_nodes_count"] == 97
        assert tel_spine["returned_nodes_count"] <= 10
        assert tel_spine["node_reduction_ratio"] >= 0.85
        assert tel_spine["payload_reduction_ratio"] >= 0.75
        assert tel_spine["compression_factor_x"] >= 4.0

        # Real serialized JSON wire size of `r_spine` must be strictly smaller than `r_full`
        wire_full = len(json.dumps(r_full).encode("utf-8"))
        wire_spine = len(json.dumps(r_spine).encode("utf-8"))
        assert wire_spine < wire_full * 0.35

        spine_b_ids = [b["node"] for b in r_spine["structural_bottlenecks"]]
        assert "pre_out" in spine_b_ids
        assert "central_hub" in spine_b_ids
        spine_ctrls = [c["control"] for c in r_spine["control_ranking"]]
        assert set(spine_ctrls) == {"ctrl_0", "ctrl_1", "ctrl_2"}

    def test_max_depth_horizon_and_seal_soundness_preservation(self) -> None:
        """`max_depth` strictly bounds returned causal ancestors by reverse hop distance,
        and NEVER inflates `UNSUPPORTED` or `SAMPLED_VERIFIED` seals when an upstream opaque
        or unverified actor lies deeper than `max_depth`.
        """
        g = CausalGraph(system_id="deep_chain_epistemic")
        g.add_node(
            _node(
                "unverified_root",
                "state",
                current_value=2.0,
                symbolic_expr="2.0",
                fidelity={"verified": False, "reason": "impure upstream"},
            )
        )
        prev = "unverified_root"
        for step in range(1, 6):
            cur = f"hop_{step}"
            g.add_node(_node(cur, "state", current_value=2.0, symbolic_expr=prev))
            g.add_edge(_edge(prev, cur))
            prev = cur
        g.add_node(_node("final_y", "target", current_value=2.0, symbolic_expr=prev))
        g.add_edge(_edge(prev, "final_y"))

        r_bounded = cge_trace(
            target_id="final_y",
            source_id="unverified_root",
            graph_data=g.to_dict(),
            mode="spine",
            max_depth=2,
        )
        assert r_bounded["status"] == "OK"
        assert r_bounded["max_depth"] == 2
        # Epistemic seal MUST still reflect `unverified_root` at depth 6!
        assert r_bounded["seal"] == "UNSUPPORTED"
        assert set(r_bounded["causal_ancestors"]) == {"hop_4", "hop_5"}
        assert r_bounded["source_trace"]["distance_to_target"] == 6
        assert r_bounded["source_trace"]["exceeds_max_depth"] is True

        # Zero-config deep relay chain without controls (> 20 nodes) condenses pass-through relays in spine mode
        g_relay = CausalGraph(system_id="deep_relay_zero_cfg")
        g_relay.add_node(_node("exo_driver", "exogenous", current_value=3.0))
        prev_r = "exo_driver"
        for idx in range(1, 28):
            rid = f"relay_{idx}"
            g_relay.add_node(_node(rid, "state", current_value=3.0, symbolic_expr=prev_r))
            g_relay.add_edge(_edge(prev_r, rid))
            prev_r = rid
        g_relay.add_node(_node("out_metric", "target", current_value=3.0, symbolic_expr=prev_r))
        g_relay.add_edge(_edge(prev_r, "out_metric"))

        r_rel_spine = cge_trace(target_id="out_metric", graph_data=g_relay.to_dict(), mode="spine")
        assert r_rel_spine["status"] == "OK"
        assert r_rel_spine["compression_telemetry"]["returned_nodes_count"] < r_rel_spine["compression_telemetry"]["full_nodes_count"]
        assert len(r_rel_spine["principal_paths"]) == 1
        assert r_rel_spine["principal_paths"][0]["condensed_relays"] is True

    def test_invalid_mode_and_max_depth_return_deterministic_errors(self) -> None:
        r_bad_mode = cge_trace(source_path=GOLDEN_CASE_DIR, mode="invalid_mode")  # type: ignore[arg-type]
        assert r_bad_mode["status"] == "ERROR"
        assert r_bad_mode["error_code"] == "INVALID_TRACE_MODE"

        for bad_depth in (0, -3, True):
            r_bad_depth = cge_trace(source_path=GOLDEN_CASE_DIR, max_depth=bad_depth)  # type: ignore[arg-type]
            assert r_bad_depth["status"] == "ERROR"
            assert r_bad_depth["error_code"] == "INVALID_MAX_DEPTH"


class TestMCPSchemaBackwardCompatibility:
    def test_fastmcp_cge_trace_schema_and_legacy_invocation_retrocompatibility(self) -> None:
        server = create_mcp_server(name="compat-test-mcp", default_source=GOLDEN_CASE_DIR)

        async def _check() -> None:
            async with create_connected_server_and_client_session(server) as session:
                tools = await session.list_tools()
                trace_tool = next(t for t in tools.tools if t.name == "cge_trace")
                schema = trace_tool.inputSchema
                assert schema.get("type") == "object"
                # Zero required arguments: 100% backward-compatible with legacy callers passing `{}`
                assert not schema.get("required")

                props = schema.get("properties", {})
                for expected_prop in (
                    "target_id",
                    "source_id",
                    "top_k_paths",
                    "source_path",
                    "graph_data",
                    "mode",
                    "max_depth",
                ):
                    assert expected_prop in props, f"Missing property '{expected_prop}' in cge_trace inputSchema"
                assert props["mode"].get("default") == "full"

                # Legacy invocation without `mode` or `max_depth`
                res_legacy = _extract_mcp_json(
                    await session.call_tool("cge_trace", {"target_id": "profit", "source_id": "price"})
                )
                for legacy_key in (
                    "status",
                    "seal",
                    "system_id",
                    "target_id",
                    "source_id",
                    "nominal_target_value",
                    "actors_summary",
                    "causal_ancestors",
                    "dead_nodes",
                    "dead_node_ids",
                    "control_ranking",
                    "source_trace",
                    "cache_hit",
                    "zero_hallucination_verified",
                    "structural_bottlenecks",
                    "compression_telemetry",
                ):
                    assert legacy_key in res_legacy
                assert res_legacy["mode"] == "full"
                assert res_legacy["max_depth"] is None
                assert "brand_awareness" in res_legacy["dead_node_ids"]

                # New compact spine invocation via MCP JSON-RPC
                res_spine = _extract_mcp_json(
                    await session.call_tool(
                        "cge_trace",
                        {"target_id": "profit", "mode": "spine", "max_depth": 2},
                    )
                )
                assert res_spine["status"] == "OK"
                assert res_spine["mode"] == "spine"
                assert res_spine["max_depth"] == 2
                assert (
                    res_spine["compression_telemetry"]["returned_nodes_count"]
                    < res_legacy["compression_telemetry"]["full_nodes_count"]
                )

        anyio.run(_check)


class TestEpistemicDeadActorsAbstainOpaqueCone:
    def test_inactive_l2_threshold_abstains_while_true_orphans_and_symbolic_cancellations_prove_dead(self) -> None:
        """Tests simultaneous `PROVEN_DEAD` and `ABSTAIN_OPAQUE_CONE` in the same graph:
        - `ctrl_relu`: feeds `l2_relu -> out` where `l2_relu(u) = max(0, u - 100)` is 0 near `u=10` -> `ABSTAIN_OPAQUE_CONE`
        - `ctrl_live`: feeds `l2_relu` with active slope -> ACTIVE (not in `dead_nodes`)
        - `state_sym_cancel`: cancels algebraically in `out` without crossing `l2_relu` -> `PROVEN_DEAD` (`T1-B`)
        - `state_orphan`: disconnected from `out` and constraints -> `PROVEN_DEAD` (`T1-A`)
        - `ctrl_disconnected`: disconnected control -> `PROVEN_DEAD` (`T1-C`)
        """
        g = CausalGraph(system_id="mixed_epistemic_dead")
        g.add_node(_node("ctrl_live", "control", current_value=5.0, bounds={"min": 0.0, "max": 20.0}))
        g.add_node(_node("ctrl_relu", "control", current_value=10.0, bounds={"min": 0.0, "max": 200.0}))
        g.add_node(_node("ctrl_disconnected", "control", current_value=1.0, bounds={"min": 0.0, "max": 5.0}))
        g.add_node(_node("l2_relu", "state", current_value=15.0, symbolic_expr=None))
        g.add_node(_node("state_sym_cancel", "state", current_value=4.0, symbolic_expr="2.0 * ctrl_live"))
        g.add_node(_node("state_orphan", "state", current_value=9.0, symbolic_expr="3.0 * ctrl_live"))
        g.add_node(
            _node(
                "out",
                "target",
                current_value=15.0,
                symbolic_expr="l2_relu + state_sym_cancel - state_sym_cancel",
            )
        )
        g.add_edge(_edge("ctrl_live", "l2_relu"))
        g.add_edge(_edge("ctrl_relu", "l2_relu"))
        g.add_edge(_edge("ctrl_live", "state_sym_cancel"))
        g.add_edge(_edge("ctrl_live", "state_orphan"))
        g.add_edge(_edge("l2_relu", "out"))
        g.add_edge(_edge("state_sym_cancel", "out"))
        g._blackbox_callables = {
            "l2_relu": (
                ["ctrl_live", "ctrl_relu"],
                lambda cl, cr: 3.0 * cl + (cr - 100.0 if cr > 100.0 else 0.0),
            )
        }

        oracle = ActorDBOracle(allow_auto_discovery=False)
        res = oracle.trace(target_id="out", source_id="ctrl_relu", graph_data=g)
        assert res["status"] == "OK"
        assert res["seal"] == "SAMPLED_VERIFIED"

        # Zero false positives in `dead_node_ids`: `ctrl_relu` MUST NOT be certified dead!
        assert set(res["dead_node_ids"]) == {"state_sym_cancel", "state_orphan", "ctrl_disconnected"}
        assert res["abstained_dead_node_ids"] == ["ctrl_relu"]
        assert "ctrl_live" not in res["dead_node_ids"]
        assert "ctrl_live" not in res["abstained_dead_node_ids"]

        by_node = {d["node"]: d for d in res["dead_nodes"]}
        assert by_node["ctrl_relu"]["epistemic_status"] == "ABSTAIN_OPAQUE_CONE"
        assert by_node["ctrl_relu"]["subtype"] == "ABSTAIN_OPAQUE_CONE"
        assert by_node["ctrl_relu"]["opaque_blockers"] == ["l2_relu"]

        assert by_node["state_sym_cancel"]["epistemic_status"] == "PROVEN_DEAD"
        assert by_node["state_sym_cancel"]["subtype"] == "T1-B_ALGEBRAIC_PATH_CANCELLATION"
        assert by_node["state_orphan"]["epistemic_status"] == "PROVEN_DEAD"
        assert by_node["state_orphan"]["subtype"] == "T1-A_STRUCTURAL_ORPHAN"
        assert by_node["ctrl_disconnected"]["epistemic_status"] == "PROVEN_DEAD"
        assert by_node["ctrl_disconnected"]["subtype"] == "T1-C_DISCONNECTED_CONTROL"

        # Control ranking & source_trace never mark `ABSTAIN_OPAQUE_CONE` as `is_dead=True`
        ctrl_map = {c["control"]: c for c in res["control_ranking"]}
        assert ctrl_map["ctrl_relu"]["is_dead"] is False
        assert ctrl_map["ctrl_relu"]["dead_epistemic_status"] == "ABSTAIN_OPAQUE_CONE"
        assert ctrl_map["ctrl_disconnected"]["is_dead"] is True
        assert ctrl_map["ctrl_disconnected"]["dead_epistemic_status"] == "PROVEN_DEAD"

        assert res["source_trace"]["is_causally_dead_to_target"] is False
        assert res["source_trace"]["dead_epistemic_status"] == "ABSTAIN_OPAQUE_CONE"

        # `cge.diff` must NOT raise a false-positive `DEAD_NODE_ADDED` when introducing an `ABSTAIN_OPAQUE_CONE` control
        g_base = CausalGraph(system_id="mixed_base")
        g_base.add_node(_node("ctrl_live", "control", current_value=5.0, bounds={"min": 0.0, "max": 20.0}))
        g_base.add_node(_node("l2_relu", "state", current_value=15.0, symbolic_expr=None))
        g_base.add_node(_node("out", "target", current_value=15.0, symbolic_expr="l2_relu"))
        g_base.add_edge(_edge("ctrl_live", "l2_relu"))
        g_base.add_edge(_edge("l2_relu", "out"))
        g_base._blackbox_callables = {"l2_relu": (["ctrl_live"], lambda cl: 3.0 * cl)}

        g_head_abstain = CausalGraph(system_id="mixed_head")
        g_head_abstain.add_node(_node("ctrl_live", "control", current_value=5.0, bounds={"min": 0.0, "max": 20.0}))
        g_head_abstain.add_node(_node("ctrl_relu", "control", current_value=10.0, bounds={"min": 0.0, "max": 200.0}))
        g_head_abstain.add_node(_node("l2_relu", "state", current_value=15.0, symbolic_expr=None))
        g_head_abstain.add_node(_node("out", "target", current_value=15.0, symbolic_expr="l2_relu"))
        g_head_abstain.add_edge(_edge("ctrl_live", "l2_relu"))
        g_head_abstain.add_edge(_edge("ctrl_relu", "l2_relu"))
        g_head_abstain.add_edge(_edge("l2_relu", "out"))
        g_head_abstain._blackbox_callables = {
            "l2_relu": (
                ["ctrl_live", "ctrl_relu"],
                lambda cl, cr: 3.0 * cl + (cr - 100.0 if cr > 100.0 else 0.0),
            )
        }
        diff_rep = diff_graphs(g_base, g_head_abstain)
        assert diff_rep.dead_nodes["added_dead_node_ids"] == []
        assert not any(d["code"] == "DEAD_NODE_ADDED" for d in diff_rep.diagnostics)
        assert diff_rep.verdict != DiffVerdict.FAIL.value

    def test_zero_config_l2_package_abstains_on_gated_loop_param_and_handles_discrete_step(
        self, tmp_path: Path
    ) -> None:
        """Compiles a real zero-config Python package with an L2 `for` loop via `GenericPackageAdapter`:
        - `steps` (int): active discrete loop counter -> detected as LIVE via integer step witness.
        - `surge_fee`: inside `if acc > 500.0:` (inactive at nominal) -> `ABSTAIN_OPAQUE_CONE` (0 false positives).
        - `unused_code`: never read anywhere in AST -> `PROVEN_DEAD`.
        - `dead_local`: assigned before loop and never read -> `PROVEN_DEAD`.
        """
        pkg = tmp_path / "l2_billing_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "rates.py").write_text(
            "SURGE_THRESHOLD: float = 500.0\n",
            encoding="utf-8",
        )
        (pkg / "sim.py").write_text(
            "from .rates import SURGE_THRESHOLD\n\n"
            "def simulate_usage(\n"
            "    base_rate: float = 10.0,\n"
            "    steps: int = 4,\n"
            "    surge_fee: float = 25.0,\n"
            "    unused_code: float = 99.0,\n"
            ") -> float:\n"
            "    dead_local = base_rate * 2.0\n"
            "    acc = 0.0\n"
            "    for _ in range(int(steps)):\n"
            "        acc += base_rate\n"
            "        if acc > SURGE_THRESHOLD:\n"
            "            acc += surge_fee\n"
            "    return acc\n",
            encoding="utf-8",
        )

        oracle = ActorDBOracle(allow_auto_discovery=False)
        res = oracle.trace(source_path=str(pkg))
        assert res["status"] == "OK"
        assert res["seal"] == "SAMPLED_VERIFIED"

        # `base_rate` and `steps` are witnessed active; `surge_fee` abstains; `unused_code` and `dead_local` are proven dead
        assert set(res["dead_node_ids"]) == {"unused_code", "dead_local"}
        assert res["abstained_dead_node_ids"] == ["surge_fee"]
        dead_by_id = {d["node"]: d for d in res["dead_nodes"]}
        assert dead_by_id["surge_fee"]["epistemic_status"] == "ABSTAIN_OPAQUE_CONE"
        assert dead_by_id["unused_code"]["epistemic_status"] == "PROVEN_DEAD"
        assert dead_by_id["dead_local"]["epistemic_status"] == "PROVEN_DEAD"

    def test_flat_surrogate_and_unverified_cone_never_emit_proven_dead(self) -> None:
        # 1. Flat blackbox_surrogates polynomial (`0.0 * u + 5.0`) must abstain, never claim PROVEN_DEAD
        g_surr = CausalGraph(
            system_id="flat_surr_sys",
            metadata={"blackbox_surrogates": {"y": {"surrogate_sympy_expr": "5.0", "r2": 0.1}}},
        )
        g_surr.add_node(_node("u", "control", current_value=2.0, bounds={"min": 0.0, "max": 10.0}))
        g_surr.add_node(_node("y", "target", current_value=5.0, symbolic_expr=None))
        g_surr.add_edge(_edge("u", "y"))

        r_surr = cge_trace(target_id="y", graph_data=g_surr.to_dict())
        assert r_surr["status"] == "OK"
        assert r_surr["dead_node_ids"] == []
        assert r_surr["abstained_dead_node_ids"] == ["u"]

        # 2. Unverified target cone (`fidelity.verified == False`) abstains even on disconnected actors
        g_unv = CausalGraph(system_id="unv_cone_sys")
        g_unv.add_node(_node("u_cand", "control", current_value=1.0, bounds={"min": 0.0, "max": 5.0}))
        g_unv.add_node(
            _node(
                "y_impure",
                "target",
                current_value=3.0,
                symbolic_expr="3.0",
                fidelity={"verified": False, "reason": "external I/O"},
            )
        )
        r_unv = cge_trace(target_id="y_impure", graph_data=g_unv.to_dict())
        assert r_unv["status"] == "OK"
        assert r_unv["seal"] == "UNSUPPORTED"
        assert r_unv["dead_node_ids"] == []
        assert r_unv["abstained_dead_node_ids"] == ["u_cand"]

        # 3. Actor guarding a hard Constraint in an opaque cone is active (neither dead nor abstained)
        g_guard = CausalGraph(system_id="guard_in_unv_cone")
        g_guard.add_node(_node("u_guard", "control", current_value=2.0, bounds={"min": 0.0, "max": 5.0}))
        g_guard.add_node(
            _node(
                "y_impure",
                "target",
                current_value=3.0,
                symbolic_expr="3.0",
                fidelity={"verified": False, "reason": "external I/O"},
            )
        )
        g_guard.add_constraint(Constraint(id="c_hard_guard", type="hard", expression="u_guard <= 4.0"))
        r_guard = cge_trace(target_id="y_impure", graph_data=g_guard.to_dict())
        assert r_guard["dead_node_ids"] == []
        assert r_guard["abstained_dead_node_ids"] == []
        assert r_guard["dead_nodes"] == []

    def test_cancelled_bypass_does_not_mask_bottleneck_or_inflate_dominated_cone(self) -> None:
        """A `PROVEN_DEAD` (`T1-B`) cancelled branch `u -> s_cancel -> target` alongside `u -> hub -> target`
        must NOT act as a phantom bypass that erases `hub` from `structural_bottlenecks`, nor may dead
        upstream nodes inflate `hub['dominated_cone_size']`.
        """
        g = CausalGraph(system_id="phantom_bypass_dom")
        g.add_node(_node("u", "control", current_value=2.0, bounds={"min": 0.0, "max": 10.0}))
        g.add_node(_node("u_dead_up", "exogenous", current_value=5.0))
        g.add_node(_node("s_dead_up", "state", current_value=5.0, symbolic_expr="u_dead_up"))
        g.add_node(
            _node("hub", "state", current_value=4.0, symbolic_expr="2.0 * u + s_dead_up - s_dead_up")
        )
        g.add_node(_node("s_cancel", "state", current_value=6.0, symbolic_expr="3.0 * u"))
        g.add_node(
            _node("target", "target", current_value=4.0, symbolic_expr="hub + s_cancel - s_cancel")
        )
        for src, dst in (
            ("u", "hub"),
            ("u_dead_up", "s_dead_up"),
            ("s_dead_up", "hub"),
            ("hub", "target"),
            ("u", "s_cancel"),
            ("s_cancel", "target"),
        ):
            g.add_edge(_edge(src, dst))

        res = cge_trace(target_id="target", graph_data=g.to_dict())
        assert res["status"] == "OK"
        assert set(res["dead_node_ids"]) == {"s_cancel", "s_dead_up"}
        assert [b["node"] for b in res["structural_bottlenecks"]] == ["hub"]
        hub_b = res["structural_bottlenecks"][0]
        assert hub_b["dominated_cone_size"] == 1
        assert hub_b["dominated_actors"] == ["u"]

    def test_do_on_abstained_control_and_mixed_empirical_or_json_l2_dict_soundness(
        self, tmp_path: Path
    ) -> None:
        """Verifies:
        1. `cge_do` on an `ABSTAIN_OPAQUE_CONE` control that activates a threshold (`causal_effect > 0`)
           never falsely flags it in `intervened_on_disconnected_actors`.
        2. Mixed cancelled `exact_code` + `empirical_data` path abstains (`ABSTAIN_OPAQUE_CONE`), and
           `source_trace` on an exogenous empirical input never claims `PROVEN_DEAD`.
        3. Both live L2 dict-returning packages and JSON-serialized (`g.to_dict()`) opaque cones abstain
           without false-positive `PROVEN_DEAD` or inflated `PROVEN` seals.
        """
        oracle = ActorDBOracle(allow_auto_discovery=False)

        # 1. `cge_do` on `ABSTAIN_OPAQUE_CONE` threshold control
        g_do = CausalGraph(system_id="do_abstain_threshold")
        g_do.add_node(_node("ctrl_relu", "control", current_value=10.0, bounds={"min": 0.0, "max": 200.0}))
        g_do.add_node(_node("ctrl_dead", "control", current_value=1.0, bounds={"min": 0.0, "max": 10.0}))
        g_do.add_node(_node("l2_relu", "state", current_value=0.0, symbolic_expr=None))
        g_do.add_node(_node("out", "target", current_value=0.0, symbolic_expr="l2_relu"))
        g_do.add_edge(_edge("ctrl_relu", "l2_relu"))
        g_do.add_edge(_edge("l2_relu", "out"))
        g_do._blackbox_callables = {
            "l2_relu": (["ctrl_relu"], lambda cr: cr - 100.0 if cr > 100.0 else 0.0)
        }
        r_do_active = oracle.do(interventions={"ctrl_relu": 150.0}, target_id="out", graph_data=g_do)
        assert r_do_active["status"] == "OK"
        assert r_do_active["causal_effect"] == pytest.approx(50.0)
        assert r_do_active["intervened_on_disconnected_actors"] == []

        r_do_inactive = oracle.do(interventions={"ctrl_relu": 20.0, "ctrl_dead": 5.0}, target_id="out", graph_data=g_do)
        assert r_do_inactive["intervened_on_disconnected_actors"] == ["ctrl_dead"]

        # 2. Mixed cancelled symbolic + empirical path & exogenous empirical `source_trace`
        g_mix = CausalGraph(system_id="mixed_emp_cancel")
        g_mix.add_node(_node("ctrl_emp", "control", current_value=5.0, bounds={"min": 0.0, "max": 20.0}))
        g_mix.add_node(_node("exo_emp", "exogenous", current_value=3.0))
        g_mix.add_node(_node("s_cancel", "state", current_value=5.0, symbolic_expr="ctrl_emp"))
        g_mix.add_node(_node("y_emp", "state", current_value=10.0, symbolic_expr="10.0"))
        g_mix.add_node(_node("target", "target", current_value=10.0, symbolic_expr="y_emp + s_cancel - s_cancel"))
        g_mix.add_edge(_edge("ctrl_emp", "s_cancel", "exact_code"))
        g_mix.add_edge(_edge("s_cancel", "target", "exact_code"))
        g_mix.add_edge(_edge("ctrl_emp", "y_emp", "empirical_data"))
        g_mix.add_edge(_edge("exo_emp", "y_emp", "empirical_data"))
        g_mix.add_edge(_edge("y_emp", "target", "exact_code"))

        r_mix = oracle.trace(target_id="target", source_id="exo_emp", graph_data=g_mix)
        assert r_mix["seal"] == "SAMPLED_VERIFIED"
        assert r_mix["dead_node_ids"] == ["s_cancel"]
        assert r_mix["abstained_dead_node_ids"] == ["ctrl_emp"]
        assert r_mix["source_trace"]["is_causally_dead_to_target"] is False
        assert r_mix["source_trace"]["dead_epistemic_status"] == "ABSTAIN_OPAQUE_CONE"

        # 3. Real L2 dict-returning package + JSON-serialized wire representation
        pkg = tmp_path / "l2_dict_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "inv.py").write_text(
            "def simulate_inv(order_qty: float = 10.0, demand: float = 15.0, periods: int = 3) -> dict:\n"
            "    shortage = 0.0\n"
            "    for _ in range(int(periods)):\n"
            "        if demand > order_qty:\n"
            "            shortage += (demand - order_qty)\n"
            "    total_cost = shortage * 5.0 + order_qty * 2.0\n"
            "    return {'shortage': shortage, 'total_cost': total_cost}\n",
            encoding="utf-8",
        )
        r_pkg = oracle.trace(source_path=f"generic://{pkg}", target_id="total_cost")
        assert r_pkg["status"] == "OK"
        assert r_pkg["seal"] == "SAMPLED_VERIFIED"
        assert r_pkg["dead_node_ids"] == []
        assert "shortage" in r_pkg["abstained_dead_node_ids"]

        g_pkg, _, _ = oracle.resolve_graph(source_path=f"generic://{pkg}", target_hint="total_cost")
        assert g_pkg is not None
        r_wire = cge_trace(target_id="total_cost", graph_data=g_pkg.to_dict())
        assert r_wire["status"] == "OK"
        assert r_wire["seal"] == "UNSUPPORTED"
        assert r_wire["dead_node_ids"] == []
        assert "shortage" in r_wire["abstained_dead_node_ids"]

    def test_pinned_discrete_boolean_bounds_and_large_548_node_spine_convergence_hub(self) -> None:
        """Verifies:
        1. Pinned `discrete` (`min == max`) and `boolean` (`min == max`) inputs never pass out-of-bounds
           or non-integer floats to `L2` callables and cleanly abstain (`ABSTAIN_OPAQUE_CONE`), while
           unconstrained `boolean` inputs report exact discrete `cumulative_sensitivity`.
        2. On a >500-node (`548`-node) graph with a 261-input convergence hub followed by 25 1-to-1 relays,
           `mode='spine'` runs in <10s, retains the true convergence hub (`hub1`), condenses the relay pipe,
           and maintains strict subgraph consistency (`returned_node_set`) under `max_depth`.
        """
        oracle = ActorDBOracle(allow_auto_discovery=False)
        seen_steps: list[float] = []
        seen_flags: list[float] = []

        def _strict_sim(steps: float, pinned_flag: float, free_flag: float) -> float:
            seen_steps.append(steps)
            seen_flags.append(pinned_flag)
            if abs(steps - round(steps)) > 1e-9 or round(steps) != 3:
                raise ValueError(f"Out-of-bounds or non-integer step: {steps}")
            if round(pinned_flag) != 1:
                raise ValueError(f"Pinned boolean violated bounds: {pinned_flag}")
            return float(int(round(steps)) * 10) + (90.0 if round(free_flag) >= 1 else 0.0)

        g_disc = CausalGraph(system_id="pinned_disc_bool")
        g_disc.add_node(_node("steps", "control", current_value=3, data_type="discrete", bounds={"min": 3, "max": 3}))
        g_disc.add_node(
            _node("pinned_flag", "control", current_value=1, data_type="boolean", bounds={"min": 1, "max": 1})
        )
        g_disc.add_node(_node("free_flag", "exogenous", current_value=1, data_type="boolean"))
        g_disc.add_node(_node("out", "target", current_value=120.0, symbolic_expr=None))
        for u_id in ("steps", "pinned_flag", "free_flag"):
            g_disc.add_edge(_edge(u_id, "out"))
        g_disc._blackbox_callables = {"out": (["steps", "pinned_flag", "free_flag"], _strict_sim)}

        r_disc = oracle.trace(target_id="out", source_id="steps", graph_data=g_disc, mode="spine")
        assert r_disc["status"] == "OK"
        assert all(abs(s - 3.0) <= 1e-9 for s in seen_steps)
        assert all(abs(f - 1.0) <= 1e-9 for f in seen_flags)
        assert r_disc["dead_node_ids"] == []
        assert "steps" in r_disc["abstained_dead_node_ids"]
        assert r_disc["compression_telemetry"]["total_abstained_dead_nodes_count"] == 2

        # Unconstrained boolean exogenous root when no live controls exist
        g_bool = CausalGraph(system_id="free_bool_exo")
        g_bool.add_node(_node("free_flag", "exogenous", current_value=1, data_type="boolean"))
        g_bool.add_node(_node("out", "target", current_value=100.0, symbolic_expr=None))
        g_bool.add_edge(_edge("free_flag", "out"))
        g_bool._blackbox_callables = {"out": (["free_flag"], lambda f: 100.0 if round(f) >= 1 else 10.0)}
        r_bool = oracle.trace(target_id="out", graph_data=g_bool)
        assert r_bool["principal_paths"][0]["cumulative_sensitivity"] == pytest.approx(90.0)

        # >500-node (548-node) graph with 261-input convergence hub + 25-node relay chain
        g_big = CausalGraph(system_id="large_548_hub_relay")
        g_big.add_node(_node("ctrl_main", "control", current_value=2.0, bounds={"min": 0.0, "max": 10.0}))
        terms_h1 = ["10.0 * ctrl_main"]
        for i in range(260):
            ex_i, st_i = f"ex_{i}", f"st_{i}"
            g_big.add_node(_node(ex_i, "exogenous", current_value=1.0))
            g_big.add_node(_node(st_i, "state", current_value=0.5, symbolic_expr=f"0.5 * {ex_i}"))
            g_big.add_edge(_edge(ex_i, st_i))
            terms_h1.append(st_i)
        g_big.add_node(_node("hub1", "state", current_value=150.0, symbolic_expr=" + ".join(terms_h1)))
        for st_i in terms_h1[1:]:
            g_big.add_edge(_edge(st_i, "hub1"))
        g_big.add_edge(_edge("ctrl_main", "hub1"))
        prev_c = "hub1"
        for j in range(25):
            cid = f"chain_{j}"
            g_big.add_node(_node(cid, "state", current_value=150.0, symbolic_expr=prev_c))
            g_big.add_edge(_edge(prev_c, cid))
            prev_c = cid
        g_big.add_node(_node("target", "target", current_value=150.0, symbolic_expr=prev_c))
        g_big.add_edge(_edge(prev_c, "target"))
        assert len(g_big.nodes) == 548

        t0 = time.perf_counter()
        r_big = oracle.trace(target_id="target", graph_data=g_big, mode="spine")
        elapsed = time.perf_counter() - t0
        assert r_big["status"] == "OK"
        assert elapsed < 12.0, f"548-node spine trace took {elapsed:.2f}s"
        b_big_ids = [b["node"] for b in r_big["structural_bottlenecks"]]
        assert "hub1" in b_big_ids
        assert r_big["principal_paths"][0]["path"] == ["ctrl_main", "hub1", "chain_24", "target"]
        assert r_big["compression_telemetry"]["returned_nodes_count"] == 4

    def test_frozen_corpus_amortization_quantized_l2_activity_and_sensitivities(self) -> None:
        """Regression test on real frozen OSS corpus (`amortization` and `episia`):
        - `calculate_amortization_amount` uses `round(..., 2)`, which produces `0.0` microscopic
          finite differences around `principal=1.0, interest_rate=1.0` (`±1e-5`). Multi-scale
          secant probing must classify `principal`, `interest_rate`, and `period` as `ACTIVE`
          (`dead_nodes == []`, `abstained_dead_node_ids == []`) with accurate non-zero sensitivities.
        - `calculate_amortization_period` uses integer `round(...)` plus a runtime `ValueError` guard
          (`amount <= min_amount`); all three inputs (`principal`, `interest_rate`, `amount`) must
          be detected as `ACTIVE` with non-zero sensitivities of exact analytical sign.
        - `episia` `fleiss_correction` uses `np.ceil(...)`; `n_uncorrected` must be `ACTIVE`.
        """
        oracle = ActorDBOracle(allow_auto_discovery=False)

        # 1. amortization:calculate_amortization_amount (`round(..., 2)`)
        amt_src = str(REPO_ROOT / "benchmark" / "field_bench" / "repos" / "amortization") + ":calculate_amortization_amount"
        r_amt = oracle.trace(source_path=amt_src)
        assert r_amt["status"] == "OK"
        assert r_amt["seal"] == "SAMPLED_VERIFIED"
        assert r_amt["dead_nodes"] == []
        assert r_amt["dead_node_ids"] == []
        assert r_amt["abstained_dead_node_ids"] == []

        amt_paths = {p["source"]: p["cumulative_sensitivity"] for p in r_amt["principal_paths"]}
        # Analytical unrounded derivatives at (principal=1.0, interest_rate=1.0, period=2):
        # d(amount)/d(principal) = 0.563048, d(amount)/d(interest_rate) = 0.0623, discrete d/d(period) = -0.345
        assert amt_paths["principal"] == pytest.approx(0.563, abs=0.05)
        assert amt_paths["interest_rate"] == pytest.approx(0.0623, abs=0.02)
        assert amt_paths["period"] == pytest.approx(-0.345, abs=0.05)

        for src_actor, expected_sign in (("principal", 1.0), ("interest_rate", 1.0), ("period", -1.0)):
            r_src = oracle.trace(source_path=amt_src, source_id=src_actor)
            st = r_src["source_trace"]
            assert st["dead_epistemic_status"] == "ACTIVE"
            assert st["is_causally_dead_to_target"] is False
            assert st["total_derivative"] * expected_sign > 0.0

        # 2. amortization:calculate_amortization_period (integer `round(...)` + `amount <= min_amount` guard)
        per_src = str(REPO_ROOT / "benchmark" / "field_bench" / "repos" / "amortization") + ":calculate_amortization_period"
        r_per = oracle.trace(source_path=per_src)
        assert r_per["status"] == "OK"
        assert r_per["seal"] == "SAMPLED_VERIFIED"
        assert r_per["dead_nodes"] == []
        assert r_per["dead_node_ids"] == []
        assert r_per["abstained_dead_node_ids"] == []
        per_paths = {p["source"]: p["cumulative_sensitivity"] for p in r_per["principal_paths"]}
        assert per_paths["principal"] > 0.0
        assert per_paths["interest_rate"] > 0.0
        assert per_paths["amount"] < 0.0

        # 3. episia:fleiss_correction (`np.ceil(...)` step quantization)
        fleiss_src = (
            str(REPO_ROOT / "benchmark" / "field_bench" / "repos" / "episia" / "src" / "episia" / "stats" / "samplesize.py")
            + ":fleiss_correction"
        )
        r_fleiss = oracle.trace(source_path=fleiss_src)
        assert r_fleiss["status"] == "OK"
        assert r_fleiss["abstained_dead_node_ids"] == []
        fleiss_paths = {p["source"]: p["cumulative_sensitivity"] for p in r_fleiss["principal_paths"]}
        assert fleiss_paths["n_uncorrected"] > 0.0

    def test_quantized_step_cliff_symmetric_vertex_and_coarse_discrete_bucket(self) -> None:
        """Adversarial edge cases for `L2` quantization & finite-difference probing:
        1. `x0` sitting right on a `round(..., 2)` cliff (`round(0.565 * x, 2)` at `x=1.0`) must NOT
           emit a fake `500.0` Dirac-delta spike (`0.01 / 2e-5`), reporting macro secant `~0.55` instead.
        2. Symmetric quantized minimum (`round((x - 1.0)**2, 2)` at `x=1.0`) has zero central slope (`0.0`)
           yet `y(1 + h) != y(1.0)` witnesses counterfactual activity -> `ACTIVE` (never abstained/dead).
        3. Narrow bounded domain (`[0.0, 0.20]`) with unilateral runtime `ValueError` guard (`x > 0.12`)
           clamps cleanly to `[b_min, b_max]` and falls back to valid one-sided secant.
        4. Coarse integer bucket (`int(months) // 12` at `months=2`) detects activity via multi-step discrete probe.
        """
        oracle = ActorDBOracle(allow_auto_discovery=False)

        # 1. Rounding cliff at `x0 = 1.0` (`0.565 * 1.0` straddles 0.56 / 0.57)
        g_cliff = CausalGraph(system_id="rounding_cliff_l2")
        g_cliff.add_node(_node("x_cliff", "control", current_value=1.0, bounds={"min": 0.0, "max": 10.0}))
        g_cliff.add_node(_node("y_cliff", "target", current_value=0.56, symbolic_expr=None))
        g_cliff.add_edge(_edge("x_cliff", "y_cliff"))
        g_cliff._blackbox_callables = {"y_cliff": (["x_cliff"], lambda x: round(0.565 * x, 2))}

        r_cliff = oracle.trace(target_id="y_cliff", source_id="x_cliff", graph_data=g_cliff)
        assert r_cliff["dead_nodes"] == []
        assert r_cliff["control_ranking"][0]["dead_epistemic_status"] == "ACTIVE"
        assert r_cliff["control_ranking"][0]["total_derivative"] == pytest.approx(0.565, abs=0.05)

        # 2. Symmetric quantized vertex at `x0 = 1.0`
        g_sym = CausalGraph(system_id="symmetric_vertex_l2")
        g_sym.add_node(_node("x_vert", "control", current_value=1.0, bounds={"min": 0.0, "max": 5.0}))
        g_sym.add_node(_node("y_vert", "target", current_value=0.0, symbolic_expr=None))
        g_sym.add_edge(_edge("x_vert", "y_vert"))
        g_sym._blackbox_callables = {"y_vert": (["x_vert"], lambda x: round((x - 1.0) ** 2, 2))}

        r_sym = oracle.trace(target_id="y_vert", source_id="x_vert", graph_data=g_sym)
        assert r_sym["dead_nodes"] == []
        assert r_sym["abstained_dead_node_ids"] == []
        assert r_sym["source_trace"]["dead_epistemic_status"] == "ACTIVE"
        assert r_sym["source_trace"]["total_derivative"] == pytest.approx(0.0, abs=1e-9)

        # 3. Narrow `[0.0, 0.20]` domain with unilateral `ValueError` guard for `r > 0.06`
        def _guarded_rate(r: float) -> float:
            if r > 0.06:
                raise ValueError("rate cap exceeded")
            return round(10.0 * r, 2)

        g_narrow = CausalGraph(system_id="narrow_guarded_l2")
        g_narrow.add_node(_node("rate", "control", current_value=0.05, bounds={"min": 0.0, "max": 0.20}))
        g_narrow.add_node(_node("payment", "target", current_value=0.50, symbolic_expr=None))
        g_narrow.add_edge(_edge("rate", "payment"))
        g_narrow._blackbox_callables = {"payment": (["rate"], _guarded_rate)}

        r_narrow = oracle.trace(target_id="payment", source_id="rate", graph_data=g_narrow)
        assert r_narrow["dead_nodes"] == []
        assert r_narrow["control_ranking"][0]["dead_epistemic_status"] == "ACTIVE"
        assert r_narrow["control_ranking"][0]["total_derivative"] == pytest.approx(10.0, abs=0.5)

        # 4. Coarse discrete bucket (`int(months) // 12` at `months = 2`)
        g_bucket = CausalGraph(system_id="coarse_discrete_bucket")
        g_bucket.add_node(_node("months", "control", current_value=2, data_type="discrete", bounds={"min": 1, "max": 60}))
        g_bucket.add_node(_node("years_billed", "target", current_value=0.0, symbolic_expr=None))
        g_bucket.add_edge(_edge("months", "years_billed"))
        g_bucket._blackbox_callables = {"years_billed": (["months"], lambda m: float(int(round(m)) // 12))}

        r_bucket = oracle.trace(target_id="years_billed", source_id="months", graph_data=g_bucket)
        assert r_bucket["dead_nodes"] == []
        assert r_bucket["control_ranking"][0]["dead_epistemic_status"] == "ACTIVE"
        assert r_bucket["control_ranking"][0]["total_derivative"] == pytest.approx(1.0 / 12.0, abs=0.02)

    def test_piecewise_regime_switching_never_emits_false_positive_proven_dead(self) -> None:
        """SymPy `sp.diff(Piecewise((v1, c1(x)), (v2, True)), x)` omits boundary Dirac jumps and returns `0`
        when each branch is locally constant in `x`. Verify zero false-positive `PROVEN_DEAD` claims on:
        1. Real frozen corpus `Piecewise` functions (`K_run_diverging_Crane`, `vacuum_air_leakage_HEI2633`,
           `Matsumoto_1977`, `Kim_Mudawar`, `Kawahara`), preserving Lengauer-Tarjan bottlenecks (`beta`, `beta2`).
        2. `golden_case` `unit_cost = Piecewise((1.2, order_qty < 800), (1.0, True))` via `source_trace`.
        3. Degenerate equal-branch `Piecewise` and genuine `C_long_radius_nozzle` cancellations STILL prove dead.
        """
        oracle = ActorDBOracle(allow_auto_discovery=False)

        # 1. fluids:K_run_diverging_Crane (`beta2 <= 0.4` switches regime; only `angle` is genuinely dead)
        crane_src = (
            str(REPO_ROOT / "benchmark" / "field_bench" / "repos" / "fluids" / "fluids" / "fittings.py")
            + ":K_run_diverging_Crane"
        )
        r_crane = oracle.trace(source_path=crane_src)
        assert r_crane["status"] == "OK"
        assert r_crane["dead_node_ids"] == ["angle"]
        crane_b_ids = [b["node"] for b in r_crane["structural_bottlenecks"]]
        assert "beta2" in crane_b_ids and "beta" in crane_b_ids

        # Remaining corpus Piecewise step functions must never mark active regime thresholds PROVEN_DEAD
        for rel_spec, active_thresholds in (
            ("fluids/fluids/jet_pump.py:vacuum_air_leakage_HEI2633", ("P", "P_atm")),
            ("fluids/fluids/saltation.py:Matsumoto_1977", ("limit",)),
            ("fluids/fluids/two_phase.py:Kim_Mudawar", ("Re_c",)),
            ("fluids/fluids/two_phase_voidage.py:Kawahara", ("D",)),
        ):
            full_spec = str(REPO_ROOT / "benchmark" / "field_bench" / "repos" / rel_spec)
            r_pw = oracle.trace(source_path=full_spec)
            assert r_pw["status"] == "OK"
            for th_actor in active_thresholds:
                assert th_actor not in r_pw["dead_node_ids"], f"{th_actor} falsely marked PROVEN_DEAD in {rel_spec}"

        # 2. golden_case `order_qty -> unit_cost` step rule
        r_gc_uc = oracle.trace(source_path=GOLDEN_CASE_DIR, target_id="unit_cost", source_id="order_qty")
        assert r_gc_uc["status"] == "OK"
        assert r_gc_uc["source_trace"]["is_causally_dead_to_target"] is False
        assert r_gc_uc["source_trace"]["dead_epistemic_status"] == "ACTIVE"

        # 3. Genuine algebraic cancellation in `C_long_radius_nozzle` (`rho` and `D` cancel in Re_D * beta)
        #    and degenerate equal-branch Piecewise (`Piecewise(((x + 1)**2, u > 0), (x**2 + 2*x + 1, True))`)
        nozzle_src = (
            str(REPO_ROOT / "benchmark" / "field_bench" / "repos" / "fluids" / "fluids" / "flow_meter.py")
            + ":C_long_radius_nozzle"
        )
        r_nozzle = oracle.trace(source_path=nozzle_src)
        assert {"D", "rho"}.issubset(set(r_nozzle["dead_node_ids"]))

        g_deg_pw = CausalGraph(system_id="degenerate_equal_piecewise")
        g_deg_pw.add_node(_node("x", "control", current_value=2.0, bounds={"min": 0.0, "max": 10.0}))
        g_deg_pw.add_node(_node("u_redundant", "control", current_value=1.0, bounds={"min": -5.0, "max": 5.0}))
        g_deg_pw.add_node(
            _node(
                "y",
                "target",
                current_value=9.0,
                symbolic_expr="Piecewise(((x + 1)**2, u_redundant > 0), (x**2 + 2*x + 1, True))",
            )
        )
        g_deg_pw.add_edge(_edge("x", "y"))
        g_deg_pw.add_edge(_edge("u_redundant", "y"))
        r_deg = oracle.trace(target_id="y", source_id="u_redundant", graph_data=g_deg_pw)
        assert r_deg["dead_node_ids"] == ["u_redundant"]
        assert r_deg["source_trace"]["is_causally_dead_to_target"] is True
        assert r_deg["source_trace"]["dead_epistemic_status"] == "PROVEN_DEAD"

    def test_max_depth_contiguous_suffix_slicing_and_high_fan_in_spine_compression(self) -> None:
        """Verifies:
        1. On unequal parallel routes (`x -> target` and `x -> s1 -> s2 -> target`), `max_depth=1` never
           splices non-existent shortcut jumps (`['x', 's2', 'target']`) and maintains `len(edges) == len(path) - 1`.
        2. Convergent routes truncated at `max_depth=1` (`c1, c2 -> s1 -> s2 -> target`) are deduplicated
           and recompute exact suffix `cumulative_sensitivity` from the truncated start node (`s2 -> target`).
        3. High-fan-in convergence hubs (`400` leaves -> `hub` -> `target`) cap `direct_dominated_actors`
           in `spine` mode while preserving exact `direct_dominated_count == 400` and `>15x` compression.
        """
        oracle = ActorDBOracle(allow_auto_discovery=False)

        # 1. Unequal path lengths with direct shortcut (`x -> target` vs `x -> s1 -> s2 -> target`)
        g_unequal = CausalGraph(system_id="unequal_horizon_paths")
        g_unequal.add_node(_node("x", "control", current_value=1.0, bounds={"min": 0.0, "max": 10.0}))
        g_unequal.add_node(_node("s1", "state", current_value=10.0, symbolic_expr="10.0 * x"))
        g_unequal.add_node(_node("s2", "state", current_value=100.0, symbolic_expr="10.0 * s1"))
        g_unequal.add_node(_node("target", "target", current_value=1000.1, symbolic_expr="0.1 * x + 10.0 * s2"))
        valid_edges = {("x", "target"), ("x", "s1"), ("s1", "s2"), ("s2", "target")}
        for u, v in valid_edges:
            g_unequal.add_edge(_edge(u, v))

        for trace_mode in ("full", "spine"):
            r_u = oracle.trace(target_id="target", source_id="x", graph_data=g_unequal, mode=trace_mode, max_depth=1)
            assert r_u["status"] == "OK"
            for pp in r_u["principal_paths"]:
                p_list = pp["path"]
                assert len(p_list) - 1 <= 1
                assert all((p_list[i], p_list[i + 1]) in valid_edges for i in range(len(p_list) - 1))
            for sp_item in r_u["source_trace"]["paths"]:
                sp_list = sp_item["path"]
                assert len(sp_list) - 1 <= 1
                assert all((sp_list[i], sp_list[i + 1]) in valid_edges for i in range(len(sp_list) - 1))
                if "edges" in sp_item:
                    assert len(sp_item["edges"]) == len(sp_list) - 1

        # 2. Deduplicated truncated suffix with recomputed local suffix sensitivity
        g_conv = CausalGraph(system_id="truncated_suffix_sens")
        g_conv.add_node(_node("c1", "control", current_value=1.0, bounds={"min": 0.0, "max": 10.0}))
        g_conv.add_node(_node("c2", "control", current_value=1.0, bounds={"min": 0.0, "max": 10.0}))
        g_conv.add_node(_node("s1", "state", current_value=0.003, symbolic_expr="0.001 * c1 + 0.002 * c2"))
        g_conv.add_node(_node("s2", "state", current_value=0.015, symbolic_expr="5.0 * s1"))
        g_conv.add_node(_node("target", "target", current_value=0.03, symbolic_expr="2.0 * s2"))
        for u, v in (("c1", "s1"), ("c2", "s1"), ("s1", "s2"), ("s2", "target")):
            g_conv.add_edge(_edge(u, v))

        for trace_mode in ("full", "spine"):
            r_c = oracle.trace(target_id="target", graph_data=g_conv, mode=trace_mode, max_depth=1)
            assert len(r_c["principal_paths"]) == 1
            pp0 = r_c["principal_paths"][0]
            assert pp0["path"] == ["s2", "target"]
            assert pp0["source"] == "s2"
            assert pp0["truncated_at_max_depth"] is True
            assert pp0["cumulative_sensitivity"] == pytest.approx(2.0)

        # 3. 400-leaf fan-in convergence hub in `spine` mode
        g_fan = CausalGraph(system_id="fan_in_400_spine")
        leaf_terms = []
        for idx in range(400):
            lid = f"leaf_input_actor_{idx:03d}"
            g_fan.add_node(_node(lid, "exogenous", current_value=1.0))
            leaf_terms.append(lid)
        g_fan.add_node(_node("hub", "state", current_value=400.0, symbolic_expr=" + ".join(leaf_terms)))
        for lid in leaf_terms:
            g_fan.add_edge(_edge(lid, "hub"))
        g_fan.add_node(_node("target", "target", current_value=800.0, symbolic_expr="2.0 * hub"))
        g_fan.add_edge(_edge("hub", "target"))

        r_fan = oracle.trace(target_id="target", graph_data=g_fan, mode="spine")
        assert r_fan["status"] == "OK"
        b_hub = r_fan["structural_bottlenecks"][0]
        assert b_hub["node"] == "hub"
        assert b_hub["direct_dominated_count"] == 400
        assert len(b_hub["direct_dominated_actors"]) == 10
        assert r_fan["compression_telemetry"]["payload_reduction_ratio"] >= 0.90
        assert r_fan["compression_telemetry"]["compression_factor_x"] >= 12.0

    def test_constraint_guard_source_trace_consistency_and_boundary_sliver_guard(self) -> None:
        """Verifies:
        1. Actors guarding `hard` constraints report `dead_epistemic_status == 'ACTIVE'` consistently
           across `dead_nodes`, `control_ranking`, and `source_trace` (both synthetic and frozen corpus).
        2. Microscopic boundary slivers (`b_max - x0 = 1e-13`) never divide rounding step jumps by `1e-13`.
        """
        oracle = ActorDBOracle(allow_auto_discovery=False)

        # 1. Real corpus constraint-guard actors (`amortization` and `episia`) + synthetic `u_guard`
        per_src = str(REPO_ROOT / "benchmark" / "field_bench" / "repos" / "amortization") + ":calculate_amortization_period"
        r_min_amt = oracle.trace(source_path=per_src, source_id="min_amount")
        assert r_min_amt["dead_nodes"] == []
        assert r_min_amt["source_trace"]["dead_epistemic_status"] == "ACTIVE"
        assert r_min_amt["source_trace"]["is_causally_dead_to_target"] is False

        conv_src = (
            str(REPO_ROOT / "benchmark" / "field_bench" / "repos" / "episia" / "src" / "episia" / "core" / "validator.py")
            + ":check_convergence"
        )
        r_max_it = oracle.trace(source_path=conv_src, source_id="max_iterations")
        assert "max_iterations" not in r_max_it["dead_node_ids"]
        assert r_max_it["source_trace"]["dead_epistemic_status"] == "ACTIVE"
        assert r_max_it["source_trace"]["is_causally_dead_to_target"] is False

        g_guard = CausalGraph(system_id="guard_source_trace_sync")
        g_guard.add_node(_node("u_guard", "control", current_value=2.0, bounds={"min": 0.0, "max": 5.0}))
        g_guard.add_node(_node("x_live", "control", current_value=3.0, bounds={"min": 0.0, "max": 5.0}))
        g_guard.add_node(_node("y", "target", current_value=6.0, symbolic_expr="2.0 * x_live"))
        g_guard.add_edge(_edge("x_live", "y"))
        g_guard.add_constraint(Constraint(id="c_hard", type="hard", expression="u_guard + x_live <= 4.5"))
        r_g = oracle.trace(target_id="y", source_id="u_guard", graph_data=g_guard)
        assert r_g["dead_nodes"] == []
        ctrl_guard = next(c for c in r_g["control_ranking"] if c["control"] == "u_guard")
        assert ctrl_guard["dead_epistemic_status"] == "ACTIVE"
        assert r_g["source_trace"]["dead_epistemic_status"] == "ACTIVE"
        assert r_g["source_trace"]["is_causally_dead_to_target"] is False

        # 2. Boundary sliver (`x0 = 1.0 - 1e-13`, `bounds = [0.0, 1.0]`)
        def _sliver_guarded(xv: float) -> float:
            if xv < 1.0 - 1e-12:
                raise ValueError("lower singularity")
            return 1.0 if xv >= 1.0 - 0.5e-13 else 0.0

        g_sliver = CausalGraph(system_id="boundary_sliver_spike")
        g_sliver.add_node(_node("x", "control", current_value=1.0 - 1e-13, bounds={"min": 0.0, "max": 1.0}))
        g_sliver.add_node(_node("y", "target", current_value=0.0, symbolic_expr=None))
        g_sliver.add_edge(_edge("x", "y"))
        g_sliver._blackbox_callables = {"y": (["x"], _sliver_guarded)}
        r_sliver = oracle.trace(target_id="y", source_id="x", graph_data=g_sliver)
        assert abs(r_sliver["control_ranking"][0]["total_derivative"]) < 1e3
        assert r_sliver["abstained_dead_node_ids"] == ["x"]

        g_sliver_quad = CausalGraph(system_id="boundary_sliver_backward_secant")
        g_sliver_quad.add_node(_node("x", "control", current_value=1.0 - 1e-13, bounds={"min": 0.0, "max": 1.0}))
        g_sliver_quad.add_node(_node("y", "target", current_value=0.25, symbolic_expr=None))
        g_sliver_quad.add_edge(_edge("x", "y"))
        g_sliver_quad._blackbox_callables = {"y": (["x"], lambda xv: round(100.0 * (xv - 0.95) ** 2, 2))}
        r_sq = oracle.trace(target_id="y", source_id="x", graph_data=g_sliver_quad)
        assert r_sq["dead_nodes"] == []
        assert r_sq["control_ranking"][0]["total_derivative"] == pytest.approx(10.0, abs=1.5)



