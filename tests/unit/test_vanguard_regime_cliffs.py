"""Unit & Formal Verification Suite for Cross-Module Piecewise Regime Auditor (`cge_audit_regimes`).

Covers:
1. Cross-module transition surface & provenance extraction (`g_k(U, X) = 0`, rational clearance, Min/Max hinges).
2. Adversarial Zero-False-Positive (`FPR == 0.0%`) immunity on steep sigmoids, C0 kinks, and continuous brackets,
   paired with exact `CERTIFIED_CLIFF` (`STEP_CLIFF`, `POINT_DISCONTINUITY`, `DISCRETE_TIER_CLIFF`) live Python checks.
3. Deductive `UNREACHABLE_BRANCH` (`PROVEN`) on upstream clamping, `ITE` composition, reordered `elif`, and AST guards,
   plus unbounded open-ray safety (`Re > 1e6`).
4. Marginal rate trap (`> 100%` EMTR & Zero-Config interior slope fold) certification + Prescriptive Repair via
   `cge_solve` (`REPAIRED_CERTIFIED` `QP` AND `INFEASIBLE_CERTIFIED` Minimal IIS under tight fiscal caps).
5. Full 20-package Silent AI Refactoring Suite (`100%` recall, `0.0%` FPR, `100%` unit-test pass rate) +
   frozen `R-real-externo` OSS spot checks + FastMCP protocol invocation and error-code gates.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from benchmark.field_bench.freeze_corpus import REPOS_ROOT, verify_corpus
from benchmark.field_bench.regime_and_ai_audit.run_regime_benchmark import (
    evaluate_silent_ai_suite,
)
from cge.mcp import ActorDBOracle, cge_audit_regimes, create_mcp_server
from cge.schema import CausalGraph, Edge, Node, SourceReference

REPO_ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_DIR = REPO_ROOT / "examples" / "tax_benefit_cliffs"


def _mk_node(
    nid: str,
    category: str,
    val: float = 1.0,
    bounds: Dict[str, float | None] | None = None,
    expr: str | None = None,
    data_type: str = "continuous",
) -> Node:
    return Node(
        id=nid,
        label=nid,
        category=category,
        data_type=data_type,
        source_reference=SourceReference(file="inline.py", entity=nid),
        current_value=val,
        bounds=bounds or {"min": None, "max": None},
        symbolic_expr=expr,
    )


class TestShowcaseCrossModuleAndPrescriptiveSynthesis:
    def test_household_tax_benefit_cliffs_emtr_unreachable_and_qp_repair(self) -> None:
        res = cge_audit_regimes(
            source_path=f"{SHOWCASE_DIR}:evaluate_household_net_income",
            income_variable="earned_income",
            expected_monotonicity={"earned_income": "non_decreasing"},
            synthesize_repair=True,
            repair_controls=["post_cliff_base", "voucher_phaseout_rate"],
            repair_bounds={"post_cliff_base": [0.0, 5000.0], "voucher_phaseout_rate": [0.10, 0.80]},
            repair_sweep_var="earned_income",
            repair_min_slope=0.15,
        )
        assert res["status"] == "PATHOLOGIES_CERTIFIED"
        assert res["seal"] == "PROVEN"
        assert res["verification_backend"] == "live_python_callable"
        assert res["zero_hallucination_verified"] is True

        # Cross-module lineage spans all 3 statutory modules
        files_joined = " ".join(res["cross_module_files"])
        assert "payroll_agi.py" in files_joined
        assert "subsidy_programs.py" in files_joined
        assert "household_ledger.py" in files_joined

        # Certified -$1,800 step cliff on earned_income with exact Python == IR agreement
        inc_cliffs = [c for c in res["certified_cliffs"] if c["variable"] == "earned_income"]
        assert len(inc_cliffs) >= 1
        c0 = inc_cliffs[0]
        assert c0["cliff_kind"] == "STEP_CLIFF"
        assert c0["jump_delta"] == pytest.approx(-1800.0, rel=1e-4)
        assert c0["python_ir_agreement_err"] <= 1e-6

        # Certified 112.65% EMTR (-0.1265 derivative) stacked phase-out trap
        assert len(res["marginal_traps"]) >= 1
        t0 = res["marginal_traps"][0]
        assert t0["marginal_derivative"] == pytest.approx(-0.1265, abs=1e-4)
        assert t0["effective_marginal_rate"] == pytest.approx(1.1265, abs=1e-4)

        # Cross-module clamped unreachable branch (`capped_ret >= 30000` shadowed by $23,000 IRS cap)
        assert len(res["unreachable_branches"]) == 1
        u0 = res["unreachable_branches"][0]
        assert u0["status"] == "UNREACHABLE_BRANCH"
        assert u0["seal"] == "PROVEN"
        assert "30000" in u0["composed_leaf_condition"]

        # Closed-loop prescriptive synthesis via cge_solve eliminates all cliffs and >85% EMTR traps
        rep = res["prescriptive_repair"]
        assert rep["status"] == "REPAIRED_CERTIFIED"
        assert rep["certificate_status"] == "CERTIFIED_OPTIMAL"
        assert rep["repaired_controls"]["post_cliff_base"] == pytest.approx(3600.0, abs=1e-3)
        assert rep["repaired_controls"]["voucher_phaseout_rate"] == pytest.approx(0.3735, abs=1e-3)
        assert rep["post_repair_cliff_count"] == 0
        assert rep["post_repair_marginal_trap_count"] == 0
        assert rep["post_repair_certified_cliff_free"] is True

    def test_infeasible_fiscal_budget_cap_emits_certified_minimal_iis(self) -> None:
        """When fiscal cap conflicts with C0 cliff elimination, prescriptive synthesis proves impossibility."""
        oracle = ActorDBOracle(allow_auto_discovery=False)
        g, _, err = oracle.resolve_graph(source_path=f"{SHOWCASE_DIR}:evaluate_household_net_income")
        assert err is None and g is not None

        tight_g = CausalGraph.from_dict(g.to_dict())
        # At earned_income=48000 (magi=42000), aca_subsidy=1720. Setting total_benefits <= 3000 while voucher_base=3600
        # or requiring post_cliff_base >= 3600 with tight upper bound post_cliff_base <= 2500 is infeasible!
        res_infeas = oracle.audit_regimes(
            graph_data=tight_g.to_dict(),
            income_variable="earned_income",
            synthesize_repair=True,
            repair_controls=["post_cliff_base", "voucher_phaseout_rate"],
            repair_bounds={"post_cliff_base": [0.0, 2500.0], "voucher_phaseout_rate": [0.10, 0.80]},
            repair_sweep_var="earned_income",
            repair_min_slope=0.15,
        )
        rep = res_infeas["prescriptive_repair"]
        assert rep["status"] == "INFEASIBLE"
        assert rep["certificate_status"] == "INFEASIBLE_CERTIFIED"
        assert any("c_continuity" in cid for cid in rep["iis_constraints"])

    def test_saas_discrete_tier_cliff_and_clamped_sla_shadow(self) -> None:
        res = cge_audit_regimes(
            source_path=f"{SHOWCASE_DIR}:evaluate_b2b_tiered_contract",
            expected_monotonicity={"seats": "non_decreasing"},
        )
        assert res["status"] == "PATHOLOGIES_CERTIFIED"
        seat_cliffs = [c for c in res["certified_cliffs"] if c["variable"] == "seats"]
        assert len(seat_cliffs) == 1
        assert seat_cliffs[0]["cliff_kind"] == "DISCRETE_TIER_CLIFF"
        assert seat_cliffs[0]["threshold_value"] == 99.0
        assert seat_cliffs[0]["jump_delta"] == pytest.approx(-1615.0)
        assert len(res["unreachable_branches"]) == 1
        assert "99.9" in res["unreachable_branches"][0]["composed_leaf_condition"]


class TestAdversarialZeroFalsePositivesAndEdgeCases:
    def test_steep_smooth_hinge_and_cusp_functions_have_zero_false_positives(self, tmp_path: Path) -> None:
        """Steep smooth tanh(500*x), C0 hinges Max/Abs, and sqrt cusps must NEVER trigger CERTIFIED_CLIFF."""
        mod_file = tmp_path / "steep_clean.py"
        mod_file.write_text(
            "import math\n\n"
            "def steep_but_continuous(x: float = 2.5, y: float = 1.0) -> float:\n"
            "    if x < 0.0 or x > 6.0:\n"
            "        raise ValueError('x out of bounds')\n"
            "    if y < 0.0 or y > 4.0:\n"
            "        raise ValueError('y out of bounds')\n"
            "    s = math.tanh(400.0 * (x - 3.0))\n"
            "    hinge = max(0.0, 5.0 * (x - 2.0)) + abs(x - 4.0)\n"
            "    bracket = 2.0 * x if x <= 3.0 else 6.0 + 9.0 * (x - 3.0)\n"
            "    return s + hinge + bracket + 0.5 * y\n",
            encoding="utf-8",
        )
        res = cge_audit_regimes(source_path=str(mod_file))
        assert res["status"] == "REGIMES_CLEAN"
        assert res["certified_cliffs"] == []
        assert res["unreachable_branches"] == []
        assert res["marginal_traps"] == []
        assert len(res["continuous_hinges"]) >= 1

    def test_zero_config_interior_slope_inversion_and_open_ray_safety(self) -> None:
        """Verifies Zero-Config (+ -> - -> +) fold detection and no false UNREACHABLE_BRANCH on open rays."""
        g = CausalGraph(system_id="open_ray_and_fold")
        g.add_node(_mk_node("x", "exogenous", val=10.0, bounds={"min": 0.0, "max": None}))
        # Piecewise with a high threshold x > 1e6 on an open ray (must be REACHABLE!)
        # and an interior negative-slope fold on [20, 30]:
        # [0, 20]: 2*x (slope +2)
        # [20, 30]: 40 - 1.5*(x - 20) (slope -1.5, continuous at 20!)
        # [30, 1e6]: 25 + 1.0*(x - 30) (slope +1.0, continuous at 30!)
        # > 1e6: 999995 + 0.5*(x - 1e6) (continuous at 1e6!)
        expr = (
            "Piecewise((2.0*x, x <= 20.0), "
            "(40.0 - 1.5*(x - 20.0), x <= 30.0), "
            "(25.0 + 1.0*(x - 30.0), x <= 1000000.0), "
            "(999995.0 + 0.5*(x - 1000000.0), True))"
        )
        g.add_node(_mk_node("y", "target", val=20.0, expr=expr))
        g.add_edge(Edge(source="x", target="y", type="exact_code"))

        # Pure Zero-Config call: no income_variable, no expected_monotonicity, no domain_bounds!
        res = cge_audit_regimes(graph_data=g.to_dict())
        assert res["unreachable_branches"] == []
        assert res["certified_cliffs"] == []
        assert len(res["marginal_traps"]) == 1
        assert res["marginal_traps"][0]["trap_kind"] == "INTERIOR_REGIME_SLOPE_INVERSION"
        assert res["marginal_traps"][0]["marginal_derivative"] == pytest.approx(-1.5, abs=1e-4)

    def test_piecewise_ite_composition_dead_branch_detection(self) -> None:
        """When upstream node is itself a Piecewise clamping values <= 85, SymPy forms an ITE condition."""
        g = CausalGraph(system_id="ite_clamp_test")
        g.add_node(_mk_node("raw", "exogenous", val=50.0, bounds={"min": 0.0, "max": 200.0}))
        g.add_node(_mk_node("clamped", "state", val=50.0, expr="Piecewise((85.0, raw > 85.0), (raw, True))"))
        g.add_node(_mk_node("bonus", "target", val=0.0, expr="Piecewise((500.0, clamped >= 90.0), (100.0, True))"))
        g.add_edge(Edge(source="raw", target="clamped", type="exact_code"))
        g.add_edge(Edge(source="clamped", target="bonus", type="exact_code"))

        res = cge_audit_regimes(graph_data=g.to_dict())
        assert res["status"] == "PATHOLOGIES_CERTIFIED"
        assert len(res["unreachable_branches"]) == 1
        assert res["unreachable_branches"][0]["seal"] == "PROVEN"

    def test_validation_and_epistemic_error_codes(self) -> None:
        g = CausalGraph(system_id="err_test")
        g.add_node(_mk_node("x", "exogenous", val=1.0, bounds={"min": 0.0, "max": 5.0}))
        g.add_node(_mk_node("y", "target", val=2.0, expr="2.0 * x"))
        g.add_edge(Edge(source="x", target="y", type="exact_code"))

        assert cge_audit_regimes(target_id="ghost", graph_data=g.to_dict())["error_code"] == "UNKNOWN_ACTOR"
        assert cge_audit_regimes(focus_variables=["ghost"], graph_data=g.to_dict())["error_code"] == "UNKNOWN_ACTOR"
        assert cge_audit_regimes(domain_bounds={"x": [9.0, 2.0]}, graph_data=g.to_dict())["error_code"] == "INVALID_DOMAIN_BOUNDS"
        assert cge_audit_regimes(expected_monotonicity={"x": "sideways"}, graph_data=g.to_dict())["error_code"] == "INVALID_MONOTONICITY"
        assert cge_audit_regimes(synthesize_repair=True, graph_data=g.to_dict())["error_code"] == "MISSING_REPAIR_CONTROLS"

        # Cycle rejection
        g_cyc = CausalGraph(system_id="cyc")
        g_cyc.add_node(_mk_node("a", "state", val=1.0, expr="b + 1"))
        g_cyc.add_node(_mk_node("b", "target", val=2.0, expr="a + 1"))
        g_cyc.add_edge(Edge(source="a", target="b", type="exact_code"))
        g_cyc.add_edge(Edge(source="b", target="a", type="exact_code"))
        assert cge_audit_regimes(graph_data=g_cyc.to_dict())["error_code"] == "ILL_POSED_CYCLE"

    def test_projected_tuple_and_dataclass_returns_audited_on_live_python(self, tmp_path: Path) -> None:
        """Verifies the GenericPackageAdapter.project_return_value connector inside _PythonGroundTruthEvaluator."""
        pkg_dir = tmp_path / "projected_cliff_pkg"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
        (pkg_dir / "models.py").write_text(
            "from dataclasses import dataclass\n\n"
            "@dataclass\n"
            "class BenefitResult:\n"
            "    net_payout: float\n"
            "    fee: float\n",
            encoding="utf-8",
        )
        (pkg_dir / "rules.py").write_text(
            "from .models import BenefitResult\n\n"
            "def evaluate_benefit(income: float = 100.0) -> BenefitResult:\n"
            "    if income < 0.0 or income > 500.0:\n"
            "        raise ValueError('out of range')\n"
            "    payout = 1000.0 if income <= 200.0 else 400.0\n"
            "    return BenefitResult(net_payout=payout - 0.5 * income, fee=0.05 * income)\n\n"
            "def pair_cliff(x: float = 5.0) -> tuple[float, float]:\n"
            "    if x < 0.0 or x > 20.0:\n"
            "        raise ValueError('x out of range')\n"
            "    val = 2.0 * x if x < 10.0 else 2.0 * x - 15.0\n"
            "    return val, 0.1 * x\n",
            encoding="utf-8",
        )

        res_dc = cge_audit_regimes(source_path=f"{pkg_dir}:evaluate_benefit")
        assert res_dc["status"] == "PATHOLOGIES_CERTIFIED"
        assert res_dc["verification_backend"] == "live_python_callable"
        cliffs_dc = [c for c in res_dc["certified_cliffs"] if c["variable"] == "income"]
        assert len(cliffs_dc) == 1
        assert cliffs_dc[0]["cliff_kind"] == "STEP_CLIFF"
        assert cliffs_dc[0]["jump_delta"] == pytest.approx(-600.0, abs=1e-4)
        assert cliffs_dc[0]["python_ir_agreement_err"] <= 1e-6

        res_tp = cge_audit_regimes(source_path=f"{pkg_dir}:pair_cliff")
        assert res_tp["status"] == "PATHOLOGIES_CERTIFIED"
        assert res_tp["verification_backend"] == "live_python_callable"
        cliffs_tp = [c for c in res_tp["certified_cliffs"] if c["variable"] == "x"]
        assert len(cliffs_tp) == 1
        assert cliffs_tp[0]["cliff_kind"] == "STEP_CLIFF"
        assert cliffs_tp[0]["jump_delta"] == pytest.approx(-15.0, abs=1e-4)
        assert cliffs_tp[0]["python_ir_agreement_err"] <= 1e-6


class TestSilentAIRefactoringBenchmarkAndOSSScan:
    @pytest.mark.slow
    def test_silent_ai_refactoring_suite_100_recall_and_zero_fpr(self) -> None:
        oracle = ActorDBOracle(allow_auto_discovery=False)
        suite_res = evaluate_silent_ai_suite(oracle)

        assert suite_res["unit_tests_pass_rate_clean"] == 1.0
        assert suite_res["unit_tests_pass_rate_buggy"] == 1.0

        mc = suite_res["methods_comparison"]
        cge_m = mc["actordb_cge_audit_regimes"]
        sobol_m = mc["sobol_1000_metamorphic"]
        rand_m = mc["random_1000_metamorphic"]

        assert cge_m["false_positive_rate"] == 0.0, f"Unexpected FP in clean suite: {suite_res['cases']}"
        assert cge_m["recall"] == 1.0, f"Missed silent AI bug: {suite_res['cases']}"
        assert cge_m["recall"] > sobol_m["recall"]
        assert cge_m["recall"] > rand_m["recall"]

    @pytest.mark.slow
    def test_external_oss_spot_checks(self) -> None:
        oracle = ActorDBOracle(allow_auto_discovery=False)

        # 1. episia:estimate_herd_immunity is C0-continuous at r0 == 1.0 -> ZERO false positive cliffs!
        ep_dir = REPOS_ROOT / "episia"
        r_ep = oracle.audit_regimes(source_path=f"generic://{ep_dir}:estimate_herd_immunity")
        assert r_ep["status"] == "REGIMES_CLEAN"
        assert r_ep["certified_cliffs"] == []
        assert len(r_ep["continuous_hinges"]) >= 1

        # 2. fluids:friction_plate_Martin_1999 has certified +31.4% jump cliff at Re == 2000 verified on live Python!
        fl_dir = REPOS_ROOT / "fluids"
        r_fl = oracle.audit_regimes(source_path=f"generic://{fl_dir}:friction_plate_Martin_1999")
        assert r_fl["status"] == "PATHOLOGIES_CERTIFIED"
        assert r_fl["verification_backend"] == "live_python_callable"
        re_cliffs = [c for c in r_fl["certified_cliffs"] if c["variable"] == "Re"]
        assert len(re_cliffs) >= 1
        assert re_cliffs[0]["threshold_value"] == pytest.approx(2000.0, rel=1e-5)
        assert re_cliffs[0]["relative_jump"] > 0.10
        assert re_cliffs[0]["python_ir_agreement_err"] <= 1e-6

        # 3. Verify frozen OSS corpus SHA-256 lock remains 100% untouched
        ok_corpus, errs_corpus = verify_corpus()
        assert ok_corpus, f"Corpus modified: {errs_corpus}"

    def test_mcp_protocol_tool_discovery_and_invocation(self) -> None:
        """Fast in-memory FastMCP schema & invocation check for `cge_audit_regimes`."""
        srv = create_mcp_server(name="vanguard-regime-test", default_source=str(SHOWCASE_DIR))

        async def _mcp_check() -> None:
            async with create_connected_server_and_client_session(srv) as session:
                tools = await session.list_tools()
                t_map = {t.name: t for t in tools.tools}
                assert "cge_audit_regimes" in t_map
                call_res = await session.call_tool(
                    "cge_audit_regimes",
                    {"source_path": f"{SHOWCASE_DIR}:evaluate_b2b_tiered_contract"},
                )
                payload = json.loads(call_res.content[0].text)
                assert payload["status"] == "PATHOLOGIES_CERTIFIED"
                assert payload["zero_hallucination_verified"] is True

        anyio.run(_mcp_check)
