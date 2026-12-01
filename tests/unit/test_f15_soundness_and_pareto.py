"""Unit tests for Iteration F1.5 (`Cov_v1`): Soundness Gates & Generic AST Pareto Capabilities."""

from __future__ import annotations

import json
import math
import time
from enum import Enum, IntEnum
from pathlib import Path

import pytest

from benchmark.field_bench.coverage_probe import (
    DEFAULT_RESULTS_DIR,
    verify_saved_report,
    verify_sobol_fidelity,
)
from cge.ingest_adapters.base import UnsupportedSimulationConstructError
from cge.ingest_adapters.generic_adapter import GenericPackageAdapter
from cge.mcp.oracle import ActorDBOracle, UnboundSymbolicConstantError
from cge.schema import CausalGraph, Edge, Node, SourceReference


def _make_node(
    nid: str,
    category: str,
    val: float = 1.0,
    symbolic_expr: str | None = None,
) -> Node:
    return Node(
        id=nid,
        label=nid,
        category=category,
        data_type="continuous",
        source_reference=SourceReference(file="synthetic.py", entity=nid, line_range=[1, 1]),
        current_value=val,
        bounds={"min": 0.1, "max": 10.0},
        symbolic_expr=symbolic_expr,
        fidelity={"verified": True, "max_rel_error": 0.0, "samples_tested": 24},
    )


class TestSoundnessDefenseInDepth:
    """Verifies both Defense Layer A (AST constant resolution / compile-time rejection) and Layer B (Oracle/Prover)."""

    def test_layer_b_oracle_and_prover_reject_unbound_free_symbols_across_all_primitives(self) -> None:
        """Unbound physical constant `R` outside `graph.nodes` must NEVER evaluate to 0.0 or receive PROVEN."""
        g = CausalGraph(
            system_id="unbound_leak_repro",
            metadata={"fidelity_report": {"verified": True, "unverified_nodes": []}},
        )
        g.add_node(_make_node("T", "exogenous", val=300.0))
        g.add_node(_make_node("P1", "control", val=1.0))
        g.add_node(_make_node("P2", "exogenous", val=2.0))
        # `R` is deliberately missing from `g.nodes` (reproducing the v0 isothermal_work_compression bug)
        g.add_node(_make_node("W", "target", val=0.0, symbolic_expr="R * T * log(P2 / P1)"))
        g.add_edge(Edge(source="T", target="W", type="exact_code"))
        g.add_edge(Edge(source="P1", target="W", type="exact_code"))
        g.add_edge(Edge(source="P2", target="W", type="exact_code"))

        oracle = ActorDBOracle(allow_auto_discovery=False)

        with pytest.raises(UnboundSymbolicConstantError) as exc_info:
            oracle._compile_graph_mechanisms(g)
        assert "R" in exc_info.value.unbound_symbols

        tr = oracle.trace(graph_data=g, target_id="W")
        assert tr["status"] == "ERROR"
        assert tr["error_code"] == "UNBOUND_SYMBOLIC_IDENTIFIER"
        assert tr["seal"] == "UNSUPPORTED"
        assert "R" in tr["unbound_symbols"]["W"] if isinstance(tr["unbound_symbols"], dict) else "R" in tr["unbound_symbols"]

        do_res = oracle.do(interventions={"P1": 1.5}, target_id="W", graph_data=g)
        assert do_res["status"] == "ERROR"
        assert do_res["error_code"] == "UNBOUND_SYMBOLIC_IDENTIFIER"
        assert do_res["seal"] == "UNSUPPORTED"

        sol = oracle.solve(target_id="W", sense="min", graph_data=g)
        assert sol["status"] == "ERROR"
        assert sol["error_code"] == "UNBOUND_SYMBOLIC_IDENTIFIER"
        assert sol["seal"] == "UNSUPPORTED"

        prv_expr = oracle.prove(invariant_expr="W >= -100000", graph_data=g)
        assert prv_expr["status"] == "ERROR"
        assert prv_expr["error_code"] == "UNBOUND_SYMBOLIC_IDENTIFIER"
        assert prv_expr["seal"] == "UNSUPPORTED"

        prv_sys = oracle.prove(graph_data=g)
        assert prv_sys["status"] == "ERROR"
        assert prv_sys["error_code"] == "UNBOUND_SYMBOLIC_IDENTIFIER"
        assert prv_sys["seal"] == "UNSUPPORTED"

    def test_known_math_constant_pi_remains_supported_and_proven(self) -> None:
        g = CausalGraph(
            system_id="circle_area_pi",
            metadata={"fidelity_report": {"verified": True, "unverified_nodes": []}},
        )
        g.add_node(_make_node("r", "exogenous", val=2.0))
        g.add_node(_make_node("area", "target", val=4.0 * math.pi, symbolic_expr="pi * r**2"))
        g.add_edge(Edge(source="r", target="area", type="exact_code"))

        oracle = ActorDBOracle(allow_auto_discovery=False)
        do_res = oracle.do(interventions={"r": 3.0}, target_id="area", graph_data=g)
        assert do_res["status"] == "OK"
        assert do_res["seal"] == "PROVEN"
        assert do_res["intervened_target_value"] == pytest.approx(round(9.0 * math.pi, 8), rel=1e-12)

        prv = oracle.prove(invariant_expr="area > 3.14", domain_bounds={"r": [1.0, 5.0]}, graph_data=g)
        assert prv["status"] == "PROVEN"
        assert prv["seal"] == "PROVEN"

    def test_layer_a_chained_arithmetic_and_init_reexported_constants(self, tmp_path: Path) -> None:
        pkg = tmp_path / "thermo_pkg"
        (pkg / "constants").mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "constants" / "constants.py").write_text(
            "N_A = 6.02214076e23\n"
            "k = 1.380649e-23\n"
            "R = gas_constant = N_A * k\n"
            "atm = 101325.0\n"
            "torr = atm / 760.0\n"
            "torr_inv = mmHg_inv = 1.0 / torr\n",
            encoding="utf-8",
        )
        (pkg / "constants" / "__init__.py").write_text(
            "from .constants import *\n",
            encoding="utf-8",
        )
        (pkg / "work.py").write_text(
            "from math import log\n"
            "from .constants import R, torr_inv\n\n"
            "def isothermal_work(P1: float, P2: float, T: float = 300.0, Z: float = 1.0) -> float:\n"
            "    if P1 <= 0 or P2 <= 0 or T <= 0:\n"
            "        raise ValueError('positive required')\n"
            "    return Z * R * T * log(P2 / P1) + 0.0 * torr_inv\n",
            encoding="utf-8",
        )

        adapter = GenericPackageAdapter(str(pkg))
        oracle = ActorDBOracle(allow_auto_discovery=False)
        g = adapter._compile_submodel_graph("isothermal_work")
        assert g.metadata["compilation_tier"] == "L0_L1_SYMBOLIC"

        def py_ref(P1: float, P2: float, T: float = 300.0, Z: float = 1.0) -> float:
            return Z * (6.02214076e23 * 1.380649e-23) * T * math.log(P2 / P1)

        cert, fcode, _, n_val, _, max_err, seal = verify_sobol_fidelity(oracle, g, py_ref, n_samples=16)
        assert cert is True
        assert fcode is None
        assert seal == "PROVEN"
        assert n_val >= 8
        assert max_err is not None and max_err <= 1e-12

    def test_int_truncation_never_dropped_in_symbolic_tier(self, tmp_path: Path) -> None:
        """`int(365.25 * (year + 4716))` must degrade honestly to L2 rather than treating `int(x)` as `x`."""
        pkg = tmp_path / "astro_pkg"
        pkg.mkdir()
        (pkg / "helper.py").write_text("OFFSET = 1524.5\n", encoding="utf-8")
        (pkg / "julian.py").write_text(
            "from .helper import OFFSET\n\n"
            "def julian_approx(year: float = 2024.0, month: float = 6.0, day: float = 15.25) -> float:\n"
            "    return int(365.25 * (year + 4716.0)) + int(30.6001 * (month + 1.0)) + day - OFFSET\n",
            encoding="utf-8",
        )

        adapter = GenericPackageAdapter(str(pkg))
        oracle = ActorDBOracle(allow_auto_discovery=False)
        g = adapter._compile_submodel_graph("julian_approx")
        assert g.metadata["compilation_tier"] == "L2_SAFE_AST_SIMULATION"

        def py_julian(year: float = 2024.0, month: float = 6.0, day: float = 15.25) -> float:
            return int(365.25 * (year + 4716.0)) + int(30.6001 * (month + 1.0)) + day - 1524.5

        cert, fcode, _, n_val, _, max_err, seal = verify_sobol_fidelity(oracle, g, py_julian, n_samples=16)
        assert cert is True
        assert fcode is None
        assert seal == "SAMPLED_VERIFIED"
        assert n_val >= 8
        assert max_err == pytest.approx(0.0, abs=1e-12)

    def test_untaken_branch_unbound_identifier_rejected_at_compile_time(self, tmp_path: Path) -> None:
        pkg = tmp_path / "untaken_pkg"
        pkg.mkdir()
        (pkg / "consts.py").write_text("K_BASE = 2.0\n", encoding="utf-8")
        (pkg / "valve.py").write_text(
            "from .consts import K_BASE\n\n"
            "def valve_factor(temp: float = 300.0) -> float:\n"
            "    total = 0.0\n"
            "    for i in range(3):\n"
            "        total += K_BASE * (i + 1)\n"
            "    if temp > 900.0:\n"
            "        return total + MISSING_EXTERNAL_SPLINE_TABLE[0]\n"
            "    return total * temp\n",
            encoding="utf-8",
        )

        adapter = GenericPackageAdapter(str(pkg))
        with pytest.raises(NameError, match="MISSING_EXTERNAL_SPLINE_TABLE"):
            adapter._compile_submodel_graph("valve_factor")


class TestGenericParetoCapabilitiesAndSubmodelResolution:
    """Verifies Enum/IntEnum, math builtins, discrete coercion, smart nominals, and non-root `pkg:fn_name`."""

    def test_static_enum_discrete_coercion_and_math_imports(self, tmp_path: Path) -> None:
        pkg = tmp_path / "fin_pkg"
        pkg.mkdir()
        (pkg / "enums.py").write_text(
            "from enum import Enum, IntEnum\n\n"
            "class PaymentFrequency(Enum):\n"
            "    MONTHLY = 12\n"
            "    QUARTERLY = 4\n\n"
            "class CompoundingMode(IntEnum):\n"
            "    ANNUAL = 1\n"
            "    SEMIANNUAL = 2\n",
            encoding="utf-8",
        )
        (pkg / "loan.py").write_text(
            "from math import log10, radians, cos, hypot, copysign, isfinite\n"
            "from .enums import PaymentFrequency, CompoundingMode\n\n"
            "def _rate_per_period(annual_rate: float, freq: PaymentFrequency) -> float:\n"
            "    return annual_rate / freq.value\n\n"
            "def payment_schedule_sum(\n"
            "    principal: float = 10000.0,\n"
            "    annual_rate: float = 0.06,\n"
            "    periods: int = 12,\n"
            "    freq: PaymentFrequency = PaymentFrequency.MONTHLY,\n"
            ") -> float:\n"
            "    if not isinstance(principal, (int, float)) or not isfinite(principal):\n"
            "        raise ValueError('bad principal')\n"
            "    r = _rate_per_period(annual_rate, freq) / int(CompoundingMode.ANNUAL)\n"
            "    acc = 0.0\n"
            "    for k in range(periods):\n"
            "        acc += principal * r / ((1.0 + r) ** (k + 1))\n"
            "    geom_adj = hypot(cos(radians(30.0)), log10(10.0)) * copysign(1.0, principal)\n"
            "    return round(acc + geom_adj, 4)\n",
            encoding="utf-8",
        )

        adapter = GenericPackageAdapter(str(pkg))
        oracle = ActorDBOracle(allow_auto_discovery=False)

        # Pass float `12.0` to `sim_fn` directly to verify discrete coercion for `range(periods)`
        sim_fn = adapter.extractor.build_safe_simulation_callable(
            "payment_schedule_sum",
            active_param_order=["principal", "annual_rate", "periods"],
            fixed_defaults={"freq": adapter.extractor.functions["payment_schedule_sum"].defaults["freq"]},
        )
        assert sim_fn is not None
        val_direct = sim_fn(10000.0, 0.06, 12.0)
        assert isinstance(val_direct, float) and math.isfinite(val_direct)

        g = adapter._compile_submodel_graph("payment_schedule_sum")
        assert set(g.nodes.keys()) == {"principal", "annual_rate", "periods", "payment_schedule_sum"}

        class PyFreq(Enum):
            MONTHLY = 12

        class PyComp(IntEnum):
            ANNUAL = 1

        def py_payment(
            principal: float = 10000.0,
            annual_rate: float = 0.06,
            periods: int = 12,
            freq: PyFreq = PyFreq.MONTHLY,
        ) -> float:
            r = (annual_rate / freq.value) / int(PyComp.ANNUAL)
            acc = sum(principal * r / ((1.0 + r) ** (k + 1)) for k in range(periods))
            geom_adj = math.hypot(math.cos(math.radians(30.0)), math.log10(10.0)) * math.copysign(1.0, principal)
            return round(acc + geom_adj, 4)

        cert, fcode, _, n_val, _, max_err, _ = verify_sobol_fidelity(oracle, g, py_payment, n_samples=16)
        assert cert is True
        assert fcode is None
        assert n_val >= 8
        assert max_err is not None and max_err <= 1e-12

    def test_smart_nominal_avoids_poles_unit_guards_and_fractional_power_complex_domain(self, tmp_path: Path) -> None:
        pkg = tmp_path / "guards_pkg"
        pkg.mkdir()
        (pkg / "aux_mod.py").write_text("C_FLOW = 1.25\n", encoding="utf-8")
        (pkg / "models.py").write_text(
            "from math import log\n"
            "from .aux_mod import C_FLOW\n\n"
            "def bounded_prob_ratio(p: float, k: float) -> float:\n"
            "    if p <= 0.0 or p >= 1.0:\n"
            "        raise ValueError('p must lie strictly in (0, 1)')\n"
            "    if k == 1.0 or k <= 0.0:\n"
            "        raise ValueError('k == 1 pole')\n"
            "    return log(1.0 / (1.0 - p)) / (k - 1.0)\n\n"
            "def pipeline_gas_flow(P1: float, P2: float, L: float = 10.0) -> float:\n"
            "    exponent = 0.5394\n"
            "    return C_FLOW * ((P1**2 - P2**2) / L) ** exponent\n",
            encoding="utf-8",
        )

        adapter = GenericPackageAdapter(str(pkg))
        oracle = ActorDBOracle(allow_auto_discovery=False)

        g1 = adapter._compile_submodel_graph("bounded_prob_ratio")
        assert 0.0 < g1.nodes["p"].current_value < 1.0
        assert abs(g1.nodes["k"].current_value - 1.0) > 0.05

        g2 = adapter._compile_submodel_graph("pipeline_gas_flow")
        assert g2.nodes["P1"].current_value > g2.nodes["P2"].current_value * 2.0

        def py_pipe(P1: float, P2: float, L: float = 10.0) -> float:
            return 1.25 * ((P1**2 - P2**2) / L) ** 0.5394

        cert, fcode, _, n_val, _, max_err, _ = verify_sobol_fidelity(oracle, g2, py_pipe, n_samples=16)
        assert cert is True, f"Expected real-domain Sobol certification, got {fcode}"
        assert n_val >= 8
        assert max_err is not None and max_err <= 1e-12

    def test_oracle_resolves_non_root_public_functions_via_pkg_colon_fn(self, tmp_path: Path) -> None:
        pkg = tmp_path / "layered_pkg"
        pkg.mkdir()
        (pkg / "low_level.py").write_text(
            "def reynolds_number(rho: float = 1000.0, v: float = 2.0, d: float = 0.1, mu: float = 0.001) -> float:\n"
            "    return rho * v * d / mu\n",
            encoding="utf-8",
        )
        (pkg / "high_level.py").write_text(
            "from .low_level import reynolds_number\n\n"
            "def laminar_head_loss(rho: float = 1000.0, v: float = 2.0, d: float = 0.1, mu: float = 0.001) -> float:\n"
            "    re = reynolds_number(rho, v, d, mu)\n"
            "    return (64.0 / re) * (v ** 2)\n",
            encoding="utf-8",
        )

        adapter = GenericPackageAdapter(str(pkg))
        # Root discovery remains coherent: only the top-level caller is in `list_submodels()`
        assert adapter.list_submodels() == ["laminar_head_loss"]
        assert adapter.has_submodel("reynolds_number") is True
        assert adapter.has_submodel("nonexistent_fn") is False

        oracle = ActorDBOracle(allow_auto_discovery=False)
        # Non-root public function resolves cleanly via `pkg:fn_name`
        tr_helper = oracle.trace(source_path=f"{pkg}:reynolds_number")
        assert tr_helper["status"] == "OK"
        assert tr_helper["seal"] == "PROVEN"
        assert tr_helper["nominal_target_value"] == pytest.approx(200000.0)

        # Invalid submodel still returns structured `INVALID_SUBMODEL`
        tr_bad = oracle.trace(source_path=f"{pkg}:nonexistent_fn")
        assert tr_bad["status"] == "ERROR"
        assert tr_bad["error_code"] == "INVALID_SUBMODEL"

    def test_layer_b_rejects_sympy_singletons_cancellation_and_undef_functions(self) -> None:
        """Unbound `E`, `I`, `EulerGamma`, `oo`, `nan`, `x + R - R`, and `foo(x)` must NEVER receive PROVEN/OK."""
        oracle = ActorDBOracle(allow_auto_discovery=False)
        for bad_expr in (
            "E * strain",
            "I**2 * strain",
            "EulerGamma + strain",
            "oo * strain",
            "nan + strain",
            "strain + R - R",
            "foo(strain)",
        ):
            g = CausalGraph(
                system_id="adversarial_sym_leak",
                metadata={"fidelity_report": {"verified": True, "unverified_nodes": []}},
            )
            g.add_node(_make_node("strain", "exogenous", val=2.0))
            g.add_node(_make_node("stress", "target", val=0.0, symbolic_expr=bad_expr))
            g.add_edge(Edge(source="strain", target="stress", type="exact_code"))

            for res in (
                oracle.trace(graph_data=g, target_id="stress"),
                oracle.do(interventions={"strain": 3.0}, target_id="stress", graph_data=g),
                oracle.prove(invariant_expr="stress > -1e9", domain_bounds={"strain": [1.0, 5.0]}, graph_data=g),
                oracle.prove(graph_data=g),
            ):
                assert res["status"] == "ERROR", f"Leaked {bad_expr}: {res}"
                assert res["error_code"] == "UNBOUND_SYMBOLIC_IDENTIFIER"
                assert res["seal"] == "UNSUPPORTED"

        # Conversely, when `E` IS an explicit node in `graph.nodes`, Hooke's law `E * strain` works and proves cleanly!
        g_hooke = CausalGraph(
            system_id="valid_hooke_E",
            metadata={"fidelity_report": {"verified": True, "unverified_nodes": []}},
        )
        g_hooke.add_node(_make_node("E", "exogenous", val=200.0))
        g_hooke.add_node(_make_node("strain", "control", val=0.5))
        g_hooke.add_node(_make_node("stress", "target", val=100.0, symbolic_expr="E * strain"))
        g_hooke.add_edge(Edge(source="E", target="stress", type="exact_code"))
        g_hooke.add_edge(Edge(source="strain", target="stress", type="exact_code"))

        do_ok = oracle.do(interventions={"strain": 0.25}, target_id="stress", graph_data=g_hooke)
        assert do_ok["status"] == "OK" and do_ok["seal"] == "PROVEN"
        assert do_ok["intervened_target_value"] == pytest.approx(50.0)

    def test_fractional_float_exponents_trace_and_prove_without_rational_gcd_hang(self) -> None:
        g = CausalGraph(
            system_id="fractional_pow_drag",
            metadata={"fidelity_report": {"verified": True, "unverified_nodes": []}},
        )
        g.add_node(_make_node("Re", "exogenous", val=100.0))
        g.add_node(
            _make_node(
                "Cd",
                "target",
                val=(2.49 / 100.0**0.328 + 0.34 * 100.0**0.067) ** 3.18,
                symbolic_expr="(2.49 / Re**0.328 + 0.34 * Re**0.067)**3.18",
            )
        )
        g.add_edge(Edge(source="Re", target="Cd", type="exact_code"))

        oracle = ActorDBOracle(allow_auto_discovery=False)
        t0 = time.perf_counter()
        tr = oracle.trace(graph_data=g, target_id="Cd", source_id="Re")
        prv = oracle.prove(invariant_expr="Cd > 0", domain_bounds={"Re": [10.0, 500.0]}, graph_data=g)
        elapsed = time.perf_counter() - t0
        assert tr["status"] == "OK" and tr["seal"] == "PROVEN"
        assert prv["status"] in ("PROVEN", "SAMPLED_VERIFIED")
        assert elapsed < 2.0, f"Expected sub-2s execution without rational GCD blowup, took {elapsed:.2f}s"

    def test_horner_piecewise_zero_cancellation_trace_without_evalf_hang(self) -> None:
        code = (
            "def horner_loss(a: float = 1.0, b: float = 1.0) -> float:\n"
            "    t = 0.5 * (b - a)\n"
            "    ratio = t / a\n"
            "    if ratio > 0.3:\n"
            "        return 0.23\n"
            "    x = -1.0 + 6.66666666666667 * ratio\n"
            "    acc = (-4.754 + 12.445 * ratio) * x - 4.815\n"
            "    for c in (10.49, 1.40, -14.03, 6.57, 7.85, -8.04, -1.15, 4.14, -0.79, -1.10, 0.32, 0.36, -0.26, 0.29):\n"
            "        acc = acc * x + c\n"
            "    return acc\n"
        )
        oracle = ActorDBOracle(allow_auto_discovery=False)
        t0 = time.perf_counter()
        tr = oracle.trace(source_path=code, source_id="a")
        elapsed = time.perf_counter() - t0
        assert tr["status"] == "OK"
        assert elapsed < 2.5, f"Expected fast DAG float substitution without mpf cancellation blowup, took {elapsed:.2f}s"

    def test_vacuous_blackbox_domain_failure_never_receives_sampled_verified_seal(self) -> None:
        g = CausalGraph(
            system_id="vacuous_bb_domain",
            metadata={"fidelity_report": {"verified": True, "unverified_nodes": []}},
        )
        g.add_node(_make_node("x", "exogenous", val=1.0))
        g.add_node(_make_node("y", "target", val=1.0, symbolic_expr=None))
        g.add_edge(Edge(source="x", target="y", type="empirical_data"))

        def _always_nan(xv: float) -> float:
            return float("nan")

        g._blackbox_callables = {"y": (["x"], _always_nan)}  # type: ignore[attr-defined]
        oracle = ActorDBOracle(allow_auto_discovery=False)
        res_pos = oracle.prove(invariant_expr="y >= 0", domain_bounds={"x": [0.5, 2.0]}, graph_data=g)
        res_neg = oracle.prove(invariant_expr="y < -100", domain_bounds={"x": [0.5, 2.0]}, graph_data=g)
        assert res_pos["status"] == "UNSUPPORTED" and res_pos["seal"] == "UNSUPPORTED" and not res_pos["is_valid"]
        assert res_neg["status"] == "UNSUPPORTED" and res_neg["seal"] == "UNSUPPORTED" and not res_neg["is_valid"]

    def test_explicit_submodule_file_hint_disambiguates_shadowed_functions_and_csv_data_packages(
        self, tmp_path: Path
    ) -> None:
        pkg = tmp_path / "shadow_csv_pkg"
        (pkg / "sub").mkdir(parents=True)
        (pkg / "data").mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "sub" / "__init__.py").write_text("", encoding="utf-8")
        # Bundled reference CSV data inside a structured Python package must NOT block `pkg:fn_name` resolution
        (pkg / "data" / "table.csv").write_text("k,v\n1,2\n", encoding="utf-8")
        (pkg / "mod_a.py").write_text(
            "def calc(x: float = 2.0) -> float:\n"
            "    acc = 0.0\n"
            "    for _ in range(10):\n"
            "        acc += x\n"
            "    return acc\n",
            encoding="utf-8",
        )
        (pkg / "sub" / "mod_b.py").write_text(
            "def calc(x: float = 2.0) -> float:\n"
            "    acc = 0.0\n"
            "    for _ in range(250):\n"
            "        acc += x\n"
            "    return acc\n",
            encoding="utf-8",
        )

        oracle = ActorDBOracle(allow_auto_discovery=False)
        res_root = oracle.do(source_path=f"{pkg}:calc", interventions={"x": 3.0}, target_id="calc")
        res_a = oracle.do(source_path=f"{pkg}/mod_a.py:calc", interventions={"x": 3.0}, target_id="calc")
        res_b = oracle.do(source_path=f"{pkg}/sub/mod_b.py:calc", interventions={"x": 3.0}, target_id="calc")

        assert res_root["status"] == "OK" and res_root["intervened_target_value"] == pytest.approx(30.0)
        assert res_a["status"] == "OK" and res_a["intervened_target_value"] == pytest.approx(30.0)
        assert res_b["status"] == "OK" and res_b["intervened_target_value"] == pytest.approx(750.0)

    def test_recursive_closure_terminates_at_call_depth_limit_without_recursion_error(self, tmp_path: Path) -> None:
        pkg = tmp_path / "rec_closure_pkg"
        pkg.mkdir()
        (pkg / "core.py").write_text(
            "def DivergentRec(x: float = 1.0) -> float:\n"
            "    def bounce(k: int) -> float:\n"
            "        return bounce(k + 1)\n"
            "    return bounce(0) + x\n",
            encoding="utf-8",
        )
        adapter = GenericPackageAdapter(str(pkg))
        with pytest.raises(UnsupportedSimulationConstructError, match="maximum helper call depth"):
            adapter._compile_submodel_graph("DivergentRec")

    def test_static_range_comprehension_lambda_helper_and_many_optional_none_params(self, tmp_path: Path) -> None:
        pkg = tmp_path / "table_lambda_pkg"
        pkg.mkdir()
        (pkg / "tables.py").write_text(
            "VALID_MODES = frozenset(['std', 'alt'])\n"
            "ERR_MSG = f'Unsupported mode; expected {VALID_MODES}'\n"
            "GRID = [0.25, 0.5] + [float(v) for v in range(1, 6)]\n"
            "scale_pair = lambda a, b: a * b + GRID[2]\n\n"
            "def multi_opt_solver(\n"
            "    x: float,\n"
            "    o1: float | None = None,\n"
            "    o2: float | None = None,\n"
            "    o3: float | None = None,\n"
            "    o4: float | None = None,\n"
            "    o5: float | None = None,\n"
            "    o6: float | None = None,\n"
            "    o7: float | None = None,\n"
            "    mode: str = 'std',\n"
            ") -> float:\n"
            "    if mode not in VALID_MODES:\n"
            "        raise ValueError(ERR_MSG)\n"
            "    # Requires only the trailing pair (o6, o7) active while o1..o5 stay None\n"
            "    if any(v is not None for v in (o1, o2, o3, o4, o5)) or o6 is None or o7 is None:\n"
            "        raise ValueError('Must provide only o6 and o7')\n"
            "    return scale_pair(x, o6) + o7\n",
            encoding="utf-8",
        )
        adapter = GenericPackageAdapter(str(pkg))
        oracle = ActorDBOracle(allow_auto_discovery=False)
        g = adapter._compile_submodel_graph("multi_opt_solver")
        assert set(g.nodes.keys()) == {"x", "o6", "o7", "multi_opt_solver"}
        do_res = oracle.do(interventions={"x": 2.0, "o6": 3.0, "o7": 4.0}, target_id="multi_opt_solver", graph_data=g)
        assert do_res["status"] == "OK"
        # scale_pair(2.0, 3.0) + 4.0 = (2*3 + 1.0) + 4.0 = 11.0
        assert do_res["intervened_target_value"] == pytest.approx(11.0)


def test_saved_e1_v0_and_v1_reports_and_zero_divergence_invariant() -> None:
    v0_json = DEFAULT_RESULTS_DIR / "e1_coverage_v0.json"
    v1_json = DEFAULT_RESULTS_DIR / "e1_coverage_v1.json"
    v1_md = DEFAULT_RESULTS_DIR / "e1_coverage_v1.md"

    assert v0_json.is_file()
    assert v1_json.is_file()
    assert v1_md.is_file()

    ok_v0, errs_v0 = verify_saved_report(v0_json)
    assert ok_v0, f"v0 report verification failed: {errs_v0}"
    ok_v1, errs_v1 = verify_saved_report(v1_json)
    assert ok_v1, f"v1 report verification failed: {errs_v1}"

    v0_data = json.loads(v0_json.read_text(encoding="utf-8"))
    v1_data = json.loads(v1_json.read_text(encoding="utf-8"))

    # Mandatory soundness invariant: ZERO numerical divergences in v1!
    assert v1_data["aggregate"]["numerical_divergence_count"] == 0
    assert "baseline_comparison" in v1_data

    # Strict v0 -> v1 progression across all 4 frozen packages
    v0_by_pkg = {p["pkg_id"]: p["cov_verified"] for p in v0_data["packages"]}
    v1_by_pkg = {p["pkg_id"]: p["cov_verified"] for p in v1_data["packages"]}
    for pid in ("amortization", "stockpyl", "episia", "fluids"):
        assert v1_by_pkg[pid] > v0_by_pkg[pid], f"Expected Cov improvement on {pid}"
    assert v1_data["aggregate"]["cov_micro"] >= 0.60
    assert v1_data["aggregate"]["cov_micro"] > v0_data["aggregate"]["cov_micro"]
    assert v1_data["aggregate"]["cov_macro"] > v0_data["aggregate"]["cov_macro"]
