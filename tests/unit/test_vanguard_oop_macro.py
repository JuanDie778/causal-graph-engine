"""Unit & soundness tests for Vanguard v2 generic OOP ingestion and macro-coverage compiler primitives.

Covers:
1. `@dataclass` inheritance, nested value-objects, and `@property` compilation (`L0_L1_SYMBOLIC` & `L2_SAFE_AST_SIMULATION`).
2. `NamedTuple` + bounded `yield` generator row-stream compilation and exact projection.
3. Fixed-arity numeric `tuple` multi-output projection (preserving `FIDELITY_NON_SCALAR_RETURN` when unprojected).
4. Pure OOP `ClassName.method` ingestion (`@staticmethod`, `@classmethod`, `@property`, instance methods, `super()`, `**kwargs`)
   routed end-to-end through `RepositoryCausalEngine` / `ActorDBOracle` (`pkg:ClassName.method`) and Sobol-verified (`<= 1e-6`).
5. Transitive discrete integer parameter inference (`[x] * n`, integer-keyed lookup dicts, non-zero discrete poles)
   and sequential `=None` guard subset resolution.
6. Saved `e1_coverage_v2.json` report invariants (`cov_macro >= 0.60`, zero numerical divergences across top-level & OOP).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from benchmark.field_bench.coverage_probe import (
    DEFAULT_RESULTS_DIR,
    verify_oop_sobol_fidelity,
    verify_saved_report,
    verify_sobol_fidelity,
)
from cge.ingest_adapters import RepositoryCausalEngine
from cge.ingest_adapters.generic_adapter import GenericPackageAdapter
from cge.mcp.oracle import ActorDBOracle


def _load_tmp_module(mod_name: str, py_file: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(py_file))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dataclass_nested_return_and_tuple_projection_symbolic_and_l2(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "quant_vo_pkg"
    pkg_dir.mkdir()
    mod_file = pkg_dir / "metrics.py"
    mod_file.write_text(
        '''from dataclasses import dataclass
import math


@dataclass
class IntervalBox:
    lower: float
    upper: float

    @property
    def width(self) -> float:
        return self.upper - self.lower


@dataclass
class EstimateSummary:
    ratio: float
    ci: IntervalBox
    conf_level: float = 0.95


def compute_summary(exposed_cases: float, exposed_total: float, unexposed_cases: float, unexposed_total: float, z_val: float = 1.96) -> EstimateSummary:
    if exposed_cases <= 0 or unexposed_cases <= 0:
        raise ValueError("counts must be positive")
    if exposed_cases >= exposed_total or unexposed_cases >= unexposed_total:
        raise ValueError("cases must be strictly less than totals")
    r1 = exposed_cases / exposed_total
    r0 = unexposed_cases / unexposed_total
    rr = r1 / r0
    se = math.sqrt((1.0 - r1) / exposed_cases + (1.0 - r0) / unexposed_cases)
    lo = math.exp(math.log(rr) - z_val * se)
    hi = math.exp(math.log(rr) + z_val * se)
    return EstimateSummary(ratio=rr, ci=IntervalBox(lower=lo, upper=hi))


def optimal_pair(demand: float, setup_cost: float, holding_cost: float) -> tuple[float, float]:
    if demand <= 0 or setup_cost <= 0 or holding_cost <= 0:
        raise ValueError("inputs must be positive")
    q_star = math.sqrt(2.0 * demand * setup_cost / holding_cost)
    total_cost = math.sqrt(2.0 * demand * setup_cost * holding_cost)
    return q_star, total_cost
''',
        encoding="utf-8",
    )

    mod = _load_tmp_module("tmp_quant_vo_metrics", mod_file)
    adapter = GenericPackageAdapter(str(pkg_dir))
    oracle = ActorDBOracle(allow_auto_discovery=True)

    g_sum = adapter.build_causal_graph(submodel="compute_summary")
    assert g_sum.metadata["compilation_tier"] == "L0_L1_SYMBOLIC"
    assert g_sum.metadata["target_return_projection"] == {"kind": "attr_path", "attrs": ["ratio"]}
    assert "ci__lower" in g_sum.nodes and "ci__upper" in g_sum.nodes
    cert_s, f_code_s, f_det_s, n_val_s, _, max_err_s, seal_s = verify_sobol_fidelity(
        oracle, g_sum, mod.compute_summary, n_samples=32
    )
    assert cert_s, f"Expected compute_summary certified, got {f_code_s}: {f_det_s}"
    assert seal_s == "PROVEN"
    assert n_val_s >= 16
    assert max_err_s is not None and max_err_s <= 1e-12

    g_tup = adapter.build_causal_graph(submodel="optimal_pair")
    assert g_tup.metadata["compilation_tier"] == "L0_L1_SYMBOLIC"
    assert g_tup.metadata["target_return_projection"] == {"kind": "tuple_index", "index": 0, "tuple_len": 2}
    cert_t, f_code_t, f_det_t, n_val_t, _, max_err_t, seal_t = verify_sobol_fidelity(
        oracle, g_tup, mod.optimal_pair, n_samples=32
    )
    assert cert_t, f"Expected optimal_pair certified, got {f_code_t}: {f_det_t}"
    assert seal_t == "PROVEN"
    assert n_val_t >= 16
    assert max_err_t is not None and max_err_t <= 1e-12


def test_namedtuple_bounded_generator_and_discrete_table_lookup(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "stream_pkg"
    pkg_dir.mkdir()
    mod_file = pkg_dir / "schedule.py"
    mod_file.write_text(
        '''from typing import Iterator, NamedTuple


class PaymentRow(NamedTuple):
    step: int
    payment: float
    interest: float
    balance: float


GAUGE_THICKNESS = {1: 0.007, 2: 0.0065, 3: 0.006, 4: 0.0055, 5: 0.005}


def payment_stream(principal: float, rate: float, periods: int) -> Iterator[PaymentRow]:
    if principal <= 0 or rate <= 0 or periods <= 0:
        raise ValueError("positive inputs required")
    pmt = principal * rate / (1.0 - (1.0 + rate) ** (-periods))
    bal = principal
    for idx in range(1, periods + 1):
        intr = bal * rate
        prin_part = pmt - intr
        bal -= prin_part
        yield PaymentRow(idx, pmt, intr, max(0.0, bal))


def wall_stress(pressure: float, diameter: float, gauge: float) -> float:
    if gauge not in GAUGE_THICKNESS:
        raise ValueError("unknown gauge code")
    t_wall = GAUGE_THICKNESS[gauge]
    return pressure * diameter / (2.0 * t_wall)


def horizon_buffer_sum(base_demand: float, num_steps: float) -> float:
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    arr = [base_demand] * num_steps
    acc = 0.0
    for idx, val in enumerate(arr):
        acc += val * (1.0 + 0.05 * idx)
    return acc
''',
        encoding="utf-8",
    )

    mod = _load_tmp_module("tmp_stream_schedule", mod_file)
    adapter = GenericPackageAdapter(str(pkg_dir))
    oracle = ActorDBOracle(allow_auto_discovery=True)

    g_gen = adapter.build_causal_graph(submodel="payment_stream")
    assert g_gen.metadata["compilation_tier"] == "L2_SAFE_AST_SIMULATION"
    assert g_gen.metadata["target_return_projection"]["kind"] == "generator_attr_sum"
    cert_g, f_code_g, f_det_g, n_val_g, _, max_err_g, seal_g = verify_sobol_fidelity(
        oracle, g_gen, mod.payment_stream, n_samples=32
    )
    assert cert_g, f"Expected payment_stream certified, got {f_code_g}: {f_det_g}"
    assert seal_g == "SAMPLED_VERIFIED"
    assert n_val_g >= 16
    assert max_err_g is not None and max_err_g <= 1e-12

    g_gauge = adapter.build_causal_graph(submodel="wall_stress")
    assert g_gauge.nodes["gauge"].data_type == "discrete"
    assert g_gauge.nodes["gauge"].bounds == {"min": 1.0, "max": 5.0}
    cert_w, f_code_w, f_det_w, n_val_w, _, max_err_w, _ = verify_sobol_fidelity(
        oracle, g_gauge, mod.wall_stress, n_samples=32
    )
    assert cert_w, f"Expected wall_stress certified, got {f_code_w}: {f_det_w}"
    assert n_val_w >= 16
    assert max_err_w is not None and max_err_w <= 1e-12

    g_hor = adapter.build_causal_graph(submodel="horizon_buffer_sum")
    assert g_hor.nodes["num_steps"].data_type == "discrete"
    cert_h, f_code_h, f_det_h, _, _, max_err_h, _ = verify_sobol_fidelity(
        oracle, g_hor, mod.horizon_buffer_sum, n_samples=32
    )
    assert cert_h, f"Expected horizon_buffer_sum certified, got {f_code_h}: {f_det_h}"
    assert max_err_h is not None and max_err_h <= 1e-12


def test_pure_oop_class_methods_and_oracle_routing(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "oop_physics_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "constants.py").write_text("STD_ATM: float = 101325.0\n", encoding="utf-8")
    mod_file = pkg_dir / "vessels.py"
    mod_file.write_text(
        '''from dataclasses import dataclass
import math


class BaseVessel:
    GRAVITY = 9.80665

    def __init__(self, radius: float, density: float = 1000.0) -> None:
        if radius <= 0 or density <= 0:
            raise ValueError("radius and density must be positive")
        self.radius = radius
        self.density = density

    @property
    def cross_area(self) -> float:
        return math.pi * (self.radius ** 2)


class CylindricalTank(BaseVessel):
    def __init__(self, radius: float, height: float, density: float = 1000.0) -> None:
        super().__init__(radius=radius, density=density)
        if height <= 0:
            raise ValueError("height must be positive")
        self.height = height

    @property
    def hydrostatic_bottom_pressure(self) -> float:
        return self.density * self.GRAVITY * self.height

    def liquid_mass(self, fill_fraction: float = 0.8) -> float:
        if fill_fraction <= 0 or fill_fraction > 1.0:
            raise ValueError("fill_fraction in (0, 1]")
        return self.cross_area * self.height * fill_fraction * self.density

    @staticmethod
    def reynolds_number(velocity: float, diameter: float, kinematic_viscosity: float) -> float:
        if kinematic_viscosity <= 0 or diameter <= 0 or velocity <= 0:
            raise ValueError("positive inputs required")
        return velocity * diameter / kinematic_viscosity

    @classmethod
    def from_diameter_volume(cls, diameter: float, height: float) -> float:
        inst = cls(radius=0.5 * diameter, height=height)
        return inst.cross_area * inst.height


@dataclass
class InventoryPolicy:
    demand_rate: float
    order_cost: float
    holding_cost: float

    def optimal_batch(self) -> float:
        return math.sqrt(2.0 * self.demand_rate * self.order_cost / self.holding_cost)
''',
        encoding="utf-8",
    )

    mod = _load_tmp_module("tmp_oop_vessels", mod_file)
    adapter = GenericPackageAdapter(str(pkg_dir))
    oop_subs = adapter.list_oop_submodels()
    assert "CylindricalTank.hydrostatic_bottom_pressure" in oop_subs
    assert "CylindricalTank.liquid_mass" in oop_subs
    assert "CylindricalTank.reynolds_number" in oop_subs
    assert "CylindricalTank.from_diameter_volume" in oop_subs
    assert "InventoryPolicy.optimal_batch" in oop_subs

    oracle = ActorDBOracle(allow_auto_discovery=True)

    for cls_name, m_name in [
        ("CylindricalTank", "hydrostatic_bottom_pressure"),
        ("CylindricalTank", "liquid_mass"),
        ("CylindricalTank", "reynolds_number"),
        ("CylindricalTank", "from_diameter_volume"),
        ("InventoryPolicy", "optimal_batch"),
    ]:
        sub_id = f"{cls_name}.{m_name}"
        g_oop = adapter.build_causal_graph(submodel=sub_id)
        orig_cls = getattr(mod, cls_name)
        cert, f_code, f_det, n_val, _, max_err, _ = verify_oop_sobol_fidelity(
            oracle, g_oop, orig_cls, n_samples=32
        )
        assert cert, f"Expected OOP submodel {sub_id} certified, got {f_code}: {f_det}"
        assert n_val >= 16
        assert max_err is not None and max_err <= 1e-12

    # End-to-end URI routing `generic://<path>:ClassName.method` and relative `dir:ClassName.method`
    uri = f"generic://{pkg_dir}:InventoryPolicy.optimal_batch"
    resolved_info = RepositoryCausalEngine().resolve_adapter_source(uri)
    assert resolved_info is not None
    assert resolved_info["explicit_submodel"] == "InventoryPolicy.optimal_batch"

    rel_engine = RepositoryCausalEngine(workspace_root=str(tmp_path))
    rel_info = rel_engine.resolve_adapter_source("oop_physics_pkg:InventoryPolicy.optimal_batch")
    assert rel_info is not None
    assert rel_info["explicit_submodel"] == "InventoryPolicy.optimal_batch"

    do_res = oracle.do(
        source_path=uri,
        interventions={"demand_rate": 200.0, "order_cost": 50.0, "holding_cost": 8.0},
        target_id="optimal_batch",
    )
    assert do_res["status"] == "OK"
    assert do_res["intervened_target_value"] == pytest.approx(50.0)


def test_sequential_none_guards_discover_feasible_subset(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "none_guard_pkg"
    pkg_dir.mkdir()
    mod_file = pkg_dir / "power.py"
    mod_file.write_text(
        '''import math


def sample_size_alt(p0: float = None, rr: float = None, p1: float = None, alpha: float = 0.05) -> float:
    if p0 is None:
        raise ValueError("p0 is required")
    if rr is None and p1 is None:
        raise ValueError("Provide either rr or p1")
    if rr is not None and p1 is not None:
        raise ValueError("Provide only one of rr or p1")
    if not (0.0 < p0 < 1.0) or not (0.0 < alpha < 0.5):
        raise ValueError("invalid probability")
    eff_p1 = min(0.99, p0 * rr) if rr is not None else p1
    if not (0.0 < eff_p1 < 1.0) or abs(eff_p1 - p0) < 1e-4:
        raise ValueError("invalid eff_p1")
    return (p0 * (1.0 - p0) + eff_p1 * (1.0 - eff_p1)) / ((eff_p1 - p0) ** 2 * alpha)
''',
        encoding="utf-8",
    )

    mod = _load_tmp_module("tmp_none_guard_power", mod_file)
    adapter = GenericPackageAdapter(str(pkg_dir))
    oracle = ActorDBOracle(allow_auto_discovery=True)
    g = adapter.build_causal_graph(submodel="sample_size_alt")
    assert "p0" in g.nodes
    assert ("rr" in g.nodes) ^ ("p1" in g.nodes)
    cert, f_code, f_det, n_val, _, max_err, _ = verify_sobol_fidelity(
        oracle, g, mod.sample_size_alt, n_samples=32
    )
    assert cert, f"Expected sample_size_alt certified, got {f_code}: {f_det}"
    assert n_val >= 8
    assert max_err is not None and max_err <= 1e-12


def test_saved_e1_v2_report_meets_go_criteria() -> None:
    v2_path = DEFAULT_RESULTS_DIR / "e1_coverage_v2.json"
    if not v2_path.is_file():
        pytest.skip("e1_coverage_v2.json not yet generated")

    ok, errs = verify_saved_report(v2_path)
    assert ok, f"e1_coverage_v2.json failed verification: {errs}"

    data = json.loads(v2_path.read_text(encoding="utf-8"))
    agg = data["aggregate"]
    assert agg["total_quantitative_entrypoints"] == 1026
    assert agg["cov_macro"] >= 0.60, f"Expected Cov_macro >= 60%, got {agg['cov_macro']}"
    assert agg["cov_micro"] >= 0.60, f"Expected Cov_micro >= 60%, got {agg['cov_micro']}"
    assert agg["numerical_divergence_count"] == 0

    oop_audit = data.get("oop_audit")
    assert isinstance(oop_audit, dict), "Expected oop_audit block in e1_coverage_v2.json"
    assert oop_audit["total_oop_public_methods"] == 432
    assert oop_audit["total_certified"] > 0
    assert oop_audit["numerical_divergence_count"] == 0
