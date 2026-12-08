"""Offline unit and integration test suite for Field Bench Phase F3.5 (A1 Generic Hardening).

Covers all 4 generic bottlenecks addressed in F3.5 without inspecting sealed tasks
or introducing package/function-specific rules:
1. Generic dotted-module resolution (`pkg.mod:fn`, `pkg.mod:Class.method`, `pkg.mod.fn`)
   in `RepositoryCausalEngine` and `resolve_jailed_mcp_source_path`, plus manifest
   stop-boundary protection (`pyproject.toml` / `setup.py` / `setup.cfg`) and sandbox jailing.
2. Hybrid `L0/L1 + L2` intermediate-node decomposition (`_build_hybrid_ssa_l2_nodes`)
   with multi-point compile-time zero-divergence cross-check (`<= 1e-7`), yielding
   `seal == "PROVEN"` on Pearlian `cge_do` interventions that sever an intermediate
   `L2` node, and clean fallback to monolithic `L2` on non-scalar/boolean/reserved locals.
3. Transitive import-closure fast-path (`target_files` + `file_hint`) cutting cold load
   on large multi-module packages (`fluids/friction.py:one_phase_dP`) while preserving
   exact causal graph equivalence against full-package extraction.
4. Symmetric JSON Schema optional compaction (`compact_json_schema_optionals`), compact
   `SERVER_INSTRUCTIONS` & tool descriptions, and `graph_data` omission in `MCPStdioBridge`
   without altering `cge.mcp.server` public signatures (`>= 55%` A1 overhead reduction).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from benchmark.field_bench.agent_runner import build_system_prompt
from benchmark.field_bench.corpus_registry import FROZEN_CORPUS_BY_ID
from benchmark.field_bench.freeze_corpus import verify_corpus
from benchmark.field_bench.llm_clients import (
    AnthropicLLMClient,
    GeminiLLMClient,
    OpenAICompatibleLLMClient,
    compact_json_schema_optionals,
)
from benchmark.field_bench.sandbox import (
    SECURITY_SANDBOX_VIOLATION,
    ArmSessionToolbox,
    IsolatedRepoWorkspace,
    SandboxSecurityError,
    resolve_jailed_mcp_source_path,
)
from cge.ingest_adapters.engine import GENERIC_PACKAGE_REPO_ID, RepositoryCausalEngine
from cge.ingest_adapters.generic_adapter import GenericPackageAdapter
from cge.mcp import SERVER_INSTRUCTIONS, ActorDBOracle
from cge.mcp.server import create_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[2]
FIELD_BENCH_DIR = REPO_ROOT / "benchmark" / "field_bench"
REPOS_ROOT = FIELD_BENCH_DIR / "repos"
PRE_F3_5_GEMINI_OVERHEAD_CHARS = 8205


# =============================================================================
# 1. GENERIC DOTTED-MODULE RESOLUTION & MANIFEST STOP BOUNDARY
# =============================================================================


class TestDottedModuleResolutionAndManifestBoundary:
    @pytest.mark.parametrize(
        ("pkg_id", "dotted_selector", "expected_rel_file", "expected_submodel"),
        [
            ("fluids", "fluids.friction:one_phase_dP", "fluids/friction.py", "one_phase_dP"),
            (
                "amortization",
                "amortization.amount:calculate_amortization_amount",
                "amortization/amount.py",
                "calculate_amortization_amount",
            ),
            (
                "stockpyl",
                "stockpyl.eoq:economic_order_quantity",
                "src/stockpyl/eoq.py",
                "economic_order_quantity",
            ),
            (
                "episia",
                "episia.stats.contingency:Table2x2.risk_ratio",
                "src/episia/stats/contingency.py",
                "Table2x2.risk_ratio",
            ),
        ],
    )
    def test_dotted_module_resolution_across_flat_and_src_packages(
        self,
        tmp_path: Path,
        pkg_id: str,
        dotted_selector: str,
        expected_rel_file: str,
        expected_submodel: str,
    ) -> None:
        pkg_root = (REPOS_ROOT / pkg_id).resolve()
        eng = RepositoryCausalEngine(workspace_root=str(pkg_root))
        spec = eng.resolve_adapter_source(dotted_selector)
        assert spec is not None and "error_code" not in spec, f"Failed resolving {dotted_selector}: {spec}"
        assert spec["repo_id"] == GENERIC_PACKAGE_REPO_ID
        assert spec["repo_dir"] == pkg_root
        assert spec["file_hint"] == expected_rel_file
        assert spec["explicit_submodel"] == expected_submodel

        # Also verify pure dotted `pkg.mod.fn` / `pkg.mod.Class.method` without colon
        colonless_selector = dotted_selector.replace(":", ".")
        spec_colonless = eng.resolve_adapter_source(colonless_selector)
        assert spec_colonless is not None and "error_code" not in spec_colonless
        assert spec_colonless["repo_dir"] == pkg_root
        assert spec_colonless["file_hint"] == expected_rel_file
        assert spec_colonless["explicit_submodel"] == expected_submodel

        # Verify jailed sandbox resolution produces exact inside-workspace absolute path
        frozen_spec = FROZEN_CORPUS_BY_ID[pkg_id]
        with IsolatedRepoWorkspace(frozen_spec, arm="A1", temp_base_dir=tmp_path) as ws:
            assert ws.workspace_root is not None
            ws_root = ws.workspace_root.resolve()
            expected_abs = (ws_root / expected_rel_file).resolve()

            jailed = resolve_jailed_mcp_source_path(ws_root, dotted_selector)
            assert jailed == f"{expected_abs}:{expected_submodel}"

            jailed_colonless = resolve_jailed_mcp_source_path(ws_root, colonless_selector)
            assert jailed_colonless == f"{expected_abs}:{expected_submodel}"

            # Single-segment package root selector (`pkg:submodel`) works even in `src/` layout
            jailed_pkg = resolve_jailed_mcp_source_path(ws_root, f"{pkg_id}:{expected_submodel}")
            assert jailed_pkg is not None
            assert jailed_pkg.endswith(f":{expected_submodel}")

    def test_manifest_stop_boundary_prevents_climbing_into_multi_repo_parent(self, tmp_path: Path) -> None:
        # Parent folder deliberately looks like a Python package (has __init__.py + 2 .py files)
        multi_container = tmp_path / "multi_repos_parent"
        multi_container.mkdir()
        (multi_container / "__init__.py").write_text("", encoding="utf-8")
        (multi_container / "stray_a.py").write_text("def stray_a(x: float) -> float:\n    return x + 1.0\n", encoding="utf-8")
        (multi_container / "stray_b.py").write_text("def stray_b(x: float) -> float:\n    return x * 2.0\n", encoding="utf-8")

        # Child package has pyproject.toml manifest boundary
        sub_repo = multi_container / "isolated_pkg"
        pkg_src = sub_repo / "src" / "isolated_pkg"
        pkg_src.mkdir(parents=True)
        (sub_repo / "pyproject.toml").write_text("[project]\nname = 'isolated_pkg'\nversion = '0.1.0'\n", encoding="utf-8")
        (pkg_src / "__init__.py").write_text("", encoding="utf-8")
        (pkg_src / "alpha.py").write_text("def alpha_fn(x: float) -> float:\n    return 3.0 * x\n", encoding="utf-8")
        (pkg_src / "beta.py").write_text("def beta_fn(y: float) -> float:\n    return y + 5.0\n", encoding="utf-8")

        eng = RepositoryCausalEngine(workspace_root=str(tmp_path))
        spec = eng.resolve_adapter_source(f"{pkg_src / 'alpha.py'}:alpha_fn")
        assert spec is not None and "error_code" not in spec
        assert spec["repo_dir"] == sub_repo.resolve()
        assert spec["file_hint"] == "src/isolated_pkg/alpha.py"
        assert spec["repo_dir"] != multi_container.resolve()

    def test_dotted_jailing_preserves_all_security_blocks_and_extension_safety(self, tmp_path: Path) -> None:
        outside_file = tmp_path / "outside.py"
        outside_file.write_text("SECRET = 1\n", encoding="utf-8")

        with IsolatedRepoWorkspace(FROZEN_CORPUS_BY_ID["fluids"], arm="A1", temp_base_dir=tmp_path) as ws:
            assert ws.workspace_root is not None
            root = ws.workspace_root.resolve()

            for forbidden in (
                "../outside:fn",
                "../../cge/mcp/server.py",
                "adapter://golden_case",
                "adapter://supplychainpy_mini:eoq",
                "golden_case",
                "supplychainpy_mini:eoq",
                str(outside_file),
                "file:///etc/passwd",
                "def inline_fn(x):\n    return x * 2",
            ):
                with pytest.raises(SandboxSecurityError) as exc_info:
                    resolve_jailed_mcp_source_path(root, forbidden)
                assert exc_info.value.error_code == SECURITY_SANDBOX_VIOLATION

            # Missing `.py` / `.json` filenames must NOT be split into `<module>:py` or `<module>:json`
            missing_py = resolve_jailed_mcp_source_path(root, "fluids.py")
            assert missing_py == str((root / "fluids.py").resolve())
            assert ":py" not in (missing_py or "")

            # Symlink inside workspace escaping outside must still be blocked even via dotted lookup
            escape_mod = root / "fluids" / "escaped_mod.py"
            try:
                os.symlink(outside_file, escape_mod)
            except OSError:
                pass
            else:
                with pytest.raises(SandboxSecurityError) as exc_sym:
                    resolve_jailed_mcp_source_path(root, "fluids.escaped_mod:fn")
                assert exc_sym.value.error_code == SECURITY_SANDBOX_VIOLATION


# =============================================================================
# 2. HYBRID L0/L1 + L2 DECOMPOSITION & PEARLIAN cge_do SEAL == "PROVEN"
# =============================================================================


class TestHybridL0L1L2Decomposition:
    def test_synthetic_hybrid_package_intermediate_do_emits_proven(self, tmp_path: Path) -> None:
        pkg_dir = tmp_path / "synth_thermo"
        mod_dir = pkg_dir / "synth_thermo"
        mod_dir.mkdir(parents=True)
        (pkg_dir / "pyproject.toml").write_text("[project]\nname = 'synth_thermo'\nversion = '0.1.0'\n", encoding="utf-8")
        (mod_dir / "__init__.py").write_text("", encoding="utf-8")
        (mod_dir / "correlations.py").write_text(
            "import math\n\n"
            "def solve_nusselt_iterative(re_num: float, pr_num: float) -> float:\n"
            "    # Iterative fixed-point correlation (requires L2 safe AST loop execution)\n"
            "    nu = 0.023 * (re_num ** 0.8) * (pr_num ** 0.4)\n"
            "    for _ in range(8):\n"
            "        nu = 0.5 * (nu + 0.023 * (re_num ** 0.8) * (pr_num ** 0.4) * (1.0 + 0.01 / (1.0 + nu)))\n"
            "    return nu\n",
            encoding="utf-8",
        )
        (mod_dir / "exchanger.py").write_text(
            "from synth_thermo.correlations import solve_nusselt_iterative\n\n"
            "def heat_transfer_rate(\n"
            "    mass_flow: float = 2.5,\n"
            "    area: float = 0.5,\n"
            "    k_cond: float = 0.6,\n"
            "    mu_visc: float = 0.001,\n"
            "    prandtl: float = 7.0,\n"
            "    delta_t: float = 40.0,\n"
            ") -> float:\n"
            "    if mass_flow <= 0 or area <= 0 or mu_visc <= 0 or prandtl <= 0:\n"
            "        raise ValueError('Inputs must be positive')\n"
            "    vel = mass_flow / area\n"
            "    re_local = vel * area / mu_visc\n"
            "    nu_factor = solve_nusselt_iterative(re_local, prandtl)\n"
            "    h_coeff = nu_factor * k_cond / area\n"
            "    q_watt = h_coeff * area * delta_t\n"
            "    return q_watt\n",
            encoding="utf-8",
        )

        oracle = ActorDBOracle(default_source=str(pkg_dir), allow_auto_discovery=False)
        g, _, err = oracle.resolve_graph(source_path="synth_thermo.exchanger:heat_transfer_rate")
        assert err is None and g is not None
        assert (g.metadata or {}).get("extraction_tier") == "L0_L1_L2_HYBRID"
        for expected_actor in ("vel", "re_local", "nu_factor", "h_coeff", "q_watt"):
            assert expected_actor in g.nodes

        assert g.nodes["nu_factor"].symbolic_expr is None
        assert g.nodes["nu_factor"].fidelity.get("empirical_approximation") is True
        assert g.nodes["q_watt"].symbolic_expr is not None

        # Trace to full target includes L2 `nu_factor` -> SAMPLED_VERIFIED; trace to upstream `re_local` -> PROVEN
        tr_full = oracle.trace(source_path="synth_thermo.exchanger:heat_transfer_rate", target_id="q_watt")
        assert tr_full["status"] == "OK"
        assert tr_full["seal"] == "SAMPLED_VERIFIED"

        tr_up = oracle.trace(source_path="synth_thermo.exchanger:heat_transfer_rate", target_id="re_local")
        assert tr_up["status"] == "OK"
        assert tr_up["seal"] == "PROVEN"

        # Pearlian do(nu_factor=50.0) severs (re_local -> nu_factor, prandtl -> nu_factor) -> PROVEN!
        do_cut = oracle.do(
            source_path="synth_thermo.exchanger:heat_transfer_rate",
            interventions={"nu_factor": 50.0},
            context={"k_cond": 0.6, "area": 0.5, "delta_t": 40.0},
            target_id="heat_transfer_rate",  # function-name target alias resolves to `q_watt`
        )
        assert do_cut["status"] == "OK"
        assert do_cut["seal"] == "PROVEN"
        assert do_cut["target_id"] == "q_watt"
        assert do_cut["intervened_target_value"] == pytest.approx(50.0 * 0.6 * 40.0, rel=1e-9)
        severed_sources = {e["source"] for e in do_cut["mutilated_edges"] if e["target"] == "nu_factor"}
        assert severed_sources == {"re_local", "prandtl"}

    def test_fluids_one_phase_dp_hybrid_nodes_and_proven_counterfactual_do(self) -> None:
        fluids_root = REPOS_ROOT / "fluids"
        oracle = ActorDBOracle(default_source=str(fluids_root), allow_auto_discovery=False)

        g, _, err = oracle.resolve_graph(source_path="fluids.friction:one_phase_dP")
        assert err is None and g is not None
        assert (g.metadata or {}).get("extraction_tier") == "L0_L1_L2_HYBRID"
        for node_id in ("D2", "V", "Re", "fd", "dP"):
            assert node_id in g.nodes, f"Missing intermediate/output node {node_id!r} in {list(g.nodes)}"

        ctx = {
            "m": 12.0,
            "rho": 998.0,
            "mu": 0.001,
            "D": 0.1,
            "roughness": 0.0001,
            "L": 50.0,
        }

        # Execute real Python reference from frozen fluids repo without writing bytecode
        sys_path_added = str(fluids_root) not in sys.path
        if sys_path_added:
            sys.path.insert(0, str(fluids_root))
        try:
            import fluids.friction as fl_friction

            real_obs = float(fl_friction.one_phase_dP(**ctx))
        finally:
            if sys_path_added:
                sys.path.remove(str(fluids_root))

        assert real_obs == pytest.approx(12518.799335, rel=1e-7)

        for requested_target in ("one_phase_dP", "dP", None):
            res = oracle.do(
                source_path="fluids.friction:one_phase_dP",
                interventions={"fd": 0.035},
                context=ctx,
                target_id=requested_target,
            )
            assert res["status"] == "OK", res
            assert res["seal"] == "PROVEN"
            assert res["baseline_target_value"] == pytest.approx(real_obs, rel=1e-7)
            assert res["intervened_target_value"] == pytest.approx(20467.285193, rel=1e-7)
            severed = {(e["source"], e["target"]) for e in res["mutilated_edges"]}
            assert ("Re", "fd") in severed
            assert ("roughness", "fd") in severed
            assert ("D", "fd") in severed

    def test_hybrid_negative_cases_fallback_cleanly_to_monolithic_l2(self, tmp_path: Path) -> None:
        pkg_dir = tmp_path / "fallback_pkg"
        pkg_dir.mkdir()
        (pkg_dir / "pyproject.toml").write_text("[project]\nname = 'fallback_pkg'\nversion = '0.1.0'\n", encoding="utf-8")
        (pkg_dir / "helpers.py").write_text(
            "def non_scalar_pair(x: float):\n"
            "    acc = 0.0\n"
            "    i = 1\n"
            "    while i <= 4:\n"
            "        acc += x * i\n"
            "        i += 1\n"
            "    return (acc, acc * 0.5)\n\n"
            "def bool_regime(x: float) -> bool:\n"
            "    s = 0.0\n"
            "    i = 0\n"
            "    while i < 3:\n"
            "        s += x\n"
            "        i += 1\n"
            "    return s > 3.0\n\n"
            "def scalar_while_sum(x: float) -> float:\n"
            "    s = 0.0\n"
            "    i = 1\n"
            "    while i <= 3:\n"
            "        s += x * i\n"
            "        i += 1\n"
            "    return s\n",
            encoding="utf-8",
        )
        (pkg_dir / "models.py").write_text(
            "from helpers import bool_regime, non_scalar_pair, scalar_while_sum\n\n"
            "def model_with_tuple_local(x: float = 2.0, y: float = 3.0) -> float:\n"
            "    a = 2.0 * x\n"
            "    pair = non_scalar_pair(a)\n"
            "    return pair[0] + y\n\n"
            "def model_with_bool_local(x: float = 2.0, y: float = 3.0) -> float:\n"
            "    a = 2.0 * x\n"
            "    flag = bool_regime(a)\n"
            "    return (10.0 + y) if flag else (1.0 + y)\n\n"
            "def model_with_reserved_math_local(x: float = 2.0) -> float:\n"
            "    a = 1.0 * x\n"
            "    gamma = scalar_while_sum(a)\n"
            "    return gamma * 2.0\n",
            encoding="utf-8",
        )

        adapter = GenericPackageAdapter(str(pkg_dir))
        oracle = ActorDBOracle(default_source=str(pkg_dir), allow_auto_discovery=False)

        for fn_name, expected_nom in (
            ("model_with_tuple_local", 40.0 + 3.0),
            ("model_with_bool_local", 13.0),
            ("model_with_reserved_math_local", 24.0),
        ):
            g = adapter.build_causal_graph(submodel=fn_name)
            assert (g.metadata or {}).get("extraction_tier") == "L2_SAFE_AST_SIMULATION"
            do_res = oracle.do(source_path=f"models.py:{fn_name}", interventions={"x": 2.0})
            assert do_res["status"] == "OK"
            assert do_res["seal"] == "SAMPLED_VERIFIED"  # Zero false PROVEN
            assert do_res["intervened_target_value"] == pytest.approx(expected_nom, rel=1e-9)


# =============================================================================
# 3. IMPORT-CLOSURE FAST-PATH TIMING & EQUIVALENCE
# =============================================================================


class TestImportClosureFastPath:
    def test_fluids_friction_fast_path_closure_size_latency_and_full_equivalence(self) -> None:
        fluids_root = (REPOS_ROOT / "fluids").resolve()
        all_repo_py = [
            p
            for p in fluids_root.rglob("*.py")
            if "__pycache__" not in p.parts and "tests" not in p.parts
        ]
        assert len(all_repo_py) >= 40

        t0 = time.perf_counter()
        focused_adapter = GenericPackageAdapter(str(fluids_root), file_hint="fluids/friction.py")
        g_fast = focused_adapter.build_causal_graph(submodel="one_phase_dP", file_hint="fluids/friction.py")
        cold_elapsed = time.perf_counter() - t0

        closure_files = focused_adapter.extractor._collect_import_closure_files(
            [fluids_root / "fluids" / "friction.py"]
        )
        assert len(closure_files) < 15, f"Import closure unexpectedly large ({len(closure_files)}): {closure_files}"
        assert cold_elapsed < 2.5, f"Cold focused build took {cold_elapsed:.3f}s (expected < 2.5s)"

        # Compare against full-package adapter for exact structural & numerical equivalence
        full_adapter = GenericPackageAdapter(str(fluids_root))
        g_full = full_adapter.build_causal_graph(submodel="one_phase_dP", file_hint="fluids/friction.py")

        assert g_fast.system_id == g_full.system_id
        assert set(g_fast.nodes.keys()) == set(g_full.nodes.keys())
        assert {(e.source, e.target) for e in g_fast.edges} == {(e.source, e.target) for e in g_full.edges}

        oracle = ActorDBOracle(allow_auto_discovery=False)
        ctx = {"m": 12.0, "rho": 998.0, "mu": 0.001, "D": 0.1, "roughness": 0.0001, "L": 50.0}
        r_fast = oracle.do(interventions={"fd": 0.035}, context=ctx, graph_data=g_fast)
        r_full = oracle.do(interventions={"fd": 0.035}, context=ctx, graph_data=g_full)
        assert r_fast["seal"] == r_full["seal"] == "PROVEN"
        assert r_fast["baseline_target_value"] == pytest.approx(r_full["baseline_target_value"], rel=1e-12)
        assert r_fast["intervened_target_value"] == pytest.approx(r_full["intervened_target_value"], rel=1e-12)

    def test_relative_imports_in_src_layout_closure(self, tmp_path: Path) -> None:
        repo = tmp_path / "rel_pkg"
        core_dir = repo / "src" / "rel_pkg" / "core"
        calc_dir = repo / "src" / "rel_pkg" / "calc"
        unused_dir = repo / "src" / "rel_pkg" / "unused"
        for d in (core_dir, calc_dir, unused_dir):
            d.mkdir(parents=True)
            (d / "__init__.py").write_text("", encoding="utf-8")
        (repo / "src" / "rel_pkg" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "pyproject.toml").write_text("[project]\nname = 'rel_pkg'\nversion = '0.1.0'\n", encoding="utf-8")

        (core_dir / "consts.py").write_text("GRAV = 9.81\n", encoding="utf-8")
        (calc_dir / "helper.py").write_text("def sq(v: float) -> float:\n    return v * v\n", encoding="utf-8")
        (calc_dir / "head.py").write_text(
            "from ..core.consts import GRAV\n"
            "from .helper import sq\n\n"
            "def velocity_head(v: float = 4.0) -> float:\n"
            "    return sq(v) / (2.0 * GRAV)\n",
            encoding="utf-8",
        )
        (unused_dir / "heavy.py").write_text("def unused_fn(z: float) -> float:\n    return z * 99.0\n", encoding="utf-8")

        ad = GenericPackageAdapter(str(repo), file_hint="src/rel_pkg/calc/head.py")
        assert "unused_fn" not in ad.extractor.functions
        g = ad.build_causal_graph(submodel="velocity_head", file_hint="src/rel_pkg/calc/head.py")
        oracle = ActorDBOracle(allow_auto_discovery=False)
        res = oracle.do(interventions={"v": 4.0}, graph_data=g)
        assert res["status"] == "OK"
        assert res["seal"] == "PROVEN"
        assert res["intervened_target_value"] == pytest.approx(16.0 / (2.0 * 9.81), rel=1e-7)
        assert res["intervened_state"]["velocity_head"] == pytest.approx(16.0 / (2.0 * 9.81), rel=1e-9)


# =============================================================================
# 4. MCP SCHEMA & INSTRUCTION COMPACTION + A1 REAL STDIO INTEGRATION
# =============================================================================


class TestMCPSchemaAndInstructionCompaction:
    def test_compact_json_schema_optionals_preserves_required_unions_and_property_names(self) -> None:
        raw_schema: Dict[str, Any] = {
            "title": "DemoToolArguments",
            "type": "object",
            "properties": {
                "interventions": {
                    "title": "Interventions",
                    "type": "object",
                    "additionalProperties": {
                        "anyOf": [{"type": "number"}, {"type": "integer"}, {"type": "boolean"}]
                    },
                },
                "target_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                    "title": "Target Id",
                    "description": "Optional target actor.",
                },
                "title": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
                "default": {
                    "type": "integer",
                    "default": 5,
                },
            },
            "required": ["interventions"],
        }

        compacted = compact_json_schema_optionals(raw_schema)
        assert "title" not in compacted
        assert compacted["required"] == ["interventions"]
        assert compacted["properties"]["target_id"] == {
            "type": "string",
            "description": "Optional target actor.",
        }
        # Property literally named "title" or "default" inside `properties` is preserved!
        assert compacted["properties"]["title"] == {"type": "string"}
        assert compacted["properties"]["default"] == {"type": "integer"}
        # `additionalProperties` with non-null union preserved (`number` subsumes `integer`)
        inter_ap = compacted["properties"]["interventions"]["additionalProperties"]
        assert inter_ap == {"anyOf": [{"type": "number"}, {"type": "boolean"}]}

    def test_server_contract_preserves_graph_data_while_a1_sandbox_compacts_overhead(self) -> None:
        # 1. Public `create_mcp_server()` MUST still expose `graph_data` for external library callers
        assert len(SERVER_INSTRUCTIONS) <= 550
        for token in ("cge_trace", "cge_do", "cge_solve", "cge_prove", "cge_audit_regimes", "pkg.mod:fn", "modifiable_controls"):
            assert token in SERVER_INSTRUCTIONS

        srv = create_mcp_server(allow_auto_discovery=False)

        async def _list_public_schemas() -> List[Dict[str, Any]]:
            async with create_connected_server_and_client_session(srv) as sess:
                resp = await sess.list_tools()
                return [dict(t.inputSchema) for t in resp.tools]

        pub_schemas = anyio.run(_list_public_schemas)
        assert len(pub_schemas) == 5
        for sch in pub_schemas:
            assert "graph_data" in sch["properties"]

        # 2. In `ArmSessionToolbox('A1')`, `graph_data` is omitted, overhead drops >= 55%,
        #    and dotted `cge_do` executes in 1 call with `seal == 'PROVEN'` over real stdio!
        spec = FROZEN_CORPUS_BY_ID["fluids"]
        with ArmSessionToolbox("A0", spec) as tb0, ArmSessionToolbox("A1", spec) as tb1:
            p0 = build_system_prompt("A0", spec, tb0.mcp_instructions)
            p1 = build_system_prompt("A1", spec, tb1.mcp_instructions)
            t0 = tb0.get_tool_definitions()
            t1 = tb1.get_tool_definitions()

            mcp_defs = [t for t in t1 if t.name.startswith("cge_")]
            assert len(mcp_defs) == 5
            for md in mcp_defs:
                assert "graph_data" not in md.parameters_schema.get("properties", {})

            gc = GeminiLLMClient(api_key="AIzaFakeKey12345678901234567890")
            oc = OpenAICompatibleLLMClient(api_key="sk-fakekey12345678901234567890")
            ac = AnthropicLLMClient(api_key="sk-ant-fakekey12345678901234567890")
            try:
                for label, ser_fn in (
                    ("gemini", gc._serialize_tools),
                    ("openai", oc._serialize_tools),
                    ("anthropic", ac._serialize_tools),
                ):
                    wire_a0 = len(p0) + len(json.dumps(ser_fn(t0), separators=(",", ":")))
                    wire_a1 = len(p1) + len(json.dumps(ser_fn(t1), separators=(",", ":")))
                    delta = wire_a1 - wire_a0
                    reduction = 1.0 - (delta / PRE_F3_5_GEMINI_OVERHEAD_CHARS)
                    assert reduction >= 0.55, (
                        f"{label} overhead delta={delta} chars achieved only {reduction:.1%} reduction (< 55%)"
                    )
                    if label in ("gemini", "anthropic"):
                        assert delta < 3500, f"{label} wire delta={delta} >= 3500 chars"

                # Verify `additionalProperties` survived on `cge_do.interventions` and `cge_solve.control_bounds`
                g_decls = {d["name"]: d for d in gc._serialize_tools(t1)[0]["functionDeclarations"]}
                assert "additionalProperties" in g_decls["cge_do"]["parametersJsonSchema"]["properties"]["interventions"]
                assert "additionalProperties" in g_decls["cge_solve"]["parametersJsonSchema"]["properties"]["control_bounds"]
                assert g_decls["cge_do"]["parametersJsonSchema"]["required"] == ["interventions"]
            finally:
                gc.close()
                oc.close()
                ac.close()

            # End-to-end 1-shot dotted `cge_do` over real OS stdio MCP bridge
            t_call_start = time.perf_counter()
            cat, res_do, _ = tb1.execute_tool(
                "cge_do",
                {
                    "source_path": "fluids.friction:one_phase_dP",
                    "interventions": {"fd": 0.035},
                    "context": {
                        "m": 12.0,
                        "rho": 998.0,
                        "mu": 0.001,
                        "D": 0.1,
                        "roughness": 0.0001,
                        "L": 50.0,
                    },
                    "target_id": "one_phase_dP",
                },
            )
            call_elapsed = time.perf_counter() - t_call_start
            assert cat == "mcp"
            assert res_do["status"] == "OK", res_do
            assert res_do["seal"] == "PROVEN"
            assert res_do["intervened_target_value"] == pytest.approx(20467.285193, rel=1e-7)
            assert call_elapsed < 2.5

        # Frozen corpus remains 100% untouched (184/184 SHA-256, zero .pyc)
        ok_corpus, corpus_errs = verify_corpus(REPOS_ROOT)
        assert ok_corpus, f"Frozen corpus modified: {corpus_errs}"
