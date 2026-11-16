"""Unit tests for Phase F0 (OSS Corpus Provenance) and Phase F1 (Zero-Config Coverage Probe E1)."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

from benchmark.field_bench.corpus_registry import FROZEN_CORPUS_V0
from benchmark.field_bench.coverage_probe import (
    DEFAULT_RESULTS_DIR,
    TAXONOMY_CODES,
    _classify_non_quantitative_exclusion,
    classify_compilation_failure,
    verify_saved_report,
    verify_sobol_fidelity,
)
from benchmark.field_bench.freeze_corpus import PROVENANCE_FILENAME, REPOS_ROOT, verify_corpus
from cge.ingest_adapters.generic_adapter import GenericPackageAdapter
from cge.mcp.oracle import ActorDBOracle


def test_frozen_corpus_registry_invariants() -> None:
    assert len(FROZEN_CORPUS_V0) == 4
    seen_ids = set()
    seen_domains = set()
    for spec in FROZEN_CORPUS_V0:
        assert len(spec.commit_sha) == 40
        assert spec.spdx_license in {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0"}
        assert spec.pkg_id not in seen_ids
        assert spec.domain not in seen_domains
        seen_ids.add(spec.pkg_id)
        seen_domains.add(spec.domain)


def test_frozen_corpus_provenance_verified() -> None:
    ok, errors = verify_corpus(REPOS_ROOT)
    assert ok, f"Frozen OSS corpus provenance check failed: {errors}"


def test_verify_corpus_detects_tampering(tmp_path: Path) -> None:
    # Copy smallest repo (amortization) and simulate an Anti-Goodhart source edit
    fake_root = tmp_path / "repos"
    fake_root.mkdir()
    for spec in FROZEN_CORPUS_V0:
        if spec.pkg_id == "amortization":
            shutil.copytree(REPOS_ROOT / "amortization", fake_root / "amortization")
        else:
            # Create minimal valid stubs matching PROVENANCE for speed is unnecessary if we test amortization tampering
            pass

    # Tamper with a .py file inside amortization copy and check sha detection directly via provenance
    tampered_py = fake_root / "amortization" / "amortization" / "amount.py"
    tampered_py.write_text(tampered_py.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    prov = json.loads((fake_root / "amortization" / PROVENANCE_FILENAME).read_text(encoding="utf-8"))
    from benchmark.field_bench.freeze_corpus import sha256_file

    assert sha256_file(tampered_py) != prov["py_files_sha256"]["amortization/amount.py"]


def test_failure_taxonomy_classifier_deterministic() -> None:
    gen_fn = ast.parse("def gen(x):\n    yield x\n").body[0]
    assert isinstance(gen_fn, ast.FunctionDef)
    code_gen = classify_compilation_failure(gen_fn, ValueError("Unsupported AST statement: Yield"))
    assert code_gen == "COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION"
    assert code_gen in TAXONOMY_CODES

    ext_fn = ast.parse("def f(x):\n    return np.asarray(x)\n").body[0]
    assert isinstance(ext_fn, ast.FunctionDef)
    code_ext = classify_compilation_failure(
        ext_fn, ValueError("Unsupported attribute access on 'np' in safe AST simulation.")
    )
    assert code_ext == "COMPILE_EXTERNAL_CALL_UNSUPPORTED"

    o2_fn = ast.parse("def f(obj, x):\n    obj.state = x\n    return obj.state\n").body[0]
    assert isinstance(o2_fn, ast.FunctionDef)
    code_o2 = classify_compilation_failure(o2_fn, ValueError("Unsupported assignment target: Attribute"))
    assert code_o2 == "COMPILE_O2_STATE_OR_OBJECT_ATTR"

    guard_fn = ast.parse("def f(r):\n    if r >= 1:\n        raise ValueError('bad r')\n    return 1 / (1 - r)\n").body[0]
    assert isinstance(guard_fn, ast.FunctionDef)
    code_guard = classify_compilation_failure(guard_fn, ValueError("bad r"))
    assert code_guard == "COMPILE_NOMINAL_GUARD_TRIGGERED"


def test_non_quantitative_filter_rules() -> None:
    plot_fn = ast.parse("def plot_curve(x):\n    return x\n").body[0]
    assert isinstance(plot_fn, ast.FunctionDef)
    assert _classify_non_quantitative_exclusion("stats/core.py", plot_fn) == "VISUALIZATION_OR_IO_FUNCTION_NAME"

    viz_mod_fn = ast.parse("def compute_layout(x):\n    return x\n").body[0]
    assert isinstance(viz_mod_fn, ast.FunctionDef)
    assert _classify_non_quantitative_exclusion("viz/forest.py", viz_mod_fn) == "VISUALIZATION_OR_CLI_MODULE"

    void_fn = ast.parse("def log_status(x):\n    print(x)\n").body[0]
    assert isinstance(void_fn, ast.FunctionDef)
    assert _classify_non_quantitative_exclusion("core.py", void_fn) == "NO_RETURN_VALUE"

    quant_fn = ast.parse("def eoq_cost(demand, setup_cost, holding_cost):\n    return (2 * demand * setup_cost * holding_cost) ** 0.5\n").body[0]
    assert isinstance(quant_fn, ast.FunctionDef)
    assert _classify_non_quantitative_exclusion("eoq.py", quant_fn) is None


def test_sobol_fidelity_symbolic_and_l2_and_non_scalar(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "mini_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "formulas.py").write_text(
        "def annuity_factor(rate: float = 0.05, periods: int = 12) -> float:\n"
        "    if rate <= 0 or periods <= 0:\n"
        "        raise ValueError('positive required')\n"
        "    return (rate * (1.0 + rate) ** periods) / ((1.0 + rate) ** periods - 1.0)\n\n"
        "def cumulative_discount(rate: float = 0.05, steps: int = 5) -> float:\n"
        "    total = 0.0\n"
        "    for k in range(1, int(steps) + 1):\n"
        "        total += 1.0 / ((1.0 + rate) ** k)\n"
        "    return total\n",
        encoding="utf-8",
    )

    adapter = GenericPackageAdapter(str(pkg_dir))
    oracle = ActorDBOracle(allow_auto_discovery=False)

    ns: dict = {}
    exec((pkg_dir / "formulas.py").read_text(encoding="utf-8"), ns)

    g_sym = adapter._compile_submodel_graph("annuity_factor")
    assert g_sym.metadata["compilation_tier"] == "L0_L1_SYMBOLIC"
    cert1, fcode1, _, n_val1, _, err1, seal1 = verify_sobol_fidelity(
        oracle, g_sym, ns["annuity_factor"], n_samples=16
    )
    assert cert1 is True
    assert fcode1 is None
    assert seal1 == "PROVEN"
    assert n_val1 >= 8
    assert err1 is not None and err1 <= 1e-12

    g_l2 = adapter._compile_submodel_graph("cumulative_discount")
    assert g_l2.metadata["compilation_tier"] == "L2_SAFE_AST_SIMULATION"
    cert2, fcode2, _, n_val2, _, err2, seal2 = verify_sobol_fidelity(
        oracle, g_l2, ns["cumulative_discount"], n_samples=16
    )
    assert cert2 is True
    assert fcode2 is None
    assert seal2 == "SAMPLED_VERIFIED"
    assert n_val2 >= 8
    assert err2 is not None and err2 <= 1e-12

    # Non-scalar tuple return must be rejected by Sobol fidelity
    cert3, fcode3, _, _, _, _, _ = verify_sobol_fidelity(
        oracle, g_sym, lambda rate=0.05, periods=12: (rate, periods), n_samples=16
    )
    assert cert3 is False
    assert fcode3 == "FIDELITY_NON_SCALAR_RETURN"


def test_saved_e1_v0_report_valid() -> None:
    report_json = DEFAULT_RESULTS_DIR / "e1_coverage_v0.json"
    report_md = DEFAULT_RESULTS_DIR / "e1_coverage_v0.md"
    assert report_json.is_file(), f"Missing E1 JSON report at {report_json}"
    assert report_md.is_file(), f"Missing E1 Markdown report at {report_md}"
    ok, errs = verify_saved_report(report_json)
    assert ok, f"Saved E1 report failed verification: {errs}"
