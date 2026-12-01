"""Automated offline replay & live bug verification runner for ActorDB Vanguard Pilar 3 (E3).

Executes two deterministic, zero-network verification suites:
1. Part A — Historical Real-Bug `git log` Replay (`cge-diff --check`):
   Materializes ephemeral Git repositories from verbatim SHA-verified upstream snapshots
   (`fluids` and `amortization`) and proves `cge-diff --check` deterministically blocks
   (`exit code 1`) all 7 real historical mathematical/regime/guard/singularity regressions
   while passing (`exit code 0`, `is_semantically_equivalent=True`) the negative-control
   algebraic refactoring (`H0`).
2. Part B — Live Upstream Findings in Frozen `R-real-externo`:
   Audits the 4 frozen snapshots in `benchmark/field_bench/repos/` (`amortization`, `stockpyl`,
   `episia`, `fluids`) via `cge_trace`, `cge_prove`, static AST/docstring cross-checks, and
   isolated `python -B` runtime execution (never writing `.pyc` into `repos/`).
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from cge.diff.__main__ import main as diff_cli_main
from cge.ingest_adapters.generic_adapter import GenericPackageAdapter
from cge.mcp.oracle import ActorDBOracle

HERE = Path(__file__).resolve().parent
FIELD_BENCH_DIR = HERE.parent
WORKSPACE_ROOT = FIELD_BENCH_DIR.parent.parent
FIXTURES_DIR = HERE / "fixtures"
PROVENANCE_PATH = FIXTURES_DIR / "REPLAY_PROVENANCE.json"
REPOS_DIR = FIELD_BENCH_DIR / "repos"


def _read_verified_blob(blobs_dir: Path, expected_sha256: str) -> bytes:
    blob_path = blobs_dir / f"{expected_sha256}.gz"
    if not blob_path.is_file():
        raise FileNotFoundError(f"Missing content-addressed replay blob: {blob_path}")
    raw = gzip.decompress(blob_path.read_bytes())
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError(f"Replay blob SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}")
    return raw


def verify_fixture_provenance(provenance_path: Path = PROVENANCE_PATH) -> Dict[str, Any]:
    """Cryptographically verifies every verbatim upstream blob referenced in `REPLAY_PROVENANCE.json`."""
    if not provenance_path.is_file():
        raise FileNotFoundError(f"Missing E3 provenance manifest: {provenance_path}")
    manifest = json.loads(provenance_path.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    if len(cases) < 4:
        raise ValueError(f"Expected at least 4 replay cases (3+ bugs + control), found {len(cases)}")

    blobs_dir = provenance_path.parent / "blobs"
    verified_files = 0
    for c in cases:
        for map_key in ("base_files_sha256", "head_files_sha256"):
            expected_map: Dict[str, str] = c[map_key]
            for exp_sha in expected_map.values():
                _read_verified_blob(blobs_dir, exp_sha)
                verified_files += 1

    return {
        "status": "OK",
        "cases_count": len(cases),
        "verified_files_count": verified_files,
        "cases": cases,
    }


def _init_ephemeral_git_pair(td_path: Path, blobs_dir: Path, case_meta: Dict[str, Any]) -> None:
    """Creates a 2-commit local Git repository in `td_path` (`HEAD~1` = clean baseline, `HEAD` = audited commit)."""
    subprocess.run(["git", "init"], cwd=str(td_path), capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "e3-replay@actordb.local"], cwd=str(td_path), capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "ActorDB E3 Replay"], cwd=str(td_path), capture_output=True, check=True)

    base_map: Dict[str, str] = case_meta["base_files_sha256"]
    head_map: Dict[str, str] = case_meta["head_files_sha256"]

    for rel_f, sha_b in base_map.items():
        dst = td_path / rel_f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_read_verified_blob(blobs_dir, sha_b))
    subprocess.run(["git", "add", "."], cwd=str(td_path), capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", f"baseline {case_meta['base_commit_sha'][:12]}"],
        cwd=str(td_path),
        capture_output=True,
        check=True,
    )

    for rel_f in set(base_map) - set(head_map):
        (td_path / rel_f).unlink(missing_ok=True)
    for rel_f, sha_h in head_map.items():
        dst = td_path / rel_f
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(_read_verified_blob(blobs_dir, sha_h))
    subprocess.run(["git", "add", "-A"], cwd=str(td_path), capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", f"audit {case_meta['head_commit_sha'][:12]}"],
        cwd=str(td_path),
        capture_output=True,
        check=True,
    )


def run_historical_git_replays(
    provenance_path: Path = PROVENANCE_PATH,
    include_dir_level: bool = True,
) -> List[Dict[str, Any]]:
    """Replays all historical Git commit pairs offline and verifies `cge-diff --check` verdicts & exit codes."""
    prov = verify_fixture_provenance(provenance_path)
    blobs_dir = provenance_path.parent / "blobs"
    results: List[Dict[str, Any]] = []

    for c in prov["cases"]:
        cid = c["case_id"]
        with tempfile.TemporaryDirectory(prefix=f"e3_{cid}_") as td:
            td_path = Path(td)
            _init_ephemeral_git_pair(td_path, blobs_dir, c)

            buf_ep = io.StringIO()
            with contextlib.redirect_stdout(buf_ep):
                rc_ep = diff_cli_main([
                    "--git-repo",
                    str(td_path),
                    "--base-ref",
                    "HEAD~1",
                    "--head-ref",
                    "HEAD",
                    "--subpath",
                    c["pkg_subpath"],
                    "--entrypoint",
                    c["entrypoint"],
                    "--format",
                    "json",
                    "--check",
                ])
            rep_ep = json.loads(buf_ep.getvalue())

            ep_codes = sorted({d["code"] for d in rep_ep.get("diagnostics", [])})
            dir_verdict = None
            rc_dir = None
            dir_codes: List[str] = []

            if include_dir_level:
                buf_dir = io.StringIO()
                with contextlib.redirect_stdout(buf_dir):
                    rc_dir = diff_cli_main([
                        "--git-repo",
                        str(td_path),
                        "--base-ref",
                        "HEAD~1",
                        "--head-ref",
                        "HEAD",
                        "--subpath",
                        c["pkg_subpath"],
                        "--format",
                        "json",
                        "--check",
                    ])
                rep_dir = json.loads(buf_dir.getvalue())
                dir_verdict = rep_dir["verdict"]
                dir_codes = sorted({d["code"] for d in rep_dir.get("diagnostics", [])})

            exp_verdict = c["expected_verdict"]
            exp_rc = int(c["expected_exit_code"])
            exp_codes = list(c["expected_codes"])
            actual_verdict = rep_ep["verdict"]
            sem_eq = bool(rep_ep.get("is_semantically_equivalent", False))

            passed = (
                actual_verdict == exp_verdict
                and rc_ep == exp_rc
                and all(ec in ep_codes for ec in exp_codes)
                and (not include_dir_level or (dir_verdict == exp_verdict and rc_dir == exp_rc))
                and (exp_verdict != "PASS" or sem_eq is True)
            )

            witness_summary: Any = None
            inv_regs = rep_ep.get("invariant_regressions") or []
            dead_info = rep_ep.get("dead_nodes") or {}
            if inv_regs:
                r0 = inv_regs[0]
                witness_summary = r0.get("witness") or r0.get("base_expression") or r0.get("base_bounds")
            elif dead_info.get("added_dead_node_ids"):
                witness_summary = {"added_dead_nodes": dead_info["added_dead_node_ids"]}

            results.append({
                "case_id": cid,
                "kind": c["kind"],
                "repo_id": c["repo_id"],
                "entrypoint": c["entrypoint"],
                "base_commit_sha": c["base_commit_sha"],
                "head_commit_sha": c["head_commit_sha"],
                "expected_verdict": exp_verdict,
                "actual_verdict": actual_verdict,
                "expected_exit_code": exp_rc,
                "actual_exit_code": rc_ep,
                "dir_level_verdict": dir_verdict,
                "dir_level_exit_code": rc_dir,
                "is_semantically_equivalent": sem_eq,
                "diagnostic_codes": ep_codes,
                "dir_diagnostic_codes": dir_codes,
                "witness": witness_summary,
                "passed": passed,
            })

    return results


_RUNTIME_PROBE_SCRIPT = r"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
repos_dir = Path(sys.argv[1]).resolve()
out = {}

# 1. amortization (B1 + B2)
sys.path.insert(0, str(repos_dir / "amortization"))
from amortization.amount import calculate_amortization_amount
from amortization.period import calculate_amortization_period

amt_36 = calculate_amortization_amount(150000, 0.1, 36)
per_4840 = calculate_amortization_period(150000, 0.1, 4840.08)
per_pos_zero = calculate_amortization_period(100.0, 0.10, 250.0)
per_zero_rate = calculate_amortization_period(100.0, 0.0, 250.0)
roundtrip_err = None
try:
    calculate_amortization_amount(100.0, 0.10, per_pos_zero)
except Exception as exc:
    roundtrip_err = f"{type(exc).__name__}: {exc}"
out["amortization"] = {
    "amount_at_n36": amt_36,
    "period_at_a4840_08": per_4840,
    "period_for_principal_100_amount_250": per_pos_zero,
    "period_for_zero_rate_principal_100_amount_250": per_zero_rate,
    "roundtrip_amount_error_at_period_0": roundtrip_err,
}

# 2. stockpyl (B3 + B4 + B5)
sys.path.insert(0, str(repos_dir / "stockpyl" / "src"))
from stockpyl.supply_uncertainty import newsvendor_with_disruptions
from stockpyl.newsvendor import newsvendor_poisson_cost
from stockpyl.node_state_vars import NodeStateVars

b3_err = None
try:
    newsvendor_with_disruptions(0.25, 3, 2000, 0.04, 0.25)
except Exception as exc:
    b3_err = f"{type(exc).__name__}: {exc}"

b4_err = None
try:
    newsvendor_poisson_cost(10, 1.0, 5.0, 8.0, lead_time=1)
except Exception as exc:
    b4_err = f"{type(exc).__name__}: {exc}"

sv_a = NodeStateVars(node=None, period=0)
sv_b = NodeStateVars(node=None, period=0)
b5_self_err = None
try:
    sv_a.deep_equal_to(sv_b, rel_tol=1e-2)
except Exception as exc:
    b5_self_err = f"{type(exc).__name__}: {exc}"
sv_a.inbound_shipment = 0.1 + 0.2
sv_b.inbound_shipment = 0.3
b5_eq = sv_a.deep_equal_to(sv_b, rel_tol=1e-2)
out["stockpyl"] = {
    "newsvendor_with_disruptions_error": b3_err,
    "newsvendor_poisson_cost_lead_time_error": b4_err,
    "deep_equal_to_float_03_with_rel_tol_1e2": bool(b5_eq),
    "deep_equal_to_identical_crash": b5_self_err,
}

# 3. episia (B6 + B7 + B8)
sys.path.insert(0, str(repos_dir / "episia" / "src"))
import numpy as np
from episia.core.validator import check_convergence
from episia.stats.samplesize import sample_size_sensitivity_specificity
from episia.stats.contingency import Table2x2
from episia.core.calculator import EpidemiologicalCalculator
from episia.core.utilities import winsorize

conv_divergent = bool(check_convergence(np.array([1.0, 1e9]), tolerance=1e-12))
ss_doc_ex = float(sample_size_sensitivity_specificity(0.9, 0.85, 0.05, prevalence=0.1).n_total)
ss_neg_prev = float(sample_size_sensitivity_specificity(0.9, 0.85, 0.05, prevalence=-0.2, which="sensitivity").n_total)
ss_zero_prev = float(sample_size_sensitivity_specificity(0.9, 0.85, 0.05, prevalence=0.0).n_total)
rr_val = float(Table2x2(10, 20, 30, 40).risk_ratio().estimate)
ci_bad_conf = list(EpidemiologicalCalculator().confidence_interval_proportion(0.5, 100, confidence=1.5))
win_arr = winsorize(np.arange(100.0), limits=(0.05, 0.05))
out["episia"] = {
    "check_convergence_on_1_to_1e9": conv_divergent,
    "sample_size_doc_example_actual": ss_doc_ex,
    "sample_size_negative_prevalence": ss_neg_prev,
    "sample_size_zero_prevalence_is_inf": math.isinf(ss_zero_prev),
    "table2x2_risk_ratio_actual": rr_val,
    "ci_proportion_at_confidence_1_5": ci_bad_conf,
    "winsorize_limits_005_005_ptp": float(np.ptp(win_arr)),
    "winsorize_limits_005_005_val": float(win_arr[0]),
}

# 4. fluids (B9 + B10 + B11)
sys.path.insert(0, str(repos_dir / "fluids"))
from fluids.flow_meter import C_Reader_Harris_Gallagher_wet_venturi_tube
from fluids.compressible import Oliphant
from fluids.control_valve import control_valve_noise_g_2011
from fluids.fittings import K_run_diverging_Crane
from fluids.two_phase_voidage import Graham

wv_h1 = C_Reader_Harris_Gallagher_wet_venturi_tube(mg=5.31926, ml=5.31926*0.05, rhog=50.0, rhol=800., D=.1, Do=.06, H=1.0)
wv_h2 = C_Reader_Harris_Gallagher_wet_venturi_tube(mg=5.31926, ml=5.31926*0.05, rhog=50.0, rhol=800., D=.1, Do=.06, H=1.35)
wv_d2 = C_Reader_Harris_Gallagher_wet_venturi_tube(mg=5.31926, ml=5.31926*0.05, rhog=50.0, rhol=800., D=.5, Do=.06, H=1.0)

ol_1 = Oliphant(D=0.2017, P1=2.7e6, P2=1.0e6, L=160934.0, SG=0.6, Tavg=288.7, Zavg=1.0, E=0.92)
ol_2 = Oliphant(D=0.2017, P1=2.7e6, P2=1.0e6, L=160934.0, SG=0.6, Tavg=288.7, Zavg=0.70, E=0.10)

cv_1 = control_valve_noise_g_2011(m=2.22, P1=1E6, P2=7.2E5, T1=450, rho=5.3, gamma=1.22, MW=19.8, Kv=77.848, d=0.1, Di=0.2031, FL=0.9, Fd=0.42, t_pipe=0.008, rho_pipe=7800.0, c_pipe=5000.0, rho_air=1.293, c_air=343.0, An=-4.6)
cv_2 = control_valve_noise_g_2011(m=2.22, P1=1E6, P2=7.2E5, T1=450, rho=5.3, gamma=1.22, MW=19.8, Kv=77.848, d=0.1, Di=0.2031, FL=0.9, Fd=0.42, t_pipe=0.008, rho_pipe=7800.0, c_pipe=5000.0, rho_air=99.0, c_air=343.0, An=-4.6)

kr_1 = K_run_diverging_Crane(0.1, 0.05, 0.03, 0.01, angle=45.0)
kr_2 = K_run_diverging_Crane(0.1, 0.05, 0.03, 0.01, angle=90.0)

gr_1 = Graham(m=0.1, x=0.2, rhol=1000.0, rhog=1.2, mul=1e-3, mug=1e-5, D=0.05, g=9.81)
gr_2 = Graham(m=0.1, x=0.2, rhol=500.0, rhog=1.2, mul=9e-2, mug=9e-4, D=0.05, g=9.81)

out["fluids"] = {
    "wet_venturi_delta_H": abs(wv_h1 - wv_h2),
    "wet_venturi_delta_D": abs(wv_h1 - wv_d2),
    "oliphant_delta_Zavg_E": abs(ol_1 - ol_2),
    "control_valve_noise_delta_rho_air": abs(cv_1 - cv_2),
    "k_run_diverging_delta_angle": abs(kr_1 - kr_2),
    "graham_delta_rhol_mul_mug": abs(gr_1 - gr_2),
}

print(json.dumps(out))
"""


def run_live_corpus_audit(repos_dir: Path = REPOS_DIR) -> List[Dict[str, Any]]:
    """Audits all 4 frozen snapshots in `repos/` using `cge_trace`, `cge_prove`, AST, and `python -B` runtime checks."""
    sys.dont_write_bytecode = True
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "ignore", "-c", _RUNTIME_PROBE_SCRIPT, str(repos_dir)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    rt = json.loads(proc.stdout.strip())
    oracle = ActorDBOracle(allow_auto_discovery=False)

    findings: List[Dict[str, Any]] = []

    # B1: amortization README vs CLI flag swap
    readme_txt = (repos_dir / "amortization" / "README.md").read_text(encoding="utf-8")
    amortize_txt = (repos_dir / "amortization" / "amortization" / "amortize.py").read_text(encoding="utf-8")
    b1_ok = (
        bool(re.search(r"amortize -P 150000 -n 36 -r 0\.1\s+# period", readme_txt))
        and bool(re.search(r"amortize -P 150000 -a 4840\.08 -r 0\.1\s+# amount", readme_txt))
        and "elif arguments.amount:" in amortize_txt
        and rt["amortization"]["amount_at_n36"] == 4840.08
        and rt["amortization"]["period_at_a4840_08"] == 36
    )
    findings.append({
        "finding_id": "B1",
        "repo_id": "amortization",
        "frozen_commit": "5bf185b2c2fc0edcefdbd96a9b55fa382ddf2e62",
        "category": "Q7_DOC_CODE_CONTRADICTION",
        "location": "README.md:109-112 vs amortization/amortize.py:95-104",
        "verified": b1_ok,
        "evidence": rt["amortization"],
    })

    # B2: amortization calculate_amortization_period >= 1 falsified by cge_prove
    amort_adapter = GenericPackageAdapter(str(repos_dir / "amortization"))
    prv_b2 = oracle.prove(
        graph_data=amort_adapter.build_causal_graph(submodel="calculate_amortization_period"),
        invariant_expr="calculate_amortization_period >= 1",
    )
    b2_ok = (
        prv_b2.get("status") == "FALSIFIED"
        and rt["amortization"]["period_for_principal_100_amount_250"] == 0
        and rt["amortization"]["period_for_zero_rate_principal_100_amount_250"] == 0
        and "ValueError" in (rt["amortization"]["roundtrip_amount_error_at_period_0"] or "")
    )
    findings.append({
        "finding_id": "B2",
        "repo_id": "amortization",
        "frozen_commit": "5bf185b2c2fc0edcefdbd96a9b55fa382ddf2e62",
        "category": "DOMAIN_INVARIANT_FALSIFIED_CGE_PROVE",
        "location": "amortization/period.py:35,40",
        "verified": b2_ok,
        "evidence": {
            "cge_prove_status": prv_b2.get("status"),
            "counterexample": prv_b2.get("counterexample"),
            "runtime_period": rt["amortization"]["period_for_principal_100_amount_250"],
            "roundtrip_crash": rt["amortization"]["roundtrip_amount_error_at_period_0"],
        },
    })

    # B3: stockpyl supply_uncertainty.py star-import shadowing math.log -> unconditional TypeError
    su_txt = (repos_dir / "stockpyl" / "src" / "stockpyl" / "supply_uncertainty.py").read_text(encoding="utf-8")
    b3_ok = (
        "from math import log" in su_txt
        and "from scipy.stats import *" in su_txt
        and "TypeError: log() takes 1 positional argument but 2 were given"
        in (rt["stockpyl"]["newsvendor_with_disruptions_error"] or "")
    )
    findings.append({
        "finding_id": "B3",
        "repo_id": "stockpyl",
        "frozen_commit": "0bae176c9671ad73bbe1f2fbe34f503fdf48349d",
        "category": "UNCONDITIONAL_RUNTIME_CRASH_SHADOWING",
        "location": "src/stockpyl/supply_uncertainty.py:39-40,383",
        "verified": b3_ok,
        "evidence": {"runtime_error": rt["stockpyl"]["newsvendor_with_disruptions_error"]},
    })

    # B4: stockpyl newsvendor_poisson_cost documents lead_time missing from signature
    nv_tree = ast.parse((repos_dir / "stockpyl" / "src" / "stockpyl" / "newsvendor.py").read_text(encoding="utf-8"))
    nv_fn = next(n for n in nv_tree.body if isinstance(n, ast.FunctionDef) and n.name == "newsvendor_poisson_cost")
    nv_doc = ast.get_docstring(nv_fn) or ""
    nv_args = [a.arg for a in nv_fn.args.args]
    b4_ok = (
        "lead_time" in nv_doc
        and "lead_time" not in nv_args
        and "unexpected keyword argument 'lead_time'" in (rt["stockpyl"]["newsvendor_poisson_cost_lead_time_error"] or "")
    )
    findings.append({
        "finding_id": "B4",
        "repo_id": "stockpyl",
        "frozen_commit": "0bae176c9671ad73bbe1f2fbe34f503fdf48349d",
        "category": "Q7_DOC_SIGNATURE_CONTRADICTION",
        "location": "src/stockpyl/newsvendor.py:307-324",
        "verified": b4_ok,
        "evidence": {
            "ast_params": nv_args,
            "runtime_error": rt["stockpyl"]["newsvendor_poisson_cost_lead_time_error"],
        },
    })

    # B5: stockpyl NodeStateVars.deep_equal_to dead rel_tol
    nsv_tree = ast.parse((repos_dir / "stockpyl" / "src" / "stockpyl" / "node_state_vars.py").read_text(encoding="utf-8"))
    deq_fn = next(
        m
        for n in nsv_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "NodeStateVars"
        for m in n.body
        if isinstance(m, ast.FunctionDef) and m.name == "deep_equal_to"
    )
    rel_tol_loads = [
        sub for sub in ast.walk(deq_fn) if isinstance(sub, ast.Name) and sub.id == "rel_tol" and isinstance(sub.ctx, ast.Load)
    ]
    b5_ok = (
        "rel_tol" in (ast.get_docstring(deq_fn) or "")
        and len(rel_tol_loads) == 0
        and rt["stockpyl"]["deep_equal_to_float_03_with_rel_tol_1e2"] is False
        and "AttributeError" in (rt["stockpyl"]["deep_equal_to_identical_crash"] or "")
    )
    findings.append({
        "finding_id": "B5",
        "repo_id": "stockpyl",
        "frozen_commit": "0bae176c9671ad73bbe1f2fbe34f503fdf48349d",
        "category": "Q7_DEAD_TOLERANCE_AND_STALE_ATTR_CRASH",
        "location": "src/stockpyl/node_state_vars.py:1471-1528",
        "verified": b5_ok,
        "evidence": {
            "ast_loads_of_rel_tol": len(rel_tol_loads),
            "deep_equal_01_plus_02_vs_03": rt["stockpyl"]["deep_equal_to_float_03_with_rel_tol_1e2"],
            "identical_state_crash": rt["stockpyl"]["deep_equal_to_identical_crash"],
        },
    })

    # B6: episia check_convergence PROVEN_DEAD tolerance via cge_trace
    episia_adapter = GenericPackageAdapter(str(repos_dir / "episia"))
    tr_b6 = oracle.trace(graph_data=episia_adapter.build_causal_graph(submodel="check_convergence"))
    dead_b6 = {d["node"]: d for d in tr_b6.get("dead_nodes", [])}
    b6_ok = (
        "tolerance" in dead_b6
        and dead_b6["tolerance"]["epistemic_status"] == "PROVEN_DEAD"
        and dead_b6["tolerance"]["subtype"] == "T1-C_DISCONNECTED_INPUT"
        and rt["episia"]["check_convergence_on_1_to_1e9"] is True
    )
    findings.append({
        "finding_id": "B6",
        "repo_id": "episia",
        "frozen_commit": "2ded9c4b9285ded345ed0f16c15220b0985196a1",
        "category": "PROVEN_DEAD_T1C_BROKEN_CONVERGENCE",
        "location": "src/episia/core/validator.py:368-400",
        "verified": b6_ok,
        "evidence": {
            "cge_trace_dead_node": dead_b6.get("tolerance"),
            "returns_true_on_divergent_array": rt["episia"]["check_convergence_on_1_to_1e9"],
        },
    })

    # B7: episia sample_size_sensitivity_specificity missing prevalence guard + 5.62x Q7 docstring error + Table2x2.risk_ratio Q7
    ss_txt = (repos_dir / "episia" / "stats" / "samplesize.py" if (repos_dir / "episia" / "stats").exists() else repos_dir / "episia" / "src" / "episia" / "stats" / "samplesize.py").read_text(encoding="utf-8")
    ct_txt = (repos_dir / "episia" / "src" / "episia" / "stats" / "contingency.py").read_text(encoding="utf-8")
    b7_ok = (
        "246" in ss_txt
        and rt["episia"]["sample_size_doc_example_actual"] == 1383.0
        and rt["episia"]["sample_size_negative_prevalence"] < 0.0
        and rt["episia"]["sample_size_zero_prevalence_is_inf"] is True
        and "0.6667" in ct_txt
        and rt["episia"]["table2x2_risk_ratio_actual"] == 0.75
    )
    findings.append({
        "finding_id": "B7",
        "repo_id": "episia",
        "frozen_commit": "2ded9c4b9285ded345ed0f16c15220b0985196a1",
        "category": "MISSING_DOMAIN_GUARD_AND_Q7_DOC_ERROR",
        "location": "src/episia/stats/samplesize.py:317-402 & src/episia/stats/contingency.py:286-290",
        "verified": b7_ok,
        "evidence": {
            "doc_claimed_sample_size": 246,
            "actual_sample_size": rt["episia"]["sample_size_doc_example_actual"],
            "negative_prevalence_sample_size": rt["episia"]["sample_size_negative_prevalence"],
            "doc_claimed_risk_ratio": 0.6667,
            "actual_risk_ratio": rt["episia"]["table2x2_risk_ratio_actual"],
        },
    })

    # B8: episia silent (0, 1) CI on NaN z-score + winsorize limits=(0.05, 0.05) collapse
    b8_ok = (
        rt["episia"]["ci_proportion_at_confidence_1_5"] == [0, 1]
        and rt["episia"]["winsorize_limits_005_005_ptp"] == 0.0
        and abs(rt["episia"]["winsorize_limits_005_005_val"] - 4.95) < 1e-9
    )
    findings.append({
        "finding_id": "B8",
        "repo_id": "episia",
        "frozen_commit": "2ded9c4b9285ded345ed0f16c15220b0985196a1",
        "category": "SILENT_NAN_CLAMP_AND_WINSORIZE_COLLAPSE",
        "location": "src/episia/core/calculator.py:240-270 & src/episia/core/utilities.py:338-371",
        "verified": b8_ok,
        "evidence": {
            "ci_at_confidence_1_5": rt["episia"]["ci_proportion_at_confidence_1_5"],
            "winsorize_ptp": rt["episia"]["winsorize_limits_005_005_ptp"],
            "winsorize_constant_output": rt["episia"]["winsorize_limits_005_005_val"],
        },
    })

    # B9: fluids C_Reader_Harris_Gallagher_wet_venturi_tube T1-A + T1-B + T1-C via cge_trace
    fluids_adapter = GenericPackageAdapter(str(repos_dir / "fluids"))
    tr_b9 = oracle.trace(
        graph_data=fluids_adapter.build_causal_graph(submodel="C_Reader_Harris_Gallagher_wet_venturi_tube")
    )
    dead_b9 = {d["node"]: d["subtype"] for d in tr_b9.get("dead_nodes", []) if d.get("epistemic_status") == "PROVEN_DEAD"}
    b9_ok = (
        dead_b9.get("H") == "T1-C_DISCONNECTED_INPUT"
        and dead_b9.get("C_Ch") == "T1-A_STRUCTURAL_ORPHAN"
        and dead_b9.get("n") == "T1-A_STRUCTURAL_ORPHAN"
        and dead_b9.get("t1") == "T1-A_STRUCTURAL_ORPHAN"
        and dead_b9.get("D") == "T1-B_ALGEBRAIC_PATH_CANCELLATION"
        and rt["fluids"]["wet_venturi_delta_H"] == 0.0
        and rt["fluids"]["wet_venturi_delta_D"] < 1e-15
    )
    findings.append({
        "finding_id": "B9",
        "repo_id": "fluids",
        "frozen_commit": "cf9d79612ec0ff6b5fbb8d2f238f0a3cc4456f65",
        "category": "PROVEN_DEAD_T1A_T1B_T1C_COMMENTED_TERM",
        "location": "fluids/flow_meter.py:2075-2185",
        "verified": b9_ok,
        "evidence": {
            "cge_trace_dead_subtypes": dead_b9,
            "runtime_delta_H": rt["fluids"]["wet_venturi_delta_H"],
            "runtime_delta_D": rt["fluids"]["wet_venturi_delta_D"],
        },
    })

    # B10: fluids Oliphant PROVEN_DEAD Zavg & E via cge_trace
    tr_b10 = oracle.trace(graph_data=fluids_adapter.build_causal_graph(submodel="Oliphant"))
    dead_b10 = {d["node"]: d["subtype"] for d in tr_b10.get("dead_nodes", []) if d.get("epistemic_status") == "PROVEN_DEAD"}
    b10_ok = (
        dead_b10.get("Zavg") == "T1-C_DISCONNECTED_INPUT"
        and dead_b10.get("E") == "T1-C_DISCONNECTED_INPUT"
        and rt["fluids"]["oliphant_delta_Zavg_E"] == 0.0
    )
    findings.append({
        "finding_id": "B10",
        "repo_id": "fluids",
        "frozen_commit": "cf9d79612ec0ff6b5fbb8d2f238f0a3cc4456f65",
        "category": "Q7_PROVEN_DEAD_T1C_OMITTED_FACTORS",
        "location": "fluids/compressible.py:1554-1646",
        "verified": b10_ok,
        "evidence": {
            "cge_trace_dead_subtypes": dead_b10,
            "runtime_delta_Zavg_E": rt["fluids"]["oliphant_delta_Zavg_E"],
        },
    })

    # B11: fluids control_valve_noise_g_2011 (rho_air), K_run_diverging_Crane (angle), Graham (rhol, mul, mug)
    tr_cv = oracle.trace(graph_data=fluids_adapter.build_causal_graph(submodel="control_valve_noise_g_2011"))
    tr_kr = oracle.trace(graph_data=fluids_adapter.build_causal_graph(submodel="K_run_diverging_Crane"))
    tr_gr = oracle.trace(graph_data=fluids_adapter.build_causal_graph(submodel="Graham"))
    dead_cv = {d["node"] for d in tr_cv.get("dead_nodes", []) if d.get("epistemic_status") == "PROVEN_DEAD"}
    dead_kr = {d["node"] for d in tr_kr.get("dead_nodes", []) if d.get("epistemic_status") == "PROVEN_DEAD"}
    dead_gr = {d["node"] for d in tr_gr.get("dead_nodes", []) if d.get("epistemic_status") == "PROVEN_DEAD"}
    b11_ok = (
        "rho_air" in dead_cv
        and "angle" in dead_kr
        and {"rhol", "mul", "mug"}.issubset(dead_gr)
        and rt["fluids"]["control_valve_noise_delta_rho_air"] == 0.0
        and rt["fluids"]["k_run_diverging_delta_angle"] == 0.0
        and rt["fluids"]["graham_delta_rhol_mul_mug"] == 0.0
    )
    findings.append({
        "finding_id": "B11",
        "repo_id": "fluids",
        "frozen_commit": "cf9d79612ec0ff6b5fbb8d2f238f0a3cc4456f65",
        "category": "PROVEN_DEAD_T1C_HARDCODED_OR_UNUSED_PARAMS",
        "location": "fluids/control_valve.py:1319,1598; fluids/fittings.py:5175; fluids/two_phase_voidage.py:1147",
        "verified": b11_ok,
        "evidence": {
            "control_valve_dead": sorted(dead_cv),
            "k_run_diverging_dead": sorted(dead_kr),
            "graham_dead": sorted(dead_gr),
        },
    })

    return findings


def run_full_e3_suite(include_dir_level: bool = True) -> Dict[str, Any]:
    """Runs both Part A (Historical Git Replays) and Part B (Live Corpus Audit) and returns full structured report."""
    part_a = run_historical_git_replays(include_dir_level=include_dir_level)
    part_b = run_live_corpus_audit()
    all_a_ok = all(item["passed"] for item in part_a)
    all_b_ok = all(item["verified"] for item in part_b)
    bug_cases = [item for item in part_a if item["kind"] == "historical_bug"]
    ctrl_cases = [item for item in part_a if item["kind"] == "negative_control"]
    return {
        "verdict": "GO" if (all_a_ok and all_b_ok and len(bug_cases) >= 3) else "NO_GO",
        "part_a_summary": {
            "total_cases": len(part_a),
            "historical_bugs_blocked": sum(1 for x in bug_cases if x["passed"] and x["actual_exit_code"] == 1),
            "historical_bugs_total": len(bug_cases),
            "negative_controls_passed": sum(1 for x in ctrl_cases if x["passed"] and x["actual_exit_code"] == 0),
            "negative_controls_total": len(ctrl_cases),
            "all_passed": all_a_ok,
        },
        "part_b_summary": {
            "live_findings_verified": sum(1 for x in part_b if x["verified"]),
            "live_findings_total": len(part_b),
            "repos_covered": sorted({x["repo_id"] for x in part_b if x["verified"]}),
            "false_positives": sum(1 for x in part_b if not x["verified"]),
            "all_verified": all_b_ok,
        },
        "part_a_replays": part_a,
        "part_b_live_findings": part_b,
    }


def _format_markdown(suite: Dict[str, Any]) -> str:
    lines = [
        f"# Vanguard E3 Verification Summary (`{suite['verdict']}`)",
        "",
        "## Part A — Historical `git log` Replay (`cge-diff --check`)",
        "",
        "| Case | Repo | Entrypoint | Clean SHA | Audited SHA | Verdict (`rc`) | Dir-Level (`rc`) | Codes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in suite["part_a_replays"]:
        lines.append(
            f"| `{r['case_id']}` | `{r['repo_id']}` | `{r['entrypoint']}` | `{r['base_commit_sha'][:10]}` | "
            f"`{r['head_commit_sha'][:10]}` | **`{r['actual_verdict']}`** (`{r['actual_exit_code']}`) | "
            f"`{r['dir_level_verdict']}` (`{r['dir_level_exit_code']}`) | `{', '.join(r['diagnostic_codes']) or 'NONE'}` |"
        )
    lines.extend([
        "",
        "## Part B — Live Findings in Frozen `R-real-externo`",
        "",
        "| ID | Repo | Category | Location | Verified |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for f in suite["part_b_live_findings"]:
        lines.append(
            f"| `{f['finding_id']}` | `{f['repo_id']}` | `{f['category']}` | `{f['location']}` | `{f['verified']}` |"
        )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ActorDB Vanguard E3 offline replay & live bug suite.")
    parser.add_argument("--json", action="store_true", help="Emit full JSON report.")
    parser.add_argument("--verify", action="store_true", help="Return non-zero exit code unless verdict == GO.")
    args = parser.parse_args(argv)

    suite = run_full_e3_suite(include_dir_level=True)
    if args.json:
        print(json.dumps(suite, indent=2, ensure_ascii=False))
    else:
        print(_format_markdown(suite))

    if args.verify and suite["verdict"] != "GO":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
