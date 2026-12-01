"""Unit and offline integration tests for ActorDB Vanguard Pilar 3 (E3):
1. Generic Zero-Config `cge/diff/` capabilities (non-root entrypoints, AST change-cone directory diff,
   `PRECONDITION_BOUNDS_WEAKENED`, `DOMAIN_SINGULARITY_INTRODUCED`, `MECHANISM_OUTPUT_DRIFT`, and
   SSA refactoring equivalence immunity).
2. Part A — Offline-reproducible historical `git log` replay (`H0` negative control + 7 real upstream bugs).
3. Part B — Live upstream findings across all 4 frozen `R-real-externo` repositories (`B1`–`B11`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.field_bench.e3_replay import (
    PROVENANCE_PATH,
    run_live_corpus_audit,
    verify_fixture_provenance,
)
from benchmark.field_bench.e3_replay.run_e3_replay import main as e3_cli_main
from benchmark.field_bench.freeze_corpus import verify_corpus
from cge.diff import DiffVerdict, diff_sources
from cge.diff.__main__ import main as diff_cli_main


def _write_pkg_files(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return root


class TestGenericCausalDiffZeroConfigUpgrades:
    def test_nonroot_entrypoint_and_ssa_refactor_equivalence_immunity(self, tmp_path: Path):
        base_pkg = _write_pkg_files(
            tmp_path / "pkg_base",
            {
                "__init__.py": "",
                "correlations.py": (
                    "def sub_correlation(x: float, y: float) -> float:\n"
                    "    return (0.444 + 0.135 * x) / x + 2.0 * y\n"
                ),
                "dispatcher.py": (
                    "from .correlations import sub_correlation\n"
                    "def top_dispatch(x: float, y: float, mode: str = 'std') -> float:\n"
                    "    if mode == 'std':\n"
                    "        return sub_correlation(x, y)\n"
                    "    raise NotImplementedError(mode)\n"
                ),
            },
        )
        # Refactor sub_correlation into multi-line SSA form that is 100% algebraically identical
        head_ssa_equiv = _write_pkg_files(
            tmp_path / "pkg_ssa_equiv",
            {
                "__init__.py": "",
                "correlations.py": (
                    "def sub_correlation(x: float, y: float) -> float:\n"
                    "    inv_term = 0.444 / x\n"
                    "    base_offset = 0.135 + 2.0 * y\n"
                    "    return inv_term + base_offset\n"
                ),
                "dispatcher.py": (base_pkg / "dispatcher.py").read_text(encoding="utf-8"),
            },
        )
        rep_eq = diff_sources(base_pkg, head_ssa_equiv, entrypoint="sub_correlation")
        assert rep_eq.verdict == DiffVerdict.PASS.value
        assert rep_eq.has_regressions is False

        # Qualified file:function entrypoint syntax also resolves cleanly
        rep_qual = diff_sources(base_pkg, head_ssa_equiv, entrypoint="correlations.py:sub_correlation")
        assert rep_qual.verdict == DiffVerdict.PASS.value

        # Introducing a real coefficient regression on the non-root correlation is caught both via --entrypoint and dir-level
        head_bug = _write_pkg_files(
            tmp_path / "pkg_bug",
            {
                "__init__.py": "",
                "correlations.py": (
                    "def sub_correlation(x: float, y: float) -> float:\n"
                    "    return (0.444 + 0.135 * x) / x + 0.5 * y\n"
                ),
                "dispatcher.py": (base_pkg / "dispatcher.py").read_text(encoding="utf-8"),
            },
        )
        rep_bug_ep = diff_sources(base_pkg, head_bug, entrypoint="sub_correlation")
        assert rep_bug_ep.verdict == DiffVerdict.FAIL.value
        assert any(r["code"] == "MECHANISM_OUTPUT_DRIFT" for r in rep_bug_ep.invariant_regressions)

        rep_bug_dir = diff_sources(base_pkg, head_bug)
        assert rep_bug_dir.verdict == DiffVerdict.FAIL.value
        assert any(r["code"] == "MECHANISM_OUTPUT_DRIFT" for r in rep_bug_dir.invariant_regressions)

    def test_zero_config_precondition_weakening_singularity_and_compile_break(self, tmp_path: Path):
        clean_pkg = _write_pkg_files(
            tmp_path / "clean_fin",
            {
                "__init__.py": "",
                "helpers.py": (
                    "def untouched_generator(n: int):\n"
                    "    yield n\n"
                ),
                "formulas.py": (
                    "from math import expm1, log1p\n"
                    "def payment(principal: float, rate: float, periods: int) -> float:\n"
                    "    if principal <= 0:\n"
                    "        raise ValueError('principal > 0')\n"
                    "    if rate < 0:\n"
                    "        raise ValueError('rate >= 0')\n"
                    "    if periods <= 0:\n"
                    "        raise ValueError('periods > 0')\n"
                    "    if rate == 0:\n"
                    "        return round(principal / periods, 4)\n"
                    "    u = rate / 12.0\n"
                    "    return round(principal * u / -expm1(-periods * log1p(u)), 4)\n"
                ),
            },
        )
        # 1. Relaxing AST guard (`if rate < 0` removed) + introducing (1+u)**n - 1 catastrophic cancellation
        buggy_sing_pkg = _write_pkg_files(
            tmp_path / "buggy_sing_fin",
            {
                "__init__.py": "",
                "helpers.py": (clean_pkg / "helpers.py").read_text(encoding="utf-8"),
                "formulas.py": (
                    "def payment(principal: float, rate: float, periods: int) -> float:\n"
                    "    if principal <= 0:\n"
                    "        raise ValueError('principal > 0')\n"
                    "    if periods <= 0:\n"
                    "        raise ValueError('periods > 0')\n"
                    "    if rate == 0:\n"
                    "        return round(principal / periods, 4)\n"
                    "    u = rate / 12.0\n"
                    "    x = (1.0 + u) ** periods\n"
                    "    return round(principal * (u * x) / (x - 1.0), 4)\n"
                ),
            },
        )
        rep_sing = diff_sources(clean_pkg, buggy_sing_pkg)
        assert rep_sing.verdict == DiffVerdict.FAIL.value
        codes = {r["code"] for r in rep_sing.invariant_regressions}
        assert "PRECONDITION_BOUNDS_WEAKENED" in codes

        # Keep exact guards so near-boundary probe `rate = 1e-16` isolates DOMAIN_SINGULARITY_INTRODUCED
        buggy_only_sing = _write_pkg_files(
            tmp_path / "buggy_only_sing",
            {
                "__init__.py": "",
                "helpers.py": (clean_pkg / "helpers.py").read_text(encoding="utf-8"),
                "formulas.py": (
                    "def payment(principal: float, rate: float, periods: int) -> float:\n"
                    "    if principal <= 0:\n"
                    "        raise ValueError('principal > 0')\n"
                    "    if rate < 0:\n"
                    "        raise ValueError('rate >= 0')\n"
                    "    if periods <= 0:\n"
                    "        raise ValueError('periods > 0')\n"
                    "    if rate == 0:\n"
                    "        return round(principal / periods, 4)\n"
                    "    u = rate / 12.0\n"
                    "    x = (1.0 + u) ** periods\n"
                    "    return round(principal * (u * x) / (x - 1.0), 4)\n"
                ),
            },
        )
        rep_only_sing = diff_sources(clean_pkg, buggy_only_sing)
        assert rep_only_sing.verdict == DiffVerdict.FAIL.value
        assert any(r["code"] == "DOMAIN_SINGULARITY_INTRODUCED" for r in rep_only_sing.invariant_regressions)

        # 2. Breaking syntax in `formulas.py` (like upstream fluids commit 73296edf `if P1 =< 10339:`)
        #    flags EPISTEMIC_FIDELITY_REGRESSION (exit code 1) instead of crashing with exit code 2
        syntax_broken_pkg = _write_pkg_files(
            tmp_path / "syntax_broken_fin",
            {
                "__init__.py": "",
                "helpers.py": (clean_pkg / "helpers.py").read_text(encoding="utf-8"),
                "formulas.py": "def payment(principal: float, rate: float, periods: int) -> float:\n    if rate =< 0:\n        return 0.0\n",
            },
        )
        rc_broken = diff_cli_main([str(clean_pkg), str(syntax_broken_pkg), "--check"])
        assert rc_broken == 1


class TestVanguardE3HistoricalGitReplay:
    def test_replay_fixture_provenance_integrity(self):
        prov = verify_fixture_provenance(PROVENANCE_PATH)
        assert prov["status"] == "OK"
        assert prov["cases_count"] >= 8

    @pytest.mark.slow
    def test_provenance_and_offline_historical_replays(self, capsys):
        prov = verify_fixture_provenance(PROVENANCE_PATH)
        assert prov["status"] == "OK"
        assert prov["cases_count"] >= 8

        rc = e3_cli_main(["--verify", "--json"])
        assert rc == 0
        suite = json.loads(capsys.readouterr().out)
        assert suite["verdict"] == "GO"
        assert suite["part_a_summary"]["historical_bugs_blocked"] == 7
        assert suite["part_a_summary"]["negative_controls_passed"] == 1
        assert suite["part_b_summary"]["false_positives"] == 0

        by_id = {r["case_id"]: r for r in suite["part_a_replays"]}

        # Negative control: pure algebraic refactoring passes with exit code 0 & semantic equivalence
        h0 = by_id["H0_control_fluids_rao_kumar_equiv"]
        assert h0["passed"] is True
        assert h0["actual_verdict"] == "PASS"
        assert h0["actual_exit_code"] == 0
        assert h0["dir_level_exit_code"] == 0
        assert h0["is_semantically_equivalent"] is True

        # All 7 real historical bugs across fluids & amortization are deterministically blocked (exit code 1)
        expected_bug_cases = (
            "H1_fluids_papaevangelo_log10",
            "H2_fluids_dp_acceleration_2x",
            "H3_fluids_api520_n_regime",
            "H4_fluids_crane_tp410_errata",
            "H5_amortization_monthly_scaling",
            "H6a_amortization_period_guard",
            "H6b_amortization_small_rate_singularity",
        )
        for cid in expected_bug_cases:
            item = by_id[cid]
            assert item["passed"] is True, f"Historical bug replay failed for {cid}: {item}"
            assert item["actual_verdict"] == "FAIL"
            assert item["actual_exit_code"] == 1
            assert item["dir_level_verdict"] == "FAIL"
            assert item["dir_level_exit_code"] == 1


class TestVanguardE3LiveCorpusAudit:
    @pytest.mark.slow
    def test_all_live_findings_verified_and_frozen_corpus_untouched(self):
        findings = run_live_corpus_audit()
        assert len(findings) == 11
        for f in findings:
            assert f["verified"] is True, f"Live finding {f['finding_id']} failed verification: {f}"

        covered_repos = {f["repo_id"] for f in findings}
        assert covered_repos == {"amortization", "stockpyl", "episia", "fluids"}

        # Anti-Goodhart: verify zero bytes or temp files were created in benchmark/field_bench/repos/
        ok_frozen, errors = verify_corpus()
        assert ok_frozen is True, f"Frozen corpus integrity violated: {errors}"
