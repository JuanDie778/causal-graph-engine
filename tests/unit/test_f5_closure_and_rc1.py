"""Phase F5 & v1.0.0-rc1 closure verification tests (docs/07 §7 & docs/08).

Validates offline (< 5 s, zero API keys, zero access to tasks_sealed.jsonl contents):
1. `cge/` cryptographic immutability relative to freeze commit `FR = bd4fe5b`.
2. Persisted `E1` freeze snapshot (`e1_coverage_fr.json`: 723/1026 = 70.47%, 0 divergences).
3. Persisted `F4` official `E2` artifacts (`192` sanitized traces + deterministic `summary.json` parity).
4. `field_v0_manifest.json` SHA-256 verification lock.
5. Unvarnished `docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md` completeness (honest H1/H3 FAIL + H2/H4 PASS).
6. Pillar 4 deliverables (`README.md` < 3 min + exact 10-line GitHub Action YAML, `.github/actions/cge-diff/action.yml`,
   `docs/DOGFOODING_LOG.md` DF-001..DF-009) and `pyproject.toml` `1.0.0rc1` version alignment.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml

from benchmark.field_bench.coverage_probe import verify_saved_report
from benchmark.field_bench.e2_report import build_e2_summary, load_traces_jsonl
from benchmark.field_bench.generate_field_manifest import (
    ENGINE_FREEZE_COMMIT_SHA,
    EXPECTED_CGE_GIT_TREE_SHA,
    MANIFEST_PATH,
    get_cge_git_tree_sha,
    verify_field_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "benchmark" / "field_bench" / "results"
F4_DIR = RESULTS_DIR / "f4_e2_official"


def test_cge_directory_untouched_since_fr_freeze() -> None:
    """`cge/` must remain 100% untouched byte-for-byte relative to FR = bd4fe5b."""
    status_proc = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain", "cge/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert status_proc.returncode == 0
    assert status_proc.stdout.strip() == "", f"Unexpected modifications in cge/:\n{status_proc.stdout}"

    head_tree = get_cge_git_tree_sha(REPO_ROOT, "HEAD")
    if head_tree is not None:
        assert head_tree == EXPECTED_CGE_GIT_TREE_SHA, (
            f"cge/ tree SHA drifted from FR={ENGINE_FREEZE_COMMIT_SHA[:7]}: "
            f"expected {EXPECTED_CGE_GIT_TREE_SHA}, got {head_tree}"
        )

    cat_proc = subprocess.run(
        ["git", "--no-optional-locks", "cat-file", "-t", ENGINE_FREEZE_COMMIT_SHA],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if cat_proc.returncode == 0 and cat_proc.stdout.strip() == "commit":
        diff_proc = subprocess.run(
            ["git", "--no-optional-locks", "diff", ENGINE_FREEZE_COMMIT_SHA, "--", "cge/"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert diff_proc.returncode == 0
        assert diff_proc.stdout == "", "Non-empty git diff against FR freeze commit inside cge/!"


def test_e1_fr_snapshot_matches_bd4fe5b_metrics() -> None:
    """`e1_coverage_fr.{json,md}` captures the exact 723/1026 (70.47%, 0 divergences) FR snapshot."""
    fr_json = RESULTS_DIR / "e1_coverage_fr.json"
    fr_md = RESULTS_DIR / "e1_coverage_fr.md"
    assert fr_json.is_file() and fr_md.is_file()

    ok, errs = verify_saved_report(fr_json)
    assert ok, f"e1_coverage_fr.json failed schema/invariant verification: {errs}"

    data = json.loads(fr_json.read_text(encoding="utf-8"))
    assert data["tag"] == "fr"
    assert data["engine_commit_sha"] == ENGINE_FREEZE_COMMIT_SHA
    assert "baseline_comparison" in data
    assert "v1_comparison" in data

    agg = data["aggregate"]
    assert agg["total_quantitative_entrypoints"] == 1026
    assert agg["total_certified"] == 723
    assert agg["cov_micro"] == pytest.approx(723 / 1026, abs=1e-6)
    assert agg["cov_macro"] == pytest.approx(0.661595, abs=1e-5)
    assert agg["numerical_divergence_count"] == 0

    oop = data["oop_audit"]
    assert oop["total_oop_public_methods"] == 432
    assert oop["total_certified"] == 73
    assert oop["numerical_divergence_count"] == 0
    assert oop["combined_total_entrypoints"] == 1458
    assert oop["combined_total_certified"] == 796


def test_f4_official_e2_artifacts_sanitized_and_reproducible() -> None:
    """Persisted F4 traces (192 records) are free of host secrets/prompts and reproduce summary.json."""
    traces_path = F4_DIR / "traces.jsonl"
    manifest_path = F4_DIR / "run_manifest.json"
    summary_json_path = F4_DIR / "summary.json"
    summary_md_path = F4_DIR / "summary.md"

    for fp in (traces_path, manifest_path, summary_json_path, summary_md_path):
        assert fp.is_file(), f"Missing F4 official artifact: {fp}"
        raw = fp.read_text(encoding="utf-8")
        assert "aq.ab8" not in raw.lower(), f"Potential key prefix leaked in {fp.name}"
        assert "gemini_api_key" not in raw.lower(), f"API key env var name leaked in {fp.name}"
        assert not re.search(
            r"c:(?:\\|/)+users(?:\\|/)+(?!<host_user>)[a-z0-9_.-]+",
            raw,
            flags=re.IGNORECASE,
        ), f"Unsanitized host user path leaked in {fp.name}"

    traces = load_traces_jsonl(traces_path)
    assert len(traces) == 192
    for rec in traces:
        assert "prompt" not in rec, "traces.jsonl must not embed raw task prompts"
        assert "ground_truth" not in rec, "traces.jsonl must not embed ground_truth dicts"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["git_head_sha"] == ENGINE_FREEZE_COMMIT_SHA
    assert manifest["budget_exhausted"] is False

    saved_summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    recomputed = build_e2_summary(traces, manifest=manifest)
    assert recomputed == saved_summary

    hyps = saved_summary["hypotheses"]
    assert hyps["H1"]["status"] == "FAIL"
    assert hyps["H1"]["delta_pp"] == 0.0
    assert hyps["H2"]["status"] == "PASS"
    assert hyps["H2"]["fc_a0"] == 0.0 and hyps["H2"]["fc_a1"] == 0.0
    assert hyps["H3"]["status"] == "FAIL"
    assert hyps["H3"]["tokens_per_correct_a0"] == pytest.approx(38726.49, abs=0.05)
    assert hyps["H3"]["tokens_per_correct_a1"] == pytest.approx(55034.17, abs=0.05)
    assert hyps["H4"]["status"] == "PASS"
    assert hyps["H4"]["source_file"] == "benchmark/field_bench/results/e1_coverage_fr.json"
    assert hyps["H4"]["cov_micro"] == pytest.approx(723 / 1026, abs=1e-6)


def test_field_v0_manifest_cryptographic_verification() -> None:
    """`field_v0_manifest.json` passes full SHA-256 verification across cge/ and field_bench."""
    ok, errors = verify_field_manifest(MANIFEST_PATH, REPO_ROOT)
    assert ok, f"field_v0_manifest.json verification failed: {errors}"


def test_docs_08_unvarnished_report_completeness() -> None:
    """`docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md` exists and honestly reports all findings."""
    doc_path = REPO_ROOT / "docs" / "08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md"
    assert doc_path.is_file()
    text = doc_path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) >= 18_000

    for placeholder in (r"\bTODO\b", r"\bTBD\b", r"\bFIXME\b"):
        assert not re.findall(placeholder, text), f"Unresolved placeholder {placeholder} in docs/08"

    required_facts = (
        "bd4fe5b",
        "70.47%",
        "723 / 1,026",
        "85.42%",
        "86.46%",
        "38,726.5",
        "55,034.2",
        "31 / 88",
        "UNKNOWN_ACTOR",
        "BLACKBOX_L2",
        "Powell",
        "field_sealed_stockpyl",
        "7 / 7",
        "11 / 11",
        "10 / 10",
        "v1.0.0-rc1",
    )
    for fact in required_facts:
        assert fact in text, f"Missing required verified fact {fact!r} in docs/08"


def test_pillar4_action_10_lines_readme_dogfooding_and_rc1_version() -> None:
    """Verifies pyproject 1.0.0rc1, composite action YAML, exact 10-line README workflow, and DF-001..009."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "1.0.0rc1"

    action_path = REPO_ROOT / ".github" / "actions" / "cge-diff" / "action.yml"
    assert action_path.is_file()
    action_yaml = yaml.safe_load(action_path.read_text(encoding="utf-8"))
    assert action_yaml["runs"]["using"] == "composite"
    for expected_input in ("subpath", "entrypoint", "base-ref", "head-ref"):
        assert expected_input in action_yaml["inputs"]

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "< 3 minutos" in readme_text
    section_match = re.search(
        r"## 🔒 GitHub Action `cge-diff` en 10 Líneas de YAML.*?```yaml\n(.*?)\n```",
        readme_text,
        flags=re.DOTALL,
    )
    assert section_match is not None, "Missing 10-line GitHub Action YAML block in README.md"
    snippet = section_match.group(1)
    snippet_lines = snippet.splitlines()
    assert len(snippet_lines) == 10, f"Expected exact 10-line YAML workflow, found {len(snippet_lines)} lines"

    parsed_workflow = yaml.safe_load(snippet)
    steps = parsed_workflow["jobs"]["cge-diff"]["steps"]
    assert steps[0]["with"]["fetch-depth"] == 0
    assert ".github/actions/cge-diff@v1.0.0-rc1" in steps[1]["uses"]

    dogfood_text = (REPO_ROOT / "docs" / "DOGFOODING_LOG.md").read_text(encoding="utf-8")
    for idx in range(1, 10):
        df_id = f"DF-00{idx}"
        assert df_id in dogfood_text, f"Missing {df_id} in docs/DOGFOODING_LOG.md"
    assert "tax_benefit_cliffs" in dogfood_text
    assert "C_Reader_Harris_Gallagher_wet_venturi_tube" in dogfood_text
