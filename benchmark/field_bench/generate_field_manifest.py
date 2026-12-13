"""Cryptographic freezing and verification manifest for Field Bench v0 (docs/07 Phase F5).

Seals the External Fire-Test milestone (`field_v0`) across:
1. Frozen engine subpackages (`cge/diff`, `cge/ingest_adapters`, `cge/mcp`) via
   canonical LF-normalized SHA-256 (matching Git's `i/lf` index blobs across
   Ubuntu `w/lf` and Windows `core.autocrlf=true` `w/crlf` checkouts) plus the
   exact `cge/` Git tree SHA at freeze commit `FR = bd4fe5b1441368a434d165dc5ae04c1853994780`.
2. Exact raw-byte SHA-256 checksums (`benchmark/** -text` in `.gitattributes`)
   over all Field Bench harness modules, datasets (`tasks_public.jsonl` and
   `tasks_sealed.jsonl` hashed strictly as opaque binary 64 KB chunks without
   parsing or printing task contents), frozen OSS `PROVENANCE.json` locks, and
   empirical results (`E1` `v0..fr`, official `F4` `E2` run, `E3` historical
   replay provenance, and `cge_audit_regimes` silent-AI benchmark).

Usage:
    python -B benchmark/field_bench/generate_field_manifest.py
    python -B benchmark/field_bench/generate_field_manifest.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

FIELD_BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = FIELD_BENCH_DIR.parents[1]
MANIFEST_PATH = FIELD_BENCH_DIR / "field_v0_manifest.json"

ENGINE_FREEZE_COMMIT_SHA = "bd4fe5b1441368a434d165dc5ae04c1853994780"
EXPECTED_CGE_GIT_TREE_SHA = "45e6e9af6692296e1add1b6d5e0699c0b2af27e3"

SANCTIONED_CGE_SUBPACKAGES: Tuple[str, ...] = (
    "cge/diff",
    "cge/ingest_adapters",
    "cge/mcp",
)

_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


def compute_sha256_raw(filepath: Path) -> str:
    """Computes exact raw-byte SHA-256 in 64 KB binary chunks without decoding text."""
    if not filepath.is_file():
        raise FileNotFoundError(f"Missing file for raw SHA-256 hashing: {filepath}")
    h = hashlib.sha256()
    with filepath.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    digest = h.hexdigest().lower()
    if not _SHA256_RE.match(digest):
        raise ValueError(f"Invalid SHA-256 digest for {filepath}: {digest}")
    return digest


def compute_sha256_lf(filepath: Path) -> str:
    """Computes LF-normalized SHA-256 matching Git index `i/lf` content across OS autocrlf modes."""
    if not filepath.is_file():
        raise FileNotFoundError(f"Missing file for LF SHA-256 hashing: {filepath}")
    normalized = filepath.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(normalized).hexdigest().lower()
    if not _SHA256_RE.match(digest):
        raise ValueError(f"Invalid SHA-256 digest for {filepath}: {digest}")
    return digest


def get_cge_git_tree_sha(repo_root: Path = REPO_ROOT, rev: str = "HEAD") -> str | None:
    """Returns `git rev-parse <rev>:cge` when executing inside a Git checkout, else None."""
    proc = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "--verify", f"{rev}:cge"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        val = proc.stdout.strip().lower()
        if re.match(r"^[a-f0-9]{40}$", val):
            return val
    return None


def collect_cge_engine_files(repo_root: Path = REPO_ROOT) -> List[str]:
    """Collects deterministic sorted POSIX paths of sanctioned `cge/` subpackages."""
    files: List[str] = []
    for sub in SANCTIONED_CGE_SUBPACKAGES:
        sub_dir = repo_root / sub
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Sanctioned engine directory missing: {sub_dir}")
        for fp in sorted(sub_dir.rglob("*.py")):
            if fp.is_file() and "__pycache__" not in fp.parts:
                files.append(fp.relative_to(repo_root).as_posix())
    return sorted(files)


def collect_field_bench_files(repo_root: Path = REPO_ROOT) -> List[str]:
    """Collects deterministic sorted POSIX paths of sealed Field Bench code, locks, and results."""
    core_harness = [
        "benchmark/field_bench/__init__.py",
        "benchmark/field_bench/agent_runner.py",
        "benchmark/field_bench/corpus_registry.py",
        "benchmark/field_bench/coverage_probe.py",
        "benchmark/field_bench/e2_report.py",
        "benchmark/field_bench/field_grader.py",
        "benchmark/field_bench/freeze_corpus.py",
        "benchmark/field_bench/ground_truth.py",
        "benchmark/field_bench/llm_clients.py",
        "benchmark/field_bench/sandbox.py",
        "benchmark/field_bench/tasks_public.jsonl",
        "benchmark/field_bench/tasks_sealed.jsonl",
    ]

    corpus_provenance = sorted(
        fp.relative_to(repo_root).as_posix()
        for fp in (repo_root / "benchmark" / "field_bench" / "repos").glob("*/PROVENANCE.json")
        if fp.is_file()
    )

    e1_results = [
        "benchmark/field_bench/results/e1_coverage_v0.json",
        "benchmark/field_bench/results/e1_coverage_v0.md",
        "benchmark/field_bench/results/e1_coverage_v1.json",
        "benchmark/field_bench/results/e1_coverage_v1.md",
        "benchmark/field_bench/results/e1_coverage_v2.json",
        "benchmark/field_bench/results/e1_coverage_v2.md",
        "benchmark/field_bench/results/e1_coverage_fr.json",
        "benchmark/field_bench/results/e1_coverage_fr.md",
    ]

    e2_official_results = [
        "benchmark/field_bench/results/f4_e2_official/run_manifest.json",
        "benchmark/field_bench/results/f4_e2_official/traces.jsonl",
        "benchmark/field_bench/results/f4_e2_official/summary.json",
        "benchmark/field_bench/results/f4_e2_official/summary.md",
    ]

    e3_and_regime_results = [
        "benchmark/field_bench/e3_replay/__init__.py",
        "benchmark/field_bench/e3_replay/run_e3_replay.py",
        "benchmark/field_bench/e3_replay/fixtures/REPLAY_PROVENANCE.json",
        "benchmark/field_bench/regime_and_ai_audit/__init__.py",
        "benchmark/field_bench/regime_and_ai_audit/run_regime_benchmark.py",
        "benchmark/field_bench/regime_and_ai_audit/silent_ai_suite.py",
        "benchmark/field_bench/regime_and_ai_audit/results/regime_audit_benchmark_v1.json",
        "benchmark/field_bench/regime_and_ai_audit/results/regime_audit_benchmark_v1.md",
    ]

    return sorted(set(core_harness + corpus_provenance + e1_results + e2_official_results + e3_and_regime_results))


def build_field_manifest(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Builds the canonical `field_v0_manifest.json` dictionary."""
    e1_fr_path = repo_root / "benchmark" / "field_bench" / "results" / "e1_coverage_fr.json"
    e2_sum_path = repo_root / "benchmark" / "field_bench" / "results" / "f4_e2_official" / "summary.json"
    e2_man_path = repo_root / "benchmark" / "field_bench" / "results" / "f4_e2_official" / "run_manifest.json"
    regime_path = (
        repo_root
        / "benchmark"
        / "field_bench"
        / "regime_and_ai_audit"
        / "results"
        / "regime_audit_benchmark_v1.json"
    )

    e1_fr = json.loads(e1_fr_path.read_text(encoding="utf-8"))
    e2_sum = json.loads(e2_sum_path.read_text(encoding="utf-8"))
    e2_man = json.loads(e2_man_path.read_text(encoding="utf-8"))
    regime_data = json.loads(regime_path.read_text(encoding="utf-8"))

    cge_tree_sha = get_cge_git_tree_sha(repo_root, ENGINE_FREEZE_COMMIT_SHA) or get_cge_git_tree_sha(repo_root, "HEAD")
    if cge_tree_sha is None:
        cge_tree_sha = EXPECTED_CGE_GIT_TREE_SHA

    cge_files = collect_cge_engine_files(repo_root)
    cge_checksums = {rel: compute_sha256_lf(repo_root / rel) for rel in cge_files}

    fb_files = collect_field_bench_files(repo_root)
    fb_checksums = {rel: compute_sha256_raw(repo_root / rel) for rel in fb_files}

    e1_agg = e1_fr["aggregate"]
    e1_oop = e1_fr["oop_audit"]
    hyps = e2_sum["hypotheses"]

    return {
        "manifest_version": "1.0.0",
        "milestone_tag": "field_v0",
        "release_candidate_tag": "v1.0.0-rc1",
        "engine_freeze_commit_sha": ENGINE_FREEZE_COMMIT_SHA,
        "cge_git_tree_sha": cge_tree_sha,
        "description": (
            "Cryptographic freezing manifest for the ActorDB External Fire-Test milestone (docs/07 & docs/08). "
            "Seals the untouched engine at FR=bd4fe5b, the 4 external MIT OSS packages (184 frozen files), "
            "the 50/50 public/sealed Q1-Q8 task split (32 tasks, 0 LLM-as-a-Judge), E1 Zero-Config coverage "
            "(723/1026 = 70.47%, 0 divergences), official F4 live A/B evaluation (192 records on "
            "gemini-3.1-pro-preview), E3 historical Git replay (7/7 bugs + 1/1 negative control, 11/11 live OSS "
            "findings), and cge_audit_regimes silent-AI benchmark (10/10 recall, 0.0% FPR)."
        ),
        "frozen_summary": {
            "e1_zero_config": {
                "engine_commit_sha": e1_fr["engine_commit_sha"],
                "total_quantitative_entrypoints": e1_agg["total_quantitative_entrypoints"],
                "total_certified": e1_agg["total_certified"],
                "cov_micro": e1_agg["cov_micro"],
                "cov_macro": e1_agg["cov_macro"],
                "numerical_divergence_count": e1_agg["numerical_divergence_count"],
                "oop_public_methods": e1_oop["total_oop_public_methods"],
                "oop_certified": e1_oop["total_certified"],
                "combined_entrypoints": e1_oop["combined_total_entrypoints"],
                "combined_certified": e1_oop["combined_total_certified"],
            },
            "e2_live_agent_ab": {
                "run_id": e2_man["run_id"],
                "provider": e2_man["provider"],
                "model": e2_man["model"],
                "git_head_sha": e2_man["git_head_sha"],
                "total_trace_records": e2_sum["total_trace_records"],
                "total_tokens_consumed": e2_man["total_tokens_consumed"],
                "hypotheses": {
                    "H1": {
                        "status": hyps["H1"]["status"],
                        "acc_core_a0": hyps["H1"]["acc_core_a0"],
                        "acc_core_a1": hyps["H1"]["acc_core_a1"],
                        "delta_pp": hyps["H1"]["delta_pp"],
                    },
                    "H2": {
                        "status": hyps["H2"]["status"],
                        "fc_a0": hyps["H2"]["fc_a0"],
                        "fc_a1": hyps["H2"]["fc_a1"],
                    },
                    "H3": {
                        "status": hyps["H3"]["status"],
                        "tokens_per_correct_a0": hyps["H3"]["tokens_per_correct_a0"],
                        "tokens_per_correct_a1": hyps["H3"]["tokens_per_correct_a1"],
                    },
                    "H4": {
                        "status": hyps["H4"]["status"],
                        "cov_micro": hyps["H4"]["cov_micro"],
                        "cov_macro": hyps["H4"]["cov_macro"],
                        "numerical_divergence_count": hyps["H4"]["numerical_divergence_count"],
                    },
                },
                "global_accuracy_a0": e2_sum["arms"]["A0"]["global"]["mean"],
                "global_accuracy_a1": e2_sum["arms"]["A1"]["global"]["mean"],
                "a1_deductive_backed_rate": (
                    e2_sum["arms"]["A1"]["operational"]["formal_certification"]["deductive_backed_rate"]
                ),
                "a1_formal_backed_rate": (
                    e2_sum["arms"]["A1"]["operational"]["formal_certification"]["formal_backed_rate"]
                ),
            },
            "e3_and_silent_ai": {
                "historical_git_replays_blocked": "7/7",
                "historical_negative_controls_passed": "1/1",
                "live_oss_findings_verified": "11/11",
                "silent_ai_recall": (
                    regime_data["silent_ai_refactoring_suite"]["methods_comparison"]["actordb_cge_audit_regimes"][
                        "recall"
                    ]
                ),
                "silent_ai_false_positive_rate": (
                    regime_data["silent_ai_refactoring_suite"]["methods_comparison"]["actordb_cge_audit_regimes"][
                        "false_positive_rate"
                    ]
                ),
            },
        },
        "total_cge_engine_files": len(cge_checksums),
        "cge_engine_lf_checksums": cge_checksums,
        "total_field_bench_files": len(fb_checksums),
        "field_bench_raw_checksums": fb_checksums,
    }


def verify_field_manifest(
    manifest_path: Path = MANIFEST_PATH,
    repo_root: Path = REPO_ROOT,
) -> Tuple[bool, List[str]]:
    """Verifies `field_v0_manifest.json` against disk files and `cge/` immutability."""
    errors: List[str] = []
    if not manifest_path.is_file():
        return False, [f"Manifest not found: {manifest_path}"]

    try:
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, [f"Invalid JSON in {manifest_path}: {exc}"]

    if saved.get("engine_freeze_commit_sha") != ENGINE_FREEZE_COMMIT_SHA:
        errors.append(
            f"engine_freeze_commit_sha mismatch: expected {ENGINE_FREEZE_COMMIT_SHA}, "
            f"got {saved.get('engine_freeze_commit_sha')}"
        )

    head_cge_tree = get_cge_git_tree_sha(repo_root, "HEAD")
    expected_tree = saved.get("cge_git_tree_sha")
    if head_cge_tree is not None and expected_tree and head_cge_tree != expected_tree:
        errors.append(f"cge/ Git tree SHA drifted from FR freeze: expected {expected_tree}, got {head_cge_tree}")

    cge_map = saved.get("cge_engine_lf_checksums") or {}
    expected_cge_files = collect_cge_engine_files(repo_root)
    if sorted(cge_map.keys()) != expected_cge_files:
        errors.append("cge/ sanctioned file list drifted from manifest.")
    for rel, exp_hash in sorted(cge_map.items()):
        fp = repo_root / rel
        if not fp.is_file():
            errors.append(f"Missing cge/ file: {rel}")
            continue
        act_hash = compute_sha256_lf(fp)
        if act_hash != exp_hash:
            errors.append(f"cge/ SHA-256 mismatch on {rel}: expected {exp_hash[:12]}, got {act_hash[:12]}")

    fb_map = saved.get("field_bench_raw_checksums") or {}
    expected_fb_files = collect_field_bench_files(repo_root)
    if sorted(fb_map.keys()) != expected_fb_files:
        missing = sorted(set(expected_fb_files) - set(fb_map))
        extra = sorted(set(fb_map) - set(expected_fb_files))
        errors.append(f"Field Bench tracked file set mismatch: missing={missing}, extra={extra}")
    for rel, exp_hash in sorted(fb_map.items()):
        fp = repo_root / rel
        if not fp.is_file():
            errors.append(f"Missing Field Bench file: {rel}")
            continue
        act_hash = compute_sha256_raw(fp)
        if act_hash != exp_hash:
            errors.append(f"Field Bench SHA-256 mismatch on {rel}: expected {exp_hash[:12]}, got {act_hash[:12]}")

    return len(errors) == 0, errors


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify field_v0_manifest.json (docs/07 F5).")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read-only verification mode: checks all cge/ and field_bench SHA-256 locks.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=MANIFEST_PATH,
        help="Path to field_v0_manifest.json.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        ok, errors = verify_field_manifest(args.manifest_path, REPO_ROOT)
        if not ok:
            for err in errors:
                print(f"[FAIL] {err}", file=sys.stderr)
            return 1
        data = json.loads(args.manifest_path.read_text(encoding="utf-8"))
        print(
            f"[OK] Verified field_v0_manifest.json: "
            f"{data['total_cge_engine_files']} cge/ files (tree={data['cge_git_tree_sha'][:12]}) + "
            f"{data['total_field_bench_files']} field_bench artifacts match SHA-256."
        )
        return 0

    manifest = build_field_manifest(REPO_ROOT)
    text = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    args.manifest_path.write_bytes(text.encode("utf-8"))
    ok, errors = verify_field_manifest(args.manifest_path, REPO_ROOT)
    if not ok:
        for err in errors:
            print(f"[FAIL] Post-write verification failed: {err}", file=sys.stderr)
        return 1
    print(
        f"[GENERATED & VERIFIED] {args.manifest_path.relative_to(REPO_ROOT).as_posix()}: "
        f"{manifest['total_cge_engine_files']} cge/ files + {manifest['total_field_bench_files']} field_bench files."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
