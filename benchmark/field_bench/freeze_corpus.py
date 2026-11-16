"""Freeze and verify cryptographic provenance of the external OSS corpus (docs/07 Phase F0).

Usage:
    python benchmark/field_bench/freeze_corpus.py --freeze
    python benchmark/field_bench/freeze_corpus.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.field_bench.corpus_registry import FROZEN_CORPUS_V0, FrozenRepoSpec  # noqa: E402

REPOS_ROOT = Path(__file__).resolve().parent / "repos"
PROVENANCE_FILENAME = "PROVENANCE.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_tarball_bytes(spec: FrozenRepoSpec) -> bytes:
    """Downloads the immutable commit tarball from GitHub (via gh CLI or HTTPS fallback)."""
    gh_exe = shutil.which("gh")
    if gh_exe:
        proc = subprocess.run(
            [gh_exe, "api", f"repos/{spec.upstream_repo}/tarball/{spec.commit_sha}"],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout

    url = f"https://codeload.github.com/{spec.upstream_repo}/tar.gz/{spec.commit_sha}"
    req = urllib.request.Request(url, headers={"User-Agent": "actordb-field-bench/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _collect_disk_files(pkg_dir: Path) -> List[Path]:
    """Collects all snapshot files on disk, ignoring transient __pycache__ / .pyc bytecode."""
    out: List[Path] = []
    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if p.name == PROVENANCE_FILENAME and p.parent == pkg_dir:
            continue
        out.append(p)
    return out


def freeze_single_repo(spec: FrozenRepoSpec, repos_root: Path = REPOS_ROOT) -> Path:
    """Downloads, extracts verbatim bytes, and writes PROVENANCE.json for a single OSS package."""
    pkg_dir = repos_root / spec.pkg_id
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    tar_bytes = _download_tarball_bytes(spec)
    pkg_prefix = spec.package_subdir.strip("/") + "/"
    allowed_root = set(spec.root_files)

    upstream_test_files: List[str] = []
    extracted_count = 0

    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = member.name.split("/", 1)
            if len(parts) < 2:
                continue
            rel_posix = parts[1]
            if rel_posix.endswith(".py") and "test" in rel_posix.lower():
                upstream_test_files.append(rel_posix)

            should_include = (rel_posix in allowed_root) or rel_posix.startswith(pkg_prefix)
            if not should_include:
                continue

            f_obj = tf.extractfile(member)
            if f_obj is None:
                continue
            raw_bytes = f_obj.read()
            dest_path = pkg_dir / Path(rel_posix)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(raw_bytes)
            extracted_count += 1

    if extracted_count == 0:
        raise RuntimeError(f"Zero files extracted for {spec.pkg_id} ({spec.upstream_repo}@{spec.commit_sha}).")

    lic_path = pkg_dir / spec.license_file
    if not lic_path.is_file():
        raise FileNotFoundError(f"Required license file '{spec.license_file}' missing in {pkg_dir}.")

    files_map: Dict[str, Dict[str, object]] = {}
    py_hashes: Dict[str, str] = {}
    for file_path in _collect_disk_files(pkg_dir):
        rel = file_path.relative_to(pkg_dir).as_posix()
        digest = sha256_file(file_path)
        size = file_path.stat().st_size
        files_map[rel] = {"sha256": digest, "bytes": size}
        if rel.endswith(".py"):
            py_hashes[rel] = digest

    if len([k for k in py_hashes if not k.endswith("__init__.py")]) < 2:
        raise ValueError(f"Package {spec.pkg_id} violates >= 2 non-init .py modules requirement.")
    if not upstream_test_files:
        raise ValueError(f"Package {spec.pkg_id} violates upstream test suite requirement.")

    provenance = {
        "schema_version": "1.0",
        "pkg_id": spec.pkg_id,
        "domain": spec.domain,
        "upstream_repo": spec.upstream_repo,
        "upstream_url": f"https://github.com/{spec.upstream_repo}",
        "commit_sha": spec.commit_sha,
        "commit_date": spec.commit_date,
        "spdx_license": spec.spdx_license,
        "license_file": spec.license_file,
        "license_sha256": sha256_file(lic_path),
        "package_subdir": spec.package_subdir,
        "import_root": spec.import_root,
        "top_module": spec.top_module,
        "upstream_test_files_count": len(sorted(upstream_test_files)),
        "inclusion_rule": (
            f"Verbatim extraction from commit tarball {spec.commit_sha}: "
            f"all blobs under '{pkg_prefix}' plus root files {list(spec.root_files)}. "
            "Zero source modifications (Anti-Goodhart Rule, docs/07 §2.2)."
        ),
        "total_files": len(files_map),
        "total_py_files": len(py_hashes),
        "py_files_sha256": py_hashes,
        "files": files_map,
    }

    prov_path = pkg_dir / PROVENANCE_FILENAME
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return prov_path


def verify_corpus(repos_root: Path = REPOS_ROOT) -> Tuple[bool, List[str]]:
    """Verifies SHA-256 integrity, license completeness, and zero tampering across all frozen OSS repos."""
    errors: List[str] = []
    if not repos_root.is_dir():
        return False, [f"Corpus directory does not exist: {repos_root}"]

    expected_pkg_ids = {s.pkg_id for s in FROZEN_CORPUS_V0}
    actual_dirs = {p.name for p in repos_root.iterdir() if p.is_dir() and not p.name.startswith(".")}
    extra_dirs = sorted(actual_dirs - expected_pkg_ids)
    if extra_dirs:
        errors.append(f"Unexpected package directories in {repos_root}: {extra_dirs}")

    for spec in FROZEN_CORPUS_V0:
        pkg_dir = repos_root / spec.pkg_id
        prov_path = pkg_dir / PROVENANCE_FILENAME
        if not prov_path.is_file():
            errors.append(f"[{spec.pkg_id}] Missing {PROVENANCE_FILENAME} at {prov_path}")
            continue

        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        if prov.get("commit_sha") != spec.commit_sha:
            errors.append(
                f"[{spec.pkg_id}] Commit SHA mismatch: expected {spec.commit_sha}, got {prov.get('commit_sha')}"
            )
        if prov.get("spdx_license") != spec.spdx_license:
            errors.append(
                f"[{spec.pkg_id}] License mismatch: expected {spec.spdx_license}, got {prov.get('spdx_license')}"
            )

        lic_path = pkg_dir / spec.license_file
        if not lic_path.is_file():
            errors.append(f"[{spec.pkg_id}] Missing license file: {lic_path}")
        elif sha256_file(lic_path) != prov.get("license_sha256"):
            errors.append(f"[{spec.pkg_id}] License SHA-256 mismatch for {spec.license_file}")

        expected_files: Dict[str, Dict[str, object]] = prov.get("files", {})
        disk_files = {p.relative_to(pkg_dir).as_posix(): p for p in _collect_disk_files(pkg_dir)}

        missing = sorted(set(expected_files) - set(disk_files))
        unexpected = sorted(set(disk_files) - set(expected_files))
        if missing:
            errors.append(f"[{spec.pkg_id}] Missing tracked files: {missing[:5]}")
        if unexpected:
            errors.append(f"[{spec.pkg_id}] Untracked/extra files detected: {unexpected[:5]}")

        for rel, meta in expected_files.items():
            if rel not in disk_files:
                continue
            actual_sha = sha256_file(disk_files[rel])
            if actual_sha != meta.get("sha256"):
                errors.append(
                    f"[{spec.pkg_id}] SHA-256 tampering detected in '{rel}': "
                    f"expected {meta.get('sha256')}, got {actual_sha}"
                )

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify external OSS corpus provenance (docs/07 F0).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true", help="Download and freeze pinned OSS snapshots.")
    group.add_argument("--verify", action="store_true", help="Verify SHA-256 provenance of frozen OSS snapshots.")
    args = parser.parse_args()

    if args.freeze:
        for spec in FROZEN_CORPUS_V0:
            prov_path = freeze_single_repo(spec)
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            print(
                f"[FROZEN] {spec.pkg_id:14s} | {spec.upstream_repo}@{spec.commit_sha[:12]} | "
                f"files={prov['total_files']:3d} | py={prov['total_py_files']:2d} | "
                f"upstream_tests={prov['upstream_test_files_count']:2d}"
            )
        ok, errs = verify_corpus()
        if not ok:
            for e in errs:
                print(f"[ERROR] {e}", file=sys.stderr)
            return 1
        print(f"[OK] Verified {len(FROZEN_CORPUS_V0)}/{len(FROZEN_CORPUS_V0)} frozen OSS packages.")
        return 0

    ok, errs = verify_corpus()
    if not ok:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    total_files = 0
    total_py = 0
    for spec in FROZEN_CORPUS_V0:
        prov = json.loads((REPOS_ROOT / spec.pkg_id / PROVENANCE_FILENAME).read_text(encoding="utf-8"))
        total_files += int(prov["total_files"])
        total_py += int(prov["total_py_files"])
        print(
            f"[VERIFIED] {spec.pkg_id:14s} | {spec.spdx_license:4s} | sha={spec.commit_sha[:12]} | "
            f"files={prov['total_files']:3d} ({prov['total_py_files']:2d} .py)"
        )
    print(
        f"[OK] Corpus R-real-externo intact: {len(FROZEN_CORPUS_V0)} packages, "
        f"{total_files} files ({total_py} .py) SHA-256 verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
