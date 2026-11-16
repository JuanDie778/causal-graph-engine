"""Immutable registry of the external OSS packages frozen in Phase F0 (docs/07 §2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class FrozenRepoSpec:
    """Declarative specification of an external open-source Python package in R-real-externo."""

    pkg_id: str
    domain: str
    upstream_repo: str
    commit_sha: str
    commit_date: str
    spdx_license: str
    license_file: str
    package_subdir: str
    import_root: str
    top_module: str
    root_files: Tuple[str, ...]


FROZEN_CORPUS_V0: Tuple[FrozenRepoSpec, ...] = (
    FrozenRepoSpec(
        pkg_id="amortization",
        domain="finance_loans_annuities",
        upstream_repo="roniemartinez/amortization",
        commit_sha="5bf185b2c2fc0edcefdbd96a9b55fa382ddf2e62",
        commit_date="2026-11-10T01:44:34Z",
        spdx_license="MIT",
        license_file="LICENSE",
        package_subdir="amortization",
        import_root=".",
        top_module="amortization",
        root_files=("LICENSE", "README.md", "pyproject.toml"),
    ),
    FrozenRepoSpec(
        pkg_id="stockpyl",
        domain="operations_research_inventory",
        upstream_repo="LarrySnyder/stockpyl",
        commit_sha="0bae176c9671ad73bbe1f2fbe34f503fdf48349d",
        commit_date="2026-06-10T19:07:51Z",
        spdx_license="MIT",
        license_file="LICENSE",
        package_subdir="src/stockpyl",
        import_root="src",
        top_module="stockpyl",
        root_files=("LICENSE", "README.md", "pyproject.toml", "setup.cfg", "setup.py", "requirements.txt"),
    ),
    FrozenRepoSpec(
        pkg_id="episia",
        domain="epidemiology_biostatistics_compartmental",
        upstream_repo="Xcept-Health/episia",
        commit_sha="2ded9c4b9285ded345ed0f16c15220b0985196a1",
        commit_date="2026-07-11T17:07:01Z",
        spdx_license="MIT",
        license_file="LICENSE.txt",
        package_subdir="src/episia",
        import_root="src",
        top_module="episia",
        root_files=("LICENSE.txt", "README.md", "pyproject.toml", "setup.py", "requirements.txt", "CITATION.cff"),
    ),
    FrozenRepoSpec(
        pkg_id="fluids",
        domain="process_engineering_hydraulics",
        upstream_repo="CalebBell/fluids",
        commit_sha="cf9d79612ec0ff6b5fbb8d2f238f0a3cc4456f65",
        commit_date="2026-11-14T21:31:16Z",
        spdx_license="MIT",
        license_file="LICENSE.txt",
        package_subdir="fluids",
        import_root=".",
        top_module="fluids",
        root_files=("LICENSE.txt", "AUTHORS", "README.rst", "pyproject.toml", "py.typed"),
    ),
)

FROZEN_CORPUS_BY_ID = {spec.pkg_id: spec for spec in FROZEN_CORPUS_V0}
