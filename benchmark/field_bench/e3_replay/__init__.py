"""Offline-reproducible Vanguard E3 Historical Git Replay & Live Corpus Audit suite."""
from .run_e3_replay import (
    FIXTURES_DIR,
    PROVENANCE_PATH,
    REPOS_DIR,
    run_full_e3_suite,
    run_historical_git_replays,
    run_live_corpus_audit,
    verify_fixture_provenance,
)

__all__ = [
    "FIXTURES_DIR",
    "PROVENANCE_PATH",
    "REPOS_DIR",
    "run_full_e3_suite",
    "run_historical_git_replays",
    "run_live_corpus_audit",
    "verify_fixture_provenance",
]
