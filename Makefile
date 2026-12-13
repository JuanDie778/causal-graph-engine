.PHONY: install install-dev test test-fast test-unit test-e2e test-full or_bench fidelity lint verify-baseline verify-field-tasks verify-field-corpus probe-e1 dry-run-e2-mock mcp diff dogfood ui clean

PY ?= python
BASE_REF ?=
LINT_PATHS = cge/diff cge/ingest_adapters cge/mcp benchmark/field_bench tests/unit tests/test_ingest_adapters.py examples run_ui.py
FAST_PATHS = tests/unit tests/test_ingest_adapters.py golden_case/tests benchmark

install:
	$(PY) -m pip install -e .

install-dev:
	$(PY) -m pip install -e ".[dev]"

test: test-fast

test-fast:
	$(PY) -m pytest $(FAST_PATHS) -m "not slow" -q

test-unit:
	$(PY) -m pytest $(FAST_PATHS) -q

test-e2e:
	$(PY) -m pytest tests/e2e_acceptance -q

test-full:
	$(PY) -m pytest -q

or_bench:
	$(PY) -m pytest benchmark/test_n8_or_bench.py -v

fidelity:
	$(PY) -m pytest benchmark/test_f10_fidelity.py -v

lint:
	$(PY) -m ruff check $(LINT_PATHS)

verify-baseline:
	$(PY) benchmark/baseline_bench/generate_manifest.py --verify
	$(PY) benchmark/baseline_bench/ground_truth.py --verify

verify-field-tasks:
	$(PY) -B benchmark/field_bench/ground_truth.py --verify

verify-field-corpus: verify-field-tasks
	$(PY) -B benchmark/field_bench/freeze_corpus.py --verify
	$(PY) -B benchmark/field_bench/generate_field_manifest.py --verify

probe-e1:
	$(PY) benchmark/field_bench/coverage_probe.py --output-dir benchmark/field_bench/results

dry-run-e2-mock:
	$(PY) -B benchmark/field_bench/agent_runner.py --provider mock --split public --arms A0 A1 --dry-run --output-dir .tmp_e2_mock

mcp:
	$(PY) -m cge.mcp --transport stdio

diff:
	$(PY) -m cge.diff --git-repo . --base-ref HEAD~1 --head-ref WORKTREE --format markdown

dogfood:
	@BASE_REF="$(BASE_REF)" $(PY) -B -c "import os, subprocess, sys, time; from cge.mcp import cge_trace; from cge.diff.__main__ import main as diff_main; t0 = time.perf_counter(); targets = (('examples/saas_governed', 0), ('golden_case', 1)); git_q = lambda *a: subprocess.run(['git', '--no-optional-locks', *a], capture_output=True, text=True); head_sha = git_q('rev-parse', '--verify', 'HEAD^{commit}').stdout.strip(); main_ref = 'main' if git_q('rev-parse', '--verify', 'main^{commit}').returncode == 0 else 'origin/main'; mb_p = git_q('merge-base', 'HEAD', main_ref); mb_sha = mb_p.stdout.strip()[:12] if mb_p.returncode == 0 and mb_p.stdout.strip() != head_sha else ''; exp = os.environ.get('BASE_REF', '').strip(); exp_bad = bool(exp) and git_q('rev-parse', '--verify', exp + '^{commit}').returncode != 0; cands = [exp, 'HEAD'] if exp else ([mb_sha] if mb_sha else []) + ['HEAD~1', 'HEAD']; r_base = lambda s: exp if exp_bad else next((r for r in cands if r and git_q('cat-file', '-e', r + ':' + s).returncode == 0), 'HEAD'); run_one = lambda s, exp_d: (tr := cge_trace(source_path=s, mode='spine'), tr.get('status') == 'OK' or sys.exit('[dogfood] cge_trace failed on %s: %s' % (s, tr)), ct := tr['compression_telemetry'], (tr.get('seal') == 'PROVEN' and len(tr.get('structural_bottlenecks') or []) >= 1 and ct.get('total_dead_nodes_count') == exp_d and ct.get('compression_factor_x', 0) > 1.0) or sys.exit('[dogfood] spine invariant regression on %s: seal=%s bottlenecks=%s total_dead=%s (expected %d) ct=%s' % (s, tr.get('seal'), tr.get('structural_bottlenecks'), ct.get('total_dead_nodes_count'), exp_d, ct)), print('[dogfood:spine] %s: seal=%s bottlenecks=%d dead=%d abstain=%d compression=%sx (-%s%%, %d->%d tok)' % (s, tr['seal'], len(tr['structural_bottlenecks']), ct['total_dead_nodes_count'], ct['total_abstained_dead_nodes_count'], ct['compression_factor_x'], ct['payload_reduction_pct'], ct['full_payload_est_tokens'], ct['returned_payload_est_tokens'])), rc := diff_main(['--git-repo', '.', '--base-ref', r_base(s), '--head-ref', 'WORKTREE', '--subpath', s, '--format', 'markdown', '--check']), rc == 0 or sys.exit(rc)); [run_one(s, d) for s, d in targets]; print('[dogfood] ALL GREEN (exec=%.2fs)' % (time.perf_counter() - t0))"

ui:
	$(PY) run_ui.py golden_case

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache', '.ruff_cache', 'build', 'dist')]"
