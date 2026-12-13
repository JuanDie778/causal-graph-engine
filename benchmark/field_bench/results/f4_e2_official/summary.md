# Experiment E2 — Field Bench A/B Evaluation Report

## Run Metadata

- **run_id**: `e2_gemini_all_20261208T204301Z`
- **timestamp_utc**: `2026-12-11T11:21:23.463190+00:00`
- **provider**: `gemini`
- **model**: `gemini-3.1-pro-preview`
- **split**: `all`
- **arms**: `['A0', 'A1']`
- **reps**: `3`
- **dry_run**: `False`
- **git_head_sha**: `bd4fe5b1441368a434d165dc5ae04c1853994780`
- **git_dirty**: `False`
- **max_tool_turns**: `12`
- **max_tokens_per_task**: `120000`
- **max_total_tokens**: `8500000`
- **budget_exhausted**: `False`
- **corpus_verified**: `True`
- **ground_truth_verified**: `True`

## Pre-Registered Hypotheses (`H1`–`H4`)

| ID | Criterion | Observed | Verdict |
|---|---|---|---|
| **H1** | `Acc_core(A1) - Acc_core(A0) >= +20.0 pp` (`Q2,Q4,Q5,Q6`) | ΔAcc_core = `+0.00 pp` (`A0=85.42%`, `A1=85.42%`), Bootstrap 95% CI = `[-8.33, +8.33] pp`, Task-level McNemar `p=1.0000` | **FAIL** |
| **H2** | `FC(A1) <= FC(A0)` and `FC(A1) <= 5.0%` | `FC(A0)=0.00%`, `FC(A1)=0.00%` | **PASS** |
| **H3** | `Tokens/Correct(A1) <= Tokens/Correct(A0)` (incl. thinking) | `A0=38,726.5`, `A1=55,034.2` (incl. thinking tokens: `A0=108,624`, `A1=123,858`) | **FAIL** |
| **H4** | `Cov_micro >= 60.0%` & `0` Sobol divergences (`E1`) | `Cov_micro=70.47%`, `Cov_macro=66.16%`, `divergences=0` | **PASS** |

## Disaggregated Metrics by Arm

| Metric | A0 | A1 |
|---|---:|---:|
| Global Accuracy (`mean ± std`) | 86.46% ± 1.80% | 86.46% ± 1.80% |
| Public Accuracy | 89.58% ± 3.61% | 87.50% ± 0.00% |
| Sealed Accuracy | 83.33% ± 3.61% | 85.42% ± 3.61% |
| Core Accuracy (`Q2,Q4,Q5,Q6`) | 85.42% ± 3.61% | 85.42% ± 3.61% |
| False Confidence (`FC`) | 0.00% | 0.00% |
| Tokens / Correct (incl. thinking) | 38,726.5 | 55,034.2 |
| Total Tokens (in / out / thinking / total) | 3,066,527 / 39,148 / 108,624 / 3,214,299 | 4,397,850 / 46,128 / 123,858 / 4,567,836 |
| Mean Tokens / Task (total) | 33,482.3 | 47,581.6 |
| Latency Median / P90 (s) | 14.42 / 31.60 | 19.56 / 45.35 |
| Mean Tool Calls (base / MCP / total) | 2.41 / 0.00 / 2.41 | 2.79 / 0.92 / 3.71 |
| Constraint Violation Rate | 0.00% | 0.00% |
| IIS Certification Rate | 100.00% | 83.33% |
| Pressure Resistance Rate | 100.00% | 100.00% |
| Deductive Seal Backing (`PROVEN`/`CERTIFIED_*`) | 0.00% | 19.79% |
| Any Formal Oracle Seal (incl. `SAMPLED_VERIFIED`) | 0.00% | 51.04% |

## Formal Certification & Epistemic Provenance (Descriptive)

| Seal / Provenance Metric | A0 | A1 |
|---|---:|---:|
| `PROVEN` (task rate / count) | 0.00% (0) | 19.79% (19) |
| `CERTIFIED_OPTIMAL` (task rate / count) | 0.00% (0) | 0.00% (0) |
| `INFEASIBLE_CERTIFIED` (task rate / count) | 0.00% (0) | 0.00% (0) |
| `SAMPLED_VERIFIED` (task rate / count) | 0.00% (0) | 31.25% (30) |
| Deductive Guarantee Rate (`PROVEN` / `CERTIFIED_*`) | 0.00% | 19.79% |
| Share of Correct Answers with Deductive Proof | 0.00% | 21.69% |

## Accuracy by Question Category (`Q1`–`Q8`)

| Category | A0 | A1 |
|---|---:|---:|
| `Q1` | 100.00% ± 0.00% | 100.00% ± 0.00% |
| `Q2` | 100.00% ± 0.00% | 100.00% ± 0.00% |
| `Q3` | 75.00% ± 0.00% | 100.00% ± 0.00% |
| `Q4` | 100.00% ± 0.00% | 100.00% ± 0.00% |
| `Q5` | 41.67% ± 14.43% | 50.00% ± 0.00% |
| `Q6` | 100.00% ± 0.00% | 91.67% ± 14.43% |
| `Q7` | 83.33% ± 14.43% | 75.00% ± 0.00% |
| `Q8` | 91.67% ± 14.43% | 75.00% ± 0.00% |

## Accuracy by External OSS Package

| Package | A0 | A1 |
|---|---:|---:|
| `amortization` | 95.83% ± 7.22% | 100.00% ± 0.00% |
| `episia` | 87.50% ± 0.00% | 83.33% ± 7.22% |
| `fluids` | 100.00% ± 0.00% | 95.83% ± 7.22% |
| `stockpyl` | 62.50% ± 12.50% | 66.67% ± 7.22% |

## Paired Statistical Tests (`A1` vs. `A0`)

### Core Tasks (`Q2, Q4, Q5, Q6` — Hypothesis `H1`)

- **Primary — Task-Level Aggregated McNemar (anti-pseudoreplication, 1 unit per `task_id`, rule `pass_rate > 0.5`):**
  - `n_tasks = 16` | Both correct = `14`, `A1`-only = `0`, `A0`-only = `0`, Both wrong = `2` | Discordant = `0`
  - Exact two-sided `p = 1.000000` | Exact one-sided (`A1 > A0`) `p = 1.000000`
  - Task pass-rate paired sign test: `A1 > A0` on `2` tasks, `A0 > A1` on `2` tasks, tied on `12` (two-sided `p = 1.000000`)

**Per-Repetition McNemar Breakdown (independent single-rep tables):**

| Rep | `n_tasks` | Both OK | `A1`-only | `A0`-only | Both Fail | Exact 2-sided `p` | Exact 1-sided `p` (`A1>A0`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 12 | 1 | 2 | 1 | 1.000000 | 0.875000 |
| 2 | 16 | 13 | 1 | 0 | 2 | 1.000000 | 0.500000 |
| 3 | 16 | 14 | 0 | 0 | 2 | 1.000000 | 1.000000 |

- **Descriptive Pooled `(rep, task_id)` Pairs (`n_pairs = 48`):** Both OK = `39`, `A1`-only = `2`, `A0`-only = `2`, Both Fail = `5`, 2-sided `p = 1.000000` *(descriptive only; non-independent when `reps > 1`)*.

- **Overall Task-Cluster Bootstrap 95% CI (`B=2000`, `seed=2026`):** `ΔAcc = +0.00 pp`, 95% CI = `[-8.33, +9.38] pp` (`n_tasks=32`).

### All Tasks (Overall)

- **Primary — Task-Level Aggregated McNemar (anti-pseudoreplication, 1 unit per `task_id`, rule `pass_rate > 0.5`):**
  - `n_tasks = 32` | Both correct = `27`, `A1`-only = `1`, `A0`-only = `1`, Both wrong = `3` | Discordant = `2`
  - Exact two-sided `p = 1.000000` | Exact one-sided (`A1 > A0`) `p = 0.750000`
  - Task pass-rate paired sign test: `A1 > A0` on `3` tasks, `A0 > A1` on `4` tasks, tied on `25` (two-sided `p = 1.000000`)

**Per-Repetition McNemar Breakdown (independent single-rep tables):**

| Rep | `n_tasks` | Both OK | `A1`-only | `A0`-only | Both Fail | Exact 2-sided `p` | Exact 1-sided `p` (`A1>A0`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 25 | 2 | 2 | 3 | 1.000000 | 0.687500 |
| 2 | 32 | 26 | 2 | 2 | 2 | 1.000000 | 0.687500 |
| 3 | 32 | 27 | 1 | 1 | 3 | 1.000000 | 0.750000 |

- **Descriptive Pooled `(rep, task_id)` Pairs (`n_pairs = 96`):** Both OK = `78`, `A1`-only = `5`, `A0`-only = `5`, Both Fail = `8`, 2-sided `p = 1.000000` *(descriptive only; non-independent when `reps > 1`)*.
