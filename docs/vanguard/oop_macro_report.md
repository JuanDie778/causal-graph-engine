# Vanguard v2 R&D Report — Generic Pure OOP Ingestion & `Cov_macro` Lift (`E1 v2`)

- **Verdict:** **`GO`** (All 3 pre-registered `GO` gates passed with zero silent divergences)
- **Branch:** `exp/vanguard-v2-oop-macro` (isolated from `d01e46c`; `main` untouched)
- **Evaluated Corpus:** `R-real-externo` (`benchmark/field_bench/repos/` — 184 frozen files verified by SHA-256)
- **Sobol Fidelity Standard:** `N = 64` Sobol points (`min_valid = 8`), **`max_rel_err <= 1e-6`**, **`FIDELITY_NUMERICAL_DIVERGENCE == 0`**

---

## 1. Executive Summary & Before/After Metrics (`v0 -> v1 -> v2`)

### 1.1 Apples-to-Apples Top-Level Quantitative Coverage (`1,026` Public Functions)

| Metric | `E1 v0` (Frozen Baseline) | `E1 v1` (Phase F1.5) | **`E1 v2` (Vanguard v2)** | Delta (`v1 -> v2`) | Gate Status |
|---|---:|---:|---:|---:|---|
| **`Cov_macro` (4-pkg equal-weighted)** | 10.30% | 44.21% | **`66.10%`** | **`+21.89 pp`** | **`PASS` (`>= 60.0%`)** |
| **`Cov_micro` (1,026 functions)** | 27.68% (284/1026) | 60.14% (617/1026) | **`70.27%` (721/1026)** | **`+10.14 pp` (+104 fns)** | **`PASS` (`>= 60.0%`)** |
| **Auto-discovered roots (`list_submodels()`)** | 26.30% (142/540) | 55.41% (333/601) | **`66.45%` (400/602)** | **`+11.04 pp` (+67 roots)** | **`PASS` (`>= 60.0%`)** |
| **`FIDELITY_NUMERICAL_DIVERGENCE`** | 8 | 0 | **`0`** | **`0`** | **`PASS` (`== 0`)** |

| Package (`pkg_id`) | Top-Level Quant Fns | `E1 v0` Certified (`Cov`) | `E1 v1` Certified (`Cov`) | **`E1 v2` Certified (`Cov`)** | Delta (`v1 -> v2`) |
|---|---:|---:|---:|---:|---:|
| `amortization` | 3 | 0/3 (0.00%) | 2/3 (66.67%) | **`3/3 (100.00%)`** | **`+33.33 pp` (+1)** |
| `stockpyl` | 120 | 1/120 (0.83%) | 18/120 (15.00%) | **`55/120 (45.83%)`** | **`+30.83 pp` (+37)** |
| `episia` | 114 | 6/114 (5.26%) | 26/114 (22.81%) | **`46/114 (40.35%)`** | **`+17.54 pp` (+20)** |
| `fluids` | 789 | 277/789 (35.11%) | 571/789 (72.37%) | **`617/789 (78.20%)`** | **`+5.83 pp` (+46)** |

### 1.2 Zero-Config Public OOP Class & Method Audit (`--include-oop` on `432` Methods)

| Package (`pkg_id`) | Public Classes | Public OOP Methods | Compiled (`sym` + `L2`) | Sobol-Certified (`<= 1e-6`) | `Cov_OOP` | Combined (`Top-Level + OOP`) | OOP Divergences |
|---|---:|---:|---:|---:|---:|---:|---:|
| `amortization` | 0 | 0 | 0 | 0 | N/A | **3 / 3 (100.00%)** | **0** |
| `stockpyl` | 8 | 155 | 31 (0 sym + 31 L2) | 1 (0 sym + 1 L2) | 0.65% | **56 / 275 (20.36%)** | **0** |
| `episia` | 59 | 212 | 62 (15 sym + 47 L2) | **60 (13 sym + 47 L2)** | **28.30%** | **106 / 326 (32.52%)** | **0** |
| `fluids` | 11 | 65 | 13 (6 sym + 7 L2) | **12 (6 sym + 6 L2)** | **18.46%** | **629 / 854 (73.65%)** | **0** |
| **Total / Macro** | **78** | **432** | **106 (21 sym + 85 L2)** | **73 (19 sym + 54 L2)** | **16.90% micro / 15.80% 3-pkg macro** | **794 / 1,458 (54.46% micro / 56.63% macro)** | **0** |

---

## 2. Scientific R&D Cycles (`Hypothesis -> Prototype -> Measurement -> Iterate/GO`)

1. **Root-Cause Failure Census (Pre-Prototype):**
   - Static AST inspection of the 409 uncertified top-level entrypoints in `E1 v1` revealed that **73+ functions** (`stockpyl`: 35, `fluids`: 35, `episia`: 3) computed pure scalar formulas/algorithms on numeric inputs and failed *solely* because they returned fixed-arity numeric `tuple`s (previously misbucketed under `COMPILE_NOMINAL_GUARD_TRIGGERED` via `ValueError("... returned unsupported type 'tuple'")`).
   - **18+ functions** in `episia` computed pure biostatistical/epidemiological formulas on scalar inputs and returned pure `@dataclass` value-objects (`ConfidenceInterval`, `ProportionResult`, `RiskRatioResult`, `OddsRatioResult`, `SampleSizeResult`, `DiagnosticResult`).
   - `amortization` missed 100% coverage due to a single pure bounded `NamedTuple` row-stream generator (`yield ScheduleRow(...)`).
   - Additional clusters failed on integer sequence repetition (`[x] * n`), integer-keyed lookup dictionaries (`d[code]`), discrete zero-poles (`round(0.5) == 0` under Sobol sampling), and sequential `=None` guards (`if a is None: raise` followed by `if b is None and c is None: raise`).

2. **Cycle 1 Measurement:**
   - Implemented `_VanguardRepoASTExtractor`, `_VanguardSafeASTInterpreter`, `_VanguardASTFunctionToSymPy`, structured return projections, and OOP `ClassName.method` submodel synthesis.
   - Objective measurement on `R-real-externo`: top-level jumped immediately to **`Cov_micro = 70.18%` (`720/1026`), `Cov_macro = 66.06%`, `0` divergences**, while OOP certified `16/432`.
   - Diagnostics on Cycle 1 OOP failures pinpointed two exact generic bottlenecks: a 3-vs-4 tuple unpack in `_resolve_oop_submodel_spec` when extracting `__init__` order constraints (blocking 276 OOP methods) and double-underscore AST target rejection (`__cge_self` / `super().__post_init__`) in the safe AST interpreter (blocking 61 `@dataclass` methods).

3. **Cycle 2 Iteration & `GO`:**
   - Fixed the 4-tuple unpack, switched the synthetic receiver variable to `_cge_self`, enabled `super().__init__` / `super().__post_init__` MRO dispatch in `_get_object_attr`, and stripped `:submodel` prior to `Path.exists()` in `cge/ingest_adapters/engine.py` (fixing Windows Python 3.14 NTFS Alternate Data Stream `[WinError 267]`).
   - Objective measurement on `R-real-externo`: top-level reached **`Cov_micro = 70.27%` (`721/1026`), `Cov_macro = 66.10%`**, and OOP certification surged **4.5x** from `16/432` to **`73/432` (`60` in `episia`, `12` in `fluids`, `1` in `stockpyl`)** with **`0` numerical divergences** across all `794` certified entrypoints.

---

## 3. Generic Compiler & Adapter Architecture (Zero Ad-Hoc Rules)

All improvements live strictly in `cge/ingest_adapters/generic_adapter.py` and `cge/ingest_adapters/engine.py` with **zero `eval`/`exec`**, **zero frozen-file edits**, and **zero package/domain-specific identifiers**:

1. **Static Intra-Package Class & Value-Object Semantics (`_StaticClassMeta`, `_SafeASTInstance`, `_SafeNamedTupleInstance`):**
   - Extracts `@dataclass` fields (`field(default=..., default_factory=...)`), `NamedTuple` schemas, class constants, inheritance MRO, `@property` getters/setters, `@staticmethod`, `@classmethod`, `__init__`, and `__post_init__` across intra-package module imports.
   - Enables both **symbolic inlining** (`_SymbolicInstance` in `_VanguardASTFunctionToSymPy` -> `PROVEN` `L0_L1_SYMBOLIC`) and **bounded pure AST execution** (`_VanguardSafeASTInterpreter` -> `SAMPLED_VERIFIED` `L2_SAFE_AST_SIMULATION`), including `super()`, `isinstance()`, `getattr()`, `hasattr()`, `setattr()`, `vars()`, and `dataclasses.asdict`/`astuple`/`replace`.
2. **Pure OOP Submodel Synthesis & Routing (`pkg:ClassName.method`):**
   - `GenericPackageAdapter.list_oop_submodels()` and `_resolve_oop_submodel_spec("ClassName.method")` expose public methods/properties of pure classes as first-class causal submodels, combining constructor and method leaf parameters (with deterministic `init_<param>` disambiguation on collisions and `_DEFAULT_VALUES`/property discovery for `**kwargs` constructors).
   - `RepositoryCausalEngine.resolve_adapter_source` routes `pkg:ClassName.method` and `generic://<path>:ClassName.method` directly to `ActorDBOracle` while preventing Windows NTFS ADS `WinError 267`.
3. **Deterministic Structured Return Projections (`GenericPackageAdapter.project_return_value`):**
   - Uniformly projects fixed-arity `tuple` slots (`tuple_index`), nested `@dataclass`/`NamedTuple` scalar attributes (`attr_path`, filtering echoed input parameters), numeric-keyed mappings (`mapping_agg`), and bounded `yield` row/scalar streams (`generator_attr_sum`, `generator_sum`) across both compile-time symbolic-vs-L2 cross-checks and ground-truth Sobol verification (`verify_sobol_fidelity` / `verify_oop_sobol_fidelity`).
   - Preserves strict rejection (`FIDELITY_NON_SCALAR_RETURN`) whenever an unprojected scalar graph encounters a non-scalar runtime return.
4. **Domain, Discrete Type & Guard Discovery:**
   - Infers discrete integer types transitively from sequence repetition (`[x] * n`), array shape constructors (`zeros(n)`), and integer-keyed static lookup dicts (`TABLE[k]`, automatically bounding `[min(keys), max(keys)]`), while guarding discrete `0` poles against banker's rounding (`round(0.5) == 0`).
   - Resolves sequential unconditional `is None` and conjunctive `a is None and b is None` guards to prioritize feasible optional-parameter regimes, and cross-checks every `L0_L1_SYMBOLIC` graph against L2 simulation (`<= 1e-7`) at compile time.

---

## 4. Failure Pareto Evolution (`v1 -> v2`) & Theoretical Boundaries

| Failure Code (Top-Level `1,026` Fns) | `E1 v1` | **`E1 v2`** | Delta (`v1 -> v2`) | Remaining Structural Cause |
|---|---:|---:|---:|---|
| `COMPILE_NOMINAL_GUARD_TRIGGERED` | 130 | **25** | **-105 (-80.8%)** | Multi-parameter coupled nonlinear feasibility cones without defaults |
| `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION` | 5 | **0** | **-5 (-100.0%)** | Eliminated (`yield` generators & pure `with` contexts supported) |
| `COMPILE_EXTERNAL_CALL_UNSUPPORTED` | 118 | **98** | **-20 (-16.9%)** | `pandas`, `networkx`, `matplotlib`/`plotly`, `datetime`, file I/O |
| `COMPILE_NON_NUMERIC_PARAM_DEFAULT` | 122 | **143** | **+21** *(reclassified + residual)* | Required array/dict/DataFrame/model-object inputs (`P3` / tabular boundary) |
| `COMPILE_O2_STATE_OR_OBJECT_ATTR` | 22 | **27** | **+5** | External library object mutation (`SupplyChainNetwork` / `DataFrame` methods) |
| `FIDELITY_NUMERICAL_DIVERGENCE` | **0** | **0** | **0** | Zero silent divergences preserved |

On the **359 uncertified OOP methods** (`432 - 73`), the remaining boundaries are genuinely non-scalar/stateful OOP patterns: external library calls (`152`: `pandas.DataFrame` exporters like `to_dataframe()`, `datetime`, `plotly`/`matplotlib` plotters, `networkx` graph algorithms in `stockpyl`), non-numeric container/object constructor requirements (`80`: `TimeSeriesResult(values=...)`, `ModelResult(parameters=...)`, `Polyfun` array tables), coupled constructor guards (`68`), and zero-parameter state getters (`33`).

---

## 5. Reproduction & Verification Commands (PowerShell)

```powershell
# 1. Lint & formatting check
python -m ruff check cge/diff cge/ingest_adapters cge/mcp benchmark/field_bench tests/unit tests/test_ingest_adapters.py examples run_ui.py

# 2. Frozen corpus & baseline SHA-256 integrity checks
python benchmark/baseline_bench/generate_manifest.py --verify
python benchmark/baseline_bench/ground_truth.py --verify
python benchmark/field_bench/freeze_corpus.py --verify

# 3. Adversarial manifest invariance & e2e integrity tests
python -m pytest tests/e2e_acceptance/test_integrity.py tests/e2e_acceptance/test_m5_adversarial_manifest_invariance.py -q

# 4. Unit, adapter, golden_case & Vanguard v2 OOP/macro test suite
python -m pytest tests/unit tests/test_ingest_adapters.py golden_case/tests benchmark -m "not slow" -q

# 5. Verify or re-run full E1 v2 top-level + OOP probe
python benchmark/field_bench/coverage_probe.py --verify-report benchmark/field_bench/results/e1_coverage_v2.json
python benchmark/field_bench/coverage_probe.py --tag v2 --include-oop
```
