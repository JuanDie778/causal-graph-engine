# Vanguard v2 Frontier Moonshot Report: Cross-Module Piecewise Regime, Cliff & Silent-Bug Formal Auditor (`cge_audit_regimes`)

- **Worker:** `frontier-explorer`
- **Branch:** `exp/vanguard-v2-frontier-explorer` (isolated from `d01e46c`)
- **Primary Engine Module:** `cge/mcp/regime_auditor.py` (exposed via `ActorDBOracle.audit_regimes` in `cge/mcp/oracle.py` and MCP tool `cge_audit_regimes` in `cge/mcp/server.py`)
- **Showcase Package:** `examples/tax_benefit_cliffs/` (`payroll_agi.py`, `subsidy_programs.py`, `household_ledger.py`, `saas_tiers.py`, `actordb.yaml`)
- **Reproducible Benchmark Suite & Artifacts:** `benchmark/field_bench/regime_and_ai_audit/` (`silent_ai_suite.py`, `run_regime_benchmark.py`, `results/regime_audit_benchmark_v1.json`, `results/regime_audit_benchmark_v1.md`)
- **Unit & Integration Test Suite:** `tests/unit/test_vanguard_regime_cliffs.py` (`9/9` passing)
- **Decision Recommendation:** **`GO`** (`Recall = 100.0%`, `False Positive Rate = 0.0%`, `Max Python-vs-IR Agreement Error = 0.00e+00`)

---

## 1. Strategic Motivation & Why Existing Tools Are Blind

Modern quantitative Python systems—tax and public-benefit engines, B2B SaaS tiered-pricing contracts, clinical scoring calculators, underwriting policies, and engineering correlations—are overwhelmingly **piecewise-composed across multiple `.py` modules**:

1. **Module A** computes intermediate adjusted metrics (e.g., adjusted gross income with pre-tax caps, clamped SLA uptime, or Reynolds/Martinelli dimensionless groups).
2. **Module B** applies piecewise brackets, phase-out tapers, or correlation switches over Module A's output.
3. **Module C** aggregates credits, surtaxes, or rebates with their own conditional guards.

When humans or coding LLMs write or refactor such multi-module logic, four catastrophic **emergent piecewise pathologies** routinely slip past **100% passing `pytest` suites, static linters, and black-box fuzzers (Random / Hypothesis / Sobol QMC)**:

1. **Cross-Module Jump Discontinuities (`CERTIFIED_CLIFF`):** Earning `+$0.01` or adding `+1` SaaS seat triggers an instantaneous `-$1,800` or `-$1,615` drop (`STEP_CLIFF`, `DISCRETE_TIER_CLIFF`), or refactoring `<` to `<=` creates a measure-zero `POINT_DISCONTINUITY` spike strictly at $g_k(Z) = 0$ that random/Sobol continuous sampling hits with **probability zero (`0.0%`)**.
2. **Stacked Phase-Out Marginal Traps (`>100%` EMTR / `CERTIFIED_MARGINAL_TRAP`):** Even when every module is individually $C^0$-continuous and well-behaved, overlapping phase-outs across separate modules create narrow income/volume corridors where $\partial J / \partial x_i < 0$ ($\text{EMTR} = 1 - \partial J / \partial I > 100\%$).
3. **Cross-Module Dead / Shadowed Regimes (`UNREACHABLE_BRANCH`):** Upstream `Min`/`Max` clamping in Module A, `ITE` boolean composition, or reordered `if`/`elif` guards render downstream branches mathematically impossible to activate ($\Omega_{\text{branch}} = \emptyset$).
4. **Absence of Prescriptive Remediation:** Traditional static analyzers at best point to a line of code; they cannot synthesize the minimal parameter reform $\Delta X^*$ that eliminates all cliffs and marginal traps under hard fiscal budget constraints.

Directly advancing **Pilar 2 (Reto 3: Silent AI Refactoring Bugs)**, **Pilar 3b (Verifiable Upstream OSS Findings)**, **Problemática P4 (Hybrid Piecewise/SMT + Continuous Optimization)**, and **Horizonte Moonshot `v2.0` (Benefit Cliffs `>100%` EMTR)** from `docs/HOJA_DE_RUTA_CONCEPTUAL.md`, `cge_audit_regimes` turns ActorDB into a **Zero-Config Formal Regime & Cliff Auditor + Prescriptive Policy Synthesizer**.

---

## 2. Mathematical Formulation & Zero-False-Positive Architecture

Given an ActorDB causal model $\mathcal{M} = \langle U, X, V_{\text{num}}, V_{\text{logic}}, \mathcal{F}, \mathcal{C}, \mathcal{G} \rangle$ with leaf vector $Z = (U, X) \in \Omega_{\text{hard}}$ and target mechanism $J(Z)$, `cge_audit_regimes` executes a 5-stage purely mathematical pipeline (zero LLM calls, zero `eval`/`exec`, zero repository-specific heuristics):

### 2.1 Cross-Module Symbolic Surface Composition & Projective Canonicalization
In topological order over the causal cone $\text{Anc}(J) \cup \{J\}$, every intermediate node expression is substituted into downstream `Piecewise`, `ITE`, `Min`, `Max`, and `Abs` guards to extract exact leaf-space transition surfaces:
$$g_k(Z) = 0, \qquad k \in \{1, \dots, M\}.$$
- **Affine & Rational Normalization:** Linear surfaces $a^\top Z + b = 0$ are normalized by $\|a\|_\infty$ with canonical leading sign; compact rational comparisons $p(Z)/q(Z) \lessgtr c$ clear denominators ($p(Z) - c \cdot q(Z) = 0$) while recording $q(Z) \neq 0$ poles, avoiding polynomial GCD blowups on non-integer float exponents (`x**0.259`).
- **Projective Deduplication:** Surfaces across modules that differ by non-zero scalar factors ($\alpha \cdot g_k(Z) = 0$) are deduplicated into canonical `TransitionSurfaceSpec` records tracking full cross-module file and helper lineage.

### 2.2 Exact Deductive Dead-Branch Certification (`UNREACHABLE_BRANCH`)
Every `Piecewise` branch $(e_{m,b}, c_{m,b})$—both at raw node level (before SymPy constant-folding) and on the fully composed target $J(Z)$—is compiled (including nested `sp.ITE`, `sp.Implies`, `sp.Equivalent`) into exact Disjunctive Normal Form:
$$\Phi_{m,b}(Z) = \Phi_{\text{enclosing}}(Z) \land \bigwedge_{j < b} \neg c_{m,j}(Z) \land c_{m,b}(Z) = \bigvee_{r=1}^{R} \mathcal{K}_r(Z).$$
- **Unbounded-Safe Deductive Horizon:** Leaf variables without explicit AST/contract bounds are assigned wide open rays $[-10^{11}, +10^{11}]$ in $\Omega_{\text{deductive}}$ so unbounded variables never trigger artificial truncation false positives.
- **Dual Deductive Proof Engine:** Each conjunction $\Omega_{\text{hard}} \cap \mathcal{K}_r$ is tested via:
  1. **Motzkin Transposition MILP (`HiGHS`)** with exact piecewise-linear branch expansion (`Min`/`Max`/`Abs`/`Piecewise`, `max_branch_combinations = 160`) and integer integrality constraints (`discrete`/`boolean`), either extracting a verified witness $z^* \in \Omega_{\text{hard}} \cap \mathcal{K}_r$ or proving $\tau^* \le 10^{-12}$ (`PROVEN_EMPTY`).
  2. **Outward-Rounded Interval Branch-and-Bound (`_prove_by_interval_bnb`)** for nonlinear guards.
- **Path-Forked Soundness Theorem:** When `ASTFunctionToSymPy` forks a sequential Python `if` statement across $K$ upstream `Piecewise` paths $P_1, \dots, P_K$, the source branch's reachable domain is $\Omega_{\text{branch}} = \bigcup_{k=1}^K \Omega_{P_k}$. By exact Boolean set algebra:
  $$\bigcup_{k=1}^{K} \Omega_{P_k} = \emptyset \iff \forall k \in \{1, \dots, K\}, \quad \Omega_{P_k} = \emptyset.$$
  Thus `cge_audit_regimes` emits `UNREACHABLE_BRANCH` (`seal: "PROVEN"`) **if and only if every path fork $P_k$ is deductively `PROVEN_EMPTY`** (never if any fork is `REACHABLE` or `UNKNOWN`).

### 2.3 Multi-Scale Live-Python Cliff Certification (`0.0%` False Positive Rate)
Candidate boundary points $z^* \in \Omega_{\text{explore}}$ with $g_k(z^*) = 0$ are discovered via:
1. **HiGHS MILP Facet Maximization:** For affine surfaces and piecewise-linear targets, maximizing $|J^+(z) - J^-(z)|$ directly along the hyperplane $g_k(z) = 0$—instantly pinpointing **narrow multi-condition cliffs** (e.g., `filing_status == 1` and `dependents >= 2` on a tiny subset of the facet) that random/Sobol sampling misses.
2. **Exact Affine $O(1)$ Differentiation & Brent Bracketed Root Solving:** Across nominal, Sobol-32, and integer-corner slices for nonlinear/transcendental surfaces (e.g., Reynolds, Froude, and Martinelli boundaries).

Every candidate boundary $z^*$ along variable $z_i$ is then subjected to **3-Scale Empirical Ground-Truth Cross-Checking** directly on the **live imported Python callable** $f_{\text{py}}$ at shrinking perturbations $\epsilon_m = \epsilon_0 \cdot 10^{-2m}$ ($\epsilon_1 = 10^{-5}\Delta_i,\; \epsilon_2 = 10^{-7}\Delta_i,\; \epsilon_3 = 10^{-9}\Delta_i$):
$$\delta_m = f_{\text{py}}(z^* + \epsilon_m e_i) - f_{\text{py}}(z^* - \epsilon_m e_i), \qquad \sigma_m = f_{\text{py}}(z^*) - \tfrac{1}{2}\big[f_{\text{py}}(z^* + \epsilon_m e_i) + f_{\text{py}}(z^* - \epsilon_m e_i)\big].$$
- **True `STEP_CLIFF` vs. Steep Smooth Sigmoid / $C^0$ Hinge:** On any smooth function (even `tanh(500*(x - 1))`) or continuous cusp (`sqrt(|x - 1|)`), $|\delta_m| \to 0$ as $\epsilon_m$ shrinks by $100\times$ per step (`|\delta_3| \ll |\delta_1|`). A jump is certified as `STEP_CLIFF` **only** if $|\delta_3|$ persists above tolerance, does not decay (`|\delta_3| / |\delta_1| \ge 0.55`), maintains consistent sign across all 3 scales, and agrees with the symbolic IR jump within `rel_err <= 1e-4`.
- **Measure-Zero `POINT_DISCONTINUITY`:** When $\lim_{z_i \to z_i^{*-}} f_{\text{py}} = \lim_{z_i \to z_i^{*+}} f_{\text{py}}$ (`|\delta_3| \approx 0`) yet $f_{\text{py}}(z^*)$ spikes away from both one-sided limits across all 3 scales (`|\sigma_3| > \text{tol}`), `cge_audit_regimes` certifies a `POINT_DISCONTINUITY` (catching `<` vs `<=` boundary refactorings invisible to black-box fuzzing!).
- **Discrete Tier Cliffs (`DISCRETE_TIER_CLIFF`):** On integer actors $z_i \in \mathbb{Z}$, compares unit step $\Delta f(k) = f_{\text{py}}(k+1) - f_{\text{py}}(k)$ against both neighboring within-tier unit slopes $\Delta f(k-1)$ and $\Delta f(k+1)$, certifying non-monotonic drops and discontinuous tier repricing without echoing on adjacent integers.

### 2.4 Marginal Rate Traps (`>100%` EMTR) & Interior Monotonicity Violations
Between adjacent sorted transition roots $(r_m, r_{m+1})$ on multi-slice sweeps, `cge_audit_regimes` evaluates exact symbolic derivatives $\partial J / \partial z_i$ paired with live-Python centered finite differences at interior midpoints:
- When `income_variable` is provided, computes exact **Effective Marginal Tax/Phase-Out Rate** $\text{EMTR} = 1 - \partial J / \partial I$, certifying `CERTIFIED_MARGINAL_TRAP` whenever $\text{EMTR} > 1.0$ ($\partial J / \partial I < 0$).
- Even in **Zero-Config** mode (without `expected_monotonicity`), detects **Interior Regime Slope Sign Inversions** (`SLOPE_SIGN_INVERSION`) when a narrow interior regime reverses the dominant positive derivative of surrounding regimes.

### 2.5 Closed-Loop Prescriptive Cliff-Elimination Synthesis (`cge_solve` Bridge)
When `synthesize_repair=True` is requested over policy levers $X_{\text{rep}} \subseteq X$, `cge_audit_regimes` automatically extracts symbolic jump residuals $\Delta_k(X_{\text{rep}}) = J^+(z_k^*; X_{\text{rep}}) - J^-(z_k^*; X_{\text{rep}}) = 0$ and minimum marginal retention constraints $\partial J / \partial z_{\text{sweep}} \ge s_{\min}$ across active regimes, constructs a prescriptive repair `CausalGraph` minimizing quadratic policy deviation $\sum_{u \in X_{\text{rep}}} \big(\frac{u - u_0}{\text{scale}_u}\big)^2$ subject to all hard fiscal/budget constraints (`extra_constraints`), invokes `solve_and_certify_on_graph` (`QP`/`NLP`), and **re-audits the repaired model** to prove `post_repair_cliff_count == 0` and `post_repair_marginal_trap_count == 0` (or emits `INFEASIBLE_CERTIFIED` with a **Minimal IIS** if the fiscal budget cap makes cliff elimination mathematically impossible!).

---

## 3. Empirical Results (Zero-LLM, Zero-Smoke)

All benchmarks are fully automated and reproducible via `python benchmark/field_bench/regime_and_ai_audit/run_regime_benchmark.py` (persisted in `benchmark/field_bench/regime_and_ai_audit/results/regime_audit_benchmark_v1.json` and `.md`).

### 3.1 Showcase: Multi-Module Tax/Benefit Reform (`examples/tax_benefit_cliffs`) & SaaS Pricing
1. **3-Module Household Tax & Benefit Ledger (`payroll_agi.py` -> `subsidy_programs.py` -> `household_ledger.py`):**
   - **Pre-Repair Audit (`live_python_callable`):**
     - Certifies the **`-$1,800.00` childcare voucher step cliff** along the composed cross-module surface `magi - (42000 + 4000 * dependents) == 0` (e.g., at `earned_income = $46,000.00` with `retirement_contrib = $3,200`, `childcare_deduction = $800`, `dependents = 0`, where net income drops from `$44,361.00` to `$42,561.00`, `python_ir_agreement_err = 0.0`).
     - Certifies the **`112.65%` EMTR marginal rate trap** (`d(net_household_income)/d(earned_income) = -0.1265`) caused by stacked FICA (`7.65%`), federal income bracket (`22.0%`), ACA health subsidy taper (`18.0%`), and childcare voucher taper (`65.0%`) across 3 separate files (`7.65% + 22% + 18% + 65% = 112.65%`).
     - Certifies the **`UNREACHABLE_BRANCH` (`seal: PROVEN`, `motzkin_milp_infeasibility`)** on `capped_retirement >= 30000.0` in `subsidy_programs.py:compute_super_saver_match`, shadowed across modules by `payroll_agi.py`'s `$23,000.00` 401(k) cap (`Min(23000.0, Max(0.0, retirement_contrib))`).
   - **Closed-Loop Prescriptive Synthesis (`cge_solve` `QP` -> `CERTIFIED_OPTIMAL`, `seal: PROVEN`):**
     - Synthesizes `post_cliff_base = 3600.0` (restoring $C^0$ continuity across the eligibility boundary) and `voucher_phaseout_rate = 0.3735` (reducing maximum EMTR from `112.65%` to `7.65% + 22% + 18% + 37.35% = 85.00%`, guaranteeing `+$0.15` net retention per `+$1.00` earned).
     - Closed-loop re-audit verifies **`post_repair_cliff_count == 0`** (along `earned_income`) and **`post_repair_marginal_trap_count == 0`**.
     - Under an overly tight fiscal cap (`post_cliff_base <= 1200.0`), `cge_solve` returns **`INFEASIBLE_CERTIFIED` (`Minimal IIS`)**, proving mathematically that eliminating the cliff requires lifting the post-cliff voucher base cap.
2. **B2B SaaS Tiered Contract (`saas_tiers.py:evaluate_b2b_tiered_contract`):**
   - Certifies **`DISCRETE_TIER_CLIFF` (`-$1,615.00`)** at `seats = 99 -> 100` (retroactive whole-volume tier repricing drops ARR from `$19,305` to `$17,690`) and **`UNREACHABLE_BRANCH` (`PROVEN`)** on `sla_uptime >= 99.9` shadowed by upstream `min(sla_uptime, 99.5)`.

### 3.2 Silent AI Refactoring Suite: Head-to-Head vs. Unit Tests, Random-1000 & Sobol-1000
We constructed 10 realistic multi-module quantitative Python packages (`2–3` `.py` files each) across tax, benefits, SaaS billing, clinical dosing, insurance deductibles, cold-chain logistics, marketplace fees, energy tariffs, and credit underwriting—paired as **10 Clean Baseline Packages** + **10 Silent AI-Refactored Packages** (`20` programs total). Every buggy package introduces a realistic coding-agent refactoring defect (`<` vs `<=` point spike, retroactive whole-balance tier formula, overlapping taper EMTR trap, `Min`-cap dead branch, reordered `if`/`elif` shadowing, narrow multi-condition credit cliff, etc.) **while passing 100% of existing `pytest` unit assertions**.

| Verification Method | Recall on 10 Silent AI Bugs | False Positive Rate on 10 Clean Packages | Bugs Detected | False Alarms |
|---|---:|---:|---:|---:|
| Existing `pytest` Unit Test Suite | `0.0%` | `0.0%` | `0 / 10` | `0 / 10` |
| Random-1000 Metamorphic Differential Fuzzer (`1,000` evals/pkg) | `30.0%` | `0.0%` | `3 / 10` | `0 / 10` |
| Sobol-1000 QMC Metamorphic Differential Fuzzer (`1,000` evals/pkg) | `10.0%` | `0.0%` | `1 / 10` | `0 / 10` |
| Sobol-1000 + Unhit-Branch Coverage Heuristic | `60.0%` | **`10.0%`** | `6 / 10` | `1 / 10` |
| **ActorDB `cge_audit_regimes` (Symbolic + MILP + Live Python)** | **`100.0%`** | **`0.0%`** | **`10 / 10`** | **`0 / 10`** |

**Why Black-Box Fuzzers Fail Where `cge_audit_regimes` Succeeds:**
- Measure-zero `POINT_DISCONTINUITY` bugs (`ai_02`, `ai_08`) occur only on the exact codimension-1 manifold $g_k(Z) = 0$, which continuous Random/Sobol sampling hits with probability `0`.
- Narrow multi-condition cliffs (`ai_06`, `ai_10`) require simultaneous discrete/continuous alignment along a hyperplane facet; `cge_audit_regimes` solves for the maximum-jump facet witness directly via HiGHS MILP.
- Adding a naive unhit-branch coverage heuristic to Sobol-1000 still misses `40%` of bugs (cliffs where all branches *are* hit at wide spacing) while suffering **`10.0%` False Positives** on legitimate low-volume tail brackets (`ai_01_clean`), whereas `cge_audit_regimes` achieves **`100.0%` recall with `0.0%` FPR**.

### 3.3 Real External OSS Corpus Scan (`R-real-externo`: 71 `Piecewise` Functions)
Scanning all **71** certified `L0_L1_SYMBOLIC` `Piecewise` functions in the frozen external corpus (`70` in `fluids`, `1` in `episia`) without modifying a single byte (`184/184` SHA-256 verified):
- **`27 / 71` functions** certified with real jump discontinuities (**`106` distinct boundary witnesses**, all verified directly on `live_python_callable` with **`max_python_ir_agreement_rel_err == 0.00e+00`**).
- **`44 / 71` functions** proven $C^0$-continuous (`CONTINUOUS_HINGE`, `0` false positives), including `episia/models/parameters.py:estimate_herd_immunity` at $R_0 = 1.0$.

**Notable Real-World Upstream Findings Certified in `fluids` (Candidates for Pilar 3b Upstream Reporting):**
1. **`fluids/geometry.py:V_vertical_conical_concave` (`200.00%` jump into negative volume):** Uses `if h < abs(a): return pi*(a+h)**3/(12*a**2)` assuming `a < 0` without guarding `a > 0`; when a user passes positive `a = +10.215`, volume jumps from `-1,112.93 m³` to `+1,112.93 m³` at `h = 10.215`!
2. **`fluids/geometry.py:V_vertical_torispherical` (`139.18%` jump into negative volume):** Jumps from `-120,293` to `+47,134.2` across `k = 4.23232`.
3. **`fluids/two_phase_voidage.py:Kawahara` (`100.81%` jump from negative void fraction):** At microchannel pipe diameter `D = 0.00025 m`, void fraction $\alpha$ jumps from unphysical `-0.0498` to `+6.1695`.
4. **Classic Engineering Correlation Jumps Quantified Exactly:** `fluids/drag.py:Clift` (`+84.49%` at `Re = 400,000`), `fluids/fittings.py:K_run_diverging_Crane` (`-64.80%` at `D_branch = 3.431`), `fluids/two_phase.py:Lockhart_Martinelli` (`-51.07%`), and `fluids/two_phase.py:friction_factor_Kim_Mudawar` (`+32.28%` laminar-turbulent jump at `Re = 2,000`, which propagates cross-function into `Kim_Mudawar` pressure drop!).

---

## 4. Reproduction Commands

```powershell
# 1. Run unit & integration suite for cge_audit_regimes (9 tests)
python -m pytest tests/unit/test_vanguard_regime_cliffs.py -v

# 2. Run full Zero-Smoke Benchmark (Showcase + 20-pkg Silent AI Suite + 71-fn OSS Corpus Scan)
python benchmark/field_bench/regime_and_ai_audit/run_regime_benchmark.py

# 3. Verify all repository cryptographic locks & regression suites
python -m ruff check cge/diff cge/ingest_adapters cge/mcp benchmark/field_bench tests/unit tests/test_ingest_adapters.py examples run_ui.py
python benchmark/baseline_bench/generate_manifest.py --verify
python benchmark/baseline_bench/ground_truth.py --verify
python benchmark/field_bench/freeze_corpus.py --verify
python -m pytest tests/e2e_acceptance/test_integrity.py tests/e2e_acceptance/test_m5_adversarial_manifest_invariance.py -q
python -m pytest tests/unit tests/test_ingest_adapters.py golden_case/tests benchmark -m "not slow" -q
```
