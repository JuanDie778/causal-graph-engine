# Benchmark Report: Cross-Module Piecewise Regime, Cliff & Silent-Bug Formal Auditor (`cge_audit_regimes`)

## 1. Silent AI Refactoring Suite (10 Clean + 10 Buggy Multi-Module Packages = 20 Programs)

- **Existing Unit Test Pass Rate on Clean Packages:** `100.0%` (`10/10`)
- **Existing Unit Test Pass Rate on Buggy AI-Refactored Packages:** `100.0%` (`10/10` — 100% silent regressions!)

| Verification Method | Bug Recall (10 Silent AI Bugs) | False Positive Rate (10 Clean Packages) | Bugs Caught | False Positives |
|---|---:|---:|---:|---:|
| Existing `pytest` Unit Suite | `0.0%` | `0.0%` | `0/10` | `0/10` |
| Random-1000 Metamorphic Fuzzer | `30.0%` | `0.0%` | `3/10` | `0/10` |
| Sobol-1000 QMC Metamorphic Fuzzer | `10.0%` | `0.0%` | `1/10` | `0/10` |
| Sobol-1000 + Unhit-Branch Coverage Heuristic | `60.0%` | `10.0%` | `6/10` | `1/10` |
| **ActorDB `cge_audit_regimes` (Symbolic + MILP + Live Python)** | **`100.0%`** | **`0.0%`** | **`10/10`** | **`0/10`** |

## 2. Showcase Multi-Module Tax/Benefit & Prescriptive Cliff-Elimination Synthesis (`cge_solve`)

- **Pre-Repair Pathologies (`evaluate_household_net_income`):** `2` certified cliffs (`max_jump = $1,800.00`), `3` >100% EMTR traps (`EMTR = 112.65%`), `1` cross-module unreachable branch.
- **Prescriptive Synthesis (`cge_solve` `QP`):** `REPAIRED_CERTIFIED` (`CERTIFIED_OPTIMAL`, seal `PROVEN`), `repaired_controls = {'post_cliff_base': 3600.0, 'voucher_phaseout_rate': 0.3735}`, **`post_repair_cliff_count = 0`**, **`post_repair_marginal_trap_count = 0`**.

## 3. External OSS Corpus Scan (`R-real-externo`: 71 Certified `Piecewise` Functions)

- **Total `Piecewise` Functions Audited:** `71` (`fluids`: `70`, `episia`: `1`)
- **Functions with Live-Python-Certified Regime Cliffs (`CERTIFIED_CLIFF`):** `27` (`106` distinct boundary jump witnesses)
- **Functions Proven $C^0$-Continuous (`CONTINUOUS_HINGE` only, 0 False Positives):** `44` (including `episia:estimate_herd_immunity` at `r0 = 1.0`)
- **Max Python-vs-IR Jump Agreement Relative Error:** `0.000e+00` (`<= 1e-6`)
- **Frozen Corpus 184 SHA-256 Integrity Verified:** `True`

### Top Certified Regime Discontinuities in `R-real-externo`

| Package | Module & Function | Variable & Boundary $x^*$ | $f(x^* - \epsilon)$ | $f(x^* + \epsilon)$ | $\Delta f$ | Rel. Jump | IR Agreement Err |
|---|---|---|---:|---:|---:|---:|---:|
| `fluids` | `fluids/geometry.py:V_vertical_conical_concave` | `h = 10.215` | `-1112.93` | `1112.93` | `+2225.86` | `200.00%` | `0.00e+00` |
| `fluids` | `fluids/geometry.py:V_vertical_torispherical` | `k = 4.23232` | `-120293` | `47134.2` | `+167427` | `139.18%` | `0.00e+00` |
| `fluids` | `fluids/two_phase_voidage.py:Kawahara` | `D = 0.00025` | `-0.0497883` | `6.16952` | `+6.21931` | `100.81%` | `0.00e+00` |
| `fluids` | `fluids/particle_size_distribution.py:pdf_Gates_Gaudin_Schuhman` | `d = 1.67675` | `4.70553` | `0` | `-4.70553` | `100.00%` | `0.00e+00` |
| `fluids` | `fluids/two_phase_voidage.py:Graham` | `D = 7.12609` | `0.269499` | `0` | `-0.269499` | `100.00%` | `0.00e+00` |
| `fluids` | `fluids/drag.py:Clift` | `Re = 400000` | `0.089082` | `0.574391` | `+0.485309` | `84.49%` | `0.00e+00` |
| `fluids` | `fluids/saltation.py:Matsumoto_1977` | `rhog = 0.907114` | `0.97534` | `5.82051` | `+4.84517` | `83.24%` | `0.00e+00` |
| `fluids` | `fluids/geometry.py:V_vertical_ellipsoidal_concave` | `h = 10.215` | `278.232` | `1391.16` | `+1112.93` | `80.00%` | `0.00e+00` |
| `fluids` | `fluids/geometry.py:V_vertical_spherical_concave` | `a = 10.41` | `690.292` | `2920.19` | `+2229.89` | `76.36%` | `0.00e+00` |
| `fluids` | `fluids/mixing.py:size_tee` | `D2 = 1.19523` | `0.643565` | `0.226135` | `-0.41743` | `64.86%` | `0.00e+00` |
| `fluids` | `fluids/fittings.py:K_run_diverging_Crane` | `D_branch = 3.43123` | `0.215877` | `0.0759789` | `-0.139898` | `64.80%` | `0.00e+00` |
| `fluids` | `fluids/two_phase_voidage.py:Kopte_Newell_Chato` | `x = 0.857651` | `0.901589` | `0.357819` | `-0.543769` | `60.31%` | `0.00e+00` |
| `fluids` | `fluids/two_phase.py:Lockhart_Martinelli` | `D = 0.00028645` | `9.03809e+16` | `4.42192e+16` | `-4.61617e+16` | `51.07%` | `0.00e+00` |
| `fluids` | `fluids/jet_pump.py:vacuum_air_leakage_HEI2633` | `P_atm = 401.557` | `0.000313237` | `0.000619328` | `+0.000306092` | `49.42%` | `0.00e+00` |
| `fluids` | `fluids/two_phase.py:friction_factor_Kim_Mudawar` | `Re = 2000` | `0.032` | `0.047253` | `+0.015253` | `32.28%` | `0.00e+00` |
