# Experimento `E1` (`v0`) — Cobertura Zero-Config Determinista en Código OSS Externo

- **Motor evaluado (`cge/` intacto):** `25b26959ac6c`
- **Tolerancia Sobol exigida:** `max_rel_err <= 1e-06` (mínimo `8` puntos válidos de `64`)
- **Umbral pre-registrado `H4` (`docs/07` §6):** `Cov >= 60.0%`
- **Resultado `Cov_micro` (agregado funciones):** **`27.68%`** (`284 / 1026`) — `BELOW_THRESHOLD`
- **Resultado `Cov_macro` (media equiponderada por paquete):** **`10.30%`** — `BELOW_THRESHOLD`
- **Cobertura sobre raíces auto-descubiertas (`list_submodels()`):** **`26.30%`** (`147 / 559`)
- **Divergencias numéricas silenciosas (`FIDELITY_NUMERICAL_DIVERGENCE`):** **`8`**

## 1. Resultados por Paquete (`R-real-externo`)

| Paquete (`pkg_id`) | Dominio | Módulos `.py` | Entrypoints cuantitativos | Compilados (`L0/L1` + `L2`) | Certificados Sobol (`<= 1e-6`) | `Cov` verificado | Raíces `list_submodels()` cert. | Métodos OOP públicos (fuera de top-level) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `amortization` | `finance_loans_annuities` | 5 | 3 | 0 (0 sym + 0 L2) | 0 (0 sym + 0 L2) | **0.00%** | 0/2 (0.0%) | 0 (0 clases) |
| `stockpyl` | `operations_research_inventory` | 26 | 120 | 1 (0 sym + 1 L2) | 1 (0 sym + 1 L2) | **0.83%** | 0/69 (0.0%) | 155 (8 clases) |
| `episia` | `epidemiology_biostatistics_compartmental` | 50 | 114 | 6 (4 sym + 2 L2) | 6 (4 sym + 2 L2) | **5.26%** | 6/89 (6.7%) | 212 (59 clases) |
| `fluids` | `process_engineering_hydraulics` | 41 | 789 | 311 (289 sym + 22 L2) | 277 (261 sym + 16 L2) | **35.11%** | 141/399 (35.3%) | 65 (11 clases) |

## 2. Taxonomía Empírica de Fallos (Pareto Global sobre Entrypoints No Certificados)

| Código de fallo | Conteo | % sobre fallos | % sobre corpus total |
|---|---:|---:|---:|
| `COMPILE_EXTERNAL_CALL_UNSUPPORTED` | 307 | 41.4% | 29.9% |
| `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION` | 201 | 27.1% | 19.6% |
| `COMPILE_NON_NUMERIC_PARAM_DEFAULT` | 89 | 12.0% | 8.7% |
| `COMPILE_O2_STATE_OR_OBJECT_ATTR` | 57 | 7.7% | 5.6% |
| `COMPILE_NOMINAL_GUARD_TRIGGERED` | 55 | 7.4% | 5.4% |
| `FIDELITY_NON_SCALAR_RETURN` | 17 | 2.3% | 1.7% |
| `FIDELITY_NUMERICAL_DIVERGENCE` | 8 | 1.1% | 0.8% |
| `COMPILE_NAME_SHADOWED_ACROSS_MODULES` | 5 | 0.7% | 0.5% |
| `FIDELITY_INSUFFICIENT_DOMAIN_POINTS` | 2 | 0.3% | 0.2% |
| `ORIG_IMPORT_ERROR` | 1 | 0.1% | 0.1% |

## 3. Desglose de Fallos por Paquete

### `amortization` (`roniemartinez/amortization@5bf185b2c2fc`)
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **2**
- `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION`: **1**

### `stockpyl` (`LarrySnyder/stockpyl@0bae176c9671`)
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **61**
- `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION`: **33**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **14**
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **8**
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **2**
- `COMPILE_NAME_SHADOWED_ACROSS_MODULES`: **1**

### `episia` (`Xcept-Health/episia@2ded9c4b9285`)
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **48**
- `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION`: **27**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **26**
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **6**
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **1**

### `fluids` (`CalebBell/fluids@cf9d79612ec0`)
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **198**
- `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION`: **140**
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **81**
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **46**
- `FIDELITY_NON_SCALAR_RETURN`: **17**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **15**
- `FIDELITY_NUMERICAL_DIVERGENCE`: **8**
- `COMPILE_NAME_SHADOWED_ACROSS_MODULES`: **4**
- `FIDELITY_INSUFFICIENT_DOMAIN_POINTS`: **2**
- `ORIG_IMPORT_ERROR`: **1**

## 4. Auditoría de Divergencias Semánticas (`FIDELITY_NUMERICAL_DIVERGENCE`)

- `fluids::fluids.compressible.isothermal_work_compression` (L0_L1_SYMBOLIC): `max_rel_error=1.0` — y_ir=-0 vs y_orig=-2.38907281 (rel_err=1.000e+00) at {'P1': 1.25, 'P2': 0.75, 'T': 0.75, 'Z': 0.75}
- `fluids::fluids.core.c_ideal_gas` (L0_L1_SYMBOLIC): `max_rel_error=1.0` — y_ir=0 vs y_orig=91.1836752 (rel_err=1.000e+00) at {'T': 1.0, 'k': 1.0, 'MW': 1.0}
- `fluids::fluids.fittings.K_run_converging_Crane` (L2_SAFE_AST_SIMULATION): `max_rel_error=None` — IR evaluation failed on valid domain point: Disallowed call in safe AST simulation: Name(id='interp', ctx=Load())
- `fluids::fluids.jet_pump.vacuum_air_leakage_Ryans_Croll` (L0_L1_SYMBOLIC): `max_rel_error=0.000143670747` — y_ir=0 vs y_orig=0.000143670747 (rel_err=1.437e-04) at {'V': 1.484375, 'P': 0.828125, 'P_atm': 52245.703125}
- `fluids::fluids.jet_pump.vacuum_air_leakage_Seider` (L0_L1_SYMBOLIC): `max_rel_error=None` — IR evaluation failed on valid domain point: Math domain error: log(0.0) requires argument > 0
- `fluids::fluids.jet_pump.vacuum_air_leakage_HEI2633` (L0_L1_SYMBOLIC): `max_rel_error=0.000333082457` — y_ir=0 vs y_orig=0.000333082457 (rel_err=3.331e-04) at {'V': 1.484375, 'P': 0.828125, 'P_atm': 52245.703125}
- `fluids::fluids.optional.spa.julian_day_dt` (L0_L1_SYMBOLIC): `max_rel_error=1.07017e-06` — y_ir=1721574 vs y_orig=1721572.16 (rel_err=1.070e-06) at {'year': 1.375, 'month': 1.375, 'day': 0.625, 'hour': 0.875, 'minute': 1.375, 'second': 1.125, 'microsecond': 1.375}
- `fluids::fluids.piping.erosional_velocity` (L0_L1_SYMBOLIC): `max_rel_error=None` — IR evaluation failed on valid domain point: division by zero
