# Experimento `E1` (`v2`) — Cobertura Zero-Config Determinista en Código OSS Externo

- **Motor evaluado (`v2` — `cge/ingest_adapters` + `cge/mcp`):** `d01e46c809e1`
- **Tolerancia Sobol exigida:** `max_rel_err <= 1e-06` (mínimo `8` puntos válidos de `64`)
- **Umbral pre-registrado `H4` (`docs/07` §6):** `Cov >= 60.0%`
- **Resultado `Cov_micro` (agregado funciones top-level):** **`70.27%`** (`721 / 1026`) — `PASS`
- **Resultado `Cov_macro` (media equiponderada por paquete top-level):** **`66.10%`** — `PASS`
- **Cobertura sobre raíces auto-descubiertas (`list_submodels()`):** **`66.45%`** (`400 / 602`)
- **Divergencias numéricas silenciosas top-level (`FIDELITY_NUMERICAL_DIVERGENCE`):** **`0`**
- **Auditoría OOP (`ClassName.method`, `--include-oop`):** **`73 / 432`** (`16.90%` micro | `15.80%` macro 3-pkg) | Divergencias OOP: **`0`**
- **Cobertura combinada total (top-level + OOP = `1458` entrypoints):** **`54.46%`** micro (`794 / 1458`) | **`56.63%`** macro

## 0. Comparativa Explícita `v0 -> v2` (Apples-to-Apples sobre 1,026 funciones top-level)

| Métrica | `v0` (línea base) | `v2` (actual) | Delta (`v0 -> v2`) |
|---|---:|---:|---:|
| `Cov_micro` (global) | 27.68% (284/1026) | **70.27%** (721/1026) | **+42.59 pp** (+437 fns) |
| `Cov_macro` (equiponderado) | 10.30% | **66.10%** | **+55.80 pp** |
| `Cov` raíces `list_submodels()` | 26.30% | **66.45%** | **+40.15 pp** |
| `FIDELITY_NUMERICAL_DIVERGENCE` | 8 | **0** | **-8** |

| Paquete (`pkg_id`) | `v0` Certificados (`Cov`) | `v2` Certificados (`Cov`) | Delta `Cov` |
|---|---:|---:|---:|
| `amortization` | 0/3 (0.00%) | **3/3 (100.00%)** | **+100.00 pp** (+3) |
| `stockpyl` | 1/120 (0.83%) | **55/120 (45.83%)** | **+45.00 pp** (+54) |
| `episia` | 6/114 (5.26%) | **46/114 (40.35%)** | **+35.09 pp** (+40) |
| `fluids` | 277/789 (35.11%) | **617/789 (78.20%)** | **+43.09 pp** (+340) |

## 0b. Comparativa Explícita `v1 -> v2` (Apples-to-Apples sobre 1,026 funciones top-level)

| Métrica | `v1` (línea base) | `v2` (actual) | Delta (`v1 -> v2`) |
|---|---:|---:|---:|
| `Cov_micro` (global) | 60.14% (617/1026) | **70.27%** (721/1026) | **+10.14 pp** (+104 fns) |
| `Cov_macro` (equiponderado) | 44.21% | **66.10%** | **+21.89 pp** |
| `Cov` raíces `list_submodels()` | 55.41% | **66.45%** | **+11.04 pp** |
| `FIDELITY_NUMERICAL_DIVERGENCE` | 0 | **0** | **+0** |

| Paquete (`pkg_id`) | `v1` Certificados (`Cov`) | `v2` Certificados (`Cov`) | Delta `Cov` |
|---|---:|---:|---:|
| `amortization` | 2/3 (66.67%) | **3/3 (100.00%)** | **+33.33 pp** (+1) |
| `stockpyl` | 18/120 (15.00%) | **55/120 (45.83%)** | **+30.83 pp** (+37) |
| `episia` | 26/114 (22.81%) | **46/114 (40.35%)** | **+17.54 pp** (+20) |
| `fluids` | 571/789 (72.37%) | **617/789 (78.20%)** | **+5.83 pp** (+46) |

## 1. Resultados por Paquete (`R-real-externo` — Funciones Top-Level)

| Paquete (`pkg_id`) | Dominio | Módulos `.py` | Entrypoints cuantitativos | Compilados (`L0/L1` + `L2`) | Certificados Sobol (`<= 1e-6`) | `Cov` verificado | Raíces `list_submodels()` cert. | Métodos OOP públicos (fuera de top-level) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `amortization` | `finance_loans_annuities` | 5 | 3 | 3 (0 sym + 3 L2) | 3 (0 sym + 3 L2) | **100.00%** | 2/2 (100.0%) | 0 (0 clases) |
| `stockpyl` | `operations_research_inventory` | 26 | 120 | 57 (12 sym + 45 L2) | 55 (12 sym + 43 L2) | **45.83%** | 29/71 (40.8%) | 155 (8 clases) |
| `episia` | `epidemiology_biostatistics_compartmental` | 50 | 114 | 46 (6 sym + 40 L2) | 46 (6 sym + 40 L2) | **40.35%** | 34/89 (38.2%) | 212 (59 clases) |
| `fluids` | `process_engineering_hydraulics` | 41 | 789 | 622 (433 sym + 189 L2) | 617 (431 sym + 186 L2) | **78.20%** | 335/440 (76.1%) | 65 (11 clases) |

## 2. Taxonomía Empírica de Fallos (Pareto Global sobre Entrypoints Top-Level No Certificados)

| Código de fallo | Conteo | % sobre fallos | % sobre corpus total |
|---|---:|---:|---:|
| `COMPILE_NON_NUMERIC_PARAM_DEFAULT` | 143 | 46.9% | 13.9% |
| `COMPILE_EXTERNAL_CALL_UNSUPPORTED` | 98 | 32.1% | 9.6% |
| `COMPILE_O2_STATE_OR_OBJECT_ATTR` | 27 | 8.9% | 2.6% |
| `COMPILE_NOMINAL_GUARD_TRIGGERED` | 25 | 8.2% | 2.4% |
| `COMPILE_NAME_SHADOWED_ACROSS_MODULES` | 5 | 1.6% | 0.5% |
| `FIDELITY_EVAL_TIMEOUT` | 3 | 1.0% | 0.3% |
| `COMPILE_OTHER_ERROR` | 2 | 0.7% | 0.2% |
| `FIDELITY_INSUFFICIENT_DOMAIN_POINTS` | 1 | 0.3% | 0.1% |
| `ORIG_IMPORT_ERROR` | 1 | 0.3% | 0.1% |

## 3. Desglose de Fallos Top-Level por Paquete

### `amortization` (`roniemartinez/amortization@5bf185b2c2fc`)
- `0` fallos registrados.

### `stockpyl` (`LarrySnyder/stockpyl@0bae176c9671`)
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **27**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **17**
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **16**
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **3**
- `COMPILE_NAME_SHADOWED_ACROSS_MODULES`: **1**
- `FIDELITY_EVAL_TIMEOUT`: **1**

### `episia` (`Xcept-Health/episia@2ded9c4b9285`)
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **34**
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **21**
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **9**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **4**

### `fluids` (`CalebBell/fluids@cf9d79612ec0`)
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **106**
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **37**
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **13**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **6**
- `COMPILE_NAME_SHADOWED_ACROSS_MODULES`: **4**
- `COMPILE_OTHER_ERROR`: **2**
- `FIDELITY_EVAL_TIMEOUT`: **2**
- `FIDELITY_INSUFFICIENT_DOMAIN_POINTS`: **1**
- `ORIG_IMPORT_ERROR`: **1**

## 4. Auditoría de Divergencias Semánticas (`FIDELITY_NUMERICAL_DIVERGENCE`)

- **Cero divergencias numéricas detectadas (top-level):** todo entrypoint certificado coincidió con el código Python original dentro de `<= 1e-6`.

## 5. Auditoría Zero-Config de Clases y Métodos Públicos OOP (`--include-oop`)

| Paquete (`pkg_id`) | Clases públicas | Métodos OOP públicos | Compilados (`sym` + `L2`) | Certificados Sobol (`<= 1e-6`) | `Cov_OOP` | Combinado (`Top-Level + OOP`) | Divergencias OOP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `amortization` | 0 | 0 | 0 (0 sym + 0 L2) | 0 (0 sym + 0 L2) | N/A (0) | 3/3 (**100.00%**) | 0 |
| `stockpyl` | 8 | 155 | 31 (0 sym + 31 L2) | 1 (0 sym + 1 L2) | **0.65%** | 56/275 (**20.36%**) | 0 |
| `episia` | 59 | 212 | 62 (15 sym + 47 L2) | 60 (13 sym + 47 L2) | **28.30%** | 106/326 (**32.52%**) | 0 |
| `fluids` | 11 | 65 | 13 (6 sym + 7 L2) | 12 (6 sym + 6 L2) | **18.46%** | 629/854 (**73.65%**) | 0 |

### Taxonomía de Fallos OOP (sobre métodos OOP no certificados)

| Código de fallo OOP | Conteo | % sobre fallos OOP |
|---|---:|---:|
| `COMPILE_EXTERNAL_CALL_UNSUPPORTED` | 152 | 42.3% |
| `COMPILE_NON_NUMERIC_PARAM_DEFAULT` | 80 | 22.3% |
| `COMPILE_NOMINAL_GUARD_TRIGGERED` | 68 | 18.9% |
| `COMPILE_OTHER_ERROR` | 33 | 9.2% |
| `COMPILE_NAME_SHADOWED_ACROSS_MODULES` | 11 | 3.1% |
| `COMPILE_O2_STATE_OR_OBJECT_ATTR` | 10 | 2.8% |
| `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION` | 2 | 0.6% |
| `FIDELITY_NON_SCALAR_RETURN` | 2 | 0.6% |
| `FIDELITY_EVAL_TIMEOUT` | 1 | 0.3% |
