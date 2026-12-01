# Experimento `E1` (`v1`) — Cobertura Zero-Config Determinista en Código OSS Externo

- **Motor evaluado (`v1` — `cge/ingest_adapters` + `cge/mcp`):** `0fc9ff2afbb0`
- **Tolerancia Sobol exigida:** `max_rel_err <= 1e-06` (mínimo `8` puntos válidos de `64`)
- **Umbral pre-registrado `H4` (`docs/07` §6):** `Cov >= 60.0%`
- **Resultado `Cov_micro` (agregado funciones):** **`60.14%`** (`617 / 1026`) — `PASS`
- **Resultado `Cov_macro` (media equiponderada por paquete):** **`44.21%`** — `BELOW_THRESHOLD`
- **Cobertura sobre raíces auto-descubiertas (`list_submodels()`):** **`55.41%`** (`333 / 601`)
- **Divergencias numéricas silenciosas (`FIDELITY_NUMERICAL_DIVERGENCE`):** **`0`**

## 0. Comparativa Explícita `v0 -> v1`

| Métrica | `v0` (línea base) | `v1` (actual) | Delta (`v0 -> v1`) |
|---|---:|---:|---:|
| `Cov_micro` (global) | 27.68% (284/1026) | **60.14%** (617/1026) | **+32.46 pp** (+333 fns) |
| `Cov_macro` (equiponderado) | 10.30% | **44.21%** | **+33.91 pp** |
| `Cov` raíces `list_submodels()` | 26.30% | **55.41%** | **+29.11 pp** |
| `FIDELITY_NUMERICAL_DIVERGENCE` | 8 | **0** | **-8** |

| Paquete (`pkg_id`) | `v0` Certificados (`Cov`) | `v1` Certificados (`Cov`) | Delta `Cov` |
|---|---:|---:|---:|
| `amortization` | 0/3 (0.00%) | **2/3 (66.67%)** | **+66.67 pp** (+2) |
| `stockpyl` | 1/120 (0.83%) | **18/120 (15.00%)** | **+14.17 pp** (+17) |
| `episia` | 6/114 (5.26%) | **26/114 (22.81%)** | **+17.54 pp** (+20) |
| `fluids` | 277/789 (35.11%) | **571/789 (72.37%)** | **+37.26 pp** (+294) |

## 1. Resultados por Paquete (`R-real-externo`)

| Paquete (`pkg_id`) | Dominio | Módulos `.py` | Entrypoints cuantitativos | Compilados (`L0/L1` + `L2`) | Certificados Sobol (`<= 1e-6`) | `Cov` verificado | Raíces `list_submodels()` cert. | Métodos OOP públicos (fuera de top-level) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `amortization` | `finance_loans_annuities` | 5 | 3 | 2 (0 sym + 2 L2) | 2 (0 sym + 2 L2) | **66.67%** | 2/2 (100.0%) | 0 (0 clases) |
| `stockpyl` | `operations_research_inventory` | 26 | 120 | 20 (0 sym + 20 L2) | 18 (0 sym + 18 L2) | **15.00%** | 3/71 (4.2%) | 155 (8 clases) |
| `episia` | `epidemiology_biostatistics_compartmental` | 50 | 114 | 27 (5 sym + 22 L2) | 26 (4 sym + 22 L2) | **22.81%** | 24/89 (27.0%) | 212 (59 clases) |
| `fluids` | `process_engineering_hydraulics` | 41 | 789 | 574 (414 sym + 160 L2) | 571 (412 sym + 159 L2) | **72.37%** | 304/439 (69.2%) | 65 (11 clases) |

## 2. Taxonomía Empírica de Fallos (Pareto Global sobre Entrypoints No Certificados)

| Código de fallo | Conteo | % sobre fallos | % sobre corpus total |
|---|---:|---:|---:|
| `COMPILE_NOMINAL_GUARD_TRIGGERED` | 130 | 31.8% | 12.7% |
| `COMPILE_NON_NUMERIC_PARAM_DEFAULT` | 122 | 29.8% | 11.9% |
| `COMPILE_EXTERNAL_CALL_UNSUPPORTED` | 118 | 28.9% | 11.5% |
| `COMPILE_O2_STATE_OR_OBJECT_ATTR` | 22 | 5.4% | 2.1% |
| `COMPILE_NAME_SHADOWED_ACROSS_MODULES` | 5 | 1.2% | 0.5% |
| `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION` | 5 | 1.2% | 0.5% |
| `COMPILE_OTHER_ERROR` | 2 | 0.5% | 0.2% |
| `FIDELITY_INSUFFICIENT_DOMAIN_POINTS` | 2 | 0.5% | 0.2% |
| `FIDELITY_NON_SCALAR_RETURN` | 2 | 0.5% | 0.2% |
| `ORIG_IMPORT_ERROR` | 1 | 0.2% | 0.1% |

## 3. Desglose de Fallos por Paquete

### `amortization` (`roniemartinez/amortization@5bf185b2c2fc`)
- `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION`: **1**

### `stockpyl` (`LarrySnyder/stockpyl@0bae176c9671`)
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **47**
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **25**
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **14**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **13**
- `FIDELITY_NON_SCALAR_RETURN`: **2**
- `COMPILE_NAME_SHADOWED_ACROSS_MODULES`: **1**

### `episia` (`Xcept-Health/episia@2ded9c4b9285`)
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **54**
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **17**
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **13**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **3**
- `FIDELITY_INSUFFICIENT_DOMAIN_POINTS`: **1**

### `fluids` (`CalebBell/fluids@cf9d79612ec0`)
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT`: **95**
- `COMPILE_NOMINAL_GUARD_TRIGGERED`: **66**
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED`: **39**
- `COMPILE_O2_STATE_OR_OBJECT_ATTR`: **6**
- `COMPILE_NAME_SHADOWED_ACROSS_MODULES`: **4**
- `COMPILE_UNSUPPORTED_SYNTAX_OR_ITERATION`: **4**
- `COMPILE_OTHER_ERROR`: **2**
- `FIDELITY_INSUFFICIENT_DOMAIN_POINTS`: **1**
- `ORIG_IMPORT_ERROR`: **1**

## 4. Auditoría de Divergencias Semánticas (`FIDELITY_NUMERICAL_DIVERGENCE`)

- **Cero divergencias numéricas detectadas:** todo entrypoint escalar con muestras suficientes en su dominio válido coincidió con el código Python original dentro de `<= 1e-6`.
