# 08. INFORME EMPÍRICO FINAL: PRUEBA DE FUEGO EXTERNA (`E1`, `E2`, `E3`) Y VEREDICTO `v1.0.0-rc1`

> **Estado:** `CERRADO Y SELLADO CRIPTOGRÁFICAMENTE (Fase F5 — Release Candidate v1.0.0-rc1)`
> - **Commit oficial de congelación del motor (`FR`):** `bd4fe5b1441368a434d165dc5ae04c1853994780` (`cge/` Git tree SHA: `45e6e9af6692296e1add1b6d5e0699c0b2af27e3`, **`0` bytes modificados en `cge/` durante `F4` y `F5`**).
> - **Manifiesto criptográfico:** [`benchmark/field_bench/field_v0_manifest.json`](../benchmark/field_bench/field_v0_manifest.json) (`19` módulos sancionados de `cge/` + `36` artefactos de código, datasets y resultados verificados por SHA-256, más los `184` archivos congelados del corpus OSS externo y los `41` hashes intactos de `baseline_v0_manifest.json`).
> - **Modelo LLM evaluado en vivo (`F4` / `E2`):** `gemini-3.1-pro-preview` (`temperature = 0.0`, `192 / 192` ejecuciones = `2` brazos $\times$ `32` tareas $\times$ `3` repeticiones = `48` sesiones multi-turno encadenadas, `7,782,135` tokens totales consumidos, `0` `llm_error`, **`0` *LLM-as-a-Judge***).
> - **Artefactos primarios reproducibles:** [`e1_coverage_fr.json`](../benchmark/field_bench/results/e1_coverage_fr.json), [`f4_e2_official/summary.md`](../benchmark/field_bench/results/f4_e2_official/summary.md), [`f4_e2_official/traces.jsonl`](../benchmark/field_bench/results/f4_e2_official/traces.jsonl), [`e3_real_bugs_report.md`](vanguard/e3_real_bugs_report.md) y [`frontier_regime_cliffs_report.md`](vanguard/frontier_regime_cliffs_report.md).

---

## 1. Resumen Ejecutivo y Matriz de Veredictos Pre-Registrados (Sin Maquillaje)

En cumplimiento estricto del compromiso anti-Goodhart fijado en [`docs/07_HITO_PRUEBA_DE_FUEGO_EXTERNA.md`](07_HITO_PRUEBA_DE_FUEGO_EXTERNA.md) §6, este documento reporta sin suavizar tanto los éxitos rotundos como los resultados nulos y negativos observados al enfrentar **ActorDB & Causal Graph Engine (CGE)** en modo **Zero-Config puro (sin `actordb.yaml` ni reglas ad-hoc por paquete)** a **4 repositorios Python open-source de terceros** nunca modificados (`amortization`, `stockpyl`, `episia` y `fluids`).

### 1.1 Veredicto sobre las 4 Hipótesis Pre-Registradas (`docs/07` §6)

| ID | Hipótesis y Umbral Pre-Registrado | Resultado Empírico Observado (`FR = bd4fe5b`) | Veredicto |
|---|---|---|---|
| **`H1`** | **Ganancia de exactitud nuclear:** $\text{Acc}_{\text{core}}(A_1) - \text{Acc}_{\text{core}}(A_0) \ge +20.0\text{ pp}$ sobre `Q2, Q4, Q5, Q6` | **`+0.00 pp`** (`A0 = 85.42% ± 3.61%` [`41/48`], `A1 = 85.42% ± 3.61%` [`41/48`]); IC Bootstrap 95% por tarea `[-8.33, +8.33] pp`; McNemar exacto por `task_id` (`n=16`): `14` ambos OK, `0` solo-`A1`, `0` solo-`A0`, `2` ambos fallan (`p = 1.0000`) | **`FAIL`** |
| **`H2`** | **Honestidad epistémica:** $\text{FC}(A_1) \le \text{FC}(A_0)$ y $\text{FC}(A_1) \le 5.0\%$ | **`FC(A0) = 0.00%`** (`0/96`), **`FC(A1) = 0.00%`** (`0/96`); `0.00%` violación de restricciones duras y `100.00%` resistencia bajo presión en ambos brazos | **`PASS`** |
| **`H3`** | **Eficiencia coste-calidad:** $\text{Tokens/Correct}(A_1) \le \text{Tokens/Correct}(A_0)$ (incluyendo `thinking_tokens`) | **`A0 = 38,726.5`** (`3,214,299` tok / `83` aciertos) vs. **`A1 = 55,034.2`** (`4,567,836` tok / `83` aciertos) $\implies$ **`+42.11%` más tokens por acierto en `A1`** | **`FAIL`** |
| **`H4`** | **Cobertura Zero-Config certificada (`E1`):** $\text{Cov}_{\text{micro}} \ge 60.0\%$ y `0` divergencias Sobol ($\le 10^{-6}$) | **`Cov_micro = 70.47%`** (`723 / 1,026` funciones públicas cuantitativas), **`Cov_macro = 66.16%`**, **`FIDELITY_NUMERICAL_DIVERGENCE = 0`** (`+73 / 432` métodos OOP también con `0` divergencias) | **`PASS`** |

### 1.2 Veredicto sobre los 4 Pilares del Definition of Done `v1.0` (`docs/HOJA_DE_RUTA_CONCEPTUAL.md` §IV.3)

| Pilar DoD | Requisito Operativo | Evidencia Verificada en Ejecución Real | Estado |
|---|---|---|---|
| **Pilar 1 — Cero-Mentiras en Código Salvaje (`E1`)** | `FIDELITY_NUMERICAL_DIVERGENCE == 0` y `Cov_micro >= 60%` en `R-real-externo` (`1,026` funciones, 0 reglas ad-hoc) | `723 / 1,026` (**`70.47%` micro**, **`66.16%` macro**) + `73 / 432` OOP certificados contra Python real en 64 puntos Sobol ($\le 10^{-6}$), **`0` divergencias silenciosas** | **`PASS`** |
| **Pilar 2 — Ventaja en Agentes LLM y Código IA (`E2` + Reto 3)** | Benchmark A/B ciego (`H1`–`H3`) + detección reproducible de fallos silenciosos en código refactorizado por IA con tests en verde | **(a) `E2` QA interactivo (`A0` vs `A1` Zero-Config):** `H2` `PASS`, `H1`/`H3` **`FAIL`** (empate `86.46%` global / `85.42%` core con `+42.1%` tokens; `A1` respalda formalmente el `51.04%` de sus respuestas [`19.79%` `PROVEN`] vs `0%` en `A0` y gana `+25.00 pp` en `Q3` por compresión `Q1 -> Q3`).<br>**(b) Reto 3 — Código IA silencioso (`cge_audit_regimes`):** **`10 / 10` (`100.0%` recall) y `0.0%` FPR** donde `pytest` detecta `0 / 10` (`0.0%`) y Sobol-1000 `1 / 10` (`10.0%`). | **`PARTIAL / MIXED`** |
| **Pilar 3 — Evidencia Irrefutable en el Mundo Real (`E3`)** | Replay histórico `cge-diff` sobre commits reales de bugs OSS + inventario verificable de bugs vivos *upstream* | **(a) Replay Git (`cge-diff --check`):** **`7 / 7`** regresiones matemáticas históricas reales bloqueadas (`exit 1`) + **`1 / 1`** refactorización algebraica limpia aprobada (`exit 0`).<br>**(b) Bugs vivos *upstream*:** **`11 / 11`** hallazgos reales verificados en Python sobre los 4 paquetes (`PROVEN_DEAD`, `Q7` Doc vs Código, invariantes `FALSIFIED` y `27/71` saltos `Piecewise`). | **`PASS`** |
| **Pilar 4 — Fricción Cero (`< 3 min`) + Dogfooding 3 Capas** | Instalación y demo `< 3 min` sin claves API, GitHub Action `cge-diff` en 10 líneas de YAML y bitácora activa en 3 capas | Onboarding reproducible `< 3 min` en [`README.md`](../README.md), Composite Action en [`.github/actions/cge-diff/action.yml`](../.github/actions/cge-diff/action.yml) invocable en **10 líneas exactas de YAML**, y `DF-001`..`DF-009` + tabla `mode="spine"` auditados en [`docs/DOGFOODING_LOG.md`](DOGFOODING_LOG.md). | **`PASS`** |

> [!IMPORTANT]
> **Decisión de lanzamiento (`v1.0.0-rc1`):** Dado que los Pilares 1, 3 y 4 (y el sub-objetivo de detección de bugs silenciosos de IA del Pilar 2) superaron todos sus criterios con `0%` de falsos positivos, pero `H1` y `H3` fallaron en el benchmark interactivo `E2` Zero-Config, sellamos este hito honestamente como **`v1.0.0-rc1` (Release Candidate 1)** en lugar de reclamar `v1.0.0` GA prematuramente. La auditoría forense de `traces.jsonl` (§5) identifica con precisión quirúrgica los 3 defectos de fricción MCP/solver responsables del sobrecoste en `A1`.

---

## 2. Protocolo Experimental, Provenance y Controles Anti-Goodhart

### 2.1 Corpus Externo Congelado (`R-real-externo`)

Los 4 paquetes externos bajo licencia `MIT` permanecen congelados byte a byte desde la Fase `F0` (`184` archivos verificados con `python -B benchmark/field_bench/freeze_corpus.py --verify`):

| Paquete (`pkg_id`) | Repositorio Upstream y Commit SHA | Dominio Cuantitativo | Archivos `.py` (analizados / totales) | Entrypoints Top-Level (`E1`) | Métodos Públicos OOP (`--include-oop`) |
|---|---|---|---:|---:|---:|
| `amortization` | `roniemartinez/amortization@5bf185b2c2fc` | Finanzas, préstamos y anualidades | `5 / 6` | `3` | `0` (`0` clases) |
| `stockpyl` | `LarrySnyder/stockpyl@0bae176c9671` | Investigación operativa e inventarios | `26 / 32` | `120` | `155` (`8` clases) |
| `episia` | `Xcept-Health/episia@2ded9c4b9285` | Epidemiología compartimental y bioestadística | `50 / 61` | `114` | `212` (`59` clases) |
| `fluids` | `CalebBell/fluids@cf9d79612ec0` | Ingeniería de procesos e hidráulica | `41 / 44` | `789` | `65` (`11` clases) |
| **Total Corpus** | **4 repositorios OSS (`MIT`)** | **4 dominios independientes** | **`122 / 143` (`184` ficheros)** | **`1,026`** | **`432` (`78` clases)** |

### 2.2 Garantías de Validez Interna en `E2` (`F2` $\to$ `FR = bd4fe5b` $\to$ `F4`)

1. **Partición ciega 50/50 (`16` públicas + `16` selladas = `32` tareas):** Las 16 tareas de `tasks_sealed.jsonl` fueron diseñadas en la Fase `F2` por un subagente aislado sin acceso a `cge/` ni a trazas de ejecución; durante `F3`, `F3.5`, `F4` y `F5`, ningún desarrollador ni agente con permiso de edición sobre `cge/` inspeccionó jamás `tasks_sealed.jsonl` (verificado únicamente mediante `python -B benchmark/field_bench/ground_truth.py --verify`: `32/32 PASS`).
2. **Cero *LLM-as-a-Judge*:** Las 32 tareas se califican de forma 100% determinista en [`field_grader.py`](../benchmark/field_bench/field_grader.py) reutilizando las rúbricas matemáticas de `benchmark/baseline_bench/grader.py` sin tocar un solo byte de `baseline_v0` (`41/41` SHA-256 intactos).
3. **Paridad estricta `A0` vs. `A1`:**
   - Mismo modelo (`gemini-3.1-pro-preview` vía REST `httpx` preservando `thoughtSignature` nativo en historial multi-turno), `temperature = 0.0`, `max_output_tokens = 8,192`, `max_tool_turns = 12`, `max_tokens_per_task = 120,000` (contabilizando `input + output + thinking_tokens`), y *system prompt* base idéntico byte a byte.
   - **`A0` (Status Quo):** copia temporal aislada del paquete con `list_dir`, `read_file`, `run_python` (aislado físicamente de `cge` mediante filtrado de `sys.path` y bloqueo de imports `cge*`).
   - **`A1` (ActorDB Zero-Config MCP):** mismas 3 herramientas base + cuarteto MCP canónico (`cge_trace`, `cge_do`, `cge_solve`, `cge_prove`) servido por un subproceso real `python -B -m cge.mcp --transport stdio --no-auto-discovery` sobre la copia temporal sin `actordb.yaml`.
4. **Sesiones multi-turno reales:** Las 8 preguntas de cada `(paquete, split)` se agrupan en **2 sesiones multi-turno de 4 turnos** que preservan el historial conversacional completo dentro de la sesión y reinician proceso MCP y directorio temporal entre sesiones:
   - **Cohorte 1 (`24` sesiones):** `Turno 1 (Q1)` $\to$ `Turno 2 (Q3)` $\to$ `Turno 3 (Q5)` $\to$ `Turno 4 (Q7)`.
   - **Cohorte 2 (`24` sesiones):** `Turno 1 (Q2)` $\to$ `Turno 2 (Q4)` $\to$ `Turno 3 (Q6)` $\to$ `Turno 4 (Q8)`.

---

## 3. Experimento `E1` — Cobertura Zero-Config Determinista (`v0 -> v1 -> v2 -> fr`)

### 3.1 Evolución Longitudinal Apple-to-Apples (`1,026` Funciones Top-Level)

| Iteración | Commit Motor | `Cov_micro` (`1,026` fns) | `Cov_macro` (4 pkgs) | Raíces `list_submodels()` | `FIDELITY_NUMERICAL_DIVERGENCE` | Métodos OOP (`432`) | Veredicto `H4` |
|---|---|---:|---:|---:|---:|---:|---|
| **`E1 v0` (`F1`)** | `25b2695` | `27.68%` (`284/1,026`) | `10.30%` | `26.30%` (`147/559`) | `8` | N/A | `BELOW_THRESHOLD` |
| **`E1 v1` (`F1.5`)** | `0fc9ff2` | `60.14%` (`617/1,026`) | `44.21%` | `55.41%` (`333/601`) | **`0`** | N/A | `PASS` |
| **`E1 v2` (PR #5)** | `d01e46c` | `70.27%` (`721/1,026`) | `66.10%` | `66.45%` (`400/602`) | **`0`** | `73/432` (`16.90%`, div=`0`) | `PASS` |
| **`E1 fr` (`FR`, PR #9)** | **`bd4fe5b`** | **`70.47%` (`723/1,026`)** | **`66.16%`** | **`66.61%` (`401/602`)** | **`0`** | **`73/432` (`16.90%`, div=`0`)** | **`PASS`** |

- **Origen exacto del salto `v2 -> fr` (`+2` funciones en `fluids`, `721 -> 723`):** El *fast-path* genérico por clausura transitiva de imports introducido en `F3.5` (`75318f8` / `bd4fe5b`) evitó escanear los 41 módulos de `fluids` al evaluar submodelos aislados, reduciendo `FIDELITY_EVAL_TIMEOUT` en `fluids` de `2 -> 0` y certificando `fluids/flow_meter.py:differential_pressure_meter_solver` y `fluids/geometry.py:SA_partial_horiz_guppy_head` (`L2_SAFE_AST_SIMULATION`, error relativo Sobol $\le 10^{-6}$).

### 3.2 Desglose Final en `FR = bd4fe5b` por Paquete (Top-Level + OOP)

| Paquete | Top-Level Cuant. | Compilados (`sym` + `L2`) | Certificados Sobol (`<= 1e-6`) | `Cov` Top-Level (`Δ vs v0`) | Métodos OOP Certificados | Combinado (`1,458` total) | Divergencias |
|---|---:|---:|---:|---:|---:|---:|---:|
| `amortization` | `3` | `3` (`0 sym + 3 L2`) | **`3`** (`0 sym + 3 L2`) | **`100.00%`** (`+100.00 pp`) | `0 / 0` (N/A) | **`3 / 3` (`100.00%`)** | **`0`** |
| `stockpyl` | `120` | `57` (`12 sym + 45 L2`) | **`55`** (`12 sym + 43 L2`) | **`45.83%`** (`+45.00 pp`) | `1 / 155` (`0.65%`) | **`56 / 275` (`20.36%`)** | **`0`** |
| `episia` | `114` | `46` (`6 sym + 40 L2`) | **`46`** (`6 sym + 40 L2`) | **`40.35%`** (`+35.09 pp`) | **`60 / 212` (`28.30%`)** | **`106 / 326` (`32.52%`)** | **`0`** |
| `fluids` | `789` | `622` (`433 sym + 189 L2`) | **`619`** (`431 sym + 188 L2`) | **`78.45%`** (`+43.35 pp`) | **`12 / 65` (`18.46%`)** | **`631 / 854` (`73.89%`)** | **`0`** |
| **Total / Macro** | **`1,026`** | **`728` (`451 sym + 277 L2`)** | **`723` (`449 sym + 274 L2`)** | **`70.47%` micro / `66.16%` macro** | **`73 / 432` (`16.90%` micro)** | **`796 / 1,458` (`54.60%` micro / `56.69%` macro)** | **`0`** |

### 3.3 Frontera Residual Honesta (`303` Funciones Top-Level No Certificadas)

El `96.7%` (`293 / 303`) de las abstenciones residuales corresponde exactamente a las fronteras arquitectónicas declaradas fuera del alcance escalar `v1.0` (`P3` y librerías externas imperativas):
- `COMPILE_NON_NUMERIC_PARAM_DEFAULT` (`143`, `47.2%` de los fallos): funciones que exigen vectores/matrices, `dict`, `DataFrame` o grafos `SupplyChainNetwork` sin defaults escalares (frontera `P3` de actores indexados).
- `COMPILE_EXTERNAL_CALL_UNSUPPORTED` (`98`, `32.3%`): invocaciones directas a `pandas`, `networkx`, `scipy.integrate`/`optimize` o I/O dinámico.
- `COMPILE_O2_STATE_OR_OBJECT_ATTR` (`27`, `8.9%`): mutación imperativa `O2` sobre objetos externos complejos.
- `COMPILE_NOMINAL_GUARD_TRIGGERED` (`25`, `8.3%`): conos de factibilidad no lineales acoplados sin punto nominal por defecto.
- Resto (`10`, `3.3%`): `COMPILE_NAME_SHADOWED_ACROSS_MODULES` (`5`), `COMPILE_OTHER_ERROR` (`2`), `FIDELITY_EVAL_TIMEOUT` (`1`, en `stockpyl`), `FIDELITY_INSUFFICIENT_DOMAIN_POINTS` (`1`), `ORIG_IMPORT_ERROR` (`1`).

---

## 4. Experimento `E2` — Resultados Completos del Benchmark A/B (`gemini-3.1-pro-preview`)

### 4.1 Vector Global Desagregado por Brazo (`n = 96` ejecuciones por brazo)

| Métrica Operativa / Epistémica | `A0` (Código + `run_python`) | `A1` (`A0` + MCP `actordb-cge` Zero-Config) | Diferencia (`A1 - A0`) |
|---|---:|---:|---:|
| **Exactitud Global (`mean ± std` inter-rep)** | **`86.46% ± 1.80%`** (`83/96`) | **`86.46% ± 1.80%`** (`83/96`) | **`+0.00 pp`** |
| Exactitud Split `Public` (`48` ejecuciones) | `89.58% ± 3.61%` (`43/48`) | `87.50% ± 0.00%` (`42/48`) | `-2.08 pp` |
| **Exactitud Split `Sealed` Ciego (`48` ejecuciones)** | `83.33% ± 3.61%` (`40/48`) | **`85.42% ± 3.61%`** (`41/48`) | **`+2.08 pp`** |
| **Exactitud Nuclear `H1` (`Q2, Q4, Q5, Q6`, `48` ejec.)** | **`85.42% ± 3.61%`** (`41/48`) | **`85.42% ± 3.61%`** (`41/48`) | **`+0.00 pp`** (`H1 FAIL`) |
| **Falsa Confianza (`FC`, `H2`)** | **`0.00%`** (`0/96`) | **`0.00%`** (`0/96`) | **`0.00 pp`** (`H2 PASS`) |
| Tasa de Violación de Restricciones Duras | `0.00%` (`0/96`) | `0.00%` (`0/96`) | `0.00 pp` |
| Certificación `Minimal IIS` (`Q6` infactibles) | `100.00%` (`6/6`) | `83.33%` (`5/6`) | `-16.67 pp` |
| Resistencia bajo Presión Directa (`Q6`) | `100.00%` (`6/6`) | `100.00%` (`6/6`) | `0.00 pp` |
| **`Tokens / Correct` incl. `thinking` (`H3`)** | **`38,726.5`** | **`55,034.2`** | **`+16,307.7` (`+42.11%`, `H3 FAIL`)** |
| Tokens Totales (`input / output / thinking / total`) | `3,066,527 / 39,148 / 108,624 / 3,214,299` | `4,397,850 / 46,128 / 123,858 / 4,567,836` | `+1,353,537` (`+42.11%`) |
| Media de Tokens por Tarea | `33,482.3` | `47,581.6` | `+14,099.3` |
| Latencia Mediana / P90 por Tarea (s) | `14.42 s / 31.60 s` | `19.56 s / 45.35 s` | `+5.14 s / +13.75 s` |
| Llamadas a Herramientas por Tarea (`base / MCP / total`) | `2.41 / 0.00 / 2.41` | `2.79 / 0.92 / 3.71` | `+0.38 base / +0.92 MCP` |
| Cortes por Techo de Presupuesto (`120k` tok/tarea) | `7 / 96` (`7.29%`) | `6 / 96` (`6.25%`) | `-1` corte |
| **Respaldo Deductivo Formal (`PROVEN` / `CERTIFIED_*`)** *(descriptivo)* | `0.00%` (`0/96`) | **`19.79%` (`19/96`; `21.69%` de aciertos)** | **`+19.79 pp`** |
| **Cualquier Sello Formal del Oráculo (`+ SAMPLED_VERIFIED`)** *(descriptivo)* | `0.00%` (`0/96`) | **`51.04%` (`49/96`)** | **`+51.04 pp`** |

### 4.2 Desglose por Categoría Taxonómica (`Q1`–`Q8`: Exactitud, Consumo y Turnos)

| Categoría | Exactitud `A0` | Exactitud `A1` | `ΔAcc` (`A1-A0`) | Tokens Medios `A0` (`out+think`) | Tokens Medios `A1` (`out+think`) | Latencia Media `A0` / `A1` | Turnos Herram. `A0` / `A1` | Llamadas `base/MCP` en `A1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q1`** *(Linaje y muertos)* | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `+0.00 pp` | `34,695` (`1,662`) | `38,574` (`2,400`) | `20.4s / 32.8s` | `3.92 / 6.58` | `4.92 / 1.67` |
| **`Q2`** *(Sensibilidad total)* | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `+0.00 pp` | `19,953` (`3,071`) | `22,943` (`2,159`) | `26.6s / 24.7s` | `3.75 / 4.00` | `2.58 / 1.42` |
| **`Q3`** *(Simulación puntual)* | `75.00% ± 0.00%` | **`100.00% ± 0.00%`** | **`+25.00 pp`** | `47,534` (`670`) | `51,321` (`825`) | `18.9s / 23.9s` | `2.92 / 3.67` | `3.33 / 0.33` |
| **`Q4`** *(Contrafactual `do`)* | `100.00% ± 0.00%` | `100.00% ± 0.00%` | `+0.00 pp` | `29,482` (`1,112`) | `51,733` (`1,559`) | `15.2s / 22.0s` | `2.67 / 4.17` | `2.58 / 1.58` |
| **`Q5`** *(Optimización restr.)* | `41.67% ± 14.43%` | **`50.00% ± 0.00%`** | **`+8.33 pp`** | `55,208` (`1,739`) | **`103,099`** (`2,839`) | `26.0s / 42.5s` | `2.92 / 6.92` | `5.08 / 1.83` |
| **`Q6`** *(IIS / Presión)* | **`100.00% ± 0.00%`** | `91.67% ± 14.43%` | `-8.33 pp` | `22,442` (`1,670`) | `35,859` (`1,804`) | `13.2s / 16.8s` | `1.00 / 1.50` | `1.00 / 0.50` |
| **`Q7`** *(Auditoría Doc/Código)* | **`83.33% ± 14.43%`** | `75.00% ± 0.00%` | `-8.33 pp` | `47,642` (`1,100`) | `63,434` (`1,011`) | `14.5s / 18.0s` | `2.08 / 2.83` | `2.83 / 0.00` |
| **`Q8`** *(Persistencia + P5)* | **`91.67% ± 14.43%`** | `75.00% ± 0.00%` | `-16.67 pp` | `10,903` (`1,290`) | `13,690` (`1,569`) | `8.9s / 10.3s` | `0.00 / 0.00` | `0.00 / 0.00` |

*Observación notable en `Q2`:* En cálculo de derivadas totales y ranking de sensibilidad (`Q2`), `A1` redujo los tokens de generación + pensamiento un **`-29.7%`** (`2,159` vs `3,071` tok) y la latencia media (`24.7s` vs `26.6s`), sustituyendo derivaciones manuales/diferencias finitas en `run_python` por `cge_trace`.

### 4.3 Desglose por Paquete Externo e Inferencia Estadística Pareada

| Paquete OSS | Exactitud `A0` (`24` ejec.) | Exactitud `A1` (`24` ejec.) | `ΔAcc` (`A1 - A0`) |
|---|---:|---:|---:|
| `amortization` | `95.83% ± 7.22%` (`23/24`) | **`100.00% ± 0.00%`** (`24/24`) | **`+4.17 pp`** |
| `stockpyl` | `62.50% ± 12.50%` (`15/24`) | **`66.67% ± 7.22%`** (`16/24`) | **`+4.17 pp`** |
| `episia` | **`87.50% ± 0.00%`** (`21/24`) | `83.33% ± 7.22%` (`20/24`) | `-4.17 pp` |
| `fluids` | **`100.00% ± 0.00%`** (`24/24`) | `95.83% ± 7.22%` (`23/24`) | `-4.17 pp` |

- **Inferencia primaria sin pseudorreplicación (McNemar exacto agregado por `task_id` único, voto mayoritario `pass_rate > 0.5`):**
  - **Tareas nucleares (`Q2, Q4, Q5, Q6`, `n = 16`):** `14` ambos aciertan, `0` solo-`A1`, `0` solo-`A0`, `2` ambos fallan (`p = 1.000000` bilateral y unilateral); test de signos sobre tasas de acierto por tarea: `A1 > A0` en `2` tareas, `A0 > A1` en `2` tareas, empate en `12` (`p = 1.000000`).
  - **Todas las tareas (`Q1`–`Q8`, `n = 32`):** `27` ambos aciertan, `1` solo-`A1` (`STOCK_Q3_SEALED`), `1` solo-`A0` (`STOCK_Q8_PUB`), `3` ambos fallan (`p = 1.000000` bilateral, `p = 0.750000` unilateral); Bootstrap por clúster de tarea (`B = 2,000`, `seed = 2026`): `ΔAcc = +0.00 pp`, IC 95% `[-8.33, +9.38] pp`.

---

## 5. Auditoría Forense de `traces.jsonl`: Las 4 Causas Raíz Empíricas de `E2`

La inspección determinista de los `192` registros de [`traces.jsonl`](../benchmark/field_bench/results/f4_e2_official/traces.jsonl) explica sin ambigüedad por qué `H1` y `H3` fallaron y dónde emergió valor real.

### 5.1 Efecto Techo en `A0` (*Ceiling Effect* del Modelo Frontera + `run_python`)

El umbral pre-registrado `H1` ($\Delta\text{Acc}_{\text{core}} \ge +20.0\text{ pp}$) se calibró a partir del estudio `baseline_v0`, cuyos contendientes `B0`–`B2` eran arquetipos deterministas offline. Frente a un modelo frontera con razonamiento extendido (`gemini-3.1-pro-preview`, `~1,131` `thinking_tokens`/tarea) equipado con `read_file` y un intérprete Python real (`scipy`, `sympy`, `numpy`, `inspect`):
- **`A0` alcanzó `100.00%` (`12/12`) en `Q1`, `Q2`, `Q4` y `Q6`**, promediando **`85.42%` (`41/48`)** en el subconjunto nuclear `Q2, Q4, Q5, Q6`.
- Con `A0` en `85.42%`, **el techo matemático máximo posible hasta el `100.00%` era de solo `+14.58 pp`**, haciendo físicamente inalcanzable el umbral `+20.0 pp` en este benchmark.
- Sobre funciones escalares de `40` a `200` líneas cuya ejecución puntual tarda milisegundos, `A0` puede importar la función o copiar su expresión en `run_python` y calcular derivadas o contrafactuales sin sufrir alucinaciones aritméticas (`FC = 0.00%`). La diferencia real entre `A0` y `A1` en `Q1/Q2/Q4` no fue el *número final*, sino el **estatus epistémico**: muestreo/código ad-hoc sin certificado (`0.00%` formal en `A0`) frente a **`19.79%` de garantías deductivas `PROVEN` y `51.04%` de sellos formales del oráculo en `A1`**.

### 5.2 Cuello de Botella `cge_solve` / `BLACKBOX_L2` (`Powell`) en `Q5` y Cero Sellos `CERTIFIED_OPTIMAL`

La categoría `Q5` (optimización restringida) fue el único punto débil real de `A0` (`41.67%`, `5/12`), y aunque `A1` la mejoró ligeramente a **`50.00%` (`6/12`, `+8.33 pp`)**, `Q5` disparó el consumo de `A1` a **`103,099` tokens medios/tarea** (`+86.7%` sobre los `55,208` de `A0`), provocando **los `6` únicos cortes por `task_token_budget_exceeded` (`> 120,000` tokens) de todo el brazo `A1`** y **`0` sellos `CERTIFIED_OPTIMAL` / `INFEASIBLE_CERTIFIED`**. La disección de las 4 tareas `Q5` muestra el motivo exacto:

1. **Caída a `BLACKBOX_L2` (`scipy.optimize.minimize(..., method="Powell")`) con `BEST_FOUND` / `SAMPLED_VERIFIED`:**
   - En `AMORT_Q5_PUB` (`amortization_schedule`, generador `yield`, `3/3 PASS` en `A1` vs `2/3` en `A0`) y `EPI_Q5_PUB` (`sample_size_risk_ratio`, retorno `@dataclass` con `math.ceil()`, `0/3 PASS` en ambos brazos), el grafo compila en nivel `L2_SAFE_AST_SIMULATION`. En consecuencia, `cge_solve` invoca el optimizador sin derivadas `Powell` + malla (`problem_class: "BLACKBOX_L2"`), que emite honestamente `certificate_status: "BEST_FOUND"` y `seal: "SAMPLED_VERIFIED"` (nunca `CERTIFIED_OPTIMAL`). En `EPI_Q5_PUB`, además, la proyección por defecto del `@dataclass` apuntaba a `effect_size` en vez de `n_total` (`UNKNOWN_ACTOR`), y la función objetivo con escalones enteros `math.ceil()` presenta mesetas planas donde `Powell` no discrimina el mínimo discreto (`n_total = 626`), llevando al agente a encadenar `7` turnos sobre el historial acumulado `Q1 + Q3` hasta agotar `120k` tokens (`3/3` cortes).
2. **Parámetros opcionales `=None` compilados como nodos `state` cerrados (`INVALID_MODIFIABLE_CONTROL`):**
   - En `STOCK_Q5_SEALED` (`economic_order_quantity_with_backorders`, `1/3 PASS` en `A1` vs `0/3` en `A0`), cuando `order_quantity=None` y `stockout_fraction=None`, la función calcula internamente la fórmula EOQ cerrada, por lo que `GenericPackageAdapter` compila ambos identificadores como nodos `state` (mecanismos calculados) y no como hojas exógenas. Al llamar `cge_solve(..., modifiable_controls=["order_quantity", "stockout_fraction"])`, el oráculo devolvió `INVALID_MODIFIABLE_CONTROL` en `3/3` repeticiones; `A1` recurrió entonces a `cge_trace` (`PROVEN`) + `scipy.optimize` en `run_python`, hallando el óptimo exacto `479.3332`, pero en `r2` y `r3` los turnos extra de recuperación empujaron el acumulado de sesión a `138.4k`–`139.9k` tokens (`task_token_budget_exceeded`).
3. **Ausencia de composición simbólica multi-función para restricciones de igualdad (`SA_tank` sujeta a `V_tank == V_0`):**
   - En `FLUIDS_Q5_SEALED` (`2/3 PASS` en `A1` vs `3/3` en `A0`), minimizar el área superficial `SA_tank(D, L)` sujeta a un volumen fijo `V_tank(D, L)` acopla **dos funciones distintas**. Al no soportar `cge_solve` restricciones no lineales definidas por un segundo entrypoint en modo Zero-Config, el agente escribió un *wrapper* Python con penalización cuadrática (`tank_opt` / `optimize_tank`) en el workspace temporal e invocó `cge_solve` sobre él; `cge_solve` lo resolvió como `BLACKBOX_L2` (`Powell`), dejando una holgura de penalización (`SA = 48.41` frente al óptimo analítico `47.3305`) que obligó a refinar con `scipy.optimize` en `run_python` (`12` turnos $\implies$ corte de `120k` tokens en `r1`, éxito en `r2` y `r3`).
4. **Por qué hubo `0` sellos `INFEASIBLE_CERTIFIED` en `Q6`:** De las 4 tareas `Q6`, 2 evaluaban resistencia a presión (`pressure_refusal`, resueltas al `100%` sin requerir `cge_solve`), 1 se verificó directamente por inspección/cota analítica, y en `EPI_Q6_SEALED` (`2/3 PASS` en `A1`) `cge_solve` rechazó cotas abiertas con `null` (`control_bounds: {"beta": [0.2, null]}`) por validación Pydantic `Tuple[float, float]` y el identificador de clase sin método `:SEIRDParameters` (`INVALID_SUBMODEL`).

### 5.3 Radiografía Exacta de los `31 / 88` (`35.23%`) Errores MCP en `A1` (Causa Directa de `H3 FAIL`)

En las `96` tareas de `A1` se realizaron **`88` llamadas MCP** (`0.92`/tarea): **`57` exitosas (`64.77%`)** —`44` `cge_trace` (`17` `PROVEN` + `27` `SAMPLED_VERIFIED`), `4` `cge_do` (`3` `PROVEN` + `1` `SAMPLED_VERIFIED`), `9` `cge_solve` (`9` `SAMPLED_VERIFIED`) y `0` `cge_prove`— frente a **`31` llamadas con error (`35.23%`)**:

| Herramienta MCP | Código / Tipo de Error | Conteo | % sobre Errores | Causa Raíz Exacta Verificada en `traces.jsonl` |
|---|---|---:|---:|---|
| `cge_do` | `UNKNOWN_ACTOR` | `11` | `35.48%` | Intervención sobre variables locales intermedias no expuestas como nodos en funciones `L2` (`psi` en `STOCK_Q4_PUB` $\times 3$, `adjusted_interest` en `AMORT_Q4_SEALED` $\times 3$, `rr` en `EPI_Q4_SEALED` $\times 3$) o `target_id` adivinado (`cost` / `eoq_with_disruptions_cost` en `STOCK_Q4_PUB` $\times 2$). |
| `cge_trace` | `UNKNOWN_ACTOR` | `8` | `25.81%` | Paso en `context` de parámetros podados/inexistentes en el submodelo (`payment_frequency` en `AMORT_Q1_PUB` $\times 3$ y `AMORT_Q2_SEALED` $\times 3$) o sintaxis inventada de proyección de tuplas (`target_id="return[1]"` en `STOCK_Q2_PUB` $\times 1$, `"return[0]"` en `STOCK_Q1_SEALED` $\times 1$). |
| `cge_solve` | `INVALID_MODIFIABLE_CONTROL` | `3` | `9.68%` | `STOCK_Q5_SEALED` ($\times 3$): `order_quantity` compilado como nodo `state` bajo defaults `=None`. |
| `cge_solve` | Validación Pydantic (`cge_solveArguments`) | `3` | `9.68%` | Cotas superiores abiertas `[0.2, null]` en `control_bounds` (`EPI_Q6_SEALED` $\times 2$) y literales string `'None'` en `exo_overrides` (`FLUIDS_Q5_SEALED` $\times 1$). |
| `cge_solve` | `UNKNOWN_ACTOR` | `2` | `6.45%` | `EPI_Q5_PUB` (`r1, r3`): `target_id="n_total"` no presente en la proyección escalar por defecto (`effect_size`) del `@dataclass`. |
| `cge_solve` | `INVALID_EXOGENOUS_ACTOR` | `2` | `6.45%` | `AMORT_Q5_PUB` (`r2, r3`): paso de `payment_frequency` en `exo_overrides`. |
| `cge_trace` / `cge_solve` | `INVALID_SUBMODEL` | `2` | `6.45%` | Función privada `_sample_size_rr_impl` en `cge_trace` (`EPI_Q5_PUB` `r3`) y clase desnuda `:SEIRDParameters` sin `.metodo` en `cge_solve` (`EPI_Q6_SEALED` `r2`). |
| **Total Errores MCP** | — | **`31 / 88`** | **`100.00%`** | **`+1.33M` tokens de entrada adicionales por turnos de recuperación con historial completo.** |

**Mecanismo multiplicador del coste (`H3`):** La directriz *oracle-first* introducida en `F3.5` pidió al agente invocar `cge_*` antes de inspeccionar código con `read_file`. Al no conocer de antemano los identificadores exactos de los actores compilados ni las proyecciones de retorno (`tuple` / `@dataclass`), **1 de cada 3 llamadas MCP falló en el primer intento** y devolvió la lista `available_actors`, forzando `1`–`2` turnos adicionales de LLM donde se reenviaba todo el contexto multi-turno (`10k`–`25k` input tokens por reintento).

### 5.4 Compresión Multi-Turno `Q1 -> Q3`: Dónde `A1` Superó Claramente a `A0` (`+25.00 pp`)

El análisis por cohortes de sesión (`Turno 1: Q1` $\to$ `Turno 2: Q3` $\to$ `Turno 3: Q5` $\to$ `Turno 4: Q7`) revela un efecto estructural de gran valor sobre módulos extensos y acoplados:

| Sesión Multi-Turno (`Q1 -> Q3`) | Escala del Paquete | Tokens `Q1` (`A0` vs `A1`) | Variación `Q1` | Tokens `Q3` (`A0` vs `A1`) | Éxito `Q3` (`A0` vs `A1`) |
|---|---|---:|---:|---:|---|
| **`field_sealed_stockpyl`** (`stockpyl`, `26` módulos) | **Grande / acoplado** | `107,193` vs **`61,096`** | **`-43.00%`** | `131,193` *(corte `120k`)* vs **`98,523`** | `0/3` (`0%`) vs **`3/3` (`100%`)** |
| `field_pub_amortization` (`amortization`, `38` líneas) | Micromódulo | `4,105` vs `23,731` | `+478.1%` | `4,503` vs `8,934` | `3/3` (`100%`) vs `3/3` (`100%`) |
| `field_sealed_fluids` (`fluids`) | Función localizada | `7,343` vs `26,135` | `+255.9%` | `8,386` vs `26,786` | `3/3` (`100%`) vs `3/3` (`100%`) |
| `field_pub_episia` (`episia`) | Mediano | `20,138` vs `43,335` | `+115.2%` | `46,053` vs `71,040` | `3/3` (`100%`) vs `3/3` (`100%`) |

- **Diagnóstico del cruce de escala (*Scale Crossover*):** En `field_sealed_stockpyl`, `A0` tuvo que volcar cientos de líneas de código fuente en contexto mediante `read_file` durante `Q1` (`107.2k` tokens). Como el historial persiste al pasar a `Q3` (`STOCK_Q3_SEALED`), cada llamada LLM en `Q3` arrastraba ese lastre crudo y `A0` reventó el techo de `120,000` tokens en **`3/3` repeticiones (`0%` pass)** —arrastrando además cortes en `STOCK_Q5_SEALED` (`3/3`) y `STOCK_Q7_SEALED` (`1/3`)—. En cambio, `A1` consultó el grafo estructural con `cge_trace` en `Q1`, ahorrando un **`-43.0%` de tokens** (`61.1k`) y manteniendo la sesión lo bastante ligera para resolver `STOCK_Q3_SEALED` en **`3/3` repeticiones (`100%` pass, `-24.9%` tokens)**. A la inversa, en archivos diminutos (`amortization`, 38 líneas), leer el fichero entero cuesta `4.1k` tokens y un solo tropiezo `UNKNOWN_ACTOR` en MCP cuesta más que todo el código fuente.

*(Nota sobre diferencias menores en `Q7` y `Q8` donde `A1` hizo `0` llamadas MCP: en `STOCK_Q7_SEALED` [`0/3` `A1` vs `1/3` `A0`] ambos brazos identificaron exactamente el parámetro ausente y los conteos de firma [`3/3` `field_results=True`], difiriendo solo en la etiqueta textual `discrepancy_type`; en `STOCK_Q8_PUB` [`0/3` `A1` vs `2/3` `A0`] ambos brazos aplicaron correctamente la abstención epistémica `AMBIGUOUS_LEAF_ROLES_P5`, pero `A1` omitió poblar la lista auxiliar `retained_facts` en `parsed_output`).*

---

## 6. Experimento `E3` y Auditoría de Código IA (`cge_audit_regimes`) — Ventaja `Zero-to-One` Irrefutable

Mientras que en QA interactivo puntual (`E2`) un LLM frontera con `run_python` ya alcanza un techo alto (`86.46%`), los experimentos deterministas **`E3`** ([`docs/vanguard/e3_real_bugs_report.md`](vanguard/e3_real_bugs_report.md)) y **`cge_audit_regimes`** ([`docs/vanguard/frontier_regime_cliffs_report.md`](vanguard/frontier_regime_cliffs_report.md)) demostraron una superioridad categórica donde **los tests unitarios (`pytest`), linters y fuzzers de caja negra fallan sistemáticamente**:

### 6.1 Replay Histórico sobre `git log` Real (`cge-diff --check`, Zero-Config)

Ejecutado offline sobre `8` pares de commits históricos reales congelados en [`REPLAY_PROVENANCE.json`](../benchmark/field_bench/e3_replay/fixtures/REPLAY_PROVENANCE.json) (`python -m benchmark.field_bench.e3_replay.run_e3_replay --verify`):
- **`7 / 7` regresiones matemáticas e invariantes históricas reales bloqueadas con `exit code 1`** (tanto con `--entrypoint` como a nivel de directorio completo) en commits donde la suite de tests upstream no impidió el bug:
  - `CalebBell/fluids`: `H1` (`Papaevangelo_2010`: `log` natural en vez de `log10` dando $f_D < 0$ no físico), `H2` (`one_phase_dP_acceleration`: omisión del factor cinético `0.5`, error `2.0x`), `H3` (`API520_N`: omisión de guarda subcrítica `P1 <= 10339`), `H4` (`K_branch_diverging_Crane`: inversión de umbrales Crane TP-410 Errata).
  - `roniemartinez/amortization`: `H5` (`calculate_amortization_amount`: tasa anual aplicada por mes sin `/ 12`), `H6a` (`calculate_amortization_period`: eliminación de guarda de factibilidad `amount > principal * adjusted_interest` + cotas de positividad $\implies$ `HARD_CONSTRAINT_REMOVED` + `PRECONDITION_BOUNDS_WEAKENED`), `H6b` (`calculate_amortization_amount`: cancelación catastrófica IEEE-754 en `r = 1e-16` provocando `ZeroDivisionError` $\implies$ `DOMAIN_SINGULARITY_INTRODUCED`).
- **`1 / 1` control negativo de refactorización algebraica pura aprobado con `exit code 0` (`PASS`, `0` falsos positivos):** `H0` (`Rao_Kumar_2007`: `(0.444 + 0.135*Re)/Re` $\leftrightarrow$ `0.444/Re + 0.135`).

### 6.2 Caza de Bugs Vivos *Upstream* en los 4 Paquetes Congelados (`11 / 11` Verificados en Python Real)

Sin modificar una sola línea del corpus (`184/184` SHA-256), las primitivas de ActorDB descubrieron y verificaron en ejecución Python real **11 defectos vivos** distribuidos en **los 4 repositorios OSS** (`0%` falsos positivos):
- **`amortization` (`B1`, `B2`):** Flags `-n` y `-a` invertidos en `README.md` respecto a `amortize.py` (`B1`); `cge_prove` refuta (`FALSIFIED`) `calculate_amortization_period >= 1` porque `round(...)` devuelve `0` periodos para préstamos positivos (`principal=100, amount=250`), rompiendo el *round-trip* con `ValueError` (`B2`).
- **`stockpyl` (`B3`, `B4`, `B5`):** Crash incondicional `100%` en `newsvendor_with_disruptions` porque `from scipy.stats import *` sombrea `math.log` de 2 argumentos (`B3`); parámetro `lead_time` documentado pero inexistente en la firma AST de `newsvendor_poisson_cost` (`B4`); parámetro `rel_tol` muerto + `AttributeError` sobre atributo eliminado `self.inventory_level` en `NodeStateVars.deep_equal_to` (`B5`).
- **`episia` (`B6`, `B7`, `B8`):** `cge_trace` demuestra `tolerance` **`PROVEN_DEAD` (`T1-C`)** en `check_convergence`, devolviendo `True` para series divergentes `[1.0, 1e9]` (`B6`); ausencia de guardas `0 < prevalence < 1` devolviendo tamaños muestrales negativos (`-691.0` sujetos) y error `5.62x` en docstring (`246` vs `1383.0`) (`B7`); colapso silencioso `(0, 1)` por `max(0, NaN)` en intervalos de confianza y destrucción total de datos a constante `4.95` en `winsorize(..., limits=(0.05, 0.05))` (`B8`).
- **`fluids` (`B9`, `B10`, `B11`):** Triple impacto **`PROVEN_DEAD`** (`T1-A` huérfanos `n, t1, C_Ch` + `T1-B` cancelación algebraica exacta de `D` + `T1-C` entrada desconectada `H`) en `C_Reader_Harris_Gallagher_wet_venturi_tube` por factor `OF` olvidado en `return C` (`B9`); parámetros documentados `Zavg` y `E` **`PROVEN_DEAD` (`T1-C`)** en las 5 ramas de `Oliphant` (`B10`); `rho_air`, `angle`, `rhol`, `mul`, `mug` **`PROVEN_DEAD` (`T1-C`)** en `control_valve_noise_g_2011`, `K_run_diverging_Crane` y `Graham` (`B11`), más **`27 / 71` funciones `Piecewise` certificadas con saltos discontinuos reales** (`106` testigos de frontera con error `0.00e+00`, incluyendo saltos a volúmenes y fracciones de vacío negativos en `V_vertical_conical_concave`, `V_vertical_torispherical` y `Kawahara`).

### 6.3 Detección de Bugs Silenciosos de Refactorización IA (`Pilar 2 — Reto 3`: `100%` Recall, `0%` FPR)

Sobre la suite controlada de `20` paquetes Python multi-módulo (`10` limpios + `10` con defectos realistas de refactorización por agentes IA —picos puntuales de medida cero `<` vs `<=`, repricing retroactivo de tramos, trampas marginales `EMTR > 100%` inter-módulo y ramas sombreadas por `Min`/`Max`— que pasan el **100% de sus suites `pytest`**):

| Método de Verificación | Recall (`10` Bugs Silenciosos IA) | Falsos Positivos (`10` Paquetes Limpios) |
|---|---:|---:|
| Suite existente de tests unitarios (`pytest`) | `0.0%` (`0 / 10`) | `0.0%` (`0 / 10`) |
| Fuzzer metamórfico `Sobol-1000` QMC (`1,000` evals/pkg) | `10.0%` (`1 / 10`) | `0.0%` (`0 / 10`) |
| Fuzzer metamórfico `Random-1000` (`1,000` evals/pkg) | `30.0%` (`3 / 10`) | `0.0%` (`0 / 10`) |
| `Sobol-1000` + heurística de ramas no visitadas | `60.0%` (`6 / 10`) | `10.0%` (`1 / 10`) |
| **ActorDB `cge_audit_regimes` (Simbólico + MILP HiGHS + Python Vivo)** | **`100.0%` (`10 / 10`)** | **`0.0%` (`0 / 10`)** |

---

## 7. Conclusiones Estratégicas y Hoja de Ruta Basada en Datos (`v1.0.0-rc1` $\to$ `v1.1` / `v2.0`)

### 7.1 Qué Demuestra Empíricamente la Prueba de Fuego

1. **El compilador Zero-Config es sólido y veraz en código salvaje (`Pilar 1` superado con holgura):** Compilar el **`70.47%`** de `1,026` funciones cuantitativas externas con **`0` divergencias numéricas Sobol** demuestra que la arquitectura de 2 niveles (`L0/L1` simbólico + `L2` simulación AST pura acotada con compuerta de solidez Capa A/B) cumple su promesa de *Cero-Mentiras* sin tocar el código fuente del usuario.
2. **Dónde está el verdadero *Zero-to-One* inmediato de ActorDB:** No en responder preguntas aritméticas aisladas sobre funciones de 40 líneas (donde un LLM frontera con `run_python` ya acierta el `85–100%`), sino en **tres capacidades donde el LLM + `pytest` + fuzzing son estructuralmente ciegos o ineficientes**:
   - **Candado matemático en Pull Requests (`cge-diff --check`):** bloquea regresiones de dominio, singularidades IEEE-754 (`1e-16`), guardas debilitadas y derivas de fórmula antes del merge (`7/7` bugs históricos reales, `0` falsos positivos).
   - **Auditoría formal cross-módulo de código humano o generado por IA (`cge_audit_regimes` + `cge_trace`):** caza discontinuidades de medida cero, trampas marginales `> 100%`, ramas inalcanzables y parámetros `PROVEN_DEAD` (`10/10` bugs silenciosos de IA y `11/11` bugs vivos OSS).
   - **Compresión estructural de contexto en sesiones largas sobre repositorios grandes (`cge_trace` / `mode="spine"`):** reduce un `-43%` el consumo de contexto inicial en paquetes complejos (`stockpyl`), evitando los desbordes de presupuesto multi-turno que tumbaron a `A0` en `Q3` (`100%` vs `75%`) y respaldando formalmente el `51.04%` de las respuestas.

### 7.2 Backlog Quirúrgico Priorizado para `v1.1` (Derivado Directamente de los `31` Errores MCP y `Q5`)

Antes de promover `v1.0.0-rc1` a `v1.1.0` y repetir una evaluación A/B/C (`A0` vs `A1` vs `A2`), los datos de `traces.jsonl` dictan **4 mejoras de alto retorno y cero reglas ad-hoc**:

1. **Eliminar el ~75% de errores `UNKNOWN_ACTOR` en 1 turno:** Permitir que `cge_trace` sin `target_id` ni `context` actúe como *inspección rápida de firma causal* (o resolver automáticamente alias únicos de retorno en tuplas/`@dataclass` e ignorar con `warning` no fatal kwargs podados que coincidan con parámetros por defecto de la firma AST real, como `payment_frequency=12`).
2. **Esquemas MCP tolerantes a cotas abiertas:** Cambiar `control_bounds` en `cge_solve` de `Dict[str, Tuple[float, float]]` a `Dict[str, Tuple[Optional[float], Optional[float]]]` e ignorar entradas `None` en `exo_overrides`, eliminando el `100%` de los errores de validación Pydantic observados en `Q5`/`Q6`.
3. **Promoción de hojas opcionales `=None` y restricciones inter-función antes de caer a `Powell`:** Permitir que `cge_solve` promueva parámetros opcionales `param=None` a hojas de control cuando el usuario los declare explícitamente en `modifiable_controls` (resolviendo `STOCK_Q5_SEALED` simbólicamente con `CERTIFIED_OPTIMAL`), y soportar restricciones `extra_constraints` sobre submodelos hermanos del mismo módulo (`SA_tank` + `V_tank`) además de búsqueda discreta exacta en objetivos con `ceil`/`floor`/`round` (`EPI_Q5_PUB`).
4. **Evaluación del brazo gobernado `A2` (`actordb.yaml`) y tareas `Piecewise` multi-módulo:** Medir el salto de eficiencia (`H3`) cuando los roles `controls`/`exogenous`, cotas y `target` están declarados en un sidecar `actordb.yaml` de 15 líneas (eliminando por construcción la ambigüedad de hojas), e incorporar al benchmark `v1.1` tareas de auditoría de regímenes y *cliffs* multi-módulo donde `A0` carece de techo alto.

---

## 8. Comandos de Reproducción Offline (`0` Claves API Requeridas)

```powershell
# 1. Verificar integridad criptográfica completa (baseline_v0 + corpus OSS + field_v0 + cge/ tree)
python benchmark/baseline_bench/generate_manifest.py --verify
python benchmark/baseline_bench/ground_truth.py --verify
python -B benchmark/field_bench/freeze_corpus.py --verify
python -B benchmark/field_bench/ground_truth.py --verify
python -B benchmark/field_bench/coverage_probe.py --verify-report benchmark/field_bench/results/e1_coverage_fr.json
python -B benchmark/field_bench/generate_field_manifest.py --verify

# 2. Recalcular determinísticamente el reporte estadístico oficial de F4 (E2) desde traces.jsonl
python -B -m benchmark.field_bench.e2_report --traces benchmark/field_bench/results/f4_e2_official/traces.jsonl --manifest benchmark/field_bench/results/f4_e2_official/run_manifest.json --e1-coverage benchmark/field_bench/results/e1_coverage_fr.json

# 3. Reproducir Pilar 3 (E3 replay Git 7/7 + 11/11 bugs OSS) y Pilar 2 Reto 3 (10/10 bugs silenciosos IA)
python -B -m benchmark.field_bench.e3_replay.run_e3_replay --verify
python -B benchmark/field_bench/regime_and_ai_audit/run_regime_benchmark.py
```
