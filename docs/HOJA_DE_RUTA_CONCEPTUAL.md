# HOJA DE RUTA CONCEPTUAL, PROBLEMÁTICAS Y DECISIONES FUNDACIONALES
## Proyecto ActorDB & Causal Logic Engine
**Documento vivo de trabajo**  
*Propósito: Registro formal de la reflexión sobre la nueva tecnología, sus problemáticas críticas y decisiones abiertas para su seguimiento, modificación y descarte/tachado.*

---

## I. Pilares de la Nueva Tecnología (Propuesta Conceptual)

- [ ] **1. Representación Causal-Lógica con Guardas (*Guarded Causal DSL*):**
  Unificar en una misma declaración compacta:
  - Lógica discreta y permisos (estados/guardas para SMT / Z3).
  - Lógica cuantitativa y estocástica (mecanismos continuos, elasticidades, optimización MINLP / CVaR).
  - Lógica relacional indexada (conjuntos de actores parametrizados).

- [x] **2. Separación de Naturalezas Epistémicas y Degradación Honesta (`L0`–`L5`):**
  - Anclajes `@extracted` (`L0`), `@empirical` (`L1`), `@contract` (`L2`), Subrogado con Región de Confianza (`L3`), Oráculo Puro (`L4`), `@boundary` de efectos cortados (`L5`) y leyes `@normative`.
  - Distinción gramatical inquebrantable entre sellos **`PROVEN`** (demostrado simbólicamente) y **`SAMPLED_VERIFIED(N, err)`** (verificado empíricamente sobre $N$ muestras), con propagación por el eslabón más débil $\mathcal{L}_{\text{eff}}(Q) = \min_{v \in \text{Anc}} \mathcal{L}(v)$.

- [ ] **3. Escalabilidad por Zoom Algebraico (Composicionalidad Modular):**
  - Capacidad de condensar algebraicamente subgrafos internos de módulos complejos en "bloques con puertos" para no inundar el contexto de la IA ni al usuario *(primer peldaño operativo ya incorporado en `cge_trace` mediante dominadores de Lengauer-Tarjan `structural_bottlenecks` y `mode="spine"` con telemetría de compresión)*.

- [x] **4. Lenguaje de Consulta Causal (*Causal Query Language*):**
  - Primitivas formales para agentes de IA y analistas expuestas vía protocolo estándar MCP (`cge/mcp/`) y motor diferencial CI/CD (`cge/diff/`): `cge_trace` (rutas, cuellos de botella de Lengauer-Tarjan, modo `spine`, derivadas totales exactas y nodos muertos `T1` con clasificación epistémica `PROVEN_DEAD` vs. `ABSTAIN_OPAQUE_CONE`), `cge_do` (intervenciones contrafactuales de Pearl con cirugía de grafo), `cge_solve` (receta óptima certificada LP/MILP/QP/NLP/MINLP o `Minimal IIS`) y `cge_prove` (verificación formal de invariantes `PROVEN` / `SAMPLED_VERIFIED` / `FALSIFIED`).

---

## II. Las 5 Problemáticas Críticas a Resolver

> *Nota: Conforme vayamos profundizando y resolviendo cada una, marcaremos `[x]` y documentaremos la solución acordada.*

### [x] P1. La Frontera de lo Imperativo (Cajas Grises y Efectos Secundarios)
- **El desafío:** Gran parte del código real no son funciones matemáticas puras; contiene clases mutables, llamadas de red, ORMs y librerías externas en C.
- **Solución adoptada:** Taxonomía de opacidad `O1`–`O5`, espectro graduado de conocimiento `L0`–`L5` con regla de degradación honesta del eslabón más débil, purificación funcional de estado mutable (`O2`), corte causal de efectos externos hacia actores exógenos `U` (`L5`), protocolo híbrido de contratos verificables `@contract` (`L2`), subrogados con región de confianza explícita (`L3`) y principios de ejecución segura en *sandbox* con presupuesto $B_{\max}$.
- **Estado:** **Resuelta conceptualmente** en [**`docs/02_FRONTERA_IMPERATIVA_Y_CONTRATOS.md`**](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/02_FRONTERA_IMPERATIVA_Y_CONTRATOS.md).

---

### [x] P2. Tiempo, Estado y Bucles de Retroalimentación (Non-DAGs)
- **El desafío:** Muchos sistemas tienen memoria intertemporal ($S_{t+1} = f(S_t, X_t)$), colas, inventarios encadenados o bucles causales cerrados que violan la aciclicidad simple.
- **Solución adoptada:** Clasificación formal de todo ciclo por su retardo total $\Lambda(C) = \sum \ell(e)$ (**ciclos dinámicos** $\Lambda \ge 1$ expandibles a un DAG exacto $\mathcal{G}_T$ con plantilla intensional compacta, frente a **lazos algebraicos** $\Lambda = 0$ resueltos como punto fijo con auditoría de existencia/unicidad); soporte de horizontes con valor terminal, control deslizante MPC, planes abiertos y políticas paramétricas extraídas del código; invariante obligatoria de no-anticipatividad; y tiempo continuo/DES fuera del alcance inicial.
- **Estado:** **Resuelta conceptualmente** en [**`docs/03_TIEMPO_ESTADO_Y_CICLOS.md`**](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/03_TIEMPO_ESTADO_Y_CICLOS.md).

---

### [ ] P3. Cardinalidad y Actores Indexados (Escalar vs. Tensorial/Relacional)
- **El desafío:** Pasar de `precio` (1 escalar) a `precio[producto, tienda]` (decenas de miles de instancias de un mismo tipo de actor sujetas a restricciones compartidas de presupuesto o logística).
- **Riesgo:** Explosión del tamaño del grafo si se expande ingenuamente a miles de nodos individuales en el archivo declarativo.
- **Frente de investigación:** Diseñar la semántica de "clases o plantillas de actores" con dimensiones indexadas sin multiplicar la verbosidad del lenguaje.
- **Estado:** *Pendiente de profundización.*

---

### [ ] P4. Fusión de Lógica Booleana/Simbólica con Optimización Continua
- **El desafío:** Los solvers lógicos (SMT) sufren con operaciones continuas no lineales trascendentes ($\sqrt{x}, \log x$), y los solvers continuos (SLSQP/HiGHS) sufren con lógica booleana arbitraria.
- **Riesgo:** Cuello de botella computacional si no se diseña una orquestación híbrida limpia.
- **Frente de investigación:** Arquitectura en dos pasos: reducción de espacio de búsqueda por SMT / regímenes activos $\to$ optimización continua condicionada.
- **Estado:** *Pendiente de profundización.*

---

### [x] P5. Protocolo de Ingesta Asistida por LLM sin Falsa Confianza
- **El desafío:** El código fuente crudo muchas veces no declara explícitamente si un parámetro es una palanca controlable ($X$) o una variable exógena ($U$). El LLM puede inferir la semántica de negocio, pero no debe inventar relaciones no respaldadas.
- **Solución adoptada:** Arquitectura de ingesta universal en 2 capas (`GenericPackageAdapter` + sidecar declarativo `actordb.yaml`). En modo Zero-Config todas las hojas sin contrato nacen como `exogenous` (`unclassified_leaves`) impidiendo inventar palancas; `cge_solve` exige o bien `modifiable_controls` explícitos por consulta (respetando siempre las guardas AST duras) o bien un contrato `actordb.yaml` validado determinísticamente contra el AST (`CONTRACT_AST_MISMATCH`), rechazando cualquier ambigüedad con `AMBIGUOUS_LEAF_ROLES_P5`.
- **Estado:** **Implementada y verificada** en [**`docs/06_INGESTA_UNIVERSAL_P5_Y_ACTORDB_YAML.md`**](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/06_INGESTA_UNIVERSAL_P5_Y_ACTORDB_YAML.md).

---

## III. Decisiones Fundacionales Abiertas (Bifurcaciones de Diseño)

### [x] Decisión 1: Alcance del Dominio Inicial
- ~~**Opción A (Amplitud Total):** Intentar modelar cualquier repositorio de software (drivers, frontend React, infraestructura).~~
- **Opción B Evolucionada (Especialización en el Núcleo Causal-Lógico con Aislamiento de Plomería):** `ActorDB` se conecta a repositorios reales, ignora automáticamente la capa de presentación/transporte/plomería y modela el **Núcleo de Decisión, Reglas y Estado** bajo la tupla extendida $\mathcal{M}_{\text{ActorDB}} = \langle U, X, V_{\text{num}}, V_{\text{logic}}, \mathcal{F}, \mathcal{C}, \mathcal{G} \rangle$, soportando tanto metas cuantitativas ($J \in \mathbb{R}$) como metas lógicas de elegibilidad/estado ($\Phi \in \{\text{True}, \text{False}\}$).
- **Elección acordada:** **Opción B Evolucionada** — Documentada formalmente en [**`docs/01_ALCANCE_Y_ONTOLOGIA_DOMINIO.md`**](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/01_ALCANCE_Y_ONTOLOGIA_DOMINIO.md).

---

### [x] Decisión 2: Fuente de la Verdad Primaria
- ~~**Opción A (Code-First):** El código existente manda; la tecnología genera una radiografía derivada que se sincroniza continuamente.~~
- ~~**Opción B (Spec-First):** El archivo declarativo es el contrato rector del negocio que audita y condiciona el código.~~
- **Opción C (Co-evolución Híbrida):** Inicia como Code-First mediante ingesta estática automática (`GenericPackageAdapter` Zero-Config), y permite enriquecer el paquete con un sidecar declarativo `actordb.yaml` validado contra el AST (`CONTRACT_AST_MISMATCH`) que gobierna la optimización y las auditorías diferenciales `cge.diff` en CI/CD.
- **Elección acordada:** **Opción C (Co-evolución Híbrida)** — Implementada en [**`docs/06_INGESTA_UNIVERSAL_P5_Y_ACTORDB_YAML.md`**](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/06_INGESTA_UNIVERSAL_P5_Y_ACTORDB_YAML.md).

---

### [x] Decisión 3: Nivel de Expresividad de la Gramática
- **Opción A (Minimalismo Radical):** Vocabulario declarativo mínimo en `actordb.yaml` (`submodels`, `entrypoint`, `target`, `sense`, `controls`, `exogenous`, `bounds`, `constraints`) inmediato de auditar para humanos y de bajísimo coste en tokens para agentes MCP.
- ~~**Opción B (Riqueza Tipada Completa):** Tipado exhaustivo, contratos formales estilo Eiffel/Rust, soporte nativo de distribuciones estocásticas complejas y lógica temporal de primer orden.~~
- **Elección acordada:** **Opción A (Minimalismo Radical)** — Implementada en [**`docs/06_INGESTA_UNIVERSAL_P5_Y_ACTORDB_YAML.md`**](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/06_INGESTA_UNIVERSAL_P5_Y_ACTORDB_YAML.md).

---

### [x] Decisión 4: Arquitectura de Persistencia y Runtime
- **Opción A Evolucionada (Sidecar Declarativo Plano + Caché O(1) por Firma en Servidor MCP):** Archivos planos `actordb.yaml` versionados en el repositorio junto al código Python, compilados al vuelo y cacheados en memoria $O(1)$ invalidados instantáneamente por firma SHA-256 del árbol de archivos (`_compute_repo_fs_signature`), sin requerir demonios propietarios externos.
- ~~**Opción B (Motor Residente / Daemon Local):** Un servicio en segundo plano que indexa y vigila cambios en tiempo real en los archivos del proyecto.~~
- **Elección acordada:** **Opción A Evolucionada** — Implementada en `cge/ingest_adapters/` y `cge/mcp/`.

---

## IV. Posicionamiento, Definition of Done `v1.0` (4 Pilares) y Horizonte `v2.0`

### 1. Posicionamiento Oficial
**ActorDB & Causal Graph Engine (CGE)** es una plataforma de **auditoría causal, oráculo de decisión (MCP) y candado matemático en Pull Requests para código Python cuantitativo y de reglas de negocio**, diseñada tanto para ingenieros de software/operaciones como para agentes de IA, **sin exigir reescribir la lógica de producción en otro lenguaje ni mantener modelos duplicados fuera del repositorio**.

### 2. Cierre Explícito del Spike Lean 4 (`NO-GO`) y Rescate Quirúrgico hacia `cge_trace`
En la rama experimental congelada `exp/vanguard-lean-grh` (`e7f2b86`, evaluada sobre `lsernau/grh-lean` — `grh/` con `299.902` líneas y `grh-compact/` con `76.149` líneas) se verificó empíricamente que **NO abrimos línea de producto para Lean 4**:
- **Por qué es un `NO-GO` de producto:** (a) el ~80% del núcleo diferencial de ActorDB (`cge_do`, `cge_solve` LP/MILP/MINLP + `Minimal IIS`, `cge_prove` Sobol, compuerta epistémica `P5` y `GenericPackageAdapter` sobre AST Python) es ontológicamente inaplicable a demostraciones formales en `Prop` donde no existen palancas de decisión $X$ ni intervenciones numéricas; (b) el análisis estático sin kernel sufre un techo irreducible de opacidad del **`4.63%` al `10.20%`** ante el elaborador y la síntesis silenciosa de typeclasses de Lean 4; y (c) el ecosistema Lean 4 ya dispone de verificadores de kernel independientes (`nanoda`, `lean4lean`, `con-leche`) y grafos sobre `.olean` (`Lean Atlas`/`Compass`, `lean-lsp-mcp`), por lo que desviar recursos retrasaría nuestra validación en el mercado Python donde no tenemos competidor directo.
- **Las 3 primitivas algorítmicas rescatadas hacia `cge_trace` (`356a8ae`):**
  1. **Árbol de dominadores estructurales de Lengauer-Tarjan (`structural_bottlenecks`):** detección en tiempo casi lineal de cuellos de botella post-dominadores exactos sobre el cono causal invertido hacia la meta.
  2. **Modo `spine` con compresión de contexto (`mode="spine"` + `max_depth`):** proyección del esqueleto causal crítico (dominadores + rutas principales + sufijos contiguos con sensibilidad exacta) acompañada de telemetría determinista de reducción de bytes/tokens (`compression_telemetry`).
  3. **Clasificación epistémica `ABSTAIN` en detección de código muerto (`PROVEN_DEAD` vs. `ABSTAIN_OPAQUE_CONE`):** separación rigurosa entre actores cuya irrelevancia causal está demostrada simbólica/estructuralmente (`PROVEN_DEAD`, con `0` falsos positivos en regímenes `Piecewise` y guardas duras) y aquellos situados tras conos opacos `L2`/`L3`/`L5` sin testigo empírico donde el motor se abstiene honestamente (`ABSTAIN_OPAQUE_CONE`).

### 3. Definition of Done `v1.0` (4 Pilares Obligatorios — Reto Insignia `1 + 3`)
El lanzamiento de `ActorDB v1.0` queda supeditado a superar simultáneamente estos **4 pilares verificables**:

1. **Pilar 1 — Cero-Mentiras en Código Salvaje (`E1`):**
   - `FIDELITY_NUMERICAL_DIVERGENCE == 0` y `Cov_micro >= 60%` sobre el corpus congelado `R-real-externo` (`1.026` funciones públicas cuantitativas distribuidas en 4 paquetes OSS externos bajo licencia MIT, **sin reglas ad-hoc por nombre de repositorio**).
   - *Estado (`FR = bd4fe5b`, [`e1_coverage_fr.md`](../benchmark/field_bench/results/e1_coverage_fr.md)):* **VERIFICADO EN VERDE (`PASS`)** con `FIDELITY_NUMERICAL_DIVERGENCE == 0` y `Cov_micro = 70.47%` (`723 / 1.026`, `Cov_macro = 66.16%`, más `73 / 432` métodos OOP también con `0` divergencias).
2. **Pilar 2 — Ventaja Empírica en Agentes LLM y Código IA (`E2` — Reto 3):**
   - Benchmark A/B ciego con partición sellada 50/50 (**3 repeticiones independientes**, **0 *LLM-as-a-Judge***): ganancia de exactitud $\text{Acc}(A_1) - \text{Acc}(A_0) \ge +20\text{ pp}$ en las categorías nucleares `Q2` / `Q4` / `Q5` / `Q6`, tasa de falsa confianza $\text{FC}(A_1) \le 5\%$ (con $\text{FC}(A_1) \le \text{FC}(A_0)$), menor o igual coste efectivo $\text{Tokens / Correct}$, y **demostración reproducible de detección de fallos silenciosos en lógica cuantitativa generada o refactorizada por agentes IA donde los tests unitarios pasan en verde**.
   - *Estado (`F4` / `F5`, [`docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md`](08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md)):* **MIXTO / PARCIAL (`v1.0.0-rc1`)** — `H2` **`PASS`** (`FC = 0.00%`) y Reto 3 **`PASS`** (`cge_audit_regimes`: **`10/10` = `100%` recall y `0%` FPR** frente a `0%` en `pytest`), mientras que en QA interactivo Zero-Config `H1` **`FAIL`** (empate `85.42%` core / `86.46%` global con efecto techo en `A0`; `+25.00 pp` en `Q3` y `51.04%` sellos formales en `A1`) y `H3` **`FAIL`** (`55,034.2` vs `38,726.5` `Tokens/Correct` por `31/88` errores MCP y caída a `Powell` en `Q5`).
3. **Pilar 3 — Evidencia Irrefutable en el Mundo Real (`E3` — Reto 1):**
   - **(a) Replay histórico reproducible con `cge-diff`:** reproducción sobre **2–3 commits históricos reales** de bugs matemáticos/causales extraídos del `git log` de repositorios OSS externos donde la suite de tests existente no frenó la regresión, probando que `cge-diff --check` habría bloqueado el Pull Request.
   - **(b) Hallazgos verificables *upstream*:** detección real y documentada de discrepancias *Doc vs. Código* (`Q7`), guardas rotas o parámetros muertos en repositorios públicos de terceros (con intención explícita de reportarlos responsablemente *upstream*).
   - *Estado (`PR #4` + `PR #6`, [`docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md`](08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md) §6):* **VERIFICADO EN VERDE (`PASS`)** con **`7/7` regresiones históricas reales bloqueadas (`exit 1`) + `1/1` control negativo (`exit 0`)** y **`11/11` bugs vivos *upstream*** verificados en ejecución Python real en los 4 paquetes OSS (`0%` falsos positivos).
4. **Pilar 4 — Fricción Cero (`< 3 min`) + Dogfooding en 3 Capas:**
   - Instalación limpia y demo local reproducible en **`< 3 min` sin claves API**, GitHub Action `cge-diff` enchufable en **10 líneas de YAML**, y **protocolo activo de uso interno en 3 capas** sobre nuestro propio repositorio ([`docs/DOGFOODING_LOG.md`](DOGFOODING_LOG.md) + `make dogfood`).
   - *Estado (`F5`):* **VERIFICADO EN VERDE (`PASS`)** en [`README.md`](../README.md), [`.github/actions/cge-diff/action.yml`](../.github/actions/cge-diff/action.yml) y [`docs/DOGFOODING_LOG.md`](DOGFOODING_LOG.md) (`DF-001`..`DF-009`).

### 4. Horizonte *Moonshot* `v2.0` (tras `P3` — Reto 2)
Una vez certificado `v1.0` y resuelta la **Problemática `P3`** (cardinalidad tensorial y actores indexados sin explosión combinatoria del grafo), el horizonte insignia de `ActorDB v2.0` abordará la **auditoría causal y prescriptiva de sistemas indexados a gran escala**:
- **Leyes fiscales y sistemas de prestaciones públicas (tipo `PolicyEngine`):** detección automática de *benefit cliffs* con tasa marginal efectiva $> 100\%$ sobre hogares/tramos indexados y síntesis de reformas óptimas sujetas a techo presupuestario estricto.
- **Despacho económico e infraestructuras en red (tipo `PyPSA`):** auditoría de cuellos de botella nodales, precios sombra y sensibilidad contrafactual sobre redes eléctricas multi-periodo e inventarios multi-escalón.

---

## Historial de Revisiones
- **2026-11-11:** Creación del documento tras la refundación conceptual y limpieza del repositorio.
- **2026-11-11:** Resolución de la **Decisión Fundacional 1** en [`docs/01_ALCANCE_Y_ONTOLOGIA_DOMINIO.md`](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/01_ALCANCE_Y_ONTOLOGIA_DOMINIO.md) (Aislamiento del Núcleo de Decisión/Reglas, Test de Admisión de Actores y Metas Duales $\mathcal{G} = (J, \Phi)$).
- **2026-11-11:** Resolución de la **Problemática P1** en [`docs/02_FRONTERA_IMPERATIVA_Y_CONTRATOS.md`](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/02_FRONTERA_IMPERATIVA_Y_CONTRATOS.md) (Taxonomía de opacidad `O1`–`O5`, niveles epistémicos `L0`–`L5`, degradación honesta, distinción `PROVEN` vs `SAMPLED_VERIFIED`, purificación de estado y contratos `@contract`).
- **2026-11-11:** Resolución de la **Problemática P2** en [`docs/03_TIEMPO_ESTADO_Y_CICLOS.md`](file:///c:/Users/ussaa/Documents/Sistema%20de%20solcuiones%20automatizado/docs/03_TIEMPO_ESTADO_Y_CICLOS.md) (Clasificación de ciclos por retardo $\Lambda \ge 1$ vs lazos algebraicos $\Lambda = 0$, plantilla temporal compacta + DAG expandido $\mathcal{G}_T$, horizontes MPC/valor terminal, políticas paramétricas, no-anticipatividad y BMC/$k$-inducción).
- **2026-11-13:** Cierre de especificaciones operativas de CI/CD Causal Diff ([`docs/04_INTEGRACION_CICD_CAUSAL_DIFF.md`](04_INTEGRACION_CICD_CAUSAL_DIFF.md)), Catálogo del Oráculo MCP ([`docs/05_CATALOGO_ESCENARIOS_ORACULO_MCP.md`](05_CATALOGO_ESCENARIOS_ORACULO_MCP.md)), **Pilar 4**, **Problemática P5** y **Decisiones Fundacionales 2C, 3A y 4A** ([`docs/06_INGESTA_UNIVERSAL_P5_Y_ACTORDB_YAML.md`](06_INGESTA_UNIVERSAL_P5_Y_ACTORDB_YAML.md)).
- **2026-11-15:** Cierre del Paso 0 de higiene e instalabilidad (`pyproject.toml` con `mcp<2.0`, separación `test-fast`/`test-full`, workflow CI multiplataforma) y acuerdo estratégico de priorizar la **validación empírica externa** ([`docs/07_HITO_PRUEBA_DE_FUEGO_EXTERNA.md`](07_HITO_PRUEBA_DE_FUEGO_EXTERNA.md)) antes de abordar la expansión teórica hacia actores indexados (`P3`) u orquestación híbrida SMT+NLP (`P4`).
- **2026-11-30:** Cierre verificado de `F0` (`d581436`), `F1` (`E1 v0`: `Cov_micro = 27.68%`, `8` divergencias; `e69afa7`) y `F1.5` (`E1 v1`: `Cov_micro = 60.14%` [`617/1.026`], `0` divergencias; `0fc9ff2`, `83ca672`); cierre explícito `NO-GO` del spike Lean 4 (`exp/vanguard-lean-grh` `e7f2b86`) con rescate quirúrgico de dominadores Lengauer-Tarjan, `mode="spine"` y `ABSTAIN` en `cge_trace` (`356a8ae`); y codificación del **DoD `v1.0` (4 Pilares — Reto Insignia `1 + 3`)**, **Horizonte *Moonshot* `v2.0`** y **Dogfooding en 3 Capas** ([`docs/DOGFOODING_LOG.md`](DOGFOODING_LOG.md)).
- **2026-12-13:** Cierre empírico completo de la Prueba de Fuego Externa (`F0`–`F5`) sobre `FR = bd4fe5b` y publicación de [`docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md`](08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md) + `field_v0_manifest.json` (`v1.0.0-rc1`): Pilares 1 (`70.47%` Zero-Config, `0` divergencias), 3 (`7/7` regresiones Git + `11/11` bugs OSS) y 4 (`< 3 min` + Action 10 líneas + `DF-001..009`) en verde; Pilar 2 mixto (`H2` `PASS`, `10/10` bugs silenciosos IA `PASS`, `H1`/`H3` `FAIL` con backlog priorizado para `v1.1`).
