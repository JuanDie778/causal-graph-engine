# ActorDB — Causal Graph & Logic Engine (CGE) `v1.0.0-rc1`

> **Auditoría causal, oráculo de decisión (MCP) y candado matemático en Pull Requests para código Python cuantitativo y de reglas de negocio — sin reescribir la lógica de producción.**

---

## 🧭 Visión y Propósito

Mientras las bases de datos relacionales almacenan registros históricos (filas) y las bases vectoriales indexan fragmentos de texto por similitud semántica, **ActorDB & CGE** compila el núcleo de decisión y reglas de un repositorio Python en un **modelo estructural causal verificable** $\mathcal{M}_{\text{ActorDB}} = \langle U, X, V_{\text{num}}, V_{\text{logic}}, \mathcal{F}, \mathcal{C}, \mathcal{G} \rangle$ (variables exógenas $U$, palancas de control $X$, estados $V$, mecanismos $\mathcal{F}$, invariantes duras $\mathcal{C}$ y metas $\mathcal{G}$).

El objetivo es dotar tanto a ingenieros como a agentes de IA de tres compuertas deterministas donde `pytest` y el muestreo aleatorio son estructuralmente ciegos:
1. **Candado en Pull Requests (`cge-diff`):** bloquea regresiones matemáticas, singularidades IEEE-754, debilitamiento de guardas e introducción de parámetros muertos antes del merge.
2. **Oráculo MCP (`actordb-mcp`):** 5 primitivas formales (`cge_trace`, `cge_do`, `cge_solve`, `cge_prove`, `cge_audit_regimes`) con distinción inquebrantable entre sellos deductivos **`PROVEN` / `CERTIFIED_OPTIMAL` / `INFEASIBLE_CERTIFIED`** y verificación empírica **`SAMPLED_VERIFIED`**.
3. **Auditoría cross-módulo de código humano o generado por IA (`cge_audit_regimes`):** detecta discontinuidades de salto (*benefit/pricing cliffs*), picos puntuales de medida cero (`<` vs `<=`), trampas marginales (`EMTR > 100%`) y ramas muertas sombreadas entre módulos, sintetizando reparaciones prescriptivas óptimas.

Consulta [`MANIFIESTO.md`](MANIFIESTO.md), [`docs/HOJA_DE_RUTA_CONCEPTUAL.md`](docs/HOJA_DE_RUTA_CONCEPTUAL.md) y el informe empírico íntegro sin maquillaje en [`docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md`](docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md).

---

## 🚀 Onboarding Fricción Cero (`< 3 minutos`, `0` Claves API)

Requiere **Python $\ge$ 3.11** (verificado en CI sobre Python 3.12 en Ubuntu/Windows y Python 3.14 en Windows).

### Paso 1 — Instalación limpia (`~45 s`)

```bash
python -m pip install -e .
# Opcional para tests, linter y explorador visual FastAPI:
# python -m pip install -e ".[dev]"
```

*(Nota: `pyproject.toml` fija `mcp>=1.28,<2.0` por compatibilidad con `mcp.server.fastmcp.FastMCP`; la instalación expone los comandos `actordb-mcp` y `cge-diff`.)*

### Paso 2 — Demo local instantánea: Zero-Config + Auditoría de Cliffs + Reparación `QP` (`< 5 s`, sin API keys)

```bash
# 2a. Receta óptima certificada sobre un paquete gobernado por actordb.yaml (< 1 s)
python -B -c "from cge.mcp import cge_solve; r = cge_solve(source_path='examples/saas_governed'); print(r['certificate_status'], r['controls'])"

# 2b. Auditoría formal cross-módulo de cliffs fiscales y síntesis de reforma óptima (< 4 s)
python -B -c "from cge.mcp import cge_audit_regimes; r = cge_audit_regimes(source_path='examples/tax_benefit_cliffs', income_variable='earned_income', synthesize_repair=True, repair_controls=['post_cliff_base', 'voucher_phaseout_rate']); print('cliffs=', len(r['certified_cliffs']), 'repair=', r['prescriptive_repair']['certificate_status'], r['prescriptive_repair']['repaired_controls'])"
```

### Paso 3 — Candado diferencial local (`cge-diff`, `< 3 s`) y conexión MCP (`~30 s`)

```bash
# Comparar el árbol de trabajo actual contra HEAD~1 y fallar (exit 1) si hay regresiones causales
cge-diff --git-repo . --base-ref HEAD~1 --head-ref WORKTREE --subpath examples/saas_governed --format markdown --check
```

Para conectar el servidor MCP en **Antigravity / Claude Code / Cursor**, añade en tu `mcp_config.json`:

```json
{
  "mcpServers": {
    "actordb-cge": {
      "command": "actordb-mcp",
      "args": ["--transport", "stdio"]
    }
  }
}
```

---

## 🔒 GitHub Action `cge-diff` en 10 Líneas de YAML

Copia este archivo en `.github/workflows/cge-diff.yml` de cualquier repositorio Python cuantitativo (con o sin `actordb.yaml`) para auditar cada Pull Request y publicar el diagnóstico en el *Job Summary*:

```yaml
name: Causal Diff
on: [pull_request]
jobs:
  cge-diff:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }
      - uses: JuanDie778/causal-graph-engine/.github/actions/cge-diff@v1.0.0-rc1
        with: { subpath: "." }
```

*(La Composite Action en [`.github/actions/cge-diff/action.yml`](.github/actions/cge-diff/action.yml) resuelve automáticamente `origin/${GITHUB_BASE_REF}`, instala `actordb-cge`, publica el reporte Markdown en `$GITHUB_STEP_SUMMARY` y bloquea el merge con `exit code 1` ante regresiones críticas. Para políticas avanzadas con comentarios sticky y etiquetas de ratificación humana, ver [`.github/workflows/causal-diff.yml`](.github/workflows/causal-diff.yml) y [`docs/04_INTEGRACION_CICD_CAUSAL_DIFF.md`](docs/04_INTEGRACION_CICD_CAUSAL_DIFF.md).)*

---

## 📊 Evidencia Empírica Verificada (`v1.0.0-rc1` — Sin Maquillaje)

Todos los resultados están sellados bajo manifiestos SHA-256 reproducibles offline ([`field_v0_manifest.json`](benchmark/field_bench/field_v0_manifest.json) y [`baseline_v0_manifest.json`](benchmark/baseline_bench/baseline_v0_manifest.json)) y documentados al detalle en [`docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md`](docs/08_INFORME_PRUEBA_DE_FUEGO_EXTERNA.md):

| Estudio / Experimento | Sujeto Evaluado | Resultado Verificado | Veredicto |
|---|---|---|---|
| **`E1` — Cobertura Zero-Config (`H4`)** | `1,026` funciones públicas + `432` métodos OOP en 4 paquetes OSS MIT (`amortization`, `stockpyl`, `episia`, `fluids`) | **`70.47%` `Cov_micro` (`723/1,026`)**, **`66.16%` `Cov_macro`**, `73/432` OOP, **`0` divergencias numéricas Sobol** ($\le 10^{-6}$) | **`PASS`** |
| **`E3` — Replay Git & Bugs OSS Reales** | Historial Git upstream + auditoría estática/dinámica sobre el corpus congelado (`184` archivos) | **`7 / 7`** regresiones históricas bloqueadas por `cge-diff --check` (`+1/1` control algebraico limpio, `0` FP) y **`11 / 11`** bugs vivos *upstream* verificados en Python real | **`PASS`** |
| **Código IA Silencioso (`cge_audit_regimes`)** | `20` paquetes multi-módulo (`10` limpios + `10` con bugs de refactorización IA que pasan `100%` de `pytest`) | **`100.0%` recall (`10/10`) y `0.0%` FPR** (vs. `0.0%` `pytest`, `10.0%` `Sobol-1000` y `30.0%` `Random-1000`) + `27/71` saltos `Piecewise` certificados en OSS | **`PASS`** |
| **`E2` — Benchmark A/B Agente LLM (`H1`–`H3`)** | `gemini-3.1-pro-preview` (`192` ejecuciones, split ciego 50/50, `0` *LLM-as-a-Judge*, `A0` Python vs. `A1` Zero-Config MCP) | **`H2 PASS`** (`0.00%` falsa confianza); **`H1 FAIL`** (empate `85.42%` core / `86.46%` global por efecto techo en `A0`; **`+25.00 pp` en `Q3`** por compresión multi-turno `Q1->Q3` y **`51.04%` sellos formales** en `A1` vs `0%` en `A0`); **`H3 FAIL`** (`+42.1%` `Tokens/Correct` por `31/88` errores MCP y caída a `Powell` en `Q5`) | **`MIXED` (`rc1`)** |

---

## 🧪 Verificación, Tests e Integridad

| Objetivo | Linux / macOS (`make`) | Windows PowerShell | Duración orientativa |
|---|---|---|---|
| **Dogfooding 3 capas** | `make dogfood` | Ver bloque PowerShell en [`docs/DOGFOODING_LOG.md`](docs/DOGFOODING_LOG.md) | `< 5 s` |
| **Candados SHA-256 (`baseline` + `field`)** | `make verify-baseline && make verify-field-corpus` | `python benchmark/baseline_bench/generate_manifest.py --verify; python -B benchmark/field_bench/freeze_corpus.py --verify; python -B benchmark/field_bench/ground_truth.py --verify; python -B benchmark/field_bench/generate_field_manifest.py --verify` | `< 15 s` |
| **Lint acotado (`ruff`)** | `make lint` | `python -m ruff check cge/diff cge/ingest_adapters cge/mcp benchmark/field_bench tests/unit tests/test_ingest_adapters.py examples run_ui.py` | `< 2 s` |
| **Suite rápida (`test-fast`)** | `make test-fast` | `python -m pytest tests/unit tests/test_ingest_adapters.py golden_case/tests benchmark -m "not slow" -q` | `~90 s` |
| **Aceptación E2E + integridad** | `make test-e2e` | `python -m pytest tests/e2e_acceptance -q` | `~7 min` |
| **Suite completa (`test-full`)** | `make test-full` | `python -m pytest -q` | `~12 min` |

---

## 📁 Estructura del Repositorio

```text
├── pyproject.toml              # Paquete actordb-cge (1.0.0rc1), scripts actordb-mcp y cge-diff
├── Makefile                    # Atajos reproducibles (test-fast, dogfood, verify-field-corpus)
├── MANIFIESTO.md               # Tesis estratégica y formalización M_ActorDB
├── README.md                   # Onboarding < 3 min, GitHub Action en 10 líneas y evidencia empírica
├── cge/                        # Núcleo matemático congelado en FR = bd4fe5b
│   ├── mcp/                    # Servidor MCP, ActorDBOracle, prover intervalar y regime_auditor
│   ├── diff/                   # Motor Causal Diff estructural/semántico e integración Git read-only
│   ├── ingest_adapters/        # GenericPackageAdapter (Zero-Config + OOP + híbrido L0/L1+L2 + actordb.yaml)
│   └── solver/                 # Solvers exactos/numéricos (LP, MILP, QP, NLP, MINLP, Minimal IIS)
├── examples/                   # Paquetes multi-módulo ejecutables sin claves API
│   ├── saas_unit_economics/    # Capa 1: Zero-Config puro + compuerta epistémica P5
│   ├── saas_governed/          # Capa 2: Gobernado por sidecar declarativo actordb.yaml
│   └── tax_benefit_cliffs/     # Auditoría cross-módulo de benefit cliffs (>100% EMTR) y síntesis QP
├── docs/                       # Especificaciones (01..07), informe empírico final (08) y DOGFOODING_LOG.md
├── .github/
│   ├── actions/cge-diff/       # Composite Action oficial invocable en 10 líneas de YAML
│   └── workflows/              # Matrices CI multiplataforma (tests.yml) y gobernanza PR (causal-diff.yml)
├── golden_case/                # Caso operativo base (sellado en baseline_v0)
├── benchmark/
│   ├── baseline_bench/         # Estudio fundacional sellado (41 hashes SHA-256)
│   └── field_bench/            # Prueba de Fuego Externa (E1, E2 F4 oficial, E3 replay, field_v0_manifest.json)
├── tests/                      # Suites unitarias (tests/unit/) y aceptación E2E (tests/e2e_acceptance/)
└── ui/                         # Explorador visual local FastAPI (python run_ui.py golden_case)
```

---

## ⚠️ Límites Conocidos y Backlog hacia `v1.1` / `v2.0`

1. **Fricciones MCP Zero-Config identificadas en `E2` (`v1.0.0-rc1` $\to$ `v1.1`):** En modo Zero-Config sin inspección previa de actores, `1/3` de las llamadas MCP del agente en `F4` devolvieron `UNKNOWN_ACTOR` o errores de esquema en cotas abiertas `[0.2, null]`, y las optimizaciones sobre funciones `L2` (`yield` / `@dataclass` con `math.ceil`) caen al optimizador sin derivadas `Powell` (`SAMPLED_VERIFIED`), elevando el consumo de tokens frente a `run_python` directo en funciones cortas (`docs/08` §5 y §7.2).
2. **Fronteras actuales de `GenericPackageAdapter`:** Compila el `70.47%` de funciones cuantitativas escalares/proyectables cross-módulo y métodos OOP puros, absteniéndose honestamente ante mutación imperativa compleja en sitio (`O2`), pipelines `pandas`/`networkx` acoplados y actores tensoriales indexados (Problemática `P3`, horizonte `v2.0`).
3. **Doble pila histórica:** `ActorDBOracle` (`cge/mcp/`) y `CausalDiffEngine` (`cge/diff/`) operan nativamente sobre `GenericPackageAdapter` + `actordb.yaml`, mientras que `ui/` y `cge/universal_compiler.py` permanecen sobre la pila clásica para preservar intactos los `41` hashes SHA-256 de `baseline_v0`.
