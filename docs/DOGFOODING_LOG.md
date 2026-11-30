# PROTOCOLO Y BITÁCORA DE DOGFOODING EN 3 CAPAS (`ActorDB & CGE`)

> **Propósito:** Garantizar que cada sesión de ingeniería y cada Pull Request en este repositorio utilice nuestras propias primitivas (`cge_trace`, `cge_do`, `cge_solve`, `cge_prove` y `cge.diff`) como candado cotidiano, capturando fricciones reales de UX, determinismo y rendimiento antes de que lleguen a repositorios externos (**Pilar 4 del DoD `v1.0`** en [`docs/HOJA_DE_RUTA_CONCEPTUAL.md`](HOJA_DE_RUTA_CONCEPTUAL.md)).

---

## 1. Arquitectura Operativa: Las 3 Capas de *Dogfooding*

### Capa 1 — Candado Automático Local y en Pull Requests (`make dogfood` + `cge-diff`)
- **Alcance:** Ejecución determinista, en **`< 5 s` de cómputo efectivo (`~3.0 s`)** y **100% de solo lectura** sobre archivos sellados (`python -B`, cero escritura de `.pyc` en `golden_case/`), auditando nuestros paquetes de referencia (`examples/saas_governed` y `golden_case`) en local antes de cada commit, complementada en CI por [`.github/workflows/causal-diff.yml`](../.github/workflows/causal-diff.yml) sobre `golden_case`, `examples/saas_governed`, `examples/saas_unit_economics` y los módulos cuantitativos sancionados.
- **Qué comprueba en cada ejecución:**
  1. `cge_trace(..., mode="spine")` verifica activamente `status == "OK"`, `seal == "PROVEN"`, presencia de cuellos de botella de Lengauer-Tarjan (`len(structural_bottlenecks) >= 1`), conteo exacto esperado de actores muertos en el grafo completo (`compression_telemetry["total_dead_nodes_count"]`: `0` en `examples/saas_governed` y `1` [`brand_awareness`] en `golden_case`, evitando el sesgo de leer solo el subconjunto proyectado `dead_node_ids` del `spine`) y compresión real de contexto (`compression_factor_x > 1.0`).
  2. `cge.diff --git-repo . --base-ref <base> --head-ref WORKTREE --subpath <pkg> --check` compara contra `merge-base(HEAD, main)` cuando estamos en una rama de *feature* por delante de `main` (atrapando regresiones acumuladas en commits intermedios de la rama), o contra `HEAD~1` en `main` / `HEAD` en clones superficiales (admitiendo también override explícito `make dogfood BASE_REF=<ref>`), bloqueando si `DiffVerdict == FAIL`.
- **Comandos de sesión:**
  - **Linux / macOS / WSL:**
    ```bash
    make dogfood
    ```
  - **Windows PowerShell (sin `make` nativo):**
    ```powershell
    python -B -c "import os, subprocess, sys, time; from cge.mcp import cge_trace; from cge.diff.__main__ import main as diff_main; t0 = time.perf_counter(); targets = (('examples/saas_governed', 0), ('golden_case', 1)); git_q = lambda *a: subprocess.run(['git', '--no-optional-locks', *a], capture_output=True, text=True); head_sha = git_q('rev-parse', '--verify', 'HEAD^{commit}').stdout.strip(); main_ref = 'main' if git_q('rev-parse', '--verify', 'main^{commit}').returncode == 0 else 'origin/main'; mb_p = git_q('merge-base', 'HEAD', main_ref); mb_sha = mb_p.stdout.strip()[:12] if mb_p.returncode == 0 and mb_p.stdout.strip() != head_sha else ''; exp = os.environ.get('BASE_REF', '').strip(); exp_bad = bool(exp) and git_q('rev-parse', '--verify', exp + '^{commit}').returncode != 0; cands = [exp, 'HEAD'] if exp else ([mb_sha] if mb_sha else []) + ['HEAD~1', 'HEAD']; r_base = lambda s: exp if exp_bad else next((r for r in cands if r and git_q('cat-file', '-e', r + ':' + s).returncode == 0), 'HEAD'); run_one = lambda s, exp_d: (tr := cge_trace(source_path=s, mode='spine'), tr.get('status') == 'OK' or sys.exit('[dogfood] cge_trace failed on %s: %s' % (s, tr)), ct := tr['compression_telemetry'], (tr.get('seal') == 'PROVEN' and len(tr.get('structural_bottlenecks') or []) >= 1 and ct.get('total_dead_nodes_count') == exp_d and ct.get('compression_factor_x', 0) > 1.0) or sys.exit('[dogfood] spine invariant regression on %s: seal=%s bottlenecks=%s total_dead=%s (expected %d) ct=%s' % (s, tr.get('seal'), tr.get('structural_bottlenecks'), ct.get('total_dead_nodes_count'), exp_d, ct)), print('[dogfood:spine] %s: seal=%s bottlenecks=%d dead=%d abstain=%d compression=%sx (-%s%%, %d->%d tok)' % (s, tr['seal'], len(tr['structural_bottlenecks']), ct['total_dead_nodes_count'], ct['total_abstained_dead_nodes_count'], ct['compression_factor_x'], ct['payload_reduction_pct'], ct['full_payload_est_tokens'], ct['returned_payload_est_tokens'])), rc := diff_main(['--git-repo', '.', '--base-ref', r_base(s), '--head-ref', 'WORKTREE', '--subpath', s, '--format', 'markdown', '--check']), rc == 0 or sys.exit(rc)); [run_one(s, d) for s, d in targets]; print('[dogfood] ALL GREEN (exec=%.2fs)' % (time.perf_counter() - t0))"
    ```

### Capa 2 — Uso en Vivo del Servidor MCP `actordb-cge` en Sesiones de Desarrollo
- **Regla operativa:** Durante nuestras sesiones de ingeniería, depuración de adaptadores o diseño de tareas (`F2`–`F5`), el agente/desarrollador conecta y consulta activamente el servidor MCP `actordb-cge` (`actordb-mcp --transport stdio`) en lugar de inspeccionar únicamente código plano a ojo.
- **Registro sin burocracia (1–2 líneas):** Toda aspereza real detectada al usar las herramientas MCP (errores opacos, rutas relativas, invalidación de caché, bordes de versiones Python, falsas alarmas o latencia) se anota inmediatamente en la **Bitácora de Fricciones (§2)** en **1–2 líneas** junto con el commit que la resuelve o su estado abierto.

### Capa 3 — Medición Continua de Compresión Real (`mode="spine"`, `dominators` y `ABSTAIN`)
- **Métrica de control de contexto:** Cada vez que auditamos un paquete interno o externo con grafos medianos/grandes, registramos la relación real entre el cono completo (`mode="full"`) y el esqueleto crítico (`mode="spine"`), comprobando:
  - Factor de compresión de payload/tokens (`compression_factor_x`, `payload_reduction_pct`, `full_payload_est_tokens -> returned_payload_est_tokens`).
  - Fidelidad estructural de los cuellos de botella post-dominadores de Lengauer-Tarjan (`structural_bottlenecks`).
  - Cero falsos positivos en `PROVEN_DEAD` gracias a la abstención epistémica explícita `ABSTAIN_OPAQUE_CONE` sobre conos con cajas grises (`L2`/`L3`/`L5`).

---

## 2. Bitácora de Fricciones Reales Cazadas (Capa 1 + Capa 2)

| ID | Fecha | Capa | Componente / Sujeto | Fricción real detectada (1–2 líneas) | Resolución y Commit |
|---|---|---|---|---|---|
| **`DF-001`** | `2026-11-13` | Capa 2 (`MCP en vivo`) | `actordb-cge` / `examples/saas_governed` | Al consultar `source_path="examples/saas_governed"` con ruta relativa cuando el `cwd` del proceso MCP no coincidía con la raíz del workspace, `os.path.exists` fallaba al resolver el paquete y su caché SHA-256. | Normalización determinista de rutas relativas contra `workspace_root` en `RepositoryCausalEngine._resolve_existing_path` y `ActorDBOracle` (`bbae71b`). |
| **`DF-002`** | `2026-11-15` | Capa 1 (`CI PR #2`) | `cge/mcp/prover.py` (Python 3.12 vs. 3.14) | El prover intervalar invocaba `math.fma` directamente (introducido en Python 3.13 y verde en local sobre Python 3.14), rompiendo la matriz CI sobre Python 3.12 en Ubuntu y Windows. | Fallback exacto IEEE-754 `_py_fma` (`_fma`) con redondeo único vía `fractions.Fraction` para Python 3.11/3.12 + test de regresión (`754bc94`). |
| **`DF-003`** | `2026-11-30` | Capa 1/3 (`Sonda E1 v0`) | `cge/ingest_adapters/` + `cge/mcp/` (`fluids`) | La auditoría Sobol de `E1 v0` cazó `8` divergencias silenciosas (`FIDELITY_NUMERICAL_DIVERGENCE`) donde constantes globales no resueltas quedaban como símbolos libres evaluados a `0.0` bajo sello `PROVEN`. | Bloqueo estricto `UnboundSymbolicConstantError` y compuerta de solidez simbólica Capa A/B: `FIDELITY_NUMERICAL_DIVERGENCE` bajó de `8 -> 0` y `Cov_micro` subió de `27.68% -> 60.14%` (`0fc9ff2`, `83ca672`). |
| **`DF-004`** | `2026-11-30` | Capa 1 (`make dogfood`) | `cge/mcp/__init__.py` + `cge/diff/engine.py` | Al activar `make dogfood`, `cge.mcp` importaba `FastMCP`/`uvicorn`/`RichHandler` en frío (contaminando `stderr` con logs `INFO`) y `cge.diff` duplicaba ingesta, `SystemAuditor` y MINLP sobre árboles SHA-256 idénticos (`~4.7–6.1 s`). | Carga perezosa PEP 562 de `FastMCP` en `cge.mcp` y deduplicación por equivalencia SHA-256 byte a byte en `CausalDiffEngine.diff()` (preservando paridad exacta de `base_system_id` / `head_system_id`), bajando el cómputo de `make dogfood` a `~3.0 s` sin alterar el reporte. |

*(Añadir nuevas fricciones reales debajo en 1–2 líneas conforme aparezcan en `F2`–`F5`.)*

---

## 3. Línea Base Verificada de Compresión y Dominadores (Capa 3)

Mediciones deterministas obtenidas con `make dogfood` (`cge_trace(..., mode="spine")` en commit `356a8ae`):

| Paquete / Modelo | Sello | Nodos (`full -> spine`) | Dominadores Lengauer-Tarjan (`structural_bottlenecks`) | Muertos / Abstenciones (`PROVEN_DEAD` / `ABSTAIN`) | Tokens est. (`full -> spine`) | Compresión (`factor` / `-%`) |
|---|---|---:|---:|---:|---:|---:|
| [`examples/saas_governed`](../examples/saas_governed) | `PROVEN` | `9 -> 6` | `3` (`gross_revenue`, `effective_price`, `sla_reserve`) | `0` / `0` | `1.758 -> 703` | **`2.50x`** (`-60.00%`) |
| [`golden_case`](../golden_case) | `PROVEN` | `12 -> 7` | `2` (`sales`, `demand`) | `1` (`brand_awareness`, omitido en `spine`) / `0` | `4.453 -> 972` | **`4.58x`** (`-78.17%`) |
