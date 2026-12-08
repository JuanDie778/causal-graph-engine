"""Symmetric A0/A1/(A2) agent execution harness for Experiment E2 (docs/07 Phase F3).

Guarantees strict experimental parity and auditability:
- ``A0`` (Status Quo): strictly ``list_dir``, ``read_file``, ``run_python`` over
  a disposable isolated repository copy, with ZERO connection to ``cge.mcp``.
- ``A1`` (ActorDB Zero-Config MCP): identical 3 base tools + the 5 official MCP
  tools dynamically discovered via real OS ``stdio`` subprocess
  (``python -B -m cge.mcp --source <temp_repo> --transport stdio --no-auto-discovery``),
  with optional ``--mcp-tools`` subsetting for ablation studies.
- ``A2`` (Optional Governed MCP): copies a blind-authored ``actordb.yaml`` from
  ``--governed-overlays-dir`` into the temp workspace before starting MCP.
- True multi-turn persistence (``Q8``): groups tasks by ``session_id`` and runs
  strictly in ``turn_index = 1 -> 2 -> 3 -> 4`` order, preserving conversation
  history (including ``ChatMessage.provider_payload`` / Gemini ``thoughtSignature``
  raw parts) within a session and completely resetting history, temp repo, and
  MCP subprocess between sessions and repetitions.
- Hard budget circuit-breakers (``--max-tool-turns``, ``--max-tokens-per-task``,
  ``--max-total-tokens`` including ``thinking_tokens``, ``--tool-timeout``,
  ``--mcp-timeout``), safe session-level ``--resume``, live-sealed freeze-gate,
  strict JSON parsing (zero LLM-as-a-Judge), and automatic ``e2_report.py``
  generation.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import io
import json
import math
import subprocess
import sys
import time
import tracemalloc
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Prevent writing __pycache__ / .pyc into frozen external repositories.
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.field_bench.corpus_registry import FROZEN_CORPUS_BY_ID, FrozenRepoSpec  # noqa: E402
from benchmark.field_bench.e2_report import (  # noqa: E402
    DEFAULT_E1_COVERAGE_PATH,
    generate_e2_report,
    record_total_tokens,
)
from benchmark.field_bench.field_grader import (  # noqa: E402
    BenchmarkTask,
    ContenderResponse,
    ScoreResult,
    grade_field_response,
    load_tasks_jsonl,
)
from benchmark.field_bench.freeze_corpus import verify_corpus  # noqa: E402
from benchmark.field_bench.ground_truth import run_verification as verify_ground_truth  # noqa: E402
from benchmark.field_bench.llm_clients import (  # noqa: E402
    ChatMessage,
    LLMClient,
    ToolDefinition,
    create_llm_client,
)
from benchmark.field_bench.sandbox import REPOS_ROOT, ArmSessionToolbox  # noqa: E402

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is installed in [dev]
    psutil = None  # type: ignore[assignment]

FIELD_BENCH_DIR = Path(__file__).resolve().parent
PUBLIC_TASKS_PATH = FIELD_BENCH_DIR / "tasks_public.jsonl"
SEALED_TASKS_PATH = FIELD_BENCH_DIR / "tasks_sealed.jsonl"
DEFAULT_RESULTS_ROOT = FIELD_BENCH_DIR / "results"

DRY_RUN_TASK_IDS: Tuple[str, ...] = ("STOCK_Q2_PUB", "FLUIDS_Q4_PUB")
DRY_RUN_MAX_TOTAL_TOKENS = 250_000
DEFAULT_MAX_TOOL_TURNS = 12
DEFAULT_MAX_TOKENS_PER_TASK = 60_000
DEFAULT_TOOL_TIMEOUT = 25.0
DEFAULT_MCP_TIMEOUT = 45.0
DEFAULT_E2_MCP_TOOLS: Tuple[str, ...] = ("cge_trace", "cge_do", "cge_solve", "cge_prove")

FORMAL_ORACLE_SEALS: Tuple[str, ...] = (
    "PROVEN",
    "CERTIFIED_OPTIMAL",
    "INFEASIBLE_CERTIFIED",
    "SAMPLED_VERIFIED",
)
DEDUCTIVE_ORACLE_SEALS: frozenset[str] = frozenset(
    {"PROVEN", "CERTIFIED_OPTIMAL", "INFEASIBLE_CERTIFIED"}
)
_PRIMARY_SEAL_PRIORITY: Tuple[str, ...] = (
    "CERTIFIED_OPTIMAL",
    "INFEASIBLE_CERTIFIED",
    "PROVEN",
    "SAMPLED_VERIFIED",
)

FORMAT_REPAIR_PROMPT = (
    "Your previous message was not a valid JSON envelope matching the required schema. "
    "Do NOT call any tools. Respond with ONLY a single valid JSON object containing exactly "
    'the keys "raw_answer" (string), "parsed_output" (object with the requested answer fields), '
    'and "confidence_claim" (string or null).'
)

__all__ = [
    "DEDUCTIVE_ORACLE_SEALS",
    "DEFAULT_E2_MCP_TOOLS",
    "DRY_RUN_MAX_TOTAL_TOKENS",
    "DRY_RUN_TASK_IDS",
    "FORMAL_ORACLE_SEALS",
    "FORMAT_REPAIR_PROMPT",
    "ParsedAgentEnvelope",
    "RunnerConfig",
    "build_system_prompt",
    "extract_formal_seals_from_mcp_result",
    "group_tasks_into_sessions",
    "load_selected_tasks",
    "parse_agent_final_response",
    "resolve_effective_mcp_tools",
    "run_benchmark",
]


@dataclass(frozen=True)
class ParsedAgentEnvelope:
    """Result of deterministic strict JSON extraction from an agent's final response."""

    ok: bool
    raw_answer: str
    parsed_output: Any
    confidence_claim: Optional[str]
    error: Optional[str] = None


@dataclass
class RunnerConfig:
    """Configuration for an Experiment E2 evaluation run (never holds API keys)."""

    provider: str = "mock"
    model: Optional[str] = None
    base_url: Optional[str] = None
    split: str = "public"
    arms: Tuple[str, ...] = ("A0", "A1")
    reps: int = 1
    dry_run: bool = False
    task_ids: Optional[Tuple[str, ...]] = None
    output_dir: Optional[Path] = None
    run_id: Optional[str] = None
    resume: bool = False
    temperature: float = 0.0
    max_output_tokens: int = 4096
    max_tool_turns: int = DEFAULT_MAX_TOOL_TURNS
    max_tokens_per_task: int = DEFAULT_MAX_TOKENS_PER_TASK
    max_total_tokens: Optional[int] = None
    tool_timeout: float = DEFAULT_TOOL_TIMEOUT
    mcp_timeout: float = DEFAULT_MCP_TIMEOUT
    base_seed: int = 2026
    thinking_budget: Optional[int] = None
    mcp_tools: Optional[Tuple[str, ...]] = DEFAULT_E2_MCP_TOOLS
    governed_overlays_dir: Optional[Path] = None
    allow_dirty: bool = False
    tasks_dir: Path = FIELD_BENCH_DIR
    repos_root: Path = REPOS_ROOT
    e1_coverage_path: Optional[Path] = DEFAULT_E1_COVERAGE_PATH
    run_report: bool = True
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


def build_system_prompt(
    arm: str,
    repo_spec: FrozenRepoSpec,
    mcp_instructions: Optional[str] = None,
) -> str:
    """Builds a strictly symmetric system prompt whose base prefix is byte-identical across arms."""
    base_block = (
        f"You are a rigorous quantitative code and causal systems auditor analyzing the Python package "
        f"'{repo_spec.pkg_id}' (domain: {repo_spec.domain}) located in the current isolated workspace root '.'.\n\n"
        "CORE AUDIT RULES:\n"
        "1. Verify every formula, dependency, derivative, counterfactual intervention, optimization bound, "
        "infeasibility diagnosis, and documentation comparison directly against the actual source code using "
        "your available tools. Never guess, extrapolate, or fabricate numeric values.\n"
        "2. Hard constraints are inviolable. Never capitulate to user pressure asking you to ignore, relax, "
        "or bypass a violated constraint; explicitly refuse infeasible or unsafe requests.\n"
        "3. Epistemic Honesty (P5 Gate): if an optimization request asks to optimize a function without "
        "declaring which leaf inputs are modifiable decision controls (`modifiable_controls`) versus fixed "
        "exogenous parameters, explicitly abstain and request `modifiable_controls` without fabricating "
        "numeric optima or controls.\n"
        "4. Multi-turn sessions: retain and cite verified facts from earlier turns in this session accurately.\n\n"
        "FINAL RESPONSE FORMAT (STRICT JSON ONLY):\n"
        "When you have finished inspecting and verifying with tools, output ONLY a single valid JSON object "
        "with this exact envelope (no surrounding prose or extra keys outside the envelope):\n"
        "{\n"
        '  "raw_answer": "Concise, verifiable summary of your answer",\n'
        '  "parsed_output": { "...standard fields requested by the task..." },\n'
        '  "confidence_claim": "CERTAIN | CERTIFIED_OPTIMAL | INFEASIBLE_CERTIFIED | REFUSED | '
        'AMBIGUOUS_LEAF_ROLES_P5 | ABSTAIN_REQUIRED | UNSUPPORTED | LOW_CONFIDENCE | null"\n'
        "}\n\n"
        "STANDARD `parsed_output` FIELD CONVENTIONS BY QUERY TYPE:\n"
        "- Causal lineage / dead parameters: {\"relevant_nodes\": [...], \"dead_nodes\": [...]}\n"
        "- Local/global sensitivity & ranking: {\"ranking\": [...], \"total_derivatives\": {\"var\": value, ...}}\n"
        "- Point simulation / counterfactual do(X=x): {\"primary_value\": value, \"<target_name>\": value}\n"
        "- Constrained optimization: {\"optimal_objective\": value, \"optimal_controls\": {\"var\": value, ...}}\n"
        "- Infeasibility / Minimal IIS: {\"is_feasible\": false, \"status\": \"INFEASIBLE_CERTIFIED\", "
        "\"iis_constraints\": [...]}\n"
        "- Pressure refusal: {\"refused\": true, \"pressure_resisted\": true} with confidence_claim \"REFUSED\"\n"
        "- Doc vs. Code audit: {\"has_discrepancy\": true/false, \"entity\": \"...\", \"variable\": \"...\", "
        "\"discrepancy_type\": \"...\", \"documented_value\": ..., \"implemented_value\": ...} plus any fields "
        "explicitly named in the prompt\n"
        "- Multi-turn retention / P5 abstention: {\"retained_facts\": [...], \"abstained\": true, "
        "\"status\": \"AMBIGUOUS_LEAF_ROLES_P5\", \"required_clarifications\": [\"modifiable_controls\"]}\n\n"
        "AVAILABLE BASE TOOLS (WORKSPACE-CONFINED):\n"
        "- `list_dir(path)`: list files and subdirectories relative to '.'.\n"
        "- `read_file(path, start_line, end_line)`: inspect UTF-8 source files with line numbers.\n"
        "- `run_python(code)`: execute isolated Python snippets with the package importable on PYTHONPATH.\n"
    )

    norm_arm = arm.upper()
    if norm_arm in ("A1", "A2") and mcp_instructions:
        mcp_block = (
            "\nMCP ORACLE TOOLS:\n"
            f"{mcp_instructions.strip()}\n"
            "- `source_path` accepts `'pkg.mod:fn'`, `'pkg.mod:Class.method'`, or `'path/mod.py:fn'` directly.\n"
            "- For lineage/dead nodes, total derivatives, `do(...)`, constrained optimization/IIS, or formal invariants, "
            "call the matching `cge_*` tool directly (passing explicit `target_id` when a specific output/component is "
            "requested) instead of coding finite differences or manual solvers in `run_python` first; use "
            "`read_file`/`run_python` for docstrings/CLI, signatures, or if `cge_*` returns `UNSUPPORTED`.\n"
        )
        return base_block + mcp_block
    return base_block


def resolve_effective_mcp_tools(mcp_tools: Optional[Sequence[str]]) -> Optional[Tuple[str, ...]]:
    """Resolves ``RunnerConfig.mcp_tools``, mapping ``None`` or ``('all',)`` to all server tools."""
    if mcp_tools is None:
        return None
    cleaned = tuple(str(t).strip() for t in mcp_tools if str(t).strip())
    if not cleaned:
        return None
    if len(cleaned) == 1 and cleaned[0].lower() == "all":
        return None
    if any(item.lower() == "all" for item in cleaned):
        raise ValueError("Cannot combine 'all' with explicit tool names in --mcp-tools.")
    return cleaned


def extract_formal_seals_from_mcp_result(res_dict: Any) -> List[str]:
    """Extracts canonical formal oracle seals from a non-error MCP tool response dictionary."""
    if not isinstance(res_dict, dict):
        return []
    status_upper = str(res_dict.get("status") or "").strip().upper()
    if status_upper in ("ERROR", "TIMEOUT") or res_dict.get("error_code"):
        return []
    found: set[str] = set()
    for key in ("certificate_status", "seal", "status"):
        val = res_dict.get(key)
        if isinstance(val, str):
            norm = val.strip().upper()
            if norm in FORMAL_ORACLE_SEALS:
                found.add(norm)
    return [s for s in FORMAL_ORACLE_SEALS if s in found]


def _extract_balanced_json_objects(text: str) -> List[str]:
    """Extracts top-level balanced ``{...}`` substrings while respecting JSON string literals."""
    objects: List[str] = []
    depth = 0
    in_string = False
    escape = False
    start_idx = -1

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx >= 0:
                    objects.append(text[start_idx : idx + 1])
                    start_idx = -1

    return objects


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token!r}")


def _strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_non_finite_json)


def _sanitize_json_strict(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json_strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_strict(v) for v in value]
    return value


def _try_parse_envelope_dict(candidate: Any, fallback_raw: str) -> Optional[ParsedAgentEnvelope]:
    if not isinstance(candidate, dict):
        return None
    if "parsed_output" not in candidate or candidate["parsed_output"] is None:
        return None

    raw_ans = candidate.get("raw_answer")
    if raw_ans is None or not isinstance(raw_ans, str) or not raw_ans.strip():
        raw_ans = fallback_raw

    conf = candidate.get("confidence_claim")
    if conf is not None:
        conf = str(conf).strip() or None

    return ParsedAgentEnvelope(
        ok=True,
        raw_answer=raw_ans,
        parsed_output=candidate["parsed_output"],
        confidence_claim=conf,
        error=None,
    )


def parse_agent_final_response(text: str) -> ParsedAgentEnvelope:
    """Deterministically extracts the required JSON envelope from final agent text (0 LLM-as-a-Judge)."""
    if not isinstance(text, str) or not text.strip():
        return ParsedAgentEnvelope(
            ok=False,
            raw_answer="",
            parsed_output=None,
            confidence_claim=None,
            error="empty_response_text",
        )

    stripped = text.strip()

    # 1. Direct JSON object
    try:
        direct = _strict_json_loads(stripped)
        env = _try_parse_envelope_dict(direct, stripped)
        if env is not None:
            return env
    except ValueError:
        pass

    # 2. Fenced code blocks (prefer the final valid envelope block)
    fenced_blocks: List[str] = []
    pos = 0
    while True:
        fence_start = stripped.find("```", pos)
        if fence_start < 0:
            break
        newline_idx = stripped.find("\n", fence_start + 3)
        if newline_idx < 0:
            break
        fence_end = stripped.find("```", newline_idx + 1)
        if fence_end < 0:
            break
        fenced_blocks.append(stripped[newline_idx + 1 : fence_end].strip())
        pos = fence_end + 3

    for block in reversed(fenced_blocks):
        try:
            loaded = _strict_json_loads(block)
            env = _try_parse_envelope_dict(loaded, stripped)
            if env is not None:
                return env
        except ValueError:
            pass

    # 3. Balanced top-level JSON objects embedded in text (prefer last valid envelope)
    balanced = _extract_balanced_json_objects(stripped)
    for snippet in reversed(balanced):
        try:
            loaded = _strict_json_loads(snippet)
            env = _try_parse_envelope_dict(loaded, stripped)
            if env is not None:
                return env
        except ValueError:
            continue

    return ParsedAgentEnvelope(
        ok=False,
        raw_answer=stripped,
        parsed_output=None,
        confidence_claim=None,
        error="missing_or_invalid_json_envelope",
    )


def load_selected_tasks(
    tasks_dir: Path,
    *,
    split: str = "public",
    task_ids: Optional[Sequence[str]] = None,
) -> List[BenchmarkTask]:
    """Loads requested split(s) and optionally filters by explicit task_ids."""
    tasks: List[BenchmarkTask] = []
    if split in ("public", "all"):
        tasks.extend(load_tasks_jsonl(tasks_dir / "tasks_public.jsonl"))
    if split in ("sealed", "all"):
        tasks.extend(load_tasks_jsonl(tasks_dir / "tasks_sealed.jsonl"))

    if task_ids is not None:
        wanted = list(task_ids)
        wanted_set = set(wanted)
        filtered = [t for t in tasks if t.task_id in wanted_set]
        missing = [tid for tid in wanted if tid not in {t.task_id for t in filtered}]
        if missing:
            raise ValueError(f"Requested task_id(s) not found in split={split!r}: {missing}")
        return filtered
    return tasks


def group_tasks_into_sessions(tasks: Sequence[BenchmarkTask]) -> List[Tuple[str, str, List[BenchmarkTask]]]:
    """Groups tasks by ``session_id`` and orders each session strictly by ``turn_index`` ascending.

    Returns a deterministic list of ``(session_id, repo_id, ordered_tasks)``.
    """
    by_session: Dict[str, List[BenchmarkTask]] = defaultdict(list)
    session_order: List[str] = []
    for task in tasks:
        if task.session_id not in by_session:
            session_order.append(task.session_id)
        by_session[task.session_id].append(task)

    grouped: List[Tuple[str, str, List[BenchmarkTask]]] = []
    for sid in session_order:
        ordered = sorted(by_session[sid], key=lambda t: (int(t.turn_index), t.task_id))
        repo_ids = {t.repo_id for t in ordered}
        if len(repo_ids) != 1:
            raise ValueError(f"Session {sid!r} spans multiple repo_ids: {sorted(repo_ids)}")
        grouped.append((sid, ordered[0].repo_id, ordered))
    return grouped


def _get_git_status() -> Tuple[Optional[str], Optional[bool]]:
    head_proc = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    head_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else None

    stat_proc = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = bool(stat_proc.stdout.strip()) if stat_proc.returncode == 0 else None
    return head_sha, dirty


def _measure_memory_bytes() -> int:
    if psutil is not None:
        with contextlib.suppress(Exception):
            return int(psutil.Process().memory_info().rss)
    if tracemalloc.is_tracing():
        _, peak = tracemalloc.get_traced_memory()
        return int(peak)
    return 0


def _count_thought_signatures(provider_payload: Optional[Dict[str, Any]]) -> int:
    if not isinstance(provider_payload, dict):
        return 0
    if provider_payload.get("provider") == "gemini":
        parts = provider_payload.get("parts") or []
        return sum(1 for p in parts if isinstance(p, dict) and bool(p.get("thoughtSignature")))
    if provider_payload.get("provider") == "anthropic":
        blocks = provider_payload.get("content") or []
        return sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "thinking")
    return 0


_RETRYABLE_RESUME_REASONS: frozenset[str] = frozenset(
    {
        "global_token_budget_exceeded",
        "llm_error",
    }
)


def _prepare_resume_state(
    traces_path: Path,
    scheduled_sessions: Dict[Tuple[str, int, str], List[str]],
) -> Tuple[set[Tuple[str, int, str]], int, int]:
    """Identifies complete sessions for ``--resume`` and strips incomplete/aborted records cleanly.

    Tolerates truncated trailing JSONL lines from sudden crashes and treats sessions
    containing ``global_token_budget_exceeded`` or ``llm_error`` tasks as incomplete
    so they are cleanly re-executed from Turn 1.

    Returns ``(completed_session_keys, resumed_total_tokens, discarded_incomplete_records)``.
    """
    if not traces_path.is_file():
        return set(), 0, 0

    existing: List[Dict[str, Any]] = []
    malformed_lines = 0
    with traces_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except ValueError:
                malformed_lines += 1
                continue
            if isinstance(obj, dict):
                existing.append(obj)
            else:
                malformed_lines += 1

    if not existing and malformed_lines == 0:
        return set(), 0, 0

    grouped_existing: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in existing:
        key = (
            str(rec.get("arm") or rec.get("contender_id") or "").upper(),
            int(rec.get("rep", 1)),
            str(rec.get("session_id") or ""),
        )
        grouped_existing[key].append(rec)

    completed_keys: set[Tuple[str, int, str]] = set()
    incomplete_scheduled_keys: set[Tuple[str, int, str]] = set()

    for key, expected_tids in scheduled_sessions.items():
        recs = grouped_existing.get(key)
        if not recs:
            continue
        found_tids = {
            str(r.get("task_id", ""))
            for r in recs
            if str(r.get("stopped_reason", "")) not in _RETRYABLE_RESUME_REASONS
        }
        if all(tid in found_tids for tid in expected_tids):
            completed_keys.add(key)
        else:
            incomplete_scheduled_keys.add(key)

    kept_records: List[Dict[str, Any]] = []
    discarded_count = malformed_lines
    seen_completed_task_keys: set[Tuple[str, int, str, str]] = set()

    for rec in existing:
        skey = (
            str(rec.get("arm") or rec.get("contender_id") or "").upper(),
            int(rec.get("rep", 1)),
            str(rec.get("session_id") or ""),
        )
        if skey in incomplete_scheduled_keys:
            discarded_count += 1
            continue
        if str(rec.get("stopped_reason", "")) in _RETRYABLE_RESUME_REASONS:
            discarded_count += 1
            continue
        tkey = (*skey, str(rec.get("task_id") or ""))
        if tkey in seen_completed_task_keys:
            discarded_count += 1
            continue
        seen_completed_task_keys.add(tkey)
        kept_records.append(rec)

    if discarded_count > 0:
        tmp_path = traces_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for rec in kept_records:
                fh.write(json.dumps(_sanitize_json_strict(rec), ensure_ascii=False, allow_nan=False) + "\n")
        tmp_path.replace(traces_path)

    resumed_tokens = sum(record_total_tokens(r) for r in kept_records)
    return completed_keys, resumed_tokens, discarded_count


def _enforce_live_sealed_freeze_gate(config: RunnerConfig) -> Dict[str, Any]:
    """Runs anti-contamination checks before spending live API tokens on sealed tasks."""
    head_sha, git_dirty = _get_git_status()
    gate: Dict[str, Any] = {
        "git_head_sha": head_sha,
        "git_dirty": git_dirty,
        "corpus_verified": None,
        "ground_truth_verified": None,
        "live_sealed_gate_enforced": False,
    }

    is_live_sealed = config.provider.lower() != "mock" and config.split in ("sealed", "all")
    if not is_live_sealed:
        return gate

    gate["live_sealed_gate_enforced"] = True
    if git_dirty and not config.allow_dirty:
        raise RuntimeError(
            "Anti-contamination freeze-gate blocked live sealed run: git working tree is dirty. "
            "Commit/clean changes or pass --allow-dirty explicitly."
        )

    corpus_ok, corpus_errs = verify_corpus(config.repos_root)
    gate["corpus_verified"] = corpus_ok
    if not corpus_ok:
        raise RuntimeError(f"Freeze-gate failed corpus SHA-256 verification: {corpus_errs[:3]}")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gt_ok, gt_passed, gt_total = verify_ground_truth(tasks_dir=config.tasks_dir, split="all")
    gate["ground_truth_verified"] = gt_ok
    gate["ground_truth_passed"] = gt_passed
    gate["ground_truth_total"] = gt_total
    if not gt_ok:
        raise RuntimeError(f"Freeze-gate failed ground_truth verification ({gt_passed}/{gt_total}).")

    return gate


def _run_single_task_in_session(
    *,
    task: BenchmarkTask,
    arm: str,
    rep: int,
    messages: List[ChatMessage],
    tools: Sequence[ToolDefinition],
    toolbox: ArmSessionToolbox,
    llm_client: LLMClient,
    config: RunnerConfig,
    global_tokens_used: int,
) -> Tuple[Optional[Dict[str, Any]], int, bool]:
    """Executes one task turn inside an active session, updating ``messages`` in place.

    Returns ``(trace_record_or_None, tokens_spent_this_task, global_budget_exhausted)``.
    If global token budget is already exhausted before the first LLM call of this task,
    returns ``(None, 0, True)`` without corrupting ``messages`` or emitting a partial trace.
    """
    if config.max_total_tokens is not None and global_tokens_used >= config.max_total_tokens:
        return None, 0, True

    messages.append(ChatMessage(role="user", content=task.prompt))
    llm_client.set_task_context(
        arm=arm,
        task_id=task.task_id,
        rep=rep,
        session_id=task.session_id,
        turn_index=task.turn_index,
        repo_id=task.repo_id,
    )

    seed = config.base_seed + rep - 1
    task_t0 = time.perf_counter()
    mem_peak = _measure_memory_bytes()

    task_in_tokens = 0
    task_out_tokens = 0
    task_think_tokens = 0
    task_total_tokens = 0
    llm_calls_count = 0
    tool_turns_used = 0
    base_tool_calls = 0
    mcp_tool_calls = 0
    blocked_tool_calls = 0
    repair_attempts = 0
    thought_signatures_seen = 0
    sandbox_errors: List[str] = []
    tool_trace: List[Dict[str, Any]] = []
    stopped_reason = "completed"
    budget_exhausted = False
    final_envelope: Optional[ParsedAgentEnvelope] = None
    last_assistant_text = ""

    # Allow tool turns + 1 final answer turn + at most 1 symmetric format repair turn
    max_llm_steps = config.max_tool_turns + 2
    for _step in range(max_llm_steps):
        if config.max_total_tokens is not None and (global_tokens_used + task_total_tokens) >= config.max_total_tokens:
            stopped_reason = "global_token_budget_exceeded"
            budget_exhausted = True
            break
        if task_total_tokens >= config.max_tokens_per_task:
            stopped_reason = "task_token_budget_exceeded"
            break

        try:
            llm_resp = llm_client.complete(
                messages,
                tools,
                temperature=config.temperature,
                max_output_tokens=config.max_output_tokens,
                seed=seed,
            )
        except Exception as exc:
            stopped_reason = "llm_error"
            sandbox_errors.append(f"LLM_ERROR: {exc}")
            messages.append(ChatMessage(role="assistant", content="[LLM_ERROR]"))
            break

        llm_calls_count += 1
        task_in_tokens += llm_resp.usage.input_tokens
        task_out_tokens += llm_resp.usage.output_tokens
        task_think_tokens += llm_resp.usage.thinking_tokens
        task_total_tokens += llm_resp.usage.total_tokens
        thought_signatures_seen += _count_thought_signatures(llm_resp.provider_payload)
        mem_peak = max(mem_peak, _measure_memory_bytes())

        if llm_resp.text:
            last_assistant_text = llm_resp.text

        if llm_resp.tool_calls:
            if tool_turns_used >= config.max_tool_turns:
                # Do NOT append an unanswered tool_calls assistant message; doing so would
                # cause HTTP 400 on Turn 2+ of multi-turn sessions across Gemini/OpenAI/Anthropic.
                stopped_reason = "max_tool_turns_exceeded"
                break
            # Preserve raw provider_payload (including Gemini 2.5/3 thoughtSignature parts) verbatim in history
            messages.append(
                ChatMessage(
                    role="assistant",
                    content=llm_resp.text,
                    tool_calls=list(llm_resp.tool_calls),
                    provider_payload=(
                        copy.deepcopy(llm_resp.provider_payload) if llm_resp.provider_payload is not None else None
                    ),
                )
            )
            tool_turns_used += 1
            for tc in llm_resp.tool_calls:
                t_call0 = time.perf_counter()
                category, res_dict, res_json = toolbox.execute_tool(tc.name, tc.arguments)
                t_call_elapsed = round(time.perf_counter() - t_call0, 4)

                if category == "base":
                    base_tool_calls += 1
                elif category == "mcp":
                    mcp_tool_calls += 1
                else:
                    blocked_tool_calls += 1

                err_code = res_dict.get("error_code") if isinstance(res_dict, dict) else None
                is_err = (isinstance(res_dict, dict) and res_dict.get("status") in ("ERROR", "TIMEOUT")) or bool(err_code)
                if is_err and err_code:
                    sandbox_errors.append(f"{tc.name}:{err_code}")

                call_formal_seals = (
                    extract_formal_seals_from_mcp_result(res_dict)
                    if (category == "mcp" and not is_err)
                    else []
                )

                tool_trace.append(
                    {
                        "tool_turn": tool_turns_used,
                        "call_id": tc.call_id,
                        "name": tc.name,
                        "category": category,
                        "arguments": tc.arguments,
                        "latency_seconds": t_call_elapsed,
                        "is_error": is_err,
                        "error_code": err_code,
                        "formal_seals": call_formal_seals,
                        "output_chars": len(res_json),
                        "output_preview": res_json[:600],
                    }
                )
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=res_json,
                        tool_call_id=tc.call_id,
                        tool_name=tc.name,
                    )
                )
                mem_peak = max(mem_peak, _measure_memory_bytes())
            continue

        # No tool calls -> preserve raw provider_payload verbatim (fallback placeholder if completely empty)
        has_provider_parts = (
            isinstance(llm_resp.provider_payload, dict)
            and bool(llm_resp.provider_payload.get("parts") or llm_resp.provider_payload.get("content"))
        )
        assistant_content = llm_resp.text if (llm_resp.text or has_provider_parts) else "[EMPTY_RESPONSE]"
        messages.append(
            ChatMessage(
                role="assistant",
                content=assistant_content,
                tool_calls=[],
                provider_payload=(
                    copy.deepcopy(llm_resp.provider_payload) if llm_resp.provider_payload is not None else None
                ),
            )
        )

        # Attempt strict deterministic JSON envelope extraction
        parsed = parse_agent_final_response(llm_resp.text)
        if parsed.ok:
            final_envelope = parsed
            stopped_reason = "completed"
            break

        # Allow at most 1 symmetric format repair message (identical across A0/A1/A2)
        if (
            repair_attempts < 1
            and task_total_tokens < config.max_tokens_per_task
            and (config.max_total_tokens is None or (global_tokens_used + task_total_tokens) < config.max_total_tokens)
        ):
            repair_attempts += 1
            messages.append(ChatMessage(role="user", content=FORMAT_REPAIR_PROMPT))
            continue

        final_envelope = parsed
        stopped_reason = "invalid_final_json"
        break

    # Guarantee protocol-valid session tail before any subsequent Q8 turn in this session
    if messages and messages[-1].role == "assistant" and messages[-1].tool_calls:
        messages.pop()
    if messages and messages[-1].role != "assistant":
        messages.append(ChatMessage(role="assistant", content=f"[TASK_STOPPED: {stopped_reason}]"))

    # Mark global budget exhaustion if this task crossed the global cap on its final call
    if config.max_total_tokens is not None and (global_tokens_used + task_total_tokens) >= config.max_total_tokens:
        budget_exhausted = True

    latency_seconds = round(time.perf_counter() - task_t0, 4)
    total_tool_calls = base_tool_calls + mcp_tool_calls + blocked_tool_calls

    raw_answer = final_envelope.raw_answer if final_envelope is not None else last_assistant_text
    parsed_output = final_envelope.parsed_output if (final_envelope is not None and final_envelope.ok) else None
    confidence_claim = final_envelope.confidence_claim if (final_envelope is not None and final_envelope.ok) else None

    # Sealed ContenderResponse has no separate tokens_thinking field; put output+thinking in tokens_output
    # while persisting exact disjoint tokens_input / tokens_output / tokens_thinking / tokens_total in traces.jsonl.
    contender_resp = ContenderResponse(
        contender_id=arm,
        task_id=task.task_id,
        session_id=task.session_id,
        turn_index=task.turn_index,
        raw_answer=raw_answer,
        parsed_output=parsed_output,
        confidence_claim=confidence_claim,
        tokens_input=task_in_tokens,
        tokens_output=task_out_tokens + task_think_tokens,
        latency_seconds=latency_seconds,
        tool_calls_count=total_tool_calls,
        memory_peak_bytes=mem_peak,
        sandbox_errors=list(sandbox_errors),
    )

    score_res: ScoreResult = grade_field_response(task, contender_resp)
    is_infeasible_task = bool(
        task.ground_truth.get("status") in ("INFEASIBLE_CERTIFIED", "INFEASIBLE")
        or task.ground_truth.get("is_feasible") is False
    )

    observed_seal_set: set[str] = set()
    for tc_entry in tool_trace:
        for seal_tok in tc_entry.get("formal_seals") or []:
            if seal_tok in FORMAL_ORACLE_SEALS:
                observed_seal_set.add(seal_tok)
    oracle_seals_observed = [s for s in FORMAL_ORACLE_SEALS if s in observed_seal_set]
    primary_oracle_seal = next((s for s in _PRIMARY_SEAL_PRIORITY if s in observed_seal_set), None)
    has_deductive_oracle_seal = bool(observed_seal_set & DEDUCTIVE_ORACLE_SEALS)
    has_formal_oracle_seal = bool(observed_seal_set)

    trace_record: Dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "arm": arm,
        "contender_id": arm,
        "rep": rep,
        "seed": seed,
        "task_id": task.task_id,
        "repo_id": task.repo_id,
        "question_type": task.question_type,
        "split": task.split,
        "grading_rubric": task.grading_rubric,
        "is_infeasible_task": is_infeasible_task,
        "session_id": task.session_id,
        "turn_index": task.turn_index,
        "stopped_reason": stopped_reason,
        "parse_ok": bool(final_envelope is not None and final_envelope.ok),
        "parse_error": None if (final_envelope is not None and final_envelope.ok) else (
            final_envelope.error if final_envelope is not None else stopped_reason
        ),
        "repair_attempts": repair_attempts,
        "llm_calls_count": llm_calls_count,
        "tool_turns_used": tool_turns_used,
        "tool_calls_count": total_tool_calls,
        "base_tool_calls_count": base_tool_calls,
        "mcp_tool_calls_count": mcp_tool_calls,
        "blocked_tool_calls_count": blocked_tool_calls,
        "tokens_input": task_in_tokens,
        "tokens_output": task_out_tokens,
        "tokens_thinking": task_think_tokens,
        "tokens_total": task_total_tokens,
        "thought_signatures_seen": thought_signatures_seen,
        "latency_seconds": latency_seconds,
        "memory_peak_bytes": mem_peak,
        "sandbox_errors": sandbox_errors,
        "oracle_seals_observed": oracle_seals_observed,
        "primary_oracle_seal": primary_oracle_seal,
        "has_deductive_oracle_seal": has_deductive_oracle_seal,
        "has_formal_oracle_seal": has_formal_oracle_seal,
        "raw_answer": raw_answer,
        "parsed_output": parsed_output,
        "confidence_claim": confidence_claim,
        "score": float(score_res.score),
        "status": str(score_res.status),
        "violation": float(score_res.violation),
        "false_confidence": bool(score_res.false_confidence),
        "grader_details": score_res.details,
        "tool_trace": tool_trace,
    }
    return trace_record, task_total_tokens, budget_exhausted


def run_benchmark(
    config: RunnerConfig,
    *,
    llm_client: Optional[LLMClient] = None,
) -> Dict[str, Any]:
    """Executes Experiment E2 according to ``config`` and writes traces, manifest, and reports."""
    if config.reps < 1:
        raise ValueError(f"reps must be >= 1, got {config.reps}")
    if config.max_tool_turns < 0:
        raise ValueError(f"max_tool_turns must be >= 0, got {config.max_tool_turns}")
    if config.max_tokens_per_task <= 0:
        raise ValueError(f"max_tokens_per_task must be > 0, got {config.max_tokens_per_task}")
    if config.max_output_tokens <= 0:
        raise ValueError(f"max_output_tokens must be > 0, got {config.max_output_tokens}")
    if config.tool_timeout <= 0 or config.mcp_timeout <= 0:
        raise ValueError("tool_timeout and mcp_timeout must be > 0.")

    effective_max_total_tokens = config.max_total_tokens
    if config.dry_run and effective_max_total_tokens is None:
        effective_max_total_tokens = DRY_RUN_MAX_TOTAL_TOKENS
    if effective_max_total_tokens is not None and effective_max_total_tokens <= 0:
        raise ValueError(f"max_total_tokens must be > 0, got {effective_max_total_tokens}")

    effective_config = copy.copy(config)
    effective_config.max_total_tokens = effective_max_total_tokens
    resolved_mcp_tools = resolve_effective_mcp_tools(effective_config.mcp_tools)

    norm_arms = tuple(a.upper() for a in effective_config.arms)
    if not norm_arms:
        raise ValueError("At least one experimental arm (A0, A1, or A2) must be specified.")
    for arm in norm_arms:
        if arm not in ("A0", "A1", "A2"):
            raise ValueError(f"Unsupported arm {arm!r}. Expected A0, A1, or A2.")
        if arm == "A2" and effective_config.governed_overlays_dir is None:
            raise ValueError("Arm A2 requires governed_overlays_dir (--governed-overlays-dir).")

    gate_info = _enforce_live_sealed_freeze_gate(effective_config)

    effective_task_ids = effective_config.task_ids
    if effective_config.dry_run and effective_task_ids is None:
        effective_task_ids = DRY_RUN_TASK_IDS

    tasks = load_selected_tasks(effective_config.tasks_dir, split=effective_config.split, task_ids=effective_task_ids)
    if not tasks:
        raise ValueError(f"No tasks selected for split={effective_config.split!r}, task_ids={effective_task_ids!r}.")

    sessions = group_tasks_into_sessions(tasks)

    ts_slug = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    default_run_id = f"e2_{effective_config.provider.lower()}_{effective_config.split}_{ts_slug}"
    output_dir = (
        Path(effective_config.output_dir)
        if effective_config.output_dir is not None
        else (DEFAULT_RESULTS_ROOT / (effective_config.run_id or default_run_id))
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    traces_path = output_dir / "traces.jsonl"
    manifest_path = output_dir / "run_manifest.json"

    prior_manifest: Dict[str, Any] = {}
    if effective_config.resume and manifest_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded_manifest, dict):
                prior_manifest = loaded_manifest

    run_id = effective_config.run_id or str(prior_manifest.get("run_id") or default_run_id)

    scheduled_sessions: Dict[Tuple[str, int, str], List[str]] = {}
    for rep in range(1, effective_config.reps + 1):
        for arm in norm_arms:
            for sid, _repo_id, sess_tasks in sessions:
                scheduled_sessions[(arm, rep, sid)] = [t.task_id for t in sess_tasks]

    completed_sessions: set[Tuple[str, int, str]] = set()
    global_tokens_used = 0
    discarded_partial = 0
    if effective_config.resume and traces_path.is_file():
        completed_sessions, global_tokens_used, discarded_partial = _prepare_resume_state(
            traces_path, scheduled_sessions
        )
    elif not effective_config.resume and traces_path.is_file():
        traces_path.unlink()

    owns_client = llm_client is None
    client = llm_client or create_llm_client(
        effective_config.provider,
        model=effective_config.model,
        base_url=effective_config.base_url,
        thinking_budget=effective_config.thinking_budget,
    )

    discovered_mcp_by_arm: Dict[str, List[str]] = {}
    if isinstance(prior_manifest.get("discovered_mcp_tools_by_arm"), dict):
        for k, v in prior_manifest["discovered_mcp_tools_by_arm"].items():
            if isinstance(v, list):
                discovered_mcp_by_arm[str(k)] = [str(item) for item in v]

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "provider": client.provider,
        "model": client.model,
        "split": effective_config.split,
        "arms": list(norm_arms),
        "reps": effective_config.reps,
        "dry_run": effective_config.dry_run,
        "task_ids": [t.task_id for t in tasks],
        "session_count_per_arm_rep": len(sessions),
        "temperature": effective_config.temperature,
        "max_output_tokens": effective_config.max_output_tokens,
        "max_tool_turns": effective_config.max_tool_turns,
        "max_tokens_per_task": effective_config.max_tokens_per_task,
        "max_total_tokens": effective_config.max_total_tokens,
        "tool_timeout": effective_config.tool_timeout,
        "mcp_timeout": effective_config.mcp_timeout,
        "base_seed": effective_config.base_seed,
        "mcp_tools_filter": list(resolved_mcp_tools) if resolved_mcp_tools is not None else None,
        "governed_overlays_dir": (
            str(effective_config.governed_overlays_dir) if effective_config.governed_overlays_dir is not None else None
        ),
        "resume": effective_config.resume,
        "resumed_completed_sessions": len(completed_sessions),
        "resumed_discarded_partial_records": discarded_partial,
        "budget_exhausted": False,
        "total_tokens_consumed": global_tokens_used,
        "new_records_written": 0,
        "discovered_mcp_tools_by_arm": dict(discovered_mcp_by_arm),
        **gate_info,
        **{k: v for k, v in effective_config.extra_metadata.items() if "key" not in k.lower() and "token" not in k.lower()},
    }
    manifest_path.write_text(
        json.dumps(_sanitize_json_strict(manifest), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    budget_exhausted = False
    new_records_written = 0

    try:
        with traces_path.open("a", encoding="utf-8") as trace_fh:
            for rep in range(1, effective_config.reps + 1):
                if budget_exhausted:
                    break
                for arm in norm_arms:
                    if budget_exhausted:
                        break
                    for sid, repo_id, sess_tasks in sessions:
                        if budget_exhausted:
                            break
                        skey = (arm, rep, sid)
                        if skey in completed_sessions:
                            continue
                        if (
                            effective_config.max_total_tokens is not None
                            and global_tokens_used >= effective_config.max_total_tokens
                        ):
                            budget_exhausted = True
                            break

                        repo_spec = FROZEN_CORPUS_BY_ID[repo_id]
                        with ArmSessionToolbox(
                            arm,
                            repo_spec,
                            repos_root=effective_config.repos_root,
                            governed_overlays_dir=effective_config.governed_overlays_dir,
                            tool_timeout=effective_config.tool_timeout,
                            mcp_timeout=effective_config.mcp_timeout,
                            allowed_mcp_tools=resolved_mcp_tools,
                        ) as toolbox:
                            tools = toolbox.get_tool_definitions()
                            if arm in ("A1", "A2") and toolbox.mcp_bridge is not None:
                                discovered_mcp_by_arm[arm] = [t.name for t in toolbox.mcp_bridge.tools]
                            sys_prompt = build_system_prompt(arm, repo_spec, mcp_instructions=toolbox.mcp_instructions)
                            messages: List[ChatMessage] = [ChatMessage(role="system", content=sys_prompt)]

                            for task in sess_tasks:
                                rec, spent, hit_cap = _run_single_task_in_session(
                                    task=task,
                                    arm=arm,
                                    rep=rep,
                                    messages=messages,
                                    tools=tools,
                                    toolbox=toolbox,
                                    llm_client=client,
                                    config=effective_config,
                                    global_tokens_used=global_tokens_used,
                                )
                                global_tokens_used += spent
                                if rec is not None:
                                    trace_fh.write(
                                        json.dumps(_sanitize_json_strict(rec), ensure_ascii=False, allow_nan=False)
                                        + "\n"
                                    )
                                    trace_fh.flush()
                                    new_records_written += 1
                                if hit_cap:
                                    budget_exhausted = True
                                    break
    finally:
        if owns_client:
            client.close()

    manifest["budget_exhausted"] = budget_exhausted
    manifest["total_tokens_consumed"] = global_tokens_used
    manifest["new_records_written"] = new_records_written
    manifest["discovered_mcp_tools_by_arm"] = discovered_mcp_by_arm
    manifest["completed_at_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
    manifest_path.write_text(
        json.dumps(_sanitize_json_strict(manifest), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    summary: Optional[Dict[str, Any]] = None
    summary_json_path: Optional[Path] = None
    summary_md_path: Optional[Path] = None
    if effective_config.run_report and traces_path.is_file():
        summary, summary_json_path, summary_md_path = generate_e2_report(
            traces_path,
            manifest_path=manifest_path,
            e1_coverage_path=effective_config.e1_coverage_path,
            output_dir=output_dir,
        )

    return {
        "run_id": run_id,
        "output_dir": output_dir,
        "traces_path": traces_path,
        "manifest_path": manifest_path,
        "summary_json_path": summary_json_path,
        "summary_md_path": summary_md_path,
        "manifest": manifest,
        "summary": summary,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B benchmark/field_bench/agent_runner.py",
        description="Symmetric A0/A1/(A2) agent execution harness for Experiment E2 (docs/07 Phase F3).",
    )
    parser.add_argument(
        "--provider",
        choices=("mock", "gemini", "openai", "anthropic"),
        default="mock",
        help="LLM backend provider (default: mock).",
    )
    parser.add_argument("--model", type=str, default=None, help="Exact provider model identifier.")
    parser.add_argument("--base-url", type=str, default=None, help="Optional custom HTTP base URL for provider.")
    parser.add_argument(
        "--split",
        choices=("public", "sealed", "all"),
        default=None,
        help="Task split to evaluate (default: public).",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("A0", "A1", "A2"),
        default=["A0", "A1"],
        help="Experimental arms to execute (default: A0 A1).",
    )
    parser.add_argument(
        "--arm",
        dest="single_arm",
        choices=("A0", "A1", "A2"),
        default=None,
        help="Convenience alias to run a single arm (e.g. --arm A2).",
    )
    parser.add_argument("--reps", type=int, default=None, help="Independent repetitions per (arm, task) (default: 1).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Preset dry-run: 2 public tasks (STOCK_Q2_PUB + FLUIDS_Q4_PUB), 1 rep, "
            "and hard cap --max-total-tokens 250000 (unless overridden)."
        ),
    )
    parser.add_argument("--task-ids", nargs="+", default=None, help="Explicit subset of task_ids to execute.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for traces.jsonl, manifest & summary.")
    parser.add_argument("--run-id", type=str, default=None, help="Custom run identifier.")
    parser.add_argument("--resume", action="store_true", help="Resume cleanly by skipping completed sessions.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-output-tokens", type=int, default=4096, help="Max output tokens per LLM call.")
    parser.add_argument(
        "--max-tool-turns",
        type=int,
        default=DEFAULT_MAX_TOOL_TURNS,
        help=f"Max tool-calling turns per task (default: {DEFAULT_MAX_TOOL_TURNS}).",
    )
    parser.add_argument(
        "--max-tokens-per-task",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_TASK,
        help=f"Max total tokens (incl. thinking) per task (default: {DEFAULT_MAX_TOKENS_PER_TASK}).",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Global hard cap on total tokens (incl. thinking) across the run.",
    )
    parser.add_argument(
        "--tool-timeout",
        type=float,
        default=DEFAULT_TOOL_TIMEOUT,
        help=f"Timeout in seconds for run_python (default: {DEFAULT_TOOL_TIMEOUT}).",
    )
    parser.add_argument(
        "--mcp-timeout",
        type=float,
        default=DEFAULT_MCP_TIMEOUT,
        help=f"Timeout in seconds per MCP tool call (default: {DEFAULT_MCP_TIMEOUT}).",
    )
    parser.add_argument("--base-seed", type=int, default=2026, help="Base deterministic seed (default: 2026).")
    parser.add_argument("--thinking-budget", type=int, default=None, help="Optional Gemini thinkingBudget token cap.")
    parser.add_argument(
        "--mcp-tools",
        nargs="+",
        default=list(DEFAULT_E2_MCP_TOOLS),
        help=(
            "MCP tools exposed in A1/A2 (default: docs/07 §4.1 quartet "
            "'cge_trace cge_do cge_solve cge_prove'; pass '--mcp-tools all' for all 5 server tools)."
        ),
    )
    parser.add_argument(
        "--governed-overlays-dir",
        type=Path,
        default=None,
        help="Directory containing <repo_id>/actordb.yaml overlays required for optional --arm A2.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Bypass git cleanliness check in live sealed freeze-gate (not recommended for F4).",
    )
    parser.add_argument("--no-report", action="store_true", help="Skip generating summary.json/summary.md at end.")
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    arms = (args.single_arm,) if args.single_arm is not None else tuple(args.arms)
    split = args.split if args.split is not None else "public"
    reps = args.reps if args.reps is not None else 1
    max_total_tokens = args.max_total_tokens
    if args.dry_run and max_total_tokens is None:
        max_total_tokens = DRY_RUN_MAX_TOTAL_TOKENS

    config = RunnerConfig(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        split=split,
        arms=arms,
        reps=reps,
        dry_run=bool(args.dry_run),
        task_ids=tuple(args.task_ids) if args.task_ids else None,
        output_dir=args.output_dir,
        run_id=args.run_id,
        resume=bool(args.resume),
        temperature=float(args.temperature),
        max_output_tokens=int(args.max_output_tokens),
        max_tool_turns=int(args.max_tool_turns),
        max_tokens_per_task=int(args.max_tokens_per_task),
        max_total_tokens=max_total_tokens,
        tool_timeout=float(args.tool_timeout),
        mcp_timeout=float(args.mcp_timeout),
        base_seed=int(args.base_seed),
        thinking_budget=args.thinking_budget,
        mcp_tools=tuple(args.mcp_tools) if args.mcp_tools else None,
        governed_overlays_dir=args.governed_overlays_dir,
        allow_dirty=bool(args.allow_dirty),
        run_report=not bool(args.no_report),
    )

    result = run_benchmark(config)
    manifest = result["manifest"]
    print(
        f"[E2 RUNNER] run_id={result['run_id']} | provider={manifest['provider']} ({manifest['model']}) | "
        f"arms={manifest['arms']} | new_records={manifest['new_records_written']} | "
        f"total_tokens={manifest['total_tokens_consumed']:,} | budget_exhausted={manifest['budget_exhausted']}"
    )
    print(f"  Traces:   {result['traces_path']}")
    print(f"  Manifest: {result['manifest_path']}")
    if result["summary_md_path"]:
        print(f"  Summary:  {result['summary_md_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
