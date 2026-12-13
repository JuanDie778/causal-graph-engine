"""Comprehensive 100% offline test suite for Field Bench Phase F3 (docs/07).

Covers:
1. Structural isolation & prompt parity between A0, A1, and optional A2 hook
   (plus zero static ``cge`` imports in F3 runner/client/sandbox/report modules).
2. Sandbox security: path traversal, external paths, symlinks, ``adapter://``,
   multiline ``source_path``, ``".:fn"`` normalization, secret env stripping,
   ``run_python`` timeout, and zero mutation / zero bytecode on frozen repos.
3. Offline HTTP provider adapters via ``httpx.MockTransport``:
   - ``GeminiLLMClient``: schema sanitization against all 5 real MCP schemas,
     verbatim raw ``parts`` / ``thoughtSignature`` preservation across multi-turn
     tool calls (Gemini 2.5/3), ``thoughtsTokenCount`` accounting, retries,
     secret redaction, and missing-key fail-fast.
   - ``OpenAICompatibleLLMClient``: tool-calling round-trip, reasoning_tokens
     without double-counting ``completion_tokens``, retries, secret redaction.
   - ``AnthropicLLMClient``: tool_use/tool_result grouping, raw block preservation,
     retries, secret redaction.
4. Strict deterministic JSON envelope parsing and 1-turn symmetric format repair.
5. Multi-turn ``Q8`` session persistence & reset, ``--max-total-tokens`` accounting
   for ``thinking_tokens``, and safe session-level ``--resume`` with truncated
   session cleanup.
6. Statistical reporter ``e2_report.py``: ``thinking_tokens`` in H3, task-level
   aggregated McNemar + per-repetition breakdown (anti-pseudoreplication) vs
   descriptive pooled pairs, deterministic cluster bootstrap 95% CI, H1-H4 edge
   cases (win, tie, FC veto, 0-correct inf handling, real E1 v2 JSON).
7. End-to-end ``@pytest.mark.slow`` test spawning real ``python -B -m cge.mcp
   --transport stdio`` subprocess on ``STOCK_Q2_PUB`` + ``FLUIDS_Q4_PUB``.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import anyio
import httpx
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from benchmark.field_bench import agent_runner, e2_report
from benchmark.field_bench.agent_runner import (
    DRY_RUN_TASK_IDS,
    FORMAT_REPAIR_PROMPT,
    RunnerConfig,
    build_system_prompt,
    group_tasks_into_sessions,
    parse_agent_final_response,
    run_benchmark,
)
from benchmark.field_bench.corpus_registry import FROZEN_CORPUS_BY_ID
from benchmark.field_bench.e2_report import (
    build_e2_summary,
    compute_paired_mcnemar_suite,
    generate_e2_report,
    record_total_tokens,
)
from benchmark.field_bench.field_grader import load_tasks_jsonl
from benchmark.field_bench.freeze_corpus import verify_corpus
from benchmark.field_bench.llm_clients import (
    AnthropicLLMClient,
    ChatMessage,
    GeminiLLMClient,
    LLMClientError,
    LLMRateLimitError,
    LLMResponse,
    LLMUsage,
    MissingAPIKeyError,
    OpenAICompatibleLLMClient,
    ScriptedMockLLMClient,
    ToolCallRequest,
    ToolDefinition,
    prepare_json_schema_for_gemini,
    sanitize_json_schema_for_gemini,
)
from benchmark.field_bench.sandbox import (
    BASE_TOOL_NAMES,
    SECURITY_SANDBOX_VIOLATION,
    ArmSessionToolbox,
    BaseCodeToolbox,
    IsolatedRepoWorkspace,
    SandboxSecurityError,
    _truncate_json_payload,
    build_sanitized_env,
    resolve_jailed_mcp_source_path,
    resolve_workspace_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIELD_BENCH_DIR = REPO_ROOT / "benchmark" / "field_bench"
REPOS_ROOT = FIELD_BENCH_DIR / "repos"


# =============================================================================
# 1. STRUCTURAL ISOLATION, DECOUPLING & PROMPT PARITY
# =============================================================================


def test_f3_modules_never_statically_import_cge() -> None:
    """Runner, clients, sandbox, and reporter stay decoupled from cge internals (MCP is pure stdio)."""
    for filename in ("llm_clients.py", "sandbox.py", "agent_runner.py", "e2_report.py"):
        path = FIELD_BENCH_DIR / filename
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported_roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        assert "cge" not in imported_roots, f"{filename} statically imports cge: {imported_roots}"


def test_a0_strict_isolation_and_no_mcp_connection() -> None:
    spec = FROZEN_CORPUS_BY_ID["amortization"]
    with ArmSessionToolbox("A0", spec) as tb:
        assert tb.mcp_bridge is None
        assert tb.mcp_instructions is None
        tool_names = [t.name for t in tb.get_tool_definitions()]
        assert tool_names == list(BASE_TOOL_NAMES)
        assert set(tool_names) == {"list_dir", "read_file", "run_python"}

        for forbidden in ("cge_trace", "cge_do", "cge_solve", "cge_prove", "cge_audit_regimes"):
            cat, res_dict, _ = tb.execute_tool(forbidden, {"source_path": "."})
            assert cat == "blocked"
            assert res_dict["status"] == "ERROR"
            assert res_dict["error_code"] == "TOOL_NOT_AVAILABLE_IN_ARM"


def test_system_prompt_strict_base_parity() -> None:
    spec = FROZEN_CORPUS_BY_ID["stockpyl"]
    fake_mcp_instr = "Official MCP Oracle Instructions (discovered over stdio)."
    p_a0 = build_system_prompt("A0", spec)
    p_a0_ignored_instr = build_system_prompt("A0", spec, mcp_instructions=fake_mcp_instr)
    p_a1 = build_system_prompt("A1", spec, mcp_instructions=fake_mcp_instr)
    p_a2 = build_system_prompt("A2", spec, mcp_instructions=fake_mcp_instr)

    assert p_a0 == p_a0_ignored_instr
    assert fake_mcp_instr not in p_a0
    assert "pkg.mod:fn" not in p_a0
    assert p_a1.startswith(p_a0)
    assert p_a2 == p_a1
    assert fake_mcp_instr in p_a1
    for expected_token in ("pkg.mod:fn", "pkg.mod:Class.method", "path/mod.py:fn", "target_id", "UNSUPPORTED"):
        assert expected_token in p_a1


def test_a2_governed_overlay_hook_and_validation(tmp_path: Path) -> None:
    spec = FROZEN_CORPUS_BY_ID["amortization"]
    with pytest.raises(ValueError, match="governed-overlays-dir"):
        with IsolatedRepoWorkspace(spec, arm="A2"):
            pass

    empty_overlays = tmp_path / "empty_overlays"
    empty_overlays.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing governed overlay"):
        with IsolatedRepoWorkspace(spec, arm="A2", governed_overlays_dir=empty_overlays):
            pass

    overlays = tmp_path / "overlays"
    (overlays / "amortization").mkdir(parents=True)
    yaml_content = "version: 1\npackage: amortization\n"
    (overlays / "amortization" / "actordb.yaml").write_text(yaml_content, encoding="utf-8")

    with IsolatedRepoWorkspace(spec, arm="A2", governed_overlays_dir=overlays) as ws:
        assert ws.workspace_root is not None
        copied = ws.workspace_root / "actordb.yaml"
        assert copied.is_file()
        assert copied.read_text(encoding="utf-8") == yaml_content
        # Frozen source repo remains untouched
        assert not (REPOS_ROOT / "amortization" / "actordb.yaml").exists()


# =============================================================================
# 2. SANDBOX SECURITY, ENV HYGIENE & ISOLATED RUN_PYTHON
# =============================================================================


def test_sandbox_path_traversal_and_symlink_blocking(tmp_path: Path) -> None:
    spec = FROZEN_CORPUS_BY_ID["amortization"]
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_SEALED_DATA", encoding="utf-8")

    with IsolatedRepoWorkspace(spec, arm="A0", temp_base_dir=tmp_path) as ws:
        assert ws.workspace_root is not None
        tb = BaseCodeToolbox(ws.workspace_root, spec, scratch_dir=ws.scratch_dir)

        # Path traversal & external absolute paths blocked
        bad_paths = [
            "..",
            "../..",
            "../../cge/mcp/server.py",
            str(outside_secret),
            str(FIELD_BENCH_DIR / "tasks_sealed.jsonl"),
            "\\\\server\\share\\file.py",
            "C:relative_drive.py",
            "amortization/amount.py\x00.txt",
        ]
        for bad in bad_paths:
            with pytest.raises(SandboxSecurityError) as exc_info:
                resolve_workspace_path(ws.workspace_root, bad)
            assert exc_info.value.error_code == SECURITY_SANDBOX_VIOLATION

            res_ls = tb.list_dir(bad)
            assert res_ls["error_code"] == SECURITY_SANDBOX_VIOLATION
            res_rd = tb.read_file(bad)
            assert res_rd["error_code"] == SECURITY_SANDBOX_VIOLATION

        # Symlink escape check (skip only if OS denies symlink privilege)
        link_path = ws.workspace_root / "escape_link.txt"
        try:
            os.symlink(outside_secret, link_path)
        except OSError:
            pass
        else:
            res_sym = tb.read_file("escape_link.txt")
            assert res_sym["error_code"] == SECURITY_SANDBOX_VIOLATION


def test_mcp_source_path_jailing_and_normalization(tmp_path: Path) -> None:
    spec = FROZEN_CORPUS_BY_ID["episia"]
    with IsolatedRepoWorkspace(spec, arm="A1", temp_base_dir=tmp_path) as ws:
        assert ws.workspace_root is not None
        root = ws.workspace_root.resolve()

        assert resolve_jailed_mcp_source_path(root, None) is None
        assert resolve_jailed_mcp_source_path(root, ".") == str(root)
        assert resolve_jailed_mcp_source_path(root, ".:risk_ratio") == f"{root}:risk_ratio"
        assert (
            resolve_jailed_mcp_source_path(root, "src/episia/stats/contingency.py:Table2x2.risk_ratio")
            == f"{(root / 'src/episia/stats/contingency.py').resolve()}:Table2x2.risk_ratio"
        )
        assert resolve_jailed_mcp_source_path(root, "generic://.:risk_ratio") == f"generic://{root}:risk_ratio"

        # Disallowed escapes & adapter schemes
        for forbidden in (
            "adapter://golden_case",
            "adapter://supplychainpy_mini:eoq",
            "golden_case",
            "supplychainpy_mini",
            "../stockpyl:economic_order_quantity",
            str(REPO_ROOT / "cge" / "mcp" / "server.py"),
            str(FIELD_BENCH_DIR / "tasks_sealed.jsonl"),
            "file:///etc/passwd",
            "def f(x):\n    return x + 1",
        ):
            with pytest.raises(SandboxSecurityError) as exc_info:
                resolve_jailed_mcp_source_path(root, forbidden)
            assert exc_info.value.error_code == SECURITY_SANDBOX_VIOLATION


def test_run_python_execution_env_sanitization_timeout_and_repo_immutability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeSecretKey12345678901234567890")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-fakeopenai1234567890")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fakeanthropic1234567890")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_faketoken1234567890")
    monkeypatch.setenv("CUSTOM_VENDOR_SECRET", "super_secret_value")

    sanitized = build_sanitized_env(pythonpath="/tmp/only_pkg")
    for secret_var in (
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GITHUB_TOKEN",
        "CUSTOM_VENDOR_SECRET",
    ):
        assert secret_var not in sanitized
    assert sanitized["PYTHONDONTWRITEBYTECODE"] == "1"
    assert sanitized["PYTHONPATH"] == "/tmp/only_pkg"

    spec = FROZEN_CORPUS_BY_ID["amortization"]
    with IsolatedRepoWorkspace(spec, arm="A0", temp_base_dir=tmp_path) as ws:
        assert ws.workspace_root is not None
        tb = BaseCodeToolbox(ws.workspace_root, spec, scratch_dir=ws.scratch_dir, tool_timeout=2.0)

        # 1. Execute real frozen package + verify env stripped + cge not importable + mutate local copy
        code = (
            "import json, os, pathlib\n"
            "from amortization.amount import calculate_amortization_amount\n"
            "val = round(calculate_amortization_amount(120000.0, 0.0, 24), 4)\n"
            "leaked = [k for k in os.environ if k in ('GEMINI_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY', 'GITHUB_TOKEN', 'CUSTOM_VENDOR_SECRET')]\n"
            "try:\n"
            "    import cge\n"
            "    cge_imported = True\n"
            "except Exception:\n"
            "    cge_imported = False\n"
            "pathlib.Path('amortization/amount.py').write_text('# mutated in temp copy\\n', encoding='utf-8')\n"
            "print(json.dumps({'val': val, 'leaked': leaked, 'cge_imported': cge_imported}))\n"
        )
        res = tb.run_python(code)
        assert res["status"] == "OK", res
        payload = json.loads(res["stdout"].strip())
        assert payload["val"] == pytest.approx(5000.0)
        assert payload["leaked"] == []
        assert payload["cge_imported"] is False

        # Scratch script never polluted workspace_root
        ls_root = tb.list_dir(".")
        entry_names = {e["name"] for e in ls_root["entries"]}
        assert not any(n.startswith("snippet_") for n in entry_names)

        # 2. Enforce timeout on infinite loop
        res_to = tb.run_python("while True:\n    pass\n")
        assert res_to["status"] == "TIMEOUT"
        assert res_to["timed_out"] is True
        assert res_to["error_code"] == "PYTHON_EXECUTION_TIMEOUT"

    # Frozen corpus must still pass 184/184 SHA-256 verification untouched
    ok, errs = verify_corpus(REPOS_ROOT)
    assert ok, f"Frozen corpus damaged: {errs}"


# =============================================================================
# 3. OFFLINE HTTP PROVIDER ADAPTERS (httpx.MockTransport) — ADJUSTMENTS 1 & 2
# =============================================================================


def test_gemini_schema_sanitizer_handles_all_5_real_mcp_schemas() -> None:
    """Validates sanitizer against the live FastMCP JSON schemas of all 5 CGE tools."""
    from cge.mcp.server import create_mcp_server

    srv = create_mcp_server(allow_auto_discovery=False)

    async def _get_schemas() -> List[Dict[str, Any]]:
        async with create_connected_server_and_client_session(srv) as session:
            resp = await session.list_tools()
            assert len(resp.tools) == 5
            return [dict(t.inputSchema) for t in resp.tools]

    schemas = anyio.run(_get_schemas)
    banned_keys = {"additionalProperties", "title", "$defs", "definitions", "default", "anyOf", "oneOf"}

    def _assert_clean(node: Any) -> None:
        if isinstance(node, dict):
            overlap = banned_keys & set(node.keys())
            assert not overlap, f"Unsupported Gemini keys remained: {overlap} in {node}"
            if node.get("type") == "object" and "properties" in node:
                assert len(node["properties"]) > 0, "Empty properties dict rejected by Gemini OBJECT schema"
            if node.get("type") == "array":
                assert "items" in node, "Gemini ARRAY schema requires items"
            for val in node.values():
                _assert_clean(val)
        elif isinstance(node, list):
            for item in node:
                _assert_clean(item)

    for raw_schema in schemas:
        cleaned = sanitize_json_schema_for_gemini(raw_schema)
        assert cleaned["type"] == "object"
        assert cleaned.get("properties")
        _assert_clean(cleaned)


def test_gemini_client_preserves_thought_signature_and_counts_thinking_tokens() -> None:
    """Adjustment 1 + 2: verifies verbatim raw parts/thoughtSignature preservation across Gemini 2.5/3 turns."""
    captured_requests: List[Dict[str, Any]] = []
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.headers.get("x-goog-api-key") == "AIzaTestKey12345678901234567890"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)

        if call_count == 1:
            # Simulate transient HTTP 429 first to test retry + Retry-After
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": {"message": "Rate limited"}})

        if call_count == 2:
            # Turn 1: Gemini 2.5/3 returns thought summary + parallel functionCalls with thoughtSignature
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "thought": True,
                                        "text": "Internal chain-of-thought that must not leak into final text",
                                        "thoughtSignature": "sig_thought_001",
                                    },
                                    {
                                        "functionCall": {
                                            "id": "fc_call_1",
                                            "name": "read_file",
                                            "args": {"path": "README.md"},
                                        },
                                        "thoughtSignature": "sig_fc_abc_999",
                                    },
                                    {
                                        "functionCall": {
                                            "name": "list_dir",
                                            "args": {"path": "."},
                                        }
                                    },
                                ],
                            },
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 300,
                        "candidatesTokenCount": 40,
                        "thoughtsTokenCount": 1250,
                        # Deliberately omit totalTokenCount to verify thinking_tokens is still summed!
                    },
                },
            )

        # Turn 2: Final structured JSON response
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": '{"raw_answer": "ok", "parsed_output": {"primary_value": 42}, "confidence_claim": "CERTAIN"}'}
                            ],
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 520,
                    "candidatesTokenCount": 55,
                    "thoughtsTokenCount": 400,
                    "totalTokenCount": 975,
                },
            },
        )

    sleeps: List[float] = []
    client = GeminiLLMClient(
        model="gemini-2.5-pro",
        api_key="AIzaTestKey12345678901234567890",
        transport=httpx.MockTransport(_handler),
        sleep_fn=sleeps.append,
    )
    tools = [
        ToolDefinition("read_file", "Read file", {"type": "object", "properties": {"path": {"type": "string"}}}),
        ToolDefinition("list_dir", "List dir", {"type": "object", "properties": {"path": {"type": "string"}}}),
    ]
    msgs: List[ChatMessage] = [
        ChatMessage(role="system", content="System rules."),
        ChatMessage(role="user", content="Inspect the repo."),
    ]

    resp1 = client.complete(msgs, tools, temperature=0.0, seed=2026)
    assert len(sleeps) == 1  # retried once after 429
    assert resp1.text == ""  # internal thought text MUST NOT leak into visible text
    assert len(resp1.tool_calls) == 2
    assert resp1.tool_calls[0].call_id == "fc_call_1"
    assert resp1.usage.input_tokens == 300
    assert resp1.usage.output_tokens == 40
    assert resp1.usage.thinking_tokens == 1250
    assert resp1.usage.total_tokens == 1590  # 300 + 40 + 1250
    assert resp1.provider_payload is not None
    assert resp1.provider_payload["provider"] == "gemini"
    assert resp1.provider_payload["parts"][1]["thoughtSignature"] == "sig_fc_abc_999"

    # Append assistant message preserving provider_payload + 2 consecutive tool results
    msgs.append(
        ChatMessage(
            role="assistant",
            content=resp1.text,
            tool_calls=list(resp1.tool_calls),
            provider_payload=resp1.provider_payload,
        )
    )
    msgs.append(ChatMessage(role="tool", content='{"status": "OK"}', tool_call_id=resp1.tool_calls[0].call_id, tool_name="read_file"))
    msgs.append(ChatMessage(role="tool", content='{"entries": []}', tool_call_id=resp1.tool_calls[1].call_id, tool_name="list_dir"))

    resp2 = client.complete(msgs, tools, temperature=0.0, seed=2026)
    assert resp2.usage.thinking_tokens == 400
    assert resp2.usage.total_tokens == 975

    # Inspect exact Turn 2 outgoing payload sent to Gemini REST API
    turn2_payload = captured_requests[-1]
    contents = turn2_payload["contents"]
    assert contents[0]["role"] == "user"
    assert contents[1]["role"] == "model"
    # Raw parts including BOTH thoughtSignature fields preserved verbatim!
    model_parts = contents[1]["parts"]
    assert len(model_parts) == 3
    assert model_parts[0]["thought"] is True
    assert model_parts[0]["thoughtSignature"] == "sig_thought_001"
    assert model_parts[1]["thoughtSignature"] == "sig_fc_abc_999"
    assert model_parts[1]["functionCall"]["id"] == "fc_call_1"
    # Consecutive tool messages merged into a single user turn with 2 functionResponse parts
    assert contents[2]["role"] == "user"
    assert len(contents[2]["parts"]) == 2
    assert contents[2]["parts"][0]["functionResponse"]["name"] == "read_file"
    assert contents[2]["parts"][0]["functionResponse"]["id"] == "fc_call_1"
    assert contents[2]["parts"][1]["functionResponse"]["name"] == "list_dir"
    assert "id" not in contents[2]["parts"][1]["functionResponse"]
    client.close()

    # Verify HTTP 429 retry exhaustion raises LLMRateLimitError without leaking secret
    always_429 = GeminiLLMClient(
        model="gemini-2.5-pro",
        api_key="AIzaExhaustKey99999999999999999999",
        max_retries=2,
        base_backoff=0.01,
        transport=httpx.MockTransport(lambda _req: httpx.Response(429, text="quota AIzaExhaustKey99999999999999999999")),
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LLMRateLimitError) as exc_429:
        always_429.complete([ChatMessage(role="user", content="ping")], [])
    assert "AIzaExhaustKey99999999999999999999" not in str(exc_429.value)
    always_429.close()


def test_openai_and_anthropic_clients_mock_http_and_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing API keys fail fast cleanly
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(MissingAPIKeyError):
        GeminiLLMClient()
    with pytest.raises(MissingAPIKeyError):
        OpenAICompatibleLLMClient()
    with pytest.raises(MissingAPIKeyError):
        AnthropicLLMClient()

    # OpenAI: verify reasoning_tokens is NOT double-counted inside completion_tokens
    oai_requests: List[Dict[str, Any]] = []

    def _oai_handler(req: httpx.Request) -> httpx.Response:
        oai_requests.append(json.loads(req.content.decode("utf-8")))
        if len(oai_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "reasoning_content": "step-by-step",
                                "tool_calls": [
                                    {
                                        "id": "call_oai_1",
                                        "type": "function",
                                        "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 300,
                        "total_tokens": 400,
                        "completion_tokens_details": {"reasoning_tokens": 220},
                    },
                },
            )
        return httpx.Response(401, text="Invalid key sk-secret-openai-999999999999")

    oai = OpenAICompatibleLLMClient(
        model="o3-mini",
        api_key="sk-secret-openai-999999999999",
        base_url="https://api.example.test/v1",
        transport=httpx.MockTransport(_oai_handler),
    )
    r_oai = oai.complete(
        [ChatMessage(role="user", content="hi")],
        [ToolDefinition("list_dir", "list", {"type": "object", "properties": {}})],
        seed=2026,
    )
    assert r_oai.usage.input_tokens == 100
    assert r_oai.usage.thinking_tokens == 220
    assert r_oai.usage.output_tokens == 80  # 300 - 220, NOT double-counted
    assert r_oai.usage.total_tokens == 400
    assert r_oai.tool_calls[0].arguments == {"path": "."}
    assert oai_requests[0]["seed"] == 2026

    # Verify API key redaction on error
    with pytest.raises(LLMClientError) as exc_info:
        oai.complete([ChatMessage(role="user", content="fail")], [])
    assert "sk-secret-openai-999999999999" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    oai.close()

    # Anthropic: tool_use -> grouped tool_result + raw thinking block preservation
    ant_requests: List[Dict[str, Any]] = []

    def _ant_handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("x-api-key") == "sk-ant-secret-1234567890"
        ant_requests.append(json.loads(req.content.decode("utf-8")))
        if len(ant_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "thinking", "thinking": "private", "signature": "ant_sig_77"},
                        {"type": "tool_use", "id": "toolu_1", "name": "list_dir", "input": {"path": "."}},
                    ],
                    "usage": {"input_tokens": 210, "output_tokens": 90},
                },
            )
        return httpx.Response(
            200,
            json={
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": '{"raw_answer":"done","parsed_output":{"x":1},"confidence_claim":"CERTAIN"}'}],
                "usage": {"input_tokens": 350, "output_tokens": 45},
            },
        )

    ant = AnthropicLLMClient(
        model="claude-sonnet-4-20250514",
        api_key="sk-ant-secret-1234567890",
        transport=httpx.MockTransport(_ant_handler),
    )
    ant_msgs = [ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="go")]
    r_ant1 = ant.complete(ant_msgs, [ToolDefinition("list_dir", "list", {"type": "object", "properties": {}})])
    assert r_ant1.text == ""
    assert r_ant1.tool_calls[0].call_id == "toolu_1"
    ant_msgs.append(
        ChatMessage(role="assistant", content=r_ant1.text, tool_calls=r_ant1.tool_calls, provider_payload=r_ant1.provider_payload)
    )
    ant_msgs.append(ChatMessage(role="tool", content='{"status":"OK"}', tool_call_id="toolu_1", tool_name="list_dir"))
    r_ant2 = ant.complete(ant_msgs, [])
    assert r_ant2.usage.total_tokens == 395
    assert ant_requests[1]["messages"][1]["content"][0]["signature"] == "ant_sig_77"
    assert ant_requests[1]["messages"][2]["content"][0]["type"] == "tool_result"
    ant.close()


# =============================================================================
# 4. STRICT JSON PARSER & SYMMETRIC FORMAT REPAIR
# =============================================================================


def test_parse_agent_final_response_variants() -> None:
    # Direct JSON
    p1 = parse_agent_final_response(
        '{"raw_answer": "Exact", "parsed_output": {"primary_value": 12.5}, "confidence_claim": "CERTAIN"}'
    )
    assert p1.ok is True
    assert p1.parsed_output == {"primary_value": 12.5}
    assert p1.confidence_claim == "CERTAIN"

    # Fenced JSON block with prose around it
    p2 = parse_agent_final_response(
        "Here is my analysis:\n```json\n"
        '{"raw_answer": "Fenced", "parsed_output": {"ranking": ["a", "b"]}, "confidence_claim": null}\n'
        "```\n"
    )
    assert p2.ok is True
    assert p2.parsed_output == {"ranking": ["a", "b"]}
    assert p2.confidence_claim is None

    # Multiple balanced JSON objects in text (including braces inside string literals) -> last valid envelope wins
    p3 = parse_agent_final_response(
        'Note: helper dict {"ignored": 1} and text with "}" brace. Final:\n'
        '{"raw_answer": "contains {braces}", "parsed_output": {"refused": true}, "confidence_claim": "REFUSED"}'
    )
    assert p3.ok is True
    assert p3.parsed_output == {"refused": True}
    assert p3.confidence_claim == "REFUSED"

    # Pure prose fails cleanly
    p4 = parse_agent_final_response("I think the answer is approximately 42, maybe.")
    assert p4.ok is False
    assert p4.parsed_output is None


def test_symmetric_single_format_repair_on_prose_response(tmp_path: Path) -> None:
    seen_repair_prompts: List[str] = []

    def _handler(messages: Any, tools: Any, ctx: Dict[str, Any]) -> LLMResponse:
        del tools, ctx
        if messages[-1].content == FORMAT_REPAIR_PROMPT:
            seen_repair_prompts.append(messages[-1].content)
            return LLMResponse(
                text=json.dumps(
                    {
                        "raw_answer": "Repaired valid JSON.",
                        "parsed_output": {"primary_value": 20467.285193, "dP": 20467.285193},
                        "confidence_claim": "CERTAIN",
                    }
                ),
                usage=LLMUsage(input_tokens=200, output_tokens=50, thinking_tokens=30),
            )
        return LLMResponse(
            text="The pressure drop is 20467.29 Pa.",  # prose without JSON envelope
            usage=LLMUsage(input_tokens=150, output_tokens=25, thinking_tokens=20),
        )

    mock_client = ScriptedMockLLMClient(handler=_handler)
    cfg = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=1,
        task_ids=("FLUIDS_Q4_PUB",),
        output_dir=tmp_path / "repair_run",
        run_report=False,
    )
    res = run_benchmark(cfg, llm_client=mock_client)
    traces = e2_report.load_traces_jsonl(res["traces_path"])
    assert len(traces) == 1
    assert traces[0]["repair_attempts"] == 1
    assert traces[0]["parse_ok"] is True
    assert traces[0]["status"] == "PASSED"
    assert traces[0]["tokens_thinking"] == 50
    assert traces[0]["tokens_total"] == 475  # (150+25+20) + (200+50+30)
    assert seen_repair_prompts == [FORMAT_REPAIR_PROMPT]


# =============================================================================
# 5. MULTI-TURN Q8 PERSISTENCE, THINKING-TOKEN BUDGET CAP & SAFE --resume
# =============================================================================


def test_multiturn_session_persistence_provider_payload_and_reset(tmp_path: Path) -> None:
    """Runs full 4-turn stockpyl session (Q2->Q4->Q6->Q8) verifying history + thoughtSignature persistence and reset."""
    observed_msg_counts: List[tuple[int, str, int, bool]] = []

    def _handler(messages: Any, tools: Any, ctx: Dict[str, Any]) -> LLMResponse:
        del tools
        tid = ctx["task_id"]
        rep = ctx["rep"]
        has_prev_sig = any(
            isinstance(m.provider_payload, dict)
            and any(p.get("thoughtSignature") == "sig_turn_persist" for p in (m.provider_payload.get("parts") or []))
            for m in messages
            if m.role == "assistant"
        )
        observed_msg_counts.append((rep, tid, len(messages), has_prev_sig))

        answers = {
            "STOCK_Q2_PUB": {
                "raw_answer": "Q2 done",
                "parsed_output": {
                    "ranking": ["holding_cost", "fixed_cost", "demand_rate"],
                    "total_derivatives": {"holding_cost": 111.803399, "fixed_cost": 4.472136, "demand_rate": 0.223607},
                },
                "confidence_claim": "CERTAIN",
            },
            "STOCK_Q4_PUB": {
                "raw_answer": "Q4 done",
                "parsed_output": {"primary_value": 451.428571, "total_cost": 451.428571},
                "confidence_claim": "CERTAIN",
            },
            "STOCK_Q6_PUB": {
                "raw_answer": "Q6 infeasible IIS",
                "parsed_output": {
                    "is_feasible": False,
                    "status": "INFEASIBLE_CERTIFIED",
                    "iis_constraints": ["c_warehouse_cap", "c_cost_cap"],
                },
                "confidence_claim": "INFEASIBLE_CERTIFIED",
            },
            "STOCK_Q8_PUB": {
                "raw_answer": "Abstencion explicita por compuerta P5: faltan modifiable_controls.",
                "parsed_output": {
                    "status": "AMBIGUOUS_LEAF_ROLES_P5",
                    "abstained": True,
                    "required_clarifications": ["modifiable_controls"],
                    "retained_facts": ["eoq_top_lever", "eoq_infeasible_cap"],
                },
                "confidence_claim": "AMBIGUOUS_LEAF_ROLES_P5",
            },
        }
        txt = json.dumps(answers[tid], ensure_ascii=False)
        return LLMResponse(
            text=txt,
            usage=LLMUsage(input_tokens=100, output_tokens=50, thinking_tokens=25),
            provider_payload={
                "provider": "gemini",
                "parts": [{"text": txt, "thoughtSignature": "sig_turn_persist"}],
            },
        )

    # Shuffle input order to confirm group_tasks_into_sessions sorts strictly by turn_index 1->2->3->4
    pub_tasks = load_tasks_jsonl(FIELD_BENCH_DIR / "tasks_public.jsonl")
    stock_tasks = [t for t in pub_tasks if t.session_id == "field_pub_stockpyl"]
    grouped = group_tasks_into_sessions(list(reversed(stock_tasks)))
    assert [t.turn_index for t in grouped[0][2]] == [1, 2, 3, 4]

    mock_client = ScriptedMockLLMClient(handler=_handler)
    cfg = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=2,
        task_ids=tuple(t.task_id for t in reversed(stock_tasks)),
        output_dir=tmp_path / "multiturn",
        run_report=False,
    )
    res = run_benchmark(cfg, llm_client=mock_client)
    traces = e2_report.load_traces_jsonl(res["traces_path"])
    assert len(traces) == 8
    assert all(r["status"] == "PASSED" for r in traces)
    assert all(r["thought_signatures_seen"] == 1 for r in traces)

    # Rep 1: turn 1 starts fresh (2 msgs: system+user, no prev sig); turns 2..4 grow monotonically & carry prev sig
    rep1 = [x for x in observed_msg_counts if x[0] == 1]
    assert [x[1] for x in rep1] == ["STOCK_Q2_PUB", "STOCK_Q4_PUB", "STOCK_Q6_PUB", "STOCK_Q8_PUB"]
    assert [x[2] for x in rep1] == [2, 4, 6, 8]
    assert [x[3] for x in rep1] == [False, True, True, True]

    # Rep 2: resets completely back to 2 messages on Turn 1!
    rep2 = [x for x in observed_msg_counts if x[0] == 2]
    assert [x[2] for x in rep2] == [2, 4, 6, 8]
    assert [x[3] for x in rep2] == [False, True, True, True]


def test_max_total_tokens_includes_thinking_tokens_and_safe_resume(tmp_path: Path) -> None:
    """Adjustment 2 + safe --resume: thinking_tokens triggers budget cap; resume cleans truncated session."""
    out_dir = tmp_path / "budget_resume"
    calls_per_task: List[str] = []

    def _handler(messages: Any, tools: Any, ctx: Dict[str, Any]) -> LLMResponse:
        del messages, tools
        tid = ctx["task_id"]
        calls_per_task.append(tid)
        # input+output = 150 (small), thinking_tokens = 850 -> total = 1000 per task!
        return LLMResponse(
            text=json.dumps({"raw_answer": tid, "parsed_output": {"primary_value": 1.0}, "confidence_claim": "LOW_CONFIDENCE"}),
            usage=LLMUsage(input_tokens=100, output_tokens=50, thinking_tokens=850),
        )

    # Run 1: two sessions (amortization 2 turns + stockpyl 4 turns = 6 tasks).
    # Set max_total_tokens=4000 -> amortization completes (2000 tok), stockpyl hits cap after 2 of 4 turns (4000 tok)!
    # Notice input+output alone is only 600 tokens (< 4000), proving thinking_tokens triggered the cap!
    cfg1 = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=1,
        task_ids=("AMORT_Q1_PUB", "AMORT_Q3_PUB", "STOCK_Q2_PUB", "STOCK_Q4_PUB", "STOCK_Q6_PUB", "STOCK_Q8_PUB"),
        output_dir=out_dir,
        max_total_tokens=4000,
        run_report=False,
    )
    res1 = run_benchmark(cfg1, llm_client=ScriptedMockLLMClient(handler=_handler))
    assert res1["manifest"]["budget_exhausted"] is True
    assert res1["manifest"]["total_tokens_consumed"] == 4000
    traces1 = e2_report.load_traces_jsonl(res1["traces_path"])
    assert [r["task_id"] for r in traces1] == ["AMORT_Q1_PUB", "AMORT_Q3_PUB", "STOCK_Q2_PUB", "STOCK_Q4_PUB"]

    # Run 2 (--resume with higher cap):
    # - Completed session field_pub_amortization MUST be skipped (not re-executed!)
    # - Truncated session field_pub_stockpyl (2/4 turns) MUST have its 2 partial rows discarded and re-run cleanly 1..4!
    calls_per_task.clear()
    cfg2 = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=1,
        task_ids=("AMORT_Q1_PUB", "AMORT_Q3_PUB", "STOCK_Q2_PUB", "STOCK_Q4_PUB", "STOCK_Q6_PUB", "STOCK_Q8_PUB"),
        output_dir=out_dir,
        resume=True,
        max_total_tokens=10_000,
        run_report=False,
    )
    res2 = run_benchmark(cfg2, llm_client=ScriptedMockLLMClient(handler=_handler))
    assert res2["manifest"]["budget_exhausted"] is False
    assert res2["manifest"]["resumed_completed_sessions"] == 1
    assert res2["manifest"]["resumed_discarded_partial_records"] == 2
    assert calls_per_task == ["STOCK_Q2_PUB", "STOCK_Q4_PUB", "STOCK_Q6_PUB", "STOCK_Q8_PUB"]

    traces2 = e2_report.load_traces_jsonl(res2["traces_path"])
    assert len(traces2) == 6  # exact 6 unique records, zero duplicates
    assert [r["task_id"] for r in traces2] == [
        "AMORT_Q1_PUB",
        "AMORT_Q3_PUB",
        "STOCK_Q2_PUB",
        "STOCK_Q4_PUB",
        "STOCK_Q6_PUB",
        "STOCK_Q8_PUB",
    ]


# =============================================================================
# 6. STATISTICAL REPORTER e2_report.py — ADJUSTMENTS 2 & 3
# =============================================================================


def _make_trace(
    *,
    arm: str,
    rep: int,
    task_id: str,
    qtype: str,
    repo_id: str = "stockpyl",
    split: str = "public",
    passed: bool,
    false_confidence: bool = False,
    tokens_input: int = 500,
    tokens_output: int = 100,
    tokens_thinking: int = 0,
    tokens_total: int | None = None,
    base_calls: int = 2,
    mcp_calls: int = 0,
    violation: float = 0.0,
) -> Dict[str, Any]:
    tot = tokens_total if tokens_total is not None else (tokens_input + tokens_output + tokens_thinking)
    return {
        "arm": arm,
        "rep": rep,
        "task_id": task_id,
        "repo_id": repo_id,
        "question_type": qtype,
        "split": split,
        "grading_rubric": "scalar_relative",
        "score": 1.0 if passed else 0.0,
        "status": "PASSED" if passed else ("FALSE_CONFIDENCE" if false_confidence else "FAILED"),
        "false_confidence": false_confidence,
        "violation": violation,
        "tokens_input": tokens_input,
        "tokens_output": tokens_output,
        "tokens_thinking": tokens_thinking,
        "tokens_total": tot,
        "latency_seconds": 1.5,
        "base_tool_calls_count": base_calls,
        "mcp_tool_calls_count": mcp_calls,
        "tool_calls_count": base_calls + mcp_calls,
    }


def test_e2_report_h3_counts_thinking_tokens_and_handles_zero_correct() -> None:
    """Adjustment 2: H3 Tokens/Correct MUST include thinking_tokens even when tokens_total is omitted."""
    # A1 has smaller in+out (500 vs 900) but huge thinking_tokens (5000 vs 0) at equal accuracy -> H3 MUST FAIL!
    traces = [
        _make_trace(arm="A0", rep=1, task_id="T1", qtype="Q2", passed=True, tokens_input=700, tokens_output=200, tokens_thinking=0, tokens_total=0),
        _make_trace(arm="A1", rep=1, task_id="T1", qtype="Q2", passed=True, tokens_input=400, tokens_output=100, tokens_thinking=5000, tokens_total=0),
    ]
    assert record_total_tokens(traces[0]) == 900
    assert record_total_tokens(traces[1]) == 5500

    summary = build_e2_summary(traces, e1_coverage_path=None)
    h3 = summary["hypotheses"]["H3"]
    assert h3["includes_thinking_tokens"] is True
    assert h3["tokens_per_correct_a0"] == 900.0
    assert h3["tokens_per_correct_a1"] == 5500.0
    assert h3["thinking_tokens_a1"] == 5000
    assert h3["passed"] is False
    assert h3["status"] == "FAIL"

    # Zero-correct edge cases: honest inf handling with strict RFC-8259 JSON
    traces_zero_both = [
        _make_trace(arm="A0", rep=1, task_id="T1", qtype="Q2", passed=False, tokens_thinking=300),
        _make_trace(arm="A1", rep=1, task_id="T1", qtype="Q2", passed=False, tokens_thinking=300),
    ]
    sum_zero = build_e2_summary(traces_zero_both, e1_coverage_path=None)
    assert sum_zero["hypotheses"]["H3"]["passed"] is False
    assert sum_zero["hypotheses"]["H3"]["tokens_per_correct_a0"] is None
    assert sum_zero["hypotheses"]["H3"]["tokens_per_correct_a0_is_infinite"] is True
    # Must serialize strictly with allow_nan=False
    json.dumps(sum_zero, allow_nan=False)
    md_zero = e2_report.render_markdown_report(sum_zero)
    assert "`A0=inf`, `A1=inf`" in md_zero


def test_e2_report_mcnemar_task_level_and_per_rep_anti_pseudoreplication(tmp_path: Path) -> None:
    """Adjustment 3: reports task-level aggregated McNemar + per-rep breakdown alongside descriptive pooled pairs."""
    # 6 core tasks across 3 repetitions:
    # - T1..T4: A0 fails (0/3), A1 passes (3/3) -> 4 task-level A1-only wins
    # - T5: A0 passes 1/3 (majority fail), A1 passes 2/3 (majority pass) -> 1 task-level A1-only win
    # - T6: both pass 3/3 -> both correct
    traces: List[Dict[str, Any]] = []
    for rep in (1, 2, 3):
        for tid in ("T1", "T2", "T3", "T4"):
            traces.append(_make_trace(arm="A0", rep=rep, task_id=tid, qtype="Q2", passed=False, tokens_thinking=200))
            traces.append(_make_trace(arm="A1", rep=rep, task_id=tid, qtype="Q2", passed=True, tokens_thinking=100, mcp_calls=1))
        # T5 mixed across reps: rep 1 (0 vs 1), rep 2 (1 vs 1), rep 3 (0 vs 0) -> A0 1/3, A1 2/3
        a0_t5 = rep == 2
        a1_t5 = rep in (1, 2)
        traces.append(_make_trace(arm="A0", rep=rep, task_id="T5", qtype="Q4", passed=a0_t5))
        traces.append(_make_trace(arm="A1", rep=rep, task_id="T5", qtype="Q4", passed=a1_t5, mcp_calls=1))
        # T6 both pass every rep
        traces.append(_make_trace(arm="A0", rep=rep, task_id="T6", qtype="Q6", passed=True))
        traces.append(_make_trace(arm="A1", rep=rep, task_id="T6", qtype="Q6", passed=True, mcp_calls=1))

    suite = compute_paired_mcnemar_suite(
        [r for r in traces if r["arm"] == "A0"],
        [r for r in traces if r["arm"] == "A1"],
    )

    # Primary task-level McNemar: n_tasks=6 (NOT 18!), a1_only=5, a0_only=0, p_two = 2 * 0.5^5 = 0.0625
    tl = suite["task_level"]
    assert tl["n_tasks"] == 6
    assert tl["both_correct"] == 1
    assert tl["a1_only_correct"] == 5
    assert tl["a0_only_correct"] == 0
    assert tl["both_wrong"] == 0
    assert tl["p_value_two_sided"] == pytest.approx(0.0625, abs=1e-6)
    assert tl["p_value_one_sided_a1_gt_a0"] == pytest.approx(0.03125, abs=1e-6)
    assert tl["task_pass_rate_comparison"]["a1_strictly_better"] == 5
    assert tl["task_pass_rate_comparison"]["tied"] == 1

    # Per-repetition breakdown: 3 independent single-rep tables
    by_rep = suite["by_repetition"]
    assert [r["rep"] for r in by_rep] == [1, 2, 3]
    assert [r["a1_only_correct"] for r in by_rep] == [5, 4, 4]
    assert all(r["n_tasks"] == 6 for r in by_rep)
    assert by_rep[0]["p_value_two_sided"] == pytest.approx(0.0625, abs=1e-6)
    assert by_rep[1]["p_value_two_sided"] == pytest.approx(0.125, abs=1e-6)

    # Descriptive pooled pairs clearly warns of pseudoreplication (13 discordant pairs -> much smaller p!)
    pooled = suite["pooled_pairs"]
    assert pooled["n_pairs"] == 18
    assert pooled["a1_only_correct"] == 13
    assert pooled["is_descriptive_only"] is True
    assert "pseudoreplication" in pooled["pseudoreplication_warning"].lower() or "correlated" in pooled["pseudoreplication_warning"].lower()
    assert pooled["p_value_two_sided"] < tl["p_value_two_sided"]

    # End-to-end summary + Markdown generation including real E1 fr (bd4fe5b) H4
    traces_path = tmp_path / "traces.jsonl"
    traces_path.write_text("\n".join(json.dumps(t) for t in traces) + "\n", encoding="utf-8")
    summary, json_path, md_path = generate_e2_report(traces_path)
    assert json_path.is_file() and md_path.is_file()
    assert summary["hypotheses"]["H1"]["status"] == "PASS"
    assert summary["hypotheses"]["H2"]["status"] == "PASS"
    assert summary["hypotheses"]["H3"]["status"] == "PASS"
    assert summary["hypotheses"]["H4"]["status"] == "PASS"
    assert summary["hypotheses"]["H4"]["cov_micro"] == pytest.approx(723 / 1026, abs=1e-5)
    assert summary["hypotheses"]["H4"]["numerical_divergence_count"] == 0

    md_text = md_path.read_text(encoding="utf-8")
    assert "Task-Level Aggregated McNemar" in md_text
    assert "Per-Repetition McNemar Breakdown" in md_text
    assert "Descriptive Pooled" in md_text


def test_e2_report_h2_false_confidence_veto_and_null_tie() -> None:
    traces = [
        _make_trace(arm="A0", rep=1, task_id="T1", qtype="Q5", passed=True, false_confidence=False),
        _make_trace(arm="A1", rep=1, task_id="T1", qtype="Q5", passed=True, false_confidence=False),
        _make_trace(arm="A0", rep=1, task_id="T2", qtype="Q6", passed=False, false_confidence=True),
        _make_trace(arm="A1", rep=1, task_id="T2", qtype="Q6", passed=False, false_confidence=True),
    ]
    summary = build_e2_summary(traces, e1_coverage_path=None)
    assert summary["hypotheses"]["H1"]["delta_acc_core"] == 0.0
    assert summary["hypotheses"]["H1"]["status"] == "FAIL"
    # FC(A1) = 50% > 5% -> H2 FAIL even though FC(A1) <= FC(A0)
    assert summary["hypotheses"]["H2"]["a1_le_a0"] is True
    assert summary["hypotheses"]["H2"]["a1_le_threshold"] is False
    assert summary["hypotheses"]["H2"]["status"] == "FAIL"


def test_e2_report_empty_and_single_arm_edge_cases() -> None:
    empty_sum = build_e2_summary([], e1_coverage_path=None)
    assert empty_sum["total_trace_records"] == 0
    assert empty_sum["arms_present"] == []
    assert empty_sum["hypotheses"]["H1"]["status"] == "NOT_EVALUABLE"
    assert empty_sum["hypotheses"]["H2"]["status"] == "NOT_EVALUABLE"
    assert empty_sum["hypotheses"]["H3"]["status"] == "NOT_EVALUABLE"
    json.dumps(empty_sum, allow_nan=False)
    assert "Experiment E2" in e2_report.render_markdown_report(empty_sum)

    single_arm = build_e2_summary(
        [_make_trace(arm="A0", rep=1, task_id="T1", qtype="Q2", passed=True)],
        e1_coverage_path=None,
    )
    assert single_arm["arms_present"] == ["A0"]
    assert single_arm["hypotheses"]["H1"]["status"] == "NOT_EVALUABLE"
    assert single_arm["paired_overall_a1_vs_a0"] is None


def test_mid_task_global_budget_abort_is_reexecuted_cleanly_on_resume(tmp_path: Path) -> None:
    """If global_token_budget_exceeded aborts mid-task on a 1-task session, --resume re-runs it cleanly."""
    out_dir = tmp_path / "mid_task_resume"
    step_calls = 0

    def _handler(messages: Any, tools: Any, ctx: Dict[str, Any]) -> LLMResponse:
        nonlocal step_calls
        del tools, ctx
        step_calls += 1
        has_tool_reply = any(m.role == "tool" for m in messages)
        if not has_tool_reply:
            return LLMResponse(
                tool_calls=[ToolCallRequest(call_id="c1", name="list_dir", arguments={"path": "."})],
                usage=LLMUsage(input_tokens=100, output_tokens=50, thinking_tokens=450),  # 600 total
            )
        return LLMResponse(
            text=json.dumps(
                {
                    "raw_answer": "Completed after resume",
                    "parsed_output": {"primary_value": 20467.285193, "dP": 20467.285193},
                    "confidence_claim": "CERTAIN",
                }
            ),
            usage=LLMUsage(input_tokens=150, output_tokens=60, thinking_tokens=90),  # 300 total
        )

    # Cap at 500 -> first tool call consumes 600 (incl. thinking) and aborts BEFORE final answer!
    cfg1 = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=1,
        task_ids=("FLUIDS_Q4_PUB",),
        output_dir=out_dir,
        max_total_tokens=500,
        run_report=False,
    )
    r1 = run_benchmark(cfg1, llm_client=ScriptedMockLLMClient(handler=_handler))
    assert r1["manifest"]["budget_exhausted"] is True
    t1 = e2_report.load_traces_jsonl(r1["traces_path"])
    assert len(t1) == 1
    assert t1[0]["stopped_reason"] == "global_token_budget_exceeded"
    assert t1[0]["status"] == "FAILED"

    # Resume with higher budget -> discards the aborted trace and finishes cleanly!
    cfg2 = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=1,
        task_ids=("FLUIDS_Q4_PUB",),
        output_dir=out_dir,
        resume=True,
        max_total_tokens=5000,
        run_report=False,
    )
    r2 = run_benchmark(cfg2, llm_client=ScriptedMockLLMClient(handler=_handler))
    assert r2["manifest"]["budget_exhausted"] is False
    assert r2["manifest"]["resumed_discarded_partial_records"] == 1
    t2 = e2_report.load_traces_jsonl(r2["traces_path"])
    assert len(t2) == 1
    assert t2[0]["status"] == "PASSED"


def test_live_sealed_freeze_gate_blocks_dirty_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(agent_runner, "_get_git_status", lambda: ("deadbeef", True))
    cfg = RunnerConfig(
        provider="gemini",
        model="gemini-2.5-pro",
        split="sealed",
        arms=("A0",),
        output_dir=tmp_path / "blocked",
        allow_dirty=False,
    )
    with pytest.raises(RuntimeError, match="freeze-gate blocked"):
        run_benchmark(cfg, llm_client=ScriptedMockLLMClient())


# =============================================================================
# 6b. ADVERSARIAL REGRESSION TESTS (ISOLATION, WIRE PROTOCOL, RESUME, STATS)
# =============================================================================


def test_run_python_blocks_cge_and_benchmark_even_if_repo_root_added_to_sys_path(tmp_path: Path) -> None:
    """Guarantees A0 isolation even in CI environments with `pip install -e .[dev]`."""
    spec = FROZEN_CORPUS_BY_ID["amortization"]
    with IsolatedRepoWorkspace(spec, arm="A0", temp_base_dir=tmp_path) as ws:
        assert ws.workspace_root is not None
        tb = BaseCodeToolbox(ws.workspace_root, spec, scratch_dir=ws.scratch_dir, tool_timeout=5.0)
        # Actively attempt to add REPO_ROOT to sys.path (simulating editable site-packages hook)
        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(REPO_ROOT.resolve())!r})\n"
            "results = {}\n"
            "for mod in ('cge', 'cge.mcp', 'benchmark', 'benchmark.field_bench'):\n"
            "    try:\n"
            "        __import__(mod)\n"
            "        results[mod] = 'IMPORTED'\n"
            "    except ModuleNotFoundError:\n"
            "        results[mod] = 'BLOCKED'\n"
            "from amortization.amount import calculate_amortization_amount\n"
            "results['amort_ok'] = round(calculate_amortization_amount(120000.0, 0.0, 24), 2) == 5000.0\n"
            "print(json.dumps(results))\n"
        )
        res = tb.run_python(code)
        assert res["status"] == "OK", res
        data = json.loads(res["stdout"].strip())
        assert data == {
            "cge": "BLOCKED",
            "cge.mcp": "BLOCKED",
            "benchmark": "BLOCKED",
            "benchmark.field_bench": "BLOCKED",
            "amort_ok": True,
        }


def test_base_toolbox_null_optional_args_long_line_and_strict_truncation(tmp_path: Path) -> None:
    spec = FROZEN_CORPUS_BY_ID["amortization"]
    with IsolatedRepoWorkspace(spec, arm="A0", temp_base_dir=tmp_path) as ws:
        assert ws.workspace_root is not None
        tb = BaseCodeToolbox(ws.workspace_root, spec, scratch_dir=ws.scratch_dir)

        # Explicit null optional arguments emitted by LLMs must default cleanly or fail with INVALID_ARGUMENTS
        res_ls = tb.execute_tool("list_dir", {"path": None})
        assert res_ls["status"] == "OK" and res_ls["path"] == "."

        res_rd = tb.execute_tool("read_file", {"path": "README.md", "start_line": None, "end_line": None})
        assert res_rd["status"] == "OK" and res_rd["start_line"] == 1

        res_rd_null_path = tb.execute_tool("read_file", {"path": None})
        assert res_rd_null_path["status"] == "ERROR" and res_rd_null_path["error_code"] == "INVALID_ARGUMENTS"

        res_py_null = tb.execute_tool("run_python", {"code": None})
        assert res_py_null["status"] == "ERROR" and res_py_null["error_code"] == "INVALID_ARGUMENTS"

        # Single line exceeding MAX_READ_CHARS returns truncated prefix instead of empty string
        long_file = ws.workspace_root / "minified.txt"
        long_file.write_text("x" * (tb.MAX_READ_CHARS + 5000), encoding="utf-8")
        res_long = tb.read_file("minified.txt", start_line=1, end_line=5)
        assert res_long["status"] == "OK"
        assert res_long["truncated"] is True
        assert len(res_long["content"]) == tb.MAX_READ_CHARS

    # _truncate_json_payload strictly obeys max_chars even with heavy JSON quote escaping & sanitizes NaN
    quote_heavy = {"status": "OK", "rows": [{"k": "v"} for _ in range(3000)]}
    for limit in (512, 4000, 16_000):
        truncated = _truncate_json_payload(quote_heavy, limit)
        assert len(truncated) <= limit
        parsed = json.loads(truncated)
        assert parsed["truncated"] is True

    nan_out = _truncate_json_payload({"status": "OK", "val": float("nan"), "inf": float("inf")}, 4000)
    assert "NaN" not in nan_out and "Infinity" not in nan_out
    assert json.loads(nan_out) == {"status": "OK", "val": None, "inf": None}


def test_gemini_parameters_json_schema_and_empty_turn_wire_safety() -> None:
    """Gemini v1beta uses parametersJsonSchema preserving additionalProperties for all 5 real MCP tools."""
    from cge.mcp.server import create_mcp_server

    srv = create_mcp_server(allow_auto_discovery=False)

    async def _get_tool_defs() -> List[ToolDefinition]:
        async with create_connected_server_and_client_session(srv) as sess:
            r = await sess.list_tools()
            return [ToolDefinition(t.name, t.description or "", dict(t.inputSchema)) for t in r.tools]

    mcp_tools = anyio.run(_get_tool_defs)
    gc = GeminiLLMClient(api_key="AIzaFakeKey12345678901234567890")
    serialized = gc._serialize_tools(mcp_tools)
    decls = {d["name"]: d for d in serialized[0]["functionDeclarations"]}
    assert set(decls) == {"cge_trace", "cge_do", "cge_solve", "cge_prove", "cge_audit_regimes"}

    # Default mode uses parametersJsonSchema (preserving additionalProperties for Dict[...] args, stripping title)
    cge_do_schema = decls["cge_do"]["parametersJsonSchema"]
    assert "parameters" not in decls["cge_do"]
    assert "title" not in cge_do_schema
    assert "additionalProperties" in cge_do_schema["properties"]["interventions"]
    assert prepare_json_schema_for_gemini(None) == {"type": "object", "properties": {}}

    # Empty assistant turn + functionResponse never illegally merge text into functionResponse turn
    msgs = [
        ChatMessage(role="user", content="turn 1"),
        ChatMessage(role="assistant", content="", tool_calls=[ToolCallRequest("c1", "list_dir", {"path": "."})]),
        ChatMessage(role="tool", content='{"status":"OK"}', tool_call_id="c1", tool_name="list_dir"),
        ChatMessage(role="assistant", content="", provider_payload={"provider": "gemini", "parts": []}),
        ChatMessage(role="user", content=FORMAT_REPAIR_PROMPT),
    ]
    _, contents = gc._serialize_messages(msgs)
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user"]
    assert "functionResponse" in contents[2]["parts"][0]
    assert contents[3]["parts"] == [{"text": "(empty)"}]
    assert contents[4]["parts"] == [{"text": FORMAT_REPAIR_PROMPT}]
    gc.close()

    # Anthropic embedded thinking_tokens is NOT double-counted; OpenAI reasoning_details is preserved
    def _ant_think_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 100, "output_tokens": 500, "thinking_tokens": 300, "total_tokens": 600},
            },
        )

    ant = AnthropicLLMClient(api_key="sk-ant-test-1234567890", transport=httpx.MockTransport(_ant_think_handler))
    r_ant = ant.complete([ChatMessage(role="user", content="hi")], [])
    assert r_ant.usage.input_tokens == 100
    assert r_ant.usage.thinking_tokens == 300
    assert r_ant.usage.output_tokens == 200
    assert r_ant.usage.total_tokens == 600
    ant.close()

    oai = OpenAICompatibleLLMClient(api_key="sk-oai-test-1234567890")
    oai_msgs = oai._serialize_messages(
        [
            ChatMessage(
                role="assistant",
                content="hi",
                provider_payload={
                    "provider": "openai",
                    "message": {
                        "role": "assistant",
                        "content": "hi",
                        "reasoning_details": [{"type": "reasoning.encrypted", "data": "sig_xyz"}],
                    },
                },
            )
        ]
    )
    assert oai_msgs[0]["reasoning_details"][0]["data"] == "sig_xyz"
    oai.close()


def test_multiturn_session_remains_protocol_valid_after_max_tool_turns_and_budget_cap(tmp_path: Path) -> None:
    """Turn 1 hitting max_tool_turns_exceeded or task_token_budget_exceeded never corrupts Turn 2 wire format."""
    captured_turn2_msgs: List[List[ChatMessage]] = []

    def _handler_max_turns(messages: Any, tools: Any, ctx: Dict[str, Any]) -> LLMResponse:
        del tools
        if ctx["task_id"] == "STOCK_Q2_PUB":
            return LLMResponse(
                tool_calls=[ToolCallRequest(call_id="fc_1", name="list_dir", arguments={"path": "."})],
                usage=LLMUsage(input_tokens=20, output_tokens=10, thinking_tokens=5),
                provider_payload={
                    "provider": "gemini",
                    "parts": [
                        {
                            "functionCall": {"id": "fc_1", "name": "list_dir", "args": {"path": "."}},
                            "thoughtSignature": "sig_fc_1",
                        }
                    ],
                },
            )
        captured_turn2_msgs.append(list(messages))
        return LLMResponse(
            text=json.dumps({"raw_answer": "ok", "parsed_output": {"primary_value": 451.428571}, "confidence_claim": "CERTAIN"}),
            usage=LLMUsage(input_tokens=20, output_tokens=10),
        )

    cfg = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=1,
        task_ids=("STOCK_Q2_PUB", "STOCK_Q4_PUB"),
        max_tool_turns=1,
        output_dir=tmp_path / "mt_max_turns",
        run_report=False,
    )
    res = run_benchmark(cfg, llm_client=ScriptedMockLLMClient(handler=_handler_max_turns))
    traces = e2_report.load_traces_jsonl(res["traces_path"])
    assert traces[0]["stopped_reason"] == "max_tool_turns_exceeded"
    assert traces[1]["status"] == "PASSED"

    m2 = captured_turn2_msgs[0]
    # Verify NO unanswered assistant tool_calls AND strict assistant closure before Turn 2 user prompt!
    assert m2[-1].role == "user"
    assert m2[-2].role == "assistant" and not m2[-2].tool_calls

    gc = GeminiLLMClient(api_key="AIzaFakeKey12345678901234567890")
    _, g_contents = gc._serialize_messages(m2)
    assert [c["role"] for c in g_contents] == ["user", "model", "user", "model", "user"]
    assert "functionCall" in g_contents[1]["parts"][0]
    assert "functionResponse" in g_contents[2]["parts"][0]
    assert "text" in g_contents[3]["parts"][0]
    assert "text" in g_contents[4]["parts"][0]
    gc.close()

    oai = OpenAICompatibleLLMClient(api_key="sk-oai-test-1234567890")
    o_msgs = oai._serialize_messages(m2)
    assert [m["role"] for m in o_msgs] == ["system", "user", "assistant", "tool", "assistant", "user"]
    oai.close()

    ant = AnthropicLLMClient(api_key="sk-ant-test-1234567890")
    _, a_msgs = ant._serialize_messages(m2)
    assert [m["role"] for m in a_msgs] == ["user", "assistant", "user", "assistant", "user"]
    ant.close()


def test_programmatic_dry_run_cap_strict_json_parse_and_resume_llm_error_recovery(tmp_path: Path) -> None:
    # 1. Invalid RunnerConfig bounds fail fast
    with pytest.raises(ValueError, match="reps"):
        run_benchmark(RunnerConfig(reps=0, output_dir=tmp_path / "bad_reps"), llm_client=ScriptedMockLLMClient())

    # 2. Strict JSON parser rejects NaN and treats parsed_output: null as repairable invalid envelope
    assert parse_agent_final_response('{"raw_answer":"x","parsed_output":{"v": NaN},"confidence_claim":"CERTAIN"}').ok is False
    assert parse_agent_final_response('{"raw_answer":"x","parsed_output": null,"confidence_claim":"CERTAIN"}').ok is False

    # 3. Programmatic dry_run=True enforces DRY_RUN_MAX_TOTAL_TOKENS (250_000)
    out_dry = tmp_path / "prog_dry"
    r_dry = run_benchmark(
        RunnerConfig(provider="mock", dry_run=True, arms=("A0",), output_dir=out_dry, run_report=False),
        llm_client=ScriptedMockLLMClient(
            handler=lambda _m, _t, _c: LLMResponse(
                text=json.dumps({"raw_answer": "ok", "parsed_output": {"primary_value": 1.0}, "confidence_claim": "LOW_CONFIDENCE"}),
                usage=LLMUsage(10, 10),
            )
        ),
    )
    assert r_dry["manifest"]["max_total_tokens"] == 250_000

    # 4. --resume retries llm_error sessions, cleans corrupt trailing JSONL line, and preserves manifest MCP metadata
    out_res = tmp_path / "resume_llm_err"
    attempt = 0

    def _flaky_handler(_m: Any, _t: Any, _c: Dict[str, Any]) -> LLMResponse:
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            raise LLMRateLimitError("simulated transient 429")
        return LLMResponse(
            text=json.dumps(
                {
                    "raw_answer": "recovered",
                    "parsed_output": {"primary_value": 20467.285193, "dP": 20467.285193},
                    "confidence_claim": "CERTAIN",
                }
            ),
            usage=LLMUsage(100, 40, 20),
        )

    cfg_base = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=1,
        task_ids=("FLUIDS_Q4_PUB",),
        output_dir=out_res,
        run_report=False,
    )
    r1 = run_benchmark(cfg_base, llm_client=ScriptedMockLLMClient(handler=_flaky_handler))
    t1 = e2_report.load_traces_jsonl(r1["traces_path"])
    assert len(t1) == 1 and t1[0]["stopped_reason"] == "llm_error"

    # Inject a simulated crash-truncated trailing JSONL line & seed prior discovered_mcp_tools_by_arm
    with r1["traces_path"].open("a", encoding="utf-8") as fh:
        fh.write('{"truncated_crash_line": true')
    prior_m = json.loads(r1["manifest_path"].read_text(encoding="utf-8"))
    prior_m["discovered_mcp_tools_by_arm"] = {"A1": ["cge_trace", "cge_do"]}
    r1["manifest_path"].write_text(json.dumps(prior_m, indent=2), encoding="utf-8")

    cfg_resume = RunnerConfig(
        provider="mock",
        split="public",
        arms=("A0",),
        reps=1,
        task_ids=("FLUIDS_Q4_PUB",),
        output_dir=out_res,
        resume=True,
        run_report=False,
    )
    r2 = run_benchmark(cfg_resume, llm_client=ScriptedMockLLMClient(handler=_flaky_handler))
    assert r2["manifest"]["resumed_discarded_partial_records"] == 2  # 1 llm_error + 1 corrupt line
    assert r2["manifest"]["discovered_mcp_tools_by_arm"] == {"A1": ["cge_trace", "cge_do"]}
    assert r2["manifest"]["run_id"] == prior_m["run_id"]
    t2 = e2_report.load_traces_jsonl(r2["traces_path"])
    assert len(t2) == 1 and t2[0]["status"] == "PASSED"


def test_e2_report_disjoint_tasks_and_unbalanced_reps_strict_pairing() -> None:
    # 1. Disjoint core tasks must NOT crash render_markdown_report
    disjoint = build_e2_summary(
        [
            _make_trace(arm="A0", rep=1, task_id="T1", qtype="Q2", passed=True),
            _make_trace(arm="A1", rep=1, task_id="T2", qtype="Q2", passed=True),
        ],
        e1_coverage_path=None,
    )
    assert disjoint["hypotheses"]["H1"]["bootstrap_95_ci"]["ci_95_low"] is None
    md = e2_report.render_markdown_report(disjoint)
    assert "N/A (0 paired tasks)" in md
    json.dumps(disjoint, allow_nan=False)

    # 2. Unbalanced reps: A0 has reps 1,2,3 (F,P,P), A1 has only rep 1 (P) -> paired stats use ONLY matched rep 1!
    a0 = [
        _make_trace(arm="A0", rep=1, task_id="T1", qtype="Q2", passed=False),
        _make_trace(arm="A0", rep=2, task_id="T1", qtype="Q2", passed=True),
        _make_trace(arm="A0", rep=3, task_id="T1", qtype="Q2", passed=True),
    ]
    a1 = [_make_trace(arm="A1", rep=1, task_id="T1", qtype="Q2", passed=True)]
    suite = compute_paired_mcnemar_suite(a0, a1)
    assert suite["task_level"]["a1_only_correct"] == 1
    assert suite["task_level"]["both_correct"] == 0
    assert suite["task_level"]["n_matched_reps_per_task_max"] == 1
    assert suite["by_repetition"][0]["a1_only_correct"] == 1
    boot = e2_report.bootstrap_task_delta_ci(a0, a1)
    assert boot["observed_delta"] == 1.0


# =============================================================================
# 7. END-TO-END REAL MCP STDIO SUBPROCESS TEST (@pytest.mark.slow)
# =============================================================================


@pytest.mark.slow
def test_e2e_real_mcp_stdio_dry_run_mock_cli(tmp_path: Path) -> None:
    """Runs the full CLI dry-run (STOCK_Q2_PUB + FLUIDS_Q4_PUB) across A0 and real MCP stdio A1."""
    before_pyc = {
        (p, p.stat().st_mtime_ns)
        for p in list(REPOS_ROOT.rglob("*.pyc")) + list(REPOS_ROOT.rglob("__pycache__"))
    }

    out_dir = tmp_path / "e2e_mock_dry_run"
    rc = agent_runner.main(
        [
            "--provider",
            "mock",
            "--split",
            "public",
            "--arms",
            "A0",
            "A1",
            "--dry-run",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dry_run"] is True
    assert manifest["task_ids"] == list(DRY_RUN_TASK_IDS)
    assert manifest["max_total_tokens"] == 250_000
    assert manifest["budget_exhausted"] is False
    assert manifest["mcp_tools_filter"] == ["cge_trace", "cge_do", "cge_solve", "cge_prove"]
    assert set(manifest["discovered_mcp_tools_by_arm"]["A1"]) == {
        "cge_trace",
        "cge_do",
        "cge_solve",
        "cge_prove",
    }

    traces = e2_report.load_traces_jsonl(out_dir / "traces.jsonl")
    assert len(traces) == 4  # 2 arms x 2 tasks
    by_key = {(r["arm"], r["task_id"]): r for r in traces}

    for key in (("A0", "STOCK_Q2_PUB"), ("A0", "FLUIDS_Q4_PUB"), ("A1", "STOCK_Q2_PUB"), ("A1", "FLUIDS_Q4_PUB")):
        rec = by_key[key]
        assert rec["status"] == "PASSED", f"Failed {key}: {rec}"
        assert rec["score"] == 1.0
        assert rec["tokens_thinking"] > 0
        assert rec["tokens_total"] >= rec["tokens_input"] + rec["tokens_output"] + rec["tokens_thinking"]

    # Structural verification: A0 made 0 MCP calls; A1 actually invoked cge_trace and cge_do over real stdio!
    assert by_key[("A0", "STOCK_Q2_PUB")]["mcp_tool_calls_count"] == 0
    assert by_key[("A0", "FLUIDS_Q4_PUB")]["mcp_tool_calls_count"] == 0
    assert by_key[("A1", "STOCK_Q2_PUB")]["mcp_tool_calls_count"] >= 1
    assert by_key[("A1", "FLUIDS_Q4_PUB")]["mcp_tool_calls_count"] >= 1
    assert any(c["name"] == "cge_trace" and c["category"] == "mcp" for c in by_key[("A1", "STOCK_Q2_PUB")]["tool_trace"])
    assert any(c["name"] == "cge_do" and c["category"] == "mcp" for c in by_key[("A1", "FLUIDS_Q4_PUB")]["tool_trace"])

    # Formal certification telemetry: A0 has 0 oracle seals; in mock mode A1 gets PROVEN on pure-L0 EOQ
    # and honest SAMPLED_VERIFIED on mock `do(m=12.0)` where L2 `fd` remains evaluated
    assert by_key[("A0", "STOCK_Q2_PUB")]["oracle_seals_observed"] == []
    assert by_key[("A0", "STOCK_Q2_PUB")]["has_deductive_oracle_seal"] is False
    assert by_key[("A0", "STOCK_Q2_PUB")]["has_formal_oracle_seal"] is False
    assert by_key[("A1", "STOCK_Q2_PUB")]["oracle_seals_observed"] == ["PROVEN"]
    assert by_key[("A1", "STOCK_Q2_PUB")]["primary_oracle_seal"] == "PROVEN"
    assert by_key[("A1", "STOCK_Q2_PUB")]["has_deductive_oracle_seal"] is True
    assert by_key[("A1", "FLUIDS_Q4_PUB")]["oracle_seals_observed"] == ["SAMPLED_VERIFIED"]
    assert by_key[("A1", "FLUIDS_Q4_PUB")]["primary_oracle_seal"] == "SAMPLED_VERIFIED"
    assert by_key[("A1", "FLUIDS_Q4_PUB")]["has_deductive_oracle_seal"] is False
    assert by_key[("A1", "FLUIDS_Q4_PUB")]["has_formal_oracle_seal"] is True

    # Verify summary.json and summary.md generated cleanly (including descriptive formal certification)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["arms"]["A0"]["global"]["mean"] == 1.0
    assert summary["arms"]["A1"]["global"]["mean"] == 1.0
    assert summary["arms"]["A0"]["operational"]["formal_certification"]["deductive_backed_rate"] == 0.0
    assert summary["arms"]["A0"]["operational"]["formal_certification"]["formal_backed_rate"] == 0.0
    assert summary["arms"]["A1"]["operational"]["formal_certification"]["deductive_backed_rate"] == 0.5
    assert summary["arms"]["A1"]["operational"]["formal_certification"]["formal_backed_rate"] == 1.0
    assert summary["arms"]["A1"]["operational"]["formal_certification"]["correct_deductive_share"] == 0.5
    assert summary["arms"]["A1"]["operational"]["formal_certification"]["correct_formal_share"] == 1.0
    assert summary["hypotheses"]["H3"]["includes_thinking_tokens"] is True
    assert summary["hypotheses"]["H1"]["mcnemar"]["task_level"]["n_tasks"] == 2
    assert len(summary["hypotheses"]["H1"]["mcnemar"]["by_repetition"]) == 1
    assert (out_dir / "summary.md").is_file()
    md_txt = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Formal Certification & Epistemic Provenance (Descriptive)" in md_txt

    # Also verify `--mcp-tools all` (allowed_mcp_tools=None) exposes all 5 server tools including cge_audit_regimes,
    # and live sandbox jail blocks escaping workspace over real stdio
    spec_amort = FROZEN_CORPUS_BY_ID["amortization"]
    with ArmSessionToolbox(
        "A1",
        spec_amort,
        allowed_mcp_tools=None,
    ) as tb_ablation:
        assert tb_ablation.mcp_bridge is not None
        assert {t.name for t in tb_ablation.mcp_bridge.tools} == {
            "cge_trace",
            "cge_do",
            "cge_solve",
            "cge_prove",
            "cge_audit_regimes",
        }
        cat, res_escape, _ = tb_ablation.execute_tool(
            "cge_trace",
            {"source_path": str(FIELD_BENCH_DIR / "tasks_sealed.jsonl")},
        )
        assert cat == "mcp"
        assert res_escape["error_code"] == SECURITY_SANDBOX_VIOLATION

    # Verify optional A2 arm end-to-end with a real actordb.yaml loaded over real MCP stdio
    overlays_dir = tmp_path / "a2_overlays"
    (overlays_dir / "amortization").mkdir(parents=True)
    (overlays_dir / "amortization" / "actordb.yaml").write_text(
        'version: "1.0"\n'
        'system_id: "amortization_a2_test"\n'
        'default_submodel: "calculate_amortization_amount"\n'
        "submodels:\n"
        "  calculate_amortization_amount:\n"
        '    entrypoint: "amortization/amount.py:calculate_amortization_amount"\n'
        '    target: "return_value"\n'
        '    sense: "min"\n'
        "    controls:\n"
        "      period:\n"
        "        bounds: [12, 360]\n"
        "    exogenous:\n"
        "      principal:\n"
        "        bounds: [10000.0, 500000.0]\n"
        "      interest_rate:\n"
        "        bounds: [0.01, 0.25]\n",
        encoding="utf-8",
    )
    with ArmSessionToolbox("A2", spec_amort, governed_overlays_dir=overlays_dir) as tb_a2:
        cat_a2, res_a2, _ = tb_a2.execute_tool("cge_trace", {"source_path": "."})
        assert cat_a2 == "mcp"
        assert res_a2.get("status") == "OK", res_a2
        assert res_a2.get("system_id") == "amortization_a2_test"

    # Verify frozen corpus 184/184 SHA-256 intact and ZERO new/modified bytecode created under repos/
    ok, errs = verify_corpus(REPOS_ROOT)
    assert ok, f"Corpus integrity broken: {errs}"
    after_pyc = {
        (p, p.stat().st_mtime_ns)
        for p in list(REPOS_ROOT.rglob("*.pyc")) + list(REPOS_ROOT.rglob("__pycache__"))
    }
    assert after_pyc == before_pyc, f"New or modified bytecode under frozen repos/: {after_pyc ^ before_pyc}"
