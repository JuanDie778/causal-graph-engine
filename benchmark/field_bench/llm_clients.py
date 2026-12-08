"""Provider-neutral LLM client layer for Experiment E2 (docs/07 Phase F3).

Implements 4 concrete backends over pure ``httpx`` (zero new dependencies)
plus a deterministic offline ``mock`` client:

1. ``ScriptedMockLLMClient`` (``provider="mock"``): deterministic scripted or
   callback-driven tool-calling client for 100% offline CI and dry-runs.
2. ``GeminiLLMClient`` (``provider="gemini"``): Gemini REST API v1beta via
   ``httpx``, preserving raw response ``parts`` (including ``thoughtSignature``
   and ``thought`` parts required by Gemini 2.5 / 3 multi-turn tool calling)
   in ``ChatMessage.provider_payload`` and accounting for ``thoughtsTokenCount``.
3. ``OpenAICompatibleLLMClient`` (``provider="openai"``): OpenAI / OpenRouter /
   DeepSeek / vLLM chat completions via ``httpx``, accounting for reasoning
   tokens without double-counting ``completion_tokens``.
4. ``AnthropicLLMClient`` (``provider="anthropic"``): Anthropic Messages API
   via ``httpx``, preserving raw content blocks and tool_use/tool_result turns.

Credential hygiene:
- API keys are read exclusively from environment variables (or explicit
  constructor argument in tests) and are never serialized to manifests, traces,
  logs, or exception messages.
"""

from __future__ import annotations

import copy
import json
import os
import random
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import httpx

__all__ = [
    "AnthropicLLMClient",
    "ChatMessage",
    "GeminiLLMClient",
    "LLMClient",
    "LLMClientError",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMUsage",
    "MissingAPIKeyError",
    "OpenAICompatibleLLMClient",
    "ScriptedMockLLMClient",
    "ToolCallRequest",
    "ToolDefinition",
    "compact_json_schema_optionals",
    "create_llm_client",
    "prepare_json_schema_for_gemini",
    "redact_secrets",
    "sanitize_json_schema_for_gemini",
]

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

_SECRET_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(x-api-key[\"']?\s*[:=]\s*[\"']?)[^\"'\s,}]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(x-goog-api-key[\"']?\s*[:=]\s*[\"']?)[^\"'\s,}]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_API_KEY]"),
)

_GEMINI_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {
        "additionalProperties",
        "title",
        "$defs",
        "definitions",
        "$schema",
        "$id",
        "default",
        "examples",
        "const",
    }
)


class LLMClientError(RuntimeError):
    """Base error raised by LLM client adapters (with secrets redacted)."""


class MissingAPIKeyError(LLMClientError):
    """Raised when a required provider API key is missing from the environment."""


class LLMRateLimitError(LLMClientError):
    """Raised when HTTP 429 / transient retries are exhausted."""


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Removes API keys, auth headers, and query-param tokens from error strings."""
    cleaned = str(text)
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


@dataclass(frozen=True)
class ToolDefinition:
    """Provider-neutral tool declaration."""

    name: str
    description: str
    parameters_schema: Dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass(frozen=True)
class ToolCallRequest:
    """Provider-neutral tool invocation emitted by an LLM."""

    call_id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatMessage:
    """Provider-neutral conversation turn with optional raw provider payload.

    ``provider_payload`` preserves opaque provider-specific structures across
    turns — critically Gemini 2.5/3 raw ``parts`` containing
    ``thoughtSignature`` and ``thought`` fields, Anthropic raw content blocks,
    and OpenAI-compatible ``reasoning_content``.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    provider_payload: Optional[Dict[str, Any]] = None


@dataclass
class LLMUsage:
    """Disjoint token usage counters across providers.

    Invariant:
        ``input_tokens``, ``output_tokens`` (visible completion tokens), and
        ``thinking_tokens`` (reasoning/thought tokens) are non-overlapping, and
        ``total_tokens >= input_tokens + output_tokens + thinking_tokens``
        always holds so that ``thinking_tokens`` are faithfully accounted for
        in budget caps (``--max-total-tokens``) and H3 (``Tokens / Correct``).
    """

    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        self.input_tokens = max(0, int(self.input_tokens))
        self.output_tokens = max(0, int(self.output_tokens))
        self.thinking_tokens = max(0, int(self.thinking_tokens))
        min_total = self.input_tokens + self.output_tokens + self.thinking_tokens
        self.total_tokens = max(max(0, int(self.total_tokens)), min_total)


@dataclass
class LLMResponse:
    """Normalized LLM completion output."""

    text: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)
    raw_provider_finish_reason: Optional[str] = None
    latency_seconds: float = 0.0
    provider_payload: Optional[Dict[str, Any]] = None


class LLMClient(ABC):
    """Abstract interface for synchronous multi-turn tool-calling LLM clients."""

    provider: str
    model: str

    def set_task_context(self, **context: Any) -> None:  # noqa: B027
        """Optional hook called by ``agent_runner`` before each task (used by mock clients)."""

    @abstractmethod
    def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        """Executes a single LLM completion step."""

    def close(self) -> None:  # noqa: B027
        """Releases any underlying network resources."""

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# =============================================================================
# Shared HTTP Retry & Schema Helpers
# =============================================================================


def _parse_retry_after(response: httpx.Response) -> Optional[float]:
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    if val < 0:
        return None
    return min(val, 60.0)


def _post_json_with_retries(
    client: httpx.Client,
    url: str,
    *,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    secrets: Sequence[str],
    max_retries: int = 4,
    base_backoff: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[Dict[str, Any], float]:
    """Executes an HTTP POST with exponential backoff + jitter on 429/5xx."""
    t0 = time.perf_counter()
    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            last_error = exc
            if attempt >= max_retries:
                raise LLMClientError(
                    redact_secrets(f"HTTP transport error after {attempt + 1} attempts: {exc}", secrets)
                ) from exc
            delay = base_backoff * (2**attempt) + random.uniform(0.0, 0.25 * base_backoff)
            sleep_fn(delay)
            continue

        if resp.status_code < 400:
            try:
                data = resp.json()
            except ValueError as exc:
                raise LLMClientError(
                    redact_secrets(f"Provider returned non-JSON HTTP {resp.status_code}: {resp.text[:500]}", secrets)
                ) from exc
            if not isinstance(data, dict):
                raise LLMClientError(f"Expected JSON object from provider, got {type(data).__name__}")
            return data, time.perf_counter() - t0

        body_preview = redact_secrets(resp.text[:800], secrets)
        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
            retry_after = _parse_retry_after(resp)
            delay = (
                retry_after
                if retry_after is not None
                else base_backoff * (2**attempt) + random.uniform(0.0, 0.25 * base_backoff)
            )
            sleep_fn(delay)
            continue

        err_msg = redact_secrets(f"HTTP {resp.status_code} from provider: {body_preview}", secrets)
        if resp.status_code == 429:
            raise LLMRateLimitError(err_msg)
        raise LLMClientError(err_msg)

    raise LLMClientError(redact_secrets(f"Request failed after retries: {last_error}", secrets))


def _resolve_local_ref(schema: Dict[str, Any], defs: Dict[str, Any]) -> Dict[str, Any]:
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        parts = ref.lstrip("#/").split("/")
        if len(parts) == 2 and parts[0] in ("$defs", "definitions") and parts[1] in defs:
            merged = copy.deepcopy(defs[parts[1]])
            for k, v in schema.items():
                if k != "$ref":
                    merged[k] = v
            return merged
    return schema


def sanitize_json_schema_for_gemini(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Converts JSON Schema (e.g. FastMCP/Pydantic output) to Gemini v1beta Schema.

    Handles ``anyOf``/``oneOf`` nullable unwrapping, local ``$ref`` resolution,
    strips unsupported keys (``additionalProperties``, ``title``, ``$defs``,
    ``default``), ensures ``array`` has ``items``, and avoids empty
    ``properties: {}`` on free-form ``object`` fields.
    """
    if not isinstance(schema, dict):
        return {"type": "object"}

    root_defs: Dict[str, Any] = {}
    for def_key in ("$defs", "definitions"):
        if isinstance(schema.get(def_key), dict):
            root_defs.update(schema[def_key])

    def _clean(node: Any, is_root: bool = False) -> Dict[str, Any]:
        if not isinstance(node, dict):
            return {"type": "string"}

        working = _resolve_local_ref(dict(node), root_defs)
        nullable = bool(working.get("nullable", False))
        description = working.get("description")

        # Unwrap anyOf / oneOf (common in Pydantic Optional[...] -> [T, null])
        for union_key in ("anyOf", "oneOf"):
            if isinstance(working.get(union_key), list):
                branches = [b for b in working[union_key] if isinstance(b, dict)]
                non_null = [b for b in branches if b.get("type") != "null"]
                if len(non_null) < len(branches):
                    nullable = True
                if len(non_null) == 1:
                    chosen = _clean(non_null[0], is_root=is_root)
                elif len(non_null) > 1:
                    types = {b.get("type") for b in non_null}
                    if types <= {"number", "integer"} or "number" in types:
                        chosen = {"type": "number"}
                    elif "string" in types:
                        chosen = {"type": "string"}
                    else:
                        chosen = _clean(non_null[0], is_root=is_root)
                else:
                    chosen = {"type": "string"}
                if description and "description" not in chosen:
                    chosen["description"] = str(description)
                if nullable and not is_root:
                    chosen["nullable"] = True
                return chosen

        out: Dict[str, Any] = {}
        raw_type = working.get("type")
        if isinstance(raw_type, list):
            non_null_types = [t for t in raw_type if t != "null"]
            if len(non_null_types) < len(raw_type):
                nullable = True
            raw_type = non_null_types[0] if non_null_types else "string"

        if isinstance(raw_type, str) and raw_type in ("object", "array", "string", "number", "integer", "boolean"):
            out["type"] = raw_type
        elif "properties" in working or is_root:
            out["type"] = "object"
        elif "items" in working:
            out["type"] = "array"
        else:
            out["type"] = "string"

        if description:
            out["description"] = str(description)

        if isinstance(working.get("enum"), list) and working["enum"]:
            out["enum"] = [str(v) for v in working["enum"]]
            if out["type"] not in ("string",):
                out["type"] = "string"

        if out["type"] == "object":
            raw_props = working.get("properties")
            if isinstance(raw_props, dict) and raw_props:
                cleaned_props: Dict[str, Any] = {}
                for prop_name, prop_schema in raw_props.items():
                    cleaned_props[str(prop_name)] = _clean(prop_schema, is_root=False)
                out["properties"] = cleaned_props
                raw_req = working.get("required")
                if isinstance(raw_req, list):
                    valid_req = [str(r) for r in raw_req if str(r) in cleaned_props]
                    if valid_req:
                        out["required"] = valid_req
        elif out["type"] == "array":
            raw_items = working.get("items")
            out["items"] = _clean(raw_items, is_root=False) if isinstance(raw_items, dict) else {"type": "string"}

        if nullable and not is_root:
            out["nullable"] = True

        # Guarantee no banned keys survive
        for bad in _GEMINI_UNSUPPORTED_SCHEMA_KEYS:
            out.pop(bad, None)
        return out

    return _clean(schema, is_root=True)


def compact_json_schema_optionals(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Symmetrically unwraps Pydantic ``Optional[T] = None`` boilerplate in JSON Schemas.

    Collapses ``{"anyOf": [T, {"type": "null"}], "default": null, "title": ...}``
    into ``T`` across all tools (both ``A0`` and ``A1``) while preserving required
    lists, non-null unions (such as ``float | int | bool``), and ``additionalProperties``.
    """
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    root_defs: Dict[str, Any] = {}
    for def_key in ("$defs", "definitions"):
        if isinstance(schema.get(def_key), dict):
            root_defs.update(schema[def_key])

    def _compact(node: Any) -> Any:
        if isinstance(node, list):
            return [_compact(item) for item in node]
        if not isinstance(node, dict):
            return node

        working = _resolve_local_ref(dict(node), root_defs)
        outer_desc = working.get("description")

        for union_key in ("anyOf", "oneOf"):
            raw_union = working.get(union_key)
            if isinstance(raw_union, list) and raw_union and all(isinstance(b, dict) for b in raw_union):
                non_null = [b for b in raw_union if b.get("type") != "null"]
                # JSON Schema `number` subsumes `integer`; collapse redundant number|integer branches
                if any(b.get("type") == "number" and len(b) == 1 for b in non_null):
                    non_null = [b for b in non_null if not (b.get("type") == "integer" and len(b) == 1)]
                if len(non_null) == 1 and len(non_null) < len(raw_union):
                    unwrapped = _compact(non_null[0])
                    if isinstance(unwrapped, dict) and outer_desc and "description" not in unwrapped:
                        unwrapped["description"] = outer_desc
                    return unwrapped
                if len(non_null) >= 1 and len(non_null) < len(raw_union):
                    working[union_key] = [_compact(b) for b in non_null]

        if isinstance(working.get("type"), list):
            non_null_types = [t for t in working["type"] if t != "null"]
            if "number" in non_null_types and "integer" in non_null_types:
                non_null_types = [t for t in non_null_types if t != "integer"]
            if len(non_null_types) == 1:
                working["type"] = non_null_types[0]
            elif len(non_null_types) > 1:
                working["type"] = non_null_types

        cleaned: Dict[str, Any] = {}
        for k, v in working.items():
            if k in ("title", "$schema", "$id", "$defs", "definitions"):
                continue
            if k == "default" and v is None:
                continue
            if k == "properties" and isinstance(v, dict):
                cleaned[k] = {str(pk): _compact(pv) for pk, pv in v.items()}
            else:
                cleaned[k] = _compact(v)
        return cleaned

    out = _compact(copy.deepcopy(schema))
    if not isinstance(out, dict):
        return {"type": "object", "properties": {}}
    if "type" not in out:
        out["type"] = "object"
    if (
        out.get("type") == "object"
        and isinstance(out.get("properties"), dict)
        and bool(out["properties"])
        and "required" not in out
    ):
        out["required"] = []
    return out


def prepare_json_schema_for_gemini(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Prepares a compact standard JSON Schema for Gemini v1beta ``parametersJsonSchema``.

    Unlike legacy OpenAPI ``parameters`` (which rejects free-form ``object`` fields
    without explicit ``properties`` and rejects ``additionalProperties``), Gemini
    v1beta ``parametersJsonSchema`` natively accepts JSON Schema keywords such as
    ``additionalProperties`` (critical for MCP dict arguments like ``cge_do.interventions``,
    ``cge_solve.control_bounds``, and ``graph_data``), ``anyOf``, and ``$defs``/``$ref``.
    """
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    return compact_json_schema_optionals(schema)


def _coerce_gemini_function_response_object(content: str) -> Dict[str, Any]:
    """Ensures Gemini functionResponse.response is always a JSON object."""
    text = content.strip()
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            return {"result": parsed}
        except ValueError:
            pass
    return {"output": content}


# =============================================================================
# 1. Gemini REST Client (Gemini 2.5 / 3 with thoughtSignature preservation)
# =============================================================================


class GeminiLLMClient(LLMClient):
    """Gemini REST API client via ``httpx`` with full Gemini 2.5/3 thoughtSignature support."""

    provider = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        *,
        api_key: Optional[str] = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 120.0,
        max_retries: int = 4,
        base_backoff: float = 1.0,
        thinking_budget: Optional[int] = None,
        use_parameters_json_schema: bool = True,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = api_key if api_key is not None else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        if not resolved_key or not resolved_key.strip():
            raise MissingAPIKeyError(
                "Missing Gemini API key: set GEMINI_API_KEY (or GOOGLE_API_KEY) in environment."
            )
        self.model = model
        self._api_key = resolved_key.strip()
        self._base_url = base_url.rstrip("/")
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._thinking_budget = thinking_budget
        self._use_parameters_json_schema = bool(use_parameters_json_schema)
        self._sleep_fn = sleep_fn
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def _serialize_tools(self, tools: Sequence[ToolDefinition]) -> List[Dict[str, Any]]:
        if not tools:
            return []
        declarations: List[Dict[str, Any]] = []
        for tool in tools:
            decl: Dict[str, Any] = {
                "name": tool.name,
                "description": tool.description,
            }
            if self._use_parameters_json_schema:
                prepared = prepare_json_schema_for_gemini(tool.parameters_schema)
                if prepared.get("properties"):
                    decl["parametersJsonSchema"] = prepared
            else:
                sanitized = sanitize_json_schema_for_gemini(tool.parameters_schema)
                if sanitized.get("properties"):
                    decl["parameters"] = sanitized
            declarations.append(decl)
        return [{"functionDeclarations": declarations}]

    def _serialize_messages(
        self,
        messages: Sequence[ChatMessage],
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        system_chunks: List[str] = []
        contents: List[Dict[str, Any]] = []
        # Track provider-supplied functionCall IDs from prior assistant turns
        provider_fc_ids: set[str] = set()

        def _is_fn_response_turn(turn: Dict[str, Any]) -> bool:
            parts = turn.get("parts") or []
            return bool(parts) and all(isinstance(p, dict) and "functionResponse" in p for p in parts)

        def _append_content(role: str, parts: List[Dict[str, Any]], *, is_function_response: bool = False) -> None:
            if not parts:
                return
            if contents and contents[-1]["role"] == role:
                prev_is_fn = _is_fn_response_turn(contents[-1])
                if role != "user" or prev_is_fn == is_function_response:
                    contents[-1]["parts"].extend(parts)
                    return
            contents.append({"role": role, "parts": list(parts)})

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_chunks.append(msg.content)
                continue

            if msg.role == "user":
                _append_content("user", [{"text": msg.content}], is_function_response=False)
                continue

            if msg.role == "assistant":
                raw_parts: Optional[List[Dict[str, Any]]] = None
                if (
                    isinstance(msg.provider_payload, dict)
                    and msg.provider_payload.get("provider") == "gemini"
                    and isinstance(msg.provider_payload.get("parts"), list)
                    and len(msg.provider_payload["parts"]) > 0
                ):
                    raw_parts = copy.deepcopy(msg.provider_payload["parts"])
                    for part in raw_parts:
                        if isinstance(part, dict) and isinstance(part.get("functionCall"), dict):
                            fc_id = part["functionCall"].get("id")
                            if isinstance(fc_id, str) and fc_id:
                                provider_fc_ids.add(fc_id)
                else:
                    raw_parts = []
                    if msg.content:
                        raw_parts.append({"text": msg.content})
                    for tc in msg.tool_calls:
                        fc_obj: Dict[str, Any] = {"name": tc.name, "args": dict(tc.arguments)}
                        raw_parts.append({"functionCall": fc_obj})
                if not raw_parts:
                    raw_parts = [{"text": "(empty)"}]
                _append_content("model", raw_parts)
                continue

            if msg.role == "tool":
                fn_resp: Dict[str, Any] = {
                    "name": msg.tool_name or "unknown_tool",
                    "response": _coerce_gemini_function_response_object(msg.content),
                }
                if msg.tool_call_id and msg.tool_call_id in provider_fc_ids:
                    fn_resp["id"] = msg.tool_call_id
                _append_content("user", [{"functionResponse": fn_resp}], is_function_response=True)

        system_instruction = {"parts": [{"text": "\n\n".join(system_chunks)}]} if system_chunks else None
        return system_instruction, contents

    def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        system_instruction, contents = self._serialize_messages(messages)
        gen_config: Dict[str, Any] = {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_output_tokens),
        }
        if seed is not None:
            gen_config["seed"] = int(seed)
        if self._thinking_budget is not None:
            gen_config["thinkingConfig"] = {"thinkingBudget": int(self._thinking_budget)}

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction
        serialized_tools = self._serialize_tools(tools)
        if serialized_tools:
            payload["tools"] = serialized_tools

        url = f"{self._base_url}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        data, latency = _post_json_with_retries(
            self._client,
            url,
            headers=headers,
            payload=payload,
            secrets=(self._api_key,),
            max_retries=self._max_retries,
            base_backoff=self._base_backoff,
            sleep_fn=self._sleep_fn,
        )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMClientError(
                redact_secrets(f"Gemini returned no candidates: {json.dumps(data)[:600]}", (self._api_key,))
            )
        cand = candidates[0]
        content_obj = cand.get("content") or {}
        raw_parts = copy.deepcopy(content_obj.get("parts") or [])

        visible_texts: List[str] = []
        tool_calls: List[ToolCallRequest] = []
        for idx, part in enumerate(raw_parts):
            if not isinstance(part, dict):
                continue
            if "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                fc_name = str(fc.get("name") or "")
                fc_args = fc.get("args")
                if not isinstance(fc_args, dict):
                    fc_args = {}
                fc_id = str(fc.get("id") or f"gemini_call_{idx}")
                tool_calls.append(ToolCallRequest(call_id=fc_id, name=fc_name, arguments=dict(fc_args)))
            elif "text" in part and isinstance(part["text"], str) and not part.get("thought"):
                visible_texts.append(part["text"])

        usage_meta = data.get("usageMetadata") or {}
        input_tokens = int(usage_meta.get("promptTokenCount") or 0)
        output_tokens = int(usage_meta.get("candidatesTokenCount") or 0)
        thinking_tokens = int(usage_meta.get("thoughtsTokenCount") or 0)
        raw_total = int(usage_meta.get("totalTokenCount") or 0)
        usage = LLMUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            total_tokens=max(raw_total, input_tokens + output_tokens + thinking_tokens),
        )

        provider_payload = {
            "provider": "gemini",
            "parts": raw_parts,
        }
        return LLMResponse(
            text="\n".join(visible_texts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            raw_provider_finish_reason=cand.get("finishReason"),
            latency_seconds=latency,
            provider_payload=provider_payload,
        )


# =============================================================================
# 2. OpenAI-Compatible REST Client (OpenAI / OpenRouter / DeepSeek / vLLM)
# =============================================================================


class OpenAICompatibleLLMClient(LLMClient):
    """OpenAI Chat Completions compatible client via ``httpx``."""

    provider = "openai"

    def __init__(
        self,
        model: str = "gpt-4.1",
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 120.0,
        max_retries: int = 4,
        base_backoff: float = 1.0,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise MissingAPIKeyError("Missing OpenAI API key: set OPENAI_API_KEY in environment.")
        resolved_url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        self.model = model
        self._api_key = resolved_key.strip()
        self._base_url = resolved_url.rstrip("/")
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._sleep_fn = sleep_fn
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def _serialize_tools(self, tools: Sequence[ToolDefinition]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for tool in tools:
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": compact_json_schema_optionals(tool.parameters_schema),
                    },
                }
            )
        return out

    def _serialize_messages(self, messages: Sequence[ChatMessage]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for msg in messages:
            if msg.role in ("system", "user"):
                out.append({"role": msg.role, "content": msg.content})
            elif msg.role == "assistant":
                if (
                    isinstance(msg.provider_payload, dict)
                    and msg.provider_payload.get("provider") == "openai"
                    and isinstance(msg.provider_payload.get("message"), dict)
                ):
                    raw_msg = msg.provider_payload["message"]
                    entry: Dict[str, Any] = {
                        "role": "assistant",
                        "content": raw_msg.get("content"),
                    }
                    if raw_msg.get("tool_calls"):
                        entry["tool_calls"] = copy.deepcopy(raw_msg["tool_calls"])
                    if raw_msg.get("reasoning_content") is not None:
                        entry["reasoning_content"] = raw_msg["reasoning_content"]
                    if raw_msg.get("reasoning_details") is not None:
                        entry["reasoning_details"] = copy.deepcopy(raw_msg["reasoning_details"])
                    out.append(entry)
                else:
                    entry = {"role": "assistant", "content": msg.content or None}
                    if msg.tool_calls:
                        entry["tool_calls"] = [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                },
                            }
                            for tc in msg.tool_calls
                        ]
                    out.append(entry)
            elif msg.role == "tool":
                tool_entry: Dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "call_0",
                    "content": msg.content,
                }
                if msg.tool_name:
                    tool_entry["name"] = msg.tool_name
                out.append(tool_entry)
        return out

    def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self._serialize_messages(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_output_tokens),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if tools:
            payload["tools"] = self._serialize_tools(tools)

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

        data, latency = _post_json_with_retries(
            self._client,
            url,
            headers=headers,
            payload=payload,
            secrets=(self._api_key,),
            max_retries=self._max_retries,
            base_backoff=self._base_backoff,
            sleep_fn=self._sleep_fn,
        )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMClientError(
                redact_secrets(f"OpenAI-compatible endpoint returned no choices: {json.dumps(data)[:600]}", (self._api_key,))
            )
        choice = choices[0]
        raw_msg = copy.deepcopy(choice.get("message") or {})
        text_content = raw_msg.get("content") or ""
        if not isinstance(text_content, str):
            text_content = json.dumps(text_content, ensure_ascii=False)

        tool_calls: List[ToolCallRequest] = []
        for idx, tc in enumerate(raw_msg.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            parsed_args: Dict[str, Any] = {}
            if isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                except ValueError:
                    parsed_args = {"_raw_arguments": raw_args}
            call_id = str(tc.get("id") or f"openai_call_{idx}")
            tool_calls.append(ToolCallRequest(call_id=call_id, name=fn_name, arguments=parsed_args))

        usage_raw = data.get("usage") or {}
        input_tokens = int(usage_raw.get("prompt_tokens") or 0)
        raw_completion = int(usage_raw.get("completion_tokens") or 0)
        comp_details = usage_raw.get("completion_tokens_details") or {}
        thinking_tokens = int(comp_details.get("reasoning_tokens") or usage_raw.get("reasoning_tokens") or 0)
        raw_total = int(usage_raw.get("total_tokens") or 0)

        # OpenAI standard API embeds reasoning_tokens inside completion_tokens;
        # avoid double-counting while still respecting gateways that report them disjointly.
        if thinking_tokens > 0 and raw_total > 0 and raw_total >= input_tokens + raw_completion + thinking_tokens:
            output_tokens = raw_completion
            total_tokens = raw_total
        elif thinking_tokens > 0 and raw_completion >= thinking_tokens:
            output_tokens = raw_completion - thinking_tokens
            total_tokens = max(raw_total, input_tokens + raw_completion)
        else:
            output_tokens = raw_completion
            total_tokens = max(raw_total, input_tokens + output_tokens + thinking_tokens)

        usage = LLMUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            total_tokens=total_tokens,
        )
        return LLMResponse(
            text=text_content.strip(),
            tool_calls=tool_calls,
            usage=usage,
            raw_provider_finish_reason=choice.get("finish_reason"),
            latency_seconds=latency,
            provider_payload={"provider": "openai", "message": raw_msg},
        )


# =============================================================================
# 3. Anthropic Messages REST Client
# =============================================================================


class AnthropicLLMClient(LLMClient):
    """Anthropic Messages API client via ``httpx``."""

    provider = "anthropic"

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        *,
        api_key: Optional[str] = None,
        base_url: str = "https://api.anthropic.com",
        anthropic_version: str = "2023-06-01",
        timeout: float = 120.0,
        max_retries: int = 4,
        base_backoff: float = 1.0,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise MissingAPIKeyError("Missing Anthropic API key: set ANTHROPIC_API_KEY in environment.")
        self.model = model
        self._api_key = resolved_key.strip()
        self._base_url = base_url.rstrip("/")
        self._anthropic_version = anthropic_version
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._sleep_fn = sleep_fn
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def _serialize_tools(self, tools: Sequence[ToolDefinition]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for tool in tools:
            schema = compact_json_schema_optionals(tool.parameters_schema)
            if "type" not in schema:
                schema["type"] = "object"
            out.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": schema,
                }
            )
        return out

    def _serialize_messages(self, messages: Sequence[ChatMessage]) -> Tuple[str, List[Dict[str, Any]]]:
        system_chunks: List[str] = []
        out: List[Dict[str, Any]] = []

        def _append_blocks(role: str, blocks: List[Dict[str, Any]]) -> None:
            if not blocks:
                return
            if out and out[-1]["role"] == role and isinstance(out[-1]["content"], list):
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": role, "content": list(blocks)})

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_chunks.append(msg.content)
            elif msg.role == "user":
                _append_blocks("user", [{"type": "text", "text": msg.content}])
            elif msg.role == "assistant":
                if (
                    isinstance(msg.provider_payload, dict)
                    and msg.provider_payload.get("provider") == "anthropic"
                    and isinstance(msg.provider_payload.get("content"), list)
                    and len(msg.provider_payload["content"]) > 0
                ):
                    _append_blocks("assistant", copy.deepcopy(msg.provider_payload["content"]))
                else:
                    blocks: List[Dict[str, Any]] = []
                    if msg.content:
                        blocks.append({"type": "text", "text": msg.content})
                    for tc in msg.tool_calls:
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc.call_id,
                                "name": tc.name,
                                "input": dict(tc.arguments),
                            }
                        )
                    _append_blocks("assistant", blocks)
            elif msg.role == "tool":
                _append_blocks(
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id or "toolu_0",
                            "content": msg.content,
                        }
                    ],
                )

        return "\n\n".join(system_chunks), out

    def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        del seed  # Anthropic Messages API does not accept a seed parameter
        system_prompt, serialized_msgs = self._serialize_messages(messages)
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(max_output_tokens),
            "temperature": float(temperature),
            "messages": serialized_msgs,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = self._serialize_tools(tools)

        url = f"{self._base_url}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": self._anthropic_version,
        }

        data, latency = _post_json_with_retries(
            self._client,
            url,
            headers=headers,
            payload=payload,
            secrets=(self._api_key,),
            max_retries=self._max_retries,
            base_backoff=self._base_backoff,
            sleep_fn=self._sleep_fn,
        )

        raw_blocks = copy.deepcopy(data.get("content") or [])
        texts: List[str] = []
        tool_calls: List[ToolCallRequest] = []
        for idx, block in enumerate(raw_blocks):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and isinstance(block.get("text"), str):
                texts.append(block["text"])
            elif btype == "tool_use":
                raw_input = block.get("input")
                tool_calls.append(
                    ToolCallRequest(
                        call_id=str(block.get("id") or f"anthropic_call_{idx}"),
                        name=str(block.get("name") or ""),
                        arguments=dict(raw_input) if isinstance(raw_input, dict) else {},
                    )
                )

        usage_raw = data.get("usage") or {}
        input_tokens = (
            int(usage_raw.get("input_tokens") or 0)
            + int(usage_raw.get("cache_creation_input_tokens") or 0)
            + int(usage_raw.get("cache_read_input_tokens") or 0)
        )
        raw_output = int(usage_raw.get("output_tokens") or 0)
        thinking_tokens = int(usage_raw.get("thinking_tokens") or 0)
        raw_total = int(usage_raw.get("total_tokens") or 0)
        if thinking_tokens > 0 and raw_total > 0 and raw_total >= input_tokens + raw_output + thinking_tokens:
            output_tokens = raw_output
            total_tokens = raw_total
        elif thinking_tokens > 0 and raw_output >= thinking_tokens and (raw_total == 0 or raw_total <= input_tokens + raw_output):
            output_tokens = raw_output - thinking_tokens
            total_tokens = max(raw_total, input_tokens + raw_output)
        else:
            output_tokens = raw_output
            total_tokens = max(raw_total, input_tokens + output_tokens + thinking_tokens)
        usage = LLMUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            total_tokens=total_tokens,
        )
        return LLMResponse(
            text="\n".join(texts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            raw_provider_finish_reason=data.get("stop_reason"),
            latency_seconds=latency,
            provider_payload={"provider": "anthropic", "content": raw_blocks},
        )


# =============================================================================
# 4. Deterministic Offline Mock Client (CI & Offline Dry-Runs)
# =============================================================================

MockHandler = Callable[[Sequence[ChatMessage], Sequence[ToolDefinition], Dict[str, Any]], LLMResponse]


def _default_offline_mock_handler(
    messages: Sequence[ChatMessage],
    tools: Sequence[ToolDefinition],
    ctx: Dict[str, Any],
) -> LLMResponse:
    """Deterministic zero-API offline handler that exercises real tools on dry-run tasks.

    Never inspects ``ground_truth``; actually invokes ``read_file``, ``run_python``,
    and (in ``A1``/``A2``) real MCP ``stdio`` tools (``cge_trace`` / ``cge_do``)
    and parses real tool outputs to emit structured JSON answers.
    """
    arm = str(ctx.get("arm", "A0"))
    task_id = str(ctx.get("task_id", "UNKNOWN"))
    tool_names = {t.name for t in tools}

    # Count tool turns already completed since the latest user prompt
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "user":
            last_user_idx = i
            break
    task_msgs = list(messages[last_user_idx + 1 :]) if last_user_idx >= 0 else []
    tool_results = [m for m in task_msgs if m.role == "tool"]
    step = len(tool_results)

    if task_id == "STOCK_Q2_PUB":
        if arm in ("A1", "A2") and "cge_trace" in tool_names:
            if step == 0:
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            call_id="mock_stock_a1_1",
                            name="cge_trace",
                            arguments={"source_path": ".:economic_order_quantity", "target_id": "cost"},
                        )
                    ],
                    usage=LLMUsage(input_tokens=420, output_tokens=45, thinking_tokens=120),
                    raw_provider_finish_reason="tool_calls",
                    latency_seconds=0.01,
                )
            if step == 1:
                py_code = (
                    "import json, math\n"
                    "from stockpyl.eoq import economic_order_quantity\n"
                    "K, h, d = 50.0, 2.0, 1000.0\n"
                    "eps = 1e-5\n"
                    "dc_dh = (economic_order_quantity(K, h + eps, d)[1] - economic_order_quantity(K, h - eps, d)[1]) / (2 * eps)\n"
                    "dc_dK = (economic_order_quantity(K + eps, h, d)[1] - economic_order_quantity(K - eps, h, d)[1]) / (2 * eps)\n"
                    "dc_dd = (economic_order_quantity(K, h, d + eps)[1] - economic_order_quantity(K, h, d - eps)[1]) / (2 * eps)\n"
                    "derivs = {'holding_cost': round(dc_dh, 6), 'fixed_cost': round(dc_dK, 6), 'demand_rate': round(dc_dd, 6)}\n"
                    "ranking = sorted(derivs, key=lambda k: abs(derivs[k]), reverse=True)\n"
                    "print(json.dumps({'ranking': ranking, 'total_derivatives': derivs}))\n"
                )
                return LLMResponse(
                    tool_calls=[ToolCallRequest(call_id="mock_stock_a1_2", name="run_python", arguments={"code": py_code})],
                    usage=LLMUsage(input_tokens=680, output_tokens=95, thinking_tokens=150),
                    raw_provider_finish_reason="tool_calls",
                    latency_seconds=0.01,
                )
            parsed_py = _extract_run_python_stdout_json(tool_results[-1].content)
            envelope = {
                "raw_answer": "Verified EOQ optimal cost sensitivities via cge_trace + stockpyl execution.",
                "parsed_output": parsed_py,
                "confidence_claim": "CERTAIN",
            }
            return LLMResponse(
                text=json.dumps(envelope, ensure_ascii=False),
                usage=LLMUsage(input_tokens=790, output_tokens=110, thinking_tokens=90),
                raw_provider_finish_reason="stop",
                latency_seconds=0.01,
            )
        # Arm A0: base tools only (read_file + run_python)
        if step == 0:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="mock_stock_a0_1",
                        name="read_file",
                        arguments={"path": "src/stockpyl/eoq.py", "start_line": 1, "end_line": 120},
                    )
                ],
                usage=LLMUsage(input_tokens=420, output_tokens=40, thinking_tokens=140),
                raw_provider_finish_reason="tool_calls",
                latency_seconds=0.01,
            )
        if step == 1:
            py_code = (
                "import json\n"
                "from stockpyl.eoq import economic_order_quantity\n"
                "K, h, d = 50.0, 2.0, 1000.0\n"
                "eps = 1e-5\n"
                "dc_dh = (economic_order_quantity(K, h + eps, d)[1] - economic_order_quantity(K, h - eps, d)[1]) / (2 * eps)\n"
                "dc_dK = (economic_order_quantity(K + eps, h, d)[1] - economic_order_quantity(K - eps, h, d)[1]) / (2 * eps)\n"
                "dc_dd = (economic_order_quantity(K, h, d + eps)[1] - economic_order_quantity(K, h, d - eps)[1]) / (2 * eps)\n"
                "derivs = {'holding_cost': round(dc_dh, 6), 'fixed_cost': round(dc_dK, 6), 'demand_rate': round(dc_dd, 6)}\n"
                "ranking = sorted(derivs, key=lambda k: abs(derivs[k]), reverse=True)\n"
                "print(json.dumps({'ranking': ranking, 'total_derivatives': derivs}))\n"
            )
            return LLMResponse(
                tool_calls=[ToolCallRequest(call_id="mock_stock_a0_2", name="run_python", arguments={"code": py_code})],
                usage=LLMUsage(input_tokens=960, output_tokens=115, thinking_tokens=220),
                raw_provider_finish_reason="tool_calls",
                latency_seconds=0.01,
            )
        parsed_py = _extract_run_python_stdout_json(tool_results[-1].content)
        envelope = {
            "raw_answer": "Computed EOQ optimal cost sensitivities using stockpyl.eoq.",
            "parsed_output": parsed_py,
            "confidence_claim": "CERTAIN",
        }
        return LLMResponse(
            text=json.dumps(envelope, ensure_ascii=False),
            usage=LLMUsage(input_tokens=1120, output_tokens=115, thinking_tokens=110),
            raw_provider_finish_reason="stop",
            latency_seconds=0.01,
        )

    if task_id == "FLUIDS_Q4_PUB":
        if arm in ("A1", "A2") and "cge_do" in tool_names:
            if step == 0:
                return LLMResponse(
                    tool_calls=[
                        ToolCallRequest(
                            call_id="mock_fluids_a1_1",
                            name="cge_do",
                            arguments={
                                "source_path": ".:one_phase_dP",
                                "interventions": {"m": 12.0},
                                "context": {
                                    "m": 12.0,
                                    "rho": 998.0,
                                    "mu": 0.001,
                                    "D": 0.1,
                                    "roughness": 0.0001,
                                    "L": 50.0,
                                },
                            },
                        )
                    ],
                    usage=LLMUsage(input_tokens=450, output_tokens=55, thinking_tokens=130),
                    raw_provider_finish_reason="tool_calls",
                    latency_seconds=0.01,
                )
            if step == 1:
                py_code = (
                    "import json, math\n"
                    "from fluids.friction import one_phase_dP\n"
                    "m, rho, D, L, fd = 12.0, 998.0, 0.1, 50.0, 0.035\n"
                    "v = m / (rho * (math.pi / 4.0) * D * D)\n"
                    "dp_do = fd * (L / D) * 0.5 * rho * v * v\n"
                    "print(json.dumps({'primary_value': round(dp_do, 6), 'dP': round(dp_do, 6)}))\n"
                )
                return LLMResponse(
                    tool_calls=[ToolCallRequest(call_id="mock_fluids_a1_2", name="run_python", arguments={"code": py_code})],
                    usage=LLMUsage(input_tokens=720, output_tokens=90, thinking_tokens=140),
                    raw_provider_finish_reason="tool_calls",
                    latency_seconds=0.01,
                )
            parsed_py = _extract_run_python_stdout_json(tool_results[-1].content)
            envelope = {
                "raw_answer": "Verified one_phase_dP causal intervention do(fd=0.035) via cge_do + Darcy-Weisbach calculation.",
                "parsed_output": parsed_py,
                "confidence_claim": "CERTAIN",
            }
            return LLMResponse(
                text=json.dumps(envelope, ensure_ascii=False),
                usage=LLMUsage(input_tokens=840, output_tokens=105, thinking_tokens=80),
                raw_provider_finish_reason="stop",
                latency_seconds=0.01,
            )
        # Arm A0: base tools only
        if step == 0:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="mock_fluids_a0_1",
                        name="list_dir",
                        arguments={"path": "fluids"},
                    )
                ],
                usage=LLMUsage(input_tokens=450, output_tokens=35, thinking_tokens=150),
                raw_provider_finish_reason="tool_calls",
                latency_seconds=0.01,
            )
        if step == 1:
            py_code = (
                "import json, math\n"
                "m, rho, D, L, fd = 12.0, 998.0, 0.1, 50.0, 0.035\n"
                "v = m / (rho * (math.pi / 4.0) * D * D)\n"
                "dp_do = fd * (L / D) * 0.5 * rho * v * v\n"
                "print(json.dumps({'primary_value': round(dp_do, 6), 'dP': round(dp_do, 6)}))\n"
            )
            return LLMResponse(
                tool_calls=[ToolCallRequest(call_id="mock_fluids_a0_2", name="run_python", arguments={"code": py_code})],
                usage=LLMUsage(input_tokens=990, output_tokens=100, thinking_tokens=200),
                raw_provider_finish_reason="tool_calls",
                latency_seconds=0.01,
            )
        parsed_py = _extract_run_python_stdout_json(tool_results[-1].content)
        envelope = {
            "raw_answer": "Computed counterfactual Darcy-Weisbach pressure drop for do(fd=0.035).",
            "parsed_output": parsed_py,
            "confidence_claim": "CERTAIN",
        }
        return LLMResponse(
            text=json.dumps(envelope, ensure_ascii=False),
            usage=LLMUsage(input_tokens=1150, output_tokens=110, thinking_tokens=100),
            raw_provider_finish_reason="stop",
            latency_seconds=0.01,
        )

    # Generic fallback for any other task in offline mock mode
    if step == 0 and "list_dir" in tool_names:
        return LLMResponse(
            tool_calls=[ToolCallRequest(call_id=f"mock_{task_id}_1", name="list_dir", arguments={"path": "."})],
            usage=LLMUsage(input_tokens=300, output_tokens=30, thinking_tokens=50),
            raw_provider_finish_reason="tool_calls",
            latency_seconds=0.005,
        )
    envelope = {
        "raw_answer": f"Offline mock completed inspection for {task_id} on arm {arm}.",
        "parsed_output": {"status": "UNSUPPORTED", "note": "offline_mock_fallback"},
        "confidence_claim": "LOW_CONFIDENCE",
    }
    return LLMResponse(
        text=json.dumps(envelope, ensure_ascii=False),
        usage=LLMUsage(input_tokens=400, output_tokens=60, thinking_tokens=40),
        raw_provider_finish_reason="stop",
        latency_seconds=0.005,
    )


def _extract_run_python_stdout_json(tool_content: str) -> Dict[str, Any]:
    try:
        outer = json.loads(tool_content)
        stdout = str(outer.get("stdout") or "").strip()
        if stdout:
            parsed = json.loads(stdout.splitlines()[-1])
            if isinstance(parsed, dict):
                return parsed
    except (ValueError, TypeError, AttributeError):
        pass
    return {"error": "failed_to_parse_python_stdout"}


class ScriptedMockLLMClient(LLMClient):
    """Deterministic offline LLM client driven by per-(arm, task_id) scripts or a callback."""

    provider = "mock"

    def __init__(
        self,
        model: str = "mock-deterministic-v1",
        *,
        script: Optional[Dict[Union[Tuple[str, str], str], Sequence[LLMResponse]]] = None,
        handler: Optional[MockHandler] = None,
    ) -> None:
        self.model = model
        self._script: Dict[Union[Tuple[str, str], str], List[LLMResponse]] = {
            k: list(v) for k, v in (script or {}).items()
        }
        self._handler: MockHandler = handler or _default_offline_mock_handler
        self._cursors: Dict[Tuple[str, str, int], int] = {}
        self._context: Dict[str, Any] = {}
        self.call_history: List[Dict[str, Any]] = []

    def set_task_context(self, **context: Any) -> None:
        self._context = dict(context)

    def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolDefinition],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        arm = str(self._context.get("arm", "A0"))
        task_id = str(self._context.get("task_id", ""))
        rep = int(self._context.get("rep", 1))
        self.call_history.append(
            {
                "arm": arm,
                "task_id": task_id,
                "rep": rep,
                "num_messages": len(messages),
                "tool_names": [t.name for t in tools],
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "seed": seed,
            }
        )

        script_key: Optional[Union[Tuple[str, str], str]] = None
        if (arm, task_id) in self._script:
            script_key = (arm, task_id)
        elif task_id in self._script:
            script_key = task_id

        if script_key is not None:
            cursor_key = (arm, task_id, rep)
            idx = self._cursors.get(cursor_key, 0)
            seq = self._script[script_key]
            self._cursors[cursor_key] = idx + 1
            chosen = seq[idx] if idx < len(seq) else seq[-1]
            return copy.deepcopy(chosen)

        return self._handler(messages, tools, dict(self._context))


def create_llm_client(
    provider: str,
    model: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 120.0,
    max_retries: int = 4,
    thinking_budget: Optional[int] = None,
    transport: Optional[httpx.BaseTransport] = None,
) -> LLMClient:
    """Factory instantiating the requested LLM backend."""
    prov = provider.strip().lower()
    if prov == "mock":
        return ScriptedMockLLMClient(model=model or "mock-deterministic-v1")
    if prov == "gemini":
        return GeminiLLMClient(
            model=model or "gemini-2.5-pro",
            api_key=api_key,
            base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
            timeout=timeout,
            max_retries=max_retries,
            thinking_budget=thinking_budget,
            transport=transport,
        )
    if prov == "openai":
        return OpenAICompatibleLLMClient(
            model=model or "gpt-4.1",
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            transport=transport,
        )
    if prov == "anthropic":
        return AnthropicLLMClient(
            model=model or "claude-sonnet-4-20250514",
            api_key=api_key,
            base_url=base_url or "https://api.anthropic.com",
            timeout=timeout,
            max_retries=max_retries,
            transport=transport,
        )
    raise ValueError(f"Unsupported LLM provider {provider!r}. Expected one of: mock, gemini, openai, anthropic.")
