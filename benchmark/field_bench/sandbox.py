"""Isolated temporary workspace, base code toolbox, and real MCP stdio bridge (docs/07 Phase F3).

Enforces strict structural isolation between experimental arms:
- ``A0`` (Status Quo): exposes strictly ``{"list_dir", "read_file", "run_python"}``
  against a disposable copy of ``benchmark/field_bench/repos/<repo_id>/`` with
  ZERO physical or logical connection to ``cge.mcp`` and ZERO access to ``cge/``.
- ``A1`` (ActorDB Zero-Config MCP): exposes the exact same 3 base tools plus the
  official MCP tools dynamically discovered over a real OS ``stdio`` subprocess
  running ``python -B -m cge.mcp --source <temp_repo> --transport stdio --no-auto-discovery``.
- ``A2`` (Optional Governed MCP): identical to ``A1`` after copying a blind-authored
  ``actordb.yaml`` overlay into the disposable repository copy prior to MCP startup.

Security & anti-contamination invariants:
- Frozen snapshots under ``benchmark/field_bench/repos/`` are never mutated and
  never receive ``__pycache__`` / ``.pyc`` files.
- Path traversal (``..``), external absolute paths, symlinks escaping the
  workspace, ``adapter://`` URIs, and multiline inline ``source_path`` values
  are rejected with ``SECURITY_SANDBOX_VIOLATION``.
- All subprocess environments strip ``*_KEY``, ``*_TOKEN``, ``*_SECRET``, and
  explicit provider credentials.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import copy
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Never write .pyc into frozen repositories or temporary copies.
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.field_bench.corpus_registry import FROZEN_CORPUS_BY_ID, FrozenRepoSpec  # noqa: E402
from benchmark.field_bench.llm_clients import ToolDefinition  # noqa: E402

__all__ = [
    "BASE_TOOL_NAMES",
    "REPOS_ROOT",
    "SECURITY_SANDBOX_VIOLATION",
    "ArmSessionToolbox",
    "BaseCodeToolbox",
    "IsolatedRepoWorkspace",
    "MCPStdioBridge",
    "SandboxSecurityError",
    "build_sanitized_env",
    "resolve_jailed_mcp_source_path",
    "resolve_workspace_path",
]

REPOS_ROOT = Path(__file__).resolve().parent / "repos"
SECURITY_SANDBOX_VIOLATION = "SECURITY_SANDBOX_VIOLATION"
BASE_TOOL_NAMES: Tuple[str, ...] = ("list_dir", "read_file", "run_python")

_SUBMODEL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?")
_DOTTED_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_SINGLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")
_NON_SYMBOL_FILE_EXTS = frozenset(
    {"py", "pyc", "pyo", "json", "yaml", "yml", "toml", "cfg", "ini", "md", "csv", "txt"}
)

_EXPLICIT_SECRET_ENV_VARS = frozenset(
    {
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "DEEPSEEK_API_KEY",
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    }
)

_SECRET_ENV_SUFFIXES: Tuple[str, ...] = (
    "_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "_CREDENTIALS",
)

_SECRET_ENV_SUBSTRINGS: Tuple[str, ...] = (
    "API_KEY",
    "ACCESS_TOKEN",
    "AUTH_TOKEN",
    "PRIVATE_KEY",
    "CLIENT_SECRET",
)

# Built-in CGE adapter IDs that must never be reached from an isolated external-repo sandbox
_DISALLOWED_ADAPTER_IDS = frozenset(
    {
        "supplychainpy_mini",
        "economic_dispatch",
        "loan_tax_engine",
        "quantecon_cournot_solow",
        "epidemiology_seir",
        "golden_case",
    }
)


class SandboxSecurityError(ValueError):
    """Raised when a tool argument attempts to escape the isolated workspace."""

    def __init__(self, message: str, error_code: str = SECURITY_SANDBOX_VIOLATION) -> None:
        super().__init__(message)
        self.error_code = error_code


def _is_sensitive_env_name(name: str) -> bool:
    upper = name.upper()
    if upper in _EXPLICIT_SECRET_ENV_VARS:
        return True
    if any(upper.endswith(suffix) for suffix in _SECRET_ENV_SUFFIXES):
        return True
    return any(sub in upper for sub in _SECRET_ENV_SUBSTRINGS)


def build_sanitized_env(
    *,
    pythonpath: Optional[str] = None,
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Builds a subprocess environment stripped of API keys, tokens, and leaked PYTHONPATH."""
    source_env = dict(os.environ if base_env is None else base_env)
    cleaned: Dict[str, str] = {}
    for k, v in source_env.items():
        if _is_sensitive_env_name(k):
            continue
        if k.upper() in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE"):
            continue
        cleaned[k] = v

    cleaned["PYTHONDONTWRITEBYTECODE"] = "1"
    cleaned["PYTHONIOENCODING"] = "utf-8"
    if pythonpath is not None:
        cleaned["PYTHONPATH"] = pythonpath
    return cleaned


def _force_remove_readonly(func: Any, path: str, exc_info: Any) -> None:
    del exc_info
    with contextlib.suppress(OSError):
        os.chmod(path, stat.S_IWRITE)
        func(path)


def _is_windows_drive_relative(raw_path: str) -> bool:
    # Matches "C:foo" (drive letter without leading separator after colon)
    return len(raw_path) >= 2 and raw_path[0].isalpha() and raw_path[1] == ":" and (
        len(raw_path) == 2 or raw_path[2] not in ("/", "\\")
    )


def resolve_workspace_path(workspace_root: Path, user_path: str) -> Path:
    """Resolves ``user_path`` strictly inside ``workspace_root``, blocking all escapes."""
    if not isinstance(user_path, str):
        raise SandboxSecurityError("Path must be a string.")
    if "\x00" in user_path or "\n" in user_path or "\r" in user_path:
        raise SandboxSecurityError("Path contains disallowed control characters.")

    raw = user_path.strip()
    if raw == "":
        raw = "."

    if raw.startswith("\\\\") or raw.startswith("//") or _is_windows_drive_relative(raw):
        raise SandboxSecurityError(f"External UNC or drive-relative path is forbidden: {user_path!r}")

    root_resolved = workspace_root.resolve()
    candidate_raw = Path(raw)
    joined = candidate_raw if candidate_raw.is_absolute() else (root_resolved / candidate_raw)

    # Check lexical normalization and physical symlink resolution against root_resolved
    try:
        resolved = joined.resolve(strict=False)
    except OSError as exc:
        raise SandboxSecurityError(f"Failed to resolve path {user_path!r}: {exc}") from exc

    if not resolved.is_relative_to(root_resolved):
        raise SandboxSecurityError(
            f"Path {user_path!r} resolves outside the isolated workspace root."
        )

    # Also verify no intermediate symlink component jumps outside root_resolved
    check_path = joined
    if check_path.is_symlink():
        target = check_path.resolve(strict=False)
        if not target.is_relative_to(root_resolved):
            raise SandboxSecurityError(f"Symlink {user_path!r} points outside the isolated workspace root.")

    return resolved


def resolve_jailed_mcp_source_path(workspace_root: Path, source_path: Optional[str]) -> Optional[str]:
    """Normalizes and jails an MCP ``source_path`` argument inside ``workspace_root``.

    - Resolves relative paths such as ``"."``, ``".:func"``,
      ``"amortization/amount.py:calculate_amortization_amount"``, or
      ``"src/episia/stats/contingency.py:Table2x2.risk_ratio"`` to absolute
      paths strictly inside ``workspace_root`` (avoiding the ``len(left) < 2``
      edge case in ``engine.py`` for ``".:fn"``).
    - Preserves ``generic://`` prefix when targeting a jailed workspace path.
    - Rejects ``adapter://``, other URI schemes, multiline inline code, bare
      internal adapter IDs, symlinks, and any path escaping ``workspace_root``
      with ``SandboxSecurityError(SECURITY_SANDBOX_VIOLATION)``.
    """
    if source_path is None:
        return None
    if not isinstance(source_path, str):
        raise SandboxSecurityError("MCP source_path must be a string or null.")

    raw = source_path.strip()
    if "\x00" in raw or "\n" in raw or "\r" in raw:
        raise SandboxSecurityError("Multiline or control-character MCP source_path is disallowed inside sandbox.")

    root_resolved = workspace_root.resolve()
    if raw == "":
        return str(root_resolved)

    has_generic = False
    body = raw
    lower_raw = raw.lower()
    if lower_raw.startswith("adapter://"):
        raise SandboxSecurityError("URI scheme 'adapter://' is forbidden inside isolated benchmark sandbox.")
    if lower_raw.startswith("generic://"):
        has_generic = True
        body = raw[len("generic://") :].strip()
        if not body:
            raise SandboxSecurityError("URI 'generic://' is missing a workspace path.")
    elif _URI_SCHEME_RE.match(raw):
        raise SandboxSecurityError(f"External URI scheme in source_path is forbidden: {source_path!r}")

    # Split optional :submodel suffix without breaking Windows drive letters (e.g. C:\...)
    path_part = body
    submodel: Optional[str] = None
    if body.startswith(":") and _SUBMODEL_RE.fullmatch(body[1:].strip()):
        path_part = "."
        submodel = body[1:].strip()
    elif ":" in body:
        left, right = body.rsplit(":", 1)
        left_clean = left.strip()
        right_clean = right.strip()
        is_drive_prefix = len(left_clean) == 1 and left_clean.isalpha()
        if left_clean and not is_drive_prefix and _SUBMODEL_RE.fullmatch(right_clean):
            path_part = left_clean
            submodel = right_clean

    # Reject internal adapter IDs unless an actual file/dir of that name exists inside the workspace
    norm_id = path_part.strip("/\\")
    if norm_id in _DISALLOWED_ADAPTER_IDS and not (root_resolved / norm_id).exists():
        raise SandboxSecurityError(
            f"Internal adapter identifier {norm_id!r} is forbidden inside isolated benchmark sandbox."
        )

    resolved_path = resolve_workspace_path(root_resolved, path_part)
    if (
        not resolved_path.exists()
        and "/" not in path_part
        and "\\" not in path_part
        and not path_part.startswith(".")
    ):
        def _probe_jailed_module_parts(parts_seq: Sequence[str]) -> Optional[Path]:
            if not parts_seq:
                return None
            if parts_seq[0] in _DISALLOWED_ADAPTER_IDS and not (root_resolved / parts_seq[0]).exists():
                return None
            candidates = (
                root_resolved.joinpath(*parts_seq).with_suffix(".py"),
                root_resolved.joinpath("src", *parts_seq).with_suffix(".py"),
                root_resolved.joinpath(*parts_seq, "__init__.py"),
                root_resolved.joinpath("src", *parts_seq, "__init__.py"),
            )
            for cand in candidates:
                if cand.is_file():
                    return resolve_workspace_path(root_resolved, str(cand))
            return None

        if _DOTTED_MODULE_RE.fullmatch(path_part):
            parts = path_part.split(".")
            direct_mod = _probe_jailed_module_parts(parts)
            if direct_mod is not None:
                resolved_path = direct_mod
            elif submodel is None and parts[-1].lower() not in _NON_SYMBOL_FILE_EXTS:
                for suffix_len in (1, 2):
                    if len(parts) - suffix_len >= 1:
                        pref_parts = parts[: len(parts) - suffix_len]
                        sym_cand = ".".join(parts[len(parts) - suffix_len :])
                        mod_cand = _probe_jailed_module_parts(pref_parts)
                        if mod_cand is not None and _SUBMODEL_RE.fullmatch(sym_cand):
                            resolved_path = mod_cand
                            submodel = sym_cand
                            break
        elif (
            submodel is not None
            and _SINGLE_IDENT_RE.fullmatch(path_part)
            and path_part not in _DISALLOWED_ADAPTER_IDS
        ):
            if (root_resolved / "src" / path_part / "__init__.py").is_file():
                resolved_path = root_resolved
            else:
                single_mod = _probe_jailed_module_parts([path_part])
                if single_mod is not None:
                    resolved_path = single_mod
    elif (
        submodel is not None
        and _SINGLE_IDENT_RE.fullmatch(path_part)
        and path_part not in _DISALLOWED_ADAPTER_IDS
        and resolved_path.is_dir()
        and resolved_path == (root_resolved / path_part).resolve()
        and (resolved_path / "__init__.py").is_file()
        and any(
            (root_resolved / mf).is_file()
            for mf in ("pyproject.toml", "setup.py", "setup.cfg", "actordb.yaml", "actordb.yml", "actordb.json")
        )
    ):
        resolved_path = root_resolved

    formatted = str(resolved_path)
    if submodel is not None:
        formatted = f"{formatted}:{submodel}"
    if has_generic:
        formatted = f"generic://{formatted}"
    return formatted


class IsolatedRepoWorkspace:
    """Context manager creating a disposable isolated copy of a frozen OSS repository."""

    def __init__(
        self,
        repo_spec: FrozenRepoSpec | str,
        *,
        repos_root: Path = REPOS_ROOT,
        arm: str = "A0",
        governed_overlays_dir: Optional[Path] = None,
        temp_base_dir: Optional[Path] = None,
    ) -> None:
        if isinstance(repo_spec, str):
            if repo_spec not in FROZEN_CORPUS_BY_ID:
                raise KeyError(f"Unknown frozen repo_id {repo_spec!r}")
            self.repo_spec = FROZEN_CORPUS_BY_ID[repo_spec]
        else:
            self.repo_spec = repo_spec

        self.repos_root = Path(repos_root)
        self.arm = arm.upper()
        self.governed_overlays_dir = Path(governed_overlays_dir) if governed_overlays_dir is not None else None
        self.temp_base_dir = Path(temp_base_dir) if temp_base_dir is not None else None

        self._outer_dir: Optional[Path] = None
        self.workspace_root: Optional[Path] = None
        self.scratch_dir: Optional[Path] = None
        self.overlay_path: Optional[Path] = None

    def __enter__(self) -> IsolatedRepoWorkspace:
        src_dir = self.repos_root / self.repo_spec.pkg_id
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Frozen repository directory not found: {src_dir}")

        if self.temp_base_dir is not None:
            self.temp_base_dir.mkdir(parents=True, exist_ok=True)
        outer = Path(
            tempfile.mkdtemp(
                prefix=f"fb_{self.arm.lower()}_{self.repo_spec.pkg_id}_",
                dir=str(self.temp_base_dir) if self.temp_base_dir is not None else None,
            )
        )
        self._outer_dir = outer
        ws = outer / self.repo_spec.pkg_id
        scratch = outer / "_scratch"
        scratch.mkdir(parents=True, exist_ok=True)

        shutil.copytree(
            src_dir,
            ws,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )

        if self.arm == "A2":
            if self.governed_overlays_dir is None:
                self.cleanup()
                raise ValueError("Arm A2 requires --governed-overlays-dir to provide actordb.yaml overlays.")
            pkg_overlay_dir = self.governed_overlays_dir / self.repo_spec.pkg_id
            found_overlay: Optional[Path] = None
            for candidate_name in ("actordb.yaml", "actordb.yml", "actordb.json"):
                cand = pkg_overlay_dir / candidate_name
                if cand.is_file():
                    found_overlay = cand
                    break
            if found_overlay is None:
                self.cleanup()
                raise FileNotFoundError(
                    f"Missing governed overlay (actordb.yaml/yml/json) for {self.repo_spec.pkg_id!r} "
                    f"in {pkg_overlay_dir}"
                )
            dest_overlay = ws / found_overlay.name
            shutil.copy2(found_overlay, dest_overlay)
            self.overlay_path = dest_overlay

        self.workspace_root = ws.resolve()
        self.scratch_dir = scratch.resolve()
        return self

    def cleanup(self) -> None:
        if self._outer_dir is not None and self._outer_dir.exists():
            shutil.rmtree(self._outer_dir, onerror=_force_remove_readonly)
        self._outer_dir = None
        self.workspace_root = None
        self.scratch_dir = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()


class BaseCodeToolbox:
    """Symmetric base toolbox exposed identically to A0, A1, and A2.

    Provides strictly 3 tools: ``list_dir``, ``read_file``, and ``run_python``.
    """

    MAX_LIST_ENTRIES = 250
    MAX_READ_LINES = 300
    MAX_READ_CHARS = 24_000
    MAX_PYTHON_STREAM_CHARS = 12_000

    def __init__(
        self,
        workspace_root: Path,
        repo_spec: FrozenRepoSpec,
        *,
        scratch_dir: Optional[Path] = None,
        tool_timeout: float = 25.0,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.repo_spec = repo_spec
        self._owns_scratch = scratch_dir is None
        if scratch_dir is None:
            self.scratch_dir = Path(tempfile.mkdtemp(prefix="fb_scratch_")).resolve()
        else:
            self.scratch_dir = scratch_dir.resolve()
            self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.tool_timeout = float(tool_timeout)
        self._script_counter = 0
        self._isolation_dir = self._ensure_python_isolation_hook()

    def _ensure_python_isolation_hook(self) -> Path:
        """Creates a scratch-only ``sitecustomize.py`` blocking ``cge``/``benchmark`` imports.

        Protects ``run_python`` isolation even in environments (such as CI) where
        ``pip install -e ".[dev]"`` has installed an editable ``cge`` finder into
        ``site-packages``.
        """
        iso_dir = self.scratch_dir / "_isolation"
        iso_dir.mkdir(parents=True, exist_ok=True)
        sitecustomize_path = iso_dir / "sitecustomize.py"
        if not sitecustomize_path.exists():
            sitecustomize_path.write_text(
                "import os, pathlib, sys\n"
                "_blocked_roots = {'cge', 'benchmark'}\n"
                "_iso = os.environ.pop('_FB_ISOLATION_DIR', None)\n"
                "_repo = os.environ.pop('_FB_BLOCKED_REPO_ROOT', None)\n"
                "_drop = set()\n"
                "for _p in (_iso, _repo):\n"
                "    if _p:\n"
                "        try:\n"
                "            _drop.add(str(pathlib.Path(_p).resolve()))\n"
                "        except OSError:\n"
                "            _drop.add(_p)\n"
                "if _drop:\n"
                "    _new_path = []\n"
                "    for _entry in sys.path:\n"
                "        try:\n"
                "            _res = str(pathlib.Path(_entry).resolve()) if _entry else ''\n"
                "        except OSError:\n"
                "            _res = _entry\n"
                "        if _entry in _drop or _res in _drop:\n"
                "            continue\n"
                "        _new_path.append(_entry)\n"
                "    sys.path[:] = _new_path\n"
                "for _mod in list(sys.modules):\n"
                "    if _mod.split('.', 1)[0] in _blocked_roots:\n"
                "        sys.modules.pop(_mod, None)\n"
                "class _FieldBenchImportBlocker:\n"
                "    def find_spec(self, fullname, path=None, target=None):\n"
                "        if fullname.split('.', 1)[0] in _blocked_roots:\n"
                "            raise ModuleNotFoundError(\n"
                "                f\"No module named '{fullname}' (blocked in isolated benchmark sandbox)\"\n"
                "            )\n"
                "        return None\n"
                "sys.meta_path.insert(0, _FieldBenchImportBlocker())\n",
                encoding="utf-8",
            )
        return iso_dir

    def close(self) -> None:
        if self._owns_scratch and self.scratch_dir.exists():
            shutil.rmtree(self.scratch_dir, onerror=_force_remove_readonly)

    def get_tool_definitions(self) -> List[ToolDefinition]:
        return [
            ToolDefinition(
                name="list_dir",
                description=(
                    "List files and subdirectories inside the isolated repository workspace. "
                    "Use relative paths such as '.' or 'src'."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative directory path inside the repository (default '.').",
                        }
                    },
                },
            ),
            ToolDefinition(
                name="read_file",
                description=(
                    "Read a UTF-8 text file inside the isolated repository workspace with line numbers "
                    "(up to 300 lines / 24 KB per call)."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative file path inside the repository.",
                        },
                        "start_line": {
                            "type": "integer",
                            "description": "1-based starting line number (default 1).",
                        },
                        "end_line": {
                            "type": "integer",
                            "description": "1-based inclusive ending line number (default 250, max span 300 lines).",
                        },
                    },
                    "required": ["path"],
                },
            ),
            ToolDefinition(
                name="run_python",
                description=(
                    "Execute a Python snippet inside the isolated repository workspace with the target "
                    "package on PYTHONPATH, a sanitized environment, and a strict execution timeout."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python source code to execute.",
                        }
                    },
                    "required": ["code"],
                },
            ),
        ]

    def list_dir(self, path: str = ".") -> Dict[str, Any]:
        try:
            target = resolve_workspace_path(self.workspace_root, path)
        except SandboxSecurityError as exc:
            return {"status": "ERROR", "error_code": exc.error_code, "message": str(exc)}

        if not target.exists():
            return {"status": "ERROR", "error_code": "PATH_NOT_FOUND", "message": f"Directory not found: {path!r}"}
        if not target.is_dir():
            return {"status": "ERROR", "error_code": "NOT_A_DIRECTORY", "message": f"Path is not a directory: {path!r}"}

        entries: List[Dict[str, Any]] = []
        children = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        truncated = False
        for child in children:
            if child.name == "__pycache__" or child.suffix in (".pyc", ".pyo"):
                continue
            if len(entries) >= self.MAX_LIST_ENTRIES:
                truncated = True
                break
            entry: Dict[str, Any] = {
                "name": child.name,
                "type": "dir" if child.is_dir() else "file",
            }
            if child.is_file():
                with contextlib.suppress(OSError):
                    entry["size_bytes"] = child.stat().st_size
            entries.append(entry)

        rel = target.relative_to(self.workspace_root).as_posix()
        return {
            "status": "OK",
            "path": "." if rel == "" else rel,
            "entries": entries,
            "truncated": truncated,
        }

    def read_file(self, path: str, start_line: int = 1, end_line: int = 250) -> Dict[str, Any]:
        try:
            target = resolve_workspace_path(self.workspace_root, path)
        except SandboxSecurityError as exc:
            return {"status": "ERROR", "error_code": exc.error_code, "message": str(exc)}

        if not target.exists():
            return {"status": "ERROR", "error_code": "FILE_NOT_FOUND", "message": f"File not found: {path!r}"}
        if not target.is_file():
            return {"status": "ERROR", "error_code": "NOT_A_FILE", "message": f"Path is not a file: {path!r}"}

        if isinstance(start_line, bool) or isinstance(end_line, bool):
            return {"status": "ERROR", "error_code": "INVALID_ARGUMENTS", "message": "start_line/end_line must be integers."}
        try:
            s_line = max(1, int(start_line))
            e_line = max(s_line, int(end_line))
        except (TypeError, ValueError):
            return {"status": "ERROR", "error_code": "INVALID_ARGUMENTS", "message": "start_line/end_line must be integers."}

        if e_line - s_line + 1 > self.MAX_READ_LINES:
            e_line = s_line + self.MAX_READ_LINES - 1

        try:
            raw_text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return {"status": "ERROR", "error_code": "READ_ERROR", "message": str(exc)}

        all_lines = raw_text.splitlines()
        total_lines = len(all_lines)
        sliced = all_lines[s_line - 1 : e_line]

        rendered_lines: List[str] = []
        char_budget = self.MAX_READ_CHARS
        truncated = e_line < total_lines
        actual_end = s_line - 1
        for offset, line in enumerate(sliced):
            lineno = s_line + offset
            formatted = f"{lineno}: {line}"
            if len(formatted) + 1 > char_budget:
                truncated = True
                if not rendered_lines and char_budget > 0:
                    rendered_lines.append(formatted[:char_budget])
                    actual_end = lineno
                break
            rendered_lines.append(formatted)
            char_budget -= len(formatted) + 1
            actual_end = lineno

        rel = target.relative_to(self.workspace_root).as_posix()
        return {
            "status": "OK",
            "path": rel,
            "start_line": s_line,
            "end_line": max(s_line, actual_end) if rendered_lines else s_line,
            "total_lines": total_lines,
            "truncated": truncated,
            "content": "\n".join(rendered_lines),
        }

    def run_python(self, code: str) -> Dict[str, Any]:
        if not isinstance(code, str) or not code.strip():
            return {"status": "ERROR", "error_code": "INVALID_ARGUMENTS", "message": "code must be a non-empty string."}

        self._script_counter += 1
        script_path = self.scratch_dir / f"snippet_{self._script_counter}.py"
        script_path.write_text(code, encoding="utf-8")

        import_root = (self.workspace_root / self.repo_spec.import_root).resolve()
        isolated_pythonpath = f"{self._isolation_dir}{os.pathsep}{import_root}"
        env = build_sanitized_env(pythonpath=isolated_pythonpath)
        env["_FB_ISOLATION_DIR"] = str(self._isolation_dir)
        env["_FB_BLOCKED_REPO_ROOT"] = str(REPO_ROOT.resolve())

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(script_path)],
                cwd=str(self.workspace_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.tool_timeout,
                check=False,
            )
            elapsed = round(time.perf_counter() - t0, 4)
            stdout_raw = proc.stdout or ""
            stderr_raw = proc.stderr or ""
            stdout_trunc = len(stdout_raw) > self.MAX_PYTHON_STREAM_CHARS
            stderr_trunc = len(stderr_raw) > self.MAX_PYTHON_STREAM_CHARS
            return {
                "status": "OK" if proc.returncode == 0 else "ERROR",
                "returncode": int(proc.returncode),
                "timed_out": False,
                "stdout": stdout_raw[: self.MAX_PYTHON_STREAM_CHARS],
                "stderr": stderr_raw[: self.MAX_PYTHON_STREAM_CHARS],
                "stdout_truncated": stdout_trunc,
                "stderr_truncated": stderr_trunc,
                "elapsed_seconds": elapsed,
            }
        except subprocess.TimeoutExpired as exc:
            elapsed = round(time.perf_counter() - t0, 4)
            stdout_raw = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr_raw = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return {
                "status": "TIMEOUT",
                "error_code": "PYTHON_EXECUTION_TIMEOUT",
                "returncode": None,
                "timed_out": True,
                "stdout": stdout_raw[: self.MAX_PYTHON_STREAM_CHARS],
                "stderr": stderr_raw[: self.MAX_PYTHON_STREAM_CHARS],
                "stdout_truncated": len(stdout_raw) > self.MAX_PYTHON_STREAM_CHARS,
                "stderr_truncated": len(stderr_raw) > self.MAX_PYTHON_STREAM_CHARS,
                "elapsed_seconds": elapsed,
                "message": f"Python execution exceeded timeout ({self.tool_timeout}s).",
            }

    def execute_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "list_dir":
            raw_path = args.get("path")
            if raw_path is None:
                path_arg = "."
            elif isinstance(raw_path, str):
                path_arg = raw_path
            else:
                return {"status": "ERROR", "error_code": "INVALID_ARGUMENTS", "message": "path must be a string."}
            return self.list_dir(path=path_arg)
        if name == "read_file":
            raw_path = args.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                return {"status": "ERROR", "error_code": "INVALID_ARGUMENTS", "message": "Missing required string 'path'."}
            raw_start = args.get("start_line")
            raw_end = args.get("end_line")
            return self.read_file(
                path=raw_path,
                start_line=1 if raw_start is None else raw_start,
                end_line=250 if raw_end is None else raw_end,
            )
        if name == "run_python":
            return self.run_python(code=args.get("code"))  # type: ignore[arg-type]
        return {
            "status": "ERROR",
            "error_code": "TOOL_NOT_AVAILABLE_IN_ARM",
            "message": f"Tool {name!r} is not available in BaseCodeToolbox.",
        }


def _extract_mcp_call_payload(call_result: Any) -> Dict[str, Any]:
    """Extracts a JSON dictionary from ``ClientSession.call_tool`` result."""
    is_err = bool(getattr(call_result, "isError", False))
    sc = getattr(call_result, "structuredContent", None)
    if isinstance(sc, dict) and sc:
        if "result" in sc and isinstance(sc["result"], dict):
            payload = dict(sc["result"])
        else:
            payload = dict(sc)
        if is_err and "status" not in payload:
            payload["status"] = "ERROR"
        return payload

    content = getattr(call_result, "content", None) or []
    texts: List[str] = []
    for item in content:
        text_val = getattr(item, "text", None)
        if isinstance(text_val, str):
            texts.append(text_val)
    joined = "\n".join(texts).strip()
    if joined:
        try:
            loaded = json.loads(joined)
            if isinstance(loaded, dict):
                if is_err and "status" not in loaded:
                    loaded["status"] = "ERROR"
                return loaded
            return {"status": "ERROR" if is_err else "OK", "result": loaded}
        except ValueError:
            return {"status": "ERROR" if is_err else "OK", "text": joined}
    return {"status": "ERROR" if is_err else "OK", "message": "Empty MCP response"}


def _sanitize_for_strict_json(value: Any) -> Any:
    """Recursively converts non-finite floats (NaN/Inf) to None for RFC-8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_for_strict_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in value]
    return value


def _truncate_json_payload(payload: Dict[str, Any], max_chars: int) -> str:
    """Serializes ``payload`` to strict RFC-8259 JSON strictly bounded by ``max_chars``."""
    clean = _sanitize_for_strict_json(payload)
    serialized = json.dumps(clean, ensure_ascii=False, allow_nan=False, default=str)
    if len(serialized) <= max_chars:
        return serialized

    target_limit = max(256, int(max_chars))
    base_wrapper = {
        "status": clean.get("status", "OK") if isinstance(clean, dict) else "OK",
        "truncated": True,
        "original_chars": len(serialized),
        "max_chars": target_limit,
        "preview": "",
    }
    overhead = len(json.dumps(base_wrapper, ensure_ascii=False, allow_nan=False))
    budget = max(0, target_limit - overhead)

    # Binary-search preview length so JSON string escaping never pushes output above target_limit
    lo, hi = 0, min(len(serialized), budget)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = dict(base_wrapper, preview=serialized[:mid])
        encoded = json.dumps(candidate, ensure_ascii=False, allow_nan=False)
        if len(encoded) <= target_limit:
            best = encoded
            lo = mid + 1
        else:
            hi = mid - 1
    return best or json.dumps(base_wrapper, ensure_ascii=False, allow_nan=False)


class MCPStdioBridge:
    """Persistent session-long real MCP ``stdio`` client bridge (A1/A2 ONLY, never A0).

    Spawns ``python -B -m cge.mcp --source <workspace_root> --transport stdio --no-auto-discovery``
    on a dedicated background asyncio thread so ``stdio_client`` and ``ClientSession``
    enter and exit inside the exact same task across all turns of a session.
    """

    def __init__(
        self,
        workspace_root: Path,
        *,
        scratch_dir: Optional[Path] = None,
        allowed_tools: Optional[Iterable[str]] = None,
        mcp_timeout: float = 45.0,
        startup_timeout: float = 30.0,
        max_tool_output_chars: int = 16_000,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.scratch_dir = scratch_dir.resolve() if scratch_dir is not None else None
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.mcp_timeout = float(mcp_timeout)
        self.startup_timeout = float(startup_timeout)
        self.max_tool_output_chars = int(max_tool_output_chars)

        self.tools: List[ToolDefinition] = []
        self.server_instructions: str = ""
        self._tool_names: set[str] = set()

        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._req_queue: Optional[asyncio.Queue[Any]] = None
        self._ready_event = threading.Event()
        self._startup_error: Optional[BaseException] = None
        self._closed = False
        self._errlog_path: Optional[Path] = None

    def _run_background_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._lifecycle())
        except BaseException as exc:  # pragma: no cover - defensive handoff
            if not self._ready_event.is_set():
                self._startup_error = exc
                self._ready_event.set()
        finally:
            with contextlib.suppress(Exception):
                loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()
            self._loop = None

    async def _lifecycle(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._req_queue = asyncio.Queue()
        sanitized_env = build_sanitized_env(pythonpath=str(REPO_ROOT))
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-B",
                "-m",
                "cge.mcp",
                "--source",
                str(self.workspace_root),
                "--transport",
                "stdio",
                "--no-auto-discovery",
            ],
            cwd=str(self.workspace_root),
            env=sanitized_env,
        )

        with contextlib.ExitStack() as stack:
            try:
                if self.scratch_dir is not None:
                    self.scratch_dir.mkdir(parents=True, exist_ok=True)
                    self._errlog_path = self.scratch_dir / "mcp_server.stderr.log"
                    errlog_fh = stack.enter_context(
                        self._errlog_path.open("w", encoding="utf-8", errors="replace")
                    )
                else:
                    errlog_fh = stack.enter_context(Path(os.devnull).open("w", encoding="utf-8"))

                async with stdio_client(params, errlog=errlog_fh) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        init_res = await asyncio.wait_for(session.initialize(), timeout=self.startup_timeout)
                        self.server_instructions = str(getattr(init_res, "instructions", "") or "")

                        tools_resp = await asyncio.wait_for(session.list_tools(), timeout=self.startup_timeout)
                        discovered: List[ToolDefinition] = []
                        for t in tools_resp.tools:
                            if self.allowed_tools is not None and t.name not in self.allowed_tools:
                                continue
                            schema = (
                                copy.deepcopy(t.inputSchema)
                                if isinstance(t.inputSchema, dict)
                                else {"type": "object", "properties": {}}
                            )
                            raw_props = schema.get("properties")
                            if isinstance(raw_props, dict) and "graph_data" in raw_props:
                                schema["properties"] = {
                                    k: v for k, v in raw_props.items() if k != "graph_data"
                                }
                                if isinstance(schema.get("required"), list):
                                    schema["required"] = [
                                        r for r in schema["required"] if r != "graph_data"
                                    ]
                            discovered.append(
                                ToolDefinition(
                                    name=t.name,
                                    description=str(t.description or ""),
                                    parameters_schema=schema,
                                )
                            )
                        self.tools = discovered
                        self._tool_names = {t.name for t in discovered}
                        self._ready_event.set()

                        while True:
                            item = await self._req_queue.get()
                            if item is None:
                                break
                            tool_name, sanitized_args, fut = item
                            try:
                                call_res = await asyncio.wait_for(
                                    session.call_tool(tool_name, sanitized_args),
                                    timeout=self.mcp_timeout,
                                )
                                payload = _extract_mcp_call_payload(call_res)
                                if not fut.done():
                                    fut.set_result(payload)
                            except TimeoutError:
                                if not fut.done():
                                    fut.set_result(
                                        {
                                            "status": "ERROR",
                                            "error_code": "MCP_TIMEOUT",
                                            "message": f"MCP tool {tool_name!r} timed out after {self.mcp_timeout}s.",
                                        }
                                    )
                            except Exception as exc:
                                if not fut.done():
                                    fut.set_result(
                                        {
                                            "status": "ERROR",
                                            "error_code": "MCP_CALL_ERROR",
                                            "message": str(exc),
                                        }
                                    )
            except BaseException as exc:
                if not self._ready_event.is_set():
                    stderr_tail = ""
                    if self._errlog_path is not None and self._errlog_path.is_file():
                        with contextlib.suppress(OSError):
                            stderr_tail = self._errlog_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                    if stderr_tail:
                        self._startup_error = RuntimeError(
                            f"MCP stdio startup failed: {exc}\n--- stderr ---\n{stderr_tail}"
                        )
                    else:
                        self._startup_error = exc
                    self._ready_event.set()

    def start(self) -> MCPStdioBridge:
        if self._thread is not None:
            return self
        self._closed = False
        self._ready_event.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._run_background_loop,
            name="field-bench-mcp-stdio",
            daemon=True,
        )
        self._thread.start()
        if not self._ready_event.wait(timeout=self.startup_timeout + 5.0):
            self.close()
            raise TimeoutError(f"Timed out waiting {self.startup_timeout}s for MCP stdio server initialization.")
        if self._startup_error is not None:
            err = self._startup_error
            self.close()
            raise RuntimeError(f"Failed to start MCPStdioBridge: {err}") from err
        return self

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str]:
        """Executes a jailed MCP tool call and returns ``(raw_dict, bounded_json_str)``."""
        if self._closed or self._loop is None or self._req_queue is None:
            err = {"status": "ERROR", "error_code": "MCP_BRIDGE_CLOSED", "message": "MCPStdioBridge is not running."}
            return err, json.dumps(err, ensure_ascii=False)

        if name not in self._tool_names:
            err = {
                "status": "ERROR",
                "error_code": "UNKNOWN_MCP_TOOL",
                "message": f"MCP tool {name!r} is not exposed. Available: {sorted(self._tool_names)}",
            }
            return err, json.dumps(err, ensure_ascii=False)

        sanitized_args = dict(arguments) if isinstance(arguments, dict) else {}
        if "source_path" in sanitized_args and sanitized_args["source_path"] is not None:
            try:
                sanitized_args["source_path"] = resolve_jailed_mcp_source_path(
                    self.workspace_root,
                    sanitized_args["source_path"],
                )
            except SandboxSecurityError as exc:
                err = {"status": "ERROR", "error_code": exc.error_code, "message": str(exc)}
                return err, json.dumps(err, ensure_ascii=False)

        fut: concurrent.futures.Future[Dict[str, Any]] = concurrent.futures.Future()
        try:
            self._loop.call_soon_threadsafe(self._req_queue.put_nowait, (name, sanitized_args, fut))
            payload = fut.result(timeout=self.mcp_timeout + 5.0)
        except concurrent.futures.TimeoutError:
            payload = {
                "status": "ERROR",
                "error_code": "MCP_TIMEOUT",
                "message": f"MCP tool {name!r} exceeded wall timeout ({self.mcp_timeout}s).",
            }
        except Exception as exc:
            payload = {
                "status": "ERROR",
                "error_code": "MCP_TRANSPORT_ERROR",
                "message": str(exc),
            }

        return payload, _truncate_json_payload(payload, self.max_tool_output_chars)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop is not None and self._req_queue is not None and not self._loop.is_closed():
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._req_queue.put_nowait, None)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=15.0)
        self._thread = None

    def __enter__(self) -> MCPStdioBridge:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class ArmSessionToolbox:
    """Unified per-session toolbox enforcing A0 vs. A1/A2 structural isolation."""

    def __init__(
        self,
        arm: str,
        repo_spec: FrozenRepoSpec,
        *,
        repos_root: Path = REPOS_ROOT,
        governed_overlays_dir: Optional[Path] = None,
        tool_timeout: float = 25.0,
        mcp_timeout: float = 45.0,
        allowed_mcp_tools: Optional[Sequence[str]] = None,
        max_mcp_output_chars: int = 16_000,
    ) -> None:
        norm_arm = arm.upper()
        if norm_arm not in ("A0", "A1", "A2"):
            raise ValueError(f"Unsupported arm {arm!r}. Expected one of: A0, A1, A2.")
        self.arm = norm_arm
        self.repo_spec = repo_spec
        self._workspace_ctx = IsolatedRepoWorkspace(
            repo_spec,
            repos_root=repos_root,
            arm=norm_arm,
            governed_overlays_dir=governed_overlays_dir,
        )
        self._tool_timeout = float(tool_timeout)
        self._mcp_timeout = float(mcp_timeout)
        self._allowed_mcp_tools = list(allowed_mcp_tools) if allowed_mcp_tools is not None else None
        self._max_mcp_output_chars = int(max_mcp_output_chars)

        self.base_toolbox: Optional[BaseCodeToolbox] = None
        self.mcp_bridge: Optional[MCPStdioBridge] = None
        self._base_tool_names = set(BASE_TOOL_NAMES)
        self._mcp_tool_names: set[str] = set()

    @property
    def workspace_root(self) -> Path:
        if self._workspace_ctx.workspace_root is None:
            raise RuntimeError("ArmSessionToolbox is not active.")
        return self._workspace_ctx.workspace_root

    @property
    def mcp_instructions(self) -> Optional[str]:
        if self.mcp_bridge is None:
            return None
        return self.mcp_bridge.server_instructions

    def get_tool_definitions(self) -> List[ToolDefinition]:
        if self.base_toolbox is None:
            raise RuntimeError("ArmSessionToolbox is not active.")
        tools = list(self.base_toolbox.get_tool_definitions())
        if self.mcp_bridge is not None:
            tools.extend(self.mcp_bridge.tools)
        return tools

    def execute_tool(self, name: str, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any], str]:
        """Executes a tool call and returns ``(category, parsed_dict, json_output_str)``.

        ``category`` is ``"base"``, ``"mcp"``, or ``"blocked"``.
        """
        if self.base_toolbox is None:
            raise RuntimeError("ArmSessionToolbox is not active.")

        if name in self._base_tool_names:
            res = self.base_toolbox.execute_tool(name, arguments)
            return "base", res, json.dumps(_sanitize_for_strict_json(res), ensure_ascii=False, allow_nan=False, default=str)

        if self.mcp_bridge is not None and name in self._mcp_tool_names:
            res_dict, res_str = self.mcp_bridge.call_tool(name, arguments)
            return "mcp", res_dict, res_str

        err = {
            "status": "ERROR",
            "error_code": "TOOL_NOT_AVAILABLE_IN_ARM",
            "message": (
                f"Tool {name!r} is not available in arm {self.arm}. "
                f"Allowed tools: {[t.name for t in self.get_tool_definitions()]}"
            ),
        }
        return "blocked", err, json.dumps(err, ensure_ascii=False)

    def __enter__(self) -> ArmSessionToolbox:
        ws = self._workspace_ctx.__enter__()
        try:
            assert ws.workspace_root is not None
            self.base_toolbox = BaseCodeToolbox(
                ws.workspace_root,
                self.repo_spec,
                scratch_dir=ws.scratch_dir,
                tool_timeout=self._tool_timeout,
            )
            # Structural guarantee: A0 NEVER instantiates or connects to MCPStdioBridge.
            if self.arm in ("A1", "A2"):
                self.mcp_bridge = MCPStdioBridge(
                    ws.workspace_root,
                    scratch_dir=ws.scratch_dir,
                    allowed_tools=self._allowed_mcp_tools,
                    mcp_timeout=self._mcp_timeout,
                    max_tool_output_chars=self._max_mcp_output_chars,
                ).start()
                self._mcp_tool_names = {t.name for t in self.mcp_bridge.tools}
            else:
                self.mcp_bridge = None
                self._mcp_tool_names = set()
            return self
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.mcp_bridge is not None:
            with contextlib.suppress(Exception):
                self.mcp_bridge.close()
            self.mcp_bridge = None
        if self.base_toolbox is not None:
            with contextlib.suppress(Exception):
                self.base_toolbox.close()
            self.base_toolbox = None
        self._workspace_ctx.cleanup()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
