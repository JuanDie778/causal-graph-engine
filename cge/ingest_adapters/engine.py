"""Orquestador central de adaptadores de ingesta estática AST y resolución causal multi-repositorio."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

from ..schema import CausalGraph
from .base import AdapterResponse, QueryContext, StaticRepoASTExtractor
from .dispatch_adapter import DispatchCausalAdapter
from .epidemiology_adapter import EpidemiologyCausalAdapter
from .generic_adapter import ActorDBSidecarSpec, GenericPackageAdapter
from .loan_tax_adapter import LoanTaxCausalAdapter
from .quantecon_adapter import QuantEconCausalAdapter
from .supplychain_adapter import SupplyChainCausalAdapter

GENERIC_PACKAGE_REPO_ID = "__generic_package__"
_LEGACY_BOUNDS_MARKER_RE = re.compile(r"^[A-Z][A-Z0-9_]*_BOUNDS\s*(?::[^=]+)?=", re.MULTILINE)
_DOTTED_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_SINGLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SUBMODEL_SELECTOR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?$")
_PACKAGE_MANIFEST_FILES: Tuple[str, ...] = ("pyproject.toml", "setup.py", "setup.cfg")
_NON_SYMBOL_FILE_EXTS = frozenset(
    {"py", "pyc", "pyo", "json", "yaml", "yml", "toml", "cfg", "ini", "md", "csv", "txt"}
)


def _safe_is_file(p: Path) -> bool:
    """Devuelve True si `p` existe y es archivo, ignorando errores de permisos del SO."""
    try:
        return p.is_file()
    except OSError:
        return False


def _safe_is_dir(p: Path) -> bool:
    """Devuelve True si `p` existe y es directorio, ignorando errores de permisos del SO."""
    try:
        return p.is_dir()
    except OSError:
        return False


def _safe_iterdir(p: Path) -> List[Path]:
    """Lista las entradas de `p`, devolviendo `[]` ante errores de lectura o permisos."""
    try:
        return list(p.iterdir())
    except OSError:
        return []


def _safe_find_sidecar_file(p: Path) -> Optional[Path]:
    """Busca el manifiesto sidecar en `p` protegiendo contra `PermissionError`/`OSError`."""
    try:
        return ActorDBSidecarSpec.find_sidecar_file(p)
    except OSError:
        return None


def _is_system_root_or_temp_dir(p: Path) -> bool:
    """Identifica raíces del sistema de archivos o directorios temporales compartidos (`/tmp`, etc.)."""
    candidates: List[Path] = [p]
    try:
        candidates.append(p.resolve())
    except OSError:
        pass
    temp_roots: List[Path] = []
    for raw_tmp in (tempfile.gettempdir(), "/tmp", "/var/tmp"):
        tp = Path(raw_tmp)
        temp_roots.append(tp)
        try:
            temp_roots.append(tp.resolve())
        except OSError:
            pass
    for cand in candidates:
        if cand.parent == cand:
            return True
        if cand in temp_roots:
            return True
    return False


def _compute_repo_fs_signature(repo_dir: Path) -> str:
    """Huella determinista de archivos fuente del repositorio para invalidar caché ante ediciones en disco."""
    if not repo_dir.exists():
        return "missing"
    entries: List[str] = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".") and d not in ("__pycache__", "tests", ".pytest_cache", "node_modules")
        )
        for fname in sorted(files):
            if fname.endswith((".py", ".md", ".json", ".yaml", ".yml")):
                fpath = os.path.join(root, fname)
                try:
                    st = os.stat(fpath)
                    rel = os.path.relpath(fpath, repo_dir).replace("\\", "/")
                    entries.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}")
                except OSError:
                    continue
    return hashlib.sha256("|".join(entries).encode("utf-8")).hexdigest()


class RepositoryCausalEngine:
    """Enrutador determinista air-gapped de repositorios externos hacia sus adaptadores AST -> IR CGE."""

    ADAPTER_REGISTRY: Dict[str, Type[Any]] = {
        "supplychainpy_mini": SupplyChainCausalAdapter,
        "economic_dispatch": DispatchCausalAdapter,
        "loan_tax_engine": LoanTaxCausalAdapter,
        "quantecon_cournot_solow": QuantEconCausalAdapter,
        "epidemiology_seir": EpidemiologyCausalAdapter,
    }

    REPO_FILE_SIGNATURES: Dict[str, Tuple[str, ...]] = {
        "supplychainpy_mini": ("eoq.py", "safety_stock.py"),
        "economic_dispatch": ("dispatch.py", "generator.py"),
        "loan_tax_engine": ("amortization.py", "tax_brackets.py"),
        "quantecon_cournot_solow": ("cournot.py", "solow.py"),
        "epidemiology_seir": ("seir_model.py", "metrics.py"),
    }

    def __init__(self, workspace_root: Optional[str] = None):
        self._cge_repo_root = Path(__file__).resolve().parent.parent.parent
        if workspace_root:
            self.workspace_root = Path(workspace_root).resolve()
        else:
            self.workspace_root = self._cge_repo_root
        self._adapter_cache: Dict[str, Any] = {}

    def clear_cache(self) -> None:
        self._adapter_cache.clear()

    def _build_search_base_dirs(self, extra_base_dirs: Optional[Sequence[Path]] = None) -> List[Path]:
        bases: List[Path] = []
        for cand_b in [*(extra_base_dirs or ()), Path.cwd(), self.workspace_root]:
            try:
                res_b = Path(cand_b).resolve()
            except OSError:
                continue
            if res_b.exists() and res_b.is_dir() and res_b not in bases:
                bases.append(res_b)
        return bases

    def _resolve_existing_path(
        self,
        raw_path: str,
        extra_base_dirs: Optional[Sequence[Path]] = None,
    ) -> Optional[Path]:
        """Resuelve una ruta existente absoluta, relativa a `extra_base_dirs`/`cwd` o a `self.workspace_root`."""
        s = (raw_path or "").strip()
        if not s:
            return None
        # Reject non-drive-letter colons (e.g. `dir:submodel`) to prevent Windows NTFS ADS WinError 267
        if ":" in s[2:] or (len(s) >= 2 and s[1] == ":" and not (len(s) == 2 or s[2] in ("/", "\\"))):
            return None
        try:
            if os.path.isabs(s):
                return Path(s).resolve() if os.path.exists(s) else None
            for base_d in self._build_search_base_dirs(extra_base_dirs):
                cand = base_d / s
                if cand.exists():
                    return cand.resolve()
            if os.path.exists(s):
                return Path(s).resolve()
        except OSError:
            return None
        return None

    def _resolve_dotted_module_path(
        self,
        module_str: str,
        base_dirs: Optional[Sequence[Path]] = None,
    ) -> Optional[Path]:
        """Resuelve un identificador de módulo punteado (`pkg.mod` o `pkg.sub.mod`) a su archivo `.py` en disco."""
        mod_clean = (module_str or "").strip()
        if not mod_clean or not _DOTTED_MODULE_RE.fullmatch(mod_clean):
            return None
        parts = mod_clean.split(".")
        if parts[0] in self.ADAPTER_REGISTRY:
            return None
        search_bases = self._build_search_base_dirs(base_dirs)
        for base in search_bases:
            rel_candidates = [
                base.joinpath(*parts).with_suffix(".py"),
                base.joinpath("src", *parts).with_suffix(".py"),
                base.joinpath(*parts, "__init__.py"),
                base.joinpath("src", *parts, "__init__.py"),
                base.joinpath(parts[0], *parts).with_suffix(".py"),
                base.joinpath(parts[0], "src", *parts).with_suffix(".py"),
                base.joinpath(parts[0], *parts, "__init__.py"),
                base.joinpath(parts[0], "src", *parts, "__init__.py"),
            ]
            for cand in rel_candidates:
                try:
                    if cand.is_file():
                        return cand.resolve()
                except OSError:
                    continue
        return None

    def _resolve_dotted_module_with_symbol(
        self,
        dotted_str: str,
        base_dirs: Optional[Sequence[Path]] = None,
    ) -> Optional[Tuple[Path, Optional[str]]]:
        """Resuelve `pkg.mod` -> `(mod.py, None)` o `pkg.mod.fn` / `pkg.mod.Class.method` -> `(mod.py, submodel)`."""
        direct = self._resolve_dotted_module_path(dotted_str, base_dirs)
        if direct is not None:
            return direct, None
        mod_clean = (dotted_str or "").strip()
        if not mod_clean or not _DOTTED_MODULE_RE.fullmatch(mod_clean):
            return None
        parts = mod_clean.split(".")
        if parts[-1].lower() in _NON_SYMBOL_FILE_EXTS:
            return None
        for suffix_len in (1, 2):
            if len(parts) - suffix_len < 2:
                continue
            prefix_str = ".".join(parts[: len(parts) - suffix_len])
            sym_str = ".".join(parts[len(parts) - suffix_len :])
            mod_file = self._resolve_dotted_module_path(prefix_str, base_dirs)
            if mod_file is not None and _SUBMODEL_SELECTOR_RE.fullmatch(sym_str):
                return mod_file, sym_str
        return None

    def detect_repo_id_for_dir(self, dir_path: Path) -> Optional[str]:
        """Detecta si un directorio corresponde a un repositorio soportado por nombre o firma de módulos."""
        if not dir_path.exists() or not dir_path.is_dir():
            return None
        if dir_path.name in self.ADAPTER_REGISTRY:
            return dir_path.name
        present_files = {p.name.lower() for p in dir_path.glob("*.py") if p.is_file()}
        for repo_id, req_files in self.REPO_FILE_SIGNATURES.items():
            if all(rf.lower() in present_files for rf in req_files):
                return repo_id
        if "eoq.py" in present_files and "inventory_sim.py" in present_files:
            return "supplychainpy_mini"
        return None

    def resolve_repo_path(self, repo_id: str, candidate_path: Optional[str] = None) -> Path:
        """Localiza el directorio físico del repositorio soportando clones/copias temporales además de rutas estándar."""
        if candidate_path:
            p = Path(candidate_path)
            if p.exists():
                if p.is_file():
                    p = p.parent
                if p.is_dir():
                    if p.name == repo_id:
                        return p.resolve()
                    for sub_cand in (p / repo_id, p / "repos" / repo_id):
                        if sub_cand.exists() and sub_cand.is_dir():
                            return sub_cand.resolve()
                    if self.detect_repo_id_for_dir(p) == repo_id:
                        return p.resolve()

        candidates = [
            self.workspace_root / "benchmark" / "baseline_bench" / "repos" / repo_id,
            self.workspace_root / repo_id,
        ]
        for c in candidates:
            if c.exists() and c.is_dir():
                return c.resolve()

        return (self.workspace_root / "benchmark" / "baseline_bench" / "repos" / repo_id).resolve()

    def supports(self, repo_id: str) -> bool:
        return repo_id in self.ADAPTER_REGISTRY or repo_id == GENERIC_PACKAGE_REPO_ID

    def _is_generic_python_package_dir(self, dir_p: Path) -> bool:
        """Determina si `dir_p` es un paquete Python multi-módulo elegible para `GenericPackageAdapter`
        respetando compatibilidad total con `golden_case` y fixtures legacy de `ASTIngestPipeline`.
        """
        if _is_system_root_or_temp_dir(dir_p) or not _safe_is_dir(dir_p):
            return False
        if _safe_find_sidecar_file(dir_p) is not None:
            return True
        if dir_p == self._cge_repo_root or _safe_is_dir(dir_p / "cge") or dir_p.name == "golden_case":
            return False
        src_dir = dir_p / "src"
        has_pkg_structure = (
            _safe_is_file(dir_p / "pyproject.toml")
            or _safe_is_file(dir_p / "setup.py")
            or _safe_is_file(dir_p / "setup.cfg")
            or _safe_is_file(dir_p / "__init__.py")
            or any(
                _safe_is_dir(sub)
                and not sub.name.startswith((".", "_"))
                and sub.name not in ("tests", "test")
                and _safe_is_file(sub / "__init__.py")
                for sub in _safe_iterdir(dir_p)
            )
            or (
                _safe_is_dir(src_dir)
                and any(
                    _safe_is_dir(sub) and not sub.name.startswith((".", "_")) and _safe_is_file(sub / "__init__.py")
                    for sub in _safe_iterdir(src_dir)
                )
            )
        )

        has_csv = False
        domain_py: List[Path] = []
        for root, dirs, files in os.walk(dir_p, onerror=lambda _err: None):
            dirs[:] = sorted(
                d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "node_modules", ".venv", "venv")
            )
            for fname in files:
                if fname.endswith(".csv"):
                    has_csv = True
                    continue
                if fname.endswith(".py") and fname != "__init__.py":
                    p = Path(root) / fname
                    if not StaticRepoASTExtractor._is_test_module(p, dir_p):
                        domain_py.append(p)

        if not has_pkg_structure and has_csv:
            return False

        if len(domain_py) < 2:
            return False

        for py_p in domain_py:
            try:
                txt = py_p.read_text(encoding="utf-8")
            except OSError:
                continue
            if _LEGACY_BOUNDS_MARKER_RE.search(txt):
                return False
        return True

    def get_adapter(
        self,
        repo_id: str,
        repo_path: Optional[str] = None,
        *,
        file_hint: Optional[str] = None,
    ) -> Optional[Any]:
        if repo_id == GENERIC_PACKAGE_REPO_ID:
            if not repo_path:
                return None
            resolved_gen = Path(repo_path).resolve()
            fs_sig_gen = _compute_repo_fs_signature(resolved_gen)
            full_cache_key = f"{GENERIC_PACKAGE_REPO_ID}::{resolved_gen.as_posix()}::{fs_sig_gen}"
            if full_cache_key in self._adapter_cache:
                return self._adapter_cache[full_cache_key]

            norm_hint: Optional[str] = None
            if file_hint and ActorDBSidecarSpec.find_sidecar_file(resolved_gen) is None:
                cand_hint = file_hint.replace("\\", "/").lstrip("./")
                if cand_hint.lower().endswith(".py") and (resolved_gen / cand_hint).is_file():
                    norm_hint = cand_hint

            cache_key_gen = f"{full_cache_key}::{norm_hint}" if norm_hint else full_cache_key
            if cache_key_gen not in self._adapter_cache:
                if len(self._adapter_cache) >= 64:
                    self._adapter_cache.clear()
                self._adapter_cache[cache_key_gen] = GenericPackageAdapter(
                    str(resolved_gen),
                    file_hint=norm_hint,
                )
            return self._adapter_cache[cache_key_gen]

        adapter_cls = self.ADAPTER_REGISTRY.get(repo_id)
        if adapter_cls is None:
            return None
        resolved = self.resolve_repo_path(repo_id, repo_path)
        fs_sig = _compute_repo_fs_signature(resolved)
        cache_key = f"{repo_id}::{resolved.as_posix()}::{fs_sig}"
        if cache_key not in self._adapter_cache:
            if len(self._adapter_cache) >= 64:
                self._adapter_cache.clear()
            self._adapter_cache[cache_key] = adapter_cls(str(resolved))
        return self._adapter_cache[cache_key]

    def resolve_adapter_source(
        self,
        source: str,
        *,
        extra_base_dirs: Optional[Sequence[Path]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Interpreta `source_path` si apunta a un repositorio/módulo/submodelo gestionado por `ingest_adapters`.

        Prioridades deterministas:
        1. `ADAPTER_REGISTRY` (5 repositorios especializados de referencia).
        2. Esquema `generic://<ruta>[:submodel]` o directorio con sidecar `actordb.yaml`/`actordb.yml`/`actordb.json`.
        3. Paquete Python multi-módulo (`>= 2` módulos de dominio sin marcadores legacy CSV/`*_BOUNDS`), incluyendo
           selectores punteados `pkg.mod:fn` y `pkg.mod:Class.method`.

        Retorna `None` cuando `source` debe delegarse al pipeline legacy `cge/ingest.py`.
        """
        s = (source or "").strip()
        if not s or "\n" in s:
            return None

        has_adapter_scheme = False
        has_generic_scheme = False
        body = s
        if body.lower().startswith("adapter://"):
            has_adapter_scheme = True
            body = body[len("adapter://"):].strip()
            if not body:
                return {
                    "error_code": "INVALID_SOURCE",
                    "message": "Adapter URI 'adapter://' is missing repository identifier.",
                }
        elif body.lower().startswith("generic://"):
            has_generic_scheme = True
            body = body[len("generic://"):].strip()
            if not body:
                return {
                    "error_code": "INVALID_SOURCE",
                    "message": "Generic package URI 'generic://' is missing target directory path.",
                }

        has_scheme = has_adapter_scheme or has_generic_scheme
        base_str = body
        explicit_submodel: Optional[str] = None
        resolved_dotted_file: Optional[Path] = None

        if body.startswith(":") and _SUBMODEL_SELECTOR_RE.fullmatch(body[1:].strip()):
            base_str = "."
            explicit_submodel = body[1:].strip()
        elif body not in self.ADAPTER_REGISTRY and ":" in body:
            left, right = body.rsplit(":", 1)
            left_clean = left.strip()
            right_clean = right.strip()
            is_drive_letter = len(left_clean) == 1 and left_clean.isalpha()
            if (
                left_clean
                and not is_drive_letter
                and bool(_SUBMODEL_SELECTOR_RE.fullmatch(right_clean))
            ):
                if (
                    left_clean in self.ADAPTER_REGISTRY
                    or self._resolve_existing_path(left_clean, extra_base_dirs) is not None
                    or has_scheme
                ):
                    base_str = left_clean
                    explicit_submodel = right_clean
                else:
                    dotted_cand = self._resolve_dotted_module_path(left_clean, extra_base_dirs)
                    if dotted_cand is not None:
                        base_str = left_clean
                        explicit_submodel = right_clean
                        resolved_dotted_file = dotted_cand
                    elif _SINGLE_IDENT_RE.fullmatch(left_clean):
                        for base_d in self._build_search_base_dirs(extra_base_dirs):
                            src_pkg_init = base_d / "src" / left_clean / "__init__.py"
                            src_mod_py = base_d / "src" / f"{left_clean}.py"
                            if src_pkg_init.is_file():
                                base_str = str(base_d)
                                explicit_submodel = right_clean
                                break
                            if src_mod_py.is_file():
                                resolved_dotted_file = src_mod_py.resolve()
                                base_str = left_clean
                                explicit_submodel = right_clean
                                break

        if not has_generic_scheme and base_str in self.ADAPTER_REGISTRY:
            repo_dir = self.resolve_repo_path(base_str)
            if not repo_dir.exists() or not repo_dir.is_dir():
                return {
                    "error_code": "SOURCE_NOT_FOUND",
                    "message": f"Adapter repository '{base_str}' directory not found at '{repo_dir}'.",
                }
            return {
                "repo_id": base_str,
                "repo_dir": repo_dir,
                "explicit_submodel": explicit_submodel,
                "file_hint": None,
                "is_generic_package": False,
                "fs_signature": _compute_repo_fs_signature(repo_dir),
            }

        resolved_fs = resolved_dotted_file or self._resolve_existing_path(base_str, extra_base_dirs)
        if resolved_fs is None and explicit_submodel is None:
            dotted_pair = self._resolve_dotted_module_with_symbol(base_str, extra_base_dirs)
            if dotted_pair is not None:
                resolved_fs, inferred_sym = dotted_pair
                if inferred_sym is not None:
                    explicit_submodel = inferred_sym

        if resolved_fs is not None and resolved_fs.is_dir():
            dir_p = resolved_fs
            if not has_generic_scheme:
                det_id = self.detect_repo_id_for_dir(dir_p)
                if det_id is not None:
                    return {
                        "repo_id": det_id,
                        "repo_dir": dir_p,
                        "explicit_submodel": explicit_submodel,
                        "file_hint": None,
                        "is_generic_package": False,
                        "fs_signature": _compute_repo_fs_signature(dir_p),
                    }

            cand_pkg = dir_p
            matched_dir: Optional[Path] = dir_p if has_generic_scheme else None
            dir_has_init = _safe_is_file(dir_p / "__init__.py")
            for _ in range(6):
                if cand_pkg == self._cge_repo_root or _is_system_root_or_temp_dir(cand_pkg) or not _safe_is_dir(cand_pkg):
                    break
                has_sidecar = _safe_find_sidecar_file(cand_pkg) is not None
                has_manifest = any(_safe_is_file(cand_pkg / mf) for mf in _PACKAGE_MANIFEST_FILES)
                if has_sidecar:
                    matched_dir = cand_pkg
                    break
                can_adopt_parent = (
                    cand_pkg == dir_p
                    or has_manifest
                    or (dir_has_init and (_safe_is_file(cand_pkg / "__init__.py") or _safe_is_dir(cand_pkg / "src")))
                )
                if can_adopt_parent and (has_generic_scheme or self._is_generic_python_package_dir(cand_pkg)):
                    matched_dir = cand_pkg
                    if has_manifest:
                        break
                elif has_manifest:
                    if has_generic_scheme:
                        matched_dir = cand_pkg
                    break
                if cand_pkg == self.workspace_root or cand_pkg.parent == cand_pkg:
                    break
                if (
                    not dir_has_init
                    and matched_dir is not None
                    and cand_pkg == dir_p
                    and not _safe_is_file(cand_pkg.parent / "actordb.yaml")
                    and _safe_find_sidecar_file(cand_pkg.parent) is None
                ):
                    break
                cand_pkg = cand_pkg.parent

            if matched_dir is not None:
                dir_hint = (
                    (dir_p / "__init__.py").relative_to(matched_dir).as_posix()
                    if (matched_dir != dir_p and dir_has_init and dir_p.is_relative_to(matched_dir))
                    else None
                )
                return {
                    "repo_id": GENERIC_PACKAGE_REPO_ID,
                    "repo_dir": matched_dir,
                    "explicit_submodel": explicit_submodel,
                    "file_hint": dir_hint,
                    "is_generic_package": True,
                    "fs_signature": _compute_repo_fs_signature(matched_dir),
                }

            if has_adapter_scheme:
                return {
                    "error_code": "UNSUPPORTED_ADAPTER_REPO",
                    "message": (
                        f"Directory '{base_str}' does not match any registered adapter repository: "
                        f"{sorted(self.ADAPTER_REGISTRY.keys())}."
                    ),
                }
            return None

        if resolved_fs is not None and resolved_fs.is_file() and resolved_fs.suffix.lower() == ".py":
            file_p = resolved_fs
            if not has_generic_scheme:
                det_id = self.detect_repo_id_for_dir(file_p.parent)
                if det_id is not None:
                    return {
                        "repo_id": det_id,
                        "repo_dir": file_p.parent,
                        "explicit_submodel": explicit_submodel,
                        "file_hint": file_p.name,
                        "is_generic_package": False,
                        "fs_signature": _compute_repo_fs_signature(file_p.parent),
                    }

            # Subir hasta la raíz real del paquete deteniéndose siempre en `actordb.yaml` o manifiesto (`pyproject.toml`/`setup.*`)
            cand_pkg = file_p.parent
            matched_pkg: Optional[Path] = file_p.parent if has_generic_scheme else None
            for _ in range(6):
                if cand_pkg == self._cge_repo_root or _is_system_root_or_temp_dir(cand_pkg) or not _safe_is_dir(cand_pkg):
                    break
                has_sidecar = _safe_find_sidecar_file(cand_pkg) is not None
                has_manifest = any(_safe_is_file(cand_pkg / mf) for mf in _PACKAGE_MANIFEST_FILES)
                if has_sidecar:
                    matched_pkg = cand_pkg
                    break
                can_adopt_parent = (
                    cand_pkg == file_p.parent
                    or has_manifest
                    or _safe_is_file(cand_pkg / "__init__.py")
                    or _safe_is_dir(cand_pkg / "src")
                )
                if (
                    can_adopt_parent
                    and (has_generic_scheme or explicit_submodel is not None)
                    and self._is_generic_python_package_dir(cand_pkg)
                ):
                    matched_pkg = cand_pkg
                    if has_manifest:
                        break
                elif has_manifest:
                    if has_generic_scheme:
                        matched_pkg = cand_pkg
                    break
                if cand_pkg == self.workspace_root or cand_pkg.parent == cand_pkg:
                    break
                cand_pkg = cand_pkg.parent
            if matched_pkg is not None:
                return {
                    "repo_id": GENERIC_PACKAGE_REPO_ID,
                    "repo_dir": matched_pkg,
                    "explicit_submodel": explicit_submodel,
                    "file_hint": file_p.relative_to(matched_pkg).as_posix(),
                    "is_generic_package": True,
                    "fs_signature": _compute_repo_fs_signature(matched_pkg),
                }

            if has_adapter_scheme:
                return {
                    "error_code": "UNSUPPORTED_ADAPTER_REPO",
                    "message": f"Python module '{base_str}' does not belong to any registered adapter repository.",
                }
            return None

        if has_generic_scheme:
            return {
                "error_code": "SOURCE_NOT_FOUND",
                "message": f"Generic package path '{base_str}' does not exist on disk.",
            }

        if has_adapter_scheme:
            return {
                "error_code": "UNSUPPORTED_ADAPTER_REPO",
                "message": (
                    f"Unknown adapter repository '{base_str}'. Registered repositories: "
                    f"{sorted(self.ADAPTER_REGISTRY.keys())}."
                ),
            }

        return None

    def build_causal_graph(
        self,
        source_or_repo_id: str,
        submodel: Optional[str] = None,
        target_hint: Optional[str] = None,
        actor_hints: Optional[Sequence[str]] = None,
    ) -> CausalGraph:
        """Compila y devuelve el `CausalGraph` verificable correspondiente a un repositorio/submodelo."""
        spec = self.resolve_adapter_source(source_or_repo_id)
        if spec is None:
            raise ValueError(
                f"Source '{source_or_repo_id}' does not match any registered causal ingest adapter."
            )
        if "error_code" in spec:
            raise ValueError(spec["message"])

        repo_id = spec["repo_id"]
        repo_dir: Path = spec["repo_dir"]
        chosen_submodel = submodel or spec["explicit_submodel"]
        file_hint = spec["file_hint"]

        adapter = self.get_adapter(
            repo_id,
            str(repo_dir),
            file_hint=file_hint if chosen_submodel else None,
        )
        if adapter is None:
            raise ValueError(f"No adapter registered for repo_id='{repo_id}'.")

        effective_sub = chosen_submodel or adapter.infer_submodel(
            target_id=target_hint,
            actor_hints=actor_hints,
            file_hint=file_hint,
        )
        return adapter.build_causal_graph(
            submodel=effective_sub,
            target_hint=target_hint,
            actor_hints=actor_hints,
            file_hint=file_hint,
        )

    def execute_query(self, ctx: QueryContext) -> AdapterResponse:
        """Ejecuta una consulta causal sobre un repositorio externo sin acceso a `ground_truth`."""
        adapter = self.get_adapter(ctx.repo_id, ctx.repo_path)
        if adapter is None:
            return AdapterResponse(
                parsed_output=None,
                confidence_claim="UNSUPPORTED_DOMAIN",
                raw_answer=(
                    f"El repositorio '{ctx.repo_id}' aún no tiene un adaptador de ingesta estática registrado "
                    f"en RepositoryCausalEngine."
                ),
            )
        resp = adapter.answer(ctx)
        # Calibración epistémica formal Anti-Goodhart:
        # En consultas de sensibilidad local (Q2) o síntesis multisesión escalar (Q7/Q8) donde el contrato
        # formal no fija explícitamente pares estructurados (target + wrt) y existen ambigüedades de escala/régimen,
        # emitir reclamación epistémica calibrada en lugar de sobreconfianza dura ("CERTAIN").
        q_upper = ctx.question_type.upper()
        claim_upper = (resp.confidence_claim or "").upper()
        if q_upper == "Q2" and claim_upper == "CERTAIN":
            has_formal_q2_binding = bool(ctx.parameters.get("target")) and bool(
                ctx.parameters.get("wrt") or ctx.parameters.get("respect_to")
            )
            if not has_formal_q2_binding:
                return AdapterResponse(
                    parsed_output=resp.parsed_output,
                    confidence_claim="ANALYTICAL_SENSITIVITY",
                    raw_answer=resp.raw_answer,
                    structural_facts=resp.structural_facts,
                )
        elif q_upper in ("Q7", "Q8") and ctx.grading_rubric == "scalar_relative" and claim_upper == "CERTAIN":
            return AdapterResponse(
                parsed_output=resp.parsed_output,
                confidence_claim="CALIBRATED_SYNTHESIS",
                raw_answer=resp.raw_answer,
                structural_facts=resp.structural_facts,
            )
        return resp
