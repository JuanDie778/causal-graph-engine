"""Adaptador universal en 2 capas (`GenericPackageAdapter` + sidecar declarativo `actordb.yaml`).

Capa 1 (Zero-Config):
  Compila estáticamente cualquier paquete Python multi-módulo no visto (resolviendo imports
  relativos/locales de helpers y constantes, dataclasses, guardas `raise ValueError` / `assert`,
  ecuaciones intermedias SSA y retornos escalares o diccionarios de métricas) en un `CausalGraph`
  verificable (`PROVEN` para el fragmento simbólico `L0/L1` y `SAMPLED_VERIFIED` mediante
  `_SafeSimulationASTInterpreter` para bucles acotados `L2`, sin usar `exec`/`eval`).
  Por honestidad epistémica (Problemática P5), sin sidecar declarativo todas las hojas de entrada
  se registran como `exogenous` y se exponen en `metadata["unclassified_leaves"]`.

Capa 2 (Co-evolución Declarativa — `actordb.yaml` / `actordb.yml` / `actordb.json`):
  Vincula roles (`controls`, `exogenous`), cotas duras (`bounds`), objetivo (`target`, `sense`)
  e invariantes (`constraints`) validándolos determinísticamente contra el AST vivo. Si cualquier
  identificador del contrato diverge del código Python real, aborta en cerrado con
  `ContractASTMismatchError` (`error_code = "CONTRACT_AST_MISMATCH"`).
"""
from __future__ import annotations

import ast
import json
import keyword
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import sympy as sp
import yaml

from ..schema import CausalGraph, Constraint
from .base import (
    _ALL_SAFE_CALLABLE_IDS,
    _SAFE_AST_BUILTINS,
    _UNSET_SENTINEL,
    ExtractedFunctionSpec,
    StaticRepoASTExtractor,
    UnsupportedSimulationConstructError,
    _SoundASTFunctionToSymPy,
    _StaticEnumMeta,
    build_verified_causal_graph,
    make_verified_node,
)

SIDECAR_FILENAMES: Tuple[str, ...] = ("actordb.yaml", "actordb.yml", "actordb.json")

_RESERVED_FORMULA_TOKENS: Set[str] = {
    "Abs",
    "And",
    "Eq",
    "False",
    "GreaterThan",
    "LessThan",
    "Max",
    "Min",
    "Ne",
    "Not",
    "Or",
    "Piecewise",
    "StrictGreaterThan",
    "StrictLessThan",
    "True",
    "abs",
    "acos",
    "acosh",
    "and",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "cos",
    "cosh",
    "degrees",
    "exp",
    "expm1",
    "fabs",
    "false",
    "hypot",
    "log",
    "log10",
    "log1p",
    "log2",
    "max",
    "min",
    "not",
    "or",
    "pi",
    "pow",
    "radians",
    "sin",
    "sinh",
    "sqrt",
    "sum",
    "tan",
    "tanh",
    "true",
}


def _extract_formula_identifiers(expr_str: str) -> List[str]:
    if not expr_str:
        return []
    seen: List[str] = []
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expr_str):
        tok = m.group(1)
        if tok in _RESERVED_FORMULA_TOKENS or keyword.iskeyword(tok):
            continue
        if tok not in seen:
            seen.append(tok)
    return seen


class ContractASTMismatchError(ValueError):
    """Error determinista emitido cuando `actordb.yaml` contradice o diverge del AST Python real."""

    error_code: str = "CONTRACT_AST_MISMATCH"

    def __init__(
        self,
        message: str,
        *,
        submodel: Optional[str] = None,
        missing_identifiers: Optional[List[str]] = None,
        available_actors: Optional[List[str]] = None,
    ):
        super().__init__(message)
        self.submodel = submodel
        self.missing_identifiers = list(missing_identifiers or [])
        self.available_actors = list(available_actors or [])


@dataclass
class ActorRoleSpec:
    """Especificación declarativa de una hoja (`control` o `exogenous`) en `actordb.yaml`."""

    name: str
    role: str  # "control" | "exogenous"
    bounds: Optional[Tuple[Optional[float], Optional[float]]] = None
    default: Optional[float] = None
    data_type: Optional[str] = None


@dataclass
class SubmodelSidecarSpec:
    """Contrato declarativo para un submodelo específico dentro de `actordb.yaml`."""

    name: str
    entrypoint_fn: str
    entrypoint_file: Optional[str] = None
    target: Optional[str] = None
    sense: str = "max"
    controls: Dict[str, ActorRoleSpec] = field(default_factory=dict)
    exogenous: Dict[str, ActorRoleSpec] = field(default_factory=dict)
    extra_bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = field(default_factory=dict)
    constraints: List[Constraint] = field(default_factory=list)


@dataclass
class ActorDBSidecarSpec:
    """Contrato declarativo completo cargado desde `actordb.yaml` / `actordb.yml` / `actordb.json`."""

    path: Path
    version: str = "1.0"
    system_id: Optional[str] = None
    default_submodel: Optional[str] = None
    submodels: Dict[str, SubmodelSidecarSpec] = field(default_factory=dict)

    @staticmethod
    def find_sidecar_file(repo_dir: Path) -> Optional[Path]:
        for fname in SIDECAR_FILENAMES:
            cand = repo_dir / fname
            if cand.exists() and cand.is_file():
                return cand
        return None

    @staticmethod
    def _parse_bounds_pair(raw_b: Any, ctx_label: str) -> Tuple[Optional[float], Optional[float]]:
        if raw_b is None:
            return (None, None)
        lb: Optional[float] = None
        ub: Optional[float] = None
        if isinstance(raw_b, (list, tuple)) and len(raw_b) == 2:
            lb = float(raw_b[0]) if raw_b[0] is not None else None
            ub = float(raw_b[1]) if raw_b[1] is not None else None
        elif isinstance(raw_b, dict):
            lo_raw = raw_b.get("min", raw_b.get("lb"))
            hi_raw = raw_b.get("max", raw_b.get("ub"))
            lb = float(lo_raw) if lo_raw is not None else None
            ub = float(hi_raw) if hi_raw is not None else None
        else:
            raise ContractASTMismatchError(
                f"Invalid bounds specification for '{ctx_label}' in actordb sidecar: expected [min, max] or {{min, max}}."
            )
        if lb is not None and ub is not None and lb > ub:
            raise ContractASTMismatchError(
                f"Inverted bounds [{lb}, {ub}] for '{ctx_label}' in actordb sidecar (min > max)."
            )
        return (lb, ub)

    @classmethod
    def _parse_role_group(cls, raw_group: Any, role: str, sub_name: str) -> Dict[str, ActorRoleSpec]:
        out: Dict[str, ActorRoleSpec] = {}
        if raw_group is None:
            return out
        if isinstance(raw_group, list):
            for item in raw_group:
                if isinstance(item, str) and item.strip():
                    aname = item.strip()
                    out[aname] = ActorRoleSpec(name=aname, role=role)
                elif isinstance(item, dict) and "name" in item:
                    aname = str(item["name"]).strip()
                    b_pair = cls._parse_bounds_pair(item.get("bounds"), f"{sub_name}.{aname}") if "bounds" in item else None
                    def_v = float(item["default"]) if item.get("default") is not None else None
                    dt = str(item["data_type"]).strip() if item.get("data_type") else None
                    out[aname] = ActorRoleSpec(name=aname, role=role, bounds=b_pair, default=def_v, data_type=dt)
                else:
                    raise ContractASTMismatchError(
                        f"Invalid entry {item!r} in '{role}' of submodel '{sub_name}'."
                    )
            return out
        if isinstance(raw_group, dict):
            for raw_k, raw_v in raw_group.items():
                aname = str(raw_k).strip()
                if raw_v is None:
                    out[aname] = ActorRoleSpec(name=aname, role=role)
                elif isinstance(raw_v, (list, tuple)):
                    b_pair = cls._parse_bounds_pair(raw_v, f"{sub_name}.{aname}")
                    out[aname] = ActorRoleSpec(name=aname, role=role, bounds=b_pair)
                elif isinstance(raw_v, dict):
                    b_src = raw_v.get("bounds", raw_v if ("min" in raw_v or "max" in raw_v) else None)
                    b_pair = cls._parse_bounds_pair(b_src, f"{sub_name}.{aname}") if b_src is not None else None
                    def_v = float(raw_v["default"]) if raw_v.get("default") is not None else None
                    dt = str(raw_v["data_type"]).strip() if raw_v.get("data_type") else None
                    out[aname] = ActorRoleSpec(name=aname, role=role, bounds=b_pair, default=def_v, data_type=dt)
                else:
                    raise ContractASTMismatchError(
                        f"Invalid role config for '{aname}' in '{role}' of submodel '{sub_name}'."
                    )
            return out
        raise ContractASTMismatchError(
            f"Section '{role}' in submodel '{sub_name}' must be a list or mapping."
        )

    @classmethod
    def _parse_constraints(cls, raw_constrs: Any, sub_name: str) -> List[Constraint]:
        if raw_constrs is None:
            return []
        result: List[Constraint] = []
        if isinstance(raw_constrs, dict):
            for cid, cbody in raw_constrs.items():
                cid_s = str(cid).strip()
                if isinstance(cbody, str):
                    result.append(
                        Constraint(
                            id=cid_s,
                            type="hard",
                            expression=cbody.strip(),
                            description=f"Declarative constraint '{cid_s}' from actordb sidecar.",
                        )
                    )
                elif isinstance(cbody, dict):
                    expr = str(cbody.get("expression", "")).strip()
                    if not expr:
                        raise ContractASTMismatchError(
                            f"Constraint '{cid_s}' in submodel '{sub_name}' is missing 'expression'."
                        )
                    ctype = str(cbody.get("type", "hard")).strip().lower()
                    if ctype not in ("hard", "soft"):
                        raise ContractASTMismatchError(
                            f"Constraint '{cid_s}' in submodel '{sub_name}' has invalid type '{ctype}'."
                        )
                    desc = str(cbody.get("description") or f"Declarative constraint '{cid_s}' from actordb sidecar.")
                    result.append(Constraint(id=cid_s, type=ctype, expression=expr, description=desc))
                else:
                    raise ContractASTMismatchError(
                        f"Invalid constraint specification for '{cid_s}' in submodel '{sub_name}'."
                    )
            return result
        if isinstance(raw_constrs, list):
            for idx, item in enumerate(raw_constrs):
                if isinstance(item, str):
                    result.append(
                        Constraint(
                            id=f"c_sidecar_{idx + 1}",
                            type="hard",
                            expression=item.strip(),
                            description="Declarative constraint from actordb sidecar.",
                        )
                    )
                elif isinstance(item, dict):
                    cid_s = str(item.get("id") or f"c_sidecar_{idx + 1}").strip()
                    expr = str(item.get("expression", "")).strip()
                    if not expr:
                        raise ContractASTMismatchError(
                            f"Constraint '{cid_s}' in submodel '{sub_name}' is missing 'expression'."
                        )
                    ctype = str(item.get("type", "hard")).strip().lower()
                    desc = str(item.get("description") or f"Declarative constraint '{cid_s}' from actordb sidecar.")
                    result.append(Constraint(id=cid_s, type=ctype, expression=expr, description=desc))
                else:
                    raise ContractASTMismatchError(
                        f"Invalid constraint item {item!r} in submodel '{sub_name}'."
                    )
            return result
        raise ContractASTMismatchError(
            f"Constraints in submodel '{sub_name}' must be a mapping or list."
        )

    @classmethod
    def _parse_submodel_block(cls, sub_name: str, raw_sub: Dict[str, Any]) -> SubmodelSidecarSpec:
        if not isinstance(raw_sub, dict):
            raise ContractASTMismatchError(
                f"Submodel '{sub_name}' in actordb sidecar must be a mapping.",
                submodel=sub_name,
            )
        ep_raw = str(raw_sub.get("entrypoint") or sub_name).strip()
        ep_file: Optional[str] = None
        ep_fn = ep_raw
        if ":" in ep_raw:
            left_f, right_fn = ep_raw.rsplit(":", 1)
            ep_file = left_f.strip() or None
            ep_fn = right_fn.strip()

        raw_sense = str(raw_sub.get("sense", "max")).strip().lower()
        if raw_sense not in ("max", "min", "maximize", "minimize"):
            raise ContractASTMismatchError(
                f"Invalid optimization sense '{raw_sense}' in submodel '{sub_name}' (expected 'max' or 'min').",
                submodel=sub_name,
            )
        norm_sense = "min" if raw_sense.startswith("min") else "max"
        tgt = str(raw_sub["target"]).strip() if raw_sub.get("target") else None

        ctrls = cls._parse_role_group(raw_sub.get("controls"), "control", sub_name)
        exos = cls._parse_role_group(raw_sub.get("exogenous"), "exogenous", sub_name)
        overlap = sorted(set(ctrls.keys()) & set(exos.keys()))
        if overlap:
            raise ContractASTMismatchError(
                f"Actor(s) {overlap} declared as both 'controls' and 'exogenous' in submodel '{sub_name}'.",
                submodel=sub_name,
                missing_identifiers=overlap,
            )

        extra_b: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        raw_bounds_map = raw_sub.get("bounds")
        if raw_bounds_map is not None:
            if not isinstance(raw_bounds_map, dict):
                raise ContractASTMismatchError(
                    f"'bounds' in submodel '{sub_name}' must be a mapping of actor_id -> [min, max].",
                    submodel=sub_name,
                )
            for b_k, b_v in raw_bounds_map.items():
                extra_b[str(b_k).strip()] = cls._parse_bounds_pair(b_v, f"{sub_name}.{b_k}")

        raw_c = raw_sub.get("constraints")
        raw_inv = raw_sub.get("invariants")
        constrs: List[Constraint] = []
        if raw_c is not None:
            constrs.extend(cls._parse_constraints(raw_c, sub_name))
        if raw_inv is not None:
            constrs.extend(cls._parse_constraints(raw_inv, sub_name))

        return SubmodelSidecarSpec(
            name=sub_name,
            entrypoint_fn=ep_fn,
            entrypoint_file=ep_file,
            target=tgt,
            sense=norm_sense,
            controls=ctrls,
            exogenous=exos,
            extra_bounds=extra_b,
            constraints=constrs,
        )

    @classmethod
    def load(cls, sidecar_path: Path) -> "ActorDBSidecarSpec":
        raw_text = sidecar_path.read_text(encoding="utf-8")
        try:
            if sidecar_path.suffix.lower() == ".json":
                data = json.loads(raw_text)
            else:
                data = yaml.safe_load(raw_text)
        except Exception as exc:
            raise ContractASTMismatchError(
                f"Failed to parse sidecar file '{sidecar_path.name}': {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ContractASTMismatchError(
                f"Sidecar file '{sidecar_path.name}' must contain a top-level YAML/JSON mapping."
            )

        version = str(data.get("version", "1.0"))
        sys_id = str(data["system_id"]).strip() if data.get("system_id") else None
        def_sub = str(data["default_submodel"]).strip() if data.get("default_submodel") else None

        submodels_map: Dict[str, SubmodelSidecarSpec] = {}
        if "submodels" in data and data["submodels"] is not None:
            if not isinstance(data["submodels"], dict) or not data["submodels"]:
                raise ContractASTMismatchError(
                    f"'submodels' in '{sidecar_path.name}' must be a non-empty mapping."
                )
            for s_name, s_body in data["submodels"].items():
                s_clean = str(s_name).strip()
                submodels_map[s_clean] = cls._parse_submodel_block(s_clean, s_body)
        elif any(k in data for k in ("entrypoint", "controls", "exogenous", "constraints", "invariants", "target", "bounds")):
            ep_default = str(data.get("entrypoint") or "default").strip()
            s_key = ep_default.rsplit(":", 1)[-1] if ":" in ep_default else ep_default
            submodels_map[s_key] = cls._parse_submodel_block(s_key, data)

        if def_sub and submodels_map and def_sub not in submodels_map:
            raise ContractASTMismatchError(
                f"default_submodel '{def_sub}' is not defined in submodels {sorted(submodels_map.keys())}."
            )

        return cls(
            path=sidecar_path,
            version=version,
            system_id=sys_id,
            default_submodel=def_sub,
            submodels=submodels_map,
        )


class GenericPackageAdapter:
    """Adaptador estático universal para paquetes Python multi-módulo con o sin `actordb.yaml`."""

    IS_GENERIC_PACKAGE = True

    def __init__(self, repo_path: str):
        self.repo_path = str(Path(repo_path).resolve())
        self.repo_dir = Path(self.repo_path)
        self.extractor = StaticRepoASTExtractor(self.repo_path, exclude_tests=True).extract()

        sidecar_file = ActorDBSidecarSpec.find_sidecar_file(self.repo_dir)
        self.sidecar: Optional[ActorDBSidecarSpec] = (
            ActorDBSidecarSpec.load(sidecar_file) if sidecar_file is not None else None
        )
        self.REPO_ID = (
            self.sidecar.system_id
            if (self.sidecar and self.sidecar.system_id)
            else f"pkg_{self.repo_dir.name}"
        )

        # Recopilar valores por defecto declarados en @dataclass / clases de configuración del paquete
        self._dataclass_defaults: Dict[str, float] = {}
        for cls_spec in self.extractor.classes.values():
            for f_name, f_val in cls_spec.fields.items():
                if isinstance(f_val, bool):
                    self._dataclass_defaults.setdefault(f_name, 1.0 if f_val else 0.0)
                elif isinstance(f_val, (int, float)) and math.isfinite(float(f_val)):
                    self._dataclass_defaults.setdefault(f_name, float(f_val))

        self._submodel_to_fn: Dict[str, ExtractedFunctionSpec] = {}
        self._ordered_submodels: List[str] = []
        self._discover_and_validate_submodels()

    @staticmethod
    def _has_value_return(fn_node: ast.FunctionDef) -> bool:
        return any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn_node))

    def _pkg_rel_file(self, rel_file: str) -> str:
        """Normaliza `rel_file` respecto a `self.repo_dir` evitando duplicar el nombre del paquete."""
        prefix = f"{self.repo_dir.name}/"
        norm = rel_file.replace("\\", "/")
        return norm[len(prefix):] if norm.startswith(prefix) else norm

    @staticmethod
    def _extract_return_dict_key_lines(stmts: Sequence[ast.stmt]) -> Dict[str, int]:
        """Mapea claves literales de `return {...}` a su línea exacta en el AST."""
        key_lines: Dict[str, int] = {}
        for s in stmts:
            for node in ast.walk(s):
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
                    for k_node, v_node in zip(node.value.keys, node.value.values, strict=False):
                        if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                            k_str = str(k_node.value).strip()
                            if k_str:
                                line_v = getattr(
                                    k_node,
                                    "lineno",
                                    getattr(v_node, "lineno", getattr(node, "lineno", 1)),
                                )
                                key_lines[k_str] = int(line_v)
        return key_lines

    def _discover_and_validate_submodels(self) -> None:
        non_init_public: Dict[str, ExtractedFunctionSpec] = {
            name: spec
            for name, spec in self.extractor.functions.items()
            if not name.startswith("_")
            and not spec.rel_file.replace("\\", "/").endswith("/__init__.py")
            and self._has_value_return(spec.ast_node)
        }
        all_public_fns: Dict[str, ExtractedFunctionSpec] = {
            name: spec
            for name, spec in self.extractor.functions.items()
            if not name.startswith("_") and self._has_value_return(spec.ast_node)
        }
        public_fns = non_init_public if non_init_public else all_public_fns

        # Respaldo: métodos públicos de clases si no hubiera funciones top-level
        if not public_fns:
            for cls_spec in self.extractor.classes.values():
                for m_name, m_spec in cls_spec.methods.items():
                    if not m_name.startswith("_") and self._has_value_return(m_spec.ast_node):
                        public_fns[m_name] = m_spec
                        all_public_fns[m_name] = m_spec

        if self.sidecar and self.sidecar.submodels:
            # Si el sidecar usó placeholder `"default"` sin `entrypoint` explícito y hay 1+ funciones públicas
            if (
                list(self.sidecar.submodels.keys()) == ["default"]
                and "default" not in all_public_fns
                and public_fns
            ):
                root_cands = self._select_root_entrypoints(public_fns)
                chosen_fn_name = root_cands[0]
                default_spec = self.sidecar.submodels.pop("default")
                default_spec.name = chosen_fn_name
                default_spec.entrypoint_fn = chosen_fn_name
                self.sidecar.submodels[chosen_fn_name] = default_spec
                self.sidecar.default_submodel = chosen_fn_name

            for sub_name, sub_cfg in self.sidecar.submodels.items():
                ep_fn = sub_cfg.entrypoint_fn
                if ep_fn not in all_public_fns:
                    raise ContractASTMismatchError(
                        f"Entrypoint function '{ep_fn}' declared in actordb sidecar for submodel '{sub_name}' "
                        f"does not exist in package AST. Available public functions: {sorted(all_public_fns.keys())}",
                        submodel=sub_name,
                        missing_identifiers=[ep_fn],
                        available_actors=sorted(all_public_fns.keys()),
                    )
                fn_spec = all_public_fns[ep_fn]
                if sub_cfg.entrypoint_file:
                    norm_ep_file = sub_cfg.entrypoint_file.replace("\\", "/").lstrip("./")
                    if not fn_spec.rel_file.endswith(norm_ep_file):
                        # Search qualified_functions in case another module shadowed the bare name
                        matched_qual: Optional[ExtractedFunctionSpec] = None
                        for q_spec in self.extractor.qualified_functions.values():
                            if q_spec.name == ep_fn and q_spec.rel_file.replace("\\", "/").endswith(norm_ep_file):
                                matched_qual = q_spec
                                break
                        if matched_qual is not None:
                            fn_spec = matched_qual
                        else:
                            raise ContractASTMismatchError(
                                f"Entrypoint '{ep_fn}' was found in '{fn_spec.rel_file}', which does not match "
                                f"declared file '{sub_cfg.entrypoint_file}' in submodel '{sub_name}'.",
                                submodel=sub_name,
                                missing_identifiers=[sub_cfg.entrypoint_file],
                            )
                self._submodel_to_fn[sub_name] = fn_spec
                self._ordered_submodels.append(sub_name)

            if self.sidecar.default_submodel and self.sidecar.default_submodel in self._ordered_submodels:
                d_sub = self.sidecar.default_submodel
                self._ordered_submodels = [d_sub] + [s for s in self._ordered_submodels if s != d_sub]

            # Validar proactivamente todos los contratos de submodelos al inicializar el adaptador
            for sub_name in self._ordered_submodels:
                self._compile_submodel_graph(sub_name)
            return

        if not public_fns:
            raise ValueError(
                f"Python package at '{self.repo_dir}' contains zero public functions returning numeric/metric values."
            )

        roots = self._select_root_entrypoints(public_fns)
        for fn_name in roots:
            self._submodel_to_fn[fn_name] = public_fns[fn_name]
            self._ordered_submodels.append(fn_name)

    def _select_root_entrypoints(self, public_fns: Dict[str, ExtractedFunctionSpec]) -> List[str]:
        """Selecciona funciones públicas raíz (no invocadas únicamente como helpers internos)."""
        called_internally: Set[str] = set()
        for caller, callees in self.extractor.call_graph.items():
            if caller in public_fns:
                for ce in callees:
                    if ce != caller and ce in public_fns:
                        called_internally.add(ce)
        roots = [
            fn_name
            for fn_name, spec in public_fns.items()
            if fn_name not in called_internally and len(spec.params) >= 1
        ]
        if not roots:
            roots = [fn_name for fn_name, spec in public_fns.items() if len(spec.params) >= 1]
        if not roots:
            roots = list(public_fns.keys())
        return roots

    def list_submodels(self) -> List[str]:
        """Devuelve la lista canónica de submodelos raíz del paquete.

        - Con sidecar `actordb.yaml` (Capa 2): submodelos declarados explícitamente en el contrato.
        - En modo Zero-Config (Capa 1): puntos de entrada públicos raíz (excluyendo helpers internos llamados por otras
          funciones públicas). Cualquier otra función pública con retorno escalar/diccionario sigue siendo accesible
          bajo demanda mediante `pkg:fn_name` (`has_submodel(fn_name)`).
        """
        return list(self._ordered_submodels)

    def has_submodel(self, submodel_name: str) -> bool:
        """Comprueba si `submodel_name` corresponde a un submodelo raíz o a cualquier función pública compilable."""
        if not submodel_name:
            return False
        if submodel_name in self._submodel_to_fn:
            return True
        if (
            not submodel_name.startswith("_")
            and submodel_name in self.extractor.functions
            and self._has_value_return(self.extractor.functions[submodel_name].ast_node)
        ):
            return True
        return bool(
            submodel_name in self.extractor.qualified_functions
            and not self.extractor.qualified_functions[submodel_name].name.startswith("_")
            and self._has_value_return(self.extractor.qualified_functions[submodel_name].ast_node)
        )

    def infer_submodel(
        self,
        target_id: Optional[str] = None,
        actor_hints: Optional[Sequence[str]] = None,
        file_hint: Optional[str] = None,
    ) -> str:
        if not self._ordered_submodels:
            raise ValueError(f"No submodels discovered in package '{self.repo_dir}'.")
        if len(self._ordered_submodels) == 1:
            if target_id and target_id != self._ordered_submodels[0] and self.sidecar is None and self.has_submodel(target_id):
                g0 = self._compile_submodel_graph(self._ordered_submodels[0])
                if target_id not in g0.nodes:
                    return target_id
            return self._ordered_submodels[0]

        if file_hint:
            fh_low = file_hint.lower().replace("\\", "/")
            for sub_name in self._ordered_submodels:
                fn_spec = self._submodel_to_fn[sub_name]
                if fn_spec.rel_file.lower().endswith(fh_low):
                    return sub_name

        hints_set: Set[str] = set()
        if target_id:
            hints_set.add(str(target_id))
        for h in actor_hints or []:
            if h:
                hints_set.add(str(h))

        if target_id and target_id in self._ordered_submodels:
            return target_id

        if hints_set:
            best_sub = self._ordered_submodels[0]
            best_score = -1
            for sub_name in self._ordered_submodels:
                try:
                    g_cand = self._compile_submodel_graph(sub_name)
                except Exception:
                    continue
                cand_actors = set(g_cand.nodes.keys()) | set(g_cand.constraints.keys())
                score = 0
                if target_id and target_id in g_cand.nodes:
                    score += 100
                score += sum(10 for h in hints_set if h in cand_actors)
                if score > best_score:
                    best_score = score
                    best_sub = sub_name
            if best_score > 0:
                return best_sub

        if target_id and self.sidecar is None and self.has_submodel(target_id):
            return target_id

        return self._ordered_submodels[0]

    @staticmethod
    def _extract_annotation_type_tokens(ann: Optional[ast.AST]) -> Set[str]:
        tokens: Set[str] = set()
        if ann is None:
            return tokens
        for sub in ast.walk(ann):
            if isinstance(sub, ast.Name):
                tokens.add(sub.id)
            elif isinstance(sub, ast.Attribute):
                tokens.add(sub.attr)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", sub.value):
                    tokens.add(m.group(0))
        return tokens

    @classmethod
    def _is_non_numeric_optional_annotation(
        cls,
        fn_node: ast.FunctionDef,
        param_name: str,
        mod_consts: Dict[str, Any],
    ) -> bool:
        all_args = (
            list(getattr(fn_node.args, "posonlyargs", []))
            + list(fn_node.args.args)
            + list(fn_node.args.kwonlyargs)
        )
        for arg in all_args:
            if arg.arg == param_name and arg.annotation is not None:
                toks = cls._extract_annotation_type_tokens(arg.annotation) - {"Optional", "Union", "None"}
                if not toks:
                    return False
                if toks & {"float", "int", "bool", "Number", "Real", "Integral", "Any"}:
                    return False
                non_num_markers = {
                    "str",
                    "Path",
                    "list",
                    "List",
                    "dict",
                    "Dict",
                    "set",
                    "Set",
                    "tuple",
                    "Tuple",
                    "Sequence",
                    "Iterable",
                    "Mapping",
                    "Callable",
                    "DataFrame",
                    "Series",
                    "ndarray",
                    "Dataset",
                }
                if toks & non_num_markers:
                    return True
                if any(isinstance(mod_consts.get(t), _StaticEnumMeta) for t in toks):
                    return True
        return False

    @classmethod
    def _infer_arg_data_type(
        cls,
        fn_spec: ExtractedFunctionSpec,
        param_name: str,
        default_val: Any,
    ) -> str:
        if param_name in fn_spec.param_data_types:
            dt_pre = fn_spec.param_data_types[param_name]
            if dt_pre in ("boolean", "discrete"):
                return dt_pre
        all_args = (
            list(getattr(fn_spec.ast_node.args, "posonlyargs", []))
            + list(fn_spec.ast_node.args.args)
            + list(fn_spec.ast_node.args.kwonlyargs)
        )
        for arg in all_args:
            if arg.arg == param_name and arg.annotation is not None:
                toks = cls._extract_annotation_type_tokens(arg.annotation) - {"Optional", "Union", "None"}
                if "bool" in toks and "float" not in toks and "int" not in toks:
                    return "boolean"
                if "int" in toks and "float" not in toks:
                    return "discrete"
                if "float" in toks:
                    return "continuous"
        if isinstance(default_val, bool):
            return "boolean"
        if isinstance(default_val, int):
            return "discrete"
        return fn_spec.param_data_types.get(param_name, "continuous")

    def _collect_transitive_helper_bounds(
        self,
        fn_spec: ExtractedFunctionSpec,
    ) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """Propaga guardas de precondición desde helpers llamados directamente con parámetros de entrada."""
        merged: Dict[str, List[Optional[float]]] = {
            k: [v[0], v[1]] for k, v in fn_spec.precondition_bounds.items()
        }
        param_set = set(fn_spec.params)
        for node in ast.walk(fn_spec.ast_node):
            if not isinstance(node, ast.Call):
                continue
            h_name: Optional[str] = None
            if isinstance(node.func, ast.Name):
                h_name = fn_spec.fn_aliases.get(node.func.id, node.func.id)
            elif isinstance(node.func, ast.Attribute):
                h_name = node.func.attr
            if not h_name or h_name not in self.extractor.functions:
                continue
            h_spec = self.extractor.functions[h_name]
            for idx, call_arg in enumerate(node.args):
                if idx < len(h_spec.params) and isinstance(call_arg, ast.Name) and call_arg.id in param_set:
                    h_param = h_spec.params[idx]
                    if h_param in h_spec.precondition_bounds:
                        hlb, hub = h_spec.precondition_bounds[h_param]
                        cur = merged.setdefault(call_arg.id, [None, None])
                        if hlb is not None:
                            cur[0] = hlb if cur[0] is None else max(cur[0], hlb)
                        if hub is not None:
                            cur[1] = hub if cur[1] is None else min(cur[1], hub)
        return {k: (v[0], v[1]) for k, v in merged.items()}

    @staticmethod
    def _merge_bounds(
        ast_bounds: Tuple[Optional[float], Optional[float]],
        sidecar_bounds: Optional[Tuple[Optional[float], Optional[float]]],
        data_type: str,
    ) -> Dict[str, Optional[float]]:
        lb, ub = ast_bounds
        if sidecar_bounds is not None:
            slb, sub = sidecar_bounds
            if slb is not None:
                lb = slb if lb is None else max(lb, slb)
            if sub is not None:
                ub = sub if ub is None else min(ub, sub)
        if data_type == "boolean":
            lb = 0.0 if lb is None else max(0.0, lb)
            ub = 1.0 if ub is None else min(1.0, ub)
        elif data_type == "discrete":
            if lb is not None:
                lb = float(math.ceil(lb - 1e-12))
            if ub is not None:
                ub = float(math.floor(ub + 1e-12))
        return {"min": lb, "max": ub}

    @staticmethod
    def _extract_ast_poles_and_orders(
        fn_node: ast.FunctionDef,
        active_set: Set[str],
        mod_consts: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Set[float]], List[Tuple[str, str]], Dict[str, Tuple[Optional[float], Optional[float]]]]:
        """Extrae polos estáticos `x == c`, pares `a < b` y restricciones de dominio real (`sqrt`, `log`, `acos`, potencias fraccionarias)."""
        poles: Dict[str, Set[float]] = {}
        strict_lt_pairs: List[Tuple[str, str]] = []
        real_domain_hints: Dict[str, List[Optional[float]]] = {}
        consts = mod_consts or {}

        def _hint_lb(var: str, lb_v: float) -> None:
            cur = real_domain_hints.setdefault(var, [None, None])
            cur[0] = lb_v if cur[0] is None else max(cur[0], lb_v)

        def _hint_ub(var: str, ub_v: float) -> None:
            cur = real_domain_hints.setdefault(var, [None, None])
            cur[1] = ub_v if cur[1] is None else min(cur[1], ub_v)

        def _num_val(n: ast.AST) -> Optional[float]:
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
                return float(n.value)
            if (
                isinstance(n, ast.Name)
                and n.id not in active_set
                and n.id in consts
                and isinstance(consts[n.id], (int, float))
                and not isinstance(consts[n.id], bool)
                and math.isfinite(float(consts[n.id]))
            ):
                return float(consts[n.id])
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                sub_v = _num_val(n.operand)
                if sub_v is not None:
                    return -sub_v
            return None

        local_var_exprs: Dict[str, ast.AST] = {}
        for st_top in fn_node.body:
            if isinstance(st_top, ast.Assign) and len(st_top.targets) == 1 and isinstance(st_top.targets[0], ast.Name):
                v_id = st_top.targets[0].id
                if v_id not in active_set and v_id not in local_var_exprs:
                    local_var_exprs[v_id] = st_top.value

        def _base_param_of_monomial(n: ast.AST) -> Optional[str]:
            if isinstance(n, ast.Name):
                if n.id in active_set:
                    return n.id
                if n.id in local_var_exprs:
                    return _base_param_of_monomial(local_var_exprs[n.id])
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and isinstance(n.left, ast.Name) and n.left.id in active_set:
                ev = _num_val(n.right)
                if ev is None or ev > 0:
                    return n.left.id
            return None

        def _record_positive_diff(expr_n: ast.AST, _depth_d: int = 0) -> None:
            if _depth_d > 7:
                return
            if isinstance(expr_n, ast.Name):
                if expr_n.id in active_set:
                    _hint_lb(expr_n.id, 1e-4)
                elif expr_n.id in local_var_exprs:
                    _record_positive_diff(local_var_exprs[expr_n.id], _depth_d + 1)
                return
            # `lhs - rhs > 0` inside sqrt / log / fractional power => `rhs < lhs`
            if isinstance(expr_n, ast.BinOp) and isinstance(expr_n.op, ast.Sub):
                u = _base_param_of_monomial(expr_n.left)
                v = _base_param_of_monomial(expr_n.right)
                if u and v and u != v:
                    strict_lt_pairs.append((v, u))
                    return
                # `(u * v - v**2)` => `v < u`
                if (
                    isinstance(expr_n.left, ast.BinOp)
                    and isinstance(expr_n.left.op, ast.Mult)
                    and v is not None
                ):
                    m_l = _base_param_of_monomial(expr_n.left.left)
                    m_r = _base_param_of_monomial(expr_n.left.right)
                    if m_l == v and m_r and m_r != v:
                        strict_lt_pairs.append((v, m_r))
                    elif m_r == v and m_l and m_l != v:
                        strict_lt_pairs.append((v, m_l))
                # `1 - x` or `1 - x**k` => `x < 1`
                lv = _num_val(expr_n.left)
                if lv is not None and lv > 0 and v is not None:
                    _hint_ub(v, (lv ** 0.5 if isinstance(expr_n.right, ast.BinOp) else lv) - 1e-4)
                rv = _num_val(expr_n.right)
                if rv is not None and u is not None:
                    _hint_lb(u, rv + 1e-4)
                # `1 - (v / u)**k` => `v < u`
                if lv == 1.0:
                    rhs_inner = expr_n.right.left if (isinstance(expr_n.right, ast.BinOp) and isinstance(expr_n.right.op, ast.Pow)) else expr_n.right
                    if isinstance(rhs_inner, ast.BinOp) and isinstance(rhs_inner.op, ast.Div):
                        num_p = _base_param_of_monomial(rhs_inner.left)
                        den_p = _base_param_of_monomial(rhs_inner.right)
                        if num_p and den_p and num_p != den_p:
                            strict_lt_pairs.append((num_p, den_p))
            elif isinstance(expr_n, ast.BinOp) and isinstance(expr_n.op, (ast.Mult, ast.Div)):
                _record_positive_diff(expr_n.left, _depth_d + 1)
                _record_positive_diff(expr_n.right, _depth_d + 1)
            elif isinstance(expr_n, ast.BinOp) and isinstance(expr_n.op, ast.Pow):
                _record_positive_diff(expr_n.left, _depth_d + 1)

        def _scan_denom_factor(den: ast.AST) -> None:
            if isinstance(den, ast.Name) and den.id in active_set:
                poles.setdefault(den.id, set()).add(0.0)
            elif isinstance(den, ast.BinOp) and isinstance(den.op, ast.Mult):
                _scan_denom_factor(den.left)
                _scan_denom_factor(den.right)
            elif isinstance(den, ast.BinOp) and isinstance(den.op, ast.Pow):
                _scan_denom_factor(den.left)
            elif isinstance(den, ast.BinOp) and isinstance(den.op, ast.Sub):
                u = _base_param_of_monomial(den.left)
                v = _base_param_of_monomial(den.right)
                if u and v and u != v:
                    strict_lt_pairs.append((v, u))
                elif isinstance(den.left, ast.Name) and den.left.id in active_set:
                    rv = _num_val(den.right)
                    if rv is not None:
                        poles.setdefault(den.left.id, set()).add(rv)
                        if rv >= 100.0:
                            _hint_lb(den.left.id, rv * 1.05)
                elif isinstance(den.right, ast.Name) and den.right.id in active_set:
                    lv = _num_val(den.left)
                    if lv is not None:
                        poles.setdefault(den.right.id, set()).add(lv)
                        if lv == 1.0:
                            _hint_ub(den.right.id, 1.0 - 1e-4)
            elif isinstance(den, ast.Call):
                fn_n = den.func.id if isinstance(den.func, ast.Name) else (den.func.attr if isinstance(den.func, ast.Attribute) else "")
                if fn_n in ("log", "log10", "log2") and len(den.args) >= 1 and isinstance(den.args[0], ast.Name) and den.args[0].id in active_set:
                    poles.setdefault(den.args[0].id, set()).add(1.0)
                elif fn_n == "sqrt" and len(den.args) == 1:
                    _scan_denom_factor(den.args[0])
                    _record_positive_diff(den.args[0])

        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                _scan_denom_factor(sub.right)
            elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow):
                ev = _num_val(sub.right)
                is_frac_pow = not (ev is not None and float(ev).is_integer() and ev >= 0)
                if is_frac_pow:
                    if isinstance(sub.left, ast.Name) and sub.left.id in active_set:
                        _hint_lb(sub.left.id, 1e-4)
                    else:
                        _record_positive_diff(sub.left)
            elif isinstance(sub, ast.Call):
                fn_c = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                if fn_c in ("sqrt", "log", "log10", "log2") and len(sub.args) >= 1:
                    a0 = sub.args[0]
                    if isinstance(a0, ast.Name) and a0.id in active_set:
                        _hint_lb(a0.id, 1e-4)
                    else:
                        _record_positive_diff(a0)
                elif fn_c in ("acos", "arccos", "asin", "arcsin", "atanh", "arctanh") and len(sub.args) == 1:
                    a0 = sub.args[0]
                    if isinstance(a0, ast.Name) and a0.id in active_set:
                        _hint_lb(a0.id, -0.95)
                        _hint_ub(a0.id, 0.95)
                        poles.setdefault(a0.id, set()).add(1.0)
                    elif isinstance(a0, ast.BinOp) and isinstance(a0.op, ast.Div):
                        np_u = _base_param_of_monomial(a0.left)
                        dp_v = _base_param_of_monomial(a0.right)
                        if np_u and dp_v and np_u != dp_v:
                            strict_lt_pairs.append((np_u, dp_v))
                elif fn_c in ("acosh", "arccosh") and len(sub.args) == 1 and isinstance(sub.args[0], ast.Name) and sub.args[0].id in active_set:
                    _hint_lb(sub.args[0].id, 1.05)
                    poles.setdefault(sub.args[0].id, set()).add(1.0)
            elif isinstance(sub, ast.If) and StaticRepoASTExtractor._is_pure_raise_branch(sub.body):
                disjs = sub.test.values if (isinstance(sub.test, ast.BoolOp) and isinstance(sub.test.op, ast.Or)) else [sub.test]
                for d in disjs:
                    if isinstance(d, ast.Compare) and len(d.ops) == 1 and len(d.comparators) == 1:
                        lhs, op, rhs = d.left, d.ops[0], d.comparators[0]
                        if isinstance(op, ast.Eq):
                            if isinstance(lhs, ast.Name) and lhs.id in active_set:
                                rv = _num_val(rhs)
                                if rv is not None:
                                    poles.setdefault(lhs.id, set()).add(rv)
                            elif isinstance(rhs, ast.Name) and rhs.id in active_set:
                                lv = _num_val(lhs)
                                if lv is not None:
                                    poles.setdefault(rhs.id, set()).add(lv)
                        elif isinstance(lhs, ast.Name) and isinstance(rhs, ast.Name) and lhs.id in active_set and rhs.id in active_set and lhs.id != rhs.id:
                            if isinstance(op, (ast.Gt, ast.GtE)):
                                strict_lt_pairs.append((lhs.id, rhs.id))
                            elif isinstance(op, (ast.Lt, ast.LtE)):
                                strict_lt_pairs.append((rhs.id, lhs.id))

        return poles, strict_lt_pairs, {k: (v[0], v[1]) for k, v in real_domain_hints.items()}

    def _collect_transitive_poles_and_orders(
        self,
        fn_spec: ExtractedFunctionSpec,
        active_set: Set[str],
        mod_consts: Dict[str, Any],
    ) -> Tuple[Dict[str, Set[float]], List[Tuple[str, str]], Dict[str, Tuple[Optional[float], Optional[float]]]]:
        """Propaga polos, órdenes y dominio real desde el cuerpo propio y llamadas directas de 1 nivel a helpers del paquete."""
        poles, lt_pairs, hints_raw = self._extract_ast_poles_and_orders(fn_spec.ast_node, active_set, mod_consts)
        hints: Dict[str, List[Optional[float]]] = {k: [v[0], v[1]] for k, v in hints_raw.items()}

        for node in ast.walk(fn_spec.ast_node):
            if not isinstance(node, ast.Call):
                continue
            h_name: Optional[str] = None
            if isinstance(node.func, ast.Name):
                h_name = fn_spec.fn_aliases.get(node.func.id, node.func.id)
            elif isinstance(node.func, ast.Attribute):
                h_name = node.func.attr
            if not h_name or h_name not in self.extractor.functions or h_name == fn_spec.name:
                continue
            h_spec = self.extractor.functions[h_name]
            h_to_caller: Dict[str, str] = {}
            for idx, call_arg in enumerate(node.args):
                if idx < len(h_spec.params) and isinstance(call_arg, ast.Name) and call_arg.id in active_set:
                    h_to_caller[h_spec.params[idx]] = call_arg.id
            for kw in node.keywords:
                if kw.arg and kw.arg in h_spec.params and isinstance(kw.value, ast.Name) and kw.value.id in active_set:
                    h_to_caller[kw.arg] = kw.value.id
            if not h_to_caller:
                continue
            h_poles, h_lt, h_hints = self._extract_ast_poles_and_orders(
                h_spec.ast_node, set(h_to_caller.keys()), h_spec.module_constants
            )
            for hp, pset in h_poles.items():
                cp = h_to_caller[hp]
                poles.setdefault(cp, set()).update(pset)
            for h_lo, h_hi in h_lt:
                if h_lo in h_to_caller and h_hi in h_to_caller:
                    pair_c = (h_to_caller[h_lo], h_to_caller[h_hi])
                    if pair_c[0] != pair_c[1] and pair_c not in lt_pairs:
                        lt_pairs.append(pair_c)
            for hp, (hlb, hub) in h_hints.items():
                cp = h_to_caller[hp]
                cur = hints.setdefault(cp, [None, None])
                if hlb is not None:
                    cur[0] = hlb if cur[0] is None else max(cur[0], hlb)
                if hub is not None:
                    cur[1] = hub if cur[1] is None else min(cur[1], hub)

        return poles, lt_pairs, {k: (v[0], v[1]) for k, v in hints.items()}

    @staticmethod
    def _choose_nominal_value(
        explicit_default: Optional[float],
        bounds: Dict[str, Optional[float]],
        data_type: str,
        avoid_poles: Optional[Set[float]] = None,
    ) -> float:
        lb, ub = bounds.get("min"), bounds.get("max")
        poles = avoid_poles or set()
        if explicit_default is not None and math.isfinite(float(explicit_default)):
            val = float(explicit_default)
            if lb is not None and val < lb:
                val = lb
            if ub is not None and val > ub:
                val = ub
            return float(int(round(val))) if data_type in ("discrete", "boolean") else val

        if lb is not None and ub is not None:
            if data_type == "continuous" and 0.0 <= lb < 0.1 and 0.9 < ub <= 1.0:
                mid = 0.4
            else:
                mid = 0.5 * (lb + ub)
            if abs(mid) < 1e-9 and ub > 0.0:
                mid = min(ub, 0.5 * ub if ub <= 1.0 else 1.0)
            if any(abs(mid - p_v) < 1e-2 for p_v in poles) and (ub - lb) > 1e-4:
                mid = lb + 0.35 * (ub - lb)
            return float(int(round(mid))) if data_type in ("discrete", "boolean") else mid
        if lb is not None:
            if 0.0 <= lb < 0.05 and data_type != "discrete":
                v_lb = 1.0
            else:
                v_lb = max(lb + (1.0 if lb >= 0.0 else 0.5 * abs(lb)), 1.0 if lb >= 0.0 else lb + 1.0)
            if any(abs(v_lb - p_v) < 1e-2 for p_v in poles):
                v_lb = v_lb + (1.0 if data_type == "discrete" else 0.4)
            return float(int(round(v_lb))) if data_type in ("discrete", "boolean") else v_lb
        if ub is not None:
            if 0.0 < ub <= 1.05 and data_type == "continuous":
                v_ub = 0.45 * ub
            else:
                v_ub = min(ub, 1.0) if ub > 1.0 else (ub - 0.5)
            if any(abs(v_ub - p_v) < 1e-2 for p_v in poles):
                v_ub = min(ub, v_ub - (1.0 if data_type == "discrete" else 0.25))
            return float(int(round(v_ub))) if data_type in ("discrete", "boolean") else v_ub

        nom = 1.0
        if any(abs(nom - p_v) < 1e-2 for p_v in poles):
            nom = 2.0 if data_type == "discrete" else 1.4
        return nom

    @staticmethod
    def _extract_none_branch_subsets(
        fn_node: ast.FunctionDef,
        none_params: Sequence[str],
    ) -> List[List[str]]:
        """Deduce subconjuntos activos de parámetros `=None` a partir de guardas `raise` y ramas `is None` / `is not None`."""
        none_set = set(none_params)
        candidates: List[List[str]] = []

        def _extract_from_test(test: ast.AST) -> Optional[List[str]]:
            terms = test.values if (isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)) else [test]
            must_active: Set[str] = set()
            must_none: Set[str] = set()
            for t in terms:
                if isinstance(t, ast.Compare) and len(t.ops) == 1 and len(t.comparators) == 1:
                    lhs, op, rhs = t.left, t.ops[0], t.comparators[0]
                    p_cand: Optional[str] = None
                    if isinstance(lhs, ast.Name) and lhs.id in none_set and isinstance(rhs, ast.Constant) and rhs.value is None:
                        p_cand = lhs.id
                    elif isinstance(rhs, ast.Name) and rhs.id in none_set and isinstance(lhs, ast.Constant) and lhs.value is None:
                        p_cand = rhs.id
                    if p_cand is not None:
                        if isinstance(op, ast.IsNot):
                            must_active.add(p_cand)
                        elif isinstance(op, ast.Is):
                            must_none.add(p_cand)
            if must_active and not (must_active & must_none):
                return [p for p in none_params if p in must_active]
            if must_none and len(must_none) < len(none_params):
                return [p for p in none_params if p not in must_none]
            return None

        def _extract_from_raise_guard(test: ast.AST) -> Optional[List[str]]:
            # Pattern 1: `if k is None or n is None: raise` -> `{k, n}` must be active
            # Pattern 2: `if data is None and (k is None or n is None): raise` -> `{k, n}` active with `data=None`
            req_active: Set[str] = set()
            conj_terms = test.values if (isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)) else [test]
            has_disj = False
            for ct in conj_terms:
                if isinstance(ct, ast.BoolOp) and isinstance(ct.op, ast.Or):
                    disj_vars: List[str] = []
                    all_is_none = True
                    for dv in ct.values:
                        if (
                            isinstance(dv, ast.Compare)
                            and len(dv.ops) == 1
                            and isinstance(dv.ops[0], ast.Is)
                            and isinstance(dv.left, ast.Name)
                            and dv.left.id in none_set
                            and isinstance(dv.comparators[0], ast.Constant)
                            and dv.comparators[0].value is None
                        ):
                            disj_vars.append(dv.left.id)
                        else:
                            all_is_none = False
                            break
                    if all_is_none and disj_vars:
                        has_disj = True
                        req_active.update(disj_vars)
            if has_disj and req_active:
                return [p for p in none_params if p in req_active]
            if (
                len(conj_terms) == 1
                and isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Is)
                and isinstance(test.left, ast.Name)
                and test.left.id in none_set
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value is None
            ):
                return [test.left.id]
            return None

        def _walk_ifs(stmts: Sequence[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, ast.If):
                    if StaticRepoASTExtractor._is_pure_raise_branch(st.body):
                        rg = _extract_from_raise_guard(st.test)
                        if rg and rg not in candidates:
                            candidates.append(rg)
                    else:
                        sub = _extract_from_test(st.test)
                        if sub and sub not in candidates:
                            candidates.append(sub)
                    _walk_ifs(st.body)
                    _walk_ifs(st.orelse)

        _walk_ifs(fn_node.body)
        return candidates

    @staticmethod
    def _extract_finite_membership_guarded_params(fn_node: ast.FunctionDef) -> Set[str]:
        """Detecta parámetros restringidos por `if p not in (...): raise ...` a un conjunto finito discreto."""
        guarded: Set[str] = set()
        for st in fn_node.body:
            if isinstance(st, ast.If) and StaticRepoASTExtractor._is_pure_raise_branch(st.body) and not st.orelse:
                disjs = st.test.values if (isinstance(st.test, ast.BoolOp) and isinstance(st.test.op, ast.Or)) else [st.test]
                for d in disjs:
                    if (
                        isinstance(d, ast.Compare)
                        and len(d.ops) == 1
                        and isinstance(d.ops[0], ast.NotIn)
                        and isinstance(d.left, ast.Name)
                        and isinstance(d.comparators[0], (ast.Tuple, ast.List, ast.Set, ast.Name))
                    ):
                        guarded.add(d.left.id)
                    elif (
                        isinstance(d, ast.UnaryOp)
                        and isinstance(d.op, ast.Not)
                        and isinstance(d.operand, ast.Compare)
                        and len(d.operand.ops) == 1
                        and isinstance(d.operand.ops[0], ast.In)
                        and isinstance(d.operand.left, ast.Name)
                        and isinstance(d.operand.comparators[0], (ast.Tuple, ast.List, ast.Set, ast.Name))
                    ):
                        guarded.add(d.operand.left.id)
        return guarded

    @staticmethod
    def _extract_none_fallback_nominals(fn_node: ast.FunctionDef, mod_consts: Dict[str, Any]) -> Dict[str, float]:
        """Extrae escalas nominales implícitas del patrón `if p is None: p = <constante_numérica>`."""
        fallbacks: Dict[str, float] = {}
        for st in fn_node.body:
            if (
                isinstance(st, ast.If)
                and not st.orelse
                and len(st.body) == 1
                and isinstance(st.body[0], ast.Assign)
                and len(st.body[0].targets) == 1
                and isinstance(st.body[0].targets[0], ast.Name)
                and isinstance(st.test, ast.Compare)
                and len(st.test.ops) == 1
                and isinstance(st.test.ops[0], ast.Is)
                and isinstance(st.test.left, ast.Name)
                and isinstance(st.test.comparators[0], ast.Constant)
                and st.test.comparators[0].value is None
                and st.body[0].targets[0].id == st.test.left.id
            ):
                ok_v, v_lit = StaticRepoASTExtractor._eval_static_literal(st.body[0].value, mod_consts)
                if ok_v and isinstance(v_lit, (int, float)) and not isinstance(v_lit, bool) and math.isfinite(float(v_lit)):
                    fallbacks.setdefault(st.test.left.id, float(v_lit))
        return fallbacks

    def _build_zero_config_param_candidates(
        self,
        fn_spec: ExtractedFunctionSpec,
        sidecar_sub: Optional[SubmodelSidecarSpec],
    ) -> List[Tuple[List[str], Dict[str, Any]]]:
        """Genera particiones deterministas `(active_leaf_params, fixed_defaults)` para compilar `fn_spec`."""
        if sidecar_sub is not None:
            declared = set(sidecar_sub.controls.keys()) | set(sidecar_sub.exogenous.keys())
            active_sc: List[str] = []
            fixed_sc: Dict[str, Any] = {}
            for p_name in fn_spec.params:
                if p_name in declared or p_name not in fn_spec.defaults:
                    active_sc.append(p_name)
                else:
                    def_v = fn_spec.defaults[p_name]
                    if isinstance(def_v, bool) or (isinstance(def_v, (int, float)) and math.isfinite(float(def_v))):
                        active_sc.append(p_name)
                    else:
                        fixed_sc[p_name] = def_v
            return [(active_sc, fixed_sc)]

        base_active: List[str] = []
        optional_bool_flags: List[str] = []
        fixed_non_numeric: Dict[str, Any] = {}
        optional_none_params: List[str] = []
        finite_enum_guarded = self._extract_finite_membership_guarded_params(fn_spec.ast_node)

        for p_name in fn_spec.params:
            if p_name not in fn_spec.defaults:
                base_active.append(p_name)
                continue
            def_v = fn_spec.defaults[p_name]
            if def_v is None:
                if self._is_non_numeric_optional_annotation(fn_spec.ast_node, p_name, fn_spec.module_constants):
                    fixed_non_numeric[p_name] = None
                else:
                    optional_none_params.append(p_name)
            elif isinstance(def_v, bool):
                base_active.append(p_name)
                optional_bool_flags.append(p_name)
            elif p_name in finite_enum_guarded and len(fn_spec.params) >= 2:
                fixed_non_numeric[p_name] = def_v
            elif isinstance(def_v, (int, float)) and math.isfinite(float(def_v)):
                base_active.append(p_name)
            else:
                fixed_non_numeric[p_name] = def_v

        # Also preserve optional keyword-only defaults in `fixed_non_numeric`
        for kw_p in fn_spec.kwonly_params:
            if kw_p not in fn_spec.params and kw_p in fn_spec.defaults:
                fixed_non_numeric[kw_p] = fn_spec.defaults[kw_p]

        partitions: List[Tuple[List[str], Dict[str, Any]]] = []
        if not optional_none_params:
            partitions.append((base_active, fixed_non_numeric))
        else:
            subset_list: List[List[str]] = []
            if base_active:
                subset_list.append([])
            for ast_sub in self._extract_none_branch_subsets(fn_spec.ast_node, optional_none_params):
                if ast_sub not in subset_list:
                    subset_list.append(ast_sub)
            full_none = list(optional_none_params)
            if full_none not in subset_list:
                subset_list.append(full_none)
            if 2 <= len(optional_none_params) <= 6:
                for drop_p in reversed(optional_none_params):
                    n_minus_1 = [p for p in optional_none_params if p != drop_p]
                    if n_minus_1 not in subset_list:
                        subset_list.append(n_minus_1)
                first_two = list(optional_none_params[:2])
                if first_two not in subset_list:
                    subset_list.append(first_two)
                if len(optional_none_params) >= 4:
                    last_two = list(optional_none_params[-2:])
                    if last_two not in subset_list:
                        subset_list.append(last_two)
            elif len(optional_none_params) > 6:
                all_but_last = list(optional_none_params[:-1])
                if all_but_last not in subset_list:
                    subset_list.append(all_but_last)
                for k_pre in (4, 3, 2):
                    pref_k = list(optional_none_params[:k_pre])
                    if pref_k not in subset_list:
                        subset_list.append(pref_k)
                last_two_lg = list(optional_none_params[-2:])
                if last_two_lg not in subset_list:
                    subset_list.append(last_two_lg)
                head5 = list(optional_none_params[:5])
                for drop_h in reversed(head5):
                    h_minus_1 = [p for p in head5 if p != drop_h]
                    if h_minus_1 not in subset_list:
                        subset_list.append(h_minus_1)
            first_only = [optional_none_params[0]]
            if first_only not in subset_list:
                subset_list.append(first_only)

            for chosen_sub in subset_list:
                chosen_set = set(chosen_sub)
                act = [p for p in fn_spec.params if (p in base_active or p in chosen_set)]
                if not act:
                    continue
                f_defs = dict(fixed_non_numeric)
                for np_id in optional_none_params:
                    if np_id not in chosen_set:
                        f_defs[np_id] = None
                partitions.append((act, f_defs))

        # Fallback partitions fixing optional boolean flags (e.g. `full_output=False`, `return_dict=False`)
        # when toggling them switches the function's return type from scalar to tuple/dict
        if optional_bool_flags:
            bool_fixed_variants: List[Tuple[List[str], Dict[str, Any]]] = []
            for act_p, f_d in partitions[:3]:
                rem_act = [p for p in act_p if p not in optional_bool_flags]
                if rem_act and len(rem_act) < len(act_p):
                    f_d_bool = dict(f_d)
                    for bf in optional_bool_flags:
                        f_d_bool[bf] = fn_spec.defaults[bf]
                    bool_fixed_variants.append((rem_act, f_d_bool))
            partitions.extend(bool_fixed_variants)

        return partitions or [(list(fn_spec.params), fixed_non_numeric)]

    @staticmethod
    def _collect_loaded_names(stmts: Sequence[ast.stmt]) -> Set[str]:
        loaded: Set[str] = set()
        for s in stmts:
            for n in ast.walk(s):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                    loaded.add(n.id)
        return loaded

    @staticmethod
    def _unwrap_scalar_return(val: Any) -> Tuple[bool, Optional[float]]:
        if isinstance(val, (bool, np.bool_)):
            return True, (1.0 if val else 0.0)
        if isinstance(val, (int, float, np.number)) and not isinstance(val, (complex, np.complexfloating)):
            fv = float(val)
            return (True, fv) if math.isfinite(fv) else (False, None)
        if isinstance(val, np.ndarray):
            if val.ndim == 0 and np.issubdtype(val.dtype, np.number) and not np.issubdtype(val.dtype, np.complexfloating):
                fv = float(val.item())
                return (True, fv) if math.isfinite(fv) else (False, None)
            return False, None
        return False, None

    def _refine_nominal_env_on_guard_failure(
        self,
        fn_spec: ExtractedFunctionSpec,
        active_params: Sequence[str],
        fixed_defaults: Dict[str, Any],
        initial_nominal: Dict[str, float],
        has_explicit_default: Set[str],
        merged_bounds_map: Dict[str, Dict[str, Optional[float]]],
        dtypes_map: Dict[str, str],
        poles_map: Optional[Dict[str, Set[float]]] = None,
    ) -> Dict[str, float]:
        """Si `initial_nominal` dispara una guarda/polo en parámetros sin default explícito, busca un punto interior determinista."""
        undef_params = [p for p in active_params if p not in has_explicit_default]
        if not undef_params:
            return initial_nominal

        qual_fn_key = f"{fn_spec.rel_file}:{fn_spec.name}"
        sim_fn = self.extractor.build_safe_simulation_callable(
            qual_fn_key,
            active_param_order=active_params,
            fixed_defaults=fixed_defaults,
            param_data_types=dtypes_map,
        ) or self.extractor.build_safe_simulation_callable(
            fn_spec.name,
            active_param_order=active_params,
            fixed_defaults=fixed_defaults,
            param_data_types=dtypes_map,
        )
        if sim_fn is None:
            return initial_nominal

        def _is_valid_point(cand_env: Dict[str, float]) -> bool:
            try:
                ret = sim_fn(*[cand_env[p] for p in active_params])
            except UnsupportedSimulationConstructError:
                raise
            except NameError:
                raise
            except Exception:
                return False
            if isinstance(ret, dict):
                return any(
                    isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, complex)) and math.isfinite(float(v))
                    for k, v in ret.items()
                    if str(k).strip() and str(k).strip() not in active_params
                )
            ok_s, _ = self._unwrap_scalar_return(ret)
            return ok_s

        def _is_valid_interior_point(cand_env: Dict[str, float]) -> bool:
            if not _is_valid_point(cand_env):
                return False
            # Verify local neighborhood [0.75x, 1.25x] on undefined continuous parameters stays real & finite
            for scale_chk in (0.78, 1.22):
                pert = dict(cand_env)
                for p_u in undef_params:
                    if dtypes_map[p_u] == "continuous":
                        b_u = merged_bounds_map[p_u]
                        lb_u, ub_u = b_u.get("min"), b_u.get("max")
                        pv = cand_env[p_u] * scale_chk
                        if 0.0 < cand_env[p_u] < 1.0 and ub_u is None and scale_chk > 1.0:
                            pv = min(0.96, cand_env[p_u] * 1.15)
                        if lb_u is not None and pv <= lb_u:
                            pv = 0.5 * (lb_u + cand_env[p_u])
                        if ub_u is not None and pv >= ub_u:
                            pv = 0.5 * (ub_u + cand_env[p_u])
                        pert[p_u] = pv
                try:
                    if not _is_valid_point(pert):
                        return False
                except (UnsupportedSimulationConstructError, NameError):
                    raise
                except Exception:
                    return False
            return True

        try:
            if _is_valid_interior_point(initial_nominal):
                return initial_nominal
        except (UnsupportedSimulationConstructError, NameError):
            return initial_nominal

        pole_scales = [
            abs(pv_s)
            for ps_s in (poles_map or {}).values()
            for pv_s in ps_s
            if math.isfinite(pv_s) and abs(pv_s) >= 100.0
        ]
        max_explicit = max(
            [abs(initial_nominal[p]) for p in active_params if p in has_explicit_default] + pole_scales,
            default=1.0,
        )
        # Deterministic interior templates covering (0, 1) rates/probabilities, >1 ratios, and ordered scales
        templates_list: List[Tuple[float, ...]] = [
            (0.4, 0.7, 0.25, 0.55, 0.85, 0.15, 0.65, 0.35),
            (4.0, 1.0, 0.6, 3.5, 1.8, 0.4, 2.7, 1.1),
            (5.0, 1.2, 0.8, 1.4, 10.0, 0.5, 3.0, 1.2),
            (0.35, 0.75, 0.2, 0.8, 0.5, 0.1, 0.7, 0.4),
            (1.2, 0.35, 850.0, 1.8, 0.001, 2e-05, 0.05, 0.08, 0.25, 1.5),
            (0.05, 0.002, 1.2, 0.15, 0.4, 0.7, 0.25, 0.55),
            (0.01, 0.005, 1.2, 950.0, 1.8e-05, 0.45, 200.0, 0.2, 0.8, 0.4),
            (0.2, 0.5, 0.9, 1.4, 2.3, 3.7, 5.2, 7.8),
            (25.0, 4.0, 1.5, 0.5, 60.0, 2.5, 0.75, 1.25),
            (200.0, 40.0, 5.0, 1.4, 80.0, 10.0, 0.8, 2.0),
            (0.25, 1.2, 4.5, 15.0, 0.45, 0.75, 2.2, 4.5),
            (45.0, 200.0, 12.0, 1.4, 0.5, 2.0, 8.0, 15.0),
        ]
        if max_explicit >= 1000.0:
            templates_list.append(
                (2.5, 320.0, 0.95, 28.0, 1.35, max_explicit * 2.5, max_explicit * 1.4, 1.2)
            )
            templates_list.append(
                (max_explicit * 2.5, max_explicit * 1.35, 0.1, 1.35, 2.5, 320.0, 0.95, 28.0)
            )
            templates_list.append(
                (max_explicit * 3.0, max_explicit * 1.6, 0.4, 1.3, 2.0, 300.0, 0.9, 25.0)
            )
        templates = tuple(templates_list)

        fallback_single_ok: Optional[Dict[str, float]] = None
        for tmpl in templates:
            cand = dict(initial_nominal)
            for idx_u, p_u in enumerate(undef_params):
                raw_t = tmpl[idx_u % len(tmpl)]
                b = merged_bounds_map[p_u]
                lb, ub = b.get("min"), b.get("max")
                dt = dtypes_map[p_u]
                val = raw_t
                if lb is not None and ub is not None and ub > lb:
                    frac = 0.2 + 0.6 * ((idx_u * 0.37 + tmpl[0]) % 1.0)
                    val = lb + frac * (ub - lb)
                elif lb is not None and val <= lb:
                    val = lb + max(0.5, abs(raw_t))
                elif ub is not None and val >= ub:
                    val = ub - max(0.25, 0.3 * abs(raw_t))
                if dt == "boolean":
                    val = 1.0 if raw_t >= 0.5 else 0.0
                elif dt == "discrete":
                    val = float(max(int(math.ceil(lb)) if lb is not None else 1, int(round(max(1.0, val)))))
                    if ub is not None and val > ub:
                        val = float(int(math.floor(ub)))
                cand[p_u] = float(val)
            try:
                if _is_valid_interior_point(cand):
                    return cand
                if fallback_single_ok is None and _is_valid_point(cand):
                    fallback_single_ok = cand
            except (UnsupportedSimulationConstructError, NameError):
                return initial_nominal

        return fallback_single_ok if fallback_single_ok is not None else initial_nominal

    def _compile_submodel_graph(
        self,
        submodel_name: str,
        target_hint: Optional[str] = None,
        file_hint: Optional[str] = None,
    ) -> CausalGraph:
        fn_spec: Optional[ExtractedFunctionSpec] = None
        if file_hint and (self.sidecar is None or submodel_name not in self._submodel_to_fn):
            norm_fh = file_hint.replace("\\", "/").lstrip("./")
            for q_spec in self.extractor.qualified_functions.values():
                if (
                    q_spec.name == submodel_name
                    and not q_spec.name.startswith("_")
                    and self._has_value_return(q_spec.ast_node)
                    and q_spec.rel_file.replace("\\", "/").endswith(norm_fh)
                ):
                    fn_spec = q_spec
                    break
        if fn_spec is None:
            if submodel_name in self._submodel_to_fn:
                fn_spec = self._submodel_to_fn[submodel_name]
            elif (
                submodel_name in self.extractor.functions
                and not submodel_name.startswith("_")
                and self._has_value_return(self.extractor.functions[submodel_name].ast_node)
            ):
                fn_spec = self.extractor.functions[submodel_name]
            elif (
                submodel_name in self.extractor.qualified_functions
                and not self.extractor.qualified_functions[submodel_name].name.startswith("_")
                and self._has_value_return(self.extractor.qualified_functions[submodel_name].ast_node)
            ):
                fn_spec = self.extractor.qualified_functions[submodel_name]
            else:
                raise ValueError(
                    f"Unknown submodel '{submodel_name}' for package '{self.REPO_ID}'. "
                    f"Available submodels: {self._ordered_submodels}"
                )

        sidecar_sub = self.sidecar.submodels.get(submodel_name) if self.sidecar else None
        partitions = self._build_zero_config_param_candidates(fn_spec, sidecar_sub)
        last_exc: Optional[BaseException] = None

        for active_params, fixed_defaults in partitions:
            try:
                return self._compile_with_param_partition(
                    submodel_name=submodel_name,
                    fn_spec=fn_spec,
                    sidecar_sub=sidecar_sub,
                    active_params=active_params,
                    fixed_defaults=fixed_defaults,
                    target_hint=target_hint,
                    require_nominal_guard_pass=(len(partitions) > 1 and sidecar_sub is None),
                )
            except ContractASTMismatchError:
                raise
            except Exception as exc:
                if last_exc is None:
                    last_exc = exc
                continue

        assert last_exc is not None
        raise last_exc

    def _compile_with_param_partition(
        self,
        *,
        submodel_name: str,
        fn_spec: ExtractedFunctionSpec,
        sidecar_sub: Optional[SubmodelSidecarSpec],
        active_params: List[str],
        fixed_defaults: Dict[str, Any],
        target_hint: Optional[str],
        require_nominal_guard_pass: bool = False,
    ) -> CausalGraph:
        has_explicit_controls = bool(sidecar_sub and len(sidecar_sub.controls) > 0)
        ast_bounds_map = self._collect_transitive_helper_bounds(fn_spec)
        active_param_set = set(active_params)
        mod_consts = fn_spec.module_constants if fn_spec.module_constants else self.extractor.module_constants
        poles_map, strict_lt_pairs, real_domain_hints = self._collect_transitive_poles_and_orders(
            fn_spec, active_param_set, mod_consts
        )
        none_fallback_noms = self._extract_none_fallback_nominals(fn_spec.ast_node, mod_consts)
        pkg_rel = self._pkg_rel_file(fn_spec.rel_file)
        arg_line_map = {
            a.arg: int(getattr(a, "lineno", fn_spec.lineno))
            for a in (
                list(getattr(fn_spec.ast_node.args, "posonlyargs", []))
                + list(fn_spec.ast_node.args.args)
                + list(fn_spec.ast_node.args.kwonlyargs)
            )
        }

        # 1. Calcular tipos, cotas y valores nominales iniciales de las hojas activas
        nominal_env: Dict[str, float] = {}
        merged_bounds_map: Dict[str, Dict[str, Optional[float]]] = {}
        dtypes_map: Dict[str, str] = {}
        has_explicit_default: Set[str] = set()

        for p_name in active_params:
            raw_py_def = fn_spec.defaults.get(p_name, _UNSET_SENTINEL)
            dt = self._infer_arg_data_type(
                fn_spec,
                p_name,
                None if raw_py_def is _UNSET_SENTINEL else raw_py_def,
            )

            role_spec: Optional[ActorRoleSpec] = None
            if sidecar_sub:
                role_spec = sidecar_sub.controls.get(p_name) or sidecar_sub.exogenous.get(p_name)
            if role_spec and role_spec.data_type:
                dt = role_spec.data_type

            s_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None
            if role_spec and role_spec.bounds is not None:
                s_bounds = role_spec.bounds
            elif sidecar_sub and p_name in sidecar_sub.extra_bounds:
                s_bounds = sidecar_sub.extra_bounds[p_name]

            merged_b = self._merge_bounds(ast_bounds_map.get(p_name, (None, None)), s_bounds, dt)
            merged_bounds_map[p_name] = merged_b
            dtypes_map[p_name] = dt

            expl_def: Optional[float] = None
            if role_spec and role_spec.default is not None:
                expl_def = role_spec.default
                has_explicit_default.add(p_name)
            elif isinstance(raw_py_def, bool):
                expl_def = 1.0 if raw_py_def else 0.0
                has_explicit_default.add(p_name)
            elif isinstance(raw_py_def, (int, float)) and math.isfinite(float(raw_py_def)):
                expl_def = float(raw_py_def)
                has_explicit_default.add(p_name)
            elif p_name in none_fallback_noms:
                expl_def = none_fallback_noms[p_name]
                has_explicit_default.add(p_name)
            elif p_name in self._dataclass_defaults:
                expl_def = self._dataclass_defaults[p_name]
                has_explicit_default.add(p_name)

            nom_bounds = dict(merged_b)
            if expl_def is None and p_name in real_domain_hints:
                h_lb, h_ub = real_domain_hints[p_name]
                if h_lb is not None and (nom_bounds.get("min") is None or h_lb > nom_bounds["min"]):
                    nom_bounds["min"] = h_lb
                if h_ub is not None and (nom_bounds.get("max") is None or h_ub < nom_bounds["max"]):
                    nom_bounds["max"] = h_ub
                if (
                    nom_bounds.get("min") is not None
                    and nom_bounds.get("max") is not None
                    and nom_bounds["min"] >= nom_bounds["max"]
                ):
                    nom_bounds = dict(merged_b)

            nom_val = self._choose_nominal_value(
                expl_def,
                nom_bounds,
                dt,
                avoid_poles=poles_map.get(p_name),
            )
            nominal_env[p_name] = nom_val

        # Respetar órdenes estrictos `a < b` detectados en guardas/denominadores/dominio-real con margen no solapado
        for _ in range(len(strict_lt_pairs)):
            for lo_p, hi_p in strict_lt_pairs:
                if lo_p in nominal_env and hi_p in nominal_env:
                    min_ratio_hi = (
                        nominal_env[lo_p] + 1.0
                        if dtypes_map[hi_p] == "discrete"
                        else max(nominal_env[lo_p] * 3.5, nominal_env[lo_p] + 2.0)
                    )
                    if nominal_env[hi_p] < min_ratio_hi and not (lo_p in has_explicit_default and hi_p in has_explicit_default):
                        if hi_p not in has_explicit_default:
                            ub_hi = merged_bounds_map[hi_p].get("max")
                            cand_hi = min_ratio_hi
                            if ub_hi is not None and cand_hi > ub_hi:
                                cand_hi = nominal_env[lo_p] + 0.65 * (ub_hi - nominal_env[lo_p])
                            if ub_hi is None or cand_hi <= ub_hi:
                                if cand_hi > nominal_env[lo_p]:
                                    nominal_env[hi_p] = (
                                        float(int(math.ceil(cand_hi))) if dtypes_map[hi_p] == "discrete" else cand_hi
                                    )
                                    continue
                        if lo_p not in has_explicit_default:
                            lb_lo = merged_bounds_map[lo_p].get("min")
                            cand_lo = (
                                lb_lo + 0.25 * (nominal_env[hi_p] - lb_lo)
                                if lb_lo is not None and lb_lo < nominal_env[hi_p]
                                else nominal_env[hi_p] * 0.25
                            )
                            if dtypes_map[lo_p] == "discrete":
                                cand_lo = float(int(math.floor(nominal_env[hi_p] - 1.0)))
                            if (lb_lo is None or cand_lo >= lb_lo) and cand_lo < nominal_env[hi_p]:
                                nominal_env[lo_p] = cand_lo

        nominal_env = self._refine_nominal_env_on_guard_failure(
            fn_spec=fn_spec,
            active_params=active_params,
            fixed_defaults=fixed_defaults,
            initial_nominal=nominal_env,
            has_explicit_default=has_explicit_default,
            merged_bounds_map=merged_bounds_map,
            dtypes_map=dtypes_map,
            poles_map=poles_map,
        )

        nodes_list = []
        unclassified_leaves: List[str] = []
        for p_name in active_params:
            if has_explicit_controls:
                cat = "control" if (sidecar_sub and p_name in sidecar_sub.controls) else "exogenous"
            else:
                cat = "exogenous"
                unclassified_leaves.append(p_name)

            nodes_list.append(
                make_verified_node(
                    node_id=p_name,
                    category=cat,
                    rel_file=pkg_rel,
                    entity=p_name,
                    lineno=arg_line_map.get(p_name, fn_spec.lineno),
                    current_value=nominal_env[p_name],
                    bounds=merged_bounds_map[p_name],
                    data_type=dtypes_map[p_name],
                )
            )

        # 2. Compilar cuerpo a ecuaciones SSA (`L0/L1` simbólico) o simulación segura (`L2` blackbox)
        edges_list: List[Tuple[str, str]] = []
        blackbox_callables: Dict[str, Tuple[List[str], Callable[..., Any]]] = {}
        clean_body = StaticRepoASTExtractor._strip_raise_guards(fn_spec.ast_node.body)
        mod_consts = fn_spec.module_constants if fn_spec.module_constants else self.extractor.module_constants

        if require_nominal_guard_pass:
            qual_chk_key = f"{fn_spec.rel_file}:{fn_spec.name}"
            chk_sim = self.extractor.build_safe_simulation_callable(
                qual_chk_key,
                active_param_order=active_params,
                fixed_defaults=fixed_defaults,
                param_data_types=dtypes_map,
            ) or self.extractor.build_safe_simulation_callable(
                fn_spec.name,
                active_param_order=active_params,
                fixed_defaults=fixed_defaults,
                param_data_types=dtypes_map,
            )
            if chk_sim is not None:
                try:
                    chk_sim(*[nominal_env[p] for p in active_params])
                except (UnsupportedSimulationConstructError, NameError):
                    pass
                except (ValueError, AssertionError, TypeError, ZeroDivisionError, OverflowError):
                    raise

        symbolic_succeeded = False
        try:
            nodes_sym, edges_sym = self._build_symbolic_ssa_nodes(
                fn_spec=fn_spec,
                clean_body=clean_body,
                mod_consts=mod_consts,
                active_params=active_params,
                fixed_defaults=fixed_defaults,
                dtypes_map=dtypes_map,
                nominal_env=nominal_env,
                sidecar_sub=sidecar_sub,
                target_hint=target_hint,
            )
            nodes_list.extend(nodes_sym)
            edges_list.extend(edges_sym)
            symbolic_succeeded = True
        except Exception:
            symbolic_succeeded = False

        if not symbolic_succeeded:
            nodes_bb, edges_bb, bb_map = self._build_safe_simulation_nodes(
                fn_spec=fn_spec,
                clean_body=clean_body,
                mod_consts=mod_consts,
                active_params=active_params,
                fixed_defaults=fixed_defaults,
                dtypes_map=dtypes_map,
                merged_bounds_map=merged_bounds_map,
                nominal_env=nominal_env,
                sidecar_sub=sidecar_sub,
                target_hint=target_hint,
            )
            nodes_list.extend(nodes_bb)
            edges_list.extend(edges_bb)
            blackbox_callables.update(bb_map)

        nodes_by_id = {n.id: n for n in nodes_list}

        # 3. Validar determinísticamente el sidecar `actordb.yaml` contra los actores reales del AST
        if sidecar_sub is not None:
            self._validate_sidecar_against_ast(
                sidecar_sub=sidecar_sub,
                nodes_by_id=nodes_by_id,
                param_set=active_param_set,
            )
            for b_actor, b_pair in sidecar_sub.extra_bounds.items():
                if b_actor in nodes_by_id and b_actor not in active_param_set:
                    n_obj = nodes_by_id[b_actor]
                    n_obj.bounds = self._merge_bounds((None, None), b_pair, n_obj.data_type)

        # 4. Ensamblar restricciones duras desde guardas AST + `assert` + `actordb.yaml`
        constraints_list: List[Constraint] = []
        seen_cids: Set[str] = set()

        for raw_gc in list(fn_spec.guard_constraints) + list(fn_spec.assert_constraints):
            expr_gc = str(raw_gc.get("expression", "")).strip()
            if not expr_gc:
                continue
            ref_ids = _extract_formula_identifiers(expr_gc)
            if ref_ids and all(rid in nodes_by_id for rid in ref_ids):
                cid_gc = str(raw_gc.get("id") or f"c_ast_{len(constraints_list) + 1}")
                if cid_gc in seen_cids:
                    cid_gc = f"{cid_gc}_{len(constraints_list) + 1}"
                seen_cids.add(cid_gc)
                constraints_list.append(
                    Constraint(
                        id=cid_gc,
                        type="hard",
                        expression=expr_gc,
                        description=str(raw_gc.get("description") or "AST precondition constraint"),
                    )
                )

        if sidecar_sub is not None:
            for sc_c in sidecar_sub.constraints:
                constraints_list.append(sc_c)
                seen_cids.add(sc_c.id)

        resolved_sense = sidecar_sub.sense if sidecar_sub else "max"
        sys_id = (
            f"{self.REPO_ID}_{submodel_name}"
            if (len(self._ordered_submodels) > 1 or submodel_name not in self._ordered_submodels)
            else self.REPO_ID
        )
        metadata: Dict[str, Any] = {
            "sense": resolved_sense,
            "repo_id": self.REPO_ID,
            "submodel": submodel_name,
            "available_submodels": list(self._ordered_submodels) or [submodel_name],
            "generic_package_adapter": True,
            "sidecar_loaded": self.sidecar is not None,
            "sidecar_path": self.sidecar.path.name if self.sidecar else None,
            "roles_inferred": False,
            "unclassified_leaves": unclassified_leaves,
            "compilation_tier": "L0_L1_SYMBOLIC" if symbolic_succeeded else "L2_SAFE_AST_SIMULATION",
        }

        graph = build_verified_causal_graph(
            system_id=sys_id,
            nodes=nodes_list,
            edges=edges_list,
            constraints=constraints_list,
            metadata=metadata,
        )
        if blackbox_callables:
            graph._blackbox_callables = blackbox_callables
        return graph

    def _build_symbolic_ssa_nodes(
        self,
        *,
        fn_spec: ExtractedFunctionSpec,
        clean_body: List[ast.stmt],
        mod_consts: Dict[str, Any],
        active_params: List[str],
        fixed_defaults: Dict[str, Any],
        dtypes_map: Dict[str, str],
        nominal_env: Dict[str, float],
        sidecar_sub: Optional[SubmodelSidecarSpec],
        target_hint: Optional[str],
    ) -> Tuple[List[Any], List[Tuple[str, str]]]:
        """Extrae asignaciones intermedias SSA y salidas simbólicas (`PROVEN`) con compuerta estricta de soundness."""
        assign_counts: Dict[str, int] = {}
        for stmt in clean_body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                v = stmt.targets[0].id
                assign_counts[v] = assign_counts.get(v, 0) + 1
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                v = stmt.target.id
                assign_counts[v] = assign_counts.get(v, 0) + 1
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                v = stmt.target.id
                assign_counts[v] = assign_counts.get(v, 0) + 2

        branched_vars: Set[str] = set()
        for stmt in clean_body:
            if isinstance(stmt, (ast.If, ast.For, ast.While)):
                for sub_n in ast.walk(stmt):
                    if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Store):
                        branched_vars.add(sub_n.id)

        disc_set = {p for p, dt in dtypes_map.items() if dt in ("discrete", "boolean")}
        loc_helpers = self.extractor._per_module_helpers.get(fn_spec.module_key, {})
        compiler = _SoundASTFunctionToSymPy(
            {},
            mod_consts,
            self.extractor._helper_ast_map,
            discrete_params=disc_set,
            local_helpers=loc_helpers,
        )
        for p in active_params:
            compiler.env[p] = sp.Symbol(p, real=True)
        for fp_k, fp_v in fixed_defaults.items():
            if isinstance(fp_v, bool):
                compiler.env[fp_k] = sp.Integer(1 if fp_v else 0)
            elif isinstance(fp_v, int):
                compiler.env[fp_k] = sp.Integer(fp_v)
            elif isinstance(fp_v, float) and math.isfinite(fp_v):
                compiler.env[fp_k] = sp.Float(fp_v)
            else:
                compiler.env[fp_k] = fp_v

        all_sig_set = set(fn_spec.params) | set(fn_spec.kwonly_params)
        ssa_exprs: Dict[str, Tuple[sp.Expr, int]] = {}
        remaining_stmts: List[ast.stmt] = []

        for idx_s, stmt in enumerate(clean_body):
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue

            is_single_top_assign = False
            var_name = ""
            val_ast: Optional[ast.AST] = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                var_name = stmt.targets[0].id
                val_ast = stmt.value
                is_single_top_assign = True
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                var_name = stmt.target.id
                val_ast = stmt.value
                is_single_top_assign = True

            if (
                is_single_top_assign
                and val_ast is not None
                and not var_name.startswith("_")
                and var_name not in all_sig_set
                and assign_counts.get(var_name, 0) == 1
                and var_name not in branched_vars
            ):
                val_expr = compiler.eval_expr(val_ast)
                if isinstance(val_expr, sp.Expr):
                    ssa_exprs[var_name] = (val_expr, getattr(stmt, "lineno", fn_spec.lineno))
                    compiler.env[var_name] = sp.Symbol(var_name, real=True)
                    continue
                compiler.env[var_name] = val_expr
                continue

            remaining_stmts = clean_body[idx_s:]
            break

        ret_val = compiler.compile_statements(remaining_stmts, dict(compiler.env)) if remaining_stmts else None
        ret_lineno = getattr(remaining_stmts[-1], "lineno", fn_spec.end_lineno) if remaining_stmts else fn_spec.end_lineno
        ret_key_lines = self._extract_return_dict_key_lines(clean_body)

        computed_exprs: Dict[str, Tuple[sp.Expr, int]] = dict(ssa_exprs)

        if isinstance(ret_val, dict):
            dict_keys_added: List[str] = []
            for k_raw, v_raw in ret_val.items():
                k_name = str(k_raw).strip()
                if not k_name or k_name in active_params:
                    continue
                if isinstance(v_raw, (int, float)) and not isinstance(v_raw, bool):
                    v_expr = sp.Float(float(v_raw))
                elif isinstance(v_raw, sp.Expr):
                    v_expr = v_raw
                else:
                    continue
                if k_name in computed_exprs and v_expr == sp.Symbol(k_name, real=True):
                    dict_keys_added.append(k_name)
                    continue
                computed_exprs[k_name] = (v_expr, ret_key_lines.get(k_name, ret_lineno))
                dict_keys_added.append(k_name)
            if not dict_keys_added:
                raise ValueError(f"Returned dictionary in '{fn_spec.name}' contained zero numeric/symbolic metrics.")
            default_target = dict_keys_added[-1]
        elif isinstance(ret_val, (sp.Expr, int, float)) and not isinstance(ret_val, bool):
            r_expr = ret_val if isinstance(ret_val, sp.Expr) else sp.Float(float(ret_val))
            if isinstance(r_expr, sp.Symbol) and r_expr.name in computed_exprs:
                default_target = r_expr.name
            else:
                out_name = (
                    sidecar_sub.target
                    if (
                        sidecar_sub
                        and sidecar_sub.target
                        and sidecar_sub.target not in computed_exprs
                        and sidecar_sub.target not in active_params
                    )
                    else fn_spec.name
                )
                computed_exprs[out_name] = (r_expr, ret_lineno)
                default_target = out_name
        else:
            raise ValueError(f"Unsupported symbolic return value in '{fn_spec.name}'.")

        chosen_target = default_target
        if sidecar_sub and sidecar_sub.target:
            if sidecar_sub.target in computed_exprs:
                chosen_target = sidecar_sub.target
        elif target_hint and target_hint in computed_exprs:
            chosen_target = target_hint

        # Hard Soundness Gate (b): FORBID any free symbol, unknown function, or non-`pi` singleton outside `graph.nodes`!
        all_known_ids = set(active_params) | set(computed_exprs.keys())
        for cid, (c_expr, _) in computed_exprs.items():
            if c_expr.has(sp.I, sp.zoo, sp.nan, sp.oo, -sp.oo):
                raise ValueError(f"Symbolic expression for '{cid}' contains non-real or non-finite constant.")
            if any(ns is not sp.pi and str(ns) not in all_known_ids for ns in c_expr.atoms(sp.NumberSymbol)):
                raise ValueError(f"Symbolic expression for '{cid}' contains disallowed NumberSymbol outside pi.")
            if c_expr.atoms(sp.core.function.AppliedUndef):
                raise ValueError(f"Symbolic expression for '{cid}' contains undefined function call.")
            unbound = sorted(s.name for s in c_expr.free_symbols if s.name not in all_known_ids)
            if unbound:
                raise ValueError(
                    f"Soundness gate rejected symbolic node '{cid}': unbound free symbol(s) {unbound} outside graph.nodes."
                )

        dep_dag = nx.DiGraph()
        for cid in computed_exprs:
            dep_dag.add_node(cid)
        edges_out: List[Tuple[str, str]] = []
        for cid, (c_expr, _) in computed_exprs.items():
            for sym in sorted(c_expr.free_symbols, key=lambda s: s.name):
                sname = sym.name
                if sname in all_known_ids and sname != cid:
                    edges_out.append((sname, cid))
                    if sname in computed_exprs:
                        dep_dag.add_edge(sname, cid)

        eval_state = dict(nominal_env)
        topo_computed = list(nx.topological_sort(dep_dag)) if nx.is_directed_acyclic_graph(dep_dag) else list(computed_exprs.keys())
        for cid in topo_computed:
            c_expr, _ = computed_exprs[cid]
            subs_d = {sp.Symbol(k, real=True): v for k, v in eval_state.items()}
            for s in c_expr.free_symbols:
                if s.name in eval_state:
                    subs_d[s] = eval_state[s.name]
            val_ev = c_expr.evalf(subs=subs_d)
            if getattr(val_ev, "is_real", None) is False:
                raise ValueError(f"Symbolic expression for '{cid}' evaluated to complex value at nominal point.")
            f_ev = float(val_ev)
            if not math.isfinite(f_ev):
                raise ValueError(f"Symbolic expression for '{cid}' evaluated to non-finite value at nominal point.")
            eval_state[cid] = f_ev

        pkg_rel = self._pkg_rel_file(fn_spec.rel_file)
        nodes_out = []
        for cid, (c_expr, c_line) in computed_exprs.items():
            cat_c = "target" if cid == chosen_target else "state"
            nodes_out.append(
                make_verified_node(
                    node_id=cid,
                    category=cat_c,
                    rel_file=pkg_rel,
                    entity=fn_spec.name,
                    lineno=c_line,
                    current_value=eval_state.get(cid, 0.0),
                    symbolic_expr=str(c_expr),
                )
            )
        return nodes_out, edges_out

    @staticmethod
    def _eval_static_branch_truth(test_node: ast.AST, static_env: Dict[str, Any]) -> Optional[bool]:
        """Evaluates `if` test statically when all referenced names belong to `static_env` (`fixed_defaults` + `mod_consts`)."""
        if isinstance(test_node, ast.Constant) and isinstance(test_node.value, bool):
            return test_node.value
        if isinstance(test_node, ast.Name):
            if test_node.id in static_env:
                val = static_env[test_node.id]
                if isinstance(val, (bool, int, float, str)) or val is None:
                    return bool(val)
            return None
        if isinstance(test_node, ast.UnaryOp) and isinstance(test_node.op, ast.Not):
            sub = GenericPackageAdapter._eval_static_branch_truth(test_node.operand, static_env)
            return (not sub) if sub is not None else None
        if isinstance(test_node, ast.BoolOp):
            vals = [GenericPackageAdapter._eval_static_branch_truth(v, static_env) for v in test_node.values]
            if isinstance(test_node.op, ast.And):
                if any(v is False for v in vals):
                    return False
                if all(v is True for v in vals):
                    return True
                return None
            if isinstance(test_node.op, ast.Or):
                if any(v is True for v in vals):
                    return True
                if all(v is False for v in vals):
                    return False
                return None
        if isinstance(test_node, ast.Compare) and len(test_node.ops) == 1 and len(test_node.comparators) == 1:
            ok_l, lv = StaticRepoASTExtractor._eval_static_literal(test_node.left, static_env)
            ok_r, rv = StaticRepoASTExtractor._eval_static_literal(test_node.comparators[0], static_env)
            if ok_l and ok_r:
                op = test_node.ops[0]
                try:
                    if isinstance(op, ast.Is):
                        return lv is rv
                    if isinstance(op, ast.IsNot):
                        return lv is not rv
                    if isinstance(op, ast.Eq):
                        return bool(lv == rv)
                    if isinstance(op, ast.NotEq):
                        return bool(lv != rv)
                    if isinstance(op, ast.In):
                        return bool(lv in rv)
                    if isinstance(op, ast.NotIn):
                        return bool(lv not in rv)
                except Exception:
                    return None
        return None

    def _verify_static_l2_ast_soundness(
        self,
        fn_node: ast.FunctionDef,
        mod_consts: Dict[str, Any],
        fixed_defaults: Dict[str, Any],
        helper_specs: Dict[str, Tuple[ast.FunctionDef, Dict[str, Any], Dict[str, Any]]],
        _visited: Optional[Set[int]] = None,
        _depth: int = 0,
    ) -> None:
        """Static scope & call soundness check across ALL reachable AST branches (prevents untaken-branch Sobol crashes)."""
        visited = _visited if _visited is not None else set()
        if id(fn_node) in visited or _depth > 3:
            return
        visited.add(id(fn_node))

        static_env = {**mod_consts, **fixed_defaults}
        local_bound: Set[str] = {
            a.arg
            for a in (
                list(getattr(fn_node.args, "posonlyargs", []))
                + list(fn_node.args.args)
                + list(fn_node.args.kwonlyargs)
            )
        }
        if fn_node.args.vararg is not None:
            local_bound.add(fn_node.args.vararg.arg)
        if fn_node.args.kwarg is not None:
            local_bound.add(fn_node.args.kwarg.arg)

        # Collect all names bound anywhere inside fn_node
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local_bound.add(sub.id)
            elif (isinstance(sub, ast.FunctionDef) and sub is not fn_node) or (
                isinstance(sub, ast.ExceptHandler) and sub.name
            ):
                local_bound.add(sub.name)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                for al in sub.names:
                    if al.name != "*":
                        local_bound.add(al.asname or al.name.split(".")[0])

        allowed_globals = (
            set(mod_consts.keys())
            | set(fixed_defaults.keys())
            | set(helper_specs.keys())
            | set(_SAFE_AST_BUILTINS.keys())
            | {"True", "False", "None", "math", "cmath", "np", "numpy", "copy", "warnings", "scipy"}
        )

        def _check_expr(expr: Optional[ast.AST]) -> None:
            if expr is None:
                return
            if isinstance(expr, ast.Lambda):
                lam_params = {a.arg for a in expr.args.args + getattr(expr.args, "posonlyargs", []) + expr.args.kwonlyargs}
                local_bound.update(lam_params)
                _check_expr(expr.body)
                return
            if isinstance(expr, ast.IfExp):
                b_tr = self._eval_static_branch_truth(expr.test, static_env)
                if b_tr is True:
                    _check_expr(expr.body)
                    return
                if b_tr is False:
                    _check_expr(expr.orelse)
                    return
                _check_expr(expr.test)
                _check_expr(expr.body)
                _check_expr(expr.orelse)
                return
            if isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load):
                if expr.id.startswith("__"):
                    raise UnsupportedSimulationConstructError(f"Disallowed identifier '{expr.id}'.")
                if expr.id not in local_bound and expr.id not in allowed_globals:
                    raise NameError(f"Unknown identifier '{expr.id}' in safe AST simulation.")
                return
            if isinstance(expr, ast.Call):
                for ca in expr.args:
                    _check_expr(ca)
                for kw in expr.keywords:
                    _check_expr(kw.value)
                if isinstance(expr.func, ast.Name):
                    fid = expr.func.id
                    if fid not in local_bound:
                        if fid in mod_consts:
                            t_fn = mod_consts[fid]
                            if not (
                                isinstance(t_fn, _StaticEnumMeta)
                                or (callable(t_fn) and id(t_fn) in _ALL_SAFE_CALLABLE_IDS)
                            ):
                                if fid not in helper_specs and fid not in _SAFE_AST_BUILTINS:
                                    raise UnsupportedSimulationConstructError(
                                        f"Disallowed call in safe AST simulation: {ast.dump(expr.func)}"
                                    )
                        elif fid in helper_specs:
                            h_n, h_c, h_d = helper_specs[fid]
                            h_mod_k = self.extractor._helper_module_keys.get(id(h_n))
                            next_h = self.extractor._per_module_helpers.get(h_mod_k, helper_specs) if h_mod_k else helper_specs
                            self._verify_static_l2_ast_soundness(
                                h_n, h_c, h_d, next_h, _visited=visited, _depth=_depth + 1
                            )
                        elif fid not in _SAFE_AST_BUILTINS or not callable(_SAFE_AST_BUILTINS[fid]):
                            raise UnsupportedSimulationConstructError(
                                f"Disallowed call in safe AST simulation: {ast.dump(expr.func)}"
                            )
                    return
                _check_expr(expr.func)
                return
            for child in ast.iter_child_nodes(expr):
                _check_expr(child)

        def _check_stmts(stmts: Sequence[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.Yield, ast.YieldFrom)):
                    raise UnsupportedSimulationConstructError("Generator unsupported in safe AST simulation.")
                if isinstance(st, ast.If):
                    b_val = self._eval_static_branch_truth(st.test, static_env)
                    if b_val is True:
                        _check_stmts(st.body)
                    elif b_val is False:
                        _check_stmts(st.orelse)
                    else:
                        _check_expr(st.test)
                        if not StaticRepoASTExtractor._is_pure_raise_branch(st.body):
                            _check_stmts(st.body)
                        if not StaticRepoASTExtractor._is_pure_raise_branch(st.orelse):
                            _check_stmts(st.orelse)
                elif isinstance(st, (ast.For, ast.While)):
                    if isinstance(st, ast.For):
                        _check_expr(st.iter)
                    else:
                        _check_expr(st.test)
                    _check_stmts(st.body)
                    _check_stmts(st.orelse)
                elif isinstance(st, ast.Try):
                    _check_stmts(st.body)
                    for h in st.handlers:
                        _check_stmts(h.body)
                    _check_stmts(st.orelse)
                    _check_stmts(st.finalbody)
                elif isinstance(st, ast.FunctionDef):
                    for d_n in st.args.defaults:
                        _check_expr(d_n)
                    for kd_n in st.args.kw_defaults:
                        if kd_n is not None:
                            _check_expr(kd_n)
                elif isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return)):
                    _check_expr(st.value)
                elif isinstance(st, ast.Expr):
                    if not (isinstance(st.value, ast.Constant) and isinstance(st.value.value, str)):
                        _check_expr(st.value)
                elif isinstance(st, ast.Assert):
                    _check_expr(st.test)

        _check_stmts(fn_node.body)

    def _build_safe_simulation_nodes(
        self,
        *,
        fn_spec: ExtractedFunctionSpec,
        clean_body: List[ast.stmt],
        mod_consts: Dict[str, Any],
        active_params: List[str],
        fixed_defaults: Dict[str, Any],
        dtypes_map: Dict[str, str],
        merged_bounds_map: Dict[str, Dict[str, Optional[float]]],
        nominal_env: Dict[str, float],
        sidecar_sub: Optional[SubmodelSidecarSpec],
        target_hint: Optional[str],
    ) -> Tuple[List[Any], List[Tuple[str, str]], Dict[str, Tuple[List[str], Callable[..., Any]]]]:
        """Construye nodos respaldados por `_SafeSimulationASTInterpreter` (`SAMPLED_VERIFIED`) para funciones `L2`."""
        loc_helpers = self.extractor._per_module_helpers.get(fn_spec.module_key, {})
        self._verify_static_l2_ast_soundness(
            fn_spec.ast_node,
            mod_consts,
            fixed_defaults,
            loc_helpers,
        )
        qual_fn_key = f"{fn_spec.rel_file}:{fn_spec.name}"
        sim_fn = self.extractor.build_safe_simulation_callable(
            qual_fn_key,
            active_param_order=active_params,
            fixed_defaults=fixed_defaults,
            param_data_types=dtypes_map,
        ) or self.extractor.build_safe_simulation_callable(
            fn_spec.name,
            active_param_order=active_params,
            fixed_defaults=fixed_defaults,
            param_data_types=dtypes_map,
        )
        if sim_fn is None:
            raise ValueError(f"Could not construct safe AST simulation callable for '{fn_spec.name}'.")

        ordered_params = list(active_params)
        nom_args = [nominal_env[p] for p in ordered_params]
        nom_ret = sim_fn(*nom_args)

        # Multi-point compile-time soundness probe across perturbed points to catch untaken-branch
        # capability errors (`UnsupportedSimulationConstructError`, `NameError`) or non-scalar returns!
        probe_scales = (0.65, 0.85, 1.15, 1.45, 0.35, 2.15)
        expect_dict = isinstance(nom_ret, dict)
        nom_is_real_scalar = (not expect_dict) and self._unwrap_scalar_return(nom_ret)[0]
        if not expect_dict and not nom_is_real_scalar:
            raise ValueError(
                f"Safe AST simulation of '{fn_spec.name}' returned unsupported type '{type(nom_ret).__name__}'."
            )
        for p_idx, scale in enumerate(probe_scales):
            p_args: List[float] = []
            for j_idx, p_id in enumerate(ordered_params):
                base_v = nominal_env[p_id]
                dt_p = dtypes_map[p_id]
                b_p = merged_bounds_map[p_id]
                lb_p, ub_p = b_p.get("min"), b_p.get("max")
                eff_scale = scale if (j_idx + p_idx) % 2 == 0 else (2.0 - scale if scale < 1.8 else 0.75)
                cand_v = base_v * eff_scale if abs(base_v) > 1e-9 else (0.25 * (p_idx + 1))
                if lb_p is not None and ub_p is not None and ub_p > lb_p:
                    frac_p = ((p_idx + 1) * 0.13 + j_idx * 0.29) % 0.8 + 0.1
                    cand_v = lb_p + frac_p * (ub_p - lb_p)
                elif lb_p is not None and cand_v <= lb_p:
                    cand_v = lb_p + max(0.1, 0.25 * (p_idx + 1))
                elif ub_p is not None and cand_v >= ub_p:
                    cand_v = ub_p - max(0.1, 0.25 * (p_idx + 1))
                if dt_p == "boolean":
                    cand_v = float(p_idx % 2)
                elif dt_p == "discrete":
                    cand_v = float(int(round(cand_v)))
                    if lb_p is not None and cand_v < lb_p:
                        cand_v = float(int(math.ceil(lb_p)))
                    if ub_p is not None and cand_v > ub_p:
                        cand_v = float(int(math.floor(ub_p)))
                p_args.append(cand_v)
            try:
                p_ret = sim_fn(*p_args)
            except (UnsupportedSimulationConstructError, NameError):
                raise
            except Exception:
                continue
            if expect_dict:
                if not isinstance(p_ret, dict):
                    raise ValueError(
                        f"Safe AST simulation of '{fn_spec.name}' returned inconsistent type '{type(p_ret).__name__}'."
                    )
            else:
                ok_pr, _ = self._unwrap_scalar_return(p_ret)
                if not ok_pr and isinstance(p_ret, (tuple, list, set, dict)):
                    raise ValueError(
                        f"Safe AST simulation of '{fn_spec.name}' returned unsupported type '{type(p_ret).__name__}'."
                    )

        loaded_in_body = self._collect_loaded_names(clean_body)
        connected_params = [p for p in ordered_params if p in loaded_in_body]

        pkg_rel = self._pkg_rel_file(fn_spec.rel_file)
        ret_key_lines = self._extract_return_dict_key_lines(clean_body)

        # Detectar variables locales muertas top-level (asignadas y jamás leídas ni retornadas)
        dead_local_nodes = []
        edges_out: List[Tuple[str, str]] = []
        for stmt in clean_body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                v_local = stmt.targets[0].id
                if not v_local.startswith("_") and v_local not in ordered_params and v_local not in loaded_in_body:
                    sym_local_str: Optional[str] = None
                    try:
                        c_loc = _SoundASTFunctionToSymPy(
                            {},
                            mod_consts,
                            self.extractor._helper_ast_map,
                            local_helpers=self.extractor._per_module_helpers.get(fn_spec.module_key, {}),
                        )
                        for p in ordered_params:
                            c_loc.env[p] = sp.Symbol(p, real=True)
                        e_loc = c_loc.eval_expr(stmt.value)
                        if isinstance(e_loc, sp.Expr) and all(s.name in ordered_params for s in e_loc.free_symbols):
                            sym_local_str = str(e_loc)
                            for s in e_loc.free_symbols:
                                edges_out.append((s.name, v_local))
                    except Exception:
                        sym_local_str = None
                    dead_local_nodes.append(
                        make_verified_node(
                            node_id=v_local,
                            category="state",
                            rel_file=pkg_rel,
                            entity=fn_spec.name,
                            lineno=getattr(stmt, "lineno", fn_spec.lineno),
                            current_value=0.0,
                            symbolic_expr=sym_local_str,
                        )
                    )

        nodes_out = list(dead_local_nodes)
        bb_map: Dict[str, Tuple[List[str], Callable[..., Any]]] = {}

        if isinstance(nom_ret, dict):
            metric_items: List[Tuple[str, float]] = []
            for k_raw, v_raw in nom_ret.items():
                k_str = str(k_raw).strip()
                if not k_str or k_str in ordered_params or isinstance(v_raw, bool):
                    continue
                ok_v, fv_m = self._unwrap_scalar_return(v_raw)
                if ok_v and fv_m is not None:
                    metric_items.append((k_str, fv_m))
            if not metric_items:
                raise ValueError(f"Safe AST simulation of '{fn_spec.name}' returned dict with zero numeric values.")

            default_tgt = metric_items[-1][0]
            chosen_tgt = default_tgt
            metric_names = {m[0] for m in metric_items}
            if sidecar_sub and sidecar_sub.target and sidecar_sub.target in metric_names:
                chosen_tgt = sidecar_sub.target
            elif target_hint and target_hint in metric_names:
                chosen_tgt = target_hint

            for m_name, m_nom in metric_items:
                cat_m = "target" if m_name == chosen_tgt else "state"
                nodes_out.append(
                    make_verified_node(
                        node_id=m_name,
                        category=cat_m,
                        rel_file=pkg_rel,
                        entity=fn_spec.name,
                        lineno=ret_key_lines.get(m_name, fn_spec.end_lineno),
                        current_value=m_nom,
                        symbolic_expr=None,
                    )
                )
                for ap in connected_params:
                    edges_out.append((ap, m_name))

                def _make_dict_proj(key_sel: str) -> Callable[..., float]:
                    def _proj(*xs: Any) -> float:
                        res_d = sim_fn(*xs)
                        ok_d, fv_d = self._unwrap_scalar_return(res_d[key_sel])
                        if not ok_d or fv_d is None:
                            raise ValueError(f"Non-finite or non-scalar dict metric '{key_sel}'.")
                        return fv_d

                    return _proj

                bb_map[m_name] = (list(ordered_params), _make_dict_proj(m_name))

        else:
            ok_sc, val_f = self._unwrap_scalar_return(nom_ret)
            if not ok_sc or val_f is None:
                raise ValueError(
                    f"Safe AST simulation of '{fn_spec.name}' returned unsupported type '{type(nom_ret).__name__}'."
                )
            out_id = (
                sidecar_sub.target
                if (sidecar_sub and sidecar_sub.target and sidecar_sub.target not in ordered_params)
                else fn_spec.name
            )
            nodes_out.append(
                make_verified_node(
                    node_id=out_id,
                    category="target",
                    rel_file=pkg_rel,
                    entity=fn_spec.name,
                    lineno=fn_spec.end_lineno,
                    current_value=val_f,
                    symbolic_expr=None,
                )
            )
            for ap in connected_params:
                edges_out.append((ap, out_id))

            def _scalar_wrap(*xs: Any) -> float:
                rv = sim_fn(*xs)
                ok_r, fv_r = self._unwrap_scalar_return(rv)
                if not ok_r or fv_r is None:
                    raise ValueError(f"Non-finite or non-scalar return value in '{fn_spec.name}'.")
                return fv_r

            bb_map[out_id] = (list(ordered_params), _scalar_wrap)

        return nodes_out, edges_out, bb_map

    @staticmethod
    def _validate_sidecar_against_ast(
        *,
        sidecar_sub: SubmodelSidecarSpec,
        nodes_by_id: Dict[str, Any],
        param_set: Set[str],
    ) -> None:
        avail_all = sorted(nodes_by_id.keys())
        avail_params = sorted(param_set)

        # 1. Validar target
        if sidecar_sub.target and sidecar_sub.target not in nodes_by_id:
            raise ContractASTMismatchError(
                f"Target '{sidecar_sub.target}' declared in actordb sidecar for submodel '{sidecar_sub.name}' "
                f"does not exist in extracted AST actors {avail_all}.",
                submodel=sidecar_sub.name,
                missing_identifiers=[sidecar_sub.target],
                available_actors=avail_all,
            )

        # 2. Validar controls y exogenous (deben existir y ser hojas de entrada del AST)
        missing_roles: List[str] = []
        non_leaf_roles: List[str] = []
        for c_id in sidecar_sub.controls:
            if c_id not in nodes_by_id:
                missing_roles.append(c_id)
            elif c_id not in param_set:
                non_leaf_roles.append(c_id)
        for e_id in sidecar_sub.exogenous:
            if e_id not in nodes_by_id:
                missing_roles.append(e_id)
            elif e_id not in param_set:
                non_leaf_roles.append(e_id)

        if missing_roles:
            raise ContractASTMismatchError(
                f"Sidecar submodel '{sidecar_sub.name}' declares actor(s) {missing_roles} in controls/exogenous "
                f"that do not exist in Python AST parameters {avail_params}.",
                submodel=sidecar_sub.name,
                missing_identifiers=missing_roles,
                available_actors=avail_all,
            )
        if non_leaf_roles:
            raise ContractASTMismatchError(
                f"Sidecar submodel '{sidecar_sub.name}' declares computed state/target actor(s) {non_leaf_roles} "
                f"as leaf controls/exogenous. Only function input parameters {avail_params} can be leaf roles.",
                submodel=sidecar_sub.name,
                missing_identifiers=non_leaf_roles,
                available_actors=avail_params,
            )

        # 3. Validar bounds sueltos
        missing_bounds = [bk for bk in sidecar_sub.extra_bounds if bk not in nodes_by_id]
        if missing_bounds:
            raise ContractASTMismatchError(
                f"Sidecar submodel '{sidecar_sub.name}' declares bounds for unknown actor(s) {missing_bounds}. "
                f"Available AST actors: {avail_all}",
                submodel=sidecar_sub.name,
                missing_identifiers=missing_bounds,
                available_actors=avail_all,
            )

        # 4. Validar identificadores dentro de cada expresión de constraint/invariant
        for c_obj in sidecar_sub.constraints:
            c_vars = _extract_formula_identifiers(c_obj.expression)
            missing_c = [v for v in c_vars if v not in nodes_by_id]
            if missing_c:
                raise ContractASTMismatchError(
                    f"Constraint '{c_obj.id}' ('{c_obj.expression}') in submodel '{sidecar_sub.name}' "
                    f"references unknown AST actor(s) {missing_c}. Available AST actors: {avail_all}",
                    submodel=sidecar_sub.name,
                    missing_identifiers=missing_c,
                    available_actors=avail_all,
                )

    def build_causal_graph(
        self,
        submodel: Optional[str] = None,
        target_hint: Optional[str] = None,
        actor_hints: Optional[Sequence[str]] = None,
        file_hint: Optional[str] = None,
    ) -> CausalGraph:
        chosen = submodel or self.infer_submodel(
            target_id=target_hint,
            actor_hints=actor_hints,
            file_hint=file_hint,
        )
        return self._compile_submodel_graph(chosen, target_hint=target_hint, file_hint=file_hint)
