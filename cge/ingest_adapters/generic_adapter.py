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
import collections as _py_collections
import copy as _py_copy
import functools as _py_functools
import itertools as _py_itertools
import json
import keyword
import math
import operator as _py_operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
import sympy as sp
import yaml
from scipy import stats as _scipy_stats

from ..schema import CausalGraph, Constraint
from .base import (
    _ALL_SAFE_CALLABLE_IDS,
    _SAFE_AST_BUILTINS,
    _SAFE_CMATH_MODULE_EXPORTS,
    _SAFE_COLLECTIONS_EXPORTS,
    _SAFE_COPY_EXPORTS,
    _SAFE_MATH_FUNCS,
    _SAFE_MATH_MODULE_EXPORTS,
    _SAFE_NUMPY_ATTRS,
    _SAFE_SCIPY_FFT_PROXY,
    _SAFE_SCIPY_INTEGRATE_PROXY,
    _SAFE_SCIPY_INTERPOLATE_PROXY,
    _SAFE_SCIPY_LINALG_PROXY,
    _SAFE_SCIPY_OPTIMIZE_PROXY,
    _SAFE_SCIPY_SPECIAL_PROXY,
    _SAFE_SCIPY_STATS_ATTRS,
    _UNSET_SENTINEL,
    ExtractedFunctionSpec,
    StaticRepoASTExtractor,
    UnsupportedSimulationConstructError,
    _build_safe_dist_proxy,
    _ReturnSignal,
    _SafeClosureCallable,
    _SafeSimulationASTInterpreter,
    _SoundASTFunctionToSymPy,
    _StaticEnumMember,
    _StaticEnumMeta,
    _StaticModuleProxy,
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


def _vanguard_np_asarray(x: Any, dtype: Any = None, **kwargs: Any) -> np.ndarray:
    if "ndmin" in kwargs:
        ndmin = int(kwargs.pop("ndmin"))
        return np.array(x, dtype=dtype, ndmin=ndmin, **kwargs)
    return np.asarray(x, dtype=dtype, **kwargs)


def _vanguard_np_array(x: Any, dtype: Any = None, copy: Any = True, **kwargs: Any) -> np.ndarray:
    if copy is False:
        if "ndmin" in kwargs:
            ndmin = int(kwargs.pop("ndmin"))
            return np.array(x, dtype=dtype, ndmin=ndmin, **kwargs)
        return np.asarray(x, dtype=dtype, **kwargs)
    return np.array(x, dtype=dtype, copy=copy, **kwargs)


@dataclass(frozen=True)
class _StaticFieldMarker:
    """Static representation of `dataclasses.field(default=..., default_factory=...)`."""

    has_default: bool = False
    default_val: Any = None
    factory_kind: Optional[str] = None


def _safe_dataclass_field(
    *,
    default: Any = _UNSET_SENTINEL,
    default_factory: Any = _UNSET_SENTINEL,
    **_kwargs: Any,
) -> _StaticFieldMarker:
    if default_factory is not _UNSET_SENTINEL:
        if default_factory is list:
            return _StaticFieldMarker(has_default=True, factory_kind="list")
        if default_factory is dict:
            return _StaticFieldMarker(has_default=True, factory_kind="dict")
        if default_factory is set:
            return _StaticFieldMarker(has_default=True, factory_kind="set")
        if default_factory is tuple:
            return _StaticFieldMarker(has_default=True, factory_kind="tuple")
    if default is not _UNSET_SENTINEL:
        return _StaticFieldMarker(has_default=True, default_val=default)
    return _StaticFieldMarker(has_default=False)


def _safe_dataclass_decorator(cls: Any = None, **_kwargs: Any) -> Any:
    if cls is not None:
        return cls
    return lambda c: c


def _safe_asdict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, _SafeASTInstance):
        out: Dict[str, Any] = {}
        for k, v in obj._attrs.items():
            if not k.startswith("_"):
                out[k] = _safe_asdict(v) if isinstance(v, _SafeASTInstance) else _py_copy.deepcopy(v)
        return out
    if isinstance(obj, _SafeNamedTupleInstance):
        return obj._asdict()
    raise TypeError(f"asdict() should be called on dataclass instances, not {type(obj).__name__}")


def _safe_astuple(obj: Any) -> Tuple[Any, ...]:
    if isinstance(obj, _SafeASTInstance):
        return tuple(v for k, v in obj._attrs.items() if not k.startswith("_"))
    if isinstance(obj, _SafeNamedTupleInstance):
        return tuple(obj)
    raise TypeError(f"astuple() should be called on dataclass instances, not {type(obj).__name__}")


def _safe_tqdm_passthrough(iterable: Any, *_args: Any, **_kwargs: Any) -> Any:
    return iterable


_EXTRA_SCIPY_DIST_NAMES: Tuple[str, ...] = (
    "randint",
    "bernoulli",
    "cauchy",
    "laplace",
    "logistic",
    "pareto",
    "rayleigh",
    "triang",
    "truncnorm",
    "gumbel_r",
    "gumbel_l",
    "invgauss",
    "erlang",
    "zipf",
    "nhypergeom",
)

_EXTRA_SCIPY_STATS_FUNCS: Tuple[str, ...] = (
    "chi2_contingency",
    "fisher_exact",
    "ttest_ind_from_stats",
    "ttest_1samp",
    "ttest_ind",
    "pearsonr",
    "spearmanr",
    "linregress",
    "binomtest",
    "kstest",
    "zscore",
    "iqr",
    "sem",
    "skew",
    "kurtosis",
    "boxcox",
)


def _build_extended_dist_proxy(dist_name: str, dist_obj: Any) -> _StaticModuleProxy:
    base_p = _build_safe_dist_proxy(dist_name, dist_obj)
    extra_m = {
        m: getattr(dist_obj, m)
        for m in ("expect", "moment", "entropy", "support")
        if hasattr(dist_obj, m)
    }
    return _StaticModuleProxy(f"scipy.stats.{dist_name}", {**base_p._attrs, **extra_m})


_VANGUARD_SCIPY_STATS_ATTRS: Dict[str, Any] = {
    **_SAFE_SCIPY_STATS_ATTRS,
    **{
        dname: _build_extended_dist_proxy(dname, getattr(_scipy_stats, dname))
        for dname in _EXTRA_SCIPY_DIST_NAMES
        if hasattr(_scipy_stats, dname)
    },
    **{
        fname: getattr(_scipy_stats, fname)
        for fname in _EXTRA_SCIPY_STATS_FUNCS
        if hasattr(_scipy_stats, fname)
    },
}
# Upgrade existing base dist proxies with expect/moment/entropy as well
for _k_st, _v_st in list(_VANGUARD_SCIPY_STATS_ATTRS.items()):
    if isinstance(_v_st, _StaticModuleProxy) and hasattr(_scipy_stats, _k_st):
        _VANGUARD_SCIPY_STATS_ATTRS[_k_st] = _build_extended_dist_proxy(_k_st, getattr(_scipy_stats, _k_st))

_VANGUARD_NUMPY_ATTRS: Dict[str, Any] = {
    **_SAFE_NUMPY_ATTRS,
    "asarray": _vanguard_np_asarray,
    "array": _vanguard_np_array,
    "logspace": np.logspace,
    "geomspace": np.geomspace,
    "meshgrid": np.meshgrid,
    "gradient": np.gradient,
    "ptp": np.ptp,
    "histogram": np.histogram,
    "nanpercentile": np.nanpercentile,
    "nanmedian": np.nanmedian,
    "logical_and": np.logical_and,
    "logical_or": np.logical_or,
    "logical_not": np.logical_not,
    "equal": np.equal,
    "not_equal": np.not_equal,
    "greater": np.greater,
    "greater_equal": np.greater_equal,
    "less": np.less,
    "less_equal": np.less_equal,
    "real": np.real,
    "imag": np.imag,
    "conj": np.conj,
    "conjugate": np.conjugate,
    "angle": np.angle,
    "sinc": np.sinc,
    "i0": np.i0,
    "select": np.select,
    "polyfit": np.polyfit,
    "pad": np.pad,
    "roll": np.roll,
    "tile": np.tile,
    "repeat": np.repeat,
    "stack": np.stack,
    "outer": np.outer,
    "inner": np.inner,
}
if hasattr(np, "trapezoid"):
    _VANGUARD_NUMPY_ATTRS["trapezoid"] = np.trapezoid
    _VANGUARD_NUMPY_ATTRS.setdefault("trapz", np.trapezoid)
elif hasattr(np, "trapz"):
    _VANGUARD_NUMPY_ATTRS["trapz"] = np.trapz

_VANGUARD_NUMPY_PROXY = _StaticModuleProxy("numpy", _VANGUARD_NUMPY_ATTRS)
_VANGUARD_SCIPY_STATS_PROXY = _StaticModuleProxy("scipy.stats", _VANGUARD_SCIPY_STATS_ATTRS)
_VANGUARD_SCIPY_ROOT_PROXY = _StaticModuleProxy(
    "scipy",
    {
        "stats": _VANGUARD_SCIPY_STATS_PROXY,
        "special": _SAFE_SCIPY_SPECIAL_PROXY,
        "integrate": _SAFE_SCIPY_INTEGRATE_PROXY,
        "optimize": _SAFE_SCIPY_OPTIMIZE_PROXY,
        "linalg": _SAFE_SCIPY_LINALG_PROXY,
        "interpolate": _SAFE_SCIPY_INTERPOLATE_PROXY,
        "fft": _SAFE_SCIPY_FFT_PROXY,
    },
)

_SAFE_FUNCTOOLS_EXPORTS: Dict[str, Any] = {
    "wraps": lambda _f: (lambda w: w),
    "lru_cache": lambda *_a, **_kw: (lambda f: f) if (not _a or not callable(_a[0])) else _a[0],
    "cache": lambda f: f,
    "reduce": _py_functools.reduce,
    "partial": _py_functools.partial,
}
_SAFE_FUNCTOOLS_PROXY = _StaticModuleProxy("functools", _SAFE_FUNCTOOLS_EXPORTS)

_SAFE_OPERATOR_EXPORTS: Dict[str, Any] = {
    "add": _py_operator.add,
    "sub": _py_operator.sub,
    "mul": _py_operator.mul,
    "truediv": _py_operator.truediv,
    "floordiv": _py_operator.floordiv,
    "mod": _py_operator.mod,
    "pow": _py_operator.pow,
    "neg": _py_operator.neg,
    "abs": _py_operator.abs,
    "eq": _py_operator.eq,
    "ne": _py_operator.ne,
    "lt": _py_operator.lt,
    "le": _py_operator.le,
    "gt": _py_operator.gt,
    "ge": _py_operator.ge,
    "itemgetter": _py_operator.itemgetter,
    "attrgetter": _py_operator.attrgetter,
}
_SAFE_OPERATOR_PROXY = _StaticModuleProxy("operator", _SAFE_OPERATOR_EXPORTS)

_SAFE_DATACLASSES_EXPORTS: Dict[str, Any] = {
    "dataclass": _safe_dataclass_decorator,
    "field": _safe_dataclass_field,
    "asdict": _safe_asdict,
    "astuple": _safe_astuple,
}
_SAFE_DATACLASSES_PROXY = _StaticModuleProxy("dataclasses", _SAFE_DATACLASSES_EXPORTS)

_SAFE_TYPING_EXPORTS: Dict[str, Any] = {
    "Any": object,
    "Optional": object,
    "Union": object,
    "Tuple": tuple,
    "List": list,
    "Dict": dict,
    "Set": set,
    "FrozenSet": frozenset,
    "Sequence": list,
    "Iterable": object,
    "Iterator": object,
    "Generator": object,
    "Mapping": dict,
    "MutableMapping": dict,
    "Callable": object,
    "NamedTuple": "NamedTuple",
    "Literal": object,
    "Final": object,
    "ClassVar": object,
    "Type": type,
    "TypeVar": lambda name, *_a, **_kw: name,
    "cast": lambda _t, val: val,
}
_SAFE_TYPING_PROXY = _StaticModuleProxy("typing", _SAFE_TYPING_EXPORTS)

_SAFE_ABC_EXPORTS: Dict[str, Any] = {
    "ABC": object,
    "ABCMeta": type,
    "abstractmethod": lambda f: f,
}
_SAFE_ABC_PROXY = _StaticModuleProxy("abc", _SAFE_ABC_EXPORTS)

_SAFE_TQDM_EXPORTS: Dict[str, Any] = {
    "tqdm": _safe_tqdm_passthrough,
    "trange": range,
}
_SAFE_TQDM_PROXY = _StaticModuleProxy("tqdm", _SAFE_TQDM_EXPORTS)

_VANGUARD_COLLECTIONS_EXPORTS: Dict[str, Any] = {
    **_SAFE_COLLECTIONS_EXPORTS,
    "namedtuple": _py_collections.namedtuple,
    "deque": _py_collections.deque,
    "OrderedDict": _py_collections.OrderedDict,
}
_VANGUARD_COLLECTIONS_PROXY = _StaticModuleProxy("collections", _VANGUARD_COLLECTIONS_EXPORTS)

_VANGUARD_SAFE_CALLABLE_IDS: Set[int] = set(_ALL_SAFE_CALLABLE_IDS) | {
    id(obj)
    for mapping in (
        _VANGUARD_NUMPY_ATTRS,
        _VANGUARD_SCIPY_STATS_ATTRS,
        _SAFE_FUNCTOOLS_EXPORTS,
        _SAFE_OPERATOR_EXPORTS,
        _SAFE_DATACLASSES_EXPORTS,
        _SAFE_TYPING_EXPORTS,
        _SAFE_ABC_EXPORTS,
        _SAFE_TQDM_EXPORTS,
        _VANGUARD_COLLECTIONS_EXPORTS,
    )
    for obj in mapping.values()
    if callable(obj)
}
for _vp in _VANGUARD_SCIPY_STATS_ATTRS.values():
    if isinstance(_vp, _StaticModuleProxy):
        for _vf in _vp._attrs.values():
            if callable(_vf):
                _VANGUARD_SAFE_CALLABLE_IDS.add(id(_vf))


@dataclass
class _StaticFieldSpec:
    """Field metadata extracted statically from a `@dataclass` or `NamedTuple` AST."""

    name: str
    annotation: Optional[ast.AST] = None
    has_default: bool = False
    default_val: Any = None
    factory_kind: Optional[str] = None

    def make_default(self) -> Any:
        if self.factory_kind == "list":
            return []
        if self.factory_kind == "dict":
            return {}
        if self.factory_kind == "set":
            return set()
        if self.factory_kind == "tuple":
            return ()
        return _py_copy.deepcopy(self.default_val)


class _SafeNamedTupleInstance(tuple):
    """Pure static `NamedTuple` value-object supporting both tuple indexing and attribute access."""

    _cls_type: Any
    _field_names: Tuple[str, ...]

    def __new__(cls, cls_type: Any, field_names: Sequence[str], values: Sequence[Any]) -> "_SafeNamedTupleInstance":
        obj = super().__new__(cls, values)
        obj._cls_type = cls_type
        obj._field_names = tuple(field_names)
        return obj

    def _asdict(self) -> Dict[str, Any]:
        return dict(zip(self._field_names, self, strict=False))

    def __getattr__(self, name: str) -> Any:
        if name in self._field_names:
            return self[self._field_names.index(name)]
        raise AttributeError(f"'{self._cls_type._cls_name}' object has no attribute '{name}'")


class _SafeASTInstance:
    """Pure bounded value/state object instantiated inside `_VanguardSafeASTInterpreter` (zero `exec`/`eval`)."""

    def __init__(self, cls_type: Any, attrs: Optional[Dict[str, Any]] = None) -> None:
        self._cls_type = cls_type
        self._attrs: Dict[str, Any] = dict(attrs or {})

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _SafeASTInstance):
            return (
                self._cls_type._cls_name == other._cls_type._cls_name
                and self._attrs == other._attrs
            )
        return False


class _SuperProxy:
    """Bounded MRO `super()` proxy inside `_VanguardSafeASTInterpreter`."""

    def __init__(self, owner_cls: Any, instance: Any) -> None:
        self.owner_cls = owner_cls
        self.instance = instance


class _BoundedGeneratorSeq:
    """Bounded materialized sequence from a pure generator function (`yield`)."""

    def __init__(self, items: List[Any]) -> None:
        self.items = list(items)

    def __iter__(self):
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


@dataclass
class _SymbolicInstance:
    """Compile-time symbolic representation of a pure `@dataclass` / `NamedTuple` / value-object."""

    cls_type: Any
    fields: Dict[str, Any]


class _StaticClassMeta(type):
    """Metaclass for statically extracted intra-package classes enabling `isinstance(inst, Cls)`."""

    _cls_name: str
    _module_key: str
    _rel_file: str
    _lineno: int
    _end_lineno: int
    _ast_node: ast.ClassDef
    _is_dataclass: bool
    _is_namedtuple: bool
    _base_names: List[str]
    _bases: List[Any]
    _own_fields: List[_StaticFieldSpec]
    _own_consts: Dict[str, Any]
    _own_methods: Dict[str, Tuple[ast.FunctionDef, str, Dict[str, Any], Dict[str, Any]]]
    _own_prop_setters: Dict[str, Tuple[ast.FunctionDef, Dict[str, Any], Dict[str, Any]]]
    _mod_consts: Dict[str, Any]
    _extractor_ref: Any

    def __instancecheck__(cls, instance: object) -> bool:
        if isinstance(instance, (_SafeASTInstance, _SafeNamedTupleInstance)):
            return any(
                c._cls_name == cls._cls_name and c._module_key == cls._module_key
                for c in instance._cls_type.mro_classes()
            )
        return super().__instancecheck__(instance)

    def mro_classes(cls) -> List[Any]:
        seen: List[Any] = []

        def _visit(c: Any) -> None:
            if c in seen:
                return
            seen.append(c)
            for b in getattr(c, "_bases", ()):
                if isinstance(b, _StaticClassMeta):
                    _visit(b)

        _visit(cls)
        return seen

    def all_fields(cls) -> List[_StaticFieldSpec]:
        # Base-first field ordering matching Python dataclasses
        ordered_names: List[str] = []
        by_name: Dict[str, _StaticFieldSpec] = {}
        for c in reversed(cls.mro_classes()):
            for f in c._own_fields:
                if f.name not in by_name:
                    ordered_names.append(f.name)
                by_name[f.name] = f
        return [by_name[n] for n in ordered_names]

    def lookup_method(
        cls,
        name: str,
        after_cls: Any = None,
    ) -> Optional[Tuple[Any, ast.FunctionDef, str, Dict[str, Any], Dict[str, Any]]]:
        mro_list = cls.mro_classes()
        start_idx = 0
        if after_cls is not None:
            for idx, c in enumerate(mro_list):
                if c._cls_name == after_cls._cls_name and c._module_key == after_cls._module_key:
                    start_idx = idx + 1
                    break
        for c in mro_list[start_idx:]:
            if name in c._own_methods:
                fn_n, kind, m_c, m_d = c._own_methods[name]
                eff_c = c._mod_consts if c._mod_consts else m_c
                return (c, fn_n, kind, eff_c, m_d)
        return None

    def lookup_prop_setter(
        cls,
        name: str,
        after_cls: Any = None,
    ) -> Optional[Tuple[Any, ast.FunctionDef, Dict[str, Any], Dict[str, Any]]]:
        mro_list = cls.mro_classes()
        start_idx = 0
        if after_cls is not None:
            for idx, c in enumerate(mro_list):
                if c._cls_name == after_cls._cls_name and c._module_key == after_cls._module_key:
                    start_idx = idx + 1
                    break
        for c in mro_list[start_idx:]:
            if name in c._own_prop_setters:
                fn_n, m_c, m_d = c._own_prop_setters[name]
                eff_c = c._mod_consts if c._mod_consts else m_c
                return (c, fn_n, eff_c, m_d)
        return None

    def lookup_const(cls, name: str) -> Tuple[bool, Any]:
        for c in cls.mro_classes():
            if name in c._own_consts:
                return True, c._own_consts[name]
        return False, None


def _classify_method_decorator(fn_node: ast.FunctionDef) -> Tuple[str, Optional[str]]:
    """Returns `(kind, prop_target)` where `kind` is `instance|staticmethod|classmethod|property|setter|deleter`."""
    for dec in fn_node.decorator_list:
        if isinstance(dec, ast.Name):
            if dec.id == "staticmethod":
                return "staticmethod", None
            if dec.id == "classmethod":
                return "classmethod", None
            if dec.id == "property":
                return "property", None
        elif isinstance(dec, ast.Attribute):
            if dec.attr == "setter" and isinstance(dec.value, ast.Name):
                return "setter", dec.value.id
            if dec.attr == "deleter" and isinstance(dec.value, ast.Name):
                return "deleter", dec.value.id
            if dec.attr in ("staticmethod", "classmethod", "property"):
                return dec.attr, None
    return "instance", None


def _has_dataclass_decorator(cls_node: ast.ClassDef) -> bool:
    for dec in cls_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name) and target.id == "dataclass":
            return True
        if isinstance(target, ast.Attribute) and target.attr == "dataclass":
            return True
    return False


def _make_static_class_type(
    cls_node: ast.ClassDef,
    *,
    module_key: str,
    rel_file: str,
    mod_consts: Dict[str, Any],
    eval_literal_fn: Callable[[ast.AST, Dict[str, Any]], Tuple[bool, Any]],
    extract_defaults_fn: Callable[[ast.FunctionDef, Dict[str, Any]], Dict[str, Any]],
) -> _StaticClassMeta:
    base_names: List[str] = []
    resolved_bases: List[Any] = []
    for b in cls_node.bases:
        b_name: Optional[str] = None
        if isinstance(b, ast.Name):
            b_name = b.id
        elif isinstance(b, ast.Attribute):
            b_name = b.attr
        if b_name:
            base_names.append(b_name)
            b_obj = mod_consts.get(b_name)
            if isinstance(b_obj, _StaticClassMeta):
                resolved_bases.append(b_obj)
            elif b_obj == "NamedTuple" and "NamedTuple" not in base_names:
                base_names.append("NamedTuple")

    is_dc = _has_dataclass_decorator(cls_node)
    is_nt = "NamedTuple" in base_names

    own_consts: Dict[str, Any] = {}
    own_fields: List[_StaticFieldSpec] = []
    own_methods: Dict[str, Tuple[ast.FunctionDef, str, Dict[str, Any], Dict[str, Any]]] = {}
    own_setters: Dict[str, Tuple[ast.FunctionDef, Dict[str, Any], Dict[str, Any]]] = {}

    eval_ctx = dict(mod_consts)
    for item in cls_node.body:
        if isinstance(item, ast.Assign):
            ok_v, v_lit = eval_literal_fn(item.value, eval_ctx)
            if ok_v:
                for tgt in item.targets:
                    if isinstance(tgt, ast.Name):
                        own_consts[tgt.id] = v_lit
                        eval_ctx[tgt.id] = v_lit
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            f_name = item.target.id
            # Skip ClassVar annotations from dataclass/NamedTuple instance fields
            ann_tokens: Set[str] = set()
            for sub_a in ast.walk(item.annotation):
                if isinstance(sub_a, ast.Name):
                    ann_tokens.add(sub_a.id)
                elif isinstance(sub_a, ast.Attribute):
                    ann_tokens.add(sub_a.attr)
            if "ClassVar" in ann_tokens:
                if item.value is not None:
                    ok_cv, cv_val = eval_literal_fn(item.value, eval_ctx)
                    if ok_cv:
                        own_consts[f_name] = cv_val
                        eval_ctx[f_name] = cv_val
                continue
            has_def = False
            def_val: Any = None
            fac_kind: Optional[str] = None
            if item.value is not None:
                ok_f, f_val = eval_literal_fn(item.value, eval_ctx)
                if ok_f:
                    if isinstance(f_val, _StaticFieldMarker):
                        has_def = f_val.has_default
                        def_val = f_val.default_val
                        fac_kind = f_val.factory_kind
                    else:
                        has_def = True
                        def_val = f_val
                        own_consts[f_name] = f_val
                        eval_ctx[f_name] = f_val
            own_fields.append(
                _StaticFieldSpec(
                    name=f_name,
                    annotation=item.annotation,
                    has_default=has_def,
                    default_val=def_val,
                    factory_kind=fac_kind,
                )
            )
        elif isinstance(item, ast.FunctionDef):
            kind, prop_tgt = _classify_method_decorator(item)
            m_defs = extract_defaults_fn(item, eval_ctx)
            if kind == "setter" and prop_tgt:
                own_setters[prop_tgt] = (item, eval_ctx, m_defs)
            elif kind != "deleter":
                own_methods[item.name] = (item, kind, eval_ctx, m_defs)

    def _call_new(cls_self: Any, *args: Any, **kwargs: Any) -> Any:
        interp = _VanguardSafeASTInterpreter(
            env=dict(cls_self._mod_consts),
            max_loop_steps=5_000,
            helper_specs=(
                cls_self._extractor_ref._per_module_helpers.get(cls_self._module_key, {})
                if cls_self._extractor_ref is not None
                else {}
            ),
            extractor_ref=cls_self._extractor_ref,
        )
        return interp._instantiate_static_class(cls_self, list(args), dict(kwargs))

    ns: Dict[str, Any] = {
        "_cls_name": cls_node.name,
        "_module_key": module_key,
        "_rel_file": rel_file,
        "_lineno": cls_node.lineno,
        "_end_lineno": getattr(cls_node, "end_lineno", cls_node.lineno),
        "_ast_node": cls_node,
        "_is_dataclass": is_dc,
        "_is_namedtuple": is_nt,
        "_base_names": base_names,
        "_bases": resolved_bases,
        "_own_fields": own_fields,
        "_own_consts": own_consts,
        "_own_methods": own_methods,
        "_own_prop_setters": own_setters,
        "_mod_consts": mod_consts,
        "_extractor_ref": None,
        "__new__": _call_new,
    }
    return _StaticClassMeta(cls_node.name, (), ns)


class _VanguardClosureCallable(_SafeClosureCallable):
    """Closure callable spawning `_VanguardSafeASTInterpreter` so closures support pure AST classes."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        exec_state = self._parent._exec_state
        if exec_state[1] >= 16:
            raise UnsupportedSimulationConstructError(
                f"Safe AST simulation exceeded maximum helper call depth (16) at '{self.__name__}'."
            )
        pos_names = [
            a.arg for a in list(getattr(self._args_spec, "posonlyargs", [])) + list(self._args_spec.args)
        ]
        kwonly_names = [a.arg for a in self._args_spec.kwonlyargs]
        sub_env = dict(self._captured_env)
        consumed_kw: Set[str] = set()
        for idx, p_name in enumerate(pos_names):
            if idx < len(args):
                sub_env[p_name] = args[idx]
            elif p_name in kwargs:
                sub_env[p_name] = kwargs[p_name]
                consumed_kw.add(p_name)
            elif p_name in self._defaults_map:
                sub_env[p_name] = self._defaults_map[p_name]
            else:
                raise TypeError(f"Missing required argument '{p_name}' in '{self.__name__}'.")
        if self._args_spec.vararg is not None:
            sub_env[self._args_spec.vararg.arg] = tuple(args[len(pos_names) :])
        for kw_p in kwonly_names:
            if kw_p in kwargs:
                sub_env[kw_p] = kwargs[kw_p]
                consumed_kw.add(kw_p)
            elif kw_p in self._defaults_map:
                sub_env[kw_p] = self._defaults_map[kw_p]
            else:
                raise TypeError(f"Missing required keyword-only argument '{kw_p}' in '{self.__name__}'.")
        if self._args_spec.kwarg is not None:
            sub_env[self._args_spec.kwarg.arg] = {k: v for k, v in kwargs.items() if k not in consumed_kw}

        exec_state[1] += 1
        try:
            sub_interp = _VanguardSafeASTInterpreter(
                env=sub_env,
                max_loop_steps=self._parent.max_loop_steps,
                helper_specs=self._parent.helper_specs,
                call_depth=exec_state[1],
                extractor_ref=self._parent.extractor_ref,
                exec_state=exec_state,
            )
            if self._is_lambda:
                sub_interp._tick()
                return sub_interp.eval_expr(self._body, sub_env)
            return sub_interp.run_body(self._body)
        finally:
            exec_state[1] -= 1


class _VanguardSafeASTInterpreter(_SafeSimulationASTInterpreter):
    """Extended pure AST interpreter supporting `@dataclass`, `NamedTuple`, pure intra-package OOP, and bounded `yield`."""

    def __init__(
        self,
        env: Dict[str, Any],
        max_loop_steps: int = 50_000,
        helper_specs: Optional[Dict[str, Tuple[ast.FunctionDef, Dict[str, Any], Dict[str, Any]]]] = None,
        call_depth: int = 0,
        extractor_ref: Optional[StaticRepoASTExtractor] = None,
        exec_state: Optional[List[int]] = None,
        yield_buffer: Optional[List[Any]] = None,
    ):
        super().__init__(
            env=env,
            max_loop_steps=max_loop_steps,
            helper_specs=helper_specs,
            call_depth=call_depth,
            extractor_ref=extractor_ref,
            exec_state=exec_state,
        )
        self._yield_buffer: Optional[List[Any]] = yield_buffer

    def _helpers_for_class(self, cls_obj: _StaticClassMeta) -> Dict[str, Tuple[ast.FunctionDef, Dict[str, Any], Dict[str, Any]]]:
        if self.extractor_ref is not None and cls_obj._module_key in self.extractor_ref._per_module_helpers:
            return self.extractor_ref._per_module_helpers[cls_obj._module_key]
        return self.helper_specs

    def _invoke_class_fn(
        self,
        owner_cls: _StaticClassMeta,
        fn_node: ast.FunctionDef,
        fn_consts: Dict[str, Any],
        fn_defaults: Dict[str, Any],
        bound_first_arg: Any,
        has_bound_first: bool,
        args: List[Any],
        kwargs: Dict[str, Any],
    ) -> Any:
        if self.call_depth >= 18:
            raise UnsupportedSimulationConstructError(
                f"Safe AST simulation exceeded maximum helper call depth (18) at '{owner_cls._cls_name}.{fn_node.name}'."
            )
        raw_pos = [a.arg for a in list(getattr(fn_node.args, "posonlyargs", [])) + list(fn_node.args.args)]
        kwonly = [a.arg for a in fn_node.args.kwonlyargs]
        sub_env: Dict[str, Any] = dict(fn_consts)
        sub_env["__cge_owner_cls__"] = owner_cls
        eff_args = ([bound_first_arg] + list(args)) if has_bound_first else list(args)
        consumed_kw: Set[str] = set()
        for idx, p_name in enumerate(raw_pos):
            if idx < len(eff_args):
                sub_env[p_name] = eff_args[idx]
            elif p_name in kwargs:
                sub_env[p_name] = kwargs[p_name]
                consumed_kw.add(p_name)
            elif p_name in fn_defaults:
                sub_env[p_name] = _py_copy.deepcopy(fn_defaults[p_name])
            else:
                raise TypeError(
                    f"Missing required argument '{p_name}' in '{owner_cls._cls_name}.{fn_node.name}'."
                )
        if fn_node.args.vararg is not None:
            sub_env[fn_node.args.vararg.arg] = tuple(eff_args[len(raw_pos) :])
        for kw_p in kwonly:
            if kw_p in kwargs:
                sub_env[kw_p] = kwargs[kw_p]
                consumed_kw.add(kw_p)
            elif kw_p in fn_defaults:
                sub_env[kw_p] = _py_copy.deepcopy(fn_defaults[kw_p])
            else:
                raise TypeError(
                    f"Missing required keyword-only argument '{kw_p}' in '{owner_cls._cls_name}.{fn_node.name}'."
                )
        if fn_node.args.kwarg is not None:
            sub_env[fn_node.args.kwarg.arg] = {k: v for k, v in kwargs.items() if k not in consumed_kw}
        elif len(consumed_kw) < len(kwargs):
            extra_k = sorted(set(kwargs.keys()) - consumed_kw)[0]
            raise TypeError(
                f"'{owner_cls._cls_name}.{fn_node.name}()' got an unexpected keyword argument '{extra_k}'"
            )

        self._exec_state[1] += 1
        try:
            sub_interp = _VanguardSafeASTInterpreter(
                env=sub_env,
                max_loop_steps=self.max_loop_steps,
                helper_specs=self._helpers_for_class(owner_cls),
                call_depth=self._exec_state[1],
                extractor_ref=self.extractor_ref,
                exec_state=self._exec_state,
            )
            return sub_interp.run_body(fn_node.body)
        finally:
            self._exec_state[1] -= 1

    def _instantiate_static_class(
        self,
        cls_type: _StaticClassMeta,
        args: List[Any],
        kwargs: Dict[str, Any],
    ) -> Any:
        self._tick()
        if cls_type._is_namedtuple:
            fields_nt = cls_type.all_fields()
            vals_nt: List[Any] = []
            consumed_nt: Set[str] = set()
            for idx, f_spec in enumerate(fields_nt):
                if idx < len(args):
                    vals_nt.append(args[idx])
                elif f_spec.name in kwargs:
                    vals_nt.append(kwargs[f_spec.name])
                    consumed_nt.add(f_spec.name)
                elif f_spec.has_default:
                    vals_nt.append(f_spec.make_default())
                else:
                    raise TypeError(f"Missing required NamedTuple field '{f_spec.name}' for '{cls_type._cls_name}'.")
            if len(args) > len(fields_nt) or len(consumed_nt) < len(kwargs):
                raise TypeError(f"Unexpected arguments constructing NamedTuple '{cls_type._cls_name}'.")
            return _SafeNamedTupleInstance(cls_type, [f.name for f in fields_nt], vals_nt)

        inst = _SafeASTInstance(cls_type)
        init_entry = cls_type.lookup_method("__init__")
        if cls_type._is_dataclass and init_entry is None:
            dc_fields = cls_type.all_fields()
            consumed_dc: Set[str] = set()
            for idx, f_spec in enumerate(dc_fields):
                if idx < len(args):
                    inst._attrs[f_spec.name] = args[idx]
                elif f_spec.name in kwargs:
                    inst._attrs[f_spec.name] = kwargs[f_spec.name]
                    consumed_dc.add(f_spec.name)
                elif f_spec.has_default:
                    inst._attrs[f_spec.name] = f_spec.make_default()
                else:
                    raise TypeError(
                        f"{cls_type._cls_name}.__init__() missing required argument: '{f_spec.name}'"
                    )
            if len(args) > len(dc_fields) or len(consumed_dc) < len(kwargs):
                raise TypeError(f"Unexpected arguments for @dataclass '{cls_type._cls_name}'.")
            post_entry = cls_type.lookup_method("__post_init__")
            if post_entry is not None:
                p_owner, p_fn, _p_kind, p_consts, p_defs = post_entry
                self._invoke_class_fn(p_owner, p_fn, p_consts, p_defs, inst, True, [], {})
            return inst

        if init_entry is not None:
            i_owner, i_fn, _i_kind, i_consts, i_defs = init_entry
            self._invoke_class_fn(i_owner, i_fn, i_consts, i_defs, inst, True, args, kwargs)
            return inst

        if args or kwargs:
            raise TypeError(f"{cls_type._cls_name}() takes no arguments")
        return inst

    def _set_instance_attr(self, inst: _SafeASTInstance, attr_name: str, value: Any) -> None:
        if attr_name.startswith("__"):
            raise UnsupportedSimulationConstructError(f"Disallowed attribute '{attr_name}' in safe AST interpreter.")
        setter_entry = inst._cls_type.lookup_prop_setter(attr_name)
        if setter_entry is not None:
            s_owner, s_fn, s_consts, s_defs = setter_entry
            self._invoke_class_fn(s_owner, s_fn, s_consts, s_defs, inst, True, [value], {})
            return
        inst._attrs[attr_name] = value

    def _get_object_attr(self, recv: Any, attr_name: str) -> Any:
        if attr_name.startswith("__") and attr_name not in ("__slots__", "__init__", "__post_init__"):
            raise UnsupportedSimulationConstructError(f"Disallowed identifier '{attr_name}'.")
        if isinstance(recv, _SafeNamedTupleInstance):
            if attr_name == "_asdict":
                return recv._asdict
            if attr_name in recv._field_names:
                return recv[recv._field_names.index(attr_name)]
            m_nt = recv._cls_type.lookup_method(attr_name)
            if m_nt is not None:
                owner_c, fn_n, kind, m_c, m_d = m_nt
                if kind == "property":
                    return self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv, True, [], {})
                if kind == "staticmethod":
                    return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, None, False, list(a), dict(kw))
                if kind == "classmethod":
                    return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv._cls_type, True, list(a), dict(kw))
                return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv, True, list(a), dict(kw))
            raise AttributeError(f"'{recv._cls_type._cls_name}' object has no attribute '{attr_name}'")

        if isinstance(recv, _SafeASTInstance):
            m_entry = recv._cls_type.lookup_method(attr_name)
            if m_entry is not None and m_entry[2] == "property":
                owner_c, fn_n, _k, m_c, m_d = m_entry
                return self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv, True, [], {})
            if attr_name in recv._attrs:
                return recv._attrs[attr_name]
            if m_entry is not None:
                owner_c, fn_n, kind, m_c, m_d = m_entry
                if kind == "staticmethod":
                    return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, None, False, list(a), dict(kw))
                if kind == "classmethod":
                    return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv._cls_type, True, list(a), dict(kw))
                return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv, True, list(a), dict(kw))
            ok_c, c_val = recv._cls_type.lookup_const(attr_name)
            if ok_c:
                return c_val
            raise AttributeError(f"'{recv._cls_type._cls_name}' object has no attribute '{attr_name}'")

        if isinstance(recv, _StaticClassMeta):
            m_cls = recv.lookup_method(attr_name)
            if m_cls is not None:
                owner_c, fn_n, kind, m_c, m_d = m_cls
                if kind == "staticmethod":
                    return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, None, False, list(a), dict(kw))
                if kind == "classmethod":
                    return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv, True, list(a), dict(kw))
            ok_cc, cc_val = recv.lookup_const(attr_name)
            if ok_cc:
                return cc_val
            raise AttributeError(f"type object '{recv._cls_name}' has no attribute '{attr_name}'")

        if isinstance(recv, _SuperProxy):
            m_sup = recv.instance._cls_type.lookup_method(attr_name, after_cls=recv.owner_cls)
            if m_sup is not None:
                owner_c, fn_n, kind, m_c, m_d = m_sup
                if kind == "property":
                    return self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv.instance, True, [], {})
                if kind == "staticmethod":
                    return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, None, False, list(a), dict(kw))
                if kind == "classmethod":
                    return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv.instance._cls_type, True, list(a), dict(kw))
                return lambda *a, **kw: self._invoke_class_fn(owner_c, fn_n, m_c, m_d, recv.instance, True, list(a), dict(kw))
            raise AttributeError(f"'super' object has no attribute '{attr_name}'")

        raise UnsupportedSimulationConstructError("Unsupported AST expression in safe simulation: Attribute")

    def _bind_target(self, target: ast.AST, value: Any, env: Dict[str, Any]) -> None:
        if isinstance(target, ast.Attribute):
            recv = self.eval_expr(target.value, env)
            if isinstance(recv, _SafeASTInstance):
                self._set_instance_attr(recv, target.attr, value)
                return
            raise UnsupportedSimulationConstructError("Unsupported assignment target in safe AST interpreter: Attribute")
        super()._bind_target(target, value, env)

    def _invoke_helper(self, helper_name: str, args: List[Any], kwargs: Dict[str, Any]) -> Any:
        if self.call_depth >= 18:
            raise UnsupportedSimulationConstructError(
                f"Safe AST simulation exceeded maximum helper call depth (18) at '{helper_name}'."
            )
        h_node, h_consts, h_defaults = self.helper_specs[helper_name]
        h_pos = [
            a.arg
            for a in list(getattr(h_node.args, "posonlyargs", [])) + list(h_node.args.args)
            if a.arg not in ("self", "cls")
        ]
        h_kwonly = [a.arg for a in h_node.args.kwonlyargs]
        sub_env: Dict[str, Any] = dict(h_consts)
        consumed_kw: Set[str] = set()
        for idx, p_name in enumerate(h_pos):
            if idx < len(args):
                sub_env[p_name] = args[idx]
            elif p_name in kwargs:
                sub_env[p_name] = kwargs[p_name]
                consumed_kw.add(p_name)
            elif p_name in h_defaults:
                sub_env[p_name] = _py_copy.deepcopy(h_defaults[p_name])
            else:
                raise TypeError(f"Missing required argument '{p_name}' in helper '{helper_name}'.")
        if h_node.args.vararg is not None:
            sub_env[h_node.args.vararg.arg] = tuple(args[len(h_pos) :])
        for kw_p in h_kwonly:
            if kw_p in kwargs:
                sub_env[kw_p] = kwargs[kw_p]
                consumed_kw.add(kw_p)
            elif kw_p in h_defaults:
                sub_env[kw_p] = _py_copy.deepcopy(h_defaults[kw_p])
            else:
                raise TypeError(f"Missing required keyword-only argument '{kw_p}' in helper '{helper_name}'.")
        if h_node.args.kwarg is not None:
            sub_env[h_node.args.kwarg.arg] = {k: v for k, v in kwargs.items() if k not in consumed_kw}

        next_helpers = self.helper_specs
        if self.extractor_ref is not None:
            target_mod_k = (
                helper_name.split("::", 1)[0]
                if "::" in helper_name
                else self.extractor_ref._helper_module_keys.get(id(h_node))
            )
            if target_mod_k and target_mod_k in self.extractor_ref._per_module_helpers:
                next_helpers = self.extractor_ref._per_module_helpers[target_mod_k]

        is_gen_helper = GenericPackageAdapter._has_yield_value(h_node)
        self._exec_state[1] += 1
        try:
            sub_interp = _VanguardSafeASTInterpreter(
                env=sub_env,
                max_loop_steps=self.max_loop_steps,
                helper_specs=next_helpers,
                call_depth=self._exec_state[1],
                extractor_ref=self.extractor_ref,
                exec_state=self._exec_state,
                yield_buffer=[] if is_gen_helper else None,
            )
            if is_gen_helper:
                return sub_interp.run_generator(h_node.body)
            return sub_interp.run_body(h_node.body)
        finally:
            self._exec_state[1] -= 1

    def eval_expr(self, node: ast.AST, env: Dict[str, Any]) -> Any:
        if isinstance(node, ast.Name):
            if node.id in ("__cge_owner_cls__", "_cge_self"):
                if node.id in env:
                    return env[node.id]
            if node.id.startswith("__"):
                raise UnsupportedSimulationConstructError(f"Disallowed identifier '{node.id}'.")
            if node.id in env:
                return env[node.id]
            if node.id in self.helper_specs:
                h_n, h_c, h_d = self.helper_specs[node.id]
                return _VanguardClosureCallable(self, h_n.args, h_n.body, dict(h_c), dict(h_d), is_lambda=False, name=node.id)
            if node.id in _SAFE_AST_BUILTINS:
                return _SAFE_AST_BUILTINS[node.id]
            if node.id in ("vars", "getattr", "setattr", "super", "hasattr"):
                return node.id
            if node.id in ("Warning", "RuntimeWarning", "UserWarning", "DeprecationWarning", "FutureWarning"):
                return RuntimeWarning
            raise NameError(f"Unknown identifier '{node.id}' in safe AST simulation.")

        if isinstance(node, ast.Lambda):
            defs_l = self._extract_closure_defaults(node.args, env)
            return _VanguardClosureCallable(self, node.args, node.body, dict(env), defs_l, is_lambda=True, name="<lambda>")

        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr not in ("__slots__", "__init__", "__post_init__"):
                raise UnsupportedSimulationConstructError(f"Disallowed identifier '{node.attr}'.")
            if isinstance(node.value, ast.Name) and node.value.id not in env:
                if node.value.id == "math" and node.attr in _SAFE_MATH_MODULE_EXPORTS:
                    return _SAFE_MATH_MODULE_EXPORTS[node.attr]
                if node.value.id == "cmath" and node.attr in _SAFE_CMATH_MODULE_EXPORTS:
                    return _SAFE_CMATH_MODULE_EXPORTS[node.attr]
                if node.value.id in ("np", "numpy") and node.attr in _VANGUARD_NUMPY_ATTRS:
                    return _VANGUARD_NUMPY_ATTRS[node.attr]
            recv = self.eval_expr(node.value, env)
            if isinstance(recv, (_SafeASTInstance, _SafeNamedTupleInstance, _StaticClassMeta, _SuperProxy)):
                return self._get_object_attr(recv, node.attr)
            if isinstance(recv, _StaticEnumMember):
                if node.attr == "value":
                    return recv.value
                if node.attr == "name":
                    return recv.name
            if isinstance(recv, _StaticEnumMeta):
                members = getattr(recv, "_members", {})
                if node.attr in members:
                    return members[node.attr]
            if isinstance(recv, _StaticModuleProxy):
                if node.attr in recv._attrs:
                    return recv._attrs[node.attr]
                if node.attr in recv._helper_names:
                    q_k = recv._helper_names[node.attr]
                    if q_k in self.helper_specs:
                        h_n, h_c, h_d = self.helper_specs[q_k]
                        return _VanguardClosureCallable(self, h_n.args, h_n.body, dict(h_c), dict(h_d), is_lambda=False, name=node.attr)
            if isinstance(recv, (int, float, complex, np.number)) and node.attr in ("real", "imag"):
                return getattr(recv, node.attr)
            if isinstance(recv, np.ndarray) and node.attr in ("ndim", "shape", "size", "dtype", "T", "real", "imag"):
                return getattr(recv, node.attr)
            raise UnsupportedSimulationConstructError("Unsupported AST expression in safe simulation: Attribute")

        if isinstance(node, ast.Call):
            args: List[Any] = []
            for a in node.args:
                if isinstance(a, ast.Starred):
                    args.extend(self.eval_expr(a.value, env))
                else:
                    args.append(self.eval_expr(a, env))
            kwargs: Dict[str, Any] = {}
            for kw in node.keywords:
                if kw.arg is None:
                    kw_map = self.eval_expr(kw.value, env)
                    if not isinstance(kw_map, dict):
                        raise TypeError("Keyword unpacking requires a mapping.")
                    kwargs.update(kw_map)
                else:
                    kwargs[kw.arg] = self.eval_expr(kw.value, env)

            if isinstance(node.func, ast.Name):
                fn_id = node.func.id
                if fn_id == "super" and not kwargs:
                    if len(args) == 0 and "__cge_owner_cls__" in env and "self" in env:
                        return _SuperProxy(env["__cge_owner_cls__"], env["self"])
                    if len(args) == 2 and isinstance(args[0], _StaticClassMeta) and isinstance(args[1], _SafeASTInstance):
                        return _SuperProxy(args[0], args[1])
                if fn_id == "vars" and len(args) == 1 and not kwargs and isinstance(args[0], _SafeASTInstance):
                    return args[0]._attrs
                if fn_id == "getattr" and 2 <= len(args) <= 3 and not kwargs and isinstance(args[1], str):
                    attr_q = args[1]
                    if attr_q.startswith("__") and attr_q != "__slots__":
                        raise UnsupportedSimulationConstructError(f"Disallowed getattr '{attr_q}'.")
                    try:
                        if isinstance(args[0], (_SafeASTInstance, _SafeNamedTupleInstance, _StaticClassMeta, _SuperProxy)):
                            return self._get_object_attr(args[0], attr_q)
                        if isinstance(args[0], _StaticEnumMember) and attr_q in ("value", "name"):
                            return getattr(args[0], attr_q)
                        if isinstance(args[0], _StaticModuleProxy) and attr_q in args[0]._attrs:
                            return args[0]._attrs[attr_q]
                    except AttributeError:
                        if len(args) == 3:
                            return args[2]
                        raise
                if fn_id == "hasattr" and len(args) == 2 and not kwargs and isinstance(args[1], str):
                    attr_h = args[1]
                    if attr_h.startswith("__"):
                        return False
                    if isinstance(args[0], (_SafeASTInstance, _SafeNamedTupleInstance, _StaticClassMeta, _SuperProxy)):
                        try:
                            self._get_object_attr(args[0], attr_h)
                            return True
                        except Exception:
                            return False
                    return hasattr(args[0], attr_h)
                if (
                    fn_id == "setattr"
                    and len(args) == 3
                    and not kwargs
                    and isinstance(args[0], _SafeASTInstance)
                    and isinstance(args[1], str)
                ):
                    self._set_instance_attr(args[0], args[1], args[2])
                    return None

                if fn_id in env:
                    target_fn = env[fn_id]
                    if isinstance(target_fn, _StaticClassMeta):
                        return self._instantiate_static_class(target_fn, args, kwargs)
                    if isinstance(target_fn, (_SafeClosureCallable, _StaticEnumMeta)) or (
                        callable(target_fn) and id(target_fn) in _VANGUARD_SAFE_CALLABLE_IDS
                    ):
                        return target_fn(*args, **kwargs)
                    if callable(target_fn) and getattr(target_fn, "__module__", "") == __name__:
                        return target_fn(*args, **kwargs)
                if fn_id in self.helper_specs:
                    return self._invoke_helper(fn_id, args, kwargs)
                if fn_id in _SAFE_AST_BUILTINS:
                    return _SAFE_AST_BUILTINS[fn_id](*args, **kwargs)

            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if isinstance(node.func.value, ast.Name) and node.func.value.id not in env:
                    v_id = node.func.value.id
                    if v_id == "math" and attr in _SAFE_MATH_FUNCS:
                        return _SAFE_MATH_FUNCS[attr](*args, **kwargs)
                    if v_id == "cmath" and attr in _SAFE_CMATH_MODULE_EXPORTS and callable(_SAFE_CMATH_MODULE_EXPORTS[attr]):
                        return _SAFE_CMATH_MODULE_EXPORTS[attr](*args, **kwargs)
                    if v_id in ("np", "numpy") and attr in _VANGUARD_NUMPY_ATTRS and callable(_VANGUARD_NUMPY_ATTRS[attr]):
                        return _VANGUARD_NUMPY_ATTRS[attr](*args, **kwargs)
                    if v_id == "copy" and attr in _SAFE_COPY_EXPORTS:
                        return _SAFE_COPY_EXPORTS[attr](*args, **kwargs)
                    if v_id == "warnings" and attr == "warn":
                        return None
                    if attr in self.helper_specs:
                        return self._invoke_helper(attr, args, kwargs)

                recv = self.eval_expr(node.func.value, env)
                if isinstance(recv, (_SafeASTInstance, _SafeNamedTupleInstance, _StaticClassMeta, _SuperProxy)):
                    bound_m = self._get_object_attr(recv, attr)
                    if isinstance(bound_m, _StaticClassMeta):
                        return self._instantiate_static_class(bound_m, args, kwargs)
                    if callable(bound_m):
                        return bound_m(*args, **kwargs)
                if isinstance(recv, _StaticModuleProxy):
                    if attr in recv._helper_names and recv._helper_names[attr] in self.helper_specs:
                        return self._invoke_helper(recv._helper_names[attr], args, kwargs)
                    if attr in recv._attrs:
                        attr_obj = recv._attrs[attr]
                        if isinstance(attr_obj, _StaticClassMeta):
                            return self._instantiate_static_class(attr_obj, args, kwargs)
                        if callable(attr_obj):
                            return attr_obj(*args, **kwargs)
                if isinstance(recv, list) and attr in ("append", "extend", "insert", "remove", "clear", "pop", "copy", "index", "count", "sort", "reverse"):
                    return getattr(recv, attr)(*args, **kwargs)
                if isinstance(recv, tuple) and attr in ("index", "count"):
                    return getattr(recv, attr)(*args, **kwargs)
                if isinstance(recv, dict) and attr in ("get", "items", "keys", "values", "copy", "pop", "update", "setdefault", "clear", "fromkeys"):
                    return getattr(recv, attr)(*args, **kwargs)
                if isinstance(recv, (set, frozenset)) and attr in (
                    "add",
                    "update",
                    "remove",
                    "discard",
                    "pop",
                    "clear",
                    "copy",
                    "union",
                    "intersection",
                    "difference",
                    "symmetric_difference",
                    "issubset",
                    "issuperset",
                    "isdisjoint",
                ) and hasattr(recv, attr):
                    return getattr(recv, attr)(*args, **kwargs)
                if isinstance(recv, str) and attr in (
                    "lower",
                    "upper",
                    "strip",
                    "lstrip",
                    "rstrip",
                    "startswith",
                    "endswith",
                    "split",
                    "replace",
                    "join",
                    "format",
                    "isdigit",
                    "isnumeric",
                ):
                    return getattr(recv, attr)(*args, **kwargs)
                if isinstance(recv, (int, float, np.number)) and not isinstance(recv, (bool, complex)) and attr == "is_integer" and not args and not kwargs:
                    return float(recv).is_integer()
                if isinstance(recv, (complex, float, int, np.number)) and attr == "conjugate" and not args and not kwargs:
                    return recv.conjugate()
                if isinstance(recv, np.ndarray) and attr in (
                    "item",
                    "tolist",
                    "copy",
                    "astype",
                    "sum",
                    "cumsum",
                    "cumprod",
                    "prod",
                    "mean",
                    "min",
                    "max",
                    "std",
                    "var",
                    "all",
                    "any",
                    "clip",
                    "flatten",
                    "ravel",
                    "reshape",
                    "squeeze",
                    "dot",
                    "argsort",
                    "sort",
                    "round",
                    "conj",
                    "conjugate",
                    "nonzero",
                    "transpose",
                    "repeat",
                ):
                    return getattr(recv, attr)(*args, **kwargs)

            raise UnsupportedSimulationConstructError(
                f"Disallowed call in safe AST simulation: {ast.dump(node.func)}"
            )

        if isinstance(node, ast.Yield):
            if self._yield_buffer is None:
                raise UnsupportedSimulationConstructError("Yield outside generator simulation context.")
            if len(self._yield_buffer) >= 5_000:
                raise UnsupportedSimulationConstructError("Safe AST generator exceeded max yielded items (5000).")
            y_val = self.eval_expr(node.value, env) if node.value is not None else None
            self._yield_buffer.append(y_val)
            return y_val

        if isinstance(node, ast.YieldFrom):
            if self._yield_buffer is None:
                raise UnsupportedSimulationConstructError("YieldFrom outside generator simulation context.")
            sub_it = self.eval_expr(node.value, env)
            for item_y in sub_it:
                self._tick()
                if len(self._yield_buffer) >= 5_000:
                    raise UnsupportedSimulationConstructError("Safe AST generator exceeded max yielded items (5000).")
                self._yield_buffer.append(item_y)
            return None

        return super().eval_expr(node, env)

    @staticmethod
    def _is_safe_noop_with_item(ctx_expr: ast.AST) -> bool:
        if not isinstance(ctx_expr, ast.Call):
            return False
        if isinstance(ctx_expr.func, ast.Attribute):
            if isinstance(ctx_expr.func.value, ast.Name):
                if ctx_expr.func.value.id == "warnings" and ctx_expr.func.attr == "catch_warnings":
                    return True
                if ctx_expr.func.value.id in ("np", "numpy") and ctx_expr.func.attr == "errstate":
                    return True
        return bool(isinstance(ctx_expr.func, ast.Name) and ctx_expr.func.id in ("catch_warnings", "errstate"))

    def exec_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.FunctionDef):
            self._tick()
            if any(isinstance(sub, (ast.Yield, ast.YieldFrom)) for sub in ast.walk(stmt)):
                raise UnsupportedSimulationConstructError("Nested generator FunctionDef unsupported in safe simulation.")
            c_defs = self._extract_closure_defaults(stmt.args, self.env)
            closure = _VanguardClosureCallable(
                self, stmt.args, stmt.body, self.env, c_defs, is_lambda=False, name=stmt.name
            )
            self.env[stmt.name] = closure
            return
        if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Attribute):
            self._tick()
            recv = self.eval_expr(stmt.target.value, self.env)
            if isinstance(recv, _SafeASTInstance):
                cur_v = self._get_object_attr(recv, stmt.target.attr)
                rhs_v = self.eval_expr(stmt.value, self.env)
                self._set_instance_attr(recv, stmt.target.attr, self._apply_augop(stmt.op, cur_v, rhs_v))
                return
            raise UnsupportedSimulationConstructError("Unsupported AugAssign target: Attribute")
        if isinstance(stmt, ast.With):
            self._tick()
            if all(self._is_safe_noop_with_item(it.context_expr) for it in stmt.items):
                for it in stmt.items:
                    if it.optional_vars is not None:
                        self._bind_target(it.optional_vars, [], self.env)
                for s in stmt.body:
                    self.exec_stmt(s)
                return
            raise UnsupportedSimulationConstructError("Unsupported AST statement in safe simulation: With")
        if isinstance(stmt, ast.ImportFrom):
            self._tick()
            self._exec_vanguard_import_from(stmt)
            return
        super().exec_stmt(stmt)

    def _exec_vanguard_import_from(self, stmt: ast.ImportFrom) -> None:
        mod_n = stmt.module or ""
        for al in stmt.names:
            if al.name == "numpy" and (al.asname or al.name) in ("np", "numpy"):
                self.env[al.asname or al.name] = _VANGUARD_NUMPY_PROXY
                continue
            ok_s, val_s = _VanguardRepoASTExtractor._resolve_stdlib_or_scientific_import(mod_n, al.name)
            if ok_s:
                if al.name == "*" and isinstance(val_s, dict):
                    self.env.update(val_s)
                else:
                    self.env[al.asname or al.name] = val_s
                continue
        # Delegate remaining internal imports to base logic using current module awareness if available
        cur_mod_k = ""
        if "__cge_owner_cls__" in self.env and isinstance(self.env["__cge_owner_cls__"], _StaticClassMeta):
            cur_mod_k = self.env["__cge_owner_cls__"]._module_key
        if self.extractor_ref is not None:
            known_keys = set(self.extractor_ref.per_module_constants.keys())
            all_Handled = True
            for al in stmt.names:
                bind_as = al.asname or al.name
                if bind_as in self.env and al.name != "*":
                    continue
                tgt_k = StaticRepoASTExtractor._resolve_internal_module_key(
                    cur_mod_k, False, mod_n, stmt.level or 0, known_keys, {}
                )
                if tgt_k is not None or (stmt.level and stmt.level > 0):
                    tail = mod_n.split(".")[-1] if mod_n else ""
                    src_c = self.extractor_ref.per_module_constants.get(
                        tgt_k or mod_n, self.extractor_ref.per_module_constants.get(tail, {})
                    )
                    if al.name in src_c:
                        self.env[bind_as] = src_c[al.name]
                        continue
                    for q_cand in (f"{tgt_k}::{al.name}", f"{mod_n}::{al.name}"):
                        if q_cand in self.helper_specs:
                            h_n, h_c, h_d = self.helper_specs[q_cand]
                            self.env[bind_as] = _VanguardClosureCallable(
                                self, h_n.args, h_n.body, dict(h_c), dict(h_d), is_lambda=False, name=al.name
                            )
                            break
                    else:
                        if al.name in self.helper_specs:
                            h_n, h_c, h_d = self.helper_specs[al.name]
                            self.env[bind_as] = _VanguardClosureCallable(
                                self, h_n.args, h_n.body, dict(h_c), dict(h_d), is_lambda=False, name=al.name
                            )
                            continue
                    if bind_as in self.env:
                        continue
                all_Handled = False
            if all_Handled:
                return
        super()._exec_local_import(stmt)

    def run_generator(self, stmts: List[ast.stmt]) -> _BoundedGeneratorSeq:
        if self._yield_buffer is None:
            self._yield_buffer = []
        try:
            for s in stmts:
                self.exec_stmt(s)
        except _ReturnSignal:
            pass
        return _BoundedGeneratorSeq(self._yield_buffer)


class _VanguardASTFunctionToSymPy(_SoundASTFunctionToSymPy):
    """Extended sound symbolic AST->SymPy compiler supporting pure `@dataclass` / value-object inlining and tuples."""

    def __init__(
        self,
        param_symbols: Optional[Dict[str, Any]] = None,
        module_constants: Optional[Dict[str, Any]] = None,
        helper_ast_map: Optional[Dict[str, Tuple[ast.FunctionDef, Dict[str, Any]]]] = None,
        *,
        discrete_params: Optional[Set[str]] = None,
        local_helpers: Optional[Dict[str, Tuple[ast.FunctionDef, Dict[str, Any], Dict[str, Any]]]] = None,
        inline_depth: int = 0,
        budget_state: Optional[List[int]] = None,
        max_stmt_steps: int = 240,
        max_branch_forks: int = 32,
    ) -> None:
        super().__init__(
            param_symbols,
            module_constants,
            helper_ast_map,
            discrete_params=discrete_params,
            local_helpers=local_helpers,
            inline_depth=inline_depth,
            budget_state=budget_state,
            max_stmt_steps=max_stmt_steps,
            max_branch_forks=max_branch_forks,
        )
        for k, v in (module_constants or {}).items():
            if k not in self.env and isinstance(v, _StaticClassMeta):
                self.env[k] = v

    def _inline_symbolic_class_method(
        self,
        sym_inst: Optional[_SymbolicInstance],
        cls_type: _StaticClassMeta,
        fn_node: ast.FunctionDef,
        m_consts: Dict[str, Any],
        m_defs: Dict[str, Any],
        pos_args: List[Any],
        kw_args: Dict[str, Any],
        is_staticmethod: bool = False,
    ) -> Any:
        if self._inline_depth >= 3 or len(fn_node.body) > 24:
            raise ValueError("Class method too deep/large for symbolic inlining; falling back to L2.")
        if fn_node.args.vararg is not None or fn_node.args.kwarg is not None:
            raise ValueError("Variadic class method requires L2 simulation.")
        raw_pos = [
            a.arg
            for a in list(getattr(fn_node.args, "posonlyargs", [])) + list(fn_node.args.args)
            if not (not is_staticmethod and a.arg in ("self", "cls"))
        ]
        kwonly = [a.arg for a in fn_node.args.kwonlyargs]
        if len(pos_args) > len(raw_pos):
            raise ValueError("Too many positional arguments in symbolic method call.")
        sub_env: Dict[str, Any] = {}
        if sym_inst is not None:
            sub_env["self"] = sym_inst
        for idx_p, p_n in enumerate(raw_pos):
            if idx_p < len(pos_args):
                sub_env[p_n] = pos_args[idx_p]
            elif p_n in kw_args:
                sub_env[p_n] = kw_args[p_n]
            elif p_n in m_defs:
                sub_env[p_n] = m_defs[p_n]
            else:
                raise ValueError(f"Unbound parameter '{p_n}' in symbolic method inlining.")
        for p_kw in kwonly:
            if p_kw in kw_args:
                sub_env[p_kw] = kw_args[p_kw]
            elif p_kw in m_defs:
                sub_env[p_kw] = m_defs[p_kw]
            else:
                raise ValueError(f"Unbound keyword-only parameter '{p_kw}' in symbolic method inlining.")

        sub_comp = _VanguardASTFunctionToSymPy(
            {},
            m_consts,
            self.helper_ast_map,
            discrete_params=self._discrete_params,
            local_helpers=self._local_helpers,
            inline_depth=self._inline_depth + 1,
            budget_state=self._budget_state,
            max_stmt_steps=self._max_stmt_steps,
            max_branch_forks=self._max_branch_forks,
        )
        for sk, sv in sub_env.items():
            if isinstance(sv, bool):
                sub_comp.env[sk] = sp.Integer(1 if sv else 0)
            elif isinstance(sv, int):
                sub_comp.env[sk] = sp.Integer(sv)
            elif isinstance(sv, float) and math.isfinite(sv):
                sub_comp.env[sk] = sp.Float(sv)
            else:
                sub_comp.env[sk] = sv
        clean_m_body = StaticRepoASTExtractor._strip_raise_guards(fn_node.body)
        res_e = sub_comp.compile_statements(clean_m_body, sub_comp.env)
        self.discontinuities.extend(sub_comp.discontinuities)
        self.assert_constraints.extend(sub_comp.assert_constraints)
        return res_e

    def eval_expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "self" and "self" in self.env:
                self_obj = self.env["self"]
                if isinstance(self_obj, _SymbolicInstance):
                    m_prop = self_obj.cls_type.lookup_method(node.attr)
                    if m_prop is not None and m_prop[2] == "property":
                        _own, p_fn, _pk, p_c, p_d = m_prop
                        return self._inline_symbolic_class_method(self_obj, self_obj.cls_type, p_fn, p_c, p_d, [], {})
                    if node.attr in self_obj.fields:
                        return self_obj.fields[node.attr]
            recv_check = None
            try:
                recv_check = self.eval_expr(node.value)
            except Exception:
                recv_check = None
            if isinstance(recv_check, _SymbolicInstance):
                m_prop = recv_check.cls_type.lookup_method(node.attr)
                if m_prop is not None and m_prop[2] == "property":
                    _own, p_fn, _pk, p_c, p_d = m_prop
                    return self._inline_symbolic_class_method(recv_check, recv_check.cls_type, p_fn, p_c, p_d, [], {})
                if node.attr in recv_check.fields:
                    return recv_check.fields[node.attr]
            if isinstance(recv_check, _StaticClassMeta):
                ok_cc, cc_v = recv_check.lookup_const(node.attr)
                if ok_cc:
                    if isinstance(cc_v, bool):
                        return sp.Integer(1 if cc_v else 0)
                    if isinstance(cc_v, int):
                        return sp.Integer(cc_v)
                    if isinstance(cc_v, float) and math.isfinite(cc_v):
                        return sp.Float(cc_v)
                    return cc_v

        if isinstance(node, ast.Call):
            if not any(isinstance(a, ast.Starred) for a in node.args) and not any(kw.arg is None for kw in node.keywords):
                # 1. Pure symbolic `@dataclass` / `NamedTuple` / simple `self.x = x` constructor
                target_cls: Optional[_StaticClassMeta] = None
                if isinstance(node.func, ast.Name) and node.func.id in self.env and isinstance(self.env[node.func.id], _StaticClassMeta):
                    target_cls = self.env[node.func.id]
                if target_cls is not None and self._inline_depth < 3:
                    pos_args = [self.eval_expr(a) for a in node.args]
                    kw_args = {kw.arg: self.eval_expr(kw.value) for kw in node.keywords if kw.arg is not None}
                    init_m = target_cls.lookup_method("__init__")
                    if (target_cls._is_dataclass and init_m is None) or target_cls._is_namedtuple:
                        f_specs = target_cls.all_fields()
                        if len(pos_args) <= len(f_specs):
                            f_map: Dict[str, Any] = {}
                            ok_dc = True
                            for idx_f, fs in enumerate(f_specs):
                                if idx_f < len(pos_args):
                                    fv = pos_args[idx_f]
                                elif fs.name in kw_args:
                                    fv = kw_args[fs.name]
                                elif fs.has_default:
                                    fv = fs.make_default()
                                else:
                                    ok_dc = False
                                    break
                                if isinstance(fv, bool):
                                    f_map[fs.name] = sp.Integer(1 if fv else 0)
                                elif isinstance(fv, int):
                                    f_map[fs.name] = sp.Integer(fv)
                                elif isinstance(fv, float) and math.isfinite(fv):
                                    f_map[fs.name] = sp.Float(fv)
                                else:
                                    f_map[fs.name] = fv
                            if ok_dc:
                                return _SymbolicInstance(target_cls, f_map)
                    elif init_m is not None:
                        _io, i_fn, _ik, _ic, i_defs = init_m
                        clean_init = StaticRepoASTExtractor._strip_raise_guards(i_fn.body)
                        # Simple pure `self.x = <param>` constructor
                        raw_ip = [
                            a.arg
                            for a in list(getattr(i_fn.args, "posonlyargs", [])) + list(i_fn.args.args)
                            if a.arg != "self"
                        ]
                        if (
                            i_fn.args.vararg is None
                            and i_fn.args.kwarg is None
                            and not i_fn.args.kwonlyargs
                            and len(pos_args) <= len(raw_ip)
                        ):
                            i_bind: Dict[str, Any] = {}
                            ok_ib = True
                            for idx_i, ip_n in enumerate(raw_ip):
                                if idx_i < len(pos_args):
                                    i_bind[ip_n] = pos_args[idx_i]
                                elif ip_n in kw_args:
                                    i_bind[ip_n] = kw_args[ip_n]
                                elif ip_n in i_defs:
                                    i_bind[ip_n] = i_defs[ip_n]
                                else:
                                    ok_ib = False
                                    break
                            if ok_ib:
                                simple_fields: Dict[str, Any] = {}
                                all_simple = True
                                for st_i in clean_init:
                                    if isinstance(st_i, (ast.Pass, ast.Expr)):
                                        continue
                                    if (
                                        isinstance(st_i, ast.Assign)
                                        and len(st_i.targets) == 1
                                        and isinstance(st_i.targets[0], ast.Attribute)
                                        and isinstance(st_i.targets[0].value, ast.Name)
                                        and st_i.targets[0].value.id == "self"
                                    ):
                                        attr_t = st_i.targets[0].attr
                                        if isinstance(st_i.value, ast.Name) and st_i.value.id in i_bind:
                                            v_ib = i_bind[st_i.value.id]
                                            if isinstance(v_ib, bool):
                                                simple_fields[attr_t] = sp.Integer(1 if v_ib else 0)
                                            elif isinstance(v_ib, int):
                                                simple_fields[attr_t] = sp.Integer(v_ib)
                                            elif isinstance(v_ib, float) and math.isfinite(v_ib):
                                                simple_fields[attr_t] = sp.Float(v_ib)
                                            else:
                                                simple_fields[attr_t] = v_ib
                                        elif isinstance(st_i.value, ast.Dict) and not st_i.value.keys:
                                            simple_fields[attr_t] = {}
                                        else:
                                            all_simple = False
                                            break
                                    else:
                                        all_simple = False
                                        break
                                if all_simple and simple_fields:
                                    return _SymbolicInstance(target_cls, simple_fields)

                # 2. Method call on `_SymbolicInstance` or `@staticmethod` on `_StaticClassMeta`
                if isinstance(node.func, ast.Attribute):
                    recv_m = None
                    try:
                        recv_m = self.eval_expr(node.func.value)
                    except Exception:
                        recv_m = None
                    if isinstance(recv_m, _SymbolicInstance):
                        m_lu = recv_m.cls_type.lookup_method(node.func.attr)
                        if m_lu is not None:
                            _own, m_fn, m_kind, m_c, m_d = m_lu
                            pos_a = [self.eval_expr(a) for a in node.args]
                            kw_a = {kw.arg: self.eval_expr(kw.value) for kw in node.keywords if kw.arg is not None}
                            if m_kind == "staticmethod":
                                return self._inline_symbolic_class_method(
                                    None, recv_m.cls_type, m_fn, m_c, m_d, pos_a, kw_a, is_staticmethod=True
                                )
                            if m_kind == "instance":
                                return self._inline_symbolic_class_method(
                                    recv_m, recv_m.cls_type, m_fn, m_c, m_d, pos_a, kw_a, is_staticmethod=False
                                )
                    elif isinstance(recv_m, _StaticClassMeta):
                        m_lu = recv_m.lookup_method(node.func.attr)
                        if m_lu is not None and m_lu[2] == "staticmethod":
                            _own, m_fn, _mk, m_c, m_d = m_lu
                            pos_a = [self.eval_expr(a) for a in node.args]
                            kw_a = {kw.arg: self.eval_expr(kw.value) for kw in node.keywords if kw.arg is not None}
                            return self._inline_symbolic_class_method(
                                None, recv_m, m_fn, m_c, m_d, pos_a, kw_a, is_staticmethod=True
                            )

                # 3. Pure algebraic math helpers expressible in `Piecewise` / `Abs` / `+` / `*`
                fn_short = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                )
                if not node.keywords:
                    if fn_short == "copysign" and len(node.args) == 2:
                        a_e = self.eval_expr(node.args[0])
                        b_e = self.eval_expr(node.args[1])
                        return sp.Piecewise((sp.Abs(a_e), b_e >= 0), (-sp.Abs(a_e), True))
                    if fn_short == "fsum" and len(node.args) == 1:
                        seq_e = self.eval_expr(node.args[0])
                        if isinstance(seq_e, (list, tuple)):
                            acc_s: Any = sp.Integer(0)
                            for it_s in seq_e:
                                acc_s = acc_s + it_s
                            return acc_s
                    if fn_short == "prod" and len(node.args) == 1:
                        seq_p = self.eval_expr(node.args[0])
                        if isinstance(seq_p, (list, tuple)):
                            acc_p: Any = sp.Integer(1)
                            for it_p in seq_p:
                                acc_p = acc_p * it_p
                            return acc_p

        return super().eval_expr(node)


class _VanguardRepoASTExtractor(StaticRepoASTExtractor):
    """Extended static AST extractor resolving intra-package pure classes, `@dataclass`es, `NamedTuple`s, and integer types."""

    def __init__(
        self,
        repo_path: str,
        exclude_tests: bool = False,
        *,
        target_files: Optional[Sequence[Path]] = None,
    ):
        super().__init__(
            repo_path,
            exclude_tests=exclude_tests,
            target_files=target_files,
            eager_sympy_extract=False,
        )
        self.static_classes: Dict[str, _StaticClassMeta] = {}
        self.qualified_static_classes: Dict[str, _StaticClassMeta] = {}

    @staticmethod
    def _resolve_stdlib_or_scientific_import(mod_name: str, imported_name: Optional[str] = None) -> Tuple[bool, Any]:
        if mod_name in ("numpy", "np") or mod_name.endswith(".numpy"):
            if imported_name is None:
                return True, _VANGUARD_NUMPY_PROXY
            if imported_name == "*":
                return True, dict(_VANGUARD_NUMPY_ATTRS)
            if imported_name in _VANGUARD_NUMPY_ATTRS:
                return True, _VANGUARD_NUMPY_ATTRS[imported_name]
        if mod_name == "scipy":
            if imported_name is None:
                return True, _VANGUARD_SCIPY_ROOT_PROXY
            if imported_name == "stats":
                return True, _VANGUARD_SCIPY_STATS_PROXY
            if imported_name in _VANGUARD_SCIPY_ROOT_PROXY._attrs:
                return True, _VANGUARD_SCIPY_ROOT_PROXY._attrs[imported_name]
        if mod_name == "scipy.stats":
            if imported_name is None:
                return True, _VANGUARD_SCIPY_STATS_PROXY
            if imported_name == "*":
                return True, dict(_VANGUARD_SCIPY_STATS_ATTRS)
            if imported_name in _VANGUARD_SCIPY_STATS_ATTRS:
                return True, _VANGUARD_SCIPY_STATS_ATTRS[imported_name]
        if mod_name in ("collections", "collections.abc"):
            if imported_name is None:
                return True, _VANGUARD_COLLECTIONS_PROXY
            if imported_name in _VANGUARD_COLLECTIONS_EXPORTS:
                return True, _VANGUARD_COLLECTIONS_EXPORTS[imported_name]
            if imported_name in _SAFE_TYPING_EXPORTS:
                return True, _SAFE_TYPING_EXPORTS[imported_name]
        if mod_name == "functools":
            if imported_name is None:
                return True, _SAFE_FUNCTOOLS_PROXY
            if imported_name in _SAFE_FUNCTOOLS_EXPORTS:
                return True, _SAFE_FUNCTOOLS_EXPORTS[imported_name]
        if mod_name == "operator":
            if imported_name is None:
                return True, _SAFE_OPERATOR_PROXY
            if imported_name in _SAFE_OPERATOR_EXPORTS:
                return True, _SAFE_OPERATOR_EXPORTS[imported_name]
        if mod_name == "dataclasses":
            if imported_name is None:
                return True, _SAFE_DATACLASSES_PROXY
            if imported_name in _SAFE_DATACLASSES_EXPORTS:
                return True, _SAFE_DATACLASSES_EXPORTS[imported_name]
        if mod_name in ("typing", "typing_extensions", "types"):
            if imported_name is None:
                return True, _SAFE_TYPING_PROXY
            if imported_name == "*":
                return True, {}
            if imported_name in _SAFE_TYPING_EXPORTS:
                return True, _SAFE_TYPING_EXPORTS[imported_name]
        if mod_name == "abc":
            if imported_name is None:
                return True, _SAFE_ABC_PROXY
            if imported_name in _SAFE_ABC_EXPORTS:
                return True, _SAFE_ABC_EXPORTS[imported_name]
        if mod_name in ("tqdm", "tqdm.auto"):
            if imported_name is None:
                return True, _SAFE_TQDM_PROXY
            if imported_name in _SAFE_TQDM_EXPORTS:
                return True, _SAFE_TQDM_EXPORTS[imported_name]
        return StaticRepoASTExtractor._resolve_stdlib_or_scientific_import(mod_name, imported_name)

    @classmethod
    def _eval_static_literal(cls, node: ast.AST, local_consts: Optional[Dict[str, Any]] = None) -> Tuple[bool, Any]:
        consts = local_consts or {}
        if isinstance(node, ast.Call):
            # Support `dataclasses.field(default=..., default_factory=...)` and static pure class literals
            fn_obj: Any = None
            if isinstance(node.func, ast.Name) and node.func.id in consts:
                fn_obj = consts[node.func.id]
            elif isinstance(node.func, ast.Attribute):
                ok_r, recv = cls._eval_static_literal(node.func.value, consts)
                if ok_r and isinstance(recv, _StaticModuleProxy) and node.func.attr in recv._attrs:
                    fn_obj = recv._attrs[node.func.attr]
            if fn_obj is _safe_dataclass_field:
                kw_f: Dict[str, Any] = {}
                for kw in node.keywords:
                    if kw.arg in ("default", "default_factory"):
                        ok_kv, v_kv = cls._eval_static_literal(kw.value, consts)
                        if not ok_kv:
                            return False, None
                        kw_f[kw.arg] = v_kv
                return True, _safe_dataclass_field(**kw_f)
            if isinstance(fn_obj, _StaticClassMeta):
                pos_c: List[Any] = []
                kw_c: Dict[str, Any] = {}
                for a_n in node.args:
                    if isinstance(a_n, ast.Starred):
                        return False, None
                    ok_a, v_a = cls._eval_static_literal(a_n, consts)
                    if not ok_a:
                        return False, None
                    pos_c.append(v_a)
                for kw_n in node.keywords:
                    if kw_n.arg is None:
                        return False, None
                    ok_k, v_k = cls._eval_static_literal(kw_n.value, consts)
                    if not ok_k:
                        return False, None
                    kw_c[kw_n.arg] = v_k
                try:
                    return True, fn_obj(*pos_c, **kw_c)
                except Exception:
                    return False, None
        return super()._eval_static_literal(node, consts)

    @classmethod
    def _extract_module_top_defs(
        cls,
        tree: ast.Module,
        mod_consts: Dict[str, Any],
        global_consts: Dict[str, Any],
        const_locs: Dict[str, Tuple[str, int]],
        rel_file: str,
    ) -> bool:
        changed = super()._extract_module_top_defs(tree, mod_consts, global_consts, const_locs, rel_file)
        mod_key_guess = rel_file.split("/", 1)[-1]
        if mod_key_guess.endswith("/__init__.py"):
            mod_key_guess = mod_key_guess[: -len("/__init__.py")].replace("/", ".")
        elif mod_key_guess.endswith(".py"):
            mod_key_guess = mod_key_guess[:-3].replace("/", ".")
        if mod_key_guess.startswith("src."):
            mod_key_guess = mod_key_guess[4:]

        for stmt in cls._iter_module_top_stmts(tree.body):
            if isinstance(stmt, ast.ClassDef):
                base_names: Set[str] = set()
                for b in stmt.bases:
                    if isinstance(b, ast.Name):
                        base_names.add(b.id)
                    elif isinstance(b, ast.Attribute):
                        base_names.add(b.attr)
                if base_names & {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}:
                    continue
                if any(
                    bn.endswith(("Error", "Exception", "Warning")) or bn in ("Exception", "ValueError", "RuntimeError")
                    for bn in base_names
                ):
                    continue
                existing_cls = mod_consts.get(stmt.name)
                needs_build = not isinstance(existing_cls, _StaticClassMeta)
                if isinstance(existing_cls, _StaticClassMeta) and existing_cls._rel_file == rel_file:
                    # Rebuild if a base class in `mod_consts` just resolved on a subsequent fixed-point pass
                    cur_resolved_bases = [
                        mod_consts[bn]
                        for bn in existing_cls._base_names
                        if isinstance(mod_consts.get(bn), _StaticClassMeta)
                    ]
                    if len(cur_resolved_bases) > len(existing_cls._bases):
                        needs_build = True
                if needs_build:
                    cls_meta = _make_static_class_type(
                        stmt,
                        module_key=mod_key_guess,
                        rel_file=rel_file,
                        mod_consts=mod_consts,
                        eval_literal_fn=cls._eval_static_literal,
                        extract_defaults_fn=cls._extract_fn_defaults,
                    )
                    mod_consts[stmt.name] = cls_meta
                    global_consts.setdefault(stmt.name, cls_meta)
                    changed = True
        return changed

    @staticmethod
    def _infer_param_data_types(fn_node: ast.FunctionDef, defaults: Dict[str, Any]) -> Dict[str, str]:
        dtypes = dict(StaticRepoASTExtractor._infer_param_data_types(fn_node, defaults))
        all_arg_names = {
            a.arg
            for a in (
                list(getattr(fn_node.args, "posonlyargs", []))
                + list(fn_node.args.args)
                + list(fn_node.args.kwonlyargs)
            )
            if a.arg not in ("self", "cls")
        }
        explicit_float_ann: Set[str] = set()
        for a in (
            list(getattr(fn_node.args, "posonlyargs", []))
            + list(fn_node.args.args)
            + list(fn_node.args.kwonlyargs)
        ):
            if a.annotation is not None:
                toks = GenericPackageAdapter._extract_annotation_type_tokens(a.annotation)
                if "float" in toks and "int" not in toks:
                    explicit_float_ann.add(a.arg)

        int_Construct_vars: Set[str] = set()

        def _mark_if_param(expr_n: ast.AST) -> None:
            if isinstance(expr_n, ast.Name) and expr_n.id in all_arg_names:
                int_Construct_vars.add(expr_n.id)
            elif (
                isinstance(expr_n, ast.BinOp)
                and isinstance(expr_n.op, (ast.Add, ast.Sub))
                and isinstance(expr_n.left, ast.Name)
                and expr_n.left.id in all_arg_names
                and isinstance(expr_n.right, ast.Constant)
                and isinstance(expr_n.right.value, int)
            ):
                int_Construct_vars.add(expr_n.left.id)

        for sub in ast.walk(fn_node):
            # `[x] * n` or `n * [x]` sequence repetition requires `n` to be int
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                if isinstance(sub.left, (ast.List, ast.Tuple)):
                    _mark_if_param(sub.right)
                elif isinstance(sub.right, (ast.List, ast.Tuple)):
                    _mark_if_param(sub.left)
            # `np.zeros(n)`, `np.ones(n)`, `np.full(n, ...)`, `np.eye(n)`
            elif isinstance(sub, ast.Call):
                cname = (
                    sub.func.id
                    if isinstance(sub.func, ast.Name)
                    else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                )
                if cname in ("zeros", "ones", "full", "eye", "identity", "randint") and len(sub.args) >= 1:
                    for a_arg in (sub.args[:2] if cname == "randint" else sub.args[:1]):
                        _mark_if_param(a_arg)

        for v_int in int_Construct_vars:
            def_v = defaults.get(v_int, _UNSET_SENTINEL)
            if isinstance(def_v, float) and not float(def_v).is_integer():
                continue
            if dtypes.get(v_int) != "boolean":
                dtypes[v_int] = "discrete"

        return dtypes

    def extract(self) -> "_VanguardRepoASTExtractor":
        super().extract()
        # Attach extractor_ref & deterministic canonical class registry
        for mod_k, m_consts in self.per_module_constants.items():
            for c_val in m_consts.values():
                if isinstance(c_val, _StaticClassMeta):
                    c_val._extractor_ref = self
                    if not c_val._module_key:
                        c_val._module_key = mod_k

        # Deterministic precedence matching `self.functions` (non-__init__, shallowest path, alphabetical)
        seen_cls_objs: List[_StaticClassMeta] = []
        for m_consts in self.per_module_constants.values():
            for c_val in m_consts.values():
                if isinstance(c_val, _StaticClassMeta) and c_val not in seen_cls_objs:
                    seen_cls_objs.append(c_val)
        seen_cls_objs.sort(
            key=lambda cm: (
                1 if cm._rel_file.endswith("/__init__.py") else 0,
                len(Path(cm._rel_file).parts),
                cm._rel_file,
                cm._lineno,
            )
        )
        for cm in seen_cls_objs:
            self.qualified_static_classes[f"{cm._rel_file}:{cm._cls_name}"] = cm
            self.qualified_static_classes[f"{cm._module_key}:{cm._cls_name}"] = cm
            if cm._cls_name not in self.static_classes:
                self.static_classes[cm._cls_name] = cm

        # Propagate discrete integer parameter requirements transitively across direct intra-package helper calls
        for _pass in range(2):
            changed_dt = False
            for fn_spec in self.qualified_functions.values():
                p_set = set(fn_spec.params)
                for node in ast.walk(fn_spec.ast_node):
                    if not isinstance(node, ast.Call):
                        continue
                    h_name: Optional[str] = None
                    if isinstance(node.func, ast.Name):
                        h_name = fn_spec.fn_aliases.get(node.func.id, node.func.id)
                    elif isinstance(node.func, ast.Attribute):
                        h_name = node.func.attr
                    h_spec = (
                        self.qualified_functions.get(f"{fn_spec.module_key}:{h_name}")
                        or self.functions.get(h_name or "")
                    )
                    if h_spec is None or h_spec is fn_spec:
                        continue
                    for idx_a, c_arg in enumerate(node.args):
                        if idx_a < len(h_spec.params) and isinstance(c_arg, ast.Name) and c_arg.id in p_set:
                            hp = h_spec.params[idx_a]
                            if h_spec.param_data_types.get(hp) == "discrete" and fn_spec.param_data_types.get(c_arg.id) == "continuous":
                                def_c = fn_spec.defaults.get(c_arg.id, _UNSET_SENTINEL)
                                if not (isinstance(def_c, float) and not float(def_c).is_integer()):
                                    fn_spec.param_data_types[c_arg.id] = "discrete"
                                    changed_dt = True
            if not changed_dt:
                break

        return self

    def build_safe_simulation_callable(
        self,
        fn_name: str,
        max_loop_steps: int = 50_000,
        *,
        active_param_order: Optional[Sequence[str]] = None,
        fixed_defaults: Optional[Dict[str, Any]] = None,
        param_data_types: Optional[Dict[str, str]] = None,
        explicit_spec: Optional[ExtractedFunctionSpec] = None,
    ) -> Optional[Callable[..., Any]]:
        """Construye un intérprete AST puro (`_VanguardSafeASTInterpreter`) con soporte de clases puras y generadores."""
        spec = explicit_spec or self.qualified_functions.get(fn_name) or self.functions.get(fn_name)
        if spec is None:
            return None
        safe_consts = dict(spec.module_constants) if spec.module_constants else dict(self.module_constants)
        fn_node = spec.ast_node
        pos_arg_names = [
            a.arg
            for a in list(getattr(fn_node.args, "posonlyargs", [])) + list(fn_node.args.args)
            if a.arg not in ("self", "cls")
        ]
        kwonly_names = [a.arg for a in fn_node.args.kwonlyargs]
        all_sig_params = pos_arg_names + kwonly_names
        bind_order = list(active_param_order) if active_param_order is not None else list(spec.params)

        defaults_map = dict(spec.defaults)
        if fixed_defaults:
            defaults_map.update(fixed_defaults)

        dtypes_map = dict(spec.param_data_types)
        if param_data_types:
            dtypes_map.update(param_data_types)

        mod_helpers = self._per_module_helpers.get(spec.module_key)
        if mod_helpers is not None:
            helper_specs: Dict[str, Tuple[ast.FunctionDef, Dict[str, Any], Dict[str, Any]]] = dict(mod_helpers)
        else:
            helper_specs = {
                h_name: (
                    (self.functions[h_name].ast_node if h_name in self.functions else h_clean),
                    dict(h_consts),
                    dict(self._helper_defaults_map.get(h_name, {})),
                )
                for h_name, (h_clean, h_consts) in self._helper_ast_map.items()
            }

        vararg_name = fn_node.args.vararg.arg if fn_node.args.vararg is not None else None
        kwarg_name = fn_node.args.kwarg.arg if fn_node.args.kwarg is not None else None
        is_gen = GenericPackageAdapter._has_yield_value(fn_node)

        def _coerce_arg(p_name: str, val: Any) -> Any:
            dt = dtypes_map.get(p_name)
            if dt == "boolean" and isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
                return bool(round(float(val)))
            if dt == "discrete" and isinstance(val, (float, np.floating)):
                fv = float(val)
                if math.isfinite(fv) and abs(fv - round(fv)) <= 1e-9:
                    return int(round(fv))
            return val

        def _safe_callable(*args: Any, **kwargs: Any) -> Any:
            env: Dict[str, Any] = dict(safe_consts)
            # Pre-seed extra fixed_defaults (e.g. bound `cls` for `@classmethod` submodels)
            if fixed_defaults:
                for fk, fv in fixed_defaults.items():
                    if fk not in all_sig_params:
                        env[fk] = fv
            consumed_kw: Set[str] = set()

            if active_param_order is not None:
                for idx, a_name in enumerate(bind_order):
                    if idx < len(args):
                        env[a_name] = _coerce_arg(a_name, args[idx])
                    elif a_name in kwargs:
                        env[a_name] = _coerce_arg(a_name, kwargs[a_name])
                        consumed_kw.add(a_name)
                    elif a_name in defaults_map:
                        env[a_name] = _py_copy.deepcopy(defaults_map[a_name])
                    else:
                        raise TypeError(f"Missing required argument '{a_name}' for '{fn_name}'.")
                for rem_p in all_sig_params:
                    if rem_p in env:
                        continue
                    if rem_p in kwargs:
                        env[rem_p] = _coerce_arg(rem_p, kwargs[rem_p])
                        consumed_kw.add(rem_p)
                    elif rem_p in defaults_map:
                        env[rem_p] = _py_copy.deepcopy(defaults_map[rem_p])
                    else:
                        raise TypeError(f"Missing required argument '{rem_p}' for '{fn_name}'.")
                if vararg_name is not None:
                    env[vararg_name] = tuple(args[len(bind_order) :])
            else:
                for idx, a_name in enumerate(pos_arg_names):
                    if idx < len(args):
                        env[a_name] = _coerce_arg(a_name, args[idx])
                    elif a_name in kwargs:
                        env[a_name] = _coerce_arg(a_name, kwargs[a_name])
                        consumed_kw.add(a_name)
                    elif a_name in defaults_map:
                        env[a_name] = _py_copy.deepcopy(defaults_map[a_name])
                    else:
                        raise TypeError(f"Missing required argument '{a_name}' for '{fn_name}'.")
                if vararg_name is not None:
                    env[vararg_name] = tuple(args[len(pos_arg_names) :])
                for kw_p in kwonly_names:
                    if kw_p in kwargs:
                        env[kw_p] = _coerce_arg(kw_p, kwargs[kw_p])
                        consumed_kw.add(kw_p)
                    elif kw_p in defaults_map:
                        env[kw_p] = _py_copy.deepcopy(defaults_map[kw_p])
                    else:
                        raise TypeError(f"Missing required keyword-only argument '{kw_p}' for '{fn_name}'.")

            if kwarg_name is not None:
                env[kwarg_name] = {k: v for k, v in kwargs.items() if k not in consumed_kw}

            interp = _VanguardSafeASTInterpreter(
                env=env,
                max_loop_steps=max_loop_steps,
                helper_specs=helper_specs,
                extractor_ref=self,
                yield_buffer=[] if is_gen else None,
            )
            if is_gen:
                return interp.run_generator(fn_node.body)
            return interp.run_body(fn_node.body)

        return _safe_callable


class GenericPackageAdapter:
    """Adaptador estático universal para paquetes Python multi-módulo con o sin `actordb.yaml`."""

    IS_GENERIC_PACKAGE = True

    def __init__(self, repo_path: str, *, file_hint: Optional[str] = None):
        self.repo_path = str(Path(repo_path).resolve())
        self.repo_dir = Path(self.repo_path)

        sidecar_file = ActorDBSidecarSpec.find_sidecar_file(self.repo_dir)
        self.sidecar: Optional[ActorDBSidecarSpec] = (
            ActorDBSidecarSpec.load(sidecar_file) if sidecar_file is not None else None
        )

        self._focused_file_hint: Optional[str] = None
        target_files: Optional[List[Path]] = None
        if file_hint and self.sidecar is None:
            norm_fh = file_hint.replace("\\", "/").lstrip("./")
            try:
                cand_fh = (self.repo_dir / norm_fh).resolve()
            except OSError:
                cand_fh = None
            if (
                cand_fh is not None
                and cand_fh.is_file()
                and cand_fh.suffix.lower() == ".py"
                and cand_fh.is_relative_to(self.repo_dir)
            ):
                self._focused_file_hint = cand_fh.relative_to(self.repo_dir).as_posix()
                target_files = [cand_fh]

        self.extractor = _VanguardRepoASTExtractor(
            self.repo_path,
            exclude_tests=True,
            target_files=target_files,
        ).extract()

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
        self._oop_submodel_keys: List[str] = []
        self._discover_and_validate_submodels()

    @staticmethod
    def _has_yield_value(fn_node: ast.FunctionDef) -> bool:
        for sub in ast.walk(fn_node):
            if sub is not fn_node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(sub, (ast.Yield, ast.YieldFrom)):
                return True
        return False

    @classmethod
    def _has_value_return(cls, fn_node: ast.FunctionDef) -> bool:
        for sub in ast.walk(fn_node):
            if sub is not fn_node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(sub, ast.Return) and sub.value is not None:
                if not (isinstance(sub.value, ast.Constant) and sub.value.value is None):
                    return True
            if isinstance(sub, (ast.Yield, ast.YieldFrom)):
                return True
        return False

    @staticmethod
    def _is_abstract_or_stub_body(fn_node: ast.FunctionDef) -> bool:
        for dec in fn_node.decorator_list:
            if (isinstance(dec, ast.Name) and dec.id == "abstractmethod") or (
                isinstance(dec, ast.Attribute) and dec.attr == "abstractmethod"
            ):
                return True
        meaningful: List[ast.stmt] = []
        for s in fn_node.body:
            if isinstance(s, ast.Pass):
                continue
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and (
                isinstance(s.value.value, str) or s.value.value is Ellipsis
            ):
                continue
            meaningful.append(s)
        if not meaningful:
            return True
        return bool(len(meaningful) == 1 and isinstance(meaningful[0], ast.Raise))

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

    @staticmethod
    def _extract_return_tuple_slot_names(stmts: Sequence[ast.stmt], expected_len: int) -> Dict[int, Tuple[str, int]]:
        """Extracts identifier names `(var_name, lineno)` for `return a, b` tuple slots when unambiguous."""
        slot_cands: Dict[int, Set[str]] = {}
        slot_lines: Dict[int, int] = {}
        for s in stmts:
            for node in ast.walk(s):
                if node is not s and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple) and len(node.value.elts) == expected_len:
                    for idx, elt in enumerate(node.value.elts):
                        if isinstance(elt, ast.Name) and not elt.id.startswith("_"):
                            slot_cands.setdefault(idx, set()).add(elt.id)
                            slot_lines.setdefault(idx, int(getattr(elt, "lineno", getattr(node, "lineno", 1))))
                        else:
                            slot_cands.setdefault(idx, set()).add("")
        out: Dict[int, Tuple[str, int]] = {}
        used_names: Set[str] = set()
        for idx, names in slot_cands.items():
            if len(names) == 1:
                (only_n,) = tuple(names)
                if only_n and only_n not in used_names:
                    used_names.add(only_n)
                    out[idx] = (only_n, slot_lines.get(idx, 1))
        return out

    def _discover_oop_submodels(self) -> List[str]:
        discovered_oop: List[str] = []
        is_init_hint = bool(
            self._focused_file_hint
            and (self._focused_file_hint == "__init__.py" or self._focused_file_hint.endswith("/__init__.py"))
        )
        hint_suffix = f"/{self._focused_file_hint}" if (self._focused_file_hint and not is_init_hint) else None
        for cls_name, cls_meta in self.extractor.static_classes.items():
            if cls_name.startswith("_"):
                continue
            if hint_suffix and not cls_meta._rel_file.replace("\\", "/").endswith(hint_suffix):
                continue
            for m_name, (m_fn, _mk, _mc, _md) in cls_meta._own_methods.items():
                if m_name.startswith("_"):
                    continue
                if self._has_value_return(m_fn) and not self._is_abstract_or_stub_body(m_fn):
                    sub_key = f"{cls_name}.{m_name}"
                    if sub_key not in discovered_oop:
                        discovered_oop.append(sub_key)
        return discovered_oop

    def list_oop_submodels(self) -> List[str]:
        """Devuelve la lista determinista de submodelos OOP públicos `ClassName.method` del paquete."""
        return list(self._oop_submodel_keys)

    def _discover_and_validate_submodels(self) -> None:
        self._oop_submodel_keys = self._discover_oop_submodels()
        is_init_hint = bool(
            self._focused_file_hint
            and (self._focused_file_hint == "__init__.py" or self._focused_file_hint.endswith("/__init__.py"))
        )
        hint_suffix = (
            f"/{self._focused_file_hint}"
            if (self._focused_file_hint and not is_init_hint and self.sidecar is None)
            else None
        )
        if hint_suffix:
            focused_public: Dict[str, ExtractedFunctionSpec] = {
                spec.name: spec
                for spec in self.extractor.qualified_functions.values()
                if not spec.name.startswith("_")
                and spec.rel_file.replace("\\", "/").endswith(hint_suffix)
                and self._has_value_return(spec.ast_node)
            }
        else:
            focused_public = {}
        non_init_public: Dict[str, ExtractedFunctionSpec] = focused_public or {
            name: spec
            for name, spec in self.extractor.functions.items()
            if not name.startswith("_")
            and not spec.rel_file.replace("\\", "/").endswith("/__init__.py")
            and self._has_value_return(spec.ast_node)
        }
        all_public_fns: Dict[str, ExtractedFunctionSpec] = focused_public or {
            name: spec
            for name, spec in self.extractor.functions.items()
            if not name.startswith("_") and self._has_value_return(spec.ast_node)
        }
        public_fns = non_init_public if non_init_public else all_public_fns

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
                if "." in ep_fn:
                    oop_pair = self._resolve_oop_submodel_spec(ep_fn, file_hint=sub_cfg.entrypoint_file)
                    if oop_pair is None:
                        raise ContractASTMismatchError(
                            f"OOP entrypoint '{ep_fn}' declared in actordb sidecar for submodel '{sub_name}' "
                            f"does not exist in package AST. Available OOP submodels: {self._oop_submodel_keys}",
                            submodel=sub_name,
                            missing_identifiers=[ep_fn],
                            available_actors=sorted(list(all_public_fns.keys()) + self._oop_submodel_keys),
                        )
                    fn_spec_oop, _ = oop_pair
                    self._submodel_to_fn[sub_name] = fn_spec_oop
                    self._ordered_submodels.append(sub_name)
                    continue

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

        # Respaldo puro OOP: si el paquete no define funciones top-level pero sí clases/métodos cuantitativos
        if not public_fns and self._oop_submodel_keys:
            for oop_k in self._oop_submodel_keys:
                oop_res = self._resolve_oop_submodel_spec(oop_k)
                if oop_res is not None:
                    self._submodel_to_fn[oop_k] = oop_res[0]
                    self._ordered_submodels.append(oop_k)
            if self._ordered_submodels:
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
          funciones públicas). Cualquier otra función pública o método `ClassName.method` sigue siendo accesible
          bajo demanda mediante `pkg:fn_name` o `pkg:ClassName.method` (`has_submodel(...)`).
        """
        return list(self._ordered_submodels)

    def has_submodel(self, submodel_name: str) -> bool:
        """Comprueba si `submodel_name` corresponde a un submodelo raíz, función pública o método OOP `ClassName.method`."""
        if not submodel_name:
            return False
        if submodel_name in self._submodel_to_fn:
            return True
        if "." in submodel_name and ":" not in submodel_name:
            return self._resolve_oop_submodel_spec(submodel_name) is not None
        if ":" in submodel_name:
            left_f, right_s = submodel_name.rsplit(":", 1)
            if "." in right_s:
                return self._resolve_oop_submodel_spec(right_s, file_hint=left_f) is not None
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

    @staticmethod
    def _extract_self_guard_bounds_and_orders(
        fn_node: ast.FunctionDef,
        field_names: Set[str],
    ) -> Tuple[Dict[str, Tuple[Optional[float], Optional[float]]], List[Tuple[str, str]]]:
        """Extracts `self.<field>` precondition bounds and sum-inequality orders (`self.a + self.b <= self.N`)."""

        class _SelfAttrToName(ast.NodeTransformer):
            def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
                self.generic_visit(node)
                if isinstance(node.value, ast.Name) and node.value.id == "self" and node.attr in field_names:
                    return ast.copy_location(ast.Name(id=node.attr, ctx=node.ctx), node)
                return node

        rewritten = _SelfAttrToName().visit(_py_copy.deepcopy(fn_node))
        assert isinstance(rewritten, ast.FunctionDef)
        g_bounds = StaticRepoASTExtractor._extract_guard_bounds(rewritten)
        lt_orders: List[Tuple[str, str]] = []

        def _collect_add_terms(expr_n: ast.AST) -> List[str]:
            if isinstance(expr_n, ast.Name) and expr_n.id in field_names:
                return [expr_n.id]
            if isinstance(expr_n, ast.BinOp) and isinstance(expr_n.op, ast.Add):
                return _collect_add_terms(expr_n.left) + _collect_add_terms(expr_n.right)
            return []

        for st in rewritten.body:
            if isinstance(st, ast.If) and StaticRepoASTExtractor._is_pure_raise_branch(st.body):
                disjs = st.test.values if (isinstance(st.test, ast.BoolOp) and isinstance(st.test.op, ast.Or)) else [st.test]
                for d in disjs:
                    if isinstance(d, ast.Compare) and len(d.ops) == 1 and len(d.comparators) == 1:
                        lhs, op, rhs = d.left, d.ops[0], d.comparators[0]
                        if isinstance(op, (ast.Gt, ast.GtE)) and isinstance(rhs, ast.Name) and rhs.id in field_names:
                            for t_v in _collect_add_terms(lhs):
                                if t_v != rhs.id and (t_v, rhs.id) not in lt_orders:
                                    lt_orders.append((t_v, rhs.id))
                        elif isinstance(op, (ast.Lt, ast.LtE)) and isinstance(lhs, ast.Name) and lhs.id in field_names:
                            for t_v in _collect_add_terms(rhs):
                                if t_v != lhs.id and (t_v, lhs.id) not in lt_orders:
                                    lt_orders.append((t_v, lhs.id))
        return g_bounds, lt_orders

    def _unwrap_delegating_varargs_method(
        self,
        cls_meta: _StaticClassMeta,
        m_fn: ast.FunctionDef,
    ) -> Optional[ExtractedFunctionSpec]:
        """Unwraps `@staticmethod def foo(*args, **kwargs): from ... import bar; return bar(*args, **kwargs)`."""
        if m_fn.args.vararg is None or m_fn.args.kwarg is None:
            return None
        user_pos = [
            a.arg
            for a in list(getattr(m_fn.args, "posonlyargs", [])) + list(m_fn.args.args)
            if a.arg not in ("self", "cls")
        ]
        if user_pos or m_fn.args.kwonlyargs:
            return None
        v_id = m_fn.args.vararg.arg
        kw_id = m_fn.args.kwarg.arg
        local_imp_map: Dict[str, Tuple[Optional[str], int, str]] = {}
        ret_call: Optional[ast.Call] = None
        for st in m_fn.body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            if isinstance(st, ast.ImportFrom):
                for al in st.names:
                    local_imp_map[al.asname or al.name] = (st.module, st.level or 0, al.name)
                continue
            if isinstance(st, ast.Return) and isinstance(st.value, ast.Call):
                ret_call = st.value
                continue
            return None
        if ret_call is None or not isinstance(ret_call.func, ast.Name):
            return None
        if (
            len(ret_call.args) != 1
            or not isinstance(ret_call.args[0], ast.Starred)
            or not isinstance(ret_call.args[0].value, ast.Name)
            or ret_call.args[0].value.id != v_id
        ):
            return None
        if (
            len(ret_call.keywords) != 1
            or ret_call.keywords[0].arg is not None
            or not isinstance(ret_call.keywords[0].value, ast.Name)
            or ret_call.keywords[0].value.id != kw_id
        ):
            return None
        callee_id = ret_call.func.id
        if callee_id in local_imp_map:
            imp_mod, imp_lvl, orig_fn = local_imp_map[callee_id]
            known_k = set(self.extractor.per_module_constants.keys())
            tgt_mod_k = StaticRepoASTExtractor._resolve_internal_module_key(
                cls_meta._module_key,
                cls_meta._rel_file.endswith("/__init__.py"),
                imp_mod,
                imp_lvl,
                known_k,
                {},
            )
            if tgt_mod_k and f"{tgt_mod_k}:{orig_fn}" in self.extractor.qualified_functions:
                return self.extractor.qualified_functions[f"{tgt_mod_k}:{orig_fn}"]
            if orig_fn in self.extractor.functions:
                return self.extractor.functions[orig_fn]
        if f"{cls_meta._module_key}:{callee_id}" in self.extractor.qualified_functions:
            return self.extractor.qualified_functions[f"{cls_meta._module_key}:{callee_id}"]
        return self.extractor.functions.get(callee_id)

    def _resolve_oop_submodel_spec(
        self,
        submodel_name: str,
        file_hint: Optional[str] = None,
    ) -> Optional[Tuple[ExtractedFunctionSpec, Dict[str, Any]]]:
        """Construye un `ExtractedFunctionSpec` unificado + metadatos `oop_invocation` para `ClassName.method`."""
        if "." not in submodel_name:
            return None
        cls_name, method_name = submodel_name.split(".", 1)
        if not cls_name or not method_name or cls_name.startswith("_") or method_name.startswith("_"):
            return None

        cls_meta: Optional[_StaticClassMeta] = None
        if file_hint:
            norm_fh = file_hint.replace("\\", "/").lstrip("./")
            for q_key, q_cls in self.extractor.qualified_static_classes.items():
                if q_cls._cls_name == cls_name and q_key.split(":", 1)[0].replace("\\", "/").endswith(norm_fh):
                    cls_meta = q_cls
                    break
        if cls_meta is None:
            cls_meta = self.extractor.static_classes.get(cls_name)
        if cls_meta is None:
            return None

        m_entry = cls_meta.lookup_method(method_name)
        if m_entry is None:
            return None
        owner_cls, m_fn, m_kind, m_consts, m_defs = m_entry
        if not self._has_value_return(m_fn) or self._is_abstract_or_stub_body(m_fn):
            return None

        eff_consts = dict(cls_meta._mod_consts) if cls_meta._mod_consts else dict(m_consts)
        eff_consts[cls_name] = cls_meta

        # 1. `@staticmethod`
        if m_kind == "staticmethod":
            unwrapped = self._unwrap_delegating_varargs_method(owner_cls, m_fn)
            if unwrapped is not None:
                syn_spec = ExtractedFunctionSpec(
                    name=method_name,
                    rel_file=cls_meta._rel_file,
                    lineno=m_fn.lineno,
                    end_lineno=getattr(m_fn, "end_lineno", m_fn.lineno),
                    params=list(unwrapped.params),
                    defaults=dict(unwrapped.defaults),
                    docstring=ast.get_docstring(m_fn) or unwrapped.docstring,
                    ast_node=unwrapped.ast_node,
                    sympy_expr=unwrapped.sympy_expr,
                    precondition_bounds=dict(unwrapped.precondition_bounds),
                    discontinuities=list(unwrapped.discontinuities),
                    guard_constraints=list(unwrapped.guard_constraints),
                    assert_constraints=list(unwrapped.assert_constraints),
                    module_key=unwrapped.module_key,
                    module_constants=dict(unwrapped.module_constants),
                    param_data_types=dict(unwrapped.param_data_types),
                    fn_aliases=dict(unwrapped.fn_aliases),
                    posonly_params=list(unwrapped.posonly_params),
                    kwonly_params=list(unwrapped.kwonly_params),
                    has_vararg=unwrapped.has_vararg,
                    has_kwarg=unwrapped.has_kwarg,
                )
                oop_meta = {
                    "class_name": cls_name,
                    "method_name": method_name,
                    "method_kind": "staticmethod",
                    "init_params": [],
                    "init_param_rename": {},
                    "method_params": list(unwrapped.params) + list(unwrapped.kwonly_params),
                    "init_posonly": [],
                    "method_posonly": list(unwrapped.posonly_params),
                }
                return syn_spec, oop_meta

            sm_spec = self.extractor._build_function_spec(
                m_fn, cls_meta._rel_file, owner_cls._module_key, eff_consts, {}
            )
            # Note: `_build_function_spec` strips `'self'`/`'cls'`, which for `@staticmethod` would only matter if an arg were named self/cls
            oop_meta = {
                "class_name": cls_name,
                "method_name": method_name,
                "method_kind": "staticmethod",
                "init_params": [],
                "init_param_rename": {},
                "method_params": list(sm_spec.params) + list(sm_spec.kwonly_params),
                "init_posonly": [],
                "method_posonly": list(sm_spec.posonly_params),
            }
            return sm_spec, oop_meta

        # 2. `@classmethod`
        if m_kind == "classmethod":
            raw_all_pos = list(getattr(m_fn.args, "posonlyargs", [])) + list(m_fn.args.args)
            cls_arg_name = raw_all_pos[0].arg if raw_all_pos else "cls"
            rem_pos = raw_all_pos[1:]
            n_defs_cm = len(m_fn.args.defaults)
            cm_defaults_ast = list(m_fn.args.defaults[-len(rem_pos) :]) if (n_defs_cm and rem_pos) else []
            trimmed_fn = ast.FunctionDef(
                name=method_name,
                args=ast.arguments(
                    posonlyargs=[],
                    args=rem_pos,
                    vararg=m_fn.args.vararg,
                    kwonlyargs=list(m_fn.args.kwonlyargs),
                    kw_defaults=list(m_fn.args.kw_defaults),
                    kwarg=m_fn.args.kwarg,
                    defaults=cm_defaults_ast,
                ),
                body=list(m_fn.body),
                decorator_list=[],
                returns=m_fn.returns,
                lineno=m_fn.lineno,
            )
            eff_cm_consts = dict(eff_consts)
            eff_cm_consts[cls_arg_name] = cls_meta
            cm_spec = self.extractor._build_function_spec(
                trimmed_fn, cls_meta._rel_file, owner_cls._module_key, eff_cm_consts, {}
            )
            oop_meta = {
                "class_name": cls_name,
                "method_name": method_name,
                "method_kind": "classmethod",
                "bound_cls_arg": cls_arg_name,
                "init_params": [],
                "init_param_rename": {},
                "method_params": list(cm_spec.params) + list(cm_spec.kwonly_params),
                "init_posonly": [],
                "method_posonly": list(cm_spec.posonly_params),
            }
            return cm_spec, oop_meta

        # 3. `property` or `instance` method: synthesize `inst = ClassName(...); return inst.method(...)`
        init_pos_args: List[ast.arg] = []
        init_kwonly_args: List[ast.arg] = []
        init_defaults_val: Dict[str, Any] = {}
        init_posonly_names: List[str] = []
        init_guard_bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        init_lt_orders: List[Tuple[str, str]] = []
        init_has_kwarg = False

        init_entry = cls_meta.lookup_method("__init__")
        if (cls_meta._is_dataclass and init_entry is None) or cls_meta._is_namedtuple:
            dc_fields = cls_meta.all_fields()
            dc_field_names = {f.name for f in dc_fields}
            for fs in dc_fields:
                init_pos_args.append(ast.arg(arg=fs.name, annotation=fs.annotation, lineno=cls_meta._lineno))
                if fs.has_default:
                    init_defaults_val[fs.name] = fs.make_default()
            for anc_c in cls_meta.mro_classes():
                if "__post_init__" in anc_c._own_methods:
                    pi_fn = anc_c._own_methods["__post_init__"][0]
                    pi_b, pi_lt = self._extract_self_guard_bounds_and_orders(pi_fn, dc_field_names)
                    for bk, (blb, bub) in pi_b.items():
                        prev_b = init_guard_bounds.get(bk, (None, None))
                        nlb = blb if prev_b[0] is None else (max(prev_b[0], blb) if blb is not None else prev_b[0])
                        nub = bub if prev_b[1] is None else (min(prev_b[1], bub) if bub is not None else prev_b[1])
                        init_guard_bounds[bk] = (nlb, nub)
                    for lo_i, hi_i in pi_lt:
                        if (lo_i, hi_i) not in init_lt_orders:
                            init_lt_orders.append((lo_i, hi_i))
        elif init_entry is not None:
            _i_own, i_fn, _ik, _ic, i_defs = init_entry
            if i_fn.args.vararg is not None and len(
                [a for a in i_fn.args.args if a.arg != "self"]
            ) == 0 and not i_fn.args.kwonlyargs and i_fn.args.kwarg is None:
                return None
            init_posonly_names = [a.arg for a in getattr(i_fn.args, "posonlyargs", []) if a.arg != "self"]
            init_pos_args = [
                ast.arg(arg=a.arg, annotation=a.annotation, lineno=getattr(a, "lineno", i_fn.lineno))
                for a in list(getattr(i_fn.args, "posonlyargs", [])) + list(i_fn.args.args)
                if a.arg != "self"
            ]
            init_kwonly_args = [
                ast.arg(arg=a.arg, annotation=a.annotation, lineno=getattr(a, "lineno", i_fn.lineno))
                for a in i_fn.args.kwonlyargs
            ]
            init_defaults_val = dict(i_defs)
            init_has_kwarg = i_fn.args.kwarg is not None
            init_guard_bounds.update(StaticRepoASTExtractor._extract_guard_bounds(i_fn))
            _, i_lt, _, _ = self._extract_ast_poles_and_orders(
                i_fn, {a.arg for a in init_pos_args + init_kwonly_args}, eff_consts
            )
            init_lt_orders.extend(i_lt)

        # If `__init__` accepts `**kwargs`, discover `self.<attr>` / `self._<attr>` read by `m_fn`
        kwarg_injected_names: List[str] = []
        if init_has_kwarg:
            ok_dv, dv_map = cls_meta.lookup_const("_DEFAULT_VALUES")
            valid_kw_attrs: Set[str] = set()
            dv_defaults: Dict[str, Any] = {}
            if ok_dv and isinstance(dv_map, dict):
                for dk, dv in dv_map.items():
                    if isinstance(dk, str):
                        clean_dk = dk.lstrip("_")
                        valid_kw_attrs.add(clean_dk)
                        dv_defaults[clean_dk] = dv
            for anc_c in cls_meta.mro_classes():
                for pk_n, (_pfn, pkind, _pc, _pd) in anc_c._own_methods.items():
                    if pkind == "property" and not pk_n.startswith("_"):
                        valid_kw_attrs.add(pk_n)

            referenced_attrs: List[str] = []

            def _scan_self_loads(ast_target: ast.AST, depth_s: int = 0) -> None:
                if depth_s > 2:
                    return
                for n_s in ast.walk(ast_target):
                    if isinstance(n_s, ast.Attribute) and isinstance(n_s.value, ast.Name) and n_s.value.id == "self":
                        raw_at = n_s.attr
                        clean_at = raw_at.lstrip("_")
                        if clean_at in valid_kw_attrs and clean_at not in referenced_attrs:
                            referenced_attrs.append(clean_at)
                        sub_m = cls_meta.lookup_method(raw_at)
                        if sub_m is not None and sub_m[1] is not m_fn:
                            _scan_self_loads(sub_m[1], depth_s + 1)

            _scan_self_loads(m_fn, 0)
            existing_init_names = {a.arg for a in init_pos_args + init_kwonly_args}
            for cand_kw in referenced_attrs[:8]:
                if cand_kw not in existing_init_names:
                    init_kwonly_args.append(ast.arg(arg=cand_kw, annotation=None, lineno=m_fn.lineno))
                    init_defaults_val[cand_kw] = dv_defaults.get(cand_kw)
                    kwarg_injected_names.append(cand_kw)

        # Extract method parameters (empty for `@property`)
        m_posonly_names: List[str] = []
        m_pos_args: List[ast.arg] = []
        m_kwonly_args: List[ast.arg] = []
        m_defaults_val: Dict[str, Any] = {}
        if m_kind != "property":
            if m_fn.args.vararg is not None:
                return None
            m_posonly_names = [a.arg for a in getattr(m_fn.args, "posonlyargs", []) if a.arg != "self"]
            m_pos_args = [
                ast.arg(arg=a.arg, annotation=a.annotation, lineno=getattr(a, "lineno", m_fn.lineno))
                for a in list(getattr(m_fn.args, "posonlyargs", [])) + list(m_fn.args.args)
                if a.arg != "self"
            ]
            m_kwonly_args = [
                ast.arg(arg=a.arg, annotation=a.annotation, lineno=getattr(a, "lineno", m_fn.lineno))
                for a in m_fn.args.kwonlyargs
            ]
            m_defaults_val = dict(m_defs)

        method_param_names = {a.arg for a in m_pos_args + m_kwonly_args}
        init_param_rename: Dict[str, str] = {}
        final_init_call_pos: List[ast.expr] = []
        final_init_call_kw: List[ast.keyword] = []

        comb_req_args: List[ast.arg] = []
        comb_opt_args: List[ast.arg] = []
        comb_defaults_map: Dict[str, Any] = {}
        exposed_init_params: List[str] = []

        for ia in init_pos_args + init_kwonly_args:
            orig_in = ia.arg
            is_pos_init = ia in init_pos_args
            has_id = orig_in in init_defaults_val
            if orig_in in method_param_names:
                if has_id:
                    # Keep colliding optional constructor arg at its default; expose method parameter cleanly
                    continue
                syn_in = f"init_{orig_in}"
                init_param_rename[syn_in] = orig_in
                ia_eff = ast.arg(arg=syn_in, annotation=ia.annotation, lineno=ia.lineno)
            else:
                syn_in = orig_in
                ia_eff = ia

            exposed_init_params.append(syn_in)
            if has_id:
                comb_opt_args.append(ia_eff)
                comb_defaults_map[syn_in] = init_defaults_val[orig_in]
            else:
                comb_req_args.append(ia_eff)

            if is_pos_init and (orig_in in init_posonly_names or (not init_has_kwarg and not kwarg_injected_names and not has_id)):
                final_init_call_pos.append(ast.Name(id=syn_in, ctx=ast.Load()))
            else:
                final_init_call_kw.append(ast.keyword(arg=orig_in, value=ast.Name(id=syn_in, ctx=ast.Load())))

        final_m_call_pos: List[ast.expr] = []
        final_m_call_kw: List[ast.keyword] = []
        exposed_method_params: List[str] = []

        for ma in m_pos_args + m_kwonly_args:
            mn = ma.arg
            is_pos_m = ma in m_pos_args
            has_md = mn in m_defaults_val
            exposed_method_params.append(mn)
            if has_md:
                comb_opt_args.append(ma)
                comb_defaults_map[mn] = m_defaults_val[mn]
            else:
                comb_req_args.append(ma)
            if is_pos_m and (mn in m_posonly_names or not has_md):
                final_m_call_pos.append(ast.Name(id=mn, ctx=ast.Load()))
            else:
                final_m_call_kw.append(ast.keyword(arg=mn, value=ast.Name(id=mn, ctx=ast.Load())))

        comb_all_args = comb_req_args + comb_opt_args
        if not comb_all_args:
            return None

        # Synthetic wrapper AST:
        #   __cge_self = ClassName(...)
        #   return __cge_self.prop  OR  return __cge_self.method(...)
        # When kwargs came from `**kwargs` discovery and remain `None`, filter out `None` kwargs dynamically if injected:
        wrapper_stmts: List[ast.stmt] = []
        if kwarg_injected_names:
            non_inj_kw = [kw for kw in final_init_call_kw if kw.arg not in kwarg_injected_names]
            wrapper_stmts.append(
                ast.Assign(
                    targets=[ast.Name(id="_cge_kw", ctx=ast.Store())],
                    value=ast.Dict(
                        keys=[ast.Constant(value=kw.arg) for kw in non_inj_kw],
                        values=[kw.value for kw in non_inj_kw],
                    ),
                    lineno=m_fn.lineno,
                )
            )
            for inj_k in kwarg_injected_names:
                wrapper_stmts.append(
                    ast.If(
                        test=ast.Compare(
                            left=ast.Name(id=inj_k, ctx=ast.Load()),
                            ops=[ast.IsNot()],
                            comparators=[ast.Constant(value=None)],
                        ),
                        body=[
                            ast.Assign(
                                targets=[
                                    ast.Subscript(
                                        value=ast.Name(id="_cge_kw", ctx=ast.Load()),
                                        slice=ast.Constant(value=inj_k),
                                        ctx=ast.Store(),
                                    )
                                ],
                                value=ast.Name(id=inj_k, ctx=ast.Load()),
                                lineno=m_fn.lineno,
                            )
                        ],
                        orelse=[],
                        lineno=m_fn.lineno,
                    )
                )
            init_call_expr = ast.Call(
                func=ast.Name(id=cls_name, ctx=ast.Load()),
                args=final_init_call_pos,
                keywords=[ast.keyword(arg=None, value=ast.Name(id="_cge_kw", ctx=ast.Load()))],
                lineno=cls_meta._lineno,
            )
        else:
            init_call_expr = ast.Call(
                func=ast.Name(id=cls_name, ctx=ast.Load()),
                args=final_init_call_pos,
                keywords=final_init_call_kw,
                lineno=cls_meta._lineno,
            )

        wrapper_stmts.append(
            ast.Assign(
                targets=[ast.Name(id="_cge_self", ctx=ast.Store())],
                value=init_call_expr,
                lineno=cls_meta._lineno,
            )
        )
        if m_kind == "property":
            ret_expr_ast: ast.expr = ast.Attribute(
                value=ast.Name(id="_cge_self", ctx=ast.Load()),
                attr=method_name,
                ctx=ast.Load(),
                lineno=m_fn.lineno,
            )
        else:
            ret_expr_ast = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="_cge_self", ctx=ast.Load()),
                    attr=method_name,
                    ctx=ast.Load(),
                ),
                args=final_m_call_pos,
                keywords=final_m_call_kw,
                lineno=m_fn.lineno,
            )
        wrapper_stmts.append(ast.Return(value=ret_expr_ast, lineno=getattr(m_fn, "end_lineno", m_fn.lineno)))

        syn_fn_node = ast.FunctionDef(
            name=method_name,
            args=ast.arguments(
                posonlyargs=[],
                args=comb_all_args,
                vararg=None,
                kwonlyargs=[],
                kw_defaults=[],
                kwarg=None,
                defaults=[ast.Constant(value=None) for _ in comb_opt_args],
            ),
            body=wrapper_stmts,
            decorator_list=[],
            returns=m_fn.returns,
            lineno=m_fn.lineno,
        )
        ast.fix_missing_locations(syn_fn_node)

        # Merge data types and guard bounds from both constructor and method
        comb_dtypes: Dict[str, str] = {}
        if init_entry is not None:
            i_dt = _VanguardRepoASTExtractor._infer_param_data_types(init_entry[1], init_defaults_val)
            for k_d, v_d in i_dt.items():
                mapped_k = next((sk for sk, ok in init_param_rename.items() if ok == k_d), k_d)
                comb_dtypes[mapped_k] = v_d
        m_dt = _VanguardRepoASTExtractor._infer_param_data_types(m_fn, m_defaults_val)
        comb_dtypes.update(m_dt)
        syn_dt = _VanguardRepoASTExtractor._infer_param_data_types(syn_fn_node, comb_defaults_map)
        for k_s, v_s in syn_dt.items():
            comb_dtypes.setdefault(k_s, v_s)

        merged_g_bounds = dict(init_guard_bounds)
        for k_mb, v_mb in StaticRepoASTExtractor._extract_guard_bounds(m_fn).items():
            prev_mb = merged_g_bounds.get(k_mb, (None, None))
            nlb = v_mb[0] if prev_mb[0] is None else (max(prev_mb[0], v_mb[0]) if v_mb[0] is not None else prev_mb[0])
            nub = v_mb[1] if prev_mb[1] is None else (min(prev_mb[1], v_mb[1]) if v_mb[1] is not None else prev_mb[1])
            merged_g_bounds[k_mb] = (nlb, nub)

        syn_spec = ExtractedFunctionSpec(
            name=method_name,
            rel_file=cls_meta._rel_file,
            lineno=m_fn.lineno,
            end_lineno=getattr(m_fn, "end_lineno", m_fn.lineno),
            params=[a.arg for a in comb_all_args],
            defaults=comb_defaults_map,
            docstring=ast.get_docstring(m_fn) or "",
            ast_node=syn_fn_node,
            sympy_expr=None,
            precondition_bounds=merged_g_bounds,
            discontinuities=[],
            guard_constraints=StaticRepoASTExtractor._extract_guard_constraints(m_fn, eff_consts),
            assert_constraints=[],
            module_key=owner_cls._module_key or cls_meta._module_key,
            module_constants=eff_consts,
            param_data_types=comb_dtypes,
            fn_aliases={},
            posonly_params=[],
            kwonly_params=[],
            has_vararg=False,
            has_kwarg=False,
        )
        oop_meta = {
            "class_name": cls_name,
            "method_name": method_name,
            "method_kind": m_kind,
            "init_params": exposed_init_params,
            "init_param_rename": init_param_rename,
            "method_params": exposed_method_params,
            "init_posonly": init_posonly_names,
            "method_posonly": m_posonly_names,
            "extra_strict_lt_pairs": init_lt_orders,
            "method_ast_node": m_fn,
            "init_ast_node": init_entry[1] if init_entry is not None else None,
        }
        return syn_spec, oop_meta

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
    ) -> Tuple[
        Dict[str, Set[float]],
        List[Tuple[str, str]],
        Dict[str, Tuple[Optional[float], Optional[float]]],
        Set[str],
    ]:
        """Extrae polos estáticos `x == c`, pares `a < b`, dominio real y claves discretas de tablas `dict`."""
        poles: Dict[str, Set[float]] = {}
        strict_lt_pairs: List[Tuple[str, str]] = []
        real_domain_hints: Dict[str, List[Optional[float]]] = {}
        discrete_table_params: Set[str] = set()
        consts = mod_consts or {}

        def _hint_lb(var: str, lb_v: float) -> None:
            cur = real_domain_hints.setdefault(var, [None, None])
            cur[0] = lb_v if cur[0] is None else max(cur[0], lb_v)

        def _hint_ub(var: str, ub_v: float) -> None:
            cur = real_domain_hints.setdefault(var, [None, None])
            cur[1] = ub_v if cur[1] is None else min(cur[1], ub_v)

        def _record_int_table_lookup(dict_expr: ast.AST, key_expr: ast.AST) -> None:
            if not (isinstance(key_expr, ast.Name) and key_expr.id in active_set):
                return
            if isinstance(dict_expr, ast.Name) and dict_expr.id in consts:
                d_obj = consts[dict_expr.id]
                if (
                    isinstance(d_obj, dict)
                    and len(d_obj) >= 2
                    and all(isinstance(k, int) and not isinstance(k, bool) for k in d_obj)
                ):
                    int_keys = [int(k) for k in d_obj]
                    _hint_lb(key_expr.id, float(min(int_keys)))
                    _hint_ub(key_expr.id, float(max(int_keys)))
                    discrete_table_params.add(key_expr.id)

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
            if isinstance(sub, ast.Subscript) and isinstance(sub.ctx, ast.Load):
                _record_int_table_lookup(sub.value, sub.slice)
            elif isinstance(sub, ast.Compare) and len(sub.ops) == 1 and len(sub.comparators) == 1:
                if isinstance(sub.ops[0], (ast.In, ast.NotIn)):
                    _record_int_table_lookup(sub.comparators[0], sub.left)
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
                if isinstance(sub.func, ast.Attribute) and sub.func.attr == "get" and len(sub.args) >= 1:
                    _record_int_table_lookup(sub.func.value, sub.args[0])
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
                        elif isinstance(op, (ast.Gt, ast.GtE)) and isinstance(lhs, ast.BinOp) and isinstance(lhs.op, ast.Add):
                            if isinstance(rhs, ast.Name) and rhs.id in active_set:
                                for add_t in (lhs.left, lhs.right):
                                    if isinstance(add_t, ast.Name) and add_t.id in active_set and add_t.id != rhs.id:
                                        strict_lt_pairs.append((add_t.id, rhs.id))
                            elif _num_val(rhs) == 1.0:
                                for add_t in (lhs.left, lhs.right):
                                    if isinstance(add_t, ast.Name) and add_t.id in active_set:
                                        _hint_ub(add_t.id, 0.45)
                        elif isinstance(op, (ast.Lt, ast.LtE)) and isinstance(rhs, ast.BinOp) and isinstance(rhs.op, ast.Add):
                            if isinstance(lhs, ast.Name) and lhs.id in active_set:
                                for add_t in (rhs.left, rhs.right):
                                    if isinstance(add_t, ast.Name) and add_t.id in active_set and add_t.id != lhs.id:
                                        strict_lt_pairs.append((add_t.id, lhs.id))

        return (
            poles,
            strict_lt_pairs,
            {k: (v[0], v[1]) for k, v in real_domain_hints.items()},
            discrete_table_params,
        )

    def _collect_transitive_poles_and_orders(
        self,
        fn_spec: ExtractedFunctionSpec,
        active_set: Set[str],
        mod_consts: Dict[str, Any],
        oop_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[
        Dict[str, Set[float]],
        List[Tuple[str, str]],
        Dict[str, Tuple[Optional[float], Optional[float]]],
        Set[str],
    ]:
        """Propaga polos, órdenes, dominio real y claves de tabla desde el cuerpo propio, helpers y métodos OOP."""
        poles, lt_pairs, hints_raw, disc_tables = self._extract_ast_poles_and_orders(
            fn_spec.ast_node, active_set, mod_consts
        )
        hints: Dict[str, List[Optional[float]]] = {k: [v[0], v[1]] for k, v in hints_raw.items()}

        def _merge_sub_extraction(
            sub_ast: Optional[ast.FunctionDef],
            sub_to_caller: Dict[str, str],
            sub_consts: Dict[str, Any],
        ) -> None:
            if sub_ast is None or not sub_to_caller:
                return
            h_poles, h_lt, h_hints, h_dtables = self._extract_ast_poles_and_orders(
                sub_ast, set(sub_to_caller.keys()), sub_consts
            )
            for hp, pset in h_poles.items():
                cp = sub_to_caller[hp]
                poles.setdefault(cp, set()).update(pset)
            for h_lo, h_hi in h_lt:
                if h_lo in sub_to_caller and h_hi in sub_to_caller:
                    pair_c = (sub_to_caller[h_lo], sub_to_caller[h_hi])
                    if pair_c[0] != pair_c[1] and pair_c not in lt_pairs:
                        lt_pairs.append(pair_c)
            for hp, (hlb, hub) in h_hints.items():
                cp = sub_to_caller[hp]
                cur = hints.setdefault(cp, [None, None])
                if hlb is not None:
                    cur[0] = hlb if cur[0] is None else max(cur[0], hlb)
                if hub is not None:
                    cur[1] = hub if cur[1] is None else min(cur[1], hub)
            for hp_dt in h_dtables:
                disc_tables.add(sub_to_caller[hp_dt])

        if oop_meta is not None:
            m_ast = oop_meta.get("method_ast_node")
            if isinstance(m_ast, ast.FunctionDef):
                m_map = {p: p for p in oop_meta.get("method_params", []) if p in active_set}
                _merge_sub_extraction(m_ast, m_map, mod_consts)
            i_ast = oop_meta.get("init_ast_node")
            if isinstance(i_ast, ast.FunctionDef):
                ren_map: Dict[str, str] = oop_meta.get("init_param_rename", {})
                i_map: Dict[str, str] = {}
                for syn_p in oop_meta.get("init_params", []):
                    if syn_p in active_set:
                        orig_p = ren_map.get(syn_p, syn_p)
                        i_map[orig_p] = syn_p
                _merge_sub_extraction(i_ast, i_map, mod_consts)
            for lo_e, hi_e in oop_meta.get("extra_strict_lt_pairs", []):
                if lo_e in active_set and hi_e in active_set and lo_e != hi_e and (lo_e, hi_e) not in lt_pairs:
                    lt_pairs.append((lo_e, hi_e))

        scan_roots: List[ast.FunctionDef] = [fn_spec.ast_node]
        if oop_meta is not None and isinstance(oop_meta.get("method_ast_node"), ast.FunctionDef):
            scan_roots.append(oop_meta["method_ast_node"])

        for root_fn in scan_roots:
            for node in ast.walk(root_fn):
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
                _merge_sub_extraction(h_spec.ast_node, h_to_caller, h_spec.module_constants)

        return poles, lt_pairs, {k: (v[0], v[1]) for k, v in hints.items()}, disc_tables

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

    @classmethod
    def _extract_none_branch_subsets(
        cls,
        fn_node: ast.FunctionDef,
        none_params: Sequence[str],
        static_env: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[List[str]], bool]:
        """Deduce `(candidate_subsets, has_unconditional_guard)` para parámetros `=None`."""
        none_set = set(none_params)
        s_env = static_env or {}
        candidates: List[List[str]] = []
        unconditional_req: Set[str] = set()
        either_or_groups: List[List[str]] = []

        def _is_param_is_none(expr_n: ast.AST) -> Optional[str]:
            if isinstance(expr_n, ast.Compare) and len(expr_n.ops) == 1 and len(expr_n.comparators) == 1:
                lhs, op, rhs = expr_n.left, expr_n.ops[0], expr_n.comparators[0]
                if isinstance(op, ast.Is):
                    if isinstance(lhs, ast.Name) and lhs.id in none_set and isinstance(rhs, ast.Constant) and rhs.value is None:
                        return lhs.id
                    if isinstance(rhs, ast.Name) and rhs.id in none_set and isinstance(lhs, ast.Constant) and lhs.value is None:
                        return rhs.id
            return None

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
                return [p for p in none_params if p in (must_active | unconditional_req)]
            if must_none and len(must_none) < len(none_params):
                return [p for p in none_params if p not in must_none]
            return None

        def _extract_from_raise_guard(test: ast.AST, top_level: bool = False) -> List[List[str]]:
            out_subs: List[List[str]] = []
            p_single = _is_param_is_none(test)
            if p_single is not None:
                if top_level:
                    unconditional_req.add(p_single)
                out_subs.append([p for p in none_params if p in (unconditional_req | {p_single})])
                return out_subs

            # `if p1 is None or p2 is None: raise` => BOTH p1 and p2 must be non-None!
            if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
                or_vars = [_is_param_is_none(v) for v in test.values]
                if all(v is not None for v in or_vars) and or_vars:
                    req_all = {v for v in or_vars if v is not None}
                    if top_level:
                        unconditional_req.update(req_all)
                    out_subs.append([p for p in none_params if p in (unconditional_req | req_all)])
                    return out_subs

            # `if a is None and b is None: raise` => AT LEAST ONE of `{a, b}` must be non-None!
            if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
                and_none_vars: List[str] = []
                all_and_none = True
                req_disj: Set[str] = set()
                has_disj = False
                for ct in test.values:
                    b_ct = cls._eval_static_branch_truth(ct, s_env) if s_env else None
                    if b_ct is True:
                        continue
                    if b_ct is False:
                        return []
                    pv = _is_param_is_none(ct)
                    if pv is not None:
                        and_none_vars.append(pv)
                        continue
                    all_and_none = False
                    if isinstance(ct, ast.BoolOp) and isinstance(ct.op, ast.Or):
                        dv_list = [_is_param_is_none(dv) for dv in ct.values]
                        if all(x is not None for x in dv_list) and dv_list:
                            has_disj = True
                            req_disj.update(x for x in dv_list if x is not None)
                if all_and_none and len(and_none_vars) >= 2:
                    if top_level:
                        either_or_groups.append(and_none_vars)
                    for alt_p in and_none_vars:
                        out_subs.append([p for p in none_params if p in (unconditional_req | {alt_p})])
                    return out_subs
                if has_disj and req_disj:
                    if top_level:
                        unconditional_req.update(req_disj)
                    out_subs.append([p for p in none_params if p in (unconditional_req | req_disj)])
                    return out_subs
            return out_subs

        def _walk_ifs(stmts: Sequence[ast.stmt], is_top: bool = False) -> None:
            for st in stmts:
                if isinstance(st, ast.If):
                    b_static = cls._eval_static_branch_truth(st.test, s_env) if s_env else None
                    if b_static is True:
                        if not StaticRepoASTExtractor._is_pure_raise_branch(st.body):
                            _walk_ifs(st.body, is_top=is_top)
                        continue
                    if b_static is False:
                        _walk_ifs(st.orelse, is_top=is_top)
                        continue
                    if StaticRepoASTExtractor._is_pure_raise_branch(st.body):
                        for rg in _extract_from_raise_guard(st.test, top_level=is_top):
                            if rg and rg not in candidates:
                                candidates.append(rg)
                    else:
                        sub = _extract_from_test(st.test)
                        if sub and sub not in candidates:
                            candidates.append(sub)
                        _walk_ifs(st.body, is_top=False)
                    _walk_ifs(st.orelse, is_top=False)

        _walk_ifs(fn_node.body, is_top=True)

        prioritized: List[List[str]] = []
        if unconditional_req:
            if either_or_groups:
                for grp in either_or_groups:
                    for alt_v in grp:
                        comb_s = [p for p in none_params if p in (unconditional_req | {alt_v})]
                        if comb_s not in prioritized:
                            prioritized.append(comb_s)
            req_only = [p for p in none_params if p in unconditional_req]
            if req_only and req_only not in prioritized:
                prioritized.append(req_only)
        for c_sub in candidates:
            merged_c = [p for p in none_params if (p in c_sub or p in unconditional_req)]
            if merged_c and merged_c not in prioritized:
                prioritized.append(merged_c)
            if c_sub and c_sub not in prioritized:
                prioritized.append(c_sub)

        return prioritized, bool(unconditional_req or either_or_groups)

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
        oop_meta: Optional[Dict[str, Any]] = None,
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
            for extra_k, extra_v in fn_spec.defaults.items():
                if extra_k not in fn_spec.params and extra_k not in fixed_sc:
                    fixed_sc[extra_k] = extra_v
            return [(active_sc, fixed_sc)]

        base_active: List[str] = []
        optional_bool_flags: List[str] = []
        fixed_non_numeric: Dict[str, Any] = {}
        optional_none_params: List[str] = []
        finite_enum_guarded = set(self._extract_finite_membership_guarded_params(fn_spec.ast_node))
        if oop_meta is not None:
            if isinstance(oop_meta.get("method_ast_node"), ast.FunctionDef):
                finite_enum_guarded |= self._extract_finite_membership_guarded_params(oop_meta["method_ast_node"])
            if isinstance(oop_meta.get("init_ast_node"), ast.FunctionDef):
                finite_enum_guarded |= self._extract_finite_membership_guarded_params(oop_meta["init_ast_node"])

        inspect_nodes: List[ast.FunctionDef] = [fn_spec.ast_node]
        if oop_meta is not None:
            if isinstance(oop_meta.get("method_ast_node"), ast.FunctionDef):
                inspect_nodes.append(oop_meta["method_ast_node"])
            if isinstance(oop_meta.get("init_ast_node"), ast.FunctionDef):
                inspect_nodes.append(oop_meta["init_ast_node"])

        for p_name in fn_spec.params:
            if p_name not in fn_spec.defaults:
                base_active.append(p_name)
                continue
            def_v = fn_spec.defaults[p_name]
            if def_v is None:
                orig_p_chk = (oop_meta.get("init_param_rename", {}).get(p_name, p_name)) if oop_meta else p_name
                if any(
                    self._is_non_numeric_optional_annotation(in_n, orig_p_chk, fn_spec.module_constants)
                    for in_n in inspect_nodes
                ):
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

        # Also preserve optional keyword-only defaults and bound `cls` in `fixed_non_numeric`
        for kw_p in fn_spec.kwonly_params:
            if kw_p not in fn_spec.params and kw_p in fn_spec.defaults:
                fixed_non_numeric[kw_p] = fn_spec.defaults[kw_p]
        for extra_k, extra_v in fn_spec.defaults.items():
            if extra_k not in fn_spec.params and extra_k not in fixed_non_numeric:
                fixed_non_numeric[extra_k] = extra_v

        partitions: List[Tuple[List[str], Dict[str, Any]]] = []
        if not optional_none_params:
            partitions.append((base_active, fixed_non_numeric))
        else:
            static_branch_env = {**fn_spec.module_constants, **fixed_non_numeric}
            guard_node = (
                oop_meta["method_ast_node"]
                if (oop_meta and isinstance(oop_meta.get("method_ast_node"), ast.FunctionDef))
                else fn_spec.ast_node
            )
            ast_subs, has_uncond_guard = self._extract_none_branch_subsets(
                guard_node, optional_none_params, static_env=static_branch_env
            )
            subset_list: List[List[str]] = []
            if base_active and not has_uncond_guard:
                subset_list.append([])
            for ast_sub in ast_subs:
                if ast_sub not in subset_list:
                    subset_list.append(ast_sub)
            if base_active and has_uncond_guard and [] not in subset_list:
                subset_list.append([])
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
            for single_p in optional_none_params[:6]:
                if [single_p] not in subset_list:
                    subset_list.append([single_p])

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

    @staticmethod
    def _get_any_object_attr(obj: Any, attr_name: str) -> Any:
        if isinstance(obj, _SafeASTInstance):
            if attr_name in obj._attrs:
                return obj._attrs[attr_name]
            prop_m = obj._cls_type.lookup_method(attr_name)
            if prop_m is not None and prop_m[2] == "property":
                p_owner, p_fn, _pk, p_consts, p_defs = prop_m
                interp = _VanguardSafeASTInterpreter(
                    env=dict(p_consts),
                    max_loop_steps=5_000,
                    helper_specs=(
                        p_owner._extractor_ref._per_module_helpers.get(p_owner._module_key, {})
                        if p_owner._extractor_ref is not None
                        else {}
                    ),
                    extractor_ref=p_owner._extractor_ref,
                )
                return interp._invoke_class_fn(p_owner, p_fn, p_consts, p_defs, obj, True, [], {})
            ok_c, c_val = obj._cls_type.lookup_const(attr_name)
            if ok_c:
                return c_val
            raise AttributeError(f"'{obj._cls_type._cls_name}' has no attribute '{attr_name}'")
        return getattr(obj, attr_name)

    @classmethod
    def project_return_value(
        cls,
        raw_ret: Any,
        projection: Optional[Dict[str, Any]],
        target_id: str = "",
    ) -> Tuple[bool, Optional[float]]:
        """Projects a raw return value (from safe AST simulation OR real Python runtime) onto a finite scalar."""
        if projection is None:
            if isinstance(raw_ret, dict):
                if target_id not in raw_ret:
                    return False, None
                return cls._unwrap_scalar_return(raw_ret[target_id])
            if isinstance(raw_ret, (tuple, list, set, _SafeASTInstance, _BoundedGeneratorSeq)):
                return False, None
            return cls._unwrap_scalar_return(raw_ret)

        kind = projection.get("kind")
        if kind == "dict_key":
            key_k = projection.get("key")
            if not isinstance(raw_ret, dict) or key_k not in raw_ret:
                return False, None
            return cls._unwrap_scalar_return(raw_ret[key_k])

        if kind == "mapping_agg":
            if not isinstance(raw_ret, dict) or not raw_ret:
                return False, None
            vals_m: List[float] = []
            for v_item in raw_ret.values():
                ok_v, fv_v = cls._unwrap_scalar_return(v_item)
                if not ok_v or fv_v is None:
                    return False, None
                vals_m.append(fv_v)
            op_m = projection.get("op", "max")
            agg_v = math.fsum(vals_m) if op_m == "sum" else max(vals_m)
            return (True, agg_v) if math.isfinite(agg_v) else (False, None)

        if kind == "tuple_index":
            idx_t = int(projection["index"])
            exp_len = int(projection.get("tuple_len", -1))
            if not isinstance(raw_ret, tuple):
                return False, None
            if exp_len > 0 and len(raw_ret) != exp_len:
                return False, None
            if idx_t < 0 or idx_t >= len(raw_ret):
                return False, None
            return cls._unwrap_scalar_return(raw_ret[idx_t])

        if kind == "attr_path":
            attrs_seq = projection.get("attrs") or []
            if not attrs_seq:
                return False, None
            cur_obj = raw_ret
            try:
                for a_step in attrs_seq:
                    cur_obj = cls._get_any_object_attr(cur_obj, str(a_step))
            except Exception:
                return False, None
            return cls._unwrap_scalar_return(cur_obj)

        if kind in ("generator_sum", "generator_tuple_sum", "generator_attr_sum"):
            if isinstance(raw_ret, (str, bytes, dict)):
                return False, None
            try:
                items_seq = list(_py_itertools.islice(raw_ret, 5001))
            except Exception:
                return False, None
            if not items_seq or len(items_seq) > 5000:
                return False, None
            acc_vals: List[float] = []
            if kind == "generator_sum":
                for it_v in items_seq:
                    ok_i, fv_i = cls._unwrap_scalar_return(it_v)
                    if not ok_i or fv_i is None:
                        return False, None
                    acc_vals.append(fv_i)
            elif kind == "generator_tuple_sum":
                t_idx = int(projection["index"])
                for it_v in items_seq:
                    if not isinstance(it_v, tuple) or t_idx >= len(it_v):
                        return False, None
                    ok_i, fv_i = cls._unwrap_scalar_return(it_v[t_idx])
                    if not ok_i or fv_i is None:
                        return False, None
                    acc_vals.append(fv_i)
            else:
                attr_g = str(projection["attr"])
                for it_v in items_seq:
                    try:
                        cell_v = cls._get_any_object_attr(it_v, attr_g)
                    except Exception:
                        return False, None
                    ok_i, fv_i = cls._unwrap_scalar_return(cell_v)
                    if not ok_i or fv_i is None:
                        return False, None
                    acc_vals.append(fv_i)
            tot_g = math.fsum(acc_vals)
            return (True, tot_g) if math.isfinite(tot_g) else (False, None)

        return False, None

    @classmethod
    def _extract_instance_scalar_paths(
        cls,
        obj: Any,
        max_depth: int = 2,
    ) -> List[Tuple[Tuple[str, ...], float, bool]]:
        """Extracts public scalar attribute paths `(path_tuple, float_val, is_bool)` from `_SafeASTInstance`/`_SafeNamedTupleInstance`."""
        found: List[Tuple[Tuple[str, ...], float, bool]] = []
        if isinstance(obj, _SafeNamedTupleInstance):
            for fname in obj._field_names:
                if fname.startswith("_"):
                    continue
                val = getattr(obj, fname)
                ok_s, fv_s = cls._unwrap_scalar_return(val)
                if ok_s and fv_s is not None:
                    found.append(((fname,), fv_s, isinstance(val, (bool, np.bool_))))
                elif max_depth > 1 and isinstance(val, (_SafeASTInstance, _SafeNamedTupleInstance)):
                    for sub_p, sub_fv, sub_b in cls._extract_instance_scalar_paths(val, max_depth=max_depth - 1):
                        found.append(((fname,) + sub_p, sub_fv, sub_b))
            return found

        if isinstance(obj, _SafeASTInstance):
            for fname, val in obj._attrs.items():
                if fname.startswith("_"):
                    continue
                ok_s, fv_s = cls._unwrap_scalar_return(val)
                if ok_s and fv_s is not None:
                    found.append(((fname,), fv_s, isinstance(val, (bool, np.bool_))))
                elif max_depth > 1 and isinstance(val, (_SafeASTInstance, _SafeNamedTupleInstance)):
                    for sub_p, sub_fv, sub_b in cls._extract_instance_scalar_paths(val, max_depth=max_depth - 1):
                        found.append(((fname,) + sub_p, sub_fv, sub_b))
            if not found:
                for m_cls in obj._cls_type.mro_classes():
                    for m_name, (_mfn, m_kind, _mc, _md) in m_cls._own_methods.items():
                        if m_kind == "property" and not m_name.startswith("_"):
                            try:
                                pv = cls._get_any_object_attr(obj, m_name)
                            except Exception:
                                continue
                            ok_p, fv_p = cls._unwrap_scalar_return(pv)
                            if ok_p and fv_p is not None:
                                found.append(((m_name,), fv_p, isinstance(pv, (bool, np.bool_))))
            return found

        return found

    @classmethod
    def _is_projectable_return_value(cls, ret: Any, active_params: Sequence[str]) -> bool:
        if isinstance(ret, dict):
            if not ret:
                return False
            return any(
                cls._unwrap_scalar_return(v)[0] and not isinstance(v, bool)
                for k, v in ret.items()
                if not (isinstance(k, str) and k.strip() in active_params)
            ) or any(cls._unwrap_scalar_return(v)[0] for v in ret.values())
        if isinstance(ret, (_SafeASTInstance, _SafeNamedTupleInstance)):
            return len(cls._extract_instance_scalar_paths(ret)) > 0
        if isinstance(ret, tuple):
            return len(ret) >= 1 and any(cls._unwrap_scalar_return(el)[0] for el in ret)
        if isinstance(ret, _BoundedGeneratorSeq):
            if not (1 <= len(ret.items) <= 5000):
                return False
            head = ret.items[0]
            if cls._unwrap_scalar_return(head)[0]:
                return True
            if isinstance(head, (_SafeASTInstance, _SafeNamedTupleInstance)):
                return len(cls._extract_instance_scalar_paths(head, max_depth=1)) > 0
            if isinstance(head, tuple):
                return any(cls._unwrap_scalar_return(el)[0] for el in head)
            return False
        ok_s, _ = cls._unwrap_scalar_return(ret)
        return ok_s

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
            explicit_spec=fn_spec,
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
            return self._is_projectable_return_value(ret, active_params)

        def _is_valid_interior_point(cand_env: Dict[str, float]) -> bool:
            if not _is_valid_point(cand_env):
                return False
            # Verify local neighborhood [0.78x, 1.22x] on undefined continuous parameters stays real & finite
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
        # Deterministic interior templates covering (0, 1) rates/probabilities, asymmetric ratios, integer counts, and ordered scales
        templates_list: List[Tuple[float, ...]] = [
            (0.4, 0.7, 0.25, 0.55, 0.85, 0.15, 0.65, 0.35),
            (0.82, 0.91, 0.18, 0.64, 0.35, 0.45, 0.72, 0.28),
            (4.0, 1.0, 0.6, 3.5, 1.8, 0.4, 2.7, 1.1),
            (2.4, 35.0, 12.0, 8.0, 45.0, 18.0, 0.75, 0.25),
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
            (18.0, 60.0, 24.0, 95.0, 14.0, 50.0, 6.0, 30.0),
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
        oop_meta: Optional[Dict[str, Any]] = None
        sidecar_sub = self.sidecar.submodels.get(submodel_name) if self.sidecar else None

        oop_lookup_name = (
            sidecar_sub.entrypoint_fn
            if (sidecar_sub is not None and "." in sidecar_sub.entrypoint_fn)
            else (submodel_name if "." in submodel_name else None)
        )
        if oop_lookup_name is not None:
            eff_fh = file_hint or (sidecar_sub.entrypoint_file if sidecar_sub else None)
            oop_pair = self._resolve_oop_submodel_spec(oop_lookup_name, file_hint=eff_fh)
            if oop_pair is not None:
                fn_spec, oop_meta = oop_pair

        if fn_spec is None and file_hint and (self.sidecar is None or submodel_name not in self._submodel_to_fn):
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

        partitions = self._build_zero_config_param_candidates(fn_spec, sidecar_sub, oop_meta=oop_meta)
        last_exc: Optional[BaseException] = None
        last_exc_rank: int = -1

        def _exc_diagnostic_rank(e: BaseException) -> int:
            if isinstance(e, (UnsupportedSimulationConstructError, NameError)):
                return 3
            msg_l = str(e).lower()
            if "returned unsupported type" in msg_l or "unsupported return" in msg_l:
                return 2
            if "nonetype" in msg_l and isinstance(e, TypeError):
                return 0
            return 1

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
                    oop_meta=oop_meta,
                )
            except ContractASTMismatchError:
                raise
            except Exception as exc:
                rk = _exc_diagnostic_rank(exc)
                if last_exc is None or rk > last_exc_rank:
                    last_exc = exc
                    last_exc_rank = rk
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
        oop_meta: Optional[Dict[str, Any]] = None,
    ) -> CausalGraph:
        has_explicit_controls = bool(sidecar_sub and len(sidecar_sub.controls) > 0)
        ast_bounds_map = self._collect_transitive_helper_bounds(fn_spec)
        active_param_set = set(active_params)
        mod_consts = fn_spec.module_constants if fn_spec.module_constants else self.extractor.module_constants
        poles_map, strict_lt_pairs, real_domain_hints, disc_table_params = self._collect_transitive_poles_and_orders(
            fn_spec, active_param_set, mod_consts, oop_meta=oop_meta
        )
        none_fallback_noms = dict(self._extract_none_fallback_nominals(fn_spec.ast_node, mod_consts))
        if oop_meta is not None:
            if isinstance(oop_meta.get("method_ast_node"), ast.FunctionDef):
                for fk, fv in self._extract_none_fallback_nominals(oop_meta["method_ast_node"], mod_consts).items():
                    none_fallback_noms.setdefault(fk, fv)
            if isinstance(oop_meta.get("init_ast_node"), ast.FunctionDef):
                ren_rev = {v: k for k, v in oop_meta.get("init_param_rename", {}).items()}
                for fk, fv in self._extract_none_fallback_nominals(oop_meta["init_ast_node"], mod_consts).items():
                    none_fallback_noms.setdefault(ren_rev.get(fk, fk), fv)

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
            if p_name in disc_table_params and dt == "continuous":
                dt = "discrete"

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

            base_ast_b = ast_bounds_map.get(p_name, (None, None))
            if p_name in disc_table_params and p_name in real_domain_hints:
                th_lb, th_ub = real_domain_hints[p_name]
                eff_lb = th_lb if base_ast_b[0] is None else (max(base_ast_b[0], th_lb) if th_lb is not None else base_ast_b[0])
                eff_ub = th_ub if base_ast_b[1] is None else (min(base_ast_b[1], th_ub) if th_ub is not None else base_ast_b[1])
                base_ast_b = (eff_lb, eff_ub)

            merged_b = self._merge_bounds(base_ast_b, s_bounds, dt)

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

            # Prevent Sobol discrete rounding (`round(0.5) == 0`) onto explicit `0` poles on non-negative discrete inputs
            if (
                dt == "discrete"
                and s_bounds is None
                and 0.0 in poles_map.get(p_name, set())
                and (merged_b.get("min") is None or merged_b["min"] >= 0.0)
                and (expl_def is None or expl_def >= 1.0)
                and (merged_b.get("max") is None or merged_b["max"] >= 1.0)
            ):
                merged_b["min"] = max(1.0, merged_b["min"] or 1.0)

            merged_bounds_map[p_name] = merged_b
            dtypes_map[p_name] = dt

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
                explicit_spec=fn_spec,
            )
            if chk_sim is not None:
                try:
                    chk_sim(*[nominal_env[p] for p in active_params])
                except (UnsupportedSimulationConstructError, NameError):
                    pass
                except (ValueError, AssertionError, TypeError, ZeroDivisionError, OverflowError, KeyError, IndexError):
                    raise

        symbolic_succeeded = False
        hybrid_succeeded = False
        target_return_projection: Optional[Dict[str, Any]] = None
        if not self._has_yield_value(fn_spec.ast_node):
            try:
                nodes_sym, edges_sym, target_return_projection = self._build_symbolic_ssa_nodes(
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
                target_return_projection = None

        if not symbolic_succeeded and not self._has_yield_value(fn_spec.ast_node):
            try:
                nodes_hyb, edges_hyb, bb_hyb, target_return_projection = self._build_hybrid_ssa_l2_nodes(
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
                nodes_list.extend(nodes_hyb)
                edges_list.extend(edges_hyb)
                blackbox_callables.update(bb_hyb)
                hybrid_succeeded = True
            except Exception:
                hybrid_succeeded = False
                target_return_projection = None

        if not symbolic_succeeded and not hybrid_succeeded:
            nodes_bb, edges_bb, bb_map, target_return_projection = self._build_safe_simulation_nodes(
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
        safe_sub_id = submodel_name.replace(".", "__")
        sys_id = (
            f"{self.REPO_ID}_{safe_sub_id}"
            if (
                self._focused_file_hint is not None
                or len(self._ordered_submodels) > 1
                or submodel_name not in self._ordered_submodels
            )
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
            "extraction_tier": (
                "L0_L1_SYMBOLIC"
                if symbolic_succeeded
                else ("L0_L1_L2_HYBRID" if hybrid_succeeded else "L2_SAFE_AST_SIMULATION")
            ),
        }
        if target_return_projection is not None:
            metadata["target_return_projection"] = target_return_projection
        if oop_meta is not None:
            metadata["oop_invocation"] = {
                "class_name": oop_meta["class_name"],
                "method_name": oop_meta["method_name"],
                "method_kind": oop_meta["method_kind"],
                "rel_file": fn_spec.rel_file,
                "init_params": [p for p in oop_meta["init_params"] if p in active_param_set],
                "init_all_params": list(oop_meta["init_params"]),
                "init_param_rename": dict(oop_meta["init_param_rename"]),
                "method_params": [p for p in oop_meta["method_params"] if p in active_param_set],
                "method_all_params": list(oop_meta["method_params"]),
                "init_posonly": list(oop_meta["init_posonly"]),
                "method_posonly": list(oop_meta["method_posonly"]),
                "fixed_defaults": {
                    k: v
                    for k, v in fixed_defaults.items()
                    if k != "cls" and (v is None or isinstance(v, (bool, int, float, str)))
                },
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
    ) -> Tuple[List[Any], List[Tuple[str, str]], Optional[Dict[str, Any]]]:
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
        compiler = _VanguardASTFunctionToSymPy(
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
        target_projection: Optional[Dict[str, Any]] = None
        proj_by_node_id: Dict[str, Dict[str, Any]] = {}

        if isinstance(ret_val, dict):
            dict_keys_added: List[str] = []
            for k_raw, v_raw in ret_val.items():
                if not isinstance(k_raw, str):
                    continue
                k_name = k_raw.strip()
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

        elif isinstance(ret_val, _SymbolicInstance):
            sym_fields: List[Tuple[Tuple[str, ...], sp.Expr, bool]] = []

            def _collect_sym_attrs(s_inst: _SymbolicInstance, prefix: Tuple[str, ...], depth: int) -> None:
                for f_k, f_v in s_inst.fields.items():
                    if f_k.startswith("_"):
                        continue
                    cur_p = prefix + (f_k,)
                    if isinstance(f_v, sp.Expr):
                        sym_fields.append((cur_p, f_v, len(f_v.free_symbols) > 0))
                    elif isinstance(f_v, (int, float)) and not isinstance(f_v, bool) and math.isfinite(float(f_v)):
                        sym_fields.append((cur_p, sp.Float(float(f_v)), False))
                    elif depth > 1 and isinstance(f_v, _SymbolicInstance):
                        _collect_sym_attrs(f_v, cur_p, depth - 1)

            _collect_sym_attrs(ret_val, (), 2)
            non_echo_fields = [it for it in sym_fields if "__".join(it[0]) not in active_params]
            eff_sym_fields = non_echo_fields if non_echo_fields else sym_fields
            if not eff_sym_fields:
                raise ValueError(f"Symbolic instance in '{fn_spec.name}' contained zero scalar/symbolic attributes.")

            added_inst_nodes: List[Tuple[str, bool]] = []
            for path_t, f_expr, has_vars in eff_sym_fields:
                raw_nid = "__".join(path_t)
                nid = f"out_{raw_nid}" if raw_nid in active_params else raw_nid
                if nid in computed_exprs and f_expr == sp.Symbol(nid, real=True):
                    proj_by_node_id[nid] = {"kind": "attr_path", "attrs": list(path_t)}
                    added_inst_nodes.append((nid, has_vars))
                    continue
                if nid in computed_exprs:
                    nid = f"{fn_spec.name}_{nid}"
                computed_exprs[nid] = (f_expr, ret_lineno)
                proj_by_node_id[nid] = {"kind": "attr_path", "attrs": list(path_t)}
                added_inst_nodes.append((nid, has_vars))

            varying_nids = [nid for nid, hv in added_inst_nodes if hv]
            default_target = varying_nids[0] if varying_nids else added_inst_nodes[0][0]

        elif isinstance(ret_val, tuple):
            t_len = len(ret_val)
            if t_len == 0:
                raise ValueError(f"Empty tuple return in '{fn_spec.name}'.")
            slot_names = self._extract_return_tuple_slot_names(clean_body, t_len)
            tuple_slots: List[Tuple[int, str, sp.Expr, bool]] = []
            for s_idx, elt_v in enumerate(ret_val):
                if isinstance(elt_v, sp.Expr):
                    s_expr = elt_v
                    has_v = len(s_expr.free_symbols) > 0
                elif isinstance(elt_v, (int, float)) and not isinstance(elt_v, bool) and math.isfinite(float(elt_v)):
                    s_expr = sp.Float(float(elt_v))
                    has_v = False
                else:
                    continue
                if s_idx in slot_names and slot_names[s_idx][0] not in active_params:
                    cand_nid, s_line = slot_names[s_idx]
                else:
                    cand_nid = f"{fn_spec.name}_out_{s_idx}"
                    s_line = ret_lineno
                if cand_nid in computed_exprs and s_expr != sp.Symbol(cand_nid, real=True):
                    cand_nid = f"{fn_spec.name}_out_{s_idx}"
                tuple_slots.append((s_idx, cand_nid, s_expr, has_v))
                if not (cand_nid in computed_exprs and s_expr == sp.Symbol(cand_nid, real=True)):
                    computed_exprs[cand_nid] = (s_expr, s_line)
                proj_by_node_id[cand_nid] = {"kind": "tuple_index", "index": s_idx, "tuple_len": t_len}

            if not tuple_slots:
                raise ValueError(f"Tuple return in '{fn_spec.name}' contained zero symbolic/numeric slots.")
            varying_t = [nid for _i, nid, _e, hv in tuple_slots if hv]
            default_target = varying_t[0] if varying_t else tuple_slots[0][1]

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

        if chosen_target in proj_by_node_id:
            target_projection = proj_by_node_id[chosen_target]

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

        # Compile-Time Symbolic-vs-L2 Numerical Cross-Check Gate (guarantees zero symbolic/runtime drift)
        qual_sym_key = f"{fn_spec.rel_file}:{fn_spec.name}"
        chk_l2_fn = self.extractor.build_safe_simulation_callable(
            qual_sym_key,
            active_param_order=active_params,
            fixed_defaults=fixed_defaults,
            param_data_types=dtypes_map,
            explicit_spec=fn_spec,
        )
        if chk_l2_fn is not None:
            try:
                raw_l2_nom = chk_l2_fn(*[nominal_env[p] for p in active_params])
                ok_l2, fv_l2 = self.project_return_value(raw_l2_nom, target_projection, chosen_target)
            except Exception as exc_chk:
                raise ValueError(f"Symbolic-vs-L2 cross-check failed at nominal point: {exc_chk}") from exc_chk
            if not ok_l2 or fv_l2 is None:
                raise ValueError("Symbolic-vs-L2 cross-check could not project nominal L2 output.")
            sym_nom_v = eval_state[chosen_target]
            denom_chk = max(abs(fv_l2), abs(sym_nom_v), 1e-12)
            if abs(sym_nom_v - fv_l2) / denom_chk > 1e-7:
                raise ValueError(
                    f"Symbolic-vs-L2 mismatch for '{chosen_target}': sym={sym_nom_v} vs l2={fv_l2}."
                )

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
        return nodes_out, edges_out, target_projection

    _RESERVED_SYM_MATH_NAMES: Set[str] = {
        "pi",
        "sqrt",
        "cbrt",
        "log",
        "log10",
        "log2",
        "log1p",
        "exp",
        "expm1",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "erf",
        "erfc",
        "gamma",
        "lgamma",
        "floor",
        "ceil",
        "Abs",
        "Min",
        "Max",
        "Piecewise",
        "sign",
    }

    @staticmethod
    def _extract_free_loaded_names(expr_node: ast.AST) -> Set[str]:
        """Collects `ast.Name(Load)` identifiers in `expr_node`, excluding inner lambda/comprehension targets."""
        loaded: Set[str] = set()

        def _walk(node: ast.AST, inner_bound: Set[str]) -> None:
            if isinstance(node, ast.Lambda):
                lam_b = set(inner_bound)
                for a in (
                    list(getattr(node.args, "posonlyargs", []))
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                ):
                    lam_b.add(a.arg)
                if node.args.vararg is not None:
                    lam_b.add(node.args.vararg.arg)
                if node.args.kwarg is not None:
                    lam_b.add(node.args.kwarg.arg)
                for d_n in node.args.defaults:
                    _walk(d_n, inner_bound)
                for kd_n in node.args.kw_defaults:
                    if kd_n is not None:
                        _walk(kd_n, inner_bound)
                _walk(node.body, lam_b)
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                comp_b = set(inner_bound)
                for gen in node.generators:
                    _walk(gen.iter, comp_b)
                    for sub_t in ast.walk(gen.target):
                        if isinstance(sub_t, ast.Name) and isinstance(sub_t.ctx, ast.Store):
                            comp_b.add(sub_t.id)
                    for if_c in gen.ifs:
                        _walk(if_c, comp_b)
                if isinstance(node, ast.DictComp):
                    _walk(node.key, comp_b)
                    _walk(node.value, comp_b)
                else:
                    _walk(node.elt, comp_b)
                return
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in inner_bound:
                    loaded.add(node.id)
                return
            for child in ast.iter_child_nodes(node):
                _walk(child, inner_bound)

        _walk(expr_node, set())
        return loaded

    def _build_hybrid_ssa_l2_nodes(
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
    ) -> Tuple[
        List[Any],
        List[Tuple[str, str]],
        Dict[str, Tuple[List[str], Callable[..., Any]]],
        Optional[Dict[str, Any]],
    ]:
        """Decomposes functions mixing symbolic SSA assignments (`L0/L1`) with intermediate `L2` helper calls,
        enforcing a multi-point compile-time zero-divergence gate (`rel_err <= 1e-7`) against monolithic `L2`.
        """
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
            explicit_spec=fn_spec,
        )
        if sim_fn is None:
            raise ValueError(f"Could not build monolithic L2 reference callable for '{fn_spec.name}'.")

        store_counts: Dict[str, int] = {}
        for stmt in clean_body:
            for sub_n in ast.walk(stmt):
                if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Store):
                    store_counts[sub_n.id] = store_counts.get(sub_n.id, 0) + 1
                elif isinstance(sub_n, ast.AugAssign) and isinstance(sub_n.target, ast.Name):
                    store_counts[sub_n.target.id] = store_counts.get(sub_n.target.id, 0) + 2

        branched_vars: Set[str] = set()
        for stmt in clean_body:
            if isinstance(stmt, (ast.If, ast.For, ast.While, ast.Try, ast.With)):
                for sub_n in ast.walk(stmt):
                    if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Store):
                        branched_vars.add(sub_n.id)

        disc_set = {p for p, dt in dtypes_map.items() if dt in ("discrete", "boolean")}
        compiler = _VanguardASTFunctionToSymPy(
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
        l2_nodes: Dict[str, Tuple[List[str], Callable[..., float], int]] = {}
        const_locals: Dict[str, Any] = {}
        cur_nom_state: Dict[str, float] = dict(nominal_env)
        remaining_stmts: List[ast.stmt] = []

        def _is_sound_closed_sym_expr(cand_e: sp.Expr, allowed_ids: Set[str]) -> bool:
            if cand_e.has(sp.I, sp.zoo, sp.nan, sp.oo, -sp.oo):
                return False
            if any(ns is not sp.pi and str(ns) not in allowed_ids for ns in cand_e.atoms(sp.NumberSymbol)):
                return False
            if cand_e.atoms(sp.core.function.AppliedUndef):
                return False
            return all(s.name in allowed_ids for s in cand_e.free_symbols)

        def _eval_sym_at_state(cand_e: sp.Expr, st_map: Dict[str, float]) -> Optional[float]:
            subs_d = {sp.Symbol(k, real=True): v for k, v in st_map.items()}
            for s in cand_e.free_symbols:
                if s.name in st_map:
                    subs_d[s] = st_map[s.name]
            val_ev = cand_e.evalf(subs=subs_d)
            if getattr(val_ev, "is_real", None) is False:
                return None
            try:
                fv = float(val_ev)
            except (TypeError, ValueError, OverflowError):
                return None
            return fv if math.isfinite(fv) else None

        def _build_scalar_l2_intermediate(
            var_id: str,
            rhs_ast: ast.AST,
            stmt_line: int,
            known_ordered_actors: List[str],
        ) -> Tuple[List[str], Callable[..., float], float]:
            if any(isinstance(sub, (ast.NamedExpr, ast.Yield, ast.YieldFrom)) for sub in ast.walk(rhs_ast)):
                raise ValueError(f"Stateful expression unsupported for hybrid L2 node '{var_id}'.")
            loaded_ids = self._extract_free_loaded_names(rhs_ast)
            deps = [a for a in known_ordered_actors if a in loaded_ids]
            syn_name = f"__cge_hybrid_{fn_spec.name}_{var_id}"
            syn_fn_node = ast.FunctionDef(
                name=syn_name,
                args=ast.arguments(
                    posonlyargs=[],
                    args=[ast.arg(arg=d, annotation=None) for d in deps],
                    vararg=None,
                    kwonlyargs=[],
                    kw_defaults=[],
                    kwarg=None,
                    defaults=[],
                ),
                body=[ast.Return(value=_py_copy.deepcopy(rhs_ast))],
                decorator_list=[],
                returns=None,
                lineno=stmt_line,
            )
            ast.fix_missing_locations(syn_fn_node)
            syn_fixed = {**fixed_defaults, **const_locals}
            syn_dtypes = {d: dtypes_map.get(d, "continuous") for d in deps}
            syn_spec = ExtractedFunctionSpec(
                name=syn_name,
                rel_file=fn_spec.rel_file,
                lineno=stmt_line,
                end_lineno=getattr(rhs_ast, "end_lineno", stmt_line),
                params=list(deps),
                defaults={},
                docstring="",
                ast_node=syn_fn_node,
                module_key=fn_spec.module_key,
                module_constants=dict(mod_consts),
                param_data_types=syn_dtypes,
                fn_aliases=dict(fn_spec.fn_aliases),
            )
            self._verify_static_l2_ast_soundness(
                syn_fn_node,
                mod_consts,
                syn_fixed,
                loc_helpers,
            )
            raw_fn = self.extractor.build_safe_simulation_callable(
                f"{fn_spec.rel_file}:{syn_name}",
                active_param_order=deps,
                fixed_defaults=syn_fixed,
                param_data_types=syn_dtypes,
                explicit_spec=syn_spec,
            )
            if raw_fn is None:
                raise ValueError(f"Could not synthesize safe L2 callable for intermediate node '{var_id}'.")

            def _scalar_node_fn(*xs: Any) -> float:
                raw_out = raw_fn(*xs)
                if isinstance(raw_out, (bool, np.bool_)):
                    raise TypeError(f"Hybrid intermediate L2 node '{var_id}' returned boolean instead of real scalar.")
                ok_s, fv_s = self._unwrap_scalar_return(raw_out)
                if not ok_s or fv_s is None or not math.isfinite(fv_s):
                    raise ValueError(f"Hybrid intermediate L2 node '{var_id}' returned non-scalar or non-finite value.")
                return float(fv_s)

            nom_v = _scalar_node_fn(*[cur_nom_state[d] for d in deps])
            return deps, _scalar_node_fn, nom_v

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
                and store_counts.get(var_name, 0) == 1
                and var_name not in branched_vars
            ):
                if var_name in self._RESERVED_SYM_MATH_NAMES:
                    raise ValueError(f"Intermediate variable '{var_name}' collides with reserved math symbol.")

                stmt_line = int(getattr(stmt, "lineno", fn_spec.lineno))
                known_ordered = list(active_params) + list(ssa_exprs.keys()) + list(l2_nodes.keys())
                known_set = set(known_ordered)

                # 1. Pure compile-time non-numeric static constant (e.g. `method_tag = "Colebrook"`)
                ok_lit, lit_val = self.extractor._eval_static_literal(
                    val_ast,
                    {**mod_consts, **fixed_defaults, **const_locals},
                )
                if ok_lit and not isinstance(lit_val, (int, float, sp.Basic)):
                    const_locals[var_name] = lit_val
                    compiler.env[var_name] = lit_val
                    continue

                # 2. Try symbolic L0/L1 evaluation first
                saved_disc_len = len(compiler.discontinuities)
                saved_assert_len = len(compiler.assert_constraints)
                sym_accepted = False
                try:
                    raw_sym = compiler.eval_expr(val_ast)
                    cand_sym: Optional[sp.Expr] = None
                    if isinstance(raw_sym, sp.Expr):
                        cand_sym = raw_sym
                    elif isinstance(raw_sym, int) and not isinstance(raw_sym, bool):
                        cand_sym = sp.Integer(raw_sym)
                    elif isinstance(raw_sym, float) and math.isfinite(raw_sym):
                        cand_sym = sp.Float(raw_sym)
                    if cand_sym is not None and _is_sound_closed_sym_expr(cand_sym, known_set):
                        f_ev = _eval_sym_at_state(cand_sym, cur_nom_state)
                        if f_ev is not None:
                            ssa_exprs[var_name] = (cand_sym, stmt_line)
                            cur_nom_state[var_name] = f_ev
                            compiler.env[var_name] = sp.Symbol(var_name, real=True)
                            sym_accepted = True
                except Exception:
                    sym_accepted = False

                if sym_accepted:
                    continue

                del compiler.discontinuities[saved_disc_len:]
                del compiler.assert_constraints[saved_assert_len:]

                # 3. Synthesize verified scalar L2 intermediate node
                deps_l2, fn_l2, nom_l2 = _build_scalar_l2_intermediate(
                    var_id=var_name,
                    rhs_ast=val_ast,
                    stmt_line=stmt_line,
                    known_ordered_actors=known_ordered,
                )
                l2_nodes[var_name] = (deps_l2, fn_l2, stmt_line)
                cur_nom_state[var_name] = nom_l2
                compiler.env[var_name] = sp.Symbol(var_name, real=True)
                continue

            remaining_stmts = clean_body[idx_s:]
            break

        if not l2_nodes:
            raise ValueError("No intermediate L2 nodes extracted; deferring to pure symbolic or monolithic L2.")

        for rem_s in remaining_stmts:
            if any(isinstance(sub_g, (ast.Raise, ast.Assert)) for sub_g in ast.walk(rem_s)):
                raise ValueError(
                    f"Post-intermediate raise/assert guard in '{fn_spec.name}' cannot be stripped in hybrid mode."
                )

        ret_val = compiler.compile_statements(remaining_stmts, dict(compiler.env)) if remaining_stmts else None
        ret_lineno = getattr(remaining_stmts[-1], "lineno", fn_spec.end_lineno) if remaining_stmts else fn_spec.end_lineno
        ret_key_lines = self._extract_return_dict_key_lines(clean_body)

        computed_sym_exprs: Dict[str, Tuple[sp.Expr, int]] = dict(ssa_exprs)
        proj_by_node_id: Dict[str, Dict[str, Any]] = {}
        output_node_ids: List[str] = []

        if isinstance(ret_val, dict):
            for k_raw, v_raw in ret_val.items():
                if not isinstance(k_raw, str):
                    continue
                k_name = k_raw.strip()
                if not k_name or k_name in active_params or k_name in self._RESERVED_SYM_MATH_NAMES:
                    continue
                if isinstance(v_raw, (int, float)) and not isinstance(v_raw, bool):
                    v_expr = sp.Float(float(v_raw))
                elif isinstance(v_raw, sp.Expr):
                    v_expr = v_raw
                else:
                    continue
                if (k_name in computed_sym_exprs or k_name in l2_nodes) and v_expr == sp.Symbol(k_name, real=True):
                    output_node_ids.append(k_name)
                    continue
                if k_name in l2_nodes:
                    raise ValueError(f"Output dict key '{k_name}' collides with intermediate L2 node.")
                computed_sym_exprs[k_name] = (v_expr, ret_key_lines.get(k_name, ret_lineno))
                output_node_ids.append(k_name)
            if not output_node_ids:
                raise ValueError(f"Returned dictionary in '{fn_spec.name}' contained zero numeric/symbolic metrics.")
            default_target = output_node_ids[-1]

        elif isinstance(ret_val, _SymbolicInstance):
            sym_fields: List[Tuple[Tuple[str, ...], sp.Expr, bool]] = []

            def _collect_hyb_attrs(s_inst: _SymbolicInstance, prefix: Tuple[str, ...], depth: int) -> None:
                for f_k, f_v in s_inst.fields.items():
                    if f_k.startswith("_"):
                        continue
                    cur_p = prefix + (f_k,)
                    if isinstance(f_v, sp.Expr):
                        sym_fields.append((cur_p, f_v, len(f_v.free_symbols) > 0))
                    elif isinstance(f_v, (int, float)) and not isinstance(f_v, bool) and math.isfinite(float(f_v)):
                        sym_fields.append((cur_p, sp.Float(float(f_v)), False))
                    elif depth > 1 and isinstance(f_v, _SymbolicInstance):
                        _collect_hyb_attrs(f_v, cur_p, depth - 1)

            _collect_hyb_attrs(ret_val, (), 2)
            non_echo_fields = [it for it in sym_fields if "__".join(it[0]) not in active_params]
            eff_sym_fields = non_echo_fields if non_echo_fields else sym_fields
            if not eff_sym_fields:
                raise ValueError(f"Symbolic instance in '{fn_spec.name}' contained zero scalar/symbolic attributes.")

            added_inst_nodes: List[Tuple[str, bool]] = []
            for path_t, f_expr, has_vars in eff_sym_fields:
                raw_nid = "__".join(path_t)
                nid = f"out_{raw_nid}" if raw_nid in active_params else raw_nid
                if (nid in computed_sym_exprs or nid in l2_nodes) and f_expr == sp.Symbol(nid, real=True):
                    proj_by_node_id[nid] = {"kind": "attr_path", "attrs": list(path_t)}
                    added_inst_nodes.append((nid, has_vars))
                    output_node_ids.append(nid)
                    continue
                if nid in computed_sym_exprs or nid in l2_nodes:
                    nid = f"{fn_spec.name}_{nid}"
                if nid in self._RESERVED_SYM_MATH_NAMES or nid in l2_nodes:
                    raise ValueError(f"Output attribute node '{nid}' collides with reserved/L2 identifier.")
                computed_sym_exprs[nid] = (f_expr, ret_lineno)
                proj_by_node_id[nid] = {"kind": "attr_path", "attrs": list(path_t)}
                added_inst_nodes.append((nid, has_vars))
                output_node_ids.append(nid)

            varying_nids = [nid for nid, hv in added_inst_nodes if hv]
            default_target = varying_nids[0] if varying_nids else added_inst_nodes[0][0]

        elif isinstance(ret_val, tuple):
            t_len = len(ret_val)
            if t_len == 0:
                raise ValueError(f"Empty tuple return in '{fn_spec.name}'.")
            slot_names = self._extract_return_tuple_slot_names(clean_body, t_len)
            tuple_slots: List[Tuple[int, str, sp.Expr, bool]] = []
            for s_idx, elt_v in enumerate(ret_val):
                if isinstance(elt_v, sp.Expr):
                    s_expr = elt_v
                    has_v = len(s_expr.free_symbols) > 0
                elif isinstance(elt_v, (int, float)) and not isinstance(elt_v, bool) and math.isfinite(float(elt_v)):
                    s_expr = sp.Float(float(elt_v))
                    has_v = False
                else:
                    continue
                if s_idx in slot_names and slot_names[s_idx][0] not in active_params:
                    cand_nid, s_line = slot_names[s_idx]
                else:
                    cand_nid = f"{fn_spec.name}_out_{s_idx}"
                    s_line = ret_lineno
                if (cand_nid in computed_sym_exprs or cand_nid in l2_nodes) and s_expr != sp.Symbol(cand_nid, real=True):
                    cand_nid = f"{fn_spec.name}_out_{s_idx}"
                if cand_nid in self._RESERVED_SYM_MATH_NAMES:
                    raise ValueError(f"Tuple slot '{cand_nid}' collides with reserved math identifier.")
                tuple_slots.append((s_idx, cand_nid, s_expr, has_v))
                if not ((cand_nid in computed_sym_exprs or cand_nid in l2_nodes) and s_expr == sp.Symbol(cand_nid, real=True)):
                    if cand_nid in l2_nodes:
                        raise ValueError(f"Tuple output '{cand_nid}' collides with intermediate L2 node.")
                    computed_sym_exprs[cand_nid] = (s_expr, s_line)
                proj_by_node_id[cand_nid] = {"kind": "tuple_index", "index": s_idx, "tuple_len": t_len}
                output_node_ids.append(cand_nid)

            if not tuple_slots:
                raise ValueError(f"Tuple return in '{fn_spec.name}' contained zero symbolic/numeric slots.")
            varying_t = [nid for _i, nid, _e, hv in tuple_slots if hv]
            default_target = varying_t[0] if varying_t else tuple_slots[0][1]

        elif isinstance(ret_val, (sp.Expr, int, float)) and not isinstance(ret_val, bool):
            r_expr = ret_val if isinstance(ret_val, sp.Expr) else sp.Float(float(ret_val))
            if isinstance(r_expr, sp.Symbol) and (r_expr.name in computed_sym_exprs or r_expr.name in l2_nodes):
                default_target = r_expr.name
                output_node_ids.append(default_target)
            else:
                out_name = (
                    sidecar_sub.target
                    if (
                        sidecar_sub
                        and sidecar_sub.target
                        and sidecar_sub.target not in computed_sym_exprs
                        and sidecar_sub.target not in l2_nodes
                        and sidecar_sub.target not in active_params
                    )
                    else fn_spec.name
                )
                if out_name in active_params or out_name in l2_nodes or out_name in self._RESERVED_SYM_MATH_NAMES:
                    out_name = f"{fn_spec.name}_out"
                computed_sym_exprs[out_name] = (r_expr, ret_lineno)
                default_target = out_name
                output_node_ids.append(default_target)
        else:
            raise ValueError(f"Unsupported hybrid return value in '{fn_spec.name}'.")

        if not computed_sym_exprs or not l2_nodes:
            raise ValueError("Hybrid decomposition requires >= 1 symbolic node and >= 1 intermediate L2 node.")

        all_computed_ids = set(computed_sym_exprs.keys()) | set(l2_nodes.keys())
        for raw_stmt in fn_spec.ast_node.body:
            if any(isinstance(sub_ra, (ast.Raise, ast.Assert)) for sub_ra in ast.walk(raw_stmt)):
                if self._extract_free_loaded_names(raw_stmt) & all_computed_ids:
                    raise ValueError(
                        f"Runtime raise/assert guard in '{fn_spec.name}' depends on intermediate computed actor(s); "
                        "falling back to monolithic L2."
                    )

        chosen_target = default_target
        if sidecar_sub and sidecar_sub.target and sidecar_sub.target in all_computed_ids:
            chosen_target = sidecar_sub.target
        elif target_hint and target_hint in all_computed_ids:
            chosen_target = target_hint

        target_projection = proj_by_node_id.get(chosen_target)

        # Hard Soundness Gate (b) across all symbolic nodes
        all_known_ids = set(active_params) | all_computed_ids
        for cid, (c_expr, _) in computed_sym_exprs.items():
            if not _is_sound_closed_sym_expr(c_expr, all_known_ids):
                raise ValueError(f"Hybrid soundness gate rejected symbolic node '{cid}'.")

        dep_dag = nx.DiGraph()
        for cid in computed_sym_exprs:
            dep_dag.add_node(cid)
        for lid in l2_nodes:
            dep_dag.add_node(lid)

        edges_out: List[Tuple[str, str]] = []
        for cid, (c_expr, _) in computed_sym_exprs.items():
            for sym in sorted(c_expr.free_symbols, key=lambda s: s.name):
                sname = sym.name
                if sname in all_known_ids and sname != cid:
                    edges_out.append((sname, cid))
                    if sname in all_computed_ids:
                        dep_dag.add_edge(sname, cid)

        for lid, (deps_l, _fn_l, _line_l) in l2_nodes.items():
            for dep_id in deps_l:
                if dep_id in all_known_ids and dep_id != lid:
                    edges_out.append((dep_id, lid))
                    if dep_id in all_computed_ids:
                        dep_dag.add_edge(dep_id, lid)

        if not nx.is_directed_acyclic_graph(dep_dag):
            raise ValueError(f"Hybrid dependency graph in '{fn_spec.name}' contains a cycle.")

        topo_computed = list(nx.topological_sort(dep_dag))

        # Round-trip compile symbolic expressions (`str -> sympify -> lambdify`) matching ActorDBOracle evaluation
        sym_lookup = {aid: sp.Symbol(aid, real=True) for aid in all_known_ids}
        parse_locals: Dict[str, Any] = {
            "pi": sp.pi,
            "sqrt": sp.sqrt,
            "cbrt": lambda x: sp.real_root(x, 3),
            "log": sp.log,
            "log10": lambda x: sp.log(x, 10),
            "log2": lambda x: sp.log(x, 2),
            "log1p": lambda x: sp.log(1 + x),
            "exp": sp.exp,
            "expm1": lambda x: sp.exp(x) - 1,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "asin": sp.asin,
            "acos": sp.acos,
            "atan": sp.atan,
            "atan2": sp.atan2,
            "sinh": sp.sinh,
            "cosh": sp.cosh,
            "tanh": sp.tanh,
            "asinh": sp.asinh,
            "acosh": sp.acosh,
            "atanh": sp.atanh,
            "erf": sp.erf,
            "erfc": sp.erfc,
            "gamma": sp.gamma,
            "lgamma": sp.loggamma,
            "floor": sp.floor,
            "ceil": sp.ceiling,
            "Abs": sp.Abs,
            "Min": sp.Min,
            "Max": sp.Max,
            "Piecewise": sp.Piecewise,
            "sign": sp.sign,
            **sym_lookup,
        }
        compiled_sym_evals: Dict[str, Tuple[List[str], Callable[..., Any], sp.Expr]] = {}
        for cid, (c_expr, _) in computed_sym_exprs.items():
            expr_s = str(c_expr)
            reparsed = sp.sympify(expr_s, locals=parse_locals)
            if not isinstance(reparsed, sp.Expr) or not _is_sound_closed_sym_expr(reparsed, all_known_ids):
                raise ValueError(f"Round-trip sympify failed soundness check for '{cid}'.")
            arg_ids = sorted(s.name for s in reparsed.free_symbols)
            fn_num = sp.lambdify([sym_lookup[a] for a in arg_ids], reparsed, modules=["math"])
            compiled_sym_evals[cid] = (arg_ids, fn_num, reparsed)

        def _eval_hybrid_dag(leaf_map: Dict[str, float]) -> Dict[str, float]:
            st = dict(leaf_map)
            for nid in topo_computed:
                if nid in compiled_sym_evals:
                    arg_ids, fn_num, reparsed = compiled_sym_evals[nid]
                    try:
                        raw_v = fn_num(*[st[a] for a in arg_ids])
                        fv = float(raw_v)
                    except Exception:
                        fv_alt = _eval_sym_at_state(reparsed, st)
                        if fv_alt is None:
                            raise ValueError(f"Symbolic evaluation failed on '{nid}'.") from None
                        fv = fv_alt
                else:
                    deps_l, fn_l, _ = l2_nodes[nid]
                    fv = float(fn_l(*[st[d] for d in deps_l]))
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite state at node '{nid}'.")
                st[nid] = fv
            return st

        def _assert_hybrid_matches_mono(leaf_map: Dict[str, float], raw_mono: Any) -> float:
            st_hyb = _eval_hybrid_dag(leaf_map)
            worst_err = 0.0
            check_targets = list(dict.fromkeys([chosen_target, *output_node_ids]))
            for out_id in check_targets:
                proj_out = proj_by_node_id.get(out_id)
                if proj_out is None and out_id == chosen_target:
                    proj_out = target_projection
                ok_m, fv_m = self.project_return_value(raw_mono, proj_out, out_id)
                if not ok_m or fv_m is None or not math.isfinite(fv_m):
                    raise ValueError(f"Monolithic L2 return could not project output '{out_id}'.")
                fv_h = st_hyb[out_id]
                denom = max(abs(fv_m), abs(fv_h), 1e-12)
                rel_e = abs(fv_h - fv_m) / denom
                if rel_e > 1e-7:
                    raise ValueError(
                        f"Hybrid-vs-Monolithic L2 divergence on '{out_id}': hyb={fv_h} vs mono={fv_m} (rel={rel_e:.3e})."
                    )
                if rel_e > worst_err:
                    worst_err = rel_e
            return worst_err

        # 1. Exact check at nominal point
        ordered_params = list(active_params)
        nom_raw_mono = sim_fn(*[nominal_env[p] for p in ordered_params])
        nom_state_hyb = _eval_hybrid_dag(nominal_env)
        max_rel_err_obs = _assert_hybrid_matches_mono(nominal_env, nom_raw_mono)

        # 2. Multi-point perturbation cross-check (0-divergence compile-time gate)
        probe_scales = (0.98, 1.02, 0.65, 0.85, 1.15, 1.45, 0.35, 2.15, 0.50, 1.75, -0.75, 2.85)
        valid_perturbed_count = 0
        for p_idx, scale in enumerate(probe_scales):
            p_map: Dict[str, float] = {}
            for j_idx, p_id in enumerate(ordered_params):
                base_v = nominal_env[p_id]
                dt_p = dtypes_map[p_id]
                b_p = merged_bounds_map[p_id]
                lb_p, ub_p = b_p.get("min"), b_p.get("max")
                if scale < 0.0:
                    cand_v = (base_v * scale) if (lb_p is None and abs(base_v) > 1e-9) else (base_v * 1.25 + 0.15)
                else:
                    eff_scale = scale if (j_idx + p_idx) % 2 == 0 else (2.0 - scale if scale < 1.8 else 0.75)
                    cand_v = base_v * eff_scale if abs(base_v) > 1e-9 else (0.05 * (p_idx + 1))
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
                p_map[p_id] = cand_v

            try:
                p_raw_mono = sim_fn(*[p_map[p] for p in ordered_params])
            except (UnsupportedSimulationConstructError, NameError, TypeError):
                raise
            except Exception:
                continue

            ok_p_chk, fv_p_chk = self.project_return_value(p_raw_mono, target_projection, chosen_target)
            if not ok_p_chk:
                raise TypeError(
                    f"Monolithic L2 return switched to non-scalar/unprojectable type on perturbed point in '{fn_spec.name}'."
                )
            if fv_p_chk is None or not math.isfinite(fv_p_chk):
                continue

            err_pt = _assert_hybrid_matches_mono(p_map, p_raw_mono)
            if err_pt > max_rel_err_obs:
                max_rel_err_obs = err_pt
            valid_perturbed_count += 1

        if ordered_params:
            min_perturbed = 1 if all(dtypes_map.get(p) == "boolean" for p in ordered_params) else 2
            if valid_perturbed_count < min_perturbed:
                raise ValueError(
                    f"Hybrid gate in '{fn_spec.name}' verified only {valid_perturbed_count} perturbed point(s) "
                    f"(required >= {min_perturbed}); falling back to monolithic L2."
                )

        pkg_rel = self._pkg_rel_file(fn_spec.rel_file)
        nodes_out: List[Any] = []
        bb_out: Dict[str, Tuple[List[str], Callable[..., Any]]] = {}
        samples_tested = 1 + valid_perturbed_count

        for nid in topo_computed:
            cat_n = "target" if nid == chosen_target else "state"
            if nid in computed_sym_exprs:
                c_expr, c_line = computed_sym_exprs[nid]
                nodes_out.append(
                    make_verified_node(
                        node_id=nid,
                        category=cat_n,
                        rel_file=pkg_rel,
                        entity=fn_spec.name,
                        lineno=c_line,
                        current_value=nom_state_hyb.get(nid, 0.0),
                        symbolic_expr=str(c_expr),
                    )
                )
            else:
                deps_l, fn_l, l_line = l2_nodes[nid]
                node_l2 = make_verified_node(
                    node_id=nid,
                    category=cat_n,
                    rel_file=pkg_rel,
                    entity=fn_spec.name,
                    lineno=l_line,
                    current_value=nom_state_hyb.get(nid, 0.0),
                    symbolic_expr=None,
                )
                node_l2.fidelity = {
                    "level": "L2_SAFE_AST_SIMULATION",
                    "verified": True,
                    "empirical_approximation": True,
                    "max_rel_error": max_rel_err_obs,
                    "samples_tested": samples_tested,
                }
                nodes_out.append(node_l2)
                bb_out[nid] = (list(deps_l), fn_l)

        return nodes_out, edges_out, bb_out, target_projection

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

        is_root_gen = _depth == 0 and self._has_yield_value(fn_node)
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

        extra_safe_builtins = {
            "vars",
            "getattr",
            "hasattr",
            "setattr",
            "super",
            "callable",
            "issubclass",
        }
        allowed_globals = (
            set(mod_consts.keys())
            | set(fixed_defaults.keys())
            | set(helper_specs.keys())
            | set(_SAFE_AST_BUILTINS.keys())
            | extra_safe_builtins
            | {
                "True",
                "False",
                "None",
                "math",
                "cmath",
                "np",
                "numpy",
                "copy",
                "warnings",
                "scipy",
                "functools",
                "operator",
                "dataclasses",
                "typing",
                "abc",
                "collections",
                "itertools",
                "tqdm",
                "_cge_self",
                "__cge_owner_cls__",
                "Warning",
                "RuntimeWarning",
                "UserWarning",
                "DeprecationWarning",
                "FutureWarning",
            }
        )

        def _verify_class_ctor(cls_obj: _StaticClassMeta) -> None:
            cls_helpers = self.extractor._per_module_helpers.get(cls_obj._module_key, helper_specs)
            init_m = cls_obj.lookup_method("__init__")
            if init_m is not None:
                _o, i_fn, _ik, i_c, i_d = init_m
                self._verify_static_l2_ast_soundness(
                    i_fn, i_c, i_d, cls_helpers, _visited=visited, _depth=_depth + 1
                )
            elif cls_obj._is_dataclass:
                post_m = cls_obj.lookup_method("__post_init__")
                if post_m is not None:
                    _po, p_fn, _pk, p_c, p_d = post_m
                    self._verify_static_l2_ast_soundness(
                        p_fn, p_c, p_d, cls_helpers, _visited=visited, _depth=_depth + 1
                    )

        def _check_expr(expr: Optional[ast.AST]) -> None:
            if expr is None:
                return
            if isinstance(expr, (ast.Yield, ast.YieldFrom)):
                if not is_root_gen:
                    raise UnsupportedSimulationConstructError("Generator unsupported in nested/helper AST simulation.")
                _check_expr(expr.value)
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
                if expr.id.startswith("__") and expr.id not in ("_cge_self", "__cge_owner_cls__"):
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
                            if isinstance(t_fn, _StaticClassMeta):
                                _verify_class_ctor(t_fn)
                            elif not (
                                isinstance(t_fn, _StaticEnumMeta)
                                or (callable(t_fn) and id(t_fn) in _VANGUARD_SAFE_CALLABLE_IDS)
                            ):
                                if fid not in helper_specs and fid not in _SAFE_AST_BUILTINS and fid not in extra_safe_builtins:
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
                        elif fid in extra_safe_builtins:
                            pass
                        elif fid not in _SAFE_AST_BUILTINS or not callable(_SAFE_AST_BUILTINS[fid]):
                            raise UnsupportedSimulationConstructError(
                                f"Disallowed call in safe AST simulation: {ast.dump(expr.func)}"
                            )
                    elif fid == "_cge_self":
                        pass
                    return
                _check_expr(expr.func)
                return
            for child in ast.iter_child_nodes(expr):
                _check_expr(child)

        def _check_stmts(stmts: Sequence[ast.stmt]) -> None:
            for st in stmts:
                if isinstance(st, (ast.Yield, ast.YieldFrom)):
                    if not is_root_gen:
                        raise UnsupportedSimulationConstructError("Generator unsupported in safe AST simulation.")
                    _check_expr(st.value)
                elif isinstance(st, ast.With):
                    if not all(_VanguardSafeASTInterpreter._is_safe_noop_with_item(it.context_expr) for it in st.items):
                        raise UnsupportedSimulationConstructError("Unsupported AST statement in safe simulation: With")
                    _check_stmts(st.body)
                elif isinstance(st, ast.If):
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
    ) -> Tuple[
        List[Any],
        List[Tuple[str, str]],
        Dict[str, Tuple[List[str], Callable[..., Any]]],
        Optional[Dict[str, Any]],
    ]:
        """Construye nodos respaldados por `_VanguardSafeASTInterpreter` (`SAMPLED_VERIFIED`) para funciones `L2`."""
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
            explicit_spec=fn_spec,
        )
        if sim_fn is None:
            raise ValueError(f"Could not construct safe AST simulation callable for '{fn_spec.name}'.")

        ordered_params = list(active_params)
        nom_args = [nominal_env[p] for p in ordered_params]
        nom_ret = sim_fn(*nom_args)

        if not self._is_projectable_return_value(nom_ret, ordered_params):
            raise ValueError(
                f"Safe AST simulation of '{fn_spec.name}' returned unsupported type '{type(nom_ret).__name__}'."
            )

        # Multi-point compile-time soundness probe across perturbed points to catch untaken-branch
        # capability errors (`UnsupportedSimulationConstructError`, `NameError`) or inconsistent return types!
        probe_scales = (0.65, 0.85, 1.15, 1.45, 0.35, 2.15)
        valid_probe_rets: List[Any] = []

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

            if isinstance(nom_ret, dict):
                if not isinstance(p_ret, dict):
                    raise ValueError(
                        f"Safe AST simulation of '{fn_spec.name}' returned inconsistent type '{type(p_ret).__name__}'."
                    )
            elif isinstance(nom_ret, (_SafeASTInstance, _SafeNamedTupleInstance)):
                if not isinstance(p_ret, (_SafeASTInstance, _SafeNamedTupleInstance)):
                    raise ValueError(
                        f"Safe AST simulation of '{fn_spec.name}' returned inconsistent type '{type(p_ret).__name__}'."
                    )
            elif isinstance(nom_ret, tuple):
                if not isinstance(p_ret, tuple) or len(p_ret) != len(nom_ret):
                    raise ValueError(
                        f"Safe AST simulation of '{fn_spec.name}' returned inconsistent tuple shape."
                    )
            elif isinstance(nom_ret, _BoundedGeneratorSeq):
                if not isinstance(p_ret, _BoundedGeneratorSeq) or not (1 <= len(p_ret.items) <= 5000):
                    raise ValueError(
                        f"Safe AST simulation of '{fn_spec.name}' returned inconsistent generator sequence."
                    )
            else:
                ok_pr, _ = self._unwrap_scalar_return(p_ret)
                if not ok_pr:
                    if isinstance(p_ret, (tuple, list, set, dict, _SafeASTInstance, _BoundedGeneratorSeq)):
                        raise ValueError(
                            f"Safe AST simulation of '{fn_spec.name}' returned inconsistent type '{type(p_ret).__name__}'."
                        )
                    continue
            valid_probe_rets.append(p_ret)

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
                        c_loc = _VanguardASTFunctionToSymPy(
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
        target_projection: Optional[Dict[str, Any]] = None
        all_sample_rets = [nom_ret] + valid_probe_rets

        def _make_proj_callable(proj_spec: Optional[Dict[str, Any]], tgt_name: str) -> Callable[..., float]:
            def _wrapped(*xs: Any) -> float:
                raw_v = sim_fn(*xs)
                ok_p, fv_p = self.project_return_value(raw_v, proj_spec, tgt_name)
                if not ok_p or fv_p is None:
                    raise ValueError(f"Non-finite or unprojectable return value for '{tgt_name}'.")
                return fv_p

            return _wrapped

        if isinstance(nom_ret, dict):
            str_metric_items: List[Tuple[str, str, float]] = []
            for k_raw, v_raw in nom_ret.items():
                if not isinstance(k_raw, str):
                    continue
                k_str = k_raw.strip()
                if not k_str or isinstance(v_raw, bool):
                    continue
                ok_v, fv_m = self._unwrap_scalar_return(v_raw)
                if ok_v and fv_m is not None:
                    if k_str not in ordered_params:
                        str_metric_items.append((k_str, k_str, fv_m))

            if str_metric_items:
                default_tgt = str_metric_items[-1][0]
                chosen_tgt = default_tgt
                metric_names = {m[0] for m in str_metric_items}
                if sidecar_sub and sidecar_sub.target and sidecar_sub.target in metric_names:
                    chosen_tgt = sidecar_sub.target
                elif target_hint and target_hint in metric_names:
                    chosen_tgt = target_hint

                for m_name, orig_k, m_nom in str_metric_items:
                    cat_m = "target" if m_name == chosen_tgt else "state"
                    nodes_out.append(
                        make_verified_node(
                            node_id=m_name,
                            category=cat_m,
                            rel_file=pkg_rel,
                            entity=fn_spec.name,
                            lineno=ret_key_lines.get(orig_k, fn_spec.end_lineno),
                            current_value=m_nom,
                            symbolic_expr=None,
                        )
                    )
                    for ap in connected_params:
                        edges_out.append((ap, m_name))
                    bb_map[m_name] = (list(ordered_params), _make_proj_callable(None, orig_k))
                target_projection = None
            else:
                # Numeric-keyed or colliding-keyed mapping (e.g. DP value table / state probability distribution)
                sum_proj = {"kind": "mapping_agg", "op": "sum"}
                max_proj = {"kind": "mapping_agg", "op": "max"}
                sum_vals = [
                    fv for r_s in all_sample_rets for ok_s, fv in [self.project_return_value(r_s, sum_proj)] if ok_s and fv is not None
                ]
                if len(sum_vals) != len(all_sample_rets):
                    raise ValueError(f"Safe AST simulation of '{fn_spec.name}' returned dict with non-scalar values.")
                use_proj = sum_proj if (max(sum_vals) - min(sum_vals) > 1e-9) else max_proj
                ok_ag, nom_ag = self.project_return_value(nom_ret, use_proj)
                if not ok_ag or nom_ag is None:
                    raise ValueError(f"Safe AST simulation of '{fn_spec.name}' returned empty/non-numeric mapping.")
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
                        current_value=nom_ag,
                        symbolic_expr=None,
                    )
                )
                for ap in connected_params:
                    edges_out.append((ap, out_id))
                bb_map[out_id] = (list(ordered_params), _make_proj_callable(use_proj, out_id))
                target_projection = use_proj

        elif isinstance(nom_ret, (_SafeASTInstance, _SafeNamedTupleInstance)):
            cand_paths = self._extract_instance_scalar_paths(nom_ret)
            stable_paths: List[Tuple[Tuple[str, ...], float, bool, bool]] = []
            for p_tup, nom_fv, is_b in cand_paths:
                p_spec = {"kind": "attr_path", "attrs": list(p_tup)}
                p_series: List[float] = [nom_fv]
                ok_all_p = True
                for pr_item in valid_probe_rets:
                    ok_pi, fv_pi = self.project_return_value(pr_item, p_spec)
                    if not ok_pi or fv_pi is None:
                        ok_all_p = False
                        break
                    p_series.append(fv_pi)
                if ok_all_p:
                    varies_p = (max(p_series) - min(p_series)) > 1e-11
                    stable_paths.append((p_tup, nom_fv, is_b, varies_p))

            if not stable_paths:
                raise ValueError(
                    f"Safe AST simulation of '{fn_spec.name}' returned instance with zero stable scalar attributes."
                )
            non_echo_p = [it for it in stable_paths if "__".join(it[0]) not in ordered_params]
            eff_paths = non_echo_p if non_echo_p else stable_paths
            non_bool_p = [it for it in eff_paths if not it[2]]
            rank_pool = non_bool_p if non_bool_p else eff_paths
            # Prefer depth-1 varying attributes first, then any varying attribute, then first non-bool attribute
            rank_pool_sorted = sorted(
                rank_pool,
                key=lambda it: (0 if (len(it[0]) == 1 and it[3]) else (1 if it[3] else (2 if len(it[0]) == 1 else 3))),
            )
            chosen_path_tup = rank_pool_sorted[0][0]

            proj_map_inst: Dict[str, Dict[str, Any]] = {}
            chosen_inst_nid = ""
            for p_tup, nom_fv, _is_b, _vp in eff_paths:
                raw_nid = "__".join(p_tup)
                nid = f"out_{raw_nid}" if raw_nid in ordered_params else raw_nid
                if any(n_ex.id == nid for n_ex in nodes_out):
                    nid = f"{fn_spec.name}_{nid}"
                p_spec_i = {"kind": "attr_path", "attrs": list(p_tup)}
                proj_map_inst[nid] = p_spec_i
                if p_tup == chosen_path_tup:
                    chosen_inst_nid = nid
                nodes_out.append(
                    make_verified_node(
                        node_id=nid,
                        category="state",
                        rel_file=pkg_rel,
                        entity=fn_spec.name,
                        lineno=fn_spec.end_lineno,
                        current_value=nom_fv,
                        symbolic_expr=None,
                    )
                )
                for ap in connected_params:
                    edges_out.append((ap, nid))
                bb_map[nid] = (list(ordered_params), _make_proj_callable(p_spec_i, nid))

            if sidecar_sub and sidecar_sub.target and sidecar_sub.target in proj_map_inst:
                chosen_inst_nid = sidecar_sub.target
            elif target_hint and target_hint in proj_map_inst:
                chosen_inst_nid = target_hint
            for n_obj in nodes_out:
                if n_obj.id == chosen_inst_nid:
                    n_obj.category = "target"
            target_projection = proj_map_inst[chosen_inst_nid]

        elif isinstance(nom_ret, tuple):
            t_len = len(nom_ret)
            slot_names = self._extract_return_tuple_slot_names(clean_body, t_len)
            stable_slots: List[Tuple[int, float, bool, bool]] = []
            for s_idx, el_nom in enumerate(nom_ret):
                ok_el, fv_el = self._unwrap_scalar_return(el_nom)
                if not ok_el or fv_el is None:
                    continue
                t_spec = {"kind": "tuple_index", "index": s_idx, "tuple_len": t_len}
                s_series = [fv_el]
                ok_all_s = True
                for pr_t in valid_probe_rets:
                    ok_pt, fv_pt = self.project_return_value(pr_t, t_spec)
                    if not ok_pt or fv_pt is None:
                        ok_all_s = False
                        break
                    s_series.append(fv_pt)
                if ok_all_s:
                    is_b_el = isinstance(el_nom, (bool, np.bool_))
                    varies_s = (max(s_series) - min(s_series)) > 1e-11
                    stable_slots.append((s_idx, fv_el, is_b_el, varies_s))

            if not stable_slots:
                raise ValueError(
                    f"Safe AST simulation of '{fn_spec.name}' returned tuple with zero consistent scalar slots."
                )
            non_bool_slots = [s for s in stable_slots if not s[2]]
            slot_pool = non_bool_slots if non_bool_slots else stable_slots
            varying_slots = [s for s in slot_pool if s[3]]
            chosen_slot_idx = varying_slots[0][0] if varying_slots else slot_pool[0][0]

            proj_map_tup: Dict[str, Dict[str, Any]] = {}
            chosen_tup_nid = ""
            for s_idx, fv_el, _ib, _vs in stable_slots:
                if s_idx in slot_names and slot_names[s_idx][0] not in ordered_params:
                    nid_t, line_t = slot_names[s_idx]
                elif len(stable_slots) == 1 and fn_spec.name not in ordered_params:
                    nid_t, line_t = fn_spec.name, fn_spec.end_lineno
                else:
                    nid_t, line_t = f"{fn_spec.name}_out_{s_idx}", fn_spec.end_lineno
                if any(n_ex.id == nid_t for n_ex in nodes_out):
                    nid_t = f"{fn_spec.name}_out_{s_idx}"
                t_spec_s = {"kind": "tuple_index", "index": s_idx, "tuple_len": t_len}
                proj_map_tup[nid_t] = t_spec_s
                if s_idx == chosen_slot_idx:
                    chosen_tup_nid = nid_t
                nodes_out.append(
                    make_verified_node(
                        node_id=nid_t,
                        category="state",
                        rel_file=pkg_rel,
                        entity=fn_spec.name,
                        lineno=line_t,
                        current_value=fv_el,
                        symbolic_expr=None,
                    )
                )
                for ap in connected_params:
                    edges_out.append((ap, nid_t))
                bb_map[nid_t] = (list(ordered_params), _make_proj_callable(t_spec_s, nid_t))

            if sidecar_sub and sidecar_sub.target and sidecar_sub.target in proj_map_tup:
                chosen_tup_nid = sidecar_sub.target
            elif target_hint and target_hint in proj_map_tup:
                chosen_tup_nid = target_hint
            for n_obj in nodes_out:
                if n_obj.id == chosen_tup_nid:
                    n_obj.category = "target"
            target_projection = proj_map_tup[chosen_tup_nid]

        elif isinstance(nom_ret, _BoundedGeneratorSeq):
            head_item = nom_ret.items[0]
            gen_proj: Optional[Dict[str, Any]] = None
            if self._unwrap_scalar_return(head_item)[0]:
                gen_proj = {"kind": "generator_sum"}
            elif isinstance(head_item, (_SafeASTInstance, _SafeNamedTupleInstance)):
                row_paths = self._extract_instance_scalar_paths(head_item, max_depth=1)
                best_row_cands: List[Tuple[str, bool, bool]] = []
                for rp_tup, _rfv, r_bool in row_paths:
                    attr_r = rp_tup[0]
                    cand_gp = {"kind": "generator_attr_sum", "attr": attr_r}
                    g_series: List[float] = []
                    ok_g_all = True
                    for gr in all_sample_rets:
                        ok_gi, fv_gi = self.project_return_value(gr, cand_gp)
                        if not ok_gi or fv_gi is None:
                            ok_g_all = False
                            break
                        g_series.append(fv_gi)
                    if ok_g_all and not r_bool:
                        is_float_cell = isinstance(self._get_any_object_attr(head_item, attr_r), float)
                        varies_g = (max(g_series) - min(g_series)) > 1e-11
                        if attr_r not in ordered_params:
                            best_row_cands.append((attr_r, is_float_cell, varies_g))
                if not best_row_cands and row_paths:
                    best_row_cands.append((row_paths[0][0][0], False, True))
                if best_row_cands:
                    best_row_cands.sort(key=lambda it: (0 if (it[1] and it[2]) else (1 if it[2] else 2)))
                    gen_proj = {"kind": "generator_attr_sum", "attr": best_row_cands[0][0]}
            elif isinstance(head_item, tuple):
                for idx_gt, cell_gt in enumerate(head_item):
                    if self._unwrap_scalar_return(cell_gt)[0] and not isinstance(cell_gt, bool):
                        gen_proj = {"kind": "generator_tuple_sum", "index": idx_gt}
                        break

            if gen_proj is None:
                raise ValueError(f"Unsupported generator element type in '{fn_spec.name}'.")
            ok_gn, fv_gn = self.project_return_value(nom_ret, gen_proj)
            if not ok_gn or fv_gn is None:
                raise ValueError(f"Non-finite generator projection in '{fn_spec.name}'.")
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
                    current_value=fv_gn,
                    symbolic_expr=None,
                )
            )
            for ap in connected_params:
                edges_out.append((ap, out_id))
            bb_map[out_id] = (list(ordered_params), _make_proj_callable(gen_proj, out_id))
            target_projection = gen_proj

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
            bb_map[out_id] = (list(ordered_params), _make_proj_callable(None, out_id))
            target_projection = None

        return nodes_out, edges_out, bb_map, target_projection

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
