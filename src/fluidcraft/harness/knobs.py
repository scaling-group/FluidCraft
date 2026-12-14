"""Machine-readable knobs of a bench case (``KNOBS`` beside ``CASES``) and their resolution.

A bench module declares, next to ``CASES``, the knobs a case may be run with::

    KNOBS = {"run": [
        Knob("case", "str", default="re100kc5", choices=("re100kc5", "re35kc1"), env="FLUIDCRAFT_OSCILLATING_CYLINDER_CASE",
             recorded=("re100kc5",), regime={"re100kc5": {"Re": 100, "KC": 5}, ...}),
        Knob("d", "ints", default=(16, 32), quick=(16,), role="resolution", recorded_range=(16, 128)),
    ]}

and its run function takes ``run(quick=False, spec=None)``. ``spec=None`` resolves every knob from its
environment variable (where it has one) or its default, so the case behaves as before the declaration; a
``spec`` dict (from ``case.toml`` through :mod:`fluidcraft.harness.spec`, or the fully resolved values that
``fluidcraft score|certify`` pass) wins over both. :func:`resolve` is the single place where values are
read, so the values a certificate records are the values the case ran with.

Roles: ``physics`` (a parameter of the problem), ``numerics`` (a setting of the method), ``resolution`` (the
grid knob of a ladder), ``run`` (a wall-clock budget or a number of frames: it changes how far a run gets, not
what is solved) and ``io`` (output folders). The parameter hash (:func:`parameters_sha256`) covers
``physics``, ``numerics`` and ``resolution``.

A knob whose regime numbers are built on the body's length (a Reynolds number on the diameter) says how they scale
with it (``scales_with_length``: ``{number: exponent}``, or a function of the resolved values giving that dict).
When a geometry program changes the body's reference length by the ratio ``r``, :func:`regime_at_length` gives the
effective numbers, ``x r^exponent``.

Environment variables named ``FLUIDCRAFT_*`` that neither a knob of the case nor :data:`PROCESS_ENV`
declares are reported by :func:`undeclared_env`; a certificate with one fails (a hidden knob).

This module is the standard library only, so the harness can read declarations without the solver.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Mapping
from typing import Any

KINDS = ("int", "float", "str", "bool", "ints", "floats", "strs")
ROLES = ("physics", "numerics", "resolution", "run", "io")
HASHED_ROLES = ("physics", "numerics", "resolution")
RESERVED = ("geometry",)          # keys of a spec that are not knobs (the geometry block of case.toml)

# Variables every case may see: output folders that change no result. CMake options (FLUIDCRAFT_WITH_*) are
# build settings and are allowed by prefix.
# FLUIDCRAFT_BACKEND chooses the solver backend (cuda, reference: fluidcraft._backend); FLUIDCRAFT_POISSON3D_FALLBACK forces
# (1) or forbids (0) the generic fine-level kernels of the 3D pressure solver, to verify them on a GPU that runs the
# fast ones. Neither changes what a case computes beyond rounding, and certificates record the kernels that ran.
# FLUIDCRAFT_FRAMES and FLUIDCRAFT_FRAME_* turn on and pace the live frames of a run (fluidcraft.frames): pictures
# of the state, read only. FLUIDCRAFT_STATE_* save the state, FLUIDCRAFT_INIT_* start from a saved one on another
# grid of the same case (fluidcraft.restart): the start of the run, not its physics.
PROCESS_ENV = ("FLUIDCRAFT_FIELDS_DIR", "FLUIDCRAFT_BACKEND", "FLUIDCRAFT_POISSON3D_FALLBACK", "FLUIDCRAFT_FRAMES",
               "FLUIDCRAFT_FRAME_EVERY", "FLUIDCRAFT_FRAME_SECONDS", "FLUIDCRAFT_FRAME_MAX",
               "FLUIDCRAFT_FRAME_DT", "FLUIDCRAFT_HISTORY_DT",
               "FLUIDCRAFT_STATE_OUT", "FLUIDCRAFT_STATE_EVERY", "FLUIDCRAFT_INIT_FROM", "FLUIDCRAFT_INIT_TIME",
               "FLUIDCRAFT_WS")  # FLUIDCRAFT_WS: a job script's workspace; no case reads it
PROCESS_PREFIXES = ("FLUIDCRAFT_WITH_",)

_MISSING = object()


@dataclasses.dataclass(frozen=True)
class Knob:
    """One knob of a case. ``default`` is the value of a full run, ``quick`` the value of a quick run when it
    differs. ``env`` names the environment variable that sets it (read in quick runs too unless
    ``env_in_quick`` is false). ``choices`` restricts the values; ``recorded`` lists the values the catalogue
    has results for (``recorded_range`` a closed interval for numbers), ``judged_min`` the coarsest judged
    value of a resolution knob. ``regime`` maps a value to dimensionless numbers (a dict keyed by value, or a
    function). ``scales_with_length`` gives, per regime number, the power of the body's length it scales with
    when a geometry program changes that length (``{"Re": 1}``), or a function of all resolved values giving
    that dict (the power can depend on another knob)."""

    name: str
    kind: str = "str"
    default: Any = None
    quick: Any = _MISSING
    env: str | None = None
    env_in_quick: bool = True
    choices: tuple | None = None
    recorded: tuple | None = None
    recorded_range: tuple | None = None
    judged_min: float | None = None
    role: str = "physics"
    regime: Mapping | Callable | None = None
    scales_with_length: Mapping | Callable | None = None
    optional: bool = False          # None is a valid value (meaning "the case's own choice")
    measure: Callable | None = None  # resolution knobs whose value is not a number: value -> number(s)
    env_only: bool = False           # read deep inside the case from its variable: a spec may not set it
    doc: str = ""
    limits: tuple | None = None      # (low, high): the values the case accepts (every item of a list), closed

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"knob {self.name}: kind {self.kind!r} not in {KINDS}")
        if self.role not in ROLES:
            raise ValueError(f"knob {self.name}: role {self.role!r} not in {ROLES}")
        if self.name in RESERVED:
            raise ValueError(f"knob name {self.name!r} is reserved")
        if self.env_only and self.env is None:
            raise ValueError(f"knob {self.name}: env_only needs env")
        if self.env is not None and not self.env.startswith("FLUIDCRAFT_"):
            raise ValueError(f"knob {self.name}: env {self.env!r} must start with FLUIDCRAFT_")

    def default_for(self, quick: bool):
        return self.quick if (quick and self.quick is not _MISSING) else self.default

    def resolution_of(self, value):
        """The grid measure of a value of a resolution knob (the value itself unless ``measure`` is given)."""
        if self.measure is None or value is None:
            return value
        try:
            return self.measure(value)
        except (TypeError, ValueError, IndexError):
            return None

    def describe(self) -> dict:
        """The declaration as JSON (for ``fluidcraft info``, the catalogue and the docs)."""
        out = {"name": self.name, "kind": self.kind, "role": self.role, "default": _plain(self.default)}
        if self.quick is not _MISSING:
            out["quick"] = _plain(self.quick)
        for key in ("env", "choices", "recorded", "recorded_range", "judged_min", "limits", "doc"):
            v = getattr(self, key)
            if v not in (None, ""):
                out[key] = _plain(v)
        if self.env is not None and not self.env_in_quick:
            out["env_in_quick"] = False
        if self.env_only:
            out["env_only"] = True
        if self.optional:
            out["optional"] = True
        if isinstance(self.regime, Mapping):
            out["regime"] = _plain(dict(self.regime))
        elif self.regime is not None:
            out["regime"] = "derived from the value"
        if isinstance(self.scales_with_length, Mapping):
            out["scales_with_length"] = _plain(dict(self.scales_with_length))
        elif self.scales_with_length is not None:
            out["scales_with_length"] = "derived from the values"
        return out


def _plain(v):
    """Tuples to lists, recursively (the JSON form of a value)."""
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    return v


def _split(text: str) -> list[str]:
    return [t for t in re.split(r"[\s,+]+", text.strip()) if t]


def _scalar(kind: str, raw, from_env: bool):
    if kind == "int":
        if from_env and isinstance(raw, str):
            return int(raw.strip())
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"expected an integer, got {raw!r}")
        return raw
    if kind == "float":
        if from_env and isinstance(raw, str):
            v = float(raw.strip())
        elif isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"expected a number, got {raw!r}")
        else:
            v = float(raw)
        if not math.isfinite(v):
            raise ValueError(f"expected a finite number, got {raw!r}")
        return v
    if kind == "bool":
        if isinstance(raw, bool):
            return raw
        if from_env and isinstance(raw, str) and raw.strip().lower() in ("1", "0", "true", "false", "yes", "no"):
            return raw.strip().lower() in ("1", "true", "yes")
        raise ValueError(f"expected true or false, got {raw!r}")
    if not isinstance(raw, str):
        raise ValueError(f"expected a string, got {raw!r}")
    return raw


def coerce(knob: Knob, raw, from_env: bool = False):
    """The canonical value of ``raw`` for ``knob`` (an environment string or a TOML / JSON value); lists come
    back as tuples. Raises ``ValueError`` with the reason."""
    if raw is None:
        if knob.optional:
            return None
        raise ValueError(f"knob {knob.name}: a value is required")
    kind = knob.kind
    try:
        if kind in ("ints", "floats", "strs"):
            base = kind[:-1]
            if isinstance(raw, str):
                # environment strings split at spaces, "+" and ","; a TOML string at spaces (list items in TOML
                # are written as a list)
                items = _split(raw) if (base != "str" or from_env) else raw.split()
                value = tuple(_scalar(base, t, True if base != "str" else from_env) for t in items)
            elif isinstance(raw, (list, tuple)):
                value = tuple(_scalar(base, t, False) for t in raw)
            else:
                value = (_scalar(base, raw, False),)
            if not value:
                raise ValueError("an empty list")
        else:
            value = _scalar(kind, raw, from_env)
    except ValueError as ex:
        raise ValueError(f"knob {knob.name}: {ex}") from None
    if knob.choices is not None:
        bad = [v for v in (value if isinstance(value, tuple) else (value,)) if v not in knob.choices]
        if bad:
            raise ValueError(f"knob {knob.name}: {bad[0]!r} is not one of {list(knob.choices)}")
    if knob.limits is not None:
        lo, hi = knob.limits
        bad = [v for v in (value if isinstance(value, tuple) else (value,))
               if isinstance(v, (int, float)) and not lo <= v <= hi]
        if bad:
            raise ValueError(f"knob {knob.name}: {bad[0]!r} is outside {lo:g} to {hi:g}")
    return value


@dataclasses.dataclass
class ResolvedKnobs:
    """The values of every knob of a case, where each came from, and what was wrong."""

    values: dict
    sources: dict
    problems: list
    env_used: dict
    env_ignored: dict
    extra: dict          # reserved keys of the spec (the geometry block), passed through
    anchor: dict = dataclasses.field(default_factory=dict)   # settings taken from the catalogue anchor, not knobs

    def as_spec(self) -> dict:
        """The dict a run function receives: every knob's value plus the reserved keys."""
        return {**self.values, **self.extra}


def resolve(knobs, spec: Mapping | None = None, quick: bool = False, environ: Mapping | None = None,
            check_conflicts: bool = True) -> ResolvedKnobs:
    """Resolve every knob: the spec's value, else the environment's (unless ``env_in_quick`` is false in a
    quick run), else the default for the mode. Unknown spec keys, values that do not parse, and a knob set
    both by the spec and, to another value, by its environment variable are problems (``check_conflicts``)."""
    environ = os.environ if environ is None else environ
    spec = dict(spec or {})
    values, sources, problems, env_used, env_ignored = {}, {}, [], {}, {}
    extra = {k: spec.pop(k) for k in RESERVED if k in spec}
    names = [k.name for k in knobs]
    if len(set(names)) != len(names):
        problems.append("knob declared twice: " + ", ".join(sorted({n for n in names if names.count(n) > 1})))
    for key in sorted(set(spec) - set(names)):
        problems.append(f"unknown knob {key!r}; declared: {', '.join(names) or 'none'}")
    for k in knobs:
        env_raw = environ.get(k.env) if k.env else None
        env_value = _MISSING
        if env_raw is not None:
            if quick and not k.env_in_quick:
                env_ignored[k.env] = f"read only in full runs; the quick run uses {_plain(k.default_for(True))!r}"
            else:
                try:
                    env_value = coerce(k, env_raw, from_env=True)
                    env_used[k.env] = env_raw
                except ValueError as ex:
                    problems.append(f"{k.env}={env_raw!r}: {ex}")
        if k.name in spec and k.env_only:
            here = env_value if env_value is not _MISSING else k.default_for(quick)
            if spec[k.name] != _plain(here) and spec[k.name] != here:      # the resolved value handed back is fine
                problems.append(f"knob {k.name} is read from {k.env} only; set it there, not in the spec")
            spec.pop(k.name)
        if k.name in spec:
            try:
                values[k.name] = coerce(k, spec[k.name])
                sources[k.name] = "spec"
            except ValueError as ex:
                problems.append(str(ex))
                values[k.name] = k.default_for(quick)
                sources[k.name] = "default (spec value rejected)"
                continue
            if check_conflicts and env_value is not _MISSING and env_value != values[k.name]:
                problems.append(f"knob {k.name} is {_plain(values[k.name])!r} in the spec and "
                                f"{_plain(env_value)!r} in {k.env}; set it in one place")
        elif env_value is not _MISSING:
            values[k.name] = env_value
            sources[k.name] = f"env {k.env}"
        else:
            values[k.name] = k.default_for(quick)
            sources[k.name] = "quick default" if (quick and k.quick is not _MISSING) else "default"
    return ResolvedKnobs(values, sources, problems, env_used, env_ignored, extra)


def values(knobs, spec: Mapping | None = None, quick: bool = False, environ: Mapping | None = None) -> dict:
    """What a run function uses: the resolved values (spec over environment over default). Raises
    ``ValueError`` on an unknown knob or a value that does not parse."""
    r = resolve(knobs, spec, quick, environ, check_conflicts=False)
    if r.problems:
        raise ValueError("; ".join(r.problems))
    return r.values


def declared_env(knobs) -> tuple:
    return tuple(sorted({k.env for k in knobs if k.env}))


def undeclared_env(knobs, environ: Mapping | None = None) -> list[str]:
    """``FLUIDCRAFT_*`` variables of the environment that the case does not declare."""
    environ = os.environ if environ is None else environ
    known = set(declared_env(knobs or ())) | set(PROCESS_ENV)
    return sorted(n for n in environ if n.startswith("FLUIDCRAFT_") and n not in known
                  and not n.startswith(PROCESS_PREFIXES))


def canonical(obj) -> str:
    """The canonical JSON text of ``obj`` (sorted keys, no spaces): the input of every hash here."""
    return json.dumps(_plain(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def parameters(knobs, vals: Mapping) -> dict:
    """The values that define a variant (roles physics, numerics, resolution) as JSON."""
    roles = {k.name: k.role for k in knobs}
    return {n: _plain(v) for n, v in vals.items() if roles.get(n) in HASHED_ROLES}


def parameters_sha256(case: str, knobs, vals: Mapping, extra: Mapping | None = None) -> str:
    """SHA-256 of the case id, its defining knob values and the reserved blocks (geometry): two certificates
    with the same hash ran the same variant."""
    body = {"case": case, "knobs": parameters(knobs, vals)}
    if extra:
        body["extra"] = _plain(dict(extra))
    return hashlib.sha256(canonical(body).encode()).hexdigest()


def regime_of(knobs, vals: Mapping) -> dict:
    """Dimensionless numbers of the resolved values (from the knobs that map to the regime)."""
    out = {}
    for k in knobs:
        if k.regime is None or k.name not in vals:
            continue
        v = vals[k.name]
        try:
            got = k.regime(v) if callable(k.regime) else k.regime.get(v)
        except Exception:  # noqa: BLE001 - a value the mapping cannot read gives no regime number
            got = None
        for name, number in (got or {}).items():
            out.setdefault(name, []).append(number)
    return {n: (vs[0] if len(vs) == 1 else vs) for n, vs in out.items()}


def length_exponents(knob: Knob, vals: Mapping) -> dict:
    """``{number: exponent}`` of the regime numbers of ``knob`` that scale with the body's length (non-zero only)."""
    s = knob.scales_with_length
    if s is None:
        return {}
    try:
        got = s(vals) if callable(s) else s
    except Exception:  # noqa: BLE001 - a declaration that cannot read the values scales nothing
        got = None
    return {str(n): float(e) for n, e in (got or {}).items() if e}


def _scale(number, factor: float):
    if isinstance(number, (list, tuple)):
        return [_scale(x, factor) for x in number]
    if isinstance(number, bool) or not isinstance(number, (int, float)):
        return number
    return float(f"{number * factor:.12g}")


def regime_at_length(knobs, vals: Mapping, length_ratio: float | None = None) -> tuple[dict, dict, dict]:
    """``(regime, regime_by_knob, scaled)``: the dimensionless numbers of the resolved values with the numbers
    that scale with the body's length (``scales_with_length``) taken at ``length_ratio``, the body's reference
    length over the case's own. ``scaled`` is ``{knob: {number: {"value", "effective", "exponent",
    "length_ratio"}}}`` for every number that changed. Without a ratio (or a ratio of 1) the first two equal
    :func:`regime_of` of all knobs and of each knob."""
    by_knob, scaled, out = {}, {}, {}
    for k in knobs:
        if k.regime is None:
            continue
        own = regime_of([k], vals)
        if length_ratio is not None and length_ratio != 1.0 and own:
            for name, e in length_exponents(k, vals).items():
                if name not in own:
                    continue
                effective = _scale(own[name], length_ratio ** e)
                scaled.setdefault(k.name, {})[name] = {"value": own[name], "effective": effective, "exponent": e,
                                                       "length_ratio": length_ratio}
                own[name] = effective
        if own:
            by_knob[k.name] = own
        for name, number in own.items():
            out.setdefault(name, []).append(number)
    return {n: (vs[0] if len(vs) == 1 else vs) for n, vs in out.items()}, by_knob, scaled


def describe(knobs) -> list[dict]:
    return [k.describe() for k in knobs]


def declaration(module, case: str):
    """The knobs of ``case`` in ``module`` (``None`` when the module declares none for it)."""
    table = getattr(module, "KNOBS", None)
    if not isinstance(table, Mapping):
        return None
    return table.get(case)
