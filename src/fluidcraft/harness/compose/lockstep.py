"""The general lockstep executor of L2: a device composition and its reference-layer twin, step by step.

Generalised from the lockstep of the coupled temperature (``tests.checks.cube_natural_convection_lockstep.lockstep_coupled`` and ``lockstep_frozen``), of the fixed
body (``tests.checks.bounded_step3d``) and of the moving rigid bodies (``tests.checks.rigid3d_lockstep``). The conventions are the
skills': float64, CG tolerance 1e-10, the same start state on both sides, per step the largest difference of
every field over the reference's largest value, the CG iterations equal, and the device run repeated bit for bit.

A composition's setup (named by the manifest, ``setup = "package.module:function"``; ``function(composition)``)
returns an object with

* ``initial(rng) -> dict`` of named arrays (or tuples of arrays): the start state, perturbed with the judge's
  random generator ``rng`` (:func:`noise` gives smooth random fields); the same state goes to both twins;
* ``device(state)`` and ``reference(state)``: twins with ``advance()`` (one step), ``fields() -> {name: Field}``
  and ``iterations() -> list`` (the CG iterations of the last step, the same order on both sides); the device
  twin also has ``recipe() -> list`` (the lines of the CUDA recipe);
* ``context() -> dict`` for the conservation checks (:mod:`fluidcraft.harness.compose.invariants`): ``grid``, ``dt``
  and, where they apply, ``fbc``, ``tbc``, ``th``, ``limits``;
* optionally ``controls(rng, steps) -> list`` (or ``controls = None``) of ``steps`` control inputs (:mod:`fluidcraft.ref.control`), drawn
  with the judge's random generator: then every twin steps with ``advance(control)``, step ``k`` with entry ``k``
  on both sides, so a composition that takes inputs from outside is held to the same lockstep under inputs that
  change from step to step. Without it the twins step with ``advance()``.

The executor computes every comparison and every invariant itself from the fields; the twins only step.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import numpy as np

KINDS = ("velocity", "potential", "temperature", "body", "mask")


@dataclass
class Field:
    """A field of a twin: ``kind`` one of :data:`KINDS`; ``data`` an array or a tuple of arrays (velocity);
    ``mask`` the cells compared (temperature: the interior cells; potential: the live cells whose largest face
    weight is at least 1e-6, the means removed over them). Kind ``mask`` holds a cell mask that is not compared
    (``live``: the cells with a pressure unknown, read by the divergence check)."""

    kind: str
    data: object
    mask: object = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"field kind {self.kind!r}; kinds: {KINDS}")


def noise(rng, shape, amplitude: float = 1.0) -> np.ndarray:
    """A smooth random field of the given shape (the judge's held-out generator when it is there)."""
    try:
        from ..heldout import smooth_field

        return np.asarray(smooth_field(rng, tuple(shape), modes=4, amplitude=amplitude), dtype=np.float64)
    except ImportError:
        pass
    out = np.zeros(tuple(shape))
    axes = [np.arange(n) / n for n in shape]
    grids = np.meshgrid(*axes, indexing="ij")
    for _ in range(6):
        k = rng.integers(1, 4, size=len(shape))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=len(shape))
        term = np.ones(tuple(shape))
        for g, kk, p in zip(grids, k, ph):
            term = term * np.cos(2.0 * np.pi * kk * g + p)
        out += rng.standard_normal() * term
    out /= max(float(np.max(np.abs(out))), 1e-300)
    return amplitude * out


def _arrays(data):
    return tuple(data) if isinstance(data, (tuple, list)) else (data,)


def rel(kind: str, a, b, mask=None) -> float:
    """The relative difference of one field: the largest absolute difference over the reference's largest
    value (all components together); on ``mask`` when given; potentials with both means removed over the mask;
    a reference that is zero everywhere gives the absolute difference."""
    xa = [np.asarray(x, dtype=np.float64) for x in _arrays(a)]
    xb = [np.asarray(x, dtype=np.float64) for x in _arrays(b)]
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        xa = [x[m] for x in xa]
        xb = [x[m] for x in xb]
    if kind == "potential":
        xa = [x - x.mean() if x.size else x for x in xa]
        xb = [x - x.mean() if x.size else x for x in xb]
    diff = max((float(np.max(np.abs(x - y))) if x.size else 0.0) for x, y in zip(xa, xb))
    scale = max((float(np.max(np.abs(y))) if y.size else 0.0) for y in xb)
    return diff / scale if scale > 0.0 else diff


def fields_hash(fields: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(fields):
        f = fields[name]
        if f.kind == "mask":
            continue
        h.update(name.encode())
        for x in _arrays(f.data):
            h.update(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes())
    return h.hexdigest()


def state_hash(state: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode())
        for x in _arrays(state[name]):
            h.update(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes())
    return h.hexdigest()


CONTROL_SEED = 7919   # offset of the controls' generator from the start state's seed


def _controls(setup, steps: int, seed: int):
    """The composition's control inputs of ``steps`` steps (``None`` per step when it takes none)."""
    draw = getattr(setup, "controls", None)
    if draw is None:
        return [None] * int(steps)
    out = list(draw(np.random.default_rng(int(seed) + CONTROL_SEED), int(steps)))
    if len(out) != int(steps):
        raise ValueError(f"controls() gave {len(out)} inputs for {steps} steps")
    return out


def _advance(twin, control) -> None:
    if control is None:
        twin.advance()
    else:
        twin.advance(control)


def controls_hash(controls) -> str | None:
    """A digest of the control inputs (``None`` when the composition takes none)."""
    if all(c is None for c in controls):
        return None
    m = hashlib.sha256()
    for k, c in enumerate(controls):
        m.update(f"|step {k}|".encode())
        if c is None:
            m.update(b"none")
            continue
        for key in sorted(k_ for k_ in c if c[k_] is not None):     # a None value is no control (control.take)
            v = np.ascontiguousarray(np.asarray(c[key], dtype=np.float64))
            m.update(f"|{key}:{v.shape}|".encode())
            m.update(v.tobytes())
    return m.hexdigest()[:16]


def _copy(fields: dict) -> dict:
    out = {}
    for k, f in fields.items():
        data = tuple(np.array(x, dtype=np.float64 if f.kind != "mask" else bool) for x in _arrays(f.data))
        out[k] = Field(f.kind, data if isinstance(f.data, (tuple, list)) else data[0],
                       None if f.mask is None else np.array(f.mask, dtype=bool))
    return out


def nudge(state: dict, direction: float = np.inf) -> dict:
    """``state`` with every nonzero float moved by one unit in the last place towards ``direction``: the input of
    the reference's own round-off twin (zeros stay zero, so a field the setup starts at rest stays at rest)."""
    def one(x):
        a = np.asarray(x, dtype=np.float64)
        return np.where(a != 0.0, np.nextafter(a, direction), a)

    return {k: (tuple(one(x) for x in v) if isinstance(v, (tuple, list)) else one(v)) for k, v in state.items()}


def _compare(cur: dict, ref: dict) -> dict:
    return {name: rel(f.kind, cur[name].data, f.data, f.mask) for name, f in ref.items()
            if f.kind != "mask" and name in cur}


def single_steps(setup, seeds, round_off: float | None = None, control=None) -> list:
    """One step of each twin from the same start state, for every seed in ``seeds``: per seed the relative
    difference of every field and both twins' CG iterations. Both twins get the same start bits; inside the step
    each computes its own stage states. Where a field differs by more than ``round_off``, the row also has
    ``self``: the reference's own one-step difference from itself started one unit in the last place away (up and
    down, :func:`self_sensitivity`)."""
    rows = []
    for seed in seeds:
        state = setup.initial(np.random.default_rng(int(seed)))
        ref = setup.reference(state)
        _advance(ref, control)
        rf, rits = _copy(ref.fields()), [int(i) for i in ref.iterations()]
        del ref
        dev = setup.device(state)
        _advance(dev, control)
        cur, dits = _copy(dev.fields()), [int(i) for i in dev.iterations()]
        del dev
        row = {"seed": int(seed), "rel": _compare(cur, rf), "iters": dits, "ref_iters": rits}
        if round_off is not None and not max(row["rel"].values(), default=0.0) <= round_off:
            row["self"] = self_sensitivity(setup, state, [rf], controls=[control])
        rows.append(row)
    return rows


def self_sensitivity(setup, state: dict, ref_fields: list, directions=(np.inf, -np.inf), controls=None) -> list:
    """The reference against itself started one unit in the last place away (:func:`nudge`, each direction):
    per direction the per-step relative difference of every field from the reference run ``ref_fields`` (the
    fields after each step). This is how far the reference's own result moves under a round-off change of its
    input."""
    out = []
    for d in directions:
        ref = setup.reference(nudge(state, d))
        per = []
        for k, rf in enumerate(ref_fields):
            _advance(ref, None if controls is None else controls[k])
            per.append(_compare(_copy(ref.fields()), rf))
        del ref
        out.append({"direction": "up" if d > 0 else "down", "rows": per})
    return out


def reference_run(setup, steps: int, seed: int, invariants: list | None = None, progress=None) -> dict:
    """The reference twin alone (a machine without the CUDA layer, tier C): ``steps`` steps from the start state
    of ``seed`` with the invariants of the reference fields per step (``rows[k]["invariants"]``)."""
    from . import invariants as inv

    names = list(invariants or [])
    ctx = setup.context()
    state = setup.initial(np.random.default_rng(seed))
    ctl = _controls(setup, steps, seed)
    tic = time.perf_counter()
    ref = setup.reference(state)
    prev = _copy(ref.fields())
    rows = []
    for k in range(steps):
        _advance(ref, ctl[k])
        cur = _copy(ref.fields())
        rows.append({"step": k + 1, "ref_iters": [int(i) for i in ref.iterations()],
                     "invariants": {n: inv.evaluate(n, ctx, prev, cur) for n in names}})
        prev = cur
    ref_s = time.perf_counter() - tic
    if progress:
        progress({"what": "reference twin (no device layer)", "steps": steps, "seconds": ref_s})
    return {"steps": int(steps), "seed": int(seed), "rows": rows, "hash": fields_hash(prev), "ref_s": ref_s,
            "twin": "reference", "controls": controls_hash(ctl)}


def run(setup, steps: int, seed: int, invariants: list | None = None, progress=None, rule: dict | None = None) -> dict:
    """The lockstep of ``steps`` steps from the start state of ``seed``; raw numbers, no verdicts.

    Returns ``rows`` (per step: ``rel`` per compared field, the iterations of both twins, the invariants of
    the device fields and of the reference fields), the device ``recipe``, the hashes of the device run and of
    a second device run from the same start (``repeat_bitwise``), and whether the start state depends on the
    seed (``start_depends_on_seed``: the start of ``seed + 1`` differs).
    """
    from . import invariants as inv

    names = list(invariants or [])
    ctx = setup.context()
    rng = np.random.default_rng(seed)
    state = setup.initial(rng)
    other = setup.initial(np.random.default_rng(seed + 1))
    start = {"seed": int(seed), "hash": state_hash(state), "start_depends_on_seed": state_hash(other) != state_hash(state)}
    del other
    ctl = _controls(setup, steps, seed)

    tic = time.perf_counter()
    ref = setup.reference(state)
    ref_rows, prev = [], None
    first_ref = _copy(ref.fields())
    for k in range(steps):
        _advance(ref, ctl[k])
        cur = _copy(ref.fields())
        ref_rows.append((cur, [int(i) for i in ref.iterations()]))
    ref_s = time.perf_counter() - tic
    del ref
    if progress:
        progress({"what": "reference twin", "steps": steps, "seconds": ref_s})

    extra = {}
    if rule:
        tic = time.perf_counter()
        extra["self_sensitivity"] = self_sensitivity(setup, state, [rf for rf, _ in ref_rows], controls=ctl)
        extra["single_steps"] = single_steps(setup, [seed + 1000 + k for k in range(int(rule.get("single_seeds", 0)))],
                                             round_off=rule.get("round_off"), control=ctl[0] if ctl else None)
        extra["extra_s"] = time.perf_counter() - tic
        if progress:
            progress({"what": "reference self-sensitivity and single steps", "seconds": extra["extra_s"],
                      "self_max": [max((max(r.values(), default=0.0) for r in d["rows"]), default=0.0)
                                   for d in extra["self_sensitivity"]],
                      "single_max": [max(r["rel"].values(), default=0.0) for r in extra["single_steps"]]})

    tic = time.perf_counter()
    dev = setup.device(state)
    recipe = list(dev.recipe())
    rows = []
    prev_dev, prev_ref = _copy(dev.fields()), first_ref
    start["initial_fields_rel"] = {k: rel(f.kind, f.data, prev_ref[k].data, f.mask if f.mask is not None else prev_ref[k].mask)
                                   for k, f in prev_dev.items() if f.kind != "mask" and k in prev_ref}
    for k in range(steps):
        _advance(dev, ctl[k])
        cur = _copy(dev.fields())
        rf, rits = ref_rows[k]
        row = {"step": k + 1, "rel": {}, "kind": {}}
        for name, f in rf.items():
            if f.kind == "mask":
                continue
            if name not in cur:
                row["rel"][name] = None
                continue
            row["rel"][name] = rel(f.kind, cur[name].data, f.data, f.mask)
            row["kind"][name] = f.kind
        row["iters"] = [int(i) for i in dev.iterations()]
        row["ref_iters"] = rits
        row["invariants"] = {n: inv.evaluate(n, ctx, prev_dev, cur) for n in names}
        row["ref_invariants"] = {n: inv.evaluate(n, ctx, prev_ref, rf) for n in names}
        rows.append(row)
        if progress:
            progress({"what": "lockstep step", "step": k + 1, "rel": row["rel"]})
        prev_dev, prev_ref = cur, rf
    dev_s = time.perf_counter() - tic
    first = fields_hash(prev_dev)
    del dev
    again_dev = setup.device(state)
    for k in range(steps):
        _advance(again_dev, ctl[k])
    again = fields_hash(_copy(again_dev.fields()))
    del again_dev
    kinds = {}
    for r in rows:
        kinds.update(r["kind"])
    maxima = {name: max((r["rel"][name] for r in rows if r["rel"].get(name) is not None), default=None)
              for name in kinds}
    return {"steps": int(steps), "start": start, "rows": rows, "kinds": kinds, "max_rel": maxima,
            "iterations_equal": all(r["iters"] == r["ref_iters"] for r in rows),
            "recipe": recipe, "hash": first, "hash_again": again, "repeat_bitwise": first == again,
            "controls": controls_hash(ctl), "ref_s": ref_s, "dev_s": dev_s, **extra}
