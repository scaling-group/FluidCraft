"""The second and third layers of the CG stagnation mechanism on the host.

The device (poisson3d ``Config.stag_k``, ``accept``; the float64 cycle only) stops a CG solve whose smallest residual
has not fallen for ``stag_k`` iterations, or that reached ``maxiter``, keeps its best iterate when that is within
``accept`` times the tolerance, and logs every such solve. :class:`CGWatch` reads that log after the steps: an accepted solve is
recorded (layer 2), a solve whose best residual is above ``accept`` times the tolerance stops the run with
:class:`CGStagnation` (layer 3). A run in which every solve converges reads an empty log and changes nothing.
"""

from __future__ import annotations

import logging

_log = logging.getLogger(__name__)

LOG_CAP = 256  # entries kept on the device (poisson3d kCgLog)

# The two CG tolerances: "verify" is the strict
# tolerance of the tests and of the device-against-reference and bit-for-bit checks; "compute" is the tolerance of
# production runs. In a projection method the Poisson residual is the divergence error of one step and every step
# projects again, so 1e-6 of |rhs| is far inside the discretization error. Each mode carries its layer-2 acceptance
# factor (the best iterate is kept when its residual is within accept * tol).
CG_MODES = {"verify": {"tol": 1e-10, "accept": 100.0}, "compute": {"tol": 1e-6, "accept": 10.0}}


def cg_mode(mode: str) -> dict:
    """The tolerance and acceptance factor of a CG mode ("verify" or "compute")."""
    if mode not in CG_MODES:
        raise ValueError(f"cg_mode must be one of {sorted(CG_MODES)}, got {mode!r}")
    return dict(CG_MODES[mode], mode=mode)


class CGStagnation(RuntimeError):
    """A CG solve stopped without converging and its best residual is above ``accept`` times the tolerance (layer 3).
    ``events`` holds the log entries of the steps just taken; ``state_valid`` says whether the solver's state is the
    one before the failed step (it was restored) or not usable."""

    def __init__(self, message: str, events: list, state_valid: bool):
        super().__init__(message)
        self.events = events
        self.state_valid = state_valid


class CGWatch:
    """Reads the stagnation log of one poisson3d solver (``read`` returns ``Solver.cg_log()``; ``reset`` zeroes it).

    ``check(step_before, nsteps)`` after ``nsteps`` steps from step ``step_before``: returns the new entries as dicts
    (step, solve within the step, stop, best relative residual, its iteration, iterations done, accepted) and appends
    them to ``events``; raises :class:`CGStagnation` when one was not accepted.
    """

    def __init__(self, name: str, read, reset=None):
        self.name, self.read, self.reset = name, read, reset
        self.solves = None  # solves finished at the last read
        self.seen = 0  # entries read
        self.events: list = []

    def prime(self) -> None:
        """Takes the solves done so far (construction, initial projections) as the start of the count."""
        log = list(self.read())
        if log:
            self.solves, self.seen = int(log[0]), int(log[1])

    def check(self, step_before: int, nsteps: int, state_valid: bool = False) -> list:
        log = list(self.read())
        if not log:
            return []
        solves, n = int(log[0]), int(log[1])
        if self.solves is None:
            self.solves = 0
        done = solves - self.solves
        per = max(done // max(int(nsteps), 1), 1)
        new = []
        for e in range(self.seen, min(n, LOG_CAP)):
            q = log[2 + 6 * e: 8 + 6 * e]
            rel = int(q[0]) - self.solves
            new.append({"step": int(step_before) + rel // per + 1, "solve": rel % per,
                        "stop": "stagnation" if int(q[1]) == 1 else "maxiter", "best_relres": float(q[2]),
                        "best_iter": int(q[3]), "iters": int(q[4]), "accepted": bool(q[5])})
        lost = n - max(self.seen, LOG_CAP)
        if lost > 0:
            new.append({"step": None, "lost_entries": lost, "accepted": False})
        self.solves, self.seen = solves, n
        if self.reset is not None and n >= LOG_CAP // 2:
            self.reset()
            self.solves, self.seen = 0, 0
        self.events.extend(new)
        for ev in new:
            if ev["accepted"]:
                _log.warning("%s: a CG solve stopped without converging; its best iterate was accepted (%s)",
                             self.name, ev)
        bad = [ev for ev in new if not ev["accepted"]]
        if bad:
            what = "the state before the step was restored" if state_valid else "the solver's state is not usable"
            raise CGStagnation(f"{self.name}: a CG solve stopped without reaching the accepted residual ({bad[0]}); "
                               f"{what}", new, state_valid)
        return new
