"""Cost of the geometry of the nested 2D eel (:mod:`fluidcraft.cases.bodies.eel_2d`).

Time of one geometry measurement on the finest boxes, with the window measure and the band measure.

``python -m tests.checks.eel_2d_geometry_timing [--quick] [--out file.json]`` or
``fluidcraft score eel_2d_geometry_timing.run``.
"""

from __future__ import annotations

import os
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.cases.bodies import eel_2d, eel_uniform_2d

def _geometry(run: dict):
    """The data of one pose that the coupled step reads from the geometry, as a flat dict of arrays."""
    nb = run["nb"]

    def fn(x, y, a, t):
        shp = nb.shape((x, y), a, t)
        imm = nb.immersed(shp, jnp.asarray([0.3, -0.1, 0.5]))
        out = {"mass": shp.mass, "correction": shp.correction, "sigma": shp.sigma, "fluid_c": shp.fluid_c,
               "extent": shp.extent}
        for d in range(2):
            out[f"mu0_{d}"] = imm.mu0[d]
            out[f"body_weighted_{d}"] = (1.0 - imm.mu0[d]) * imm.body[d]
            for e in range(2):
                out[f"mu1n_{d}{e}"] = imm.mu1n[d][e]
        return out

    return jax.jit(fn)


def run_timing(quick: bool = False, out: str | None = None) -> dict:
    """Time of one geometry evaluation (measure, weights, mass matrix) on the finest box with the
    window measure and with the band measure, and whether the two give the same bits.
    ``FLUIDCRAFT_EEL_2D_GEOMETRY_TIMING_CASES`` (``base_h:levels``)."""
    text = os.environ.get("FLUIDCRAFT_EEL_2D_GEOMETRY_TIMING_CASES", "0.04:1" if quick else "0.02:1 0.02:2 0.02:3 0.02:4")
    rows = []
    for spec in text.split():
        base_h, levels = float(spec.split(":")[0]), int(spec.split(":")[1])
        row = {"base_h": base_h, "levels": levels}
        results = {}
        for kind in ("window", "band"):
            run = eel_2d.make_run(base_h, levels, measure_kind=kind)
            nb = run["nb"]
            fn = _geometry(run)
            xl = nb.local(tuple(jnp.asarray(c + o) for c, o in zip(run["x0"], (0.0031, -0.0047))), jnp.zeros(2, jnp.int32))
            args = (xl[0], xl[1], jnp.asarray(0.05), jnp.asarray(1.3))
            t0 = time.perf_counter()
            results[kind] = {k: np.asarray(v) for k, v in jax.block_until_ready(fn(*args)).items()}
            first = time.perf_counter() - t0
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                jax.block_until_ready(fn(*args))
                times.append(time.perf_counter() - t0)
            segs = 2 * (int(run["swimmer"].s.size) - 1)
            measure = run["measure"]
            points = 3 * int(np.prod(measure.window)) if kind == "window" else int(measure.points)
            steps = int(round(eel_uniform_2d.T_END / run["dt"]))
            row.update({"h_near": run["h0"], "outline_segments": segs, "steps_to_11.5T": steps})
            row[kind] = {"points": points, "pairs": points * segs, "first_call_seconds": first, "seconds": times,
                         "ms_median": 1e3 * float(np.median(times)),
                         "hours_for_two_per_step_to_11.5T": 2.0 * float(np.median(times)) * steps / 3600.0}
            if kind == "band":
                row[kind].update({"capacity_tiles": int(measure.capacity), "tiles": int(measure.tiles),
                                  "tile": int(measure.tile)})
        a, b = results["window"], results["band"]
        row["band_equals_window_bitwise"] = {k: bool(np.array_equal(a[k], b[k])) for k in a}
        row["band_minus_window_max_abs"] = {k: float(np.max(np.abs(a[k] - b[k]))) for k in a}
        rows.append(row)
        print(f"B5NT {spec} h_near={row['h_near']:g}: window {row['window']['ms_median']:.1f} ms, band "
              f"{row['band']['ms_median']:.1f} ms, same bits {all(row['band_equals_window_bitwise'].values())}, "
              f"largest difference {max(row['band_minus_window_max_abs'].values()):.2e}", flush=True)
    # the per-point arithmetic is the same, but the two measures are compiled for different array shapes
    # (contraction and vector remainders differ): on a CPU node one face differed in the last place
    checks = {"band_measure_matches_the_window_measure_to_round_off":
              all(max(r["band_minus_window_max_abs"].values()) < 1e-13 for r in rows)}
    bits = all(all(r["band_equals_window_bitwise"].values()) for r in rows)
    return {"case": "B5NT", "host": socket.gethostname(), "rows": rows, "band_bitwise": bits, "checks": checks,
            "passed": all(checks.values())}


CASES = {"run": run_timing}


def main(argv=None) -> int:
    import argparse
    import json

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="tests.checks.eel_2d_geometry_timing")
    parser.add_argument("case", nargs="?", default="run", choices=sorted(CASES))
    parser.add_argument("--out", default=None)
    parser.add_argument("--quick", action="store_true")
    a = parser.parse_args(argv)
    report = CASES[a.case](quick=a.quick, out=a.out)
    text = json.dumps(report, indent=1, default=float)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)
    print(f"{a.case} passed={report['passed']} checks={report['checks']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
