#!/usr/bin/env python
"""The headline table of the chip-cooling showcase (H11, silicon micropillars; examples/showcases/README.md) from the reports of
``python -m fluidcraft.cases.heat.chip_micropillars_3d run --out H11.json``.

    python examples/showcases/chip/table.py H11.json ... [--out table.json]

Per finished run (``runs[].final``): the time-mean pressure drop, the heated face's mean and largest temperature rise,
the junction estimate (largest face rise plus the one-dimensional conduction through the rest of the base), the outlet's
bulk rise against the energy balance, the pumping power per compartment and the injected heat against the exact value.
Two finished runs with the same number of rows on two grids give the grid comparison H11-5 (base against refined
grid, relative to the refined grid; the bar is 5 % for each quantity). Standard library only.
"""

from __future__ import annotations

import argparse
import json

BAR = 0.05
H11_5 = ("dp_pa", "face_mean", "face_max")


def load(paths):
    rows = []
    for p in paths:
        with open(p) as fh:
            rep = json.load(fh)
        for r in rep.get("runs", []):
            if not r.get("done") or "final" not in r:
                print(f"{p}: n={r.get('n')} rows={r.get('rows')} not finished "
                      f"({'resumable' if r.get('resume') else r.get('error', 'no final numbers')})")
                continue
            f = r["final"]
            rows.append({"file": p, "n": r["n"], "rows": r["rows"], "h_um": r["h_um"], "shape": r["shape"],
                         "dp_pa": f["dp_pa"], "face_mean": f["face_mean"], "face_max": f["face_max"],
                         "junction_max_estimate": f["junction_max_estimate"], "out_bulk_rise": f["out_bulk_rise"],
                         "out_balance_rise": f["out_balance_rise"],
                         "pumping_w_per_compartment": f["pumping_w_per_compartment"],
                         "injected_rel": r["injected"]["rel"], "injected_w": r["injected"]["total_w"]})
    return rows


def compare(rows):
    out = []
    for rows_count in sorted({r["rows"] for r in rows}):
        same = sorted((r for r in rows if r["rows"] == rows_count), key=lambda r: r["h_um"], reverse=True)
        for base, fine in zip(same, same[1:]):
            d = {k: (base[k] - fine[k]) / fine[k] for k in H11_5}
            out.append({"rows": rows_count, "base_h_um": base["h_um"], "fine_h_um": fine["h_um"], "rel": d,
                        "met": {k: abs(v) < BAR for k, v in d.items()}})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = load(a.reports)
    print("| rows | h (um) | stored grid | pressure drop (Pa) | face mean rise (K) | face max rise (K) | junction "
          "estimate (K) | outlet rise / balance (K) | pumping per compartment (W) | injected heat rel. error |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['rows']} | {r['h_um']:g} | {' x '.join(map(str, r['shape']))} | {r['dp_pa']:.1f} | "
              f"{r['face_mean']:.3f} | {r['face_max']:.3f} | {r['junction_max_estimate']:.2f} | "
              f"{r['out_bulk_rise']:.4f} / {r['out_balance_rise']:.4f} | {r['pumping_w_per_compartment']:.3f} | "
              f"{r['injected_rel']:.1e} |")
    grid = compare(rows)
    for g in grid:
        text = ", ".join(f"{k} {v:+.1%} ({'met' if g['met'][k] else 'missed'})" for k, v in g["rel"].items())
        print(f"H11-5, {g['rows']} rows, {g['base_h_um']:g} um against {g['fine_h_um']:g} um: {text}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"runs": rows, "H11-5": grid, "bar": BAR}, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
