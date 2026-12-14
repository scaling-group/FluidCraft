#!/usr/bin/env python3
"""OpenFOAM case of natural convection in a differentially heated cube (Wakashima & Saitoh 2004).

Unit cube, T = 1 on x = 0, T = 0 on x = 1, the other four walls adiabatic, no slip everywhere,
gravity along -z, Boussinesq, Pr = 0.71. Scaled with the free-fall speed
U = sqrt(g beta dT H): H = 1, dT = 1, g = (0 0 -1), beta = 1, T_ref = 0.5, nu = sqrt(Pr / Ra).

Mesh: one blockMesh block of n^3 uniform hexahedra; afterwards ``grade`` maps every coordinate by
x = (1 + tanh(delta (2 xi - 1)) / tanh(delta)) / 2, so meshes n and 2 n are exactly nested and the
mid-planes are face planes. Solver: buoyantBoussinesqSimpleFoam, laminar, second-order schemes,
convection ``bounded Gauss linear`` (central) or ``bounded Gauss limitedLinear 1``; it stops when
every initial residual is below RESIDUAL or at the iteration cap.

Usage:
    make_case.py <target directory> --ra RA --n N [--div linear|limitedLinear] [--iters N] [--np NP]
    make_case.py grade <case directory>      (after blockMesh: maps constant/polyMesh/points)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PR = 0.71
T_REF = 0.5
RESIDUAL = 1e-7
WRITE_INTERVAL = 500
DELTA = {1e4: 1.0, 1e5: 1.5, 1e6: 2.0}     # tanh stretching per Rayleigh number

HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""


def header(cls: str, obj: str) -> str:
    return HEADER.format(cls=cls, obj=obj)


def delta_for(ra: float) -> float:
    return DELTA[min(DELTA, key=lambda r: abs(math.log10(r) - math.log10(ra)))]


def stretch(xi, delta: float):
    """The grading map [0, 1] -> [0, 1]; works on floats and numpy arrays."""
    import numpy as np
    xi = np.asarray(xi, dtype=float)
    x = 0.5 * (1.0 + np.tanh(delta * (2.0 * xi - 1.0)) / math.tanh(delta))
    x = np.where(xi <= 1e-12, 0.0, np.where(xi >= 1.0 - 1e-12, 1.0, x))
    return np.where(np.abs(xi - 0.5) <= 1e-12, 0.5, x)


def nodes(n: int, delta: float):
    import numpy as np
    return stretch(np.arange(n + 1) / n, delta)


def block_mesh(n: int) -> str:
    return header("dictionary", "blockMeshDict") + f"""
scale 1;
vertices
(
    (0 0 0) (1 0 0) (1 1 0) (0 1 0)
    (0 0 1) (1 0 1) (1 1 1) (0 1 1)
);
blocks
(
    hex (0 1 2 3 4 5 6 7) ({n} {n} {n}) simpleGrading (1 1 1)
);
edges ();
boundary
(
    hot   {{ type wall; faces ((0 4 7 3)); }}
    cold  {{ type wall; faces ((1 2 6 5)); }}
    adiabatic
    {{
        type wall;
        faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7));
    }}
);
"""


def scalar_field(name: str, dims: str, internal: str, patches: dict) -> str:
    body = "\n".join(f"    {p}\n    {{\n{entry}\n    }}" for p, entry in patches.items())
    return header("volScalarField", name) + f"""
dimensions      {dims};
internalField   {internal};
boundaryField
{{
{body}
}}
"""


def fields() -> dict:
    t = scalar_field("T", "[0 0 0 1 0 0 0]", "uniform 0.5", {
        "hot": "        type fixedValue;\n        value uniform 1;",
        "cold": "        type fixedValue;\n        value uniform 0;",
        "adiabatic": "        type zeroGradient;"})
    ffp = "        type fixedFluxPressure;\n        rho rhok;\n        value uniform 0;"
    p_rgh = scalar_field("p_rgh", "[0 2 -2 0 0 0 0]", "uniform 0", {p: ffp for p in ("hot", "cold", "adiabatic")})
    calc = "        type calculated;\n        value uniform 0;"
    p = scalar_field("p", "[0 2 -2 0 0 0 0]", "uniform 0", {k: calc for k in ("hot", "cold", "adiabatic")})
    alphat = scalar_field("alphat", "[0 2 -1 0 0 0 0]", "uniform 0", {k: calc for k in ("hot", "cold", "adiabatic")})
    u = header("volVectorField", "U") + """
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    ".*"
    {
        type noSlip;
    }
}
"""
    return {"T": t, "p_rgh": p_rgh, "p": p, "alphat": alphat, "U": u}


def control(iters: int) -> str:
    return header("dictionary", "controlDict") + f"""
application     buoyantBoussinesqSimpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {iters};
deltaT          1;
writeControl    timeStep;
writeInterval   {WRITE_INTERVAL};
purgeWrite      2;
writeFormat     ascii;
writePrecision  14;
timePrecision   8;
runTimeModifiable false;

functions
{{
    gradT
    {{
        type            grad;
        libs            (fieldFunctionObjects);
        field           T;
        executeControl  timeStep;
        executeInterval 10;
        writeControl    none;
    }}
    wallNu
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        executeControl  timeStep;
        executeInterval 10;
        writeControl    timeStep;
        writeInterval   10;
        writeFields     false;
        log             false;
        regionType      patch;
        name            hot;
        operation       areaAverage;
        fields          (grad(T));
    }}
    probes
    {{
        type            probes;
        libs            (sampling);
        executeControl  timeStep;
        executeInterval 10;
        writeControl    timeStep;
        writeInterval   10;
        fields          (U T);
        probeLocations
        (
            (0.5 0.5 0.85)
            (0.05 0.5 0.5)
            (0.5 0.5 0.5)
        );
    }}
}}
"""


def schemes(div: str) -> str:
    conv = {"linear": "bounded Gauss linear", "limitedLinear": "bounded Gauss limitedLinear 1"}[div]
    conv_u = {"linear": "bounded Gauss linear", "limitedLinear": "bounded Gauss limitedLinearV 1"}[div]
    return header("dictionary", "fvSchemes") + f"""
ddtSchemes
{{
    default         steadyState;
}}
gradSchemes
{{
    default         Gauss linear;
}}
divSchemes
{{
    default         none;
    div(phi,U)      {conv_u};
    div(phi,T)      {conv};
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}}
laplacianSchemes
{{
    default         Gauss linear corrected;
}}
interpolationSchemes
{{
    default         linear;
}}
snGradSchemes
{{
    default         corrected;
}}
"""


def solution(relax_u: float, relax_t: float, relax_p: float, consistent: bool) -> str:
    return header("dictionary", "fvSolution") + f"""
solvers
{{
    p_rgh
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-14;
        relTol          0.01;
    }}
    "(U|T)"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-14;
        relTol          0.01;
    }}
}}

SIMPLE
{{
    momentumPredictor yes;
    consistent      {"yes" if consistent else "no"};
    nNonOrthogonalCorrectors 0;
    pRefCell        0;
    pRefValue       0;
    residualControl
    {{
        p_rgh           {RESIDUAL};
        U               {RESIDUAL};
        T               {RESIDUAL};
    }}
}}

relaxationFactors
{{
    fields
    {{
        p_rgh           {relax_p};
    }}
    equations
    {{
        U               {relax_u};
        T               {relax_t};
    }}
}}
"""


def write_case(target: Path, ra: float, n: int, div: str, iters: int, np_: int,
               relax: tuple[float, float, float], consistent: bool) -> None:
    for sub in ("0", "constant", "system"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    nu = math.sqrt(PR / ra)
    (target / "system" / "blockMeshDict").write_text(block_mesh(n))
    (target / "system" / "controlDict").write_text(control(iters))
    (target / "system" / "fvSchemes").write_text(schemes(div))
    (target / "system" / "fvSolution").write_text(solution(*relax, consistent))
    (target / "system" / "decomposeParDict").write_text(
        header("dictionary", "decomposeParDict") + f"\nnumberOfSubdomains {np_};\nmethod          scotch;\n")
    (target / "constant" / "transportProperties").write_text(
        header("dictionary", "transportProperties")
        + f"\ntransportModel  Newtonian;\nnu              {nu:.15g};\nbeta            1;\n"
          f"TRef            {T_REF};\nPr              {PR};\nPrt             0.85;\n")
    (target / "constant" / "turbulenceProperties").write_text(
        header("dictionary", "turbulenceProperties") + "\nsimulationType  laminar;\n")
    (target / "constant" / "g").write_text(
        header("uniformDimensionedVectorField", "g") + "\ndimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 -1);\n")
    for name, text in fields().items():
        (target / "0" / name).write_text(text)
    (target / "case.txt").write_text(
        f"case=cube ra={ra:g} n={n} cells={n ** 3} delta={delta_for(ra)} div={div} iters={iters} np={np_} "
        f"relax_u={relax[0]} relax_t={relax[1]} relax_p={relax[2]} consistent={int(consistent)}\n")


def grade(case: Path) -> None:
    """Map the points of the uniform blockMesh mesh onto the graded nodes (in place)."""
    import numpy as np
    info = dict(tok.split("=", 1) for tok in (case / "case.txt").read_text().split())
    n, delta = int(info["n"]), float(info["delta"])
    path = case / "constant" / "polyMesh" / "points"
    lines = path.read_text().splitlines()
    start = next(i for i, s in enumerate(lines) if s.strip().isdigit())
    count = int(lines[start])
    assert lines[start + 1].strip() == "(" and count == (n + 1) ** 3, (count, n)
    body = " ".join(lines[start + 2:start + 2 + count]).replace("(", " ").replace(")", " ")
    pts = np.array(body.split(), dtype=float).reshape(count, 3)
    idx = np.rint(pts * n).astype(int)
    assert np.abs(pts * n - idx).max() < 1e-6, "points are not on the uniform lattice"
    x = nodes(n, delta)
    mapped = x[idx]
    out = lines[:start + 2] + [f"({a:.16g} {b:.16g} {c:.16g})" for a, b, c in mapped] + lines[start + 2 + count:]
    path.write_text("\n".join(out) + "\n")
    print(f"{case}: graded {count} points, n={n}, delta={delta}, first node {x[1]:.6g}, centre spacing "
          f"{x[n // 2 + 1] - x[n // 2]:.6g}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "grade":
        grade(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("target", type=Path)
    parser.add_argument("--ra", type=float, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--div", choices=("linear", "limitedLinear"), default="linear")
    parser.add_argument("--iters", type=int, default=20000)
    parser.add_argument("--np", type=int, default=1, dest="np_")
    parser.add_argument("--relax", default="0.7:0.7:0.3", help="U:T:p_rgh relaxation factors")
    parser.add_argument("--consistent", type=int, default=0, help="1 for SIMPLEC")
    args = parser.parse_args()
    relax = tuple(float(v) for v in args.relax.split(":"))
    write_case(args.target, args.ra, args.n, args.div, args.iters, args.np_, relax, bool(args.consistent))
    print(f"{args.target}: Ra {args.ra:g}, n {args.n}, {args.n ** 3} cells, div {args.div}")


if __name__ == "__main__":
    main()
