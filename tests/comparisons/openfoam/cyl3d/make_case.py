#!/usr/bin/env python3
"""OpenFOAM case of the 3D channel cylinder of Schaefer & Turek (1996), case 3D-1Z (Re 20, steady).

Geometry and flow: channel
2.5 x 0.41 x 0.41 m with no-slip walls, cylinder of diameter 0.1 m along z with its axis at
(x, y) = (0.5, 0.2), nu = 1e-3 m^2/s, rho = 1, inflow U = 16 Um y z (H - y)(H - z) / H^4 with
Um = 0.45 m/s, so Ubar = 4 Um / 9 = 0.2 m/s and Re = Ubar D / nu = 20.

Mesh: body-fitted hexahedra from blockMesh, six blocks in the x-y plane extruded along z:
an O-grid of four blocks between the cylinder and the square x in [0.295, 0.705], y in [0, 0.41]
(its top and bottom sides are the channel walls), one block upstream and one downstream.
Level k has 2^k times the cells of level 0 in every direction:

    level   cells along: quarter arc, radial, upstream, downstream, z     cells
    0                     8            8       5         24          12        5 856
    1                     16           16      10        48          24       46 848
    2                     32           32      20        96          48      374 784
    3                     64           64      40        192         96    2 998 272

(the published family of Bayraktar, Mierka & Turek has 6 144, 49 152, 393 216 and 3 145 728
cells on L1 to L4; this is a different block layout of similar size, not their mesh).

Solver: simpleFoam (SIMPLEC), laminar, second-order schemes; convection ``linear`` (central) or
``linearUpwind``; a fixed number of iterations (no residual control), so the summary can state
how much the coefficients still change. Inlet: the mean of the profile over each face (the
volume flux is exact). Outlet: zero-gradient velocity and p = 0. Forces by forceCoeffs with
magUInf = Ubar, lRef = D, Aref = D H, so Cd = 2 F_x / (rho Ubar^2 D H) as in the benchmark.

Usage: make_case.py <target directory> --level K [--div linear|linearUpwind] [--iters N]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

H = 0.41
LENGTH = 2.5
DIAMETER = 0.1
CENTRE = (0.5, 0.2)
NU = 1e-3
UM = 0.45
UBAR = 4.0 * UM / 9.0
XA, XB = 0.295, 0.705            # the O-grid square: 0.41 wide, centred on x = 0.5
BASE = {"arc": 8, "radial": 8, "up": 5, "down": 24, "z": 12}
RADIAL_RATIO = 4.0               # outer / inner cell size along the radial lines
UP_RATIO = 0.4                   # last / first cell size of the upstream block along x
DOWN_RATIO = 3.7                 # the same for the downstream block
FRONT = (CENTRE[0] - 0.5 * DIAMETER, CENTRE[1], 0.5 * H)
REAR = (CENTRE[0] + 0.5 * DIAMETER, CENTRE[1], 0.5 * H)
PICTURE_Z = 0.2                  # plane of the picture (not a face plane of any level)
LINE_OFFSET = 1e-6               # the sampled lines sit this far above z = H / 2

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


def counts(level: int) -> dict:
    return {k: v * 2 ** level for k, v in BASE.items()}


def cells(level: int) -> int:
    n = counts(level)
    return (4 * n["arc"] * n["radial"] + n["arc"] * (n["up"] + n["down"])) * n["z"]


def block_mesh(level: int) -> str:
    n = counts(level)
    r = 0.5 * DIAMETER
    s = r / math.sqrt(2.0)
    cx, cy = CENTRE
    plane = [(0.0, 0.0), (XA, 0.0), (XB, 0.0), (LENGTH, 0.0),
             (0.0, H), (XA, H), (XB, H), (LENGTH, H),
             (cx - s, cy - s), (cx + s, cy - s), (cx + s, cy + s), (cx - s, cy + s)]
    k = len(plane)
    lines = [header("dictionary", "blockMeshDict"), "scale 1;", "", "vertices", "("]
    for z in (0.0, H):
        lines += [f"    ({x:.12g} {y:.12g} {z:.12g})" for x, y in plane]
    lines += [");", "", "blocks", "("]

    def hex_(a, b, c, d, cells_, grading):
        v = (a, b, c, d, a + k, b + k, c + k, d + k)
        return (f"    hex ({' '.join(str(i) for i in v)}) ({cells_[0]} {cells_[1]} {cells_[2]}) "
                f"simpleGrading ({grading[0]:.12g} {grading[1]:.12g} 1)")

    ring = (n["radial"], n["arc"], n["z"])            # x1 radial (outward), x2 counter-clockwise
    lines += [
        hex_(0, 1, 5, 4, (n["up"], n["arc"], n["z"]), (UP_RATIO, 1.0)),
        hex_(2, 3, 7, 6, (n["down"], n["arc"], n["z"]), (DOWN_RATIO, 1.0)),
        hex_(9, 2, 6, 10, ring, (RADIAL_RATIO, 1.0)),     # east
        hex_(10, 6, 5, 11, ring, (RADIAL_RATIO, 1.0)),    # north
        hex_(11, 5, 1, 8, ring, (RADIAL_RATIO, 1.0)),     # west
        hex_(8, 1, 2, 9, ring, (RADIAL_RATIO, 1.0)),      # south
        ");", "", "edges", "("]
    mids = {(9, 10): (cx + r, cy), (10, 11): (cx, cy + r), (11, 8): (cx - r, cy), (8, 9): (cx, cy - r)}
    for layer, z in ((0, 0.0), (k, H)):
        for (a, b), (x, y) in mids.items():
            lines.append(f"    arc {a + layer} {b + layer} ({x:.12g} {y:.12g} {z:.12g})")
    lines += [");", "", "boundary", "("]

    def side(a, b):                                    # the face over the plane edge a -> b
        return f"({a} {b} {b + k} {a + k})"

    def patch(name, kind, faces):
        return [f"    {name}", "    {", f"        type {kind};", "        faces", "        ("]\
            + [f"            {f}" for f in faces] + ["        );", "    }"]

    low = ["(0 1 5 4)", "(2 3 7 6)", "(9 2 6 10)", "(10 6 5 11)", "(11 5 1 8)", "(8 1 2 9)"]
    high = ["(" + " ".join(str(int(i) + k) for i in f.strip("()").split()) + ")" for f in low]
    lines += patch("inlet", "patch", [side(0, 4)])
    lines += patch("outlet", "patch", [side(3, 7)])
    lines += patch("walls", "wall", [side(0, 1), side(1, 2), side(2, 3), side(4, 5), side(5, 6), side(6, 7)]
                   + low + high)
    lines += patch("cylinder", "wall", [side(8, 9), side(9, 10), side(10, 11), side(11, 8)])
    lines += [");", ""]
    return "\n".join(lines)


def field_u(level: int) -> str:
    """Inflow: the mean of the profile over each inlet face, so the discrete volume flux is exact.

    The inlet faces are uniform, dy = H / (arc cells) by dz = H / (z cells), and the mean of
    y (H - y) over a face is its centre value minus dy^2 / 12.
    """
    n = counts(level)
    cy, cz = (H / n["arc"]) ** 2 / 12.0, (H / n["z"]) ** 2 / 12.0
    expr = (f"vector(16*{UM}*(pos().y()*({H}-pos().y())-{cy:.15g})*(pos().z()*({H}-pos().z())-{cz:.15g})"
            f"/pow({H},4), 0, 0)")
    return header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);

boundaryField
{{
    inlet
    {{
        type            exprFixedValue;
        value           uniform (0 0 0);
        valueExpr       "{expr}";
    }}
    outlet
    {{
        type            zeroGradient;
    }}
    walls
    {{
        type            noSlip;
    }}
    cylinder
    {{
        type            noSlip;
    }}
}}
"""


def field_p() -> str:
    return header("volScalarField", "p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            zeroGradient;
    }
    outlet
    {
        type            fixedValue;
        value           uniform 0;
    }
    walls
    {
        type            zeroGradient;
    }
    cylinder
    {
        type            zeroGradient;
    }
}
"""


def control(iters: int) -> str:
    def point(p):
        return f"({p[0]:.12g} {p[1]:.12g} {p[2]:.12g})"

    # the lines run LINE_OFFSET above the mid-plane: z = H / 2 is a plane of cell faces, and samples
    # that lie on faces are lost or doubled in parallel runs
    front, rear = (FRONT[0], FRONT[1], FRONT[2] + LINE_OFFSET), (REAR[0], REAR[1], REAR[2] + LINE_OFFSET)
    front_end = (front[0] - 0.1, front[1], front[2])
    rear_end = (rear[0] + 0.1, rear[1], rear[2])
    return header("dictionary", "controlDict") + f"""
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {iters};
deltaT          1;
writeControl    timeStep;
writeInterval   {iters};
purgeWrite      1;
writeFormat     binary;
writePrecision  12;
timePrecision   6;
runTimeModifiable false;

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         (cylinder);
        rho             rhoInf;
        rhoInf          1;
        liftDir         (0 1 0);
        dragDir         (1 0 0);
        CofR            ({CENTRE[0]} {CENTRE[1]} {0.5 * H});
        pitchAxis       (0 0 1);
        magUInf         {UBAR:.12g};
        lRef            {DIAMETER};
        Aref            {DIAMETER * H:.12g};
    }}
    inletFlux
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        writeFields     false;
        regionType      patch;
        name            inlet;
        operation       sum;
        fields          (phi);
    }}
    lines
    {{
        type            sets;
        libs            (sampling);
        writeControl    writeTime;
        interpolationScheme cellPoint;
        setFormat       raw;
        fields          (p);
        sets
        (
            front
            {{
                type    uniform;
                axis    distance;
                start   {point(front)};
                end     {point(front_end)};
                nPoints 401;
            }}
            rear
            {{
                type    uniform;
                axis    distance;
                start   {point(rear)};
                end     {point(rear_end)};
                nPoints 401;
            }}
        );
    }}
    surfaces
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (p U);
        surfaces
        (
            cylinder
            {{
                type        patch;
                patches     (cylinder);
                interpolate false;
            }}
            plane
            {{
                type        cuttingPlane;
                planeType   pointAndNormal;
                pointAndNormalDict
                {{
                    point   (0 0 {PICTURE_Z});
                    normal  (0 0 1);
                }}
                interpolate true;
            }}
        );
    }}
}}
"""


def schemes(div: str) -> str:
    conv = {"linear": "bounded Gauss linear", "linearUpwind": "bounded Gauss linearUpwind grad(U)"}[div]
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
    div(phi,U)      {conv};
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


SOLUTION = """
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-12;
        relTol          0.01;
    }
    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-12;
        relTol          0.01;
    }
}

SIMPLE
{
    consistent      yes;
    nNonOrthogonalCorrectors 1;
}

relaxationFactors
{
    fields
    {
        p               0.9;
    }
    equations
    {
        U               0.9;
    }
}
"""


def decompose(np_: int) -> str:
    return header("dictionary", "decomposeParDict") + f"""
numberOfSubdomains {np_};
method          scotch;
"""


def write_case(target: Path, level: int, div: str, iters: int, np_: int) -> None:
    for sub in ("0", "constant", "system"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    (target / "system" / "blockMeshDict").write_text(block_mesh(level))
    (target / "system" / "controlDict").write_text(control(iters))
    (target / "system" / "fvSchemes").write_text(schemes(div))
    (target / "system" / "fvSolution").write_text(header("dictionary", "fvSolution") + SOLUTION)
    (target / "system" / "decomposeParDict").write_text(decompose(np_))
    (target / "constant" / "transportProperties").write_text(
        header("dictionary", "transportProperties") + f"\ntransportModel  Newtonian;\nnu              {NU};\n")
    (target / "constant" / "turbulenceProperties").write_text(
        header("dictionary", "turbulenceProperties") + "\nsimulationType  laminar;\n")
    (target / "0" / "U").write_text(field_u(level))
    (target / "0" / "p").write_text(field_p())
    n = counts(level)
    (target / "case.txt").write_text(
        f"case=3D-1Z level={level} cells={cells(level)} div={div} iters={iters} np={np_}\n"
        f"counts={n}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("target", type=Path)
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--div", choices=("linear", "linearUpwind"), default="linear")
    parser.add_argument("--iters", type=int, default=1500)
    parser.add_argument("--np", type=int, default=1, dest="np_")
    args = parser.parse_args()
    write_case(args.target, args.level, args.div, args.iters, args.np_)
    print(f"{args.target}: level {args.level}, {cells(args.level)} cells, div {args.div}")


if __name__ == "__main__":
    main()
