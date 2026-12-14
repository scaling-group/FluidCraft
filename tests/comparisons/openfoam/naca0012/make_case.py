#!/usr/bin/env python3
"""OpenFOAM case of the 2D NACA 0012 at Re = 1000 and 10 degrees angle of attack (laminar, unsteady).

Units: chord c = 1, free stream U = 1, rho = 1, nu = 1e-3, time in c / U. The airfoil sits in
its own frame (chord on the x axis, leading edge at the origin) and the free stream comes at the
angle of attack, U = (cos a, sin a); drag is the force along the stream, lift across it.

Section: y_t = 5 t (0.2969 sqrt(x) - 0.1260 x - 0.3516 x^2 + 0.2843 x^3 + a4 x^4), t = 0.12.
``--te blunt`` is the standard four-digit formula, a4 = -0.1015, which leaves a trailing edge
0.00252 c thick; ``--te sharp`` is the modified last coefficient a4 = -0.1036, which closes it.

Mesh: a body-fitted C mesh of hexahedra from blockMesh, one cell thick. Far field: a half
circle of radius 20 c around (0.3, 0) ahead of the airfoil, top and bottom at y = +-20 c, outlet
20 c behind the trailing edge. The wake cut leaves the trailing edge along the free stream.
Eight blocks (lower and upper: far wake, near wake, rear part, front part); the blunt edge adds
two blocks behind the base. On the front blocks the points on the far arc are placed where the
wall normals meet it (a multi-section grading), so the grid lines leave the nose at right angles.

    level     cells along: front, rear, near wake (4 c), far wake (16 c), normal    cells (sharp)
    coarse                 44     76    136              40               68            40 256
    medium                 66     114   204              60               102           90 576
    fine                   99     171   306              90               153          203 796

Medium spacings (c): 0.002 off the wall, 0.003 along the wall at the nose, 0.008 at x = 0.3,
0.005 at the trailing edge, growing to 0.05 at 4 c and 0.8 at 20 c down the wake; the levels
scale every spacing by 1.5.

Solver: pimpleFoam, laminar, backward differencing in time, linearUpwind convection, PISO mode
(one outer corrector, three pressure correctors, one non-orthogonal corrector). Pressure: CG
preconditioned by GAMG to a residual of 1e-6 (on the coarse mesh 60 steps give the same C_d and
C_l to seven digits as 1e-8 with plain GAMG, at a third of the time). Far field: freestream
conditions (velocity fixed where the flow enters, pressure fixed where it leaves).

Usage: make_case.py <target> --level coarse|medium|fine --te sharp|blunt [--dt-factor F]
                    [--t-end T] [--np N] [--outer K] [--far circle|box]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

ALPHA_DEG = 10.0
NU = 1e-3
THICKNESS = 0.12
A4 = {"blunt": -0.1015, "sharp": -0.1036}
COEFFS = (0.2969, -0.1260, -0.3516, 0.2843)
X_SPLIT = 0.3                    # front and rear blocks meet at the thickest section
RADIUS = 20.0
WAKE_NEAR, WAKE_FAR = 4.0, 16.0
LEVELS = {"coarse": 2.0 / 3.0, "medium": 1.0, "fine": 1.5}
MEDIUM = {"front": 66, "rear": 114, "near": 204, "far": 60, "normal": 102, "base": 4}
SPACING = {"wall": 0.002, "nose": 0.003, "split": 0.008, "te": 0.005, "near_end": 0.05, "far_end": 0.8,
           "normal_near_end": 0.008, "normal_far_end": 0.04}      # medium level, in chords
DT_MEDIUM = 0.002
SECTIONS = 11                    # sections of the grading on the far arc of a front block
POLY = 400                       # points of each polyline on the airfoil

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


def half_thickness(x: float, te: str) -> float:
    a0, a1, a2, a3 = COEFFS
    return 5.0 * THICKNESS * (a0 * math.sqrt(x) + a1 * x + a2 * x ** 2 + a3 * x ** 3 + A4[te] * x ** 4)


def slope(x: float, te: str) -> float:
    a0, a1, a2, a3 = COEFFS
    return 5.0 * THICKNESS * (0.5 * a0 / math.sqrt(x) + a1 + 2.0 * a2 * x + 3.0 * a3 * x ** 2
                              + 4.0 * A4[te] * x ** 3)


def counts(level: str) -> dict:
    f = LEVELS[level]
    out = {}
    for k, v in MEDIUM.items():
        if k == "base":
            continue
        n = v * f
        if abs(n - round(n)) > 1e-9:
            raise ValueError(f"{k}: {v} cells do not scale to level {level}")
        out[k] = int(round(n))
    out["base"] = max(2, 2 * int(round(MEDIUM["base"] * f / 2.0)))
    return out


def cells(level: str, te: str) -> int:
    n = counts(level)
    along = 2 * (n["front"] + n["rear"] + n["near"] + n["far"])
    total = along * n["normal"]
    if te == "blunt":
        total += (n["near"] + n["far"]) * n["base"]
    return total


def growth(length: float, n: int, first: float) -> float:
    """Expansion ratio last / first of ``n`` cells in geometric progression that fill ``length``."""
    if n * first >= length:
        return 1.0
    lo, hi = 1.0 + 1e-12, 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if first * (mid ** n - 1.0) / (mid - 1.0) > length:
            hi = mid
        else:
            lo = mid
    return (0.5 * (lo + hi)) ** (n - 1)


def fractions(n: int, ratio: float) -> list:
    """Positions (0 to 1) of the ``n + 1`` points blockMesh puts on an edge with that expansion ratio."""
    if abs(ratio - 1.0) < 1e-12:
        return [i / n for i in range(n + 1)]
    r = ratio ** (1.0 / (n - 1))
    return [(r ** i - 1.0) / (r ** n - 1.0) for i in range(n + 1)]


def front_polyline(te: str) -> list:
    """Upper surface from the nose to the split, dense near the nose (the lower one is its mirror)."""
    pts = []
    for i in range(POLY + 1):
        x = X_SPLIT * (1.0 - math.cos(0.5 * math.pi * i / POLY))
        pts.append((x, half_thickness(x, te)))
    return pts


def rear_polyline(te: str) -> list:
    pts = []
    for i in range(POLY + 1):
        x = X_SPLIT + (1.0 - X_SPLIT) * i / POLY
        pts.append((x, half_thickness(x, te)))
    return pts


def arc_sections(te: str, n: int, ratio: float) -> list:
    """Grading of the far arc of the upper front block, from the nose side to the split side.

    The wall points are those blockMesh puts on the airfoil polyline (expansion ``ratio``); each
    one is sent along its wall normal to the far arc, and the resulting positions on the arc are
    approximated by ``SECTIONS`` sections of geometric progressions with whole numbers of cells.
    """
    poly = front_polyline(te)
    seg = [math.dist(a, b) for a, b in zip(poly[:-1], poly[1:])]
    cum = [0.0]
    for s in seg:
        cum.append(cum[-1] + s)
    mu = []
    for lam in fractions(n, ratio):
        target = lam * cum[-1]
        k = max(j for j in range(len(seg)) if cum[j] <= target + 1e-15)
        k = min(k, len(seg) - 1)
        w = (target - cum[k]) / seg[k]
        x = poly[k][0] + w * (poly[k + 1][0] - poly[k][0])
        y = poly[k][1] + w * (poly[k + 1][1] - poly[k][1])
        if x < 1e-12:
            nx, ny = -1.0, 0.0
        else:
            s = slope(x, te)
            norm = math.hypot(s, 1.0)
            nx, ny = -s / norm, 1.0 / norm
        # the ray (x, y) + q (nx, ny) meets the circle of radius RADIUS around (X_SPLIT, 0)
        dx, dy = x - X_SPLIT, y
        b = dx * nx + dy * ny
        q = -b + math.sqrt(b * b - (dx * dx + dy * dy - RADIUS ** 2))
        angle = math.atan2(dy + q * ny, dx + q * nx)
        mu.append((math.pi - angle) / (0.5 * math.pi))
    mu[0], mu[-1] = 0.0, 1.0
    bounds = [round(n * k / SECTIONS) for k in range(SECTIONS + 1)]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        first, last = mu[a + 1] - mu[a], mu[b] - mu[b - 1]
        out.append((mu[b] - mu[a], b - a, last / first))
    return out


def multi(sections: list) -> str:
    return "(" + " ".join(f"({length:.10g} {n} {ratio:.10g})" for length, n, ratio in sections) + ")"


def reverse(sections: list) -> list:
    return [(length, n, 1.0 / ratio) for length, n, ratio in reversed(sections)]


def block_mesh(level: str, te: str) -> str:
    n = counts(level)
    f = LEVELS[level]
    a = math.radians(ALPHA_DEG)
    ca, sa = math.cos(a), math.sin(a)
    blunt = te == "blunt"
    t_te = half_thickness(1.0, te) if blunt else 0.0
    y_split = half_thickness(X_SPLIT, te)
    h1 = 0.5 * n["base"] * SPACING["normal_near_end"] / f if blunt else 0.0
    h2 = 0.5 * n["base"] * SPACING["normal_far_end"] / f if blunt else 0.0
    w1 = (1.0 + WAKE_NEAR * ca, WAKE_NEAR * sa)
    w2 = (1.0 + (WAKE_NEAR + WAKE_FAR) * ca, (WAKE_NEAR + WAKE_FAR) * sa)

    names, coords = [], {}

    def vertex(name, x, y):
        names.append(name)
        coords[name] = (x, y)

    vertex("Tu", 1.0, t_te)
    if blunt:
        vertex("Tl", 1.0, -t_te)
    vertex("Bl", X_SPLIT, -y_split)
    vertex("A", 0.0, 0.0)
    vertex("Bu", X_SPLIT, y_split)
    vertex("W1u", w1[0], w1[1] + h1)
    vertex("W2u", w2[0], w2[1] + h2)
    if blunt:
        vertex("W1l", w1[0], w1[1] - h1)
        vertex("W2l", w2[0], w2[1] - h2)
    vertex("FbO", w2[0], -RADIUS)
    vertex("Fb1", w1[0], -RADIUS)
    vertex("FbT", 1.0, -RADIUS)
    vertex("FbS", X_SPLIT, -RADIUS)
    vertex("FLE", X_SPLIT - RADIUS, 0.0)
    vertex("FtS", X_SPLIT, RADIUS)
    vertex("FtT", 1.0, RADIUS)
    vertex("Ft1", w1[0], RADIUS)
    vertex("FtO", w2[0], RADIUS)
    if not blunt:
        for lower, upper in (("Tl", "Tu"), ("W1l", "W1u"), ("W2l", "W2u")):
            coords[lower] = coords[upper]
    k = len(names)
    index = {name: i for i, name in enumerate(names)}
    if not blunt:
        index.update({"Tl": index["Tu"], "W1l": index["W1u"], "W2l": index["W2u"]})

    def length(p, q):
        return math.dist(coords[p], coords[q])

    def normal_ratio(p, q, first):
        return growth(length(p, q), n["normal"], first / f)

    wall = SPACING["wall"]
    g_normal = {
        "W2l": normal_ratio("W2l", "FbO", SPACING["normal_far_end"]),
        "W1l": normal_ratio("W1l", "Fb1", SPACING["normal_near_end"]),
        "Tl": normal_ratio("Tl", "FbT", wall),
        "Bl": normal_ratio("Bl", "FbS", wall),
        "A": normal_ratio("A", "FLE", wall),
        "Bu": normal_ratio("Bu", "FtS", wall),
        "Tu": normal_ratio("Tu", "FtT", wall),
        "W1u": normal_ratio("W1u", "Ft1", SPACING["normal_near_end"]),
        "W2u": normal_ratio("W2u", "FtO", SPACING["normal_far_end"]),
    }
    g_front = SPACING["split"] / SPACING["nose"]          # nose -> split
    g_rear = SPACING["te"] / SPACING["split"]             # split -> trailing edge
    g_near = SPACING["near_end"] / SPACING["te"]          # trailing edge -> 4 c
    g_far = SPACING["far_end"] / SPACING["near_end"]
    arc_up = arc_sections(te, n["front"], g_front)

    lines = [header("dictionary", "blockMeshDict"), "scale 1;", "", "vertices", "("]
    for z in (0.0, 1.0):
        lines += [f"    ({coords[name][0]:.12g} {coords[name][1]:.12g} {z:g})    // {index[name] + (k if z else 0)} {name}"
                  for name in names]
    lines += [");", "", "blocks", "("]

    def fmt(g):
        return g if isinstance(g, str) else f"{g:.10g}"

    def hex_(v, cells_, along_wall, along_outer, at_start, at_end):
        """Block with x1 along the wall (v0 -> v1), x2 away from it (v1 -> v2)."""
        ids = [index[name] for name in v] + [index[name] + k for name in v]
        grading = [along_wall, along_outer, along_outer, along_wall, at_start, at_end, at_end, at_start,
                   1.0, 1.0, 1.0, 1.0]
        return (f"    hex ({' '.join(str(i) for i in ids)}) ({cells_[0]} {cells_[1]} 1) edgeGrading ("
                + " ".join(fmt(g) for g in grading) + ")")

    nn = n["normal"]
    lines += [
        hex_(("W2l", "W1l", "Fb1", "FbO"), (n["far"], nn), 1.0 / g_far, 1.0 / g_far, g_normal["W2l"], g_normal["W1l"]),
        hex_(("W1l", "Tl", "FbT", "Fb1"), (n["near"], nn), 1.0 / g_near, 1.0 / g_near, g_normal["W1l"], g_normal["Tl"]),
        hex_(("Tl", "Bl", "FbS", "FbT"), (n["rear"], nn), 1.0 / g_rear, 1.0 / g_rear, g_normal["Tl"], g_normal["Bl"]),
        hex_(("Bl", "A", "FLE", "FbS"), (n["front"], nn), 1.0 / g_front, multi(reverse(arc_up)), g_normal["Bl"], g_normal["A"]),
        hex_(("A", "Bu", "FtS", "FLE"), (n["front"], nn), g_front, multi(arc_up), g_normal["A"], g_normal["Bu"]),
        hex_(("Bu", "Tu", "FtT", "FtS"), (n["rear"], nn), g_rear, g_rear, g_normal["Bu"], g_normal["Tu"]),
        hex_(("Tu", "W1u", "Ft1", "FtT"), (n["near"], nn), g_near, g_near, g_normal["Tu"], g_normal["W1u"]),
        hex_(("W1u", "W2u", "FtO", "Ft1"), (n["far"], nn), g_far, g_far, g_normal["W1u"], g_normal["W2u"]),
    ]
    if blunt:
        lines += [
            hex_(("Tl", "W1l", "W1u", "Tu"), (n["near"], n["base"]), g_near, g_near, 1.0, 1.0),
            hex_(("W1l", "W2l", "W2u", "W1u"), (n["far"], n["base"]), g_far, g_far, 1.0, 1.0),
        ]
    lines += [");", "", "edges", "("]

    upper_front, upper_rear = front_polyline(te), rear_polyline(te)

    def poly(p, q, pts, z):
        inner = " ".join(f"({x:.12g} {y:.12g} {z:g})" for x, y in pts[1:-1])
        return f"    polyLine {index[p] + (k if z else 0)} {index[q] + (k if z else 0)} ({inner})"

    mid = RADIUS / math.sqrt(2.0)
    for z in (0.0, 1.0):
        off = k if z else 0
        lines += [
            poly("A", "Bu", upper_front, z),
            poly("Bu", "Tu", upper_rear, z),
            poly("A", "Bl", [(x, -y) for x, y in upper_front], z),
            poly("Bl", "Tl", [(x, -y) for x, y in upper_rear], z),
            f"    arc {index['FLE'] + off} {index['FtS'] + off} ({X_SPLIT - mid:.12g} {mid:.12g} {z:g})",
            f"    arc {index['FbS'] + off} {index['FLE'] + off} ({X_SPLIT - mid:.12g} {-mid:.12g} {z:g})",
        ]
    lines += [");", "", "boundary", "("]

    def side(p, q):
        return f"({index[p]} {index[q]} {index[q] + k} {index[p] + k})"

    def patch(name, kind, faces):
        return [f"    {name}", "    {", f"        type {kind};", "        faces", "        ("] \
            + [f"            {face}" for face in faces] + ["        );", "    }"]

    airfoil = [side("Tl", "Bl"), side("Bl", "A"), side("A", "Bu"), side("Bu", "Tu")]
    outlet = [side("W2l", "FbO"), side("W2u", "FtO")]
    blocks = [("W2l", "W1l", "Fb1", "FbO"), ("W1l", "Tl", "FbT", "Fb1"), ("Tl", "Bl", "FbS", "FbT"),
              ("Bl", "A", "FLE", "FbS"), ("A", "Bu", "FtS", "FLE"), ("Bu", "Tu", "FtT", "FtS"),
              ("Tu", "W1u", "Ft1", "FtT"), ("W1u", "W2u", "FtO", "Ft1")]
    if blunt:
        airfoil.append(side("Tl", "Tu"))
        outlet.append(side("W2l", "W2u"))
        blocks += [("Tl", "W1l", "W1u", "Tu"), ("W1l", "W2l", "W2u", "W1u")]
    planes = []
    for off in (0, k):
        planes += ["(" + " ".join(str(index[name] + off) for name in b) + ")" for b in blocks]
    lines += patch("airfoil", "wall", airfoil)
    lines += patch("inlet", "patch", [side("FbS", "FLE"), side("FLE", "FtS")])
    lines += patch("top", "patch", [side("FtS", "FtT"), side("FtT", "Ft1"), side("Ft1", "FtO")])
    lines += patch("bottom", "patch", [side("FbO", "Fb1"), side("Fb1", "FbT"), side("FbT", "FbS")])
    lines += patch("outlet", "patch", outlet)
    lines += patch("frontAndBack", "empty", planes)
    lines += [");", ""]
    return "\n".join(lines)


def stream() -> tuple:
    a = math.radians(ALPHA_DEG)
    return math.cos(a), math.sin(a)


def field_u() -> str:
    ux, uy = stream()
    far = f"""
    {{
        type            freestreamVelocity;
        freestreamValue uniform ({ux:.15g} {uy:.15g} 0);
        value           uniform ({ux:.15g} {uy:.15g} 0);
    }}"""
    body = "".join(f"\n    {name}{far}" for name in ("inlet", "top", "bottom", "outlet"))
    return header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({ux:.15g} {uy:.15g} 0);

boundaryField
{{{body}
    airfoil
    {{
        type            noSlip;
    }}
    frontAndBack
    {{
        type            empty;
    }}
}}
"""


def field_p() -> str:
    far = """
    {
        type            freestreamPressure;
        freestreamValue uniform 0;
        value           uniform 0;
    }"""
    body = "".join(f"\n    {name}{far}" for name in ("inlet", "top", "bottom", "outlet"))
    return header("volScalarField", "p") + f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{{{body}
    airfoil
    {{
        type            zeroGradient;
    }}
    frontAndBack
    {{
        type            empty;
    }}
}}
"""


def control(dt: float, steps: int, write_every: int) -> str:
    ux, uy = stream()
    return header("dictionary", "controlDict") + f"""
application     pimpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {steps * dt:.12g};
deltaT          {dt:.15g};
writeControl    timeStep;
writeInterval   {write_every};
purgeWrite      2;
writeFormat     binary;
writePrecision  12;
timePrecision   8;
runTimeModifiable false;

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        patches         (airfoil);
        rho             rhoInf;
        rhoInf          1;
        liftDir         ({-uy:.15g} {ux:.15g} 0);
        dragDir         ({ux:.15g} {uy:.15g} 0);
        CofR            (0.25 0 0);
        pitchAxis       (0 0 1);
        magUInf         1;
        lRef            1;
        Aref            1;
    }}
    vorticity
    {{
        type            vorticity;
        libs            (fieldFunctionObjects);
        executeControl  writeTime;
        writeControl    writeTime;
    }}
    surfaces
    {{
        type            surfaces;
        libs            (sampling);
        writeControl    writeTime;
        surfaceFormat   raw;
        fields          (p U vorticity);
        surfaces
        (
            plane
            {{
                type        cuttingPlane;
                planeType   pointAndNormal;
                pointAndNormalDict
                {{
                    point   (0 0 0.5);
                    normal  (0 0 1);
                }}
                interpolate true;
            }}
        );
    }}
}}
"""


SCHEMES = """
ddtSchemes
{
    default         backward;
}
gradSchemes
{
    default         Gauss linear;
}
divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes
{
    default         Gauss linear corrected;
}
interpolationSchemes
{
    default         linear;
}
snGradSchemes
{
    default         corrected;
}
"""

SOLUTION = """
solvers
{
    p
    {
        solver          PCG;
        preconditioner
        {
            preconditioner  GAMG;
            smoother        DIC;
            nCellsInCoarsestLevel 100;
            directSolveCoarsest yes;
            tolerance       1e-5;
            relTol          0;
            maxIter         2;
        }
        tolerance       1e-6;
        relTol          0.01;
    }
    pFinal
    {
        $p;
        relTol          0;
    }
    "(U|UFinal)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-10;
        relTol          0;
    }
}

PIMPLE
{
    nOuterCorrectors OUTER;
    nCorrectors     3;
    nNonOrthogonalCorrectors 1;
}
"""


def write_case(target: Path, level: str, te: str, dt_factor: float, t_end: float, np_: int, outer: int = 1,
               far: str = "circle") -> None:
    if far == "box":
        import box                      # the square box of the fluidcraft set-up (box.py, beside this file)
        mesh, u_field, p_field = box.block_mesh(level, te), box.field_u(), box.field_p()
    else:
        mesh, u_field, p_field = block_mesh(level, te), field_u(), field_p()
    dt = DT_MEDIUM / LEVELS[level] * dt_factor
    steps = int(round(t_end / dt))
    write_every = max(1, int(round(25.0 / dt)))
    for sub in ("0", "constant", "system"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    (target / "system" / "blockMeshDict").write_text(mesh)
    (target / "system" / "controlDict").write_text(control(dt, steps, min(write_every, steps)))
    (target / "system" / "fvSchemes").write_text(header("dictionary", "fvSchemes") + SCHEMES)
    (target / "system" / "fvSolution").write_text(
        header("dictionary", "fvSolution") + SOLUTION.replace("OUTER", str(outer)))
    (target / "system" / "decomposeParDict").write_text(
        header("dictionary", "decomposeParDict") + f"\nnumberOfSubdomains {np_};\nmethod          scotch;\n")
    (target / "constant" / "transportProperties").write_text(
        header("dictionary", "transportProperties") + f"\ntransportModel  Newtonian;\nnu              {NU};\n")
    (target / "constant" / "turbulenceProperties").write_text(
        header("dictionary", "turbulenceProperties") + "\nsimulationType  laminar;\n")
    (target / "0" / "U").write_text(u_field)
    (target / "0" / "p").write_text(p_field)
    (target / "case.txt").write_text(
        f"case=NACA0012 Re=1000 alpha={ALPHA_DEG} level={level} te={te} a4={A4[te]} "
        f"te_thickness={2.0 * half_thickness(1.0, te):.6g} cells={cells(level, te)} dt={dt:.12g} "
        f"steps={steps} t_end={steps * dt:.12g} np={np_} outer={outer} far={far}\ncounts={counts(level)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("target", type=Path)
    parser.add_argument("--level", choices=tuple(LEVELS), required=True)
    parser.add_argument("--te", choices=tuple(A4), required=True)
    parser.add_argument("--dt-factor", type=float, default=1.0)
    parser.add_argument("--t-end", type=float, default=100.0)
    parser.add_argument("--np", type=int, default=1, dest="np_")
    parser.add_argument("--outer", type=int, default=1, help="outer correctors of PIMPLE (1: PISO mode)")
    parser.add_argument("--far", choices=("circle", "box"), default="circle",
                        help="outer boundary: the C boundary of radius 20 c with free-stream conditions, or the square "
                             "box of the fluidcraft set-up (box.py: fixed inflow, slip sides, advective outlet)")
    args = parser.parse_args()
    write_case(args.target, args.level, args.te, args.dt_factor, args.t_end, args.np_, args.outer, args.far)
    print(f"{args.target}: {args.level}, {args.te} trailing edge, {cells(args.level, args.te)} cells")


if __name__ == "__main__":
    main()
