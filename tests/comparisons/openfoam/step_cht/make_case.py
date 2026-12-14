#!/usr/bin/env python3
"""OpenFOAM cases of the backward-facing step over a conducting slab.

Case (Ramsak 2015, Int. J. Heat Mass Transfer 84:791-799; Kanna & Das 2006, 49:3929-3941; the
flow is Gartling's step): lengths in channel heights H, velocities in mean inlet velocities.
Fluid 0 <= x <= 30, -0.5 <= y <= 0.5; inlet on x = 0, 0 <= y <= 0.5 with u = 12 y - 24 y^2 and
theta = 0; the step face x = 0, -0.5 <= y <= 0 and both walls no-slip; Re = U H / nu. Slab
0 <= x <= 30, -2.5 <= y <= -0.5 with theta = 1 on its lower face; everything else adiabatic;
temperature and heat flux continuous across the interface y = -0.5; Pr = 0.71, k = k_s / k_f.

Three kinds of case:

``flow``   simpleFoam (SIMPLEC, laminar, steady) on the fluid region alone.
``cht``    chtMultiRegionSimpleFoam with regions ``fluid`` and ``solid`` and the flow frozen: the
           job copies U and the face flux phi of a ``flow`` case of the same mesh into 0/fluid,
           and only the energy equation is solved, both regions in one matrix (useImplicit).
           ``--k inf`` is the non-conjugate limit: the fluid region alone, theta = 1 on y = -0.5.
``layer``  the exact two-layer conduction check of Ramsak's section 4: unit square, solid below
           y = 0, Couette flow above, theta = 1 at the bottom and 0 at the top;
           theta_w = k / (1 + k) and the temperature is linear in each layer. The left side is an
           inflow with zero temperature gradient, so an error that is uniform along x leaves only
           by conduction across the layer and the iteration needs thousands of steps;
           ``--flow rest`` is the same check with the fluid at rest.

Mesh: uniform square cells, N per channel height (fluid 30 N x N in two blocks, below and above
y = 0, so the inlet and the step face are separate patches). The slab has the same cells along x
and N cells over its thickness, graded so that the cell at the interface is 1 / N high.

Temperature in the solver: T = 300 + 100 theta; rho = 1, nu = 1 / Re, cp = 1e5, so that the
kinetic-energy term of the solver's enthalpy equation is 1e-7 of the convection of enthalpy.

Usage:
    make_case.py flow  <dir> --n N [--re 800] [--div linear|linearUpwind] [--iters I] [--np P] [--relax R]
    make_case.py cht   <dir> --n N --k K [--re 800] [--div ...] [--iters I]
    make_case.py layer <dir> --k K [--flow couette|rest] [--iters I]
"""

from __future__ import annotations

import argparse
from pathlib import Path

LENGTH = 30.0
SLAB = 2.0                       # slab thickness b = 4 h
PR = 0.71
CP = 1.0e5
T_IN, T_WALL = 300.0, 400.0
P0 = 1.0e5
LAYER = {"nx": 20, "ny_fluid": 16, "ny_solid": 12, "ratio_solid": 0.25}   # last / first cell along +y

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


def slab_grading(n: int) -> float:
    """Ratio last / first cell size along +y of the slab block: n cells over SLAB, the last 1 / n high."""
    target = SLAB * n                        # thickness in units of the interface cell

    def total(q: float) -> float:            # sum of q^0 .. q^(n-1), the interface cell being 1
        return float(n) if abs(q - 1.0) < 1e-14 else (q ** n - 1.0) / (q - 1.0)

    lo, hi = 1.0, 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total(mid) < target:
            lo = mid
        else:
            hi = mid
    return 1.0 / (0.5 * (lo + hi)) ** (n - 1)


def kappa_fluid(re: float) -> float:
    return CP * (1.0 / re) / PR


# ---------------------------------------------------------------- meshes

def patch(name: str, kind: str, faces: list, extra: str = "") -> list:
    return [f"    {name}", "    {", f"        type {kind};"] + ([extra] if extra else []) \
        + ["        faces", "        ("] + [f"            {f}" for f in faces] + ["        );", "    }"]


def fluid_mesh(n: int, interface: str) -> str:
    """Two blocks, below and above y = 0. ``interface``: "wall" or "mapped" (coupled to the slab)."""
    nx, half = int(round(LENGTH * n)), n // 2
    plane = [(0.0, -0.5), (LENGTH, -0.5), (0.0, 0.0), (LENGTH, 0.0), (0.0, 0.5), (LENGTH, 0.5)]
    lines = [header("dictionary", "blockMeshDict"), "scale 1;", "", "vertices", "("]
    for z in (0.0, 1.0):
        lines += [f"    ({x:.12g} {y:.12g} {z:.12g})" for x, y in plane]
    lines += [");", "", "blocks", "(",
              f"    hex (0 1 3 2 6 7 9 8) ({nx} {half} 1) simpleGrading (1 1 1)",
              f"    hex (2 3 5 4 8 9 11 10) ({nx} {half} 1) simpleGrading (1 1 1)",
              ");", "", "edges", "(", ");", "", "boundary", "("]
    mapped = ("        sampleMode nearestPatchFace;\n        sampleRegion solid;\n"
              "        samplePatch interface;")
    lines += patch("inlet", "patch", ["(2 8 10 4)"])
    lines += patch("outlet", "patch", ["(1 3 9 7)", "(3 5 11 9)"])
    lines += patch("step", "wall", ["(0 6 8 2)"])
    lines += patch("top", "wall", ["(4 10 11 5)"])
    if interface == "mapped":
        lines += patch("interface", "mappedWall", ["(0 1 7 6)"], mapped)
    else:
        lines += patch("interface", "wall", ["(0 1 7 6)"])
    lines += patch("frontAndBack", "empty", ["(0 2 3 1)", "(2 4 5 3)", "(6 7 9 8)", "(8 9 11 10)"])
    lines += [");", ""]
    return "\n".join(lines)


def box_mesh(x1: float, y0: float, y1: float, nx: int, ny: int, ratio: float, low: tuple, high: tuple,
             mapped_region: str) -> str:
    """One block [0, x1] x [y0, y1]; ``low`` and ``high`` are (patch name, "wall" or "mapped")."""
    plane = [(0.0, y0), (x1, y0), (0.0, y1), (x1, y1)]
    lines = [header("dictionary", "blockMeshDict"), "scale 1;", "", "vertices", "("]
    for z in (0.0, 1.0):
        lines += [f"    ({x:.12g} {y:.12g} {z:.12g})" for x, y in plane]
    lines += [");", "", "blocks", "(",
              f"    hex (0 1 3 2 4 5 7 6) ({nx} {ny} 1) simpleGrading (1 {ratio:.15g} 1)",
              ");", "", "edges", "(", ");", "", "boundary", "("]
    mapped = (f"        sampleMode nearestPatchFace;\n        sampleRegion {mapped_region};\n"
              "        samplePatch interface;")
    for (name, kind), face in ((low, "(0 1 5 4)"), (high, "(2 6 7 3)")):
        if kind == "mapped":
            lines += patch(name, "mappedWall", [face], mapped)
        else:
            lines += patch(name, "wall", [face])
    lines += patch("left", "patch", ["(0 4 6 2)"])
    lines += patch("right", "patch", ["(1 3 7 5)"])
    lines += patch("frontAndBack", "empty", ["(0 2 3 1)", "(4 5 7 6)"])
    lines += [");", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- the flow case

def flow_u(n: int) -> str:
    """Inflow: the mean of 12 y - 24 y^2 over each inlet face, so the discrete volume flux is 0.5."""
    c = (1.0 / n) ** 2 / 12.0
    expr = f"vector(24*(pos().y()*(0.5-pos().y())-{c:.15g}), 0, 0)"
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
    "(step|top|interface)"
    {{
        type            noSlip;
    }}
    frontAndBack
    {{
        type            empty;
    }}
}}
"""


FLOW_P = """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{
    outlet
    {
        type            fixedValue;
        value           uniform 0;
    }
    "(inlet|step|top|interface)"
    {
        type            zeroGradient;
    }
    frontAndBack
    {
        type            empty;
    }
}
"""


def control(application: str, iters: int, interval: int) -> str:
    return header("dictionary", "controlDict") + f"""
application     {application};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {iters};
deltaT          1;
writeControl    timeStep;
writeInterval   {interval};
purgeWrite      2;
writeFormat     ascii;
writePrecision  14;
timePrecision   6;
runTimeModifiable false;
"""


def flow_schemes(div: str) -> str:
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


def flow_solution(relax: float) -> str:
    return header("dictionary", "fvSolution") + f"""
solvers
{{
    p
    {{
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-11;
        relTol          0.01;
        maxIter         100;
    }}
    U
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-11;
        relTol          0.01;
        maxIter         100;
    }}
}}

SIMPLE
{{
    consistent      yes;
    nNonOrthogonalCorrectors 0;
}}

relaxationFactors
{{
    fields
    {{
        p               {relax};
    }}
    equations
    {{
        U               {relax};
    }}
}}
"""


def decompose(np_: int) -> str:
    return header("dictionary", "decomposeParDict") + f"""
numberOfSubdomains {np_};
method          simple;
coeffs
{{
    n           ({np_} 1 1);
}}
"""


def write_flow(target: Path, n: int, re: float, div: str, iters: int, np_: int, relax: float) -> None:
    for sub in ("0", "constant", "system"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    (target / "system" / "blockMeshDict").write_text(fluid_mesh(n, "wall"))
    (target / "system" / "controlDict").write_text(control("simpleFoam", iters, 500))
    (target / "system" / "fvSchemes").write_text(flow_schemes(div))
    (target / "system" / "fvSolution").write_text(flow_solution(relax))
    (target / "system" / "decomposeParDict").write_text(decompose(np_))
    (target / "constant" / "transportProperties").write_text(
        header("dictionary", "transportProperties") + f"\ntransportModel  Newtonian;\nnu              {1.0 / re:.15g};\n")
    (target / "constant" / "turbulenceProperties").write_text(
        header("dictionary", "turbulenceProperties") + "\nsimulationType  laminar;\n")
    (target / "0" / "U").write_text(flow_u(n))
    (target / "0" / "p").write_text(header("volScalarField", "p") + FLOW_P)
    (target / "case.txt").write_text(
        f"kind=flow n={n} re={re:g} div={div} iters={iters} np={np_} relax={relax:g} "
        f"cells={int(round(LENGTH * n)) * n}\n")


# ---------------------------------------------------------------- the conjugate case

def fluid_thermo(re: float) -> str:
    return header("dictionary", "thermophysicalProperties") + f"""
thermoType
{{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie
    {{
        molWeight       28.9;
    }}
    equationOfState
    {{
        rho             1;
    }}
    thermodynamics
    {{
        Cp              {CP:.15g};
        Hf              0;
    }}
    transport
    {{
        mu              {1.0 / re:.15g};
        Pr              {PR};
    }}
}}
"""


def solid_thermo(kappa: float) -> str:
    return header("dictionary", "thermophysicalProperties") + f"""
thermoType
{{
    type            heSolidThermo;
    mixture         pureMixture;
    transport       constIso;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie
    {{
        molWeight       28.9;
    }}
    equationOfState
    {{
        rho             1;
    }}
    thermodynamics
    {{
        Cp              {CP:.15g};
        Hf              0;
    }}
    transport
    {{
        kappa           {kappa:.15g};
    }}
}}
"""


def coupled(method: str) -> str:
    return f"""        type            compressible::turbulentTemperatureRadCoupledMixed;
        Tnbr            T;
        kappaMethod     {method};
        qrNbr           none;
        qr              none;
        useImplicit     true;
        value           uniform {T_WALL};"""


def fluid_t(interface: str, others: dict) -> str:
    """``others``: patch name -> boundary condition text (without braces)."""
    body = "".join(f"    {name}\n    {{\n{text}\n    }}\n" for name, text in others.items())
    return header("volScalarField", "T") + f"""
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_IN};

boundaryField
{{
    interface
    {{
{interface}
    }}
{body}    frontAndBack
    {{
        type            empty;
    }}
}}
"""


def scalar_field(name: str, dims: str, value: float, fixed: tuple = ()) -> str:
    """Uniform field, zero gradient on every patch except the patches in ``fixed`` (fixed value)."""
    text = header("volScalarField", name) + f"""
dimensions      {dims};
internalField   uniform {value:.15g};

boundaryField
{{
"""
    for patch_name in fixed:
        text += f"    {patch_name}\n    {{\n        type            fixedValue;\n        value           uniform {value:.15g};\n    }}\n"
    text += """    frontAndBack
    {
        type            empty;
    }
    ".*"
    {
        type            zeroGradient;
    }
}
"""
    return text


def calculated_p() -> str:
    return header("volScalarField", "p") + f"""
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform {P0:.15g};

boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    ".*"
    {{
        type            calculated;
        value           uniform {P0:.15g};
    }}
}}
"""


def cht_schemes(div: str) -> str:
    conv = {"linear": "bounded Gauss linear", "linearUpwind": "bounded Gauss linearUpwind grad(h)"}[div]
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
    div(phi,h)      {conv};
    div(phi,K)      Gauss linear;
    div(phi,U)      bounded Gauss linear;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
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


CHT_SOLUTION = """
solvers
{
    "(h|U)"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-14;
        relTol          1e-4;
        maxIter         5000;
    }
    "(p_rgh|rho)"
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-12;
        relTol          0.01;
    }
}

SIMPLE
{
    frozenFlow      true;
    momentumPredictor false;
    nNonOrthogonalCorrectors 0;
}
"""

# With a relaxation entry, even of 1, OpenFOAM makes the matrix diagonally dominant and moves the rest to the
# right-hand side with the previous iterate. For linearUpwind that changes nothing (its implicit part is
# upwind); for central convection at cell Peclet numbers above 2 it turns the linear problem into a slowly
# converging iteration, so the central runs carry no relaxation entry.
RELAX_H = """
relaxationFactors
{
    equations
    {
        h               1;
    }
}
"""

EMPTY_SCHEMES = """
ddtSchemes
{
}
gradSchemes
{
}
divSchemes
{
}
laplacianSchemes
{
}
interpolationSchemes
{
}
snGradSchemes
{
}
"""


def region_files(target: Path, region: str, thermo: str, div: str, fluid: bool) -> None:
    (target / "system" / region).mkdir(parents=True, exist_ok=True)
    (target / "constant" / region).mkdir(parents=True, exist_ok=True)
    (target / "0" / region).mkdir(parents=True, exist_ok=True)
    (target / "system" / region / "fvSchemes").write_text(cht_schemes(div))
    (target / "system" / region / "fvSolution").write_text(
        header("dictionary", "fvSolution") + CHT_SOLUTION + (RELAX_H if div == "linearUpwind" else ""))
    (target / "constant" / region / "thermophysicalProperties").write_text(thermo)
    (target / "constant" / region / "radiationProperties").write_text(
        header("dictionary", "radiationProperties") + "\nradiation       off;\nradiationModel  none;\n")
    if fluid:
        (target / "constant" / region / "turbulenceProperties").write_text(
            header("dictionary", "turbulenceProperties") + "\nsimulationType  laminar;\n")


def cht_common(target: Path, regions: dict, iters: int) -> None:
    for sub in ("0", "constant", "system"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    (target / "system" / "controlDict").write_text(control("chtMultiRegionSimpleFoam", iters, 10))
    (target / "system" / "fvSchemes").write_text(header("dictionary", "fvSchemes") + EMPTY_SCHEMES)
    (target / "system" / "fvSolution").write_text(
        header("dictionary", "fvSolution") + "\nPIMPLE\n{\n    nOuterCorrectors 1;\n}\n")
    (target / "constant" / "g").write_text(
        header("uniformDimensionedVectorField", "g") + "\ndimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 0);\n")
    (target / "constant" / "regionProperties").write_text(
        header("dictionary", "regionProperties") + "\nregions\n(\n"
        + f"    fluid ({' '.join(regions['fluid'])})\n    solid ({' '.join(regions['solid'])})\n);\n")


def fixed_t(value: float) -> str:
    return f"        type            fixedValue;\n        value           uniform {value};"


ZERO_GRADIENT = "        type            zeroGradient;"


def write_cht(target: Path, n: int, re: float, k: str, div: str, iters: int) -> None:
    """``k``: the conductivity ratio, or "inf" for the non-conjugate limit (no slab)."""
    conjugate = k != "inf"
    cht_common(target, {"fluid": ["fluid"], "solid": ["solid"] if conjugate else []}, iters)
    region_files(target, "fluid", fluid_thermo(re), div, fluid=True)
    (target / "system" / "fluid" / "blockMeshDict").write_text(fluid_mesh(n, "mapped" if conjugate else "wall"))
    others = {"inlet": fixed_t(T_IN), '"(outlet|step|top)"': ZERO_GRADIENT}
    (target / "0" / "fluid" / "T").write_text(
        fluid_t(coupled("fluidThermo") if conjugate else fixed_t(T_WALL), others))
    (target / "0" / "fluid" / "p_rgh").write_text(scalar_field("p_rgh", "[1 -1 -2 0 0 0 0]", P0, ("outlet",)))
    (target / "0" / "fluid" / "p").write_text(calculated_p())
    # 0/fluid/U and 0/fluid/phi come from the flow case (copied by the job script)
    grading = slab_grading(n)
    if conjugate:
        region_files(target, "solid", solid_thermo(float(k) * kappa_fluid(re)), div, fluid=False)
        (target / "system" / "solid" / "blockMeshDict").write_text(
            box_mesh(LENGTH, -0.5 - SLAB, -0.5, int(round(LENGTH * n)), n, grading,
                     ("bottom", "wall"), ("interface", "mapped"), "fluid"))
        solid_others = {"bottom": fixed_t(T_WALL), '"(left|right)"': ZERO_GRADIENT}
        (target / "0" / "solid" / "T").write_text(
            fluid_t(coupled("solidThermo"), solid_others).replace(f"uniform {T_IN};", f"uniform {T_WALL};", 1))
        (target / "0" / "solid" / "p").write_text(calculated_p())
    (target / "case.txt").write_text(
        f"kind=cht n={n} re={re:g} k={k} div={div} iters={iters} pr={PR} slab={SLAB:g} "
        f"slab_grading={grading:.15g} cp={CP:g} t_in={T_IN:g} t_wall={T_WALL:g}\n")


# ---------------------------------------------------------------- the two-layer check

def write_layer(target: Path, k: float, iters: int, flow: str) -> None:
    """Unit square: solid -0.5 <= y <= 0, fluid 0 <= y <= 0.5 with u = 2 y, theta 1 below, 0 above."""
    re, nx, nf, ns = 100.0, LAYER["nx"], LAYER["ny_fluid"], LAYER["ny_solid"]
    cht_common(target, {"fluid": ["fluid"], "solid": ["solid"]}, iters)
    region_files(target, "fluid", fluid_thermo(re), "linear", fluid=True)
    region_files(target, "solid", solid_thermo(k * kappa_fluid(re)), "linear", fluid=False)
    (target / "system" / "fluid" / "blockMeshDict").write_text(
        box_mesh(1.0, 0.0, 0.5, nx, nf, 1.0, ("interface", "mapped"), ("top", "wall"), "solid"))
    (target / "system" / "solid" / "blockMeshDict").write_text(
        box_mesh(1.0, -0.5, 0.0, nx, ns, LAYER["ratio_solid"], ("bottom", "wall"), ("interface", "mapped"), "fluid"))
    dy = 0.5 / nf
    speed = 2.0 if flow == "couette" else 0.0
    cells = "\n".join(f"({speed * (j + 0.5) * dy:.15g} 0 0)" for j in range(nf) for _ in range(nx))
    faces = "\n".join(f"({speed * (j + 0.5) * dy:.15g} 0 0)" for j in range(nf))
    (target / "0" / "fluid" / "U").write_text(header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   nonuniform List<vector>
{nx * nf}
(
{cells}
)
;

boundaryField
{{
    left
    {{
        type            fixedValue;
        value           nonuniform List<vector>
{nf}
(
{faces}
)
;
    }}
    right
    {{
        type            zeroGradient;
    }}
    top
    {{
        type            fixedValue;
        value           uniform ({0.5 * speed:g} 0 0);
    }}
    interface
    {{
        type            noSlip;
    }}
    frontAndBack
    {{
        type            empty;
    }}
}}
""")
    (target / "0" / "fluid" / "T").write_text(
        fluid_t(coupled("fluidThermo"), {"top": fixed_t(T_IN), '"(left|right)"': ZERO_GRADIENT}))
    (target / "0" / "fluid" / "p_rgh").write_text(scalar_field("p_rgh", "[1 -1 -2 0 0 0 0]", P0, ("right",)))
    (target / "0" / "fluid" / "p").write_text(calculated_p())
    (target / "0" / "solid" / "T").write_text(
        fluid_t(coupled("solidThermo"), {"bottom": fixed_t(T_WALL), '"(left|right)"': ZERO_GRADIENT}))
    (target / "0" / "solid" / "p").write_text(calculated_p())
    (target / "case.txt").write_text(
        f"kind=layer k={k:g} flow={flow} nx={nx} ny_fluid={nf} ny_solid={ns} ratio_solid={LAYER['ratio_solid']} iters={iters} "
        f"cp={CP:g} t_in={T_IN:g} t_wall={T_WALL:g}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="kind", required=True)
    flow = sub.add_parser("flow")
    flow.add_argument("target", type=Path)
    flow.add_argument("--n", type=int, required=True)
    flow.add_argument("--re", type=float, default=800.0)
    flow.add_argument("--div", choices=("linear", "linearUpwind"), default="linear")
    flow.add_argument("--iters", type=int, default=20000)
    flow.add_argument("--np", type=int, default=1, dest="np_")
    flow.add_argument("--relax", type=float, default=0.9)
    cht = sub.add_parser("cht")
    cht.add_argument("target", type=Path)
    cht.add_argument("--n", type=int, required=True)
    cht.add_argument("--k", required=True)
    cht.add_argument("--re", type=float, default=800.0)
    cht.add_argument("--div", choices=("linear", "linearUpwind"), default="linear")
    cht.add_argument("--iters", type=int, default=40)
    layer = sub.add_parser("layer")
    layer.add_argument("target", type=Path)
    layer.add_argument("--k", type=float, required=True)
    layer.add_argument("--iters", type=int, default=20000)
    layer.add_argument("--flow", choices=("couette", "rest"), default="couette")
    args = parser.parse_args()
    if args.kind == "flow":
        if args.n % 2:
            parser.error("--n must be even (the inlet is half the channel height)")
        write_flow(args.target, args.n, args.re, args.div, args.iters, args.np_, args.relax)
    elif args.kind == "cht":
        write_cht(args.target, args.n, args.re, args.k, args.div, args.iters)
    else:
        write_layer(args.target, args.k, args.iters, args.flow)
    print(f"{args.target}: {(args.target / 'case.txt').read_text().strip()}")


if __name__ == "__main__":
    main()
