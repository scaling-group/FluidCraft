#!/usr/bin/env python3
"""OpenFOAM cases of one channel of the Qu & Mudawar (2002a) copper microchannel heat sink.

Model: unit cell 467 um wide (copper half-rib 118 | water
231 | copper half-rib 118), cyclic in z; copper base below the channel (629.8 um, or the full
5637 um), channel 713 um deep with an adiabatic no-slip cover on top; L = 44.83 mm; uniform
inflow at Re 890 and 15 C, outlet at fixed pressure; uniform heat flux into the bottom of the base.
Coordinates in metres, y = 0 at the channel bottom (base bottom at y = -t_b).

Two kinds of case:

``flow``  simpleFoam (SIMPLEC, laminar, steady) on the fluid region alone (nu = mu / rho).
``cht``   chtMultiRegionSimpleFoam, regions ``fluid`` and ``solid``, flow frozen: the job copies
          U and phi of the ``flow`` case of the same level into 0/fluid. Fluid properties
          rho = 1, cp = rho cp (water), mu = nu, Pr = mu cp / k, so kappa = k and the face flux is
          the volume flux of the flow case.

Usage:
    make_case.py flow <dir> --level L [--iters I] [--np P]
    make_case.py cht  <dir> --level L --base trunc|full [--iters I] [--np P]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

UM = 1e-6
RIB, CHAN_W, CHAN_H = 118 * UM, 231 * UM, 713 * UM
WIDTH = 2 * RIB + CHAN_W
LENGTH = 44.83e-3
BASE = {"trunc": 629.8 * UM, "full": 5637 * UM}
TC_HEIGHT = 3175 * UM                      # thermocouple plane above the bottom of the full base
RHO, MU, CP, K_WATER, K_CU = 998.2, 1.002e-3, 4182.0, 0.598, 401.0
RE = 890.0
D_H = 4 * CHAN_W * CHAN_H / (2 * (CHAN_W + CHAN_H))
U_IN = RE * MU / (RHO * D_H)
POWER, CHANNELS, HEATED_LENGTH = 448.0, 21, 44.764e-3
Q_FLUX = POWER / (CHANNELS * WIDTH * HEATED_LENGTH)
T_IN = 288.15
P0 = 1.0e5
STATIONS = (5.0e-3, 16.588e-3, 28.176e-3, 39.764e-3)
BASE_COUNTS = {"nx": 96, "nf": 10, "nr": 4, "nc": 24, "nb": 8}
G_CHAN = 3.0        # first/middle cell ratio per half of the channel (z and y)
G_RIB = 4.0         # rib: outer / interface cell
G_BASE = 12.0       # base top block: bottom / top cell
G_X = 4.0           # last / first cell along x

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
    return {k: v * 2 ** level for k, v in BASE_COUNTS.items()}


def deep_counts(level: int) -> tuple[int, int]:
    """Cells of the full base below the truncation plane: [-2462, -629.8] um and [-5637, -2462] um."""
    nb = counts(level)["nb"]
    return nb * 6 // 8, nb


def sym(g: float) -> str:
    return f"((0.5 0.5 {g:.15g}) (0.5 0.5 {1.0 / g:.15g}))"


# ---------------------------------------------------------------- meshes

def fmt(p) -> str:
    return "(" + " ".join(f"{c:.12g}" for c in p) + ")"


class Blocks:
    """Hex blocks on a lattice x in xs, y in ys, z in zs (only the vertices of listed blocks are written)."""

    def __init__(self, xs, ys, zs):
        self.xs, self.ys, self.zs = xs, ys, zs
        self.index, self.vertices, self.blocks = {}, [], []

    def v(self, i, j, k) -> int:
        key = (i, j, k)
        if key not in self.index:
            self.index[key] = len(self.vertices)
            self.vertices.append((self.xs[i], self.ys[j], self.zs[k]))
        return self.index[key]

    def hex(self, j, k, cells, grading) -> None:
        """Block between y-lattice j, j+1 and z-lattice k, k+1 over the full length."""
        v = [self.v(0, j, k), self.v(1, j, k), self.v(1, j + 1, k), self.v(0, j + 1, k),
             self.v(0, j, k + 1), self.v(1, j, k + 1), self.v(1, j + 1, k + 1), self.v(0, j + 1, k + 1)]
        self.blocks.append((v, cells, grading))

    def face_x(self, i, j, k) -> str:            # face x = xs[i] of block (j, k)
        return f"({self.v(i, j, k)} {self.v(i, j + 1, k)} {self.v(i, j + 1, k + 1)} {self.v(i, j, k + 1)})"

    def face_y(self, j, k) -> str:               # face y = ys[j] between z-lattice k, k+1
        return f"({self.v(0, j, k)} {self.v(0, j, k + 1)} {self.v(1, j, k + 1)} {self.v(1, j, k)})"

    def face_z(self, j, k) -> str:               # face z = zs[k] between y-lattice j, j+1
        return f"({self.v(0, j, k)} {self.v(1, j, k)} {self.v(1, j + 1, k)} {self.v(0, j + 1, k)})"

    def text(self, patches: list) -> str:
        lines = [header("dictionary", "blockMeshDict"), "scale 1;", "", "blocks", "("]
        for v, cells, grading in self.blocks:
            lines.append(f"    hex ({' '.join(map(str, v))}) ({cells[0]} {cells[1]} {cells[2]}) "
                         f"simpleGrading ({grading[0]} {grading[1]} {grading[2]})")
        lines += [");", "", "edges", "(", ");", "", "boundary", "("]
        for name, kind, faces, extra in patches:
            lines += [f"    {name}", "    {", f"        type {kind};"] + ([extra] if extra else []) \
                + ["        faces", "        ("] + [f"            {f}" for f in faces] + ["        );", "    }"]
        lines += [");", ""]
        verts = ["vertices", "("] + [f"    {fmt(p)}" for p in self.vertices] + [");", ""]
        return "\n".join(lines[:3] + verts + lines[3:])


def mapped(region: str) -> str:
    return (f"        sampleMode nearestPatchFace;\n        sampleRegion {region};\n"
            "        samplePatch interface;")


def fluid_mesh(level: int, coupled: bool) -> str:
    n = counts(level)
    b = Blocks([0.0, LENGTH], [0.0, CHAN_H], [RIB, RIB + CHAN_W])
    b.hex(0, 0, (n["nx"], n["nc"], n["nf"]), (G_X, sym(G_CHAN), sym(G_CHAN)))
    wall = [b.face_y(0, 0), b.face_z(0, 0), b.face_z(0, 1)]
    patches = [("inlet", "patch", [b.face_x(0, 0, 0)], ""),
               ("outlet", "patch", [b.face_x(1, 0, 0)], ""),
               ("top", "wall", [b.face_y(1, 0)], ""),
               ("interface", "mappedWall" if coupled else "wall", wall, mapped("solid") if coupled else "")]
    return b.text(patches)


def solid_mesh(level: int, base: str) -> str:
    n = counts(level)
    zs = [0.0, RIB, RIB + CHAN_W, WIDTH]
    tb = BASE[base]
    trunc = BASE["trunc"]
    ys = ([-tb, -(tb - TC_HEIGHT), -trunc] if base == "full" else [-trunc]) + [0.0, CHAN_H]
    b = Blocks([0.0, LENGTH], ys, zs)
    zcells = [n["nr"], n["nf"], n["nr"]]
    zgrad = [f"{1.0 / G_RIB:.15g}", sym(G_CHAN), f"{G_RIB:.15g}"]
    top_base = len(ys) - 3                       # y-lattice index of the block [-629.8, 0] um
    layers = []
    if base == "full":
        deep_a, deep_b = deep_counts(level)
        layers += [(0, deep_b, "1"), (1, deep_a, "1")]
    layers.append((top_base, n["nb"], f"{1.0 / G_BASE:.15g}"))
    for j, ny, gy in layers:
        for k in range(3):
            b.hex(j, k, (n["nx"], ny, zcells[k]), (G_X, gy, zgrad[k]))
    rib = top_base + 1
    for k in (0, 2):
        b.hex(rib, k, (n["nx"], n["nc"], zcells[k]), (G_X, sym(G_CHAN), zgrad[k]))
    blocks_jk = [(j, k) for j, _, _ in layers for k in range(3)] + [(rib, 0), (rib, 2)]
    left = [b.face_z(j, 0) for j, k in blocks_jk if k == 0]
    right = [b.face_z(j, 3) for j, k in blocks_jk if k == 2]
    patches = [
        ("bottom", "wall", [b.face_y(0, k) for k in range(3)], ""),
        ("interface", "mappedWall", [b.face_y(rib, 1), b.face_z(rib, 1), b.face_z(rib, 2)], mapped("fluid")),
        ("ribTop", "wall", [b.face_y(rib + 1, 0), b.face_y(rib + 1, 2)], ""),
        ("ends", "wall", [b.face_x(i, j, k) for i in (0, 1) for j, k in blocks_jk], ""),
        ("periodicLeft", "cyclic", left, "        neighbourPatch periodicRight;\n        transform translational;\n"
                                          f"        separationVector (0 0 {WIDTH:.12g});"),
        ("periodicRight", "cyclic", right, "        neighbourPatch periodicLeft;\n        transform translational;\n"
                                           f"        separationVector (0 0 {-WIDTH:.12g});"),
    ]
    return b.text(patches)


def fluid_cells(level: int) -> int:
    n = counts(level)
    return n["nx"] * n["nc"] * n["nf"]


def solid_cells(level: int, base: str) -> int:
    n = counts(level)
    width = 2 * n["nr"] + n["nf"]
    ny = n["nb"] + (sum(deep_counts(level)) if base == "full" else 0)
    return n["nx"] * (width * ny + 2 * n["nr"] * n["nc"])


# ---------------------------------------------------------------- shared dictionaries

def control(application: str, iters: int, interval: int, functions: str = "") -> str:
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
{functions}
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


# ---------------------------------------------------------------- flow

FLOW_FUNCTIONS = """
functions
{
    inletP
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   50;
        writeFields     false;
        log             false;
        regionType      patch;
        name            inlet;
        operation       areaAverage;
        fields          (p);
    }
    flux
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   50;
        writeFields     false;
        log             false;
        regionType      patch;
        name            outlet;
        operation       sum;
        fields          (phi);
    }
}
"""


def write_flow(target: Path, level: int, iters: int, np_: int) -> None:
    for sub in ("0", "constant", "system"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    (target / "system" / "blockMeshDict").write_text(fluid_mesh(level, coupled=False))
    (target / "system" / "controlDict").write_text(control("simpleFoam", iters, 500, FLOW_FUNCTIONS))
    (target / "system" / "fvSchemes").write_text(header("dictionary", "fvSchemes") + """
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
""")
    (target / "system" / "fvSolution").write_text(header("dictionary", "fvSolution") + """
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-12;
        relTol          0.01;
        maxIter         200;
    }
    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-12;
        relTol          0.01;
        maxIter         200;
    }
}

SIMPLE
{
    consistent      yes;
    nNonOrthogonalCorrectors 0;
    residualControl
    {
        p               1e-7;
        U               1e-7;
    }
}

relaxationFactors
{
    fields      { p 0.9; }
    equations   { U 0.9; }
}
""")
    (target / "system" / "decomposeParDict").write_text(decompose(np_))
    (target / "constant" / "transportProperties").write_text(
        header("dictionary", "transportProperties") + f"\ntransportModel  Newtonian;\nnu              {MU / RHO:.15g};\n")
    (target / "constant" / "turbulenceProperties").write_text(
        header("dictionary", "turbulenceProperties") + "\nsimulationType  laminar;\n")
    (target / "0" / "U").write_text(header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({U_IN:.15g} 0 0);
boundaryField
{{
    inlet       {{ type fixedValue; value uniform ({U_IN:.15g} 0 0); }}
    outlet      {{ type zeroGradient; }}
    "(top|interface)" {{ type noSlip; }}
}}
""")
    (target / "0" / "p").write_text(header("volScalarField", "p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    outlet      { type fixedValue; value uniform 0; }
    "(inlet|top|interface)" { type zeroGradient; }
}
""")
    (target / "case.txt").write_text(
        f"kind=flow level={level} cells={fluid_cells(level)} iters={iters} np={np_} u_in={U_IN:.15g} "
        f"nu={MU / RHO:.15g} rho={RHO} re={RE:g} d_h={D_H:.15g}\n")


# ---------------------------------------------------------------- conjugate heat transfer

def fluid_thermo() -> str:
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
    specie          {{ molWeight 18; }}
    equationOfState {{ rho 1; }}
    thermodynamics  {{ Cp {RHO * CP:.15g}; Hf 0; }}
    transport       {{ mu {MU / RHO:.15g}; Pr {MU * CP / K_WATER:.15g}; }}
}}
"""


def solid_thermo() -> str:
    """Copper: kappa 401. rho and cp do not enter the steady solution; they are set equal to the fluid's
    (rho 1, cp = rho cp of water) because the implicit coupling solves for h in both regions at once and
    diverged with h scales differing by 1e4."""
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
    specie          {{ molWeight 63.5; }}
    equationOfState {{ rho 1; }}
    thermodynamics  {{ Cp {RHO * CP:.15g}; Hf 0; }}
    transport       {{ kappa {K_CU}; }}
}}
"""


def coupled_t(method: str, implicit: bool = True) -> str:
    return (f"type compressible::turbulentTemperatureRadCoupledMixed; Tnbr T; kappaMethod {method}; "
            f"qrNbr none; qr none; useImplicit {'true' if implicit else 'false'}; value uniform {T_IN};")


CHT_SCHEMES = """
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,h)      bounded Gauss linearUpwind grad(h);
    div(phi,K)      Gauss linear;
    div(phi,U)      bounded Gauss linear;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
"""

CHT_SOLUTION = """
solvers
{
    "(h|U)"
    {
HSOLVER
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

relaxationFactors
{
    equations { h 1; }
}
"""

CHT_FUNCTIONS = """
functions
{
    outletBulk
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        region          fluid;
        writeControl    timeStep;
        writeInterval   1;
        writeFields     false;
        log             false;
        regionType      patch;
        name            outlet;
        operation       weightedAverage;
        weightField     phi;
        fields          (T);
    }
    bottomMean
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        region          solid;
        writeControl    timeStep;
        writeInterval   1;
        writeFields     false;
        log             false;
        regionType      patch;
        name            bottom;
        operation       areaAverage;
        fields          (T);
    }
}
"""


H_SOLVERS = {
    # levels 0 and 1 converged with this one; on level 2 (full base) it broke down (residual 1e61)
    "pbicgstab": "        solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 1e-4; maxIter 20000;",
    # restarted: at most 1000 iterations per outer iteration, the outer loop carries on
    "pbicgstab2": "        solver PBiCGStab; preconditioner DILU; tolerance 1e-14; relTol 0.05; maxIter 1000;",
    # geometric GAMG cannot agglomerate the assembled (implicit) matrix: "Attempt to cast type
    # lduPrimitiveMeshAssembly to type fvMesh"; usable only with segregated coupling
    "gamg": "        solver GAMG; smoother GaussSeidel; tolerance 1e-14; relTol 1e-4; maxIter 1000;",
    "gamgalg": "        solver GAMG; agglomerator algebraicPair; smoother GaussSeidel; tolerance 1e-14; "
               "relTol 1e-4; maxIter 200;",
}


def region_files(target: Path, region: str, thermo: str, fluid: bool, hsolver: str = "pbicgstab") -> None:
    for sub in ("system", "constant", "0"):
        (target / sub / region).mkdir(parents=True, exist_ok=True)
    (target / "system" / region / "fvSchemes").write_text(header("dictionary", "fvSchemes") + CHT_SCHEMES)
    (target / "system" / region / "fvSolution").write_text(header("dictionary", "fvSolution") + CHT_SOLUTION.replace("HSOLVER", H_SOLVERS[hsolver]))
    (target / "constant" / region / "thermophysicalProperties").write_text(thermo)
    (target / "constant" / region / "radiationProperties").write_text(
        header("dictionary", "radiationProperties") + "\nradiation       off;\nradiationModel  none;\n")
    if fluid:
        (target / "constant" / region / "turbulenceProperties").write_text(
            header("dictionary", "turbulenceProperties") + "\nsimulationType  laminar;\n")


def field(cls: str, name: str, dims: str, internal: str, patches: dict) -> str:
    body = "\n".join(f"    {p:12s} {{ {bc} }}" for p, bc in patches.items())
    return header(cls, name) + f"\ndimensions      {dims};\ninternalField   {internal};\nboundaryField\n{{\n{body}\n}}\n"


def write_cht(target: Path, level: int, base: str, iters: int, np_: int, hsolver: str = "pbicgstab",
              implicit: bool = True) -> None:
    for sub in ("0", "constant", "system"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    (target / "system" / "controlDict").write_text(control("chtMultiRegionSimpleFoam", iters, 10, CHT_FUNCTIONS))
    (target / "system" / "fvSchemes").write_text(header("dictionary", "fvSchemes") + """
ddtSchemes {} gradSchemes {} divSchemes {} laplacianSchemes {} interpolationSchemes {} snGradSchemes {}
""")
    (target / "system" / "fvSolution").write_text(header("dictionary", "fvSolution") + "\nPIMPLE\n{\n    nOuterCorrectors 1;\n}\n")
    (target / "system" / "decomposeParDict").write_text(decompose(np_))
    (target / "constant" / "g").write_text(
        header("uniformDimensionedVectorField", "g") + "\ndimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 0);\n")
    (target / "constant" / "regionProperties").write_text(
        header("dictionary", "regionProperties") + "\nregions\n(\n    fluid (fluid)\n    solid (solid)\n);\n")
    region_files(target, "fluid", fluid_thermo(), fluid=True, hsolver=hsolver)
    region_files(target, "solid", solid_thermo(), fluid=False, hsolver=hsolver)
    for region in ("fluid", "solid"):
        (target / "system" / region / "decomposeParDict").write_text(decompose(np_))
    (target / "system" / "fluid" / "blockMeshDict").write_text(fluid_mesh(level, coupled=True))
    (target / "system" / "solid" / "blockMeshDict").write_text(solid_mesh(level, base))
    zg = "type zeroGradient;"
    calc = f"type calculated; value uniform {P0:.15g};"
    (target / "0" / "fluid" / "T").write_text(field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"uniform {T_IN}", {
        "inlet": f"type fixedValue; value uniform {T_IN};", '"(outlet|top)"': zg,
        "interface": coupled_t("fluidThermo", implicit)}))
    (target / "0" / "fluid" / "p_rgh").write_text(field("volScalarField", "p_rgh", "[1 -1 -2 0 0 0 0]", f"uniform {P0:.15g}", {
        "outlet": f"type fixedValue; value uniform {P0:.15g};", '"(inlet|top|interface)"': zg}))
    (target / "0" / "fluid" / "p").write_text(field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", f"uniform {P0:.15g}",
                                                    {'".*"': calc}))
    (target / "0" / "solid" / "T").write_text(field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"uniform {T_IN}", {
        "bottom": f"type externalWallHeatFluxTemperature; mode flux; q uniform {Q_FLUX:.15g}; "
                  f"kappaMethod solidThermo; value uniform {T_IN};",
        "interface": coupled_t("solidThermo", implicit), '"(ribTop|ends)"': zg, '"periodic.*"': "type cyclic;"}))
    (target / "0" / "solid" / "p").write_text(field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", f"uniform {P0:.15g}",
                                                    {'".*"': calc, '"periodic.*"': "type cyclic;"}))   # later regex wins
    (target / "case.txt").write_text(
        f"kind=cht level={level} base={base} base_thickness={BASE[base]:.15g} fluid_cells={fluid_cells(level)} "
        f"solid_cells={solid_cells(level, base)} iters={iters} np={np_} q_flux={Q_FLUX:.15g} t_in={T_IN} "
        f"u_in={U_IN:.15g} hsolver={hsolver} implicit={int(implicit)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="kind", required=True)
    flow = sub.add_parser("flow")
    flow.add_argument("target", type=Path)
    flow.add_argument("--level", type=int, required=True)
    flow.add_argument("--iters", type=int, default=20000)
    flow.add_argument("--np", type=int, default=1, dest="np_")
    cht = sub.add_parser("cht")
    cht.add_argument("target", type=Path)
    cht.add_argument("--level", type=int, required=True)
    cht.add_argument("--base", choices=("trunc", "full"), required=True)
    cht.add_argument("--iters", type=int, default=60)
    cht.add_argument("--np", type=int, default=1, dest="np_")
    cht.add_argument("--hsolver", choices=tuple(H_SOLVERS), default="pbicgstab")
    cht.add_argument("--implicit", type=int, default=1, help="0: segregated coupling of the regions")
    args = parser.parse_args()
    if args.kind == "flow":
        write_flow(args.target, args.level, args.iters, args.np_)
    else:
        write_cht(args.target, args.level, args.base, args.iters, args.np_, args.hsolver, bool(args.implicit))
    print(f"{args.target}: {(args.target / 'case.txt').read_text().strip()}")


if __name__ == "__main__":
    main()
