#!/usr/bin/env python3
"""OpenFOAM cases of H5, the cold-plate section with a hot spot.

Model (the same as ``fluidcraft.cases.heat.coldplate_hotspot_3d``): a copper plate 10 mm long (x, the flow) and 4 mm wide (z), base 0.5 mm
thick (y in [0, 0.5] mm), four channels 0.5 mm wide and 1.0 mm deep at a pitch of 1 mm (z in [0.25, 0.75] mm and
so on), half fins of 0.25 mm at the plate edges, an adiabatic no-slip cover at y = 1.5 mm (the channel tops and
the fin tops). Uniform inflow at Re 500 (hydraulic diameter 0.667 mm) and 15 C in every channel, outlets at fixed
pressure; the solid's ends and sides adiabatic. Heat flux into the base bottom: 50 W/cm^2, and 300 W/cm^2 on the
hot spot x in [4, 6] mm, z in [2.25, 3.75] mm (its own patch ``bottomHot``). Water at 20 C and copper, constant
properties (H4's). Coordinates in metres.

Blocks on the lattice x in {0, 4, 6, 10} mm, y in {0, 0.5, 1.5} mm, z at every channel and fin edge; the hot-spot
edges are block edges, so its heat is exact. Two kinds of case, as ``../coldplate/make_case.py``:

``flow``  simpleFoam (SIMPLEC, laminar, steady) on the fluid region alone (nu = mu / rho).
``cht``   chtMultiRegionSimpleFoam, regions ``fluid`` and ``solid``, the flow frozen (U and phi copied from the
          ``flow`` case of the same level by the job).

Usage:
    make_case.py flow <dir> --level L [--iters I] [--np P]
    make_case.py cht  <dir> --level L [--iters I] [--np P] [--hsolver S]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coldplate"))
import make_case as cp  # noqa: E402

MM = 1e-3
LENGTH, WIDTH = 10 * MM, 4 * MM
BASE, CHAN_H, CHAN_W, PITCH, N_CH = 0.5 * MM, 1.0 * MM, 0.5 * MM, 1.0 * MM, 4
HOT_X, HOT_Z = (4 * MM, 6 * MM), (2.25 * MM, 3.75 * MM)
Q_BG, Q_HOT = 50e4, 300e4
RHO, MU, CP, K_WATER, K_CU = cp.RHO, cp.MU, cp.CP, cp.K_WATER, cp.K_CU
RE = 500.0
D_H = 2 * CHAN_W * CHAN_H / (CHAN_W + CHAN_H)
U_IN = RE * MU / (RHO * D_H)
T_IN = cp.T_IN
XS = [0.0, HOT_X[0], HOT_X[1], LENGTH]
YS = [0.0, BASE, BASE + CHAN_H]
ZS = [0.0] + [e for i in range(N_CH) for e in (0.25 * MM + i * PITCH, 0.75 * MM + i * PITCH)] + [WIDTH]
CHAN_K = (1, 3, 5, 7)                       # z blocks of the channels; the others are fins
HOT_K = (5, 6, 7)                           # z blocks under the hot spot (with x block 1)
BASE_COUNTS = {"x": (32, 16, 32), "chan_z": 8, "fin_z": 8, "half_z": 4, "chan_y": 16, "base_y": 8}
G_CHAN, G_FIN, G_BASE = 3.0, 4.0, 3.0


def counts(level: int) -> dict:
    f = 2 ** level
    n = {k: (tuple(c * f for c in v) if isinstance(v, tuple) else v * f) for k, v in BASE_COUNTS.items()}
    return n


def z_block(k: int, n: dict) -> tuple[int, str]:
    if k in CHAN_K:
        return n["chan_z"], cp.sym(G_CHAN)
    if k == 0:
        return n["half_z"], f"{1.0 / G_FIN:.15g}"          # finer towards the channel at z = 0.25 mm
    if k == len(ZS) - 2:
        return n["half_z"], f"{G_FIN:.15g}"
    return n["fin_z"], cp.sym(G_FIN)


class Lattice:
    """Hex blocks on the lattice XS x YS x ZS; only the vertices of listed blocks are written."""

    def __init__(self):
        self.index, self.vertices, self.blocks = {}, [], []

    def v(self, i, j, k) -> int:
        key = (i, j, k)
        if key not in self.index:
            self.index[key] = len(self.vertices)
            self.vertices.append((XS[i], YS[j], ZS[k]))
        return self.index[key]

    def hex(self, i, j, k, cells, grading) -> None:
        v = [self.v(i, j, k), self.v(i + 1, j, k), self.v(i + 1, j + 1, k), self.v(i, j + 1, k),
             self.v(i, j, k + 1), self.v(i + 1, j, k + 1), self.v(i + 1, j + 1, k + 1), self.v(i, j + 1, k + 1)]
        self.blocks.append((v, cells, grading))

    def fx(self, i, j, k) -> str:       # the face x = XS[i] of the blocks (., j, k)
        return f"({self.v(i, j, k)} {self.v(i, j + 1, k)} {self.v(i, j + 1, k + 1)} {self.v(i, j, k + 1)})"

    def fy(self, j, i, k) -> str:       # the face y = YS[j] of the blocks (i, ., k)
        return f"({self.v(i, j, k)} {self.v(i, j, k + 1)} {self.v(i + 1, j, k + 1)} {self.v(i + 1, j, k)})"

    def fz(self, k, i, j) -> str:       # the face z = ZS[k] of the blocks (i, j, .)
        return f"({self.v(i, j, k)} {self.v(i + 1, j, k)} {self.v(i + 1, j + 1, k)} {self.v(i, j + 1, k)})"

    def text(self, patches: list) -> str:
        lines = [cp.header("dictionary", "blockMeshDict"), "scale 1;", ""]
        body = ["blocks", "("]
        for v, cells, grading in self.blocks:
            body.append(f"    hex ({' '.join(map(str, v))}) ({cells[0]} {cells[1]} {cells[2]}) "
                        f"simpleGrading ({grading[0]} {grading[1]} {grading[2]})")
        body += [");", "", "edges", "(", ");", "", "boundary", "("]
        for name, kind, faces, extra in patches:
            body += [f"    {name}", "    {", f"        type {kind};"] + ([extra] if extra else []) \
                + ["        faces", "        ("] + [f"            {f}" for f in faces] + ["        );", "    }"]
        body += [");", ""]
        verts = ["vertices", "("] + [f"    {cp.fmt(p)}" for p in self.vertices] + [");", ""]
        return "\n".join(lines + verts + body)


def fluid_mesh(level: int, coupled: bool) -> str:
    n = counts(level)
    b = Lattice()
    for i in range(3):
        for k in CHAN_K:
            nz, gz = z_block(k, n)
            b.hex(i, 1, k, (n["x"][i], n["chan_y"], nz), ("1", cp.sym(G_CHAN), gz))
    wall = [b.fy(1, i, k) for i in range(3) for k in CHAN_K] + \
        [b.fz(kk, i, 1) for i in range(3) for k in CHAN_K for kk in (k, k + 1)]
    patches = [("inlet", "patch", [b.fx(0, 1, k) for k in CHAN_K], "")]
    patches += [(f"outlet{c + 1}", "patch", [b.fx(3, 1, k)], "") for c, k in enumerate(CHAN_K)]
    patches += [("top", "wall", [b.fy(2, i, k) for i in range(3) for k in CHAN_K], ""),
                ("interface", "mappedWall" if coupled else "wall", wall, cp.mapped("solid") if coupled else "")]
    return b.text(patches)


def solid_blocks() -> list:
    return [(i, 0, k) for i in range(3) for k in range(len(ZS) - 1)] + \
        [(i, 1, k) for i in range(3) for k in range(len(ZS) - 1) if k not in CHAN_K]


def solid_mesh(level: int) -> str:
    n = counts(level)
    b = Lattice()
    blocks = solid_blocks()
    for i, j, k in blocks:
        nz, gz = z_block(k, n)
        ny, gy = (n["base_y"], f"{1.0 / G_BASE:.15g}") if j == 0 else (n["chan_y"], cp.sym(G_CHAN))
        b.hex(i, j, k, (n["x"][i], ny, nz), ("1", gy, gz))
    kz = len(ZS) - 1
    hot = [b.fy(0, 1, k) for k in HOT_K]
    bottom = [b.fy(0, i, k) for i in range(3) for k in range(kz) if not (i == 1 and k in HOT_K)]
    interface = [b.fy(1, i, k) for i in range(3) for k in CHAN_K] + \
        [b.fz(kk, i, 1) for i in range(3) for k in CHAN_K for kk in (k, k + 1)]
    patches = [("bottom", "wall", bottom, ""), ("bottomHot", "wall", hot, ""),
               ("interface", "mappedWall", interface, cp.mapped("fluid")),
               ("finTop", "wall", [b.fy(2, i, k) for i, j, k in blocks if j == 1], ""),
               ("ends", "wall", [b.fx(0, j, k) for i, j, k in blocks if i == 0]
                + [b.fx(3, j, k) for i, j, k in blocks if i == 2], ""),
               ("sides", "wall", [b.fz(0, i, j) for i, j, k in blocks if k == 0]
                + [b.fz(kz, i, j) for i, j, k in blocks if k == kz - 1], "")]
    return b.text(patches)


def cells(level: int) -> tuple[int, int]:
    n = counts(level)
    nx = sum(n["x"])
    zf = sum(z_block(k, n)[0] for k in CHAN_K)
    zs = sum(z_block(k, n)[0] for k in range(len(ZS) - 1) if k not in CHAN_K)
    return nx * zf * n["chan_y"], nx * ((zf + zs) * n["base_y"] + zs * n["chan_y"])


def _fo(name: str, region: str, patch: str, op: str, field: str, extra: str = "", every: int = 1) -> str:
    reg = f"\n        region          {region};" if region else ""
    return f"""    {name}
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);{reg}
        writeControl    timeStep;
        writeInterval   {every};
        writeFields     false;
        log             false;
        regionType      patch;
        name            {patch};
        operation       {op};{extra}
        fields          ({field});
    }}
"""


FLOW_FUNCTIONS = "functions\n{\n" + _fo("inletP", "", "inlet", "areaAverage", "p", every=50) + "".join(
    _fo(f"flux{c}", "", f"outlet{c}", "sum", "phi", every=50) for c in range(1, N_CH + 1)) + "}\n"


def write_flow(target: Path, level: int, iters: int, np_: int) -> None:
    """The flow case of ``../coldplate`` with this mesh and these conditions."""
    cp.write_flow(target, 0, iters, np_)       # dictionaries; mesh, fields and case.txt replaced below
    (target / "system" / "blockMeshDict").write_text(fluid_mesh(level, coupled=False))
    (target / "system" / "controlDict").write_text(cp.control("simpleFoam", iters, 500, FLOW_FUNCTIONS))
    (target / "0" / "U").write_text(cp.header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({U_IN:.15g} 0 0);
boundaryField
{{
    inlet       {{ type fixedValue; value uniform ({U_IN:.15g} 0 0); }}
    "outlet.*"  {{ type zeroGradient; }}
    "(top|interface)" {{ type noSlip; }}
}}
""")
    (target / "0" / "p").write_text(cp.header("volScalarField", "p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    "outlet.*"  { type fixedValue; value uniform 0; }
    "(inlet|top|interface)" { type zeroGradient; }
}
""")
    nf, ns = cells(level)
    (target / "case.txt").write_text(
        f"kind=flow level={level} cells={nf} iters={iters} np={np_} u_in={U_IN:.15g} nu={MU / RHO:.15g} "
        f"rho={RHO} re={RE:g} d_h={D_H:.15g}\n")


CHT_FUNCTIONS = "functions\n{\n" + "".join(
    _fo(f"outletBulk{c}", "fluid", f"outlet{c}", "weightedAverage", "T", "\n        weightField     phi;")
    for c in range(1, N_CH + 1)) + "".join(
    _fo(name, "solid", patch, op, "T") for name, patch, op in
    (("hotMean", "bottomHot", "areaAverage"), ("hotMax", "bottomHot", "max"), ("bgMean", "bottom", "areaAverage"),
     ("bgMax", "bottom", "max"))) + "}\n"


def write_cht(target: Path, level: int, iters: int, np_: int, hsolver: str = "gamgalg") -> None:
    cp.write_cht(target, 0, "trunc", iters, np_, hsolver, True)   # dictionaries; replaced below where they differ
    (target / "system" / "controlDict").write_text(cp.control("chtMultiRegionSimpleFoam", iters, 10, CHT_FUNCTIONS))
    (target / "system" / "fluid" / "blockMeshDict").write_text(fluid_mesh(level, coupled=True))
    (target / "system" / "solid" / "blockMeshDict").write_text(solid_mesh(level))
    zg = "type zeroGradient;"
    calc = f"type calculated; value uniform {cp.P0:.15g};"
    (target / "0" / "fluid" / "T").write_text(cp.field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"uniform {T_IN}", {
        "inlet": f"type fixedValue; value uniform {T_IN};", '"(outlet.*|top)"': zg,
        "interface": cp.coupled_t("fluidThermo", True)}))
    (target / "0" / "fluid" / "p_rgh").write_text(cp.field("volScalarField", "p_rgh", "[1 -1 -2 0 0 0 0]",
                                                           f"uniform {cp.P0:.15g}", {
        '"outlet.*"': f"type fixedValue; value uniform {cp.P0:.15g};", '"(inlet|top|interface)"': zg}))
    (target / "0" / "fluid" / "p").write_text(cp.field("volScalarField", "p", "[1 -1 -2 0 0 0 0]",
                                                       f"uniform {cp.P0:.15g}", {'".*"': calc}))
    flux = "type externalWallHeatFluxTemperature; mode flux; q uniform {q:.15g}; kappaMethod solidThermo; " \
           f"value uniform {T_IN};"
    (target / "0" / "solid" / "T").write_text(cp.field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"uniform {T_IN}", {
        "bottom": flux.format(q=Q_BG), "bottomHot": flux.format(q=Q_HOT),
        "interface": cp.coupled_t("solidThermo", True), '"(finTop|ends|sides)"': zg}))
    (target / "0" / "solid" / "p").write_text(cp.field("volScalarField", "p", "[1 -1 -2 0 0 0 0]",
                                                       f"uniform {cp.P0:.15g}", {'".*"': calc}))
    nf, ns = cells(level)
    (target / "case.txt").write_text(
        f"kind=cht level={level} fluid_cells={nf} solid_cells={ns} iters={iters} np={np_} q_bg={Q_BG:.15g} "
        f"q_hot={Q_HOT:.15g} t_in={T_IN} u_in={U_IN:.15g} hsolver={hsolver}\n")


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
    cht.add_argument("--iters", type=int, default=60)
    cht.add_argument("--np", type=int, default=1, dest="np_")
    cht.add_argument("--hsolver", choices=tuple(cp.H_SOLVERS), default="gamgalg")
    args = parser.parse_args()
    if args.kind == "flow":
        write_flow(args.target, args.level, args.iters, args.np_)
    else:
        write_cht(args.target, args.level, args.iters, args.np_, args.hsolver)
    print(f"{args.target}: {(args.target / 'case.txt').read_text().strip()}")


if __name__ == "__main__":
    main()
