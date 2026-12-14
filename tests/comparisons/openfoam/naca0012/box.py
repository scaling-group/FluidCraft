"""The NACA 0012 case of make_case.py in the square box of the fluidcraft set-up (``--far box``).

The same airfoil, wall spacings, wake cut and cells along the wall and away from it as the C-boundary
mesh; only the far field differs. The outer boundary is the square of half width ``BOX_HALF`` =
19.911 c around the quarter-chord point with its sides along and across the free stream (the box of
``fluidcraft.cases.flows.naca0012_2d``; in the airfoil's frame it is turned by the angle of attack):

* inlet (the side ahead): velocity fixed to the free stream, both components;
* top and bottom: slip;
* outlet (the side behind, 19.2 c from the trailing edge): advective condition for the velocity, p = 0.

Blocks: as in make_case.py, but each front block is split in two at the wall point whose normal
points at a corner of the box, so that every block face of the outer boundary lies on one side.
The points on the outer sides sit where the wall normals of the front blocks meet them; behind the
thickest section the grid lines run straight across the chord line, as in the C-boundary mesh.
"""

from __future__ import annotations

import math

import make_case as mc

BOX_HALF = 112.0 * 8.0 / 45.0        # half width of fluidcraft's coarsest level (224 cells of 8 c / 45)


def _rot():
    a = math.radians(mc.ALPHA_DEG)
    return math.cos(a), math.sin(a)


def to_section(rx: float, ry: float) -> tuple:
    """Stream-frame coordinates relative to the quarter-chord point -> the airfoil's frame."""
    ca, sa = _rot()
    return 0.25 + rx * ca - ry * sa, rx * sa + ry * ca


def to_stream(x: float, y: float) -> tuple:
    ca, sa = _rot()
    return (x - 0.25) * ca + y * sa, -(x - 0.25) * sa + y * ca


def wall_points(te: str, n: int, ratio: float) -> list:
    """``(position, outward normal, arc length)`` of the points blockMesh puts on the upper front polyline."""
    poly = mc.front_polyline(te)
    seg = [math.dist(a, b) for a, b in zip(poly[:-1], poly[1:])]
    cum = [0.0]
    for s in seg:
        cum.append(cum[-1] + s)
    out = []
    for lam in mc.fractions(n, ratio):
        target = lam * cum[-1]
        k = min(max(j for j in range(len(seg)) if cum[j] <= target + 1e-15), len(seg) - 1)
        w = (target - cum[k]) / seg[k]
        x = poly[k][0] + w * (poly[k + 1][0] - poly[k][0])
        y = poly[k][1] + w * (poly[k + 1][1] - poly[k][1])
        if x < 1e-12:
            normal = (-1.0, 0.0)
        else:
            s = mc.slope(x, te)
            norm = math.hypot(s, 1.0)
            normal = (-s / norm, 1.0 / norm)
        out.append(((x, y), normal, target))
    return out


def split_polyline(te: str, target: float) -> tuple:
    """The upper front polyline cut at the arc length ``target``: (points up to the cut, points from it)."""
    poly = mc.front_polyline(te)
    cum = [0.0]
    for a, b in zip(poly[:-1], poly[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    k = max(j for j in range(len(poly) - 1) if cum[j] <= target + 1e-15)
    w = (target - cum[k]) / (cum[k + 1] - cum[k])
    cut = (poly[k][0] + w * (poly[k + 1][0] - poly[k][0]), poly[k][1] + w * (poly[k + 1][1] - poly[k][1]))
    first = [p for p, c in zip(poly, cum) if c < target - 1e-12] + [cut]
    second = [cut] + [p for p, c in zip(poly, cum) if c > target + 1e-12]
    return first, second


def sections(mu: list) -> list:
    """Multi-section grading that puts the points of an edge at the cumulative fractions ``mu``."""
    n = len(mu) - 1
    k = min(mc.SECTIONS, n)
    bounds = sorted(set(round(n * j / k) for j in range(k + 1)))
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        first, last = mu[a + 1] - mu[a], mu[b] - mu[b - 1]
        out.append((mu[b] - mu[a], b - a, last / first))
    return out


def front(te: str, n: int, ratio: float, upper: bool) -> dict:
    """The split of one front block: the index of the corner point and the gradings of the two outer edges.

    Works in the stream frame. The wall normals of the upper surface meet first the inlet side
    (x = -BOX_HALF), then the top (y = +BOX_HALF); the lower surface is treated by mirroring y in
    the airfoil's frame, where its normals meet the inlet side and then the bottom.
    """
    side = 1.0 if upper else -1.0
    pts = wall_points(te, n, ratio)
    inlet, across = [], []
    for (x, y), (nx, ny), _ in pts:
        px, py = to_stream(x, side * y)
        dx, dy = to_stream(0.25 + nx, side * ny)              # the normal as a direction in the stream frame
        inlet.append(py + (-BOX_HALF - px) * dy / dx if dx < -1e-9 else side * 1e30)
        across.append(px + (side * BOX_HALF - py) * dx / dy if side * dy > 1e-9 else -1e30)
    corner = min(range(1, n), key=lambda i: math.hypot(-BOX_HALF - across[i], 0.0) if abs(inlet[i]) > BOX_HALF
                 else math.hypot(side * BOX_HALF - inlet[i], 0.0))
    # inlet side: from the point ahead of the nose (index 0) to the corner
    y0 = inlet[0]
    mu_in = [(inlet[i] - y0) / (side * BOX_HALF - y0) for i in range(corner + 1)]
    mu_in[0], mu_in[-1] = 0.0, 1.0
    # top or bottom: from the corner to the point across the split
    x1 = across[n]
    mu_ac = [(across[i] + BOX_HALF) / (x1 + BOX_HALF) for i in range(corner, n + 1)]
    mu_ac[0], mu_ac[-1] = 0.0, 1.0
    for mu in (mu_in, mu_ac):
        if any(b <= a for a, b in zip(mu[:-1], mu[1:])):
            raise ValueError("the wall normals do not meet the outer side in order")
    r = ratio ** (1.0 / (n - 1))
    return {"corner": corner, "arc": pts[corner][2], "point": pts[corner][0],
            "inlet": sections(mu_in), "across": sections(mu_ac),
            "wall_nose": r ** (corner - 1) if corner > 1 else 1.0,
            "wall_rest": r ** (n - corner - 1) if n - corner > 1 else 1.0,
            "x_across": x1, "y_ahead": y0}


def block_mesh(level: str, te: str) -> str:
    n = mc.counts(level)
    f = mc.LEVELS[level]
    ca, sa = _rot()
    blunt = te == "blunt"
    t_te = mc.half_thickness(1.0, te) if blunt else 0.0
    y_split = mc.half_thickness(mc.X_SPLIT, te)
    sp = mc.SPACING
    g_front = sp["split"] / sp["nose"]
    g_rear = sp["te"] / sp["split"]
    g_near = sp["near_end"] / sp["te"]
    g_far = sp["far_end"] / sp["near_end"]
    up, low = front(te, n["front"], g_front, True), front(te, n["front"], g_front, False)
    h1 = 0.5 * n["base"] * sp["normal_near_end"] / f if blunt else 0.0
    h2 = 0.5 * n["base"] * sp["normal_far_end"] / f if blunt else 0.0
    te_stream = to_stream(1.0, 0.0)
    wake_far = BOX_HALF - te_stream[0] - mc.WAKE_NEAR
    w1 = (1.0 + mc.WAKE_NEAR * ca, mc.WAKE_NEAR * sa)
    w2 = (1.0 + (mc.WAKE_NEAR + wake_far) * ca, (mc.WAKE_NEAR + wake_far) * sa)
    across = (-sa, ca)                                        # the direction across the stream, in the airfoil's frame

    def above(x0: float, side: float) -> tuple:
        """The point of the top (side = 1) or bottom (-1) straight above or below ``x0`` in the airfoil's frame."""
        return x0, (side * BOX_HALF + (x0 - 0.25) * sa) / ca

    names, coords = [], {}

    def vertex(name, x, y):
        names.append(name)
        coords[name] = (x, y)

    vertex("Tu", 1.0, t_te)
    if blunt:
        vertex("Tl", 1.0, -t_te)
    vertex("Bl", mc.X_SPLIT, -y_split)
    vertex("Cl", low["point"][0], -low["point"][1])
    vertex("A", 0.0, 0.0)
    vertex("Cu", *up["point"])
    vertex("Bu", mc.X_SPLIT, y_split)
    vertex("W1u", w1[0] + h1 * across[0], w1[1] + h1 * across[1])
    vertex("W2u", w2[0] + h2 * across[0], w2[1] + h2 * across[1])
    if blunt:
        vertex("W1l", w1[0] - h1 * across[0], w1[1] - h1 * across[1])
        vertex("W2l", w2[0] - h2 * across[0], w2[1] - h2 * across[1])
    else:
        for lower, upper in (("Tl", "Tu"), ("W1l", "W1u"), ("W2l", "W2u")):
            coords[lower] = coords[upper]
    vertex("FbO", *to_section(BOX_HALF, -BOX_HALF))
    vertex("Fb1", *above(coords["W1l"][0], -1.0))
    vertex("FbT", *above(1.0, -1.0))
    vertex("FbS", *above(mc.X_SPLIT, -1.0))
    vertex("Kb", *to_section(-BOX_HALF, -BOX_HALF))
    vertex("FLE", 0.25 - BOX_HALF / ca, 0.0)
    vertex("Kt", *to_section(-BOX_HALF, BOX_HALF))
    vertex("FtS", *above(mc.X_SPLIT, 1.0))
    vertex("FtT", *above(1.0, 1.0))
    vertex("Ft1", *above(coords["W1u"][0], 1.0))
    vertex("FtO", *to_section(BOX_HALF, BOX_HALF))
    k = len(names)
    index = {name: i for i, name in enumerate(names)}
    if not blunt:
        index.update({"Tl": index["Tu"], "W1l": index["W1u"], "W2l": index["W2u"]})

    def normal_ratio(p, q, first):
        return mc.growth(math.dist(coords[p], coords[q]), n["normal"], first / f)

    wall = sp["wall"]
    g_n = {"W2l": normal_ratio("W2l", "FbO", sp["normal_far_end"]), "W1l": normal_ratio("W1l", "Fb1", sp["normal_near_end"]),
           "Tl": normal_ratio("Tl", "FbT", wall), "Bl": normal_ratio("Bl", "FbS", wall), "Cl": normal_ratio("Cl", "Kb", wall),
           "A": normal_ratio("A", "FLE", wall), "Cu": normal_ratio("Cu", "Kt", wall), "Bu": normal_ratio("Bu", "FtS", wall),
           "Tu": normal_ratio("Tu", "FtT", wall), "W1u": normal_ratio("W1u", "Ft1", sp["normal_near_end"]),
           "W2u": normal_ratio("W2u", "FtO", sp["normal_far_end"])}

    lines = [mc.header("dictionary", "blockMeshDict"), "scale 1;", "", "vertices", "("]
    for z in (0.0, 1.0):
        lines += [f"    ({coords[name][0]:.12g} {coords[name][1]:.12g} {z:g})    // {index[name] + (k if z else 0)} {name}"
                  for name in names]
    lines += [");", "", "blocks", "("]

    def fmt(g):
        return g if isinstance(g, str) else f"{g:.10g}"

    def hex_(v, cells_, along_wall, along_outer, at_start, at_end):
        ids = [index[name] for name in v] + [index[name] + k for name in v]
        grading = [along_wall, along_outer, along_outer, along_wall, at_start, at_end, at_end, at_start,
                   1.0, 1.0, 1.0, 1.0]
        return (f"    hex ({' '.join(str(i) for i in ids)}) ({cells_[0]} {cells_[1]} 1) edgeGrading ("
                + " ".join(fmt(g) for g in grading) + ")")

    nn, nf = n["normal"], n["front"]
    blocks = [
        (("W2l", "W1l", "Fb1", "FbO"), n["far"], 1.0 / g_far, 1.0 / g_far),
        (("W1l", "Tl", "FbT", "Fb1"), n["near"], 1.0 / g_near, 1.0 / g_near),
        (("Tl", "Bl", "FbS", "FbT"), n["rear"], 1.0 / g_rear, 1.0 / g_rear),
        (("Bl", "Cl", "Kb", "FbS"), nf - low["corner"], 1.0 / low["wall_rest"], mc.multi(mc.reverse(low["across"]))),
        (("Cl", "A", "FLE", "Kb"), low["corner"], 1.0 / low["wall_nose"], mc.multi(mc.reverse(low["inlet"]))),
        (("A", "Cu", "Kt", "FLE"), up["corner"], up["wall_nose"], mc.multi(up["inlet"])),
        (("Cu", "Bu", "FtS", "Kt"), nf - up["corner"], up["wall_rest"], mc.multi(up["across"])),
        (("Bu", "Tu", "FtT", "FtS"), n["rear"], g_rear, g_rear),
        (("Tu", "W1u", "Ft1", "FtT"), n["near"], g_near, g_near),
        (("W1u", "W2u", "FtO", "Ft1"), n["far"], g_far, g_far),
    ]
    for v, cells_, g_wall, g_outer in blocks:
        lines.append(hex_(v, (cells_, nn), g_wall, g_outer, g_n[v[0]], g_n[v[1]]))
    extra = []
    if blunt:
        extra = [(("Tl", "W1l", "W1u", "Tu"), n["near"], g_near), (("W1l", "W2l", "W2u", "W1u"), n["far"], g_far)]
        for v, cells_, g in extra:
            lines.append(hex_(v, (cells_, n["base"]), g, g, 1.0, 1.0))
    lines += [");", "", "edges", "("]

    up_nose, up_rest = split_polyline(te, up["arc"])
    low_nose, low_rest = split_polyline(te, low["arc"])
    rear = mc.rear_polyline(te)

    def poly(p, q, pts, z, sign=1.0):
        inner = " ".join(f"({x:.12g} {sign * y:.12g} {z:g})" for x, y in pts[1:-1])
        return f"    polyLine {index[p] + (k if z else 0)} {index[q] + (k if z else 0)} ({inner})"

    for z in (0.0, 1.0):
        lines += [poly("A", "Cu", up_nose, z), poly("Cu", "Bu", up_rest, z), poly("Bu", "Tu", rear, z),
                  poly("A", "Cl", low_nose, z, -1.0), poly("Cl", "Bl", low_rest, z, -1.0), poly("Bl", "Tl", rear, z, -1.0)]
    lines += [");", "", "boundary", "("]

    def side(p, q):
        return f"({index[p]} {index[q]} {index[q] + k} {index[p] + k})"

    def patch(name, kind, faces):
        return [f"    {name}", "    {", f"        type {kind};", "        faces", "        ("] \
            + [f"            {face}" for face in faces] + ["        );", "    }"]

    airfoil = [side("Tl", "Bl"), side("Bl", "Cl"), side("Cl", "A"), side("A", "Cu"), side("Cu", "Bu"), side("Bu", "Tu")]
    outlet = [side("W2l", "FbO"), side("W2u", "FtO")]
    if blunt:
        airfoil.append(side("Tl", "Tu"))
        outlet.append(side("W2l", "W2u"))
    planes = []
    for off in (0, k):
        planes += ["(" + " ".join(str(index[name] + off) for name in v) + ")" for v, *_ in blocks + extra]
    lines += patch("airfoil", "wall", airfoil)
    lines += patch("inlet", "patch", [side("Kb", "FLE"), side("FLE", "Kt")])
    lines += patch("top", "patch", [side("Kt", "FtS"), side("FtS", "FtT"), side("FtT", "Ft1"), side("Ft1", "FtO")])
    lines += patch("bottom", "patch", [side("FbO", "Fb1"), side("Fb1", "FbT"), side("FbT", "FbS"), side("FbS", "Kb")])
    lines += patch("outlet", "patch", outlet)
    lines += patch("frontAndBack", "empty", planes)
    lines += [");", ""]
    return "\n".join(lines)


def field_u() -> str:
    ux, uy = mc.stream()
    return mc.header("volVectorField", "U") + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({ux:.15g} {uy:.15g} 0);

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform ({ux:.15g} {uy:.15g} 0);
    }}
    top
    {{
        type            slip;
    }}
    bottom
    {{
        type            slip;
    }}
    outlet
    {{
        type            advective;
        phi             phi;
        value           uniform ({ux:.15g} {uy:.15g} 0);
    }}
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
    return mc.header("volScalarField", "p") + """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            zeroGradient;
    }
    top
    {
        type            slip;
    }
    bottom
    {
        type            slip;
    }
    outlet
    {
        type            fixedValue;
        value           uniform 0;
    }
    airfoil
    {
        type            zeroGradient;
    }
    frontAndBack
    {
        type            empty;
    }
}
"""
