"""The 3D eel of Kern & Koumoutsakos (2006): definitions, signed-distance checks and the reference steps.

Definitions (read against Kern 2007, thesis section 6.2, table 6.1 and appendix C):

* body: :class:`fluidcraft.ref.swimmer3d.KernProfile` with ``L = 1``, neutrally
  buoyant (``rho = 1``), ``mu = 1.4e-4``: ``Re = L^2 / (T nu) = 7142.9``;
* ``carling``, the reference gait of Carling et al. (thesis eq. 6.5):
  ``y_s = 0.125 (s + 0.03125) / 1.03125 sin 2 pi (s - t/T)`` in the body
  frame, made an inextensible midline from the curvature of its graph
  (``midline="curvature"``), from its tangent angle ``atan(dy_s/ds)``
  (``"angle"``) or with ``y_s`` as the displacement at arc length ``s``
  (``"arcsin"``, ``sin(theta) = dy_s/ds``); ``DEFAULT_MIDLINE`` names the
  one taken when none is given; the thesis integrates a curvature for both
  gaits (appendix C.1) but does not say how the one of eq. 6.5 is obtained;
* ``kern_fast``, the fast gait (thesis eqs. 6.3 and 6.4, table 6.1 "fast"):
  ``kappa = K(s) sin 2 pi (t/T - 1.44 s)``, ``K`` the cubic through
  ``(0, 1.51), (1/3, 0.48), (2/3, 5.74), (1, 2.73)``;
* start-up: the ramp ``(1 - cos(pi t/T)) / 2`` over the first period
  (Dorschner et al. 2017, eq. 26) by default, on the lateral displacement for
  ``carling`` as Dorschner does, on the curvature amplitude for ``kern_fast`` as the thesis
  states (section 6.2.4); ``"tanh"`` (Bergmann & Iollo 2016) and ``"smooth"``
  (:func:`fluidcraft.ref.swimmer2d.smooth_ramp`) are options;
* recoil correction of the slice model (thesis appendix C.1):
  :func:`fluidcraft.ref.swimmer3d.body_frame`.

Also here: the signed distance of the swept body and its brute-force reference (:func:`evaluate_distance`,
:func:`brute_force_distance`), the deformation velocity (:func:`velocity_report`), the step of the eel held in
place (:func:`make_tethered_step`) and the self-propelled swim in a periodic box (:func:`swimming`), used by the
tests and checks; the scored 3D eel is :mod:`fluidcraft.cases.bodies.eel_3d`.
"""

from __future__ import annotations

import functools
import hashlib
import math
import time

import jax
import jax.numpy as jnp
import numpy as np

from fluidcraft.ref import swimmer2d, swimmer3d, ops
from fluidcraft.ref.bdim import divergence_source, immersion, kern0, mix
from fluidcraft.ref.free_body import DeformingBody, InfluencePolicy, initial_extra, make_coupled_step
from fluidcraft.ref.grid import Grid
from fluidcraft.ref.poisson import dead_cells, solve_weighted
from fluidcraft.ref.stepper import make_rhs
from fluidcraft.cases.common import field_snapshots

LENGTH, PERIOD = 1.0, 1.0
MU = 1.4e-4                    # thesis section 6.2.4, rho_fluid = rho_body = 1
NU = MU
RE = LENGTH ** 2 / (NU * PERIOD)
PROFILE = swimmer3d.KernProfile()
NODES = 1001                   # midline nodes: Kern's disks of 0.001 L
CARLING = (0.125, 0.03125, 1.03125)
FAST = {"K": (1.51, 0.48, 5.74, 2.73), "tau_tail": 1.44, "period": 1.0}   # thesis table 6.1
RAMPS = {"cosine": (swimmer3d.cosine_ramp, 1.0), "smooth": (swimmer2d.smooth_ramp, 1.0),
         "tanh": (swimmer3d.tanh_ramp, swimmer3d.TANH_RAMP_END)}
MIDLINES = ("curvature", "angle", "arcsin")
# The midline of the carling gait when none is named (b9a and swimming).
DEFAULT_MIDLINE = "arcsin"
# The gaits: carling (b9a) and kern_fast (b9b).
GAITS = ("carling", "kern_fast")


# --------------------------------------------------------------------------- gaits

def carling_slopes(s, t, ramp: str = "cosine"):
    """``(dy/ds, d2y/ds2)`` of the ramped lateral displacement of eq. 6.5 (analytic)."""
    beta = RAMPS[ramp][0](t / PERIOD)
    amp, off, norm = CARLING
    a, da = amp * (s + off) / norm, amp / norm
    ph = 2.0 * jnp.pi * (s - t / PERIOD)
    k = 2.0 * jnp.pi
    y1 = beta * (da * jnp.sin(ph) + k * a * jnp.cos(ph))
    y2 = beta * (2.0 * k * da * jnp.cos(ph) - k * k * a * jnp.sin(ph))
    return y1, y2


def b9a(midline: str | None = None, ramp: str = "cosine", nodes: int = NODES) -> swimmer3d.Swimmer3D:
    """The eel with the reference gait (thesis eq. 6.5), ramped on the lateral displacement.

    ``midline`` (``None``: ``DEFAULT_MIDLINE``) names how the inextensible midline is made from ``y_s``:
    ``"curvature"`` (the curvature of the graph of ``y_s``), ``"angle"`` (tangent angle ``atan(dy_s/ds)``) or
    ``"arcsin"`` (the point at arc length ``s`` has the lateral displacement ``y_s(s)``: ``sin(theta) = dy_s/ds``).
    """
    midline = DEFAULT_MIDLINE if midline is None else midline
    if midline not in MIDLINES:
        raise ValueError(f"midline must be one of {MIDLINES}, got {midline!r}")
    if midline == "curvature":
        def kappa(s, t):
            y1, y2 = carling_slopes(s, t, ramp)
            return y2 / (1.0 + y1 * y1) ** 1.5

        angle = swimmer3d.curvature_angle(kappa)
    elif midline == "arcsin":
        def angle(s, t):
            return jnp.arcsin(carling_slopes(s, t, ramp)[0])
    else:
        def angle(s, t):
            return jnp.arctan(carling_slopes(s, t, ramp)[0])
    return swimmer3d.Swimmer3D(PROFILE, angle, nodes, PERIOD, RAMPS[ramp][1] * PERIOD, "full")


def kern_cubic(values=FAST["K"]) -> np.ndarray:
    """Monomial coefficients (lowest first) of the cubic through ``(i/3, K_{i+1})``, i = 0..3."""
    x = np.arange(4) / 3.0
    return np.linalg.solve(np.vander(x, 4, increasing=True), np.asarray(values, dtype=np.float64))


def b9b(ramp: str = "cosine", nodes: int = NODES) -> swimmer3d.Swimmer3D:
    """The eel with the fast gait (thesis eqs. 6.3, 6.4, table 6.1), ramped on the curvature amplitude."""
    c = [float(v) for v in kern_cubic(FAST["K"])]
    period, tail = float(FAST["period"]), float(FAST["tau_tail"])
    fun, end = RAMPS[ramp]

    def kappa(s, t):
        amp = ((c[3] * s + c[2]) * s + c[1]) * s + c[0]
        return fun(t / period) * amp * jnp.sin(2.0 * jnp.pi * (t / period - tail * s / LENGTH))

    return swimmer3d.Swimmer3D(PROFILE, swimmer3d.curvature_angle(kappa), nodes, period, end * period, "full")


def gaits(nodes: int = NODES) -> dict:
    return {"carling-curvature": b9a("curvature", nodes=nodes), "carling-angle": b9a("angle", nodes=nodes),
            "kern_fast": b9b(nodes=nodes)}


# --------------------------------------------------------------------------- signed distance checks

@functools.lru_cache(maxsize=None)
def _distance_fn(nodes: int, samples: int, golden: int, bracket: float, velocity: bool = False):
    """A jitted :func:`fluidcraft.ref.swimmer3d.swept_distance` for the Kern profile on ``nodes`` nodes."""
    geo = swimmer3d.Swimmer3D(PROFILE, lambda s, t: jnp.zeros_like(s), nodes, recoil="none")

    @jax.jit
    def fn(px, py, pz, lab):
        return swimmer3d.swept_distance(px, py, pz, lab, geo, samples, golden, bracket, velocity=velocity)

    return fn


def evaluate_distance(points, lab, nodes: int = NODES, samples: int = 24, golden: int = 20,
                      bracket: float = 3.0, chunk: int = 32768, velocity: bool = False):
    """:func:`fluidcraft.ref.swimmer3d.swept_distance` on an (n, 3) numpy array in chunks of ``chunk`` points.

    The last chunk is padded, so every call with the same ``chunk`` reuses one compilation.
    """
    fn = _distance_fn(nodes, samples, golden, bracket, velocity)
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    pad = (-n) % chunk
    pts = np.concatenate([pts, np.repeat(pts[-1:], pad, axis=0)]) if pad else pts
    parts = []
    for i in range(0, pts.shape[0], chunk):
        c = jnp.asarray(pts[i:i + chunk])
        r = fn(c[:, 0], c[:, 1], c[:, 2], lab)
        parts.append(jax.tree_util.tree_map(np.asarray, r))
    cat = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs)[:n], *parts)
    return cat


def _np_surface(mid, ang, z0, ds, s, phi):
    """Points ``X(s, phi)`` of the placed body's surface (numpy, broadcasting), and the midline angle."""
    nseg = mid.shape[1] - 1
    k = np.clip(np.floor(s / ds).astype(np.int64), 0, nseg - 1)
    sig = s - k * ds
    th0 = ang[k]
    kap = (ang[k + 1] - th0) / ds
    half = 0.5 * kap * sig
    chord = sig * np.sinc(half / np.pi)
    mean = th0 + half
    rx = mid[0][k] + chord * np.cos(mean)
    ry = mid[1][k] + chord * np.sin(mean)
    th = th0 + kap * sig
    w, h = PROFILE.width(s, np), PROFILE.height(s, np)
    cp = np.cos(phi)
    return rx - w * cp * np.sin(th), ry + w * cp * np.cos(th), z0 + h * np.sin(phi), (rx, ry, th)


def brute_force_distance(points, lab, ds: float, phi_cloud: int = 128, candidates: int = 16,
                         levels: int = 7, zoom: int = 11, block: int = 512) -> np.ndarray:
    """Unsigned distance to the surface by dense sampling and zooming (numpy and scipy, independent of body3d).

    A cloud of the surface points ``X(s_j, phi_k)`` on the midline nodes and
    ``phi_cloud`` angles gives the ``candidates`` nearest samples
    (``scipy.spatial.cKDTree``); around each, a ``zoom x zoom`` patch of
    ``(s, phi)`` spanning one cloud spacing either way is searched, then
    ``levels - 1`` more patches around the best point, each with a fifth of the
    spacing. The last spacing is ``ds / 5^(levels-1)`` in ``s``.
    """
    from scipy.spatial import cKDTree

    mid, ang, z0 = (np.asarray(lab.midline), np.asarray(lab.angle), float(lab.z))
    pts = np.asarray(points, dtype=np.float64)
    big_l = PROFILE.length
    s_nodes = np.linspace(0.0, big_l, mid.shape[1])
    phis = 2.0 * np.pi * np.arange(phi_cloud) / phi_cloud
    sg, pg = np.meshgrid(s_nodes, phis, indexing="ij")
    cx, cy, cz, _ = _np_surface(mid, ang, z0, ds, sg.ravel(), pg.ravel())
    tree = cKDTree(np.stack([cx, cy, cz], axis=1))
    _, idx = tree.query(pts, k=candidates, workers=8)
    idx = np.atleast_2d(idx)
    s0 = s_nodes[idx // phi_cloud]
    p0 = phis[idx % phi_cloud]
    offs = np.linspace(-1.0, 1.0, zoom)
    os_, op_ = np.meshgrid(offs, offs, indexing="ij")
    os_, op_ = os_.ravel(), op_.ravel()
    best = np.empty(pts.shape[0])
    for b0 in range(0, pts.shape[0], block):
        p = pts[b0:b0 + block]
        sc, pc = s0[b0:b0 + block], p0[b0:b0 + block]           # (n, candidates)
        dsl, dpl = ds, 2.0 * np.pi / phi_cloud
        for level in range(levels):
            ss = np.clip(sc[..., None] + dsl * os_, 0.0, big_l)
            pp = pc[..., None] + dpl * op_
            x, y, z, _ = _np_surface(mid, ang, z0, ds, ss, pp)
            d2 = ((x - p[:, 0, None, None]) ** 2 + (y - p[:, 1, None, None]) ** 2
                  + (z - p[:, 2, None, None]) ** 2)
            flat = d2.reshape(d2.shape[0], -1)
            j = np.argmin(flat, axis=1)
            rows = np.arange(flat.shape[0])
            sc = ss.reshape(flat.shape)[rows, j][:, None]
            pc = pp.reshape(flat.shape)[rows, j][:, None]
            dmin = flat[rows, j]
            dsl, dpl = dsl * 2.0 / (zoom - 1), dpl * 2.0 / (zoom - 1)
        best[b0:b0 + block] = np.sqrt(dmin)
    return best


def inside_reference(points, lab, ds: float, block: int = 2048) -> np.ndarray:
    """Inside test independent of the foot search: every sign change of ``(p - r(s)) . T(s)`` along the nodes.

    A point is inside if, at some root ``s`` in ``(0, L)`` of the tangential
    offset (bracketed between nodes, refined by bisection on the arc spline),
    it lies inside that section's ellipse.
    """
    mid, ang, z0 = (np.asarray(lab.midline), np.asarray(lab.angle), float(lab.z))
    pts = np.asarray(points, dtype=np.float64)
    nn = mid.shape[1]
    big_l = PROFILE.length
    t_x, t_y = np.cos(ang), np.sin(ang)
    out = np.zeros(pts.shape[0], dtype=bool)

    def offset(p, s):
        _, _, _, (rx, ry, th) = _np_surface(mid, ang, z0, ds, s, np.zeros_like(s))
        dx, dy = p[:, 0] - rx, p[:, 1] - ry
        return dx * np.cos(th) + dy * np.sin(th), dy * np.cos(th) - dx * np.sin(th)

    for b0 in range(0, pts.shape[0], block):
        p = pts[b0:b0 + block]
        dl = (p[:, 0, None] - mid[0][None, :]) * t_x[None, :] + (p[:, 1, None] - mid[1][None, :]) * t_y[None, :]
        change = (dl[:, :-1] > 0.0) != (dl[:, 1:] > 0.0)
        ip, jn = np.nonzero(change)
        if ip.size == 0:
            continue
        q = p[ip]
        lo, hi = jn * ds, (jn + 1) * ds
        flo = offset(q, lo)[0]
        for _ in range(60):
            m = 0.5 * (lo + hi)
            fm = offset(q, m)[0]
            same = (fm > 0.0) == (flo > 0.0)
            lo, flo = np.where(same, m, lo), np.where(same, fm, flo)
            hi = np.where(same, hi, m)
        s = 0.5 * (lo + hi)
        _, eta = offset(q, s)
        zeta = q[:, 2] - z0
        w, h = PROFILE.width(s, np), PROFILE.height(s, np)
        ins = (s > 0.0) & (s < big_l) & (eta ** 2 * h * h + zeta ** 2 * w * w < w * w * h * h)
        np.logical_or.at(out[b0:b0 + block], ip, ins)
    return out


def band_points(lab, res: int, band: float, offset=(0.37, 0.61, 0.29)) -> np.ndarray:
    """Cell centres of a grid of spacing ``1/res`` (shifted by ``offset`` cells) near the body (numpy).

    The union of boxes around the midline nodes, ``w + band`` wide and
    ``h + band`` high (plus a node spacing), contains every point within
    ``band`` of the surface.
    """
    hgrid = 1.0 / res
    mid, z0 = np.asarray(lab.midline), float(lab.z)
    ds = PROFILE.length / (mid.shape[1] - 1)
    s = np.linspace(0.0, PROFILE.length, mid.shape[1])
    wr = PROFILE.width(s, np) + band + ds
    hr = PROFILE.height(s, np) + band + ds
    lo = np.array([np.min(mid[0] - wr), np.min(mid[1] - wr), z0 - np.max(hr)])
    hi = np.array([np.max(mid[0] + wr), np.max(mid[1] + wr), z0 + np.max(hr)])
    off = np.asarray(offset)
    i0 = np.floor(lo / hgrid - off).astype(int) - 1
    i1 = np.ceil(hi / hgrid - off).astype(int) + 1
    shape = tuple(i1 - i0)
    mask = np.zeros(shape, dtype=bool)
    for k in range(mid.shape[1]):
        a = np.floor((np.array([mid[0, k] - wr[k], mid[1, k] - wr[k], z0 - hr[k]]) / hgrid - off)).astype(int) - i0
        b = np.ceil((np.array([mid[0, k] + wr[k], mid[1, k] + wr[k], z0 + hr[k]]) / hgrid - off)).astype(int) - i0
        a, b = np.maximum(a, 0), np.minimum(b + 1, shape)
        mask[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = True
    idx = np.argwhere(mask) + i0
    return (idx + off) * hgrid


def velocity_report(names=None, points: int = 400, swimmers=None) -> dict:
    """Material velocity of points carried by the sections, and the divergence of u_def, against finite differences."""
    out = {}
    xc, yaw = (0.2, -0.1, 0.05), 0.4
    swimmers = gaits() if swimmers is None else swimmers
    wanted = None if names is None else set(names)
    for name, sw in swimmers.items():
        if wanted is not None and name not in wanted:
            continue
        t = 1.37
        prof = sw.profile
        rng = np.random.default_rng(7)
        s = rng.uniform(0.02, 0.98, points)
        rel_w = rng.uniform(-0.9, 0.9, points)
        rel_h = rng.uniform(-0.9, 0.9, points)

        @jax.jit
        def material(tt, s=s, rel_w=rel_w, rel_h=rel_h, sw=sw):
            lab = swimmer3d.placed(sw, xc, yaw, tt)
            nseg = lab.midline.shape[1] - 1
            k = jnp.clip(jnp.floor(s / sw.ds).astype(jnp.int32), 0, nseg - 1)
            sig = s - k * sw.ds
            kap = (lab.angle[k + 1] - lab.angle[k]) / sw.ds
            rx, ry, th = swimmer3d._arc(lab.midline[0][k], lab.midline[1][k], lab.angle[k], kap, sig)
            eta = rel_w * prof.width(s)
            zeta = rel_h * prof.height(s)
            return jnp.stack([rx - eta * jnp.sin(th), ry + eta * jnp.cos(th), lab.z + zeta]), lab

        tt = jnp.asarray(t)
        pos, lab = material(tt)
        pos = np.asarray(pos)
        eps = 1e-5
        fd = (np.asarray(material(tt + eps)[0]) - np.asarray(material(tt - eps)[0])) / (2 * eps)
        sd = evaluate_distance(pos.T, lab, sw.nodes, velocity=True, chunk=4096)
        vel = np.stack(sd.velocity)
        speed = float(np.max(np.linalg.norm(fd, axis=0)))
        # divergence by central differences against -eta kappa_t / (1 - eta kappa)
        dlt = 1e-6
        shifts = [np.array([dlt, 0, 0]), np.array([0, dlt, 0])]
        div = np.zeros(pos.shape[1])
        for e, sh in enumerate(shifts):
            up = np.stack(evaluate_distance(pos.T + sh, lab, sw.nodes, velocity=True, chunk=4096).velocity)[e]
            dn = np.stack(evaluate_distance(pos.T - sh, lab, sw.nodes, velocity=True, chunk=4096).velocity)[e]
            div += (up - dn) / (2 * dlt)
        ang, rate = np.asarray(lab.angle), np.asarray(lab.rate)
        k = np.clip(np.floor(sd.foot / sw.ds).astype(int), 0, sw.nodes - 2)
        kap = (ang[k + 1] - ang[k]) / sw.ds
        kap_t = (rate[k + 1] - rate[k]) / sw.ds
        eta = rel_w * prof.width(s, np)
        model = -eta * kap_t / (1.0 - eta * kap)
        away = np.abs(sd.foot / sw.ds - np.round(sd.foot / sw.ds)) > 0.05     # off the nodes, where kappa jumps
        out[name] = {"t": t, "points": int(s.size), "foot_minus_material_s_max": float(np.max(np.abs(sd.foot - s))),
                     "velocity_error_max": float(np.max(np.abs(vel - fd))), "speed_max": speed,
                     "divergence_error_max": float(np.max(np.abs(div - model)[away])),
                     "divergence_model_max": float(np.max(np.abs(model))), "points_off_nodes": int(away.sum())}
    return out


# --------------------------------------------------------------------------- the tethered step

def steps_per_period(h: float, cfl: float = 0.25) -> int:
    return 2 * int(math.ceil(PERIOD / (2.0 * cfl * h)))


def make_tethered_step(grid: Grid, nu: float, dt: float, measure, xc, yaw, eps: float,
                       sigma: bool = True, tol: float = 1e-10, maxiter: int = 500, precond="mg"):
    """Heun step of the field around a body held in place whose surface moves with ``u_def``.

    The prescribed-motion counterpart of the deforming coupling
    (:mod:`fluidcraft.ref.free_body`, without its rigid modes): BDIM mixing with
    the body velocity ``u_def`` (stage geometry at ``t_n`` and ``t_{n+1}``,
    second stage "once"), ``sigma = (1 - mu0) D u_def`` in the projection, and
    the right-hand side made compatible by spreading its sum over the live
    cells in proportion to ``mu0`` at the centres (as the deforming coupling
    does). ``state = (u, phi, t, geometry(t))``: the geometry of the second
    stage is carried to the next step, so the body is measured once per step.
    The step also returns the force and yaw torque the body exerts on the
    fluid (``rho = 1``), from the impulse of mixing and projection.
    ``step.geometry(t)`` builds the carried entry of the first state.
    """
    h = grid.h
    vol = h ** 3
    rhs = make_rhs(h, nu)
    zero = jnp.zeros(grid.shape)
    xface, yface = grid.faces(0), grid.faces(1)
    arm_y_on_x = jnp.asarray(xface[1] - float(xc[1]))
    arm_x_on_y = jnp.asarray(yface[0] - float(xc[0]))
    xcj = tuple(jnp.asarray(float(c)) for c in xc)
    yawj = jnp.asarray(float(yaw))

    def geometry(t):
        smp = measure(xcj, yawj, t)
        sig = divergence_source(smp.velocity, smp.dist_c, eps, h) if sigma else zero
        imm = immersion(smp.dist, smp.normal, smp.velocity, eps, sig)
        return imm, kern0(smp.dist_c / eps), smp.extent

    def project(w, imm, fluid_c, phi0):
        live = jnp.logical_not(dead_cells(imm.mu0))
        r = jnp.where(live, ops.divergence(w, h) - imm.sigma, 0.0)
        imbalance = ops.fixed_sum(r)
        fl = jnp.where(live, fluid_c, 0.0)
        spread = imbalance / ops.fixed_sum(fl)
        r = jnp.where(live, r - spread * fl, 0.0)
        phi, iters, res = solve_weighted(r, imm.mu0, h, x0=phi0, tol=tol, maxiter=maxiter, precond=precond)
        g = ops.gradient(phi, h)
        u = tuple(a - m * b for a, m, b in zip(w, imm.mu0, g))
        resid = jnp.max(jnp.where(live, jnp.abs(ops.divergence(u, h) - imm.sigma - spread * fl), 0.0))
        return u, phi, iters, res, imbalance * vol, resid

    def step(state):
        u, phi, t, geo0 = state
        imm0, fc0, ext0 = geo0
        f1 = tuple(a + dt * b for a, b in zip(u, rhs(u)))
        u1, phi1, it1, res1, imb1, div1 = project(mix(f1, imm0, h), imm0, fc0, phi)
        geo1 = geometry(t + dt)
        imm1, fc1, ext1 = geo1
        r1 = rhs(u1)
        w = tuple(0.5 * (a + b + dt * c) for a, b, c in zip(u, u1, r1))
        g = mix(tuple(a + dt * c for a, c in zip(u, r1)), imm1, h)
        mixed = tuple(0.5 * (a + b) for a, b in zip(u1, g))
        u2, phi2, it2, res2, imb2, div2 = project(mixed, imm1, fc1, 0.5 * phi1)
        imp = tuple(0.5 * (a - b) + (c - e) for a, b, c, e in zip(u1, f1, u2, w))
        force = jnp.stack([vol * ops.fixed_sum(c) for c in imp]) / dt
        torque = vol * (ops.fixed_sum(arm_x_on_y * imp[1]) - ops.fixed_sum(arm_y_on_x * imp[0])) / dt
        info = {"force": force, "torque": torque,
                "cg": jnp.stack([it1, it2]), "residual": jnp.maximum(res1, res2),
                "imbalance": jnp.stack([imb1, imb2]), "div_residual": jnp.maximum(div1, div2),
                "umax": jnp.max(jnp.stack([jnp.max(jnp.abs(c)) for c in u2])),
                "momentum": jnp.stack([vol * ops.fixed_sum(c) for c in u2]),
                "extent": jnp.maximum(ext0, ext1),
                "sigma_max": jnp.max(jnp.abs(imm1.sigma))}
        return (u2, 2.0 * phi2, t + dt, geo1), info

    step.geometry = geometry
    return step


def _digest(arrays) -> str:
    out = hashlib.sha256()
    for a in arrays:
        out.update(np.ascontiguousarray(np.asarray(a)).tobytes())
    return out.hexdigest()


# --------------------------------------------------------------------------- self-propelled 3D eel (carling, kern_fast)

# Steady forward speeds in L/T, reported beside the runs and used by no check. The sources:
# carling (reference gait):
# Kern & Koumoutsakos 2006 (thesis table 6.1) and Dorschner et al. 2017 (arXiv:1608.04658, section IV.C).
# kern_fast (fast gait): Kern & Koumoutsakos 2006 (thesis table 6.1), Bergmann & Iollo 2016 (JCP 323, section
# 6.1.1) and Bhalla et al. 2014, read from their figure 8a (t = 8 to 10; no number in the text). Gazzola et
# al. 2011 shows the reference gait only in their figure 22a, before the steady state, and has no number.
# (An earlier version of this table held other values: carling range [0.38, 0.435] with Gazzola 0.41 and Dorschner
# 0.435; kern_fast range [0.45, 0.535] with Kern 0.53 and Gazzola 0.49.)
SWIM_REFERENCE = {
    "carling": {"range": [0.40, 0.415], "kern2006": 0.40, "dorschner2017": 0.415},
    "kern_fast": {"range": [0.455, 0.51], "kern2006": 0.47, "bergmann2016": 0.51, "bhalla2014_figure": 0.455},
}
INFLUENCE_POLICIES = {
    "full": None,
    "reuse": InfluencePolicy(stage1=1, stage2=0, cycles=1, warm=True, predict=True),
    "reuse_stage1_2": InfluencePolicy(stage1=2, stage2=0, cycles=1, warm=True, predict=True),
}


def swimming(gait: str, res: int, t_end: float = 10.0, box=(4.0, 2.0, 1.0),
             influence: str | InfluencePolicy | None = None, tol: float = 1e-10, maxiter: int = 500, repeats: int = 1,
             snapshot: str | None = None) -> dict:
    """Self-propelled 3D eel (``carling`` reference gait with ``DEFAULT_MIDLINE``, or ``kern_fast`` fast gait) in a
    periodic box.

    The body couples through :func:`fluidcraft.ref.free_body.make_coupled_step` with
    4 degrees of freedom (3 translations + yaw rotation about e_z, Kern 2007 section 6.2
    eqs. 6.13-6.14), sigma on, the cosine ramp and CFL 0.25. ``influence`` selects full Schur solves
    (``None`` / ``"full"``) or R2 influence reuse (``"reuse"``, ``"reuse_stage1_2"``).
    """
    midline, ramp, sigma, dofs = DEFAULT_MIDLINE, "cosine", True, 4
    if isinstance(influence, str):
        if influence not in INFLUENCE_POLICIES:
            raise ValueError(f"unknown influence policy {influence!r}")
        inf_policy = INFLUENCE_POLICIES[influence]
        inf_name = influence
    else:
        inf_policy = influence
        inf_name = "full" if influence is None else influence.label()
    h = LENGTH / res
    grid = Grid(tuple(int(round(b * res)) for b in box), h)
    if gait == "carling":
        sw = b9a(midline=midline, ramp=ramp)
    elif gait == "kern_fast":
        sw = b9b(ramp=ramp)
    else:
        raise ValueError(f"unknown gait {gait!r}")
    t0 = time.perf_counter()
    measure = swimmer3d.make_measure(grid, sw, eps=h)
    setup_seconds = time.perf_counter() - t0
    m = steps_per_period(h)
    dt = PERIOD / m
    nsteps = int(round(t_end / dt))
    dbody = DeformingBody(measure, 1.0, (0.0,) * dofs, sigma=sigma, weak_link=1e-6)
    step = make_coupled_step(grid, NU, dt, dbody, None, tol=tol, maxiter=maxiter,
                             diagnostics=True, influence=inf_policy)
    zeros = jnp.zeros(grid.shape)
    xc0 = tuple(jnp.asarray(0.5 * b) for b in box)
    state = ((zeros, zeros, zeros), zeros, xc0, jnp.zeros(dofs), jnp.zeros(dofs),
             jnp.asarray(0.0), jnp.asarray(0.0))
    if inf_policy is not None:
        state = state + (initial_extra(grid, dofs, rigid=False),)

    def body_fn(carry, _):
        carry, info = step(carry)
        u = carry[0]
        out = {
            "xc": jnp.stack(carry[2]),
            "q": carry[3],
            "yaw": carry[5],
            "frame": info["frame_velocity"],
            "correction": info["correction"][0],
            "cg": info["cg_iterations"],
            "residual": jnp.max(info["cg_residual"]),
            "source": info["net_source"][1],
            "weakest": jnp.min(info["weakest_cell"]),
            "weak_rhs": jnp.max(info["weak_rhs"]),
            "extent": info["extent"],
            "momentum": info["momentum"],
            "umax": jnp.max(jnp.stack([jnp.max(jnp.abs(c)) for c in u])),
        }
        return carry, out

    def march(st):
        return jax.lax.scan(body_fn, st, None, length=nsteps)

    t0 = time.perf_counter()
    run = jax.jit(march).lower(state).compile()
    compile_seconds = time.perf_counter() - t0
    print(f"{gait} res={res} cells={grid.shape} steps={nsteps} window={measure.window} "
          f"inf={inf_name} compile={compile_seconds:.1f}s", flush=True)
    runs = []
    for k in range(repeats):
        t0 = time.perf_counter()
        final, hist = jax.block_until_ready(run(state))
        seconds = time.perf_counter() - t0
        hist = {key: np.asarray(v) for key, v in hist.items()}
        u, phi, xc, _, _, yaw, t = final[:7]
        runs.append({
            "hist": hist, "seconds": seconds,
            "field_sha256": _digest((*u, phi)),
            "history_sha256": _digest(hist[key] for key in sorted(hist)),
            "final": (u, phi, xc, yaw, t),
        })
        print(f"{gait} res={res} run={k} seconds={seconds:.1f} ms/step={1e3 * seconds / nsteps:.2f} "
              f"u_last={float(-hist['frame'][-1, 0]):.4f} field={runs[-1]['field_sha256'][:16]}", flush=True)
    if snapshot is not None and field_snapshots.enabled():
        u, phi, xc, yaw, t = runs[0]["final"]
        field_snapshots.save(gait, snapshot, grid, u, p=phi,
                    sdf=measure(xc, yaw, t).dist_c,
                    time=float(t), h=h, sigma=sigma, midline=midline, length_unit="L", time_unit="T")
    same = all(r["field_sha256"] == runs[0]["field_sha256"]
               and r["history_sha256"] == runs[0]["history_sha256"]
               for r in runs[1:])
    return {
        "gait": gait, "res": res, "h": h, "cells": list(grid.shape), "dt": dt,
        "steps": nsteps, "steps_per_period": m, "window": list(measure.window),
        "reach": measure.reach, "x0": [float(c) for c in xc0], "hist": runs[0]["hist"],
        "field_sha256": [r["field_sha256"] for r in runs],
        "history_sha256": [r["history_sha256"] for r in runs],
        "bitwise_identical": bool(same), "seconds": [r["seconds"] for r in runs],
        "compile_seconds": compile_seconds, "setup_seconds": setup_seconds,
        "sigma": sigma, "midline": midline, "ramp": ramp, "box": list(box),
        "dofs": dofs, "influence": inf_name, "tol": tol,
    }


def _swim_x_at(sim: dict, t: float) -> np.ndarray:
    k = int(round(t / sim["dt"]))
    if k <= 0:
        return np.asarray(sim["x0"])
    return sim["hist"]["xc"][min(k, sim["steps"]) - 1]


def swim_mean_speed(sim: dict, a: float, b: float) -> float:
    return float(-(_swim_x_at(sim, b)[0] - _swim_x_at(sim, a)[0]) / (b - a))


def swimming_summary(sim: dict) -> dict:
    hist, dt, m = sim["hist"], sim["dt"], sim["steps_per_period"]
    t_end = sim["steps"] * dt
    finite = bool(all(np.all(np.isfinite(v)) for v in hist.values()))
    n_periods = int(math.floor(t_end + 1e-9))
    periods = [swim_mean_speed(sim, k, k + 1) for k in range(n_periods)]
    w_start = max(0.0, t_end - min(2.0, 0.5 * t_end))
    speed_window = swim_mean_speed(sim, w_start, t_end)
    last = slice(max(0, sim["steps"] - m), sim["steps"])
    stride = max(1, m // 32)
    return {
        "gait": sim["gait"], "res": sim["res"], "cells": sim["cells"],
        "dt": dt, "steps": sim["steps"], "steps_per_period": m,
        "window": sim["window"], "reach": sim["reach"],
        "dofs": sim["dofs"], "influence": sim["influence"], "tol": sim["tol"],
        "finite": finite, "umax_max": float(np.max(hist["umax"])),
        "cg_max": int(np.max(hist["cg"])), "cg_mean": float(np.mean(hist["cg"])),
        "cg_residual_max": float(np.max(hist["residual"])),
        "extent_max": float(np.max(hist["extent"])),
        "weakest_min": float(np.min(hist["weakest"])),
        "weak_rhs_max": float(np.max(hist["weak_rhs"])),
        "speed_periods": periods,
        "speed_window": [w_start, t_end],
        "mean_forward_speed": speed_window,
        "reference": SWIM_REFERENCE.get(sim["gait"]),
        "lateral_speed_mean_last_period": float(np.mean(hist["frame"][last, 1])),
        "vertical_speed_max_abs": float(np.max(np.abs(hist["frame"][:, 2]))),
        "yaw_half_range_last_period_deg": float(0.5 * np.degrees(np.ptp(hist["yaw"][last]))),
        "displacement_end": (hist["xc"][-1] - np.asarray(sim["x0"])).tolist(),
        "fluid_momentum_max_abs": float(np.max(np.abs(hist["momentum"]))),
        "seconds": sim["seconds"], "ms_per_step": [1e3 * s / sim["steps"] for s in sim["seconds"]],
        "compile_seconds": sim["compile_seconds"], "setup_seconds": sim["setup_seconds"],
        "field_sha256": sim["field_sha256"], "history_sha256": sim["history_sha256"],
        "bitwise_identical": sim["bitwise_identical"],
        "history": {
            "t": (dt * np.arange(1, sim["steps"] + 1))[stride - 1::stride].tolist(),
            "u_forward": (-hist["frame"][stride - 1::stride, 0]).tolist(),
            "u_lateral": hist["frame"][stride - 1::stride, 1].tolist(),
            "yaw_deg": np.degrees(hist["yaw"][stride - 1::stride]).tolist(),
            "xc": hist["xc"][stride - 1::stride].tolist(),
        },
    }


