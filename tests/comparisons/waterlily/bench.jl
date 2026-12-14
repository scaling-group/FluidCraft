# WaterLily.jl counterparts of fluidcraft's cases, for the same-GPU comparison.
#
#   julia --project=tests/comparisons/waterlily tests/comparisons/waterlily/bench.jl <case> <f32|f64> [key=value ...]
#
# Cases:
#   tgv   2D periodic Taylor-Green vortex, no body (pure solver speed). Keys: N (list, "512,1024,2048"),
#         Re (1000), t_end (1.0 convective times), dt ("adaptive,fixed"; fixed = fluidcraft's 0.25 h / U).
#   cyl   B2 2D-2 (Schaefer & Turek 1996, Re 100): channel walls immersed as BDIM bodies.
#         Keys: level (2: 248 cells across H, D/h = 60.5), t_end (100 = 10 s), window (20 = last 2 s).
#   flag  B10 CFD3 (Turek & Hron 2006, Re 200): cylinder and rigid flag. Keys: level, t_end (200), window (40).
#   tgv3  3D Taylor-Green (Re 1600), N ("256,512"): short timing runs, settle (20) + steps (200).
#   sphere  fixed sphere, D cells (N, "64": 512 x 192 x 192), Re 3700, the same short timing.
#   eel   B5's eel (Kern & Koumoutsakos 2006 kinematics) tethered in the periodic box, prescribed
#         motion, body remeasured every step. Keys: h (0.005 body lengths), t_end (11.5 periods),
#         dt_cap (1.0: WaterLily's CFL, at most this Δt), fixed_periods (1: also run this many
#         periods at fluidcraft's dt = 0.25 h / U).
#
# Common keys: out=<file> (JSON report; default stdout), steps=<n> (cap on the timed steps, for
# smoke tests), warm=<n> (steps on a throw-away simulation that compile the kernels, default 3).
# WL_DEVICE=cpu runs on the CPU with WaterLily's KernelAbstractions backend (CPU smoke tests).
#
# Units: WaterLily works in grid units (h = 1). U = 1 is the velocity scale of each case (Ubar for
# the channel cases, L/T for the eel), L the length scale in cells, so t_conv = t U / L is the
# convective time that sim_time reports and the physical time follows from it.

using WaterLily, StaticArrays, Printf
using WaterLily: sim_time

const ON_GPU = get(ENV, "WL_DEVICE", "gpu") == "gpu"
if ON_GPU
    using CUDA
end
memtype() = ON_GPU ? CUDA.CuArray : Array
devsync() = ON_GPU ? CUDA.synchronize() : nothing

# ----------------------------------------------------------------------------- small helpers

jsonstr(s::AbstractString) = "\"" * escape_string(s) * "\""
tojson(::Nothing) = "null"
tojson(x::Bool) = x ? "true" : "false"
tojson(x::Integer) = string(x)
tojson(x::AbstractFloat) = isfinite(x) ? string(Float64(x)) : "null"
tojson(x::AbstractString) = jsonstr(x)
tojson(x::Symbol) = jsonstr(string(x))
tojson(x::Union{AbstractVector,Tuple}) = "[" * join((tojson(v) for v in x), ",") * "]"
tojson(x::AbstractDict) = "{" * join((jsonstr(string(k)) * ":" * tojson(x[k])
                                      for k in sort!(collect(keys(x)); by=string)), ",") * "}"

function parse_opts(args)
    d = Dict{String,String}()
    for a in args
        k, v = split(a, "="; limit=2)
        d[k] = v
    end
    d
end
opt(d, k, default::Int) = haskey(d, k) ? parse(Int, d[k]) : default
opt(d, k, default::Float64) = haskey(d, k) ? parse(Float64, d[k]) : default
opt(d, k, default::String) = get(d, k, default)

function environment()
    env = Dict{String,Any}("julia" => string(VERSION), "waterlily" => string(pkgversion(WaterLily)),
                           "threads" => Threads.nthreads(), "host" => gethostname(),
                           "device" => ON_GPU ? "gpu" : "cpu", "backend" => WaterLily.backend,
                           "cpu" => Sys.cpu_info()[1].model)
    if ON_GPU
        env["cuda_jl"] = string(pkgversion(CUDA))
        env["gpu"] = try CUDA.name(CUDA.device()) catch; "unknown" end
        env["driver"] = try string(CUDA.driver_version()) catch; "unknown" end
        env["runtime"] = try string(CUDA.runtime_version()) catch; "unknown" end
        env["versioninfo"] = try sprint(io -> CUDA.versioninfo(io)) catch; "unavailable" end
    end
    env
end

"Wall seconds of `f()`, with the device synchronized before and after."
function walltime(f)
    devsync()
    t0 = time_ns()
    f()
    devsync()
    (time_ns() - t0) / 1e9
end

"Mean, max and count of the Poisson V-cycles of solves `from:end` (two solves per step)."
function poisson_stats(n::AbstractVector, from::Int)
    seg = Int.(n[from:end])
    isempty(seg) && return Dict{String,Any}("solves" => 0)
    Dict{String,Any}("solves" => length(seg), "mean" => sum(seg) / length(seg),
                     "max" => maximum(seg), "min" => minimum(seg),
                     "at_cap" => count(==(POISSON_KW[].itmx), seg))
end

# Solver options shared by every step of a run, set from the keys of the case:
# tol and itmx of the pressure solver (WaterLily's defaults 2e-3 and 32) and the convection scheme
# lambda (quick, the default, or cds).
const POISSON_KW = Ref{NamedTuple}((tol=2e-3, itmx=32))
const LAMBDA = Ref{Any}(quick)

steps_of(sim) = length(sim.flow.Δt) - 1

"""Advance to convective time `t_end`. `policy`: \"adaptive\" (WaterLily's CFL), \"fixed\" (Δt = `dt`
in grid units every step) or \"capped\" (WaterLily's CFL, at most `dt`)."""
function advance!(sim, t_end, policy; dt=0.25, remeasure=false, max_steps=typemax(Int))
    n = 0
    poisson_kwargs = POISSON_KW[]
    while sim_time(sim) < t_end && n < max_steps
        policy == "fixed" && (sim.flow.Δt[end] = dt)
        policy == "capped" && (sim.flow.Δt[end] = min(sim.flow.Δt[end], dt))
        sim_step!(sim; remeasure, poisson_kwargs)
        n += 1
    end
    n
end

function dt_stats(sim, from::Int, ν)
    dts = Float64.(sim.flow.Δt[from:end-1])
    isempty(dts) && return Dict{String,Any}()
    Dict{String,Any}("mean" => sum(dts) / length(dts), "min" => minimum(dts), "max" => maximum(dts),
                     "sigma_mean" => ν * sum(dts) / length(dts), "sigma_max" => ν * maximum(dts))
end

"Seconds per call of `measure!` and of one V-cycle plus smoothing, on the current state (breakdown)."
function breakdown!(sim; reps=20, remeasure=true)
    out = Dict{String,Any}()
    measure_s = remeasure ? walltime(() -> for _ in 1:reps; measure!(sim); end) / reps : nothing
    out["measure_ms"] = measure_s === nothing ? nothing : 1e3 * measure_s
    p = sim.pois
    vc = walltime(() -> for _ in 1:reps; WaterLily.Vcycle!(p); WaterLily.smooth!(p.levels[1]); end) / reps
    out["vcycle_ms"] = 1e3 * vc
    out["levels"] = [collect(size(l.x)) for l in p.levels]
    st = walltime(() -> for _ in 1:reps; mom_step!(sim.flow, sim.pois; poisson_kwargs=POISSON_KW[]); end) / reps
    out["mom_step_ms"] = 1e3 * st
    out["profile_10_steps"] = profile_steps(sim, 10)
    out
end

"CUDA.jl's integrated profiler (CUPTI) over `n` steps: kernel launches and device time, as text."
function profile_steps(sim, n)
    (ON_GPU && get(ENV, "WL_PROFILE", "1") == "1") || return nothing
    try
        ex = :(CUDA.@profile trace = false for _ in 1:$n
            mom_step!($sim.flow, $sim.pois)
        end)
        prof = Core.eval(Main, ex)
        return sprint(io -> show(io, MIME"text/plain"(), prof))
    catch e
        return "profile failed: " * sprint(showerror, e)
    end
end

# ----------------------------------------------------------------------------- tgv

function tgv_sim(N, ::Type{T}; Re=1000.0, mem=memtype()) where T
    L = N / 2π                      # cells per unit length: the box is [0, 2 pi]^2
    U = 1.0
    ν = U * L / Re
    Lt, Ut = T(L), T(U)
    u0(i, x) = i == 1 ? Ut * sin(x[1] / Lt) * cos(x[2] / Lt) : -Ut * cos(x[1] / Lt) * sin(x[2] / Lt)
    Simulation((N, N), (0, 0), L; U, ν, u0, perdir=(1, 2), λ=LAMBDA[], T, mem), ν
end

function tgv_error(sim, Re)
    u = Array(sim.flow.u)
    N = size(u, 1) - 2
    L = N / 2π
    F = exp(-2 * sim_time(sim) / Re)
    s, m, c = 0.0, 0.0, 0
    for I in CartesianIndices((2:N+1, 2:N+1)), i in 1:2
        x = WaterLily.loc(i, I, Float64)
        ue = i == 1 ? sin(x[1] / L) * cos(x[2] / L) * F : -cos(x[1] / L) * sin(x[2] / L) * F
        e = u[I, i] - ue
        s += e^2; m = max(m, abs(e)); c += 1
    end
    sqrt(s / c), m
end

function case_tgv(::Type{T}, o) where T
    Ns = parse.(Int, split(opt(o, "N", "512,1024,2048"), ","))
    Re = opt(o, "Re", 1000.0)
    t_end = opt(o, "t_end", 1.0)
    cap = opt(o, "steps", typemax(Int))
    rows = Any[]
    for N in Ns, policy in split(opt(o, "dt", "adaptive,fixed"), ",")
        warm, _ = tgv_sim(N, T; Re)
        advance!(warm, Inf, policy; max_steps=opt(o, "warm", 3))
        warm = nothing; GC.gc()
        sim, ν = tgv_sim(N, T; Re)
        n0 = length(sim.pois.n) + 1
        seconds = walltime(() -> advance!(sim, t_end, policy; max_steps=cap))
        steps = steps_of(sim)
        l2, linf = tgv_error(sim, Re)
        push!(rows, Dict{String,Any}(
            "N" => N, "cells" => N^2, "dt_policy" => policy, "steps" => steps,
            "t_conv" => sim_time(sim), "seconds" => seconds, "ms_per_step" => 1e3 * seconds / steps,
            "ns_per_cell_step" => 1e9 * seconds / (steps * N^2), "dt_grid" => dt_stats(sim, 1, ν),
            "poisson" => poisson_stats(sim.pois, n0), "l2_u" => l2, "linf_u" => linf,
            "breakdown" => breakdown!(sim; remeasure=false)))
        @printf(stderr, "tgv N=%d %s %s: %d steps, %.3f ms/step, l2 %.3e\n", N, T, policy, steps,
                1e3 * seconds / steps, l2)
    end
    Dict{String,Any}("case" => "tgv", "Re" => Re, "t_end_conv" => t_end, "rows" => rows,
                     "setup" => "box [0, 2pi]^2, u = sin x cos y, v = -cos x sin y, U = 1, nu = 1/Re; " *
                                "fixed dt = 0.25 h / U (fluidcraft B1's CFL 0.25)")
end
poisson_stats(p::WaterLily.AbstractPoisson, from) = poisson_stats(p.n, from)

# ----------------------------------------------------------------------------- 3D timing cases

"3D Taylor-Green vortex in the periodic box [0, 2 pi]^3 (WaterLily's own benchmark flow, Re = 1600)."
function tgv3_sim(N, ::Type{T}; Re=1600.0, mem=memtype()) where T
    L = N / 2π
    U = 1.0
    ν = U * L / Re
    Lt, Ut = T(L), T(U)
    u0(i, x) = i == 1 ? Ut * sin(x[1] / Lt) * cos(x[2] / Lt) * cos(x[3] / Lt) :
               i == 2 ? -Ut * cos(x[1] / Lt) * sin(x[2] / Lt) * cos(x[3] / Lt) : zero(T)
    Simulation((N, N, N), (0, 0, 0), L; U, ν, u0, perdir=(1, 2, 3), λ=LAMBDA[], T, mem), ν
end

"A fixed sphere of diameter D cells in a box 8D x 3D x 3D with a uniform inflow and WaterLily's exit."
function sphere_sim(D, ::Type{T}; Re=3700.0, mem=memtype()) where T
    U = 1.0
    ν = U * D / Re
    c, R = T.((2D, 1.5D, 1.5D)), T(D / 2)
    body = AutoBody((x, t) -> √((x[1] - c[1])^2 + (x[2] - c[2])^2 + (x[3] - c[3])^2) - R)
    Simulation((8D, 3D, 3D), (1, 0, 0), D; U, ν, body, exitBC=true, λ=LAMBDA[], T, mem), ν
end

"""Short timing runs in 3D (2D is launch-bound): a warm-up on a small grid compiles
the kernels, `settle` untimed steps on the full grid, then `steps` timed steps."""
function case_timing3d(::Type{T}, o, case) where T
    sizes = parse.(Int, split(opt(o, "N", case == "tgv3" ? "256,512" : "64"), ","))
    steps = opt(o, "steps", 200)
    settle = opt(o, "settle", 20)
    build(n) = case == "tgv3" ? tgv3_sim(n, T) : sphere_sim(n, T)
    warm, = build(case == "tgv3" ? 32 : 8)
    advance!(warm, Inf, "adaptive"; max_steps=opt(o, "warm", 3), remeasure=false)
    warm = nothing; GC.gc()
    rows = Any[]
    for n in sizes
        sim, ν = build(n)
        cells = prod(size(sim.flow.p) .- 2)
        advance!(sim, Inf, "adaptive"; max_steps=settle)
        n0, s0 = length(sim.pois.n) + 1, steps_of(sim) + 1
        seconds = walltime(() -> advance!(sim, Inf, "adaptive"; max_steps=steps))
        push!(rows, Dict{String,Any}(
            "N" => n, "dims" => collect(size(sim.flow.p) .- 2), "cells" => cells, "steps" => steps,
            "settle_steps" => settle, "seconds" => seconds, "ms_per_step" => 1e3 * seconds / steps,
            "ns_per_cell_step" => 1e9 * seconds / (steps * cells), "dt_grid" => dt_stats(sim, s0, ν),
            "poisson" => poisson_stats(sim.pois.n, n0), "breakdown" => breakdown!(sim; remeasure=false, reps=5),
            "memory_gb" => ON_GPU ? (try Float64(CUDA.total_memory() - CUDA.free_memory()) / 1e9 catch; nothing end) : nothing))
        @printf(stderr, "%s N=%d %s: %d steps, %.3f ms/step, %.3f ns/cell/step\n", case, n, T, steps,
                1e3 * seconds / steps, 1e9 * seconds / (steps * cells))
        sim = nothing; GC.gc()
        ON_GPU && (try CUDA.reclaim() catch end)
    end
    Dict{String,Any}("case" => case, "rows" => rows,
                     "setup" => case == "tgv3" ? "3D Taylor-Green, box [0, 2pi]^3, Re = 1600, periodic" :
                                "fixed sphere, D cells, box 8D x 3D x 3D, inflow U = 1, exitBC, Re = 3700")
end

# ----------------------------------------------------------------------------- 3D accuracy (B21, B22)
# The same flows as fluidcraft's B21 (3D Taylor-Green, Re 1600, to t* = 10)
# and B22 (fixed sphere, Re 100 and 300), with WaterLily's own defaults. Lists of sizes use "/"
# (batch schedulers split variable lists on commas). The metrics are computed from the series afterwards.

"Sum of `f(x)` over the elements in Float64 (on the GPU when `x` lives there)."
sum64(f, x) = mapreduce(v -> f(Float64(v)), +, x)

"""Volume means of a periodic 3D field in physical units (L = N / 2 pi cells per unit length):
E_k = <|u|^2> / 2 over the faces and the enstrophy <|omega|^2> / 2 with omega on the cell edges
(omega_c = d_a u_b - d_b u_a, (a, b, c) cyclic), the same definitions as fluidcraft's B21. The lower
ghost layer holds the periodic copy of the last interior layer (WaterLily's BC! after each step)."""
function tgv3_diag(sim)
    u = sim.flow.u
    N = size(u, 1) - 2
    L = N / 2π
    R, Rm = 2:N+1, 1:N
    ek = 0.0
    for i in 1:3
        ek += sum64(abs2, @view u[R, R, R, i])
    end
    z = 0.0
    for c in 1:3
        a, b = c % 3 + 1, (c + 1) % 3 + 1
        ia = ntuple(d -> d == a ? Rm : R, 3)
        ib = ntuple(d -> d == b ? Rm : R, 3)
        w = (@view u[R, R, R, b]) .- (@view u[ia..., b]) .- (@view u[R, R, R, a]) .+ (@view u[ib..., a])
        z += sum64(abs2, w)
    end
    umax = Float64(maximum(abs, @view u[R, R, R, :]))
    (0.5 * ek / N^3, 0.5 * z * L^2 / N^3, umax)
end

"""max |div u| over the cells of the periodic box, in grid units (h = 1, U = 1): the sum over the
directions of the upper minus the lower face velocity of each cell. The upper ghost layer holds the
periodic copy of the first interior layer (WaterLily's BC!). Only with divdiag=1 (off by default)."""
function tgv3_maxdiv(sim)
    u = sim.flow.u
    N = size(u, 1) - 2
    R, Rp = 2:N+1, 3:N+2
    d = (@view u[Rp, R, R, 1]) .- (@view u[R, R, R, 1]) .+ (@view u[R, Rp, R, 2]) .- (@view u[R, R, R, 2]) .+
        (@view u[R, R, Rp, 3]) .- (@view u[R, R, R, 3])
    Float64(maximum(abs, d))
end

function case_tgv3acc(::Type{T}, o) where T
    Ns = parse.(Int, split(opt(o, "N", "64/128/256"), "/"))
    t_end = opt(o, "t_end", 10.0)
    every = opt(o, "every", 0.05)
    divdiag = opt(o, "divdiag", 0) == 1                # also record max |div u| at every sample
    policy = opt(o, "dt", "adaptive")                  # "adaptive" (WaterLily) or "fixed"
    dt_fixed = opt(o, "dt_fixed", 0.25)                # grid units: CFL dt_fixed at U = 1
    warm, = tgv3_sim(32, T)
    advance!(warm, Inf, policy; dt=dt_fixed, max_steps=opt(o, "warm", 3))
    tgv3_diag(warm)
    warm = nothing; GC.gc()
    rows = Any[]
    for N in Ns
        sim, ν = tgv3_sim(N, T)
        ts, eks, zs, ums, nsteps = Float64[], Float64[], Float64[], Float64[], Int[]
        d = tgv3_diag(sim)
        push!(ts, 0.0); push!(eks, d[1]); push!(zs, d[2]); push!(ums, d[3]); push!(nsteps, 0)
        divs = Float64[]
        divdiag && push!(divs, tgv3_maxdiv(sim))
        step_s, diag_s = 0.0, 0.0
        nout = ceil(Int, t_end / every - 1e-9)
        for j in 1:nout
            t_next = min(j * every, t_end)
            step_s += walltime(() -> advance!(sim, t_next, policy; dt=dt_fixed))
            diag_s += @elapsed (d = tgv3_diag(sim))
            divdiag && (diag_s += @elapsed push!(divs, tgv3_maxdiv(sim)))
            push!(ts, sim_time(sim)); push!(eks, d[1]); push!(zs, d[2]); push!(ums, d[3])
            push!(nsteps, steps_of(sim))
            isfinite(d[1]) || break
        end
        steps = steps_of(sim)
        row = Dict{String,Any}(
            "N" => N, "cells" => N^3, "dt_policy" => policy, "dt_fixed" => dt_fixed, "steps" => steps,
            "t_conv" => sim_time(sim), "seconds" => step_s, "diag_seconds" => diag_s,
            "ms_per_step" => 1e3 * step_s / steps, "ns_per_cell_step" => 1e9 * step_s / (steps * N^3),
            "dt_grid" => dt_stats(sim, 1, ν), "poisson" => poisson_stats(sim.pois.n, 1),
            "t" => ts, "ek" => eks, "enstrophy" => zs, "umax" => ums, "steps_at" => nsteps)
        divdiag && (row["max_div_grid"] = divs)
        push!(rows, row)
        @printf(stderr, "tgv3acc N=%d %s %s: %d steps, %.3f ms/step, Ek(end) %.6f\n", N, T, policy, steps,
                1e3 * step_s / steps, eks[end])
        sim = nothing; GC.gc()
        ON_GPU && (try CUDA.reclaim() catch end)
    end
    Dict{String,Any}("case" => "tgv3acc", "rows" => rows, "Re" => 1600.0, "t_end" => t_end, "every" => every,
                     "setup" => "3D Taylor-Green, box [0, 2pi]^3, Re = 1600, periodic, L = N / 2pi cells, U = 1")
end

"""Fixed sphere of B22 (fluidcraft): D cells, box length D x lateral D x lateral D, centre `upstream` D
behind the inflow on the box axis, inflow U = 1, WaterLily's exit and side boundaries (normal
velocity U . n, zero tangential gradient). `perturb` adds fluidcraft's v bump behind the sphere."""
function sphereacc_sim(D, ::Type{T}; Re=100.0, lateral=6, len=16, upstream=4.0, perturb=false,
                       mem=memtype()) where T
    U = 1.0
    ν = U * D / Re
    n = (round(Int, len * D), round(Int, lateral * D), round(Int, lateral * D))
    c = T.((upstream * D, n[2] / 2, n[3] / 2))
    R = T(D / 2)
    body = AutoBody((x, t) -> √((x[1] - c[1])^2 + (x[2] - c[2])^2 + (x[3] - c[3])^2) - R)
    px, pr, amp = T(c[1] + 0.75D), T(0.25D), perturb ? T(0.2U) : zero(T)
    u0(i, x) = i == 1 ? T(U) : i == 2 ? amp * exp(-((x[1] - px)^2 + (x[2] - c[2])^2 + (x[3] - c[3])^2) / pr^2) :
               zero(T)
    Simulation(n, (1, 0, 0), D; U, ν, body, u0, exitBC=true, λ=LAMBDA[], T, mem), body, ν, c
end

"""Force on everything inside `box` (face lines in grid units, ((x0, x1), (y0, y1), (z0, z1))) from the
steady momentum balance on its sides, as F / (U^2 area / 2): Pi_ab = u_a u_b + p delta_ab -
nu (d_a u_b + d_b u_a), interpolated to the side's face centres as fluidcraft's b22.cv_force.
`u` and `p` may be the block that `cv_block` copies, whose first index is `off + 1` of the full arrays."""
function cv_coefficients3(u, p, ν, box, area; off=(0, 0, 0))
    # u[I, a] lives at x = I - 1.5 except x_a = I_a - 2; p[I] at I - 1.5 (grid units, full indices)
    F = zeros(3)
    sh(d, k) = ntuple(i -> i == d ? k : 0, 3)
    sh2(d1, k1, d2, k2) = ntuple(i -> (i == d1 ? k1 : 0) + (i == d2 ? k2 : 0), 3)
    for a in 1:3, side in 1:2
        s = side == 2 ? 1.0 : -1.0
        ia = box[a][side] + 2 - off[a]                             # u_a[ia] sits on the side
        rng(e, k) = e == a ? ((ia + k):(ia + k)) : ((box[e][1] + 2 + k - off[e]):(box[e][2] + 1 + k - off[e]))
        pl(A, o) = A[rng(1, o[1]), rng(2, o[2]), rng(3, o[3])]
        Ua = @view u[:, :, :, a]
        ua = pl(Ua, (0, 0, 0))
        for b in 1:3
            if b == a
                pf = (pl(p, sh(a, -1)) .+ pl(p, (0, 0, 0))) ./ 2
                dadu = (pl(Ua, sh(a, 1)) .- pl(Ua, sh(a, -1))) ./ 2
                flux = ua .^ 2 .+ pf .- 2ν .* dadu
            else
                Ub = @view u[:, :, :, b]
                q00, q01 = pl(Ub, (0, 0, 0)), pl(Ub, sh(b, 1))
                qm0, qm1 = pl(Ub, sh(a, -1)), pl(Ub, sh2(a, -1, b, 1))
                ub = (q00 .+ q01 .+ qm0 .+ qm1) ./ 4
                daub = ((q00 .+ q01) .- (qm0 .+ qm1)) ./ 2
                dbua = (pl(Ua, sh(b, 1)) .- pl(Ua, sh(b, -1))) ./ 2
                flux = ua .* ub .- ν .* (daub .+ dbua)
            end
            F[b] -= s * sum(flux)
        end
    end
    F ./ (0.5 * 1.0^2 * area)
end
cv_coefficients3(sim, box, area) = cv_coefficients3(Float64.(Array(sim.flow.u)), Float64.(Array(sim.flow.p)),
                                                    Float64(sim.flow.ν), box, area)

"Host copy (Float64) of the block of u and p that the balance on `box` reads, and the index offset."
function cv_block(sim, box)
    r = ntuple(e -> (box[e][1] + 1):(box[e][2] + 3), 3)
    off = ntuple(e -> box[e][1], 3)
    Float64.(Array(sim.flow.u[r..., :])), Float64.(Array(sim.flow.p[r...])), off
end

"Momentum of the fluid in the box (grid units): each component over its faces strictly inside the box."
function box_momentum3(u, box; off=(0, 0, 0))
    m = zeros(3)
    for b in 1:3
        r = ntuple(e -> e == b ? ((box[e][1] + 3 - off[e]):(box[e][2] + 1 - off[e])) :
                              ((box[e][1] + 2 - off[e]):(box[e][2] + 1 - off[e])), 3)
        m[b] = sum(@view u[r..., b])
    end
    m
end

function case_sphereacc(::Type{T}, o) where T
    D = opt(o, "D", 16)
    Re = opt(o, "Re", 100.0)
    t_end = opt(o, "t_end", Re < 200 ? 40.0 : 150.0)
    lateral = opt(o, "lateral", 6.0)
    perturb = opt(o, "perturb", Re > 200 ? 1 : 0) == 1
    every = opt(o, "every", 1)                                    # force every this many steps
    cv_every = opt(o, "cv_every", 0)          # momentum balance every this many steps in the last cv_window
    cv_window = opt(o, "cv_window", 30.0)
    cap = opt(o, "steps", typemax(Int))
    upstream = opt(o, "upstream", 4.0)
    len = opt(o, "len", 16.0)
    kw = (; Re, lateral, perturb, upstream, len)
    warm, wbody = sphereacc_sim(8, T; kw...)
    advance!(warm, Inf, "adaptive"; max_steps=opt(o, "warm", 3))
    WaterLily.total_force(warm.flow, wbody)
    warm = nothing; GC.gc()
    sim, body, ν, c = sphereacc_sim(D, T; kw...)
    area = π * D^2 / 4
    coef(f) = 2 .* Float64.(f) ./ (sim.U^2 * area)               # fluid force on the body, F / (U^2 A / 2)
    ts, cd, cy, cz = Float64[], Float64[], Float64[], Float64[]
    box = ((round(Int, c[1] - D), round(Int, c[1] + 1.5D)), (round(Int, c[2] - D), round(Int, c[2] + D)),
           (round(Int, c[3] - D), round(Int, c[3] + D)))
    tcv, cvd, cvy, cvz, mom = Float64[], Float64[], Float64[], Float64[], Vector{Float64}[]
    step_s, force_s, n = 0.0, 0.0, 0
    while sim_time(sim) < t_end && n < cap
        step_s += walltime(() -> sim_step!(sim; remeasure=false, poisson_kwargs=POISSON_KW[]))
        n += 1
        if n % every == 0
            force_s += @elapsed begin
                f = coef(WaterLily.total_force(sim.flow, body))
                push!(ts, sim_time(sim)); push!(cd, -f[1]); push!(cy, -f[2]); push!(cz, -f[3])
            end
        end
        if cv_every > 0 && n % cv_every == 0 && sim_time(sim) >= t_end - cv_window
            ub, pb, off = cv_block(sim, box)
            f = cv_coefficients3(ub, pb, Float64(sim.flow.ν), box, area; off)
            push!(tcv, sim_time(sim)); push!(cvd, f[1]); push!(cvy, f[2]); push!(cvz, f[3])
            push!(mom, box_momentum3(ub, box; off))
        end
        isfinite(sim.flow.Δt[end]) || break
    end
    dims = collect(size(sim.flow.p) .- 2)
    cells = prod(dims)
    cv = cv_coefficients3(sim, box, area)
    fp = coef(WaterLily.pressure_force(sim.flow, body))
    res = Dict{String,Any}(
        "case" => "sphereacc", "D" => D, "Re" => Re, "lateral" => lateral, "perturb" => perturb,
        "upstream" => upstream, "len" => len,
        "dims" => dims, "cells" => cells, "centre" => collect(Float64.(c)), "steps" => n, "t_conv" => sim_time(sim),
        "seconds" => step_s, "force_seconds" => force_s, "ms_per_step" => 1e3 * step_s / n,
        "ns_per_cell_step" => 1e9 * step_s / (n * cells), "dt_grid" => dt_stats(sim, 1, ν),
        "poisson" => poisson_stats(sim.pois.n, 1), "cv_box" => [collect(b) for b in box],
        "cv_coefficients" => cv, "pressure_part_last" => -fp,
        "t" => ts, "c_d" => cd, "c_y" => cy, "c_z" => cz,
        "cv_t" => tcv, "cv_d" => cvd, "cv_y" => cvy, "cv_z" => cvz, "cv_every" => cv_every,
        # minus the rate of change of the momentum in the box over the samples, as a coefficient
        "cv_unsteady_correction" => length(tcv) > 1 ?
            collect(-(mom[end] .- mom[1]) ./ ((tcv[end] - tcv[1]) * D) .* (2 / area)) : nothing,
        "forces" => "WaterLily.total_force (kernel-weighted surface integral of p and viscous stress); " *
                    "cv_coefficients: momentum balance on the box at the end (steady cases)")
    @printf(stderr, "sphereacc D=%d Re=%g %s: %d steps, %.3f ms/step, C_D(end) %.5f, cv %.5f\n", D, Re, T, n,
            1e3 * step_s / n, isempty(cd) ? NaN : cd[end], cv[1])
    res
end

# ----------------------------------------------------------------------------- channel cases

"""Cylinder (and flag) of TH06/ST96 in grid units, walls as an immersed body; returns (solid, all, h).
`up` cells of channel are added upstream of the paper's inlet (the bodies move downstream)."""
function channel_bodies(::Type{T}; ny_fluid, wall, flag::Bool, up=0) where T
    H = 0.41
    h = H / ny_fluid
    y0, Hc = T(wall), T(ny_fluid)
    xc, yc, R = T(up + 0.2 / h), T(wall + 0.2 / h), T(0.05 / h)
    cyl = AutoBody((x, t) -> √((x[1] - xc)^2 + (x[2] - yc)^2) - R)
    walls = AutoBody((x, t) -> min(x[2] - y0, y0 + Hc - x[2]))
    solid = cyl
    if flag
        cx, cy = T(up + 0.4 / h), T(wall + 0.2 / h)     # flag [0.2, 0.6] x [0.19, 0.21]
        hx, hy = T(0.2 / h), T(0.01 / h)
        box = AutoBody((x, t) -> begin
            qx = abs(x[1] - cx) - hx
            qy = abs(x[2] - cy) - hy
            √(max(qx, zero(qx))^2 + max(qy, zero(qy))^2) + min(max(qx, qy), zero(qx))
        end)
        solid = cyl ∪ box
    end
    solid, solid ∪ walls, h
end

function channel_sim(::Type{T}; case="cyl", level=2, mem=memtype(), perturb=true, Re=0.0,
                     upstream=0.0) where T
    k = 2^level
    ny_fluid, wall = 62k, k                               # 248 + 2 x 4 = 256 cells at level 2
    # WaterLily's inlet sets the normal velocity only (the tangential one has a zero gradient), so
    # `upstream` (m) moves the inlet away from the cylinder; a multiple of 16 2^level cells
    up = 16k * round(Int, upstream / (0.41 / ny_fluid) / 16k)
    nx = (case == "flag" ? 384k : 336k) + up              # 1536 (B10) or 1344 (B2) cells
    Re = Re > 0 ? Re : case == "flag" ? 200.0 : 100.0     # Re = 20: B2 2D-1, or B10 CFD1
    solid, body, h = channel_bodies(T; ny_fluid, wall, flag=(case == "flag"), up)
    if case == "chan"                                     # the empty channel: the walls only
        y0w, Hw = T(wall), T(ny_fluid)
        body = AutoBody((x, t) -> min(x[2] - y0w, y0w + Hw - x[2]))
        solid = body
    end
    L = 0.1 / h                                           # diameter in cells
    U = 1.0                                               # Ubar
    ν = U * L / Re
    y0, Hc, Um = T(wall), T(ny_fluid), T(1.5U)
    uBC(i, x, t) = i == 1 ? max(4Um * (x[2] - y0) * (y0 + Hc - x[2]) / Hc^2, zero(T)) : zero(T)
    pert = case == "cyl" ? (0.35, 0.22) : (0.7, 0.22)     # fluidcraft's starting vortex
    px, py, pr = T(up + pert[1] / h), T(wall + pert[2] / h), T(0.03 / h)
    amp = perturb ? T(0.5U) : zero(T)
    u0(i, x) = i == 1 ? uBC(1, x, zero(T)) : amp * exp(-((x[1] - px)^2 + (x[2] - py)^2) / pr^2)
    sim = Simulation((nx, ny_fluid + 2wall), uBC, L; U, ν, body, u0, exitBC=true, λ=LAMBDA[], T, mem)
    sim, solid, h, Re, ν, up
end

"Force coefficients (2 F / (U^2 L)) on `solid`, the fluid's force on the body (drag positive)."
function coefficients(sim, solid)
    f = WaterLily.total_force(sim.flow, solid)
    -2 .* Float64.(f) ./ (sim.U^2 * sim.L)
end

"The pressure part of `coefficients` (WaterLily's pressure_force); the rest is viscous."
function pressure_coefficients(sim, solid)
    f = WaterLily.pressure_force(sim.flow, solid)
    -2 .* Float64.(f) ./ (sim.U^2 * sim.L)
end

"""The channel far from the body, from the final state: the u profile at 3/4 of the length (peak
and flow rate against Poiseuille's 1.5 Ubar and Ubar H), and the centreline pressure gradient
between 5/8 and 7/8 of the length against Poiseuille's -8 nu Um / H^2 (grid units)."""
function channel_check(sim, wall, ny_fluid, ν)
    u, p = Array(sim.flow.u), Array(sim.flow.p)
    nx = size(p, 1) - 2
    i = round(Int, 0.75nx) + 1
    col = Float64.(u[i, 2:end-1, 1])
    ys = collect(0.5:1.0:(length(col) - 0.5))
    fluid = (ys .> wall) .& (ys .< wall + ny_fluid)
    jc = wall + ny_fluid ÷ 2 + 1                         # cell row next to the centre line
    i1, i2 = round(Int, 0.625nx) + 1, round(Int, 0.875nx) + 1
    dpdx = Float64(p[i2, jc] - p[i1, jc]) / (i2 - i1)
    Dict("u_max" => maximum(col), "u_max_poiseuille" => 1.5 * sim.U,
         "flow_rate" => sum(col[fluid]), "flow_rate_poiseuille" => sim.U * ny_fluid,
         "flow_rate_all_rows" => sum(col),
         "dpdx_centreline" => dpdx, "dpdx_poiseuille" => -8ν * 1.5 * sim.U / ny_fluid^2,
         "profile_u" => col[1:max(1, length(col) ÷ 64):end])
end

"""Steady force on everything inside the box `[xa, xb] x [ya, yb]` (grid units, face lines) from
the momentum balance on its sides (momentum flux, pressure, viscous stress; rho = 1), as force
coefficients 2 F / (U^2 L). An independent check of `total_force`: it reads only fluid values."""
function cv_coefficients(sim, xa, xb, ya, yb)
    u = Float64.(Array(sim.flow.u)); p = Float64.(Array(sim.flow.p)); ν = Float64(sim.flow.ν)
    # u[i,j,1] at (i-2, j-1.5), u[i,j,2] at (i-1.5, j-2), p[i,j] at (i-1.5, j-1.5)
    side_x(X, s) = begin                             # vertical side x = X, outward normal s e_x
        i = X + 2; fx = 0.0; fy = 0.0
        for j in (ya + 2):(yb + 1)                   # cells with centres between ya and yb
            ux = u[i, j, 1]
            pf = (p[i-1, j] + p[i, j]) / 2
            dudx = (u[i+1, j, 1] - u[i-1, j, 1]) / 2
            vf = (u[i-1, j, 2] + u[i, j, 2] + u[i-1, j+1, 2] + u[i, j+1, 2]) / 4
            dvdx = ((u[i, j, 2] + u[i, j+1, 2]) - (u[i-1, j, 2] + u[i-1, j+1, 2])) / 2
            dudy = (u[i, j+1, 1] - u[i, j-1, 1]) / 2
            fx += s * (ux * ux + pf - 2ν * dudx)
            fy += s * (ux * vf - ν * (dvdx + dudy))
        end
        fx, fy
    end
    side_y(Y, s) = begin                             # horizontal side y = Y, outward normal s e_y
        j = Y + 2; fx = 0.0; fy = 0.0
        for i in (xa + 2):(xb + 1)
            v = u[i, j, 2]
            pf = (p[i, j-1] + p[i, j]) / 2
            uf = (u[i, j, 1] + u[i+1, j, 1] + u[i, j-1, 1] + u[i+1, j-1, 1]) / 4
            dudy = ((u[i, j, 1] + u[i+1, j, 1]) - (u[i, j-1, 1] + u[i+1, j-1, 1])) / 2
            dvdx = (u[i+1, j, 2] - u[i-1, j, 2]) / 2
            dvdy = (u[i, j+1, 2] - u[i, j-1, 2]) / 2
            fx += s * (uf * v - ν * (dudy + dvdx))
            fy += s * (v * v + pf - 2ν * dvdy)
        end
        fx, fy
    end
    r, l, t, b = side_x(xb, 1), side_x(xa, -1), side_y(yb, 1), side_y(ya, -1)
    fx = -(r[1] + l[1] + t[1] + b[1]); fy = -(r[2] + l[2] + t[2] + b[2])
    (2fx / (sim.U^2 * sim.L), 2fy / (sim.U^2 * sim.L))
end

"Momentum (x, y) of the fluid inside the box (grid units, rho = 1): the faces between its sides."
function box_momentum(sim, xa, xb, ya, yb)
    u = Array(sim.flow.u)
    mx = sum(Float64, @view u[(xa + 3):(xb + 1), (ya + 2):(yb + 1), 1])   # u-faces at x = xa+1 .. xb-1
    my = sum(Float64, @view u[(xa + 2):(xb + 1), (ya + 3):(yb + 1), 2])
    mx, my
end

"""Delta P = p(0.15, 0.2) - p(0.25, 0.2) of ST96 in Pa (rho = 1, Ubar = Re nu / D), from the final
pressure: bilinear at the two wall points (straddles the wall), and quadratic extrapolation along
the normal from fluid samples at 2, 3, 4 and at 4, 5, 6 cells (fluidcraft's q234 and q456)."""
function delta_p(sim, h, wall, Re, up=0)
    p = Array(sim.flow.p)
    T = eltype(p)
    yc = wall + 0.2 / h
    bil(x) = Float64(WaterLily.interp(SVector{2,T}(T(x), T(yc)), p))
    lag0(c) = [prod(-c[j] / (c[k] - c[j]) for j in eachindex(c) if j != k) for k in eachindex(c)]
    extrap(xw, nrm, cells) = sum(w * bil(xw + nrm * c) for (w, c) in zip(lag0(cells), cells))
    front, rear = up + 0.15 / h, up + 0.25 / h
    scale = (Re * 1e-3 / 0.1)^2 / sim.U^2              # grid pressure -> Pa
    Dict("bilinear" => scale * (bil(front) - bil(rear)),
         "q234" => scale * (extrap(front, -1, (2.0, 3.0, 4.0)) - extrap(rear, 1, (2.0, 3.0, 4.0))),
         "q456" => scale * (extrap(front, -1, (4.0, 5.0, 6.0)) - extrap(rear, 1, (4.0, 5.0, 6.0))))
end

function crossings(t, y)
    out = Float64[]
    for k in 1:length(y)-1
        if y[k] < 0 && y[k+1] >= 0
            push!(out, t[k] - y[k] * (t[k+1] - t[k]) / (y[k+1] - y[k]))
        end
    end
    out
end

"Mean, amplitude, max of drag and lift over the last full lift period, and the lift period (convective)."
function periodic_analysis(t, cd, cl)
    mid = (maximum(cl) + minimum(cl)) / 2
    ups = crossings(t, cl .- mid)
    out = Dict{String,Any}("c_d_max" => maximum(cd), "c_l_max" => maximum(cl),
                           "periods" => max(length(ups) - 1, 0))
    length(ups) < 3 && return out
    period = (ups[end] - ups[1]) / (length(ups) - 1)
    sel = (t .>= ups[end-1]) .& (t .< ups[end])
    d, l = cd[sel], cl[sel]
    out["period_conv"] = period
    out["drag_mean"] = (maximum(d) + minimum(d)) / 2
    out["drag_amplitude"] = (maximum(d) - minimum(d)) / 2
    out["lift_mean"] = (maximum(l) + minimum(l)) / 2
    out["lift_amplitude"] = (maximum(l) - minimum(l)) / 2
    out["c_l_max_per_cycle"] = [maximum(cl[(t .>= a) .& (t .< b)]) for (a, b) in zip(ups[1:end-1], ups[2:end])]
    out
end

function case_channel(::Type{T}, o, case) where T
    level = opt(o, "level", 2)
    Re_opt = opt(o, "Re", 0.0)                       # 20: the steady B2 2D-1 / B10 CFD1 (no start vortex)
    steady = 0 < Re_opt < 50
    t_end = opt(o, "t_end", steady ? 24.0 : case == "cyl" ? 100.0 : 200.0)
    window = opt(o, "window", steady ? 2.0 : case == "cyl" ? 20.0 : 40.0)
    cap = opt(o, "steps", typemax(Int))
    upstream = opt(o, "upstream", 0.0)               # m of channel added upstream of the inlet
    warm, = channel_sim(T; case, level, Re=Re_opt, perturb=!steady, upstream)
    advance!(warm, Inf, "adaptive"; max_steps=opt(o, "warm", 3))
    coefficients(warm, channel_bodies(T; ny_fluid=62 * 2^level, wall=2^level, flag=(case == "flag"))[1])
    warm = nothing; GC.gc()
    devsync(); t0 = time_ns()
    sim, solid, h, Re, ν, up = channel_sim(T; case, level, Re=Re_opt, perturb=!steady, upstream)
    devsync(); built = (time_ns() - t0) / 1e9
    nx, ny = size(sim.flow.p) .- 2
    # part 1: march without force output; part 2 (the analysis window): forces every step
    s1 = walltime(() -> advance!(sim, t_end - window, "adaptive"; max_steps=cap))
    steps1 = steps_of(sim)
    n_mid = length(sim.pois.n) + 1
    split = opt(o, "split", 0) == 1          # also the pressure part of the forces, every step
    # momentum balance on a box around the body, 0.05 m clear of it upstream and 0.1 m clear of
    # the walls, every cv_every steps of the window (0: only at the end of a steady run)
    cv_every = opt(o, "cv_every", 0)
    w = 2^level
    box = (round(Int, up + 0.1 / h), round(Int, up + (case == "flag" ? 0.7 : 0.4) / h),
           round(Int, w + 0.1 / h), round(Int, w + 0.3 / h))
    ts, cds, cls, cdps, clps = Float64[], Float64[], Float64[], Float64[], Float64[]
    cvd, cvl, cvd_tf, cvl_tf = Float64[], Float64[], Float64[], Float64[]
    cvm = NTuple{3,Float64}[]                # (t, momentum x, momentum y) in the box at each sample
    poisson_kwargs = POISSON_KW[]
    s2 = walltime(() -> begin
        n = 0
        while sim_time(sim) < t_end && n < cap
            sim_step!(sim; remeasure=false, poisson_kwargs)
            c = coefficients(sim, solid)
            push!(ts, sim_time(sim)); push!(cds, c[1]); push!(cls, c[2])
            if split
                cp = pressure_coefficients(sim, solid)
                push!(cdps, cp[1]); push!(clps, cp[2])
            end
            if cv_every > 0 && n % cv_every == 0
                cv = cv_coefficients(sim, box...)
                push!(cvd, cv[1]); push!(cvl, cv[2]); push!(cvd_tf, c[1]); push!(cvl_tf, c[2])
                push!(cvm, (sim_time(sim), box_momentum(sim, box...)...))
            end
            n += 1
        end
    end)
    steps2 = steps_of(sim) - steps1
    cells = nx * ny
    steps = steps1 + steps2
    res = Dict{String,Any}(
        "case" => case, "level" => level, "nx" => nx, "ny" => ny, "cells" => cells,
        "h_phys" => h, "d_over_h" => 0.1 / h, "Re" => Re, "nu_grid" => ν,
        "t_end_conv" => t_end, "window_conv" => window, "t_conv" => sim_time(sim),
        "steps" => steps, "steps_window" => steps2, "build_seconds" => built,
        "seconds" => s1 + s2, "seconds_no_forces" => s1, "seconds_window" => s2,
        "ms_per_step" => 1e3 * (s1 + s2) / steps,
        "ms_per_step_no_forces" => steps1 > 0 ? 1e3 * s1 / steps1 : nothing,
        "ms_per_step_window" => steps2 > 0 ? 1e3 * s2 / steps2 : nothing,
        "ns_per_cell_step" => 1e9 * (s1 + s2) / (steps * cells),
        "dt_grid" => dt_stats(sim, 1, ν), "poisson" => poisson_stats(sim.pois.n, 1),
        "poisson_window" => poisson_stats(sim.pois.n, n_mid),
        "dt_phys_mean" => Float64(sum(sim.flow.Δt[1:end-1]) / steps) * h / (Re * 0.01),   # Ubar = Re nu / D
        "walls" => "immersed BDIM bodies, 2^level cells thick, at y = 2^level and 2^level + 62 2^level",
        "inflow" => "parabolic, peak 1.5 Ubar; exit: WaterLily's convective exitBC",
        "history" => Dict("t_conv" => ts[1:max(1, length(ts) ÷ 2000):end],
                          "c_d" => cds[1:max(1, length(cds) ÷ 2000):end],
                          "c_l" => cls[1:max(1, length(cls) ÷ 2000):end]))
    if !isempty(ts)
        an = periodic_analysis(ts, cds, cls)
        res["analysis"] = an
        res["c_d_last"], res["c_l_last"] = cds[end], cls[end]
        if split
            res["pressure_part"] = Dict("c_d_mean" => sum(cdps) / length(cdps), "c_d_max" => maximum(cdps),
                                        "c_l_max" => maximum(clps), "c_d_last" => cdps[end],
                                        "c_l_last" => clps[end], "c_d_total_mean" => sum(cds) / length(cds))
        end
        ubar = Re * 0.01                                         # m/s: nu = 1e-3, D = 0.1
        q = 0.5 * 1000 * ubar^2 * 0.1                            # TH06 units: N/m (rho = 1000)
        if steady
            res["steady"] = Dict("c_d" => cds[end], "c_l" => cls[end],
                                 "c_d_range_window" => maximum(cds) - minimum(cds))
            # momentum balance on two boxes around the body (the second one wider)
            res["cv"] = Dict("box_grid" => collect(box), "coefficients" => collect(cv_coefficients(sim, box...)),
                             "coefficients_wide" => collect(cv_coefficients(sim, round(Int, up + 0.07 / h),
                                 round(Int, up + (case == "flag" ? 0.8 : 0.6) / h), round(Int, w + 0.06 / h),
                                 round(Int, w + 0.35 / h))))
            case == "flag" && (res["th06"] = Dict("drag" => q * cds[end], "lift" => q * cls[end]))
        elseif haskey(an, "period_conv")
            if case == "cyl"
                res["st"] = 1 / an["period_conv"]                # D f / Ubar
            else
                res["th06"] = Dict("drag_mean" => q * an["drag_mean"],
                                   "drag_amplitude" => q * an["drag_amplitude"],
                                   "lift_mean" => q * an["lift_mean"],
                                   "lift_amplitude" => q * an["lift_amplitude"],
                                   "frequency" => ubar / (0.1 * an["period_conv"]))
            end
        end
        case == "cyl" && (res["delta_p_final"] = delta_p(sim, h, 2^level, Re, up))
        if length(cvd) > 1                       # window means, with the change of momentum in the box
            (t1, mx1, my1), (t2, mx2, my2) = cvm[1], cvm[end]
            span = (t2 - t1) * sim.L / sim.U         # grid time
            k = 2 / (sim.U^2 * sim.L)
            res["cv_window"] = Dict("samples" => length(cvd), "every" => cv_every, "box_grid" => collect(box),
                                    "c_d_mean_cv" => sum(cvd) / length(cvd) - k * (mx2 - mx1) / span,
                                    "c_l_mean_cv" => sum(cvl) / length(cvl) - k * (my2 - my1) / span,
                                    "unsteady_correction" => [-k * (mx2 - mx1) / span, -k * (my2 - my1) / span],
                                    "c_d_mean_total_force" => sum(cvd_tf) / length(cvd_tf),
                                    "c_l_mean_total_force" => sum(cvl_tf) / length(cvl_tf))
        end
        res["upstream_cells"] = up
    end
    res["channel_check"] = channel_check(sim, 2^level, 62 * 2^level, ν)
    res["breakdown"] = breakdown!(sim; remeasure=false)
    @printf(stderr, "%s %s level %d: %d steps, %.3f ms/step (%.3f without forces)\n", case, T, level,
            steps, res["ms_per_step"], something(res["ms_per_step_no_forces"], NaN))
    res
end

# ----------------------------------------------------------------------------- eel

function eel_sim(::Type{T}; h=0.005, mem=memtype()) where T
    L = 1 / h                                   # cells per body length (200 at h = 0.005)
    nx, ny = round(Int, 10.24 / h), round(Int, 3.84 / h)
    U = 1.0                                     # L / T: one period is L / U grid time units
    Re = 7142.0                                 # L^2 / (nu T)
    ν = U * L / Re
    Lt = T(L)
    A = T(0.125L)
    xh = T(nx - 2.5L)                           # head 2.5 L, centroid about 2 L from the right edge
    yc = T(ny / 2)
    wh, sb, st, wt = T(0.04L), T(0.04L), T(0.95L), T(0.01L)
    width(s) = s < sb ? √max(2wh * s - s^2, zero(s)) :
               s < st ? wh - (wh - wt) * (s - sb) / (st - sb) : max(wt * (Lt - s) / (Lt - st), zero(s))
    ramp(τ) = (c = clamp(τ, zero(τ), one(τ)); c - sinpi(2c) / T(2π))
    lateral(s, t) = A * (s / Lt + T(0.03125)) / T(1.03125) * sinpi(2 * (s / Lt - t / Lt)) * ramp(t / Lt)
    sdf(ξ, t) = (s = clamp(ξ[1], zero(T), Lt); √((ξ[1] - s)^2 + ξ[2]^2) - width(s))
    tomidline(x, t) = SA[x[1] - xh, x[2] - yc - lateral(x[1] - xh, t)]   # lab -> straight body frame
    body = AutoBody(sdf, tomidline)
    Simulation((nx, ny), (0, 0), L; U, ν, body, perdir=(1, 2), λ=LAMBDA[], T, mem), ν
end

function case_eel(::Type{T}, o) where T
    h = opt(o, "h", 0.005)
    t_end = opt(o, "t_end", 11.5)
    fixed_periods = opt(o, "fixed_periods", 1.0)
    # From rest the fluid is still, so WaterLily's CFL would take Δt = 10 (its Δt_max) at the
    # start; the cap keeps the start-up steps at most one cell per step at unit speed.
    dt_cap = opt(o, "dt_cap", 1.0)
    cap = opt(o, "steps", typemax(Int))
    warm, = eel_sim(T; h)
    advance!(warm, Inf, "capped"; dt=dt_cap, remeasure=true, max_steps=opt(o, "warm", 3))
    warm = nothing; GC.gc()
    rows = Any[]
    for (policy, tend, dt) in (("capped", t_end, dt_cap), ("fixed", fixed_periods, 0.25))
        tend > 0 || continue
        sim, ν = eel_sim(T; h)
        nx, ny = size(sim.flow.p) .- 2
        body_cells = count(<(0.5), Array(sim.flow.μ₀)[2:end-1, 2:end-1, 1])
        seconds = walltime(() -> advance!(sim, tend, policy; dt, remeasure=true, max_steps=cap))
        steps = steps_of(sim)
        push!(rows, Dict{String,Any}(
            "dt_policy" => policy, "dt_cap_or_fixed" => dt, "body_cells_at_start" => body_cells,
            "nx" => nx, "ny" => ny, "cells" => nx * ny, "h" => h,
            "t_end_periods" => tend, "t_periods" => sim_time(sim), "steps" => steps,
            "steps_per_period" => steps / sim_time(sim), "seconds" => seconds,
            "ms_per_step" => 1e3 * seconds / steps, "ns_per_cell_step" => 1e9 * seconds / (steps * nx * ny),
            "dt_grid" => dt_stats(sim, 1, ν), "poisson" => poisson_stats(sim.pois.n, 1),
            "breakdown" => breakdown!(sim; remeasure=true)))
        @printf(stderr, "eel %s %s: %d steps, %.3f ms/step\n", T, policy, steps, 1e3 * seconds / steps)
    end
    Dict{String,Any}("case" => "eel", "rows" => rows, "Re" => 7142.0,
                     "setup" => "tethered eel, prescribed type-10 kinematics, periodic box 10.24 L x 3.84 L, " *
                                "AutoBody sdf + map, remeasured every step; fluidcraft's B5 swims freely")
end

# ----------------------------------------------------------------------------- main

function main(args)
    length(args) >= 2 || error("usage: bench.jl <tgv|cyl|flag|eel> <f32|f64> [key=value ...]")
    case, prec = args[1], args[2]
    T = prec == "f32" ? Float32 : prec == "f64" ? Float64 : error("precision must be f32 or f64")
    o = parse_opts(args[3:end])
    tol, itmx = opt(o, "tol", 2e-3), opt(o, "itmx", 32)
    POISSON_KW[] = (tol=tol, itmx=itmx)
    lambda = opt(o, "lambda", "quick")
    LAMBDA[] = lambda == "quick" ? quick : lambda == "cds" ? cds : error("lambda must be quick or cds")
    started = time()
    res = case == "tgv" ? case_tgv(T, o) :
          case in ("cyl", "flag", "chan") ? case_channel(T, o, case) :
          case in ("tgv3", "sphere") ? case_timing3d(T, o, case) :
          case == "tgv3acc" ? case_tgv3acc(T, o) :
          case == "sphereacc" ? case_sphereacc(T, o) :
          case == "eel" ? case_eel(T, o) : error("unknown case $case")
    res["precision"] = prec
    res["environment"] = environment()
    res["options"] = o
    res["total_seconds"] = time() - started
    res["solver"] = Dict("time_step" => "adaptive: dt = 1 / (max_cell sum of outflow face velocities + 5 nu) (grid units)",
                         "convection" => lambda == "quick" ? "QUICK with WaterLily's limiter (default)" :
                                         "central (WaterLily's cds)",
                         "poisson" => "MultiLevelPoisson V-cycles + red-black GS (4 sweeps), " *
                                      "stop when max|r| < $tol and mean|r| < $(tol / 10) (grid units) or $itmx cycles",
                         "poisson_tol" => tol, "poisson_itmx" => itmx, "lambda" => lambda,
                         "immersion" => "BDIM, eps = 1, second stage mixed once (WaterLily's mom_step!)")
    text = tojson(res)
    out = opt(o, "out", "")
    if isempty(out)
        println(text)
    else
        mkpath(dirname(abspath(out)))
        write(out, text * "\n")
    end
end

main(ARGS)
