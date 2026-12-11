# Euler-Maruyama for the neural mass model: the same scheme as
# StochasticDiffEq's EM() with a fixed step (additive noise on the two
# Ornstein-Uhlenbeck inputs, u[13] and u[14]), but on a stack-allocated
# state and without the solver's per-step overhead.

using StaticArrays

@inline function mass_model_drift(u::SVector{14,Float64}, p)
    @unpack τxE, τxI, κSEE, κSIE, κSEI, κSII, αEE, αIE, αEI, αII,
            κVEE, κVEI, κVII, VsynEE, VsynIE, VsynEI, VsynII, ΔE, ΔI,
            η_0E, η_0I, τE, τI = p
    κVIE = κVEI
    rE, rI, vE, vI, pEE, gEE, pIE, gIE, pEI, gEI, pII, gII, xE, xI = u
    return SVector{14,Float64}(
        (1 / τE) * (-gEE * rE - gEI * rE - κVEE * rE - κVEI * rE + 2 * rE * vE + ΔE / (τE * π)),
        (1 / τI) * (-gII * rI - gIE * rI - κVIE * rI - κVII * rI + 2 * rI * vI + ΔI / (τI * π)),
        (1 / τE) * (gEE * (VsynEE - vE) + gEI * (VsynEI - vE) + κVEI * (vI - vE) - τE^2 * π^2 * rE^2 + vE^2 + η_0E + xE),
        (1 / τI) * (gIE * (VsynIE - vI) + gII * (VsynII - vI) + κVIE * (vE - vI) - τI^2 * π^2 * rI^2 + vI^2 + η_0I + xI),
        αEE * (-pEE + κSEE * rE), αEE * (-gEE + pEE),
        αIE * (-pIE + κSIE * rE), αIE * (-gIE + pIE),
        αEI * (-pEI + κSEI * rI), αEI * (-gEI + pEI),
        αII * (-pII + κSII * rI), αII * (-gII + pII),
        -xE / τxE, -xI / τxI)
end

@inline function mass_model_current(u::SVector{14,Float64}, p)
    vE, vI, gEE, gIE, gEI, gII = u[3], u[4], u[6], u[8], u[10], u[12]
    return gEE * (p.VsynEE - vE) + gEI * (p.VsynEI - vE) +
           gIE * (p.VsynIE - vI) + gII * (p.VsynII - vI)
end

"""
    run_mass_model(u0, dt, time_range, p, time_span; rng) -> Vector{Float64}

Euler-Maruyama integration of the neural mass model from `time_span[1]`
with step `dt` (ms), returning the summed synaptic current at the times in
`time_range` (which must lie on the step grid). Returns NaNs if the state
becomes non-finite.
"""
function run_mass_model(u0, dt::Real, time_range::AbstractVector, p, time_span;
                           rng::AbstractRNG = Random.default_rng())
    t0 = Float64(time_span[1])
    idx = round.(Int, (time_range .- t0) ./ dt)
    all(i -> isapprox(t0 + i * dt, time_range[searchsortedfirst(idx, i)]; rtol = 1e-9), idx) ||
        throw(ArgumentError("time_range is not on the dt grid"))
    out = Vector{Float64}(undef, length(time_range))
    u = SVector{14,Float64}(u0)
    sdt = sqrt(dt)
    nE, nI = p.σE * sdt, p.σI * sdt
    k = 1
    if idx[1] == 0
        out[1] = mass_model_current(u, p); k = 2
    end
    nsteps = idx[end]
    for n in 1:nsteps
        du = mass_model_drift(u, p)
        u = u + dt * du + SVector{14,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                              nE * randn(rng), nI * randn(rng))
        if n == idx[k]
            c = mass_model_current(u, p)
            if !isfinite(c)
                fill!(out, NaN)
                return out
            end
            out[k] = c
            k += 1
            k > length(idx) && break
        end
    end
    return out
end
