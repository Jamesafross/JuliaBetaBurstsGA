# How close a node is to starting to oscillate by itself (a Hopf bifurcation), in beta.
#
# With the noise off, a node settles at a fixed point. After a small push, activity
# dies away at a rate set by the eigenvalues λ of the model's linearisation there:
# -Re(λ) per second is the decay rate, |Im(λ)| / 2π the frequency. At a decay rate of
# 0 the node starts to oscillate without noise. Just before it, noise is enough to make
# large beta swings, and a small input from other regions can shift their timing, which
# is what beta connectivity in the network needs. Far beyond it, the node is a clock.
#
# The fitness term `[fitness] near_hopf_weight` × `near_hopf_penalty` asks for a node near
# that point, on either side. It is graded, not a rule a phenotype passes or fails:
# hardly any random phenotype is near the bifurcation (about 1 in 100). It needs no
# simulation (about 2 ms per phenotype).

"""The largest `near_hopf_penalty`: 1 for the decay rate plus 1 for the frequency."""
const WORST_NEAR_HOPF_PENALTY = 2.0

"""
The full state in which each synapse has settled for the rates and voltages
`z = (rE, rI, vE, vI)`, or `(rE, rI, vE, vI, rS, vS)` for a node with three populations.
"""
settled_state(z::SVector{4}, p) = SVector{14,Float64}(z[1], z[2], z[3], z[4], p.κSEE * z[1], p.κSEE * z[1],
                                                      p.κSIE * z[1], p.κSIE * z[1], p.κSEI * z[2], p.κSEI * z[2],
                                                      p.κSII * z[2], p.κSII * z[2], 0.0, 0.0)
settled_state(z::SVector{6}, p) = vcat(settled_state(z[SVector(1, 2, 3, 4)], p),
                                       SVector{13,Float64}(z[5], z[6], p.κSSE * z[1], p.κSSE * z[1], z[5], z[5], 0.0,
                                                          p.κSSI * z[2], p.κSSI * z[2], z[5], z[5], p.κAE * z[1], 0.0))

"""
    find_fixed_points(params) -> Vector of SVectors

The fixed points (rE, rI, vE, vI) of the model without noise, with (rS, vS) at the end if
there are three populations: Newton's method
from a fixed set of starting points, so the same `params` always give the same
answer. Fixed points no start leads to are missed.
"""
function find_fixed_points(params)
    starts = [SVector(rate_E, rate_I, v, v)
              for rate_E in (0.003, 0.03, 0.2) for rate_I in (0.003, 0.03, 0.2) for v in (-1.0, 0.5)]    # rates per ms
    has_third_population(params) || return find_fixed_points(params, starts, SVector(1, 2, 3, 4), SVector(1, 2))
    starts = [SVector(start..., rate_S, start[3]) for start in starts for rate_S in (0.003, 0.03)]
    return find_fixed_points(params, starts, SVector(1, 2, 3, 4, 15, 16), SVector(1, 2, 5))
end

# From `starts`, points made of the state variables `variables`, in which the firing rates are at positions `rates`
function find_fixed_points(params, starts::Vector{SVector{N,Float64}}, variables, rates) where {N}
    drift(z) = mass_model_drift(settled_state(z, params), params)[variables]
    found = SVector{N,Float64}[]
    for z in starts
        for _ in 1:60
            value = drift(z)
            jacobian = hcat(ntuple(Val(N)) do j
                h = 1e-7 * max(1e-2, abs(z[j]))
                (drift(setindex(z, z[j] + h, j)) - value) / h
            end...)
            step = all(isfinite, jacobian) && abs(det(jacobian)) > 1e-300 ? jacobian \ value : z * NaN
            all(isfinite, step) || break
            # no more than half a rate at a time, which keeps the rates positive
            z -= min(1.0, minimum(0.5 * z[k] / abs(step[k]) for k in rates)) * step
            maximum(abs, step) < 1e-11 && break
        end
        (all(isfinite, z) && maximum(abs, drift(z)) < 1e-8) || continue
        any(other -> maximum(abs, other - z) < 1e-5, found) || push!(found, z)
    end
    return found
end

"""
    leading_mode(params, fixed_point) -> (frequency, decay_rate) or nothing

The oscillation that dies away most slowly (or grows fastest) around
`fixed_point`: its frequency (Hz) and decay rate (per second, negative if it grows
by itself). `nothing` if there is no oscillation, or the node drifts away from this
fixed point without oscillating, so it never stays there.
"""
function leading_mode(params, fixed_point)
    state = settled_state(fixed_point, params)
    # not the noise, which only decays, nor the synapses from I to S and the adaptation if they do nothing
    kept = length(state) == 14 ? collect(1:12) :
           [1:12; 15:20; params.κSSI == 0 ? (24:25) : (22:25); params.κAE == 0 ? (26:25) : (26:27)]
    jacobian = zeros(length(kept), length(kept))
    for (column, j) in enumerate(kept)
        h = 1e-6 * max(1.0, abs(state[j]))
        change = mass_model_drift(setindex(state, state[j] + h, j), params) -
                 mass_model_drift(setindex(state, state[j] - h, j), params)
        jacobian[:, column] = change[kept] / 2h
    end
    all(isfinite, jacobian) || return nothing
    eigenvalues = eigvals(jacobian)
    any(λ -> imag(λ) == 0 && real(λ) > 0, eigenvalues) && return nothing
    # two equal real eigenvalues can come out as a pair with a tiny imaginary part: that is not an oscillation
    oscillating = filter(λ -> 1000 * imag(λ) / 2π > 0.01, eigenvalues)
    isempty(oscillating) && return nothing
    λ = argmax(real, oscillating)
    return (frequency = 1000 * imag(λ) / 2π, decay_rate = -1000 * real(λ))
end

"""
    near_hopf_penalty(params; max_decay_rate = 3.0, band = (13.0, 30.0)) -> Float64

How far a node is from the onset of a beta oscillation, from 0 to
`WORST_NEAR_HOPF_PENALTY`. Two parts, each from 0 to 1:

- the decay rate of its `leading_mode`: 0 up to `max_decay_rate` per second,
  growing or decaying, 1 from ten times that (logarithmic in between);
- its frequency: 0 inside `band` (Hz), 1 from an octave outside it.

With several fixed points the best one counts; without an oscillation it is the
worst value.
"""
function near_hopf_penalty(params; max_decay_rate::Real = 3.0, band = (13.0, 30.0))
    best = WORST_NEAR_HOPF_PENALTY
    for fixed_point in find_fixed_points(params)
        mode = leading_mode(params, fixed_point)
        mode === nothing && continue
        rate_part = clamp(log10(max(abs(mode.decay_rate), eps()) / max_decay_rate), 0, 1)
        frequency_part = clamp(max(log2(band[1] / mode.frequency), log2(mode.frequency / band[2])), 0, 1)
        best = min(best, rate_part + frequency_part)
    end
    return best
end
