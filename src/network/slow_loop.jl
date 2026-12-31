# Can the coupling make slow waxing and waning by itself, without the gate of noise_gate.jl?
#
# A slow rise of the excitatory rates raises every region's long-range input, which raises the rates again. How much
# of a rise comes back is the slow loop gain,
#
#     global_coupling × d(rE) / d(long-range input),
#
# at the rates the coupled network rests at. Slow changes that all regions share are amplified by
# 1 / (1 - gain) and last longer by about as much: near 0 the coupling does nothing slowly, near 1 the network has
# slow fluctuations of its own, and above 1 it leaves that resting point.
# This assumes that every region has the same parameters and total input weight ([connectome] weight_normalisation = "region_input").

"""`params` without its gate, which the network does not have."""
without_gate(params) = MassModelParameters(params; dG = 0.0, gates = ())

"""
    slow_loop(params, global_coupling; to_excitatory = 1, to_inhibitory = 0) -> Vector of (loop_gain, fade_ms, rate_E)

At each resting point of the coupled network: the slow loop gain, how long (ms) the
slowest activity shared by all regions takes to fade to a third (`Inf` if it does not fade), and the rate of E (Hz).
`to_excitatory` and `to_inhibitory` are the shares of the input that E and I get, as in [coupling]: the input onto I holds E back, so
it usually lowers the gain. Conduction delays are left out: they are short against slow changes.
"""
function slow_loop(params, global_coupling::Real; to_excitatory::Real = 1.0, to_inhibitory::Real = 0.0)
    # all regions alike: input = G × own rate
    coupled = MassModelParameters(params; κSEE = params.κSEE + to_excitatory * global_coupling,
                                  κSIE = params.κSIE + to_inhibitory * global_coupling)
    return [slow_loop_at(settled_state(fixed_point, coupled), coupled, global_coupling; to_excitatory, to_inhibitory)
            for fixed_point in find_fixed_points(coupled)]
end

"""How the drift of the node changes with each part of its `state`: the matrix of slopes there."""
function drift_slopes(state, params)
    slopes = zeros(length(state), length(state))
    for j in eachindex(state)
        h = 1e-6 * max(1.0, abs(state[j]))
        slopes[:, j] = (mass_model_drift(setindex(state, state[j] + h, j), params) -
                        mass_model_drift(setindex(state, state[j] - h, j), params)) / 2h
    end
    return slopes
end

"""`slow_loop` at one resting `state` of the node with its coupling in it (`coupled`)."""
function slow_loop_at(state, coupled, global_coupling::Real; to_excitatory::Real = 1.0, to_inhibitory::Real = 0.0)
    slopes = drift_slopes(state, coupled)
    slowest = maximum(real, eigvals(slopes))
    push = zeros(length(state))
    push[5], push[7] = coupled.αEE * to_excitatory, coupled.αIE * to_inhibitory
    held = copy(slopes)
    held[:, 1] -= global_coupling .* push                               # the input no longer follows the rate
    loop_gain = -global_coupling * (held \ push)[1]
    return (; loop_gain, fade_ms = slowest < 0 ? -1 / slowest : Inf, rate_E = 1000 * state[1])
end

"""
    strongest_slow_loop(params, couplings; to_excitatory = 1, to_inhibitory = 0) -> coupling

Which of `couplings` has the highest slow loop gain below 1.
"""
function strongest_slow_loop(params, couplings; shares...)
    gain(coupling) = maximum((point.loop_gain for point in slow_loop(params, coupling; shares...) if isfinite(point.fade_ms)); init = -Inf)
    return argmax(gain, couplings)
end

"""The strongest coupling `best_loop_gain` tries."""
const BEST_LOOP_GAIN_UP_TO = 10.0

"""How far apart the couplings are that it tries."""
const BEST_LOOP_GAIN_STEP = 0.5

"""
    best_loop_gain(params) -> Float64

The highest slow loop gain, between 0 and 1, that the node reaches at any coupling up to `BEST_LOOP_GAIN_UP_TO`. Follows each
resting point of the node alone as the coupling grows, which is much faster than `slow_loop` at every coupling; with
several resting points the lowest result counts, as the node can be at any of them.
Its gate and thalamic input are not part of it. The input goes to E only: a share onto I mostly moves the coupling
where the gain peaks, not the peak.
"""
function best_loop_gain(params)
    fixed_points = find_fixed_points(params)
    isempty(fixed_points) && return 0.0
    return minimum(best_loop_gain_from(settled_state(point, params), params) for point in fixed_points)
end

function best_loop_gain_from(state, params)
    best = 0.0
    for coupling in BEST_LOOP_GAIN_STEP:BEST_LOOP_GAIN_STEP:BEST_LOOP_GAIN_UP_TO
        coupled = MassModelParameters(params; κSEE = params.κSEE + coupling)
        state = nearby_rest(state, coupled)
        state === nothing && break                      # the node has left this resting point
        point = slow_loop_at(state, coupled, coupling)
        point.loop_gain >= 1 && break
        isfinite(point.fade_ms) && (best = max(best, point.loop_gain))
    end
    return best
end

"""The resting state of the node next to `state` (Newton's method), or `nothing` if there is none."""
function nearby_rest(state, params)
    for _ in 1:20
        slopes = lu(drift_slopes(state, params); check = false)
        issuccess(slopes) || return nothing
        change = typeof(state)(slopes \ Vector(mass_model_drift(state, params)))
        all(isfinite, change) || return nothing
        state -= change
        maximum(abs, change ./ (1e-3 .+ abs.(state))) < 1e-7 && return state[1] > 0 ? state : nothing
    end
    return nothing
end

"""
    loop_gain_penalty(gain, target) -> Float64

How far `gain` falls short of `target`: 0 at or above it, 1 with no gain at all.
"""
loop_gain_penalty(gain::Real, target::Real) = target > 0 ? clamp((target - gain) / target, 0.0, 1.0) : 0.0
