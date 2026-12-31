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
    return map(find_fixed_points(coupled)) do fixed_point
        state = settled_state(fixed_point, coupled)
        jacobian = zeros(length(state), length(state))
        for j in eachindex(state)
            h = 1e-6 * max(1.0, abs(state[j]))
            jacobian[:, j] = (mass_model_drift(setindex(state, state[j] + h, j), coupled) -
                              mass_model_drift(setindex(state, state[j] - h, j), coupled)) / 2h
        end
        slowest = maximum(real, eigvals(jacobian))
        push = zeros(length(state))
        push[5], push[7] = params.αEE * to_excitatory, params.αIE * to_inhibitory
        held = copy(jacobian)
        held[:, 1] -= global_coupling .* push                           # the input no longer follows the rate
        loop_gain = -global_coupling * (held \ push)[1]
        (; loop_gain, fade_ms = slowest < 0 ? -1 / slowest : Inf, rate_E = 1000 * fixed_point[1])
    end
end

"""
    strongest_slow_loop(params, couplings; to_excitatory = 1, to_inhibitory = 0) -> coupling

Which of `couplings` has the highest slow loop gain below 1.
"""
function strongest_slow_loop(params, couplings; shares...)
    gain(coupling) = maximum((point.loop_gain for point in slow_loop(params, coupling; shares...) if isfinite(point.fade_ms)); init = -Inf)
    return argmax(gain, couplings)
end
