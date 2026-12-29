# The spectrum of a node's output worked out from the equations, without simulating.
#
# Near its resting point a stable node is a linear filter of its noise inputs, so its spectrum follows from the
# model's linearisation J, the noise strengths and how the output depends on the state (c):
#
#     S(f) = Σ over noise inputs k of σ_k² |c (2πif - J)⁻¹ e_k|²
#
# It leaves out what large swings do. The slow gate on the noise makes the power wax and wane but keeps
# its mean, so it hardly changes the spectrum. It takes milliseconds, which is what the search's screen needs to find
# damped nodes with the MEG's broad beta (`shape_penalty`), where the near-Hopf term finds sharp rhythms.

"""The frequencies (Hz) `beta_spread_and_share` uses: fine in beta, coarse above it, where only the total counts."""
const SCREEN_FREQUENCIES = (beta = 13.0:0.5:30.0, above = 32.0:4.0:248.0)

"""
    linear_spectrum(params, fixed_point, frequencies) -> Vector or nothing

The power of the output (`mass_model_current`) at each of `frequencies` (Hz) for a node that stays near
`fixed_point` (as `find_fixed_points` gives them), up to a constant factor. `nothing` if it does not stay there.
"""
function linear_spectrum(params, fixed_point, frequencies)
    state = settled_state(fixed_point, params)
    n = length(state)
    jacobian, output = zeros(n, n), zeros(n)
    for j in 1:n
        h = 1e-6 * max(1.0, abs(state[j]))
        up, down = setindex(state, state[j] + h, j), setindex(state, state[j] - h, j)
        jacobian[:, j] = (mass_model_drift(up, params) - mass_model_drift(down, params)) / 2h
        output[j] = (mass_model_current(up, params) - mass_model_current(down, params)) / 2h
    end
    all(isfinite, jacobian) && maximum(real, eigvals(jacobian)) < 0 || return nothing
    noise = n == 25 ? [(13, params.σE), (14, params.σI), (21, params.σS)] : [(13, params.σE), (14, params.σI)]
    return map(frequencies) do f
        # one solve per frequency gives the response to every input: c (iω - J)⁻¹
        response = transpose(2π * im * f / 1000 * I - jacobian) \ output       # rates are per ms
        sum(σ^2 * abs2(response[k]) for (k, σ) in noise)
    end
end

"""
    beta_spread_and_share(params) -> Vector of (spread, share)

For each fixed point where the node stays by itself: over how many Hz its 13-30 Hz power is spread (as `effective_bandwidth`)
and the share of beta in the power above 13 Hz (as `beta_rhythm_share`), both from `linear_spectrum`.
"""
function beta_spread_and_share(params)
    (; beta, above) = SCREEN_FREQUENCIES
    results = NamedTuple{(:spread, :share),NTuple{2,Float64}}[]
    for fixed_point in find_fixed_points(params)
        powers = linear_spectrum(params, fixed_point, [beta; above])
        powers === nothing && continue
        in_beta = powers[1:length(beta)]
        power_in_beta = sum(in_beta) * step(beta)
        push!(results, (spread = effective_bandwidth(collect(beta), in_beta),
                        share = power_in_beta / (power_in_beta + sum(powers[length(beta) + 1:end]) * step(above))))
    end
    return results
end
