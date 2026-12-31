# Whether a node's populations fire at plausible rates.
#
# Nothing in the burst statistics looks at the firing rates, so a fit can match the MEG with
# inhibitory cells that fire more slowly than the pyramidal cells. In recordings from single
# cells it is the other way round: in human cortex, fast-spiking cells fire about four times as
# fast as regular-spiking ones (about 2 against under 0.5 Hz, in sleep; Peyrache et al. 2012,
# PNAS 109:1731). The fitness term `[fitness] rates_weight` × `rates_penalty` asks for
# that order, for E and S not to fire too fast, and, with `[fitness] min_rate` above 0, for no
# population to fall silent: without the floor a fit can meet the other parts by quietening S or
# I (node #10 of 29 Dec 2026 with η_0S = -5: S 27 → 5 Hz, beta kept, penalty lower), which makes
# the minimum synaptic strengths pointless. The limits are loose choices, not measurements.
# Like the near-Hopf term it is worked out without simulating.

"""The most each part of `rates_penalty` can add: a rate four times too high (or too low)."""
const MAX_RATE_PART = 2.0

"""The largest `rates_penalty` without a floor (`min_rate = 0`): `MAX_RATE_PART` for each of its three parts."""
const WORST_RATES_PENALTY = 3 * MAX_RATE_PART

"""
    worst_rates_penalty(n_populations, min_rate; min_rate_E = 0, min_loop_gain = 0) -> Float64

The largest `rates_penalty` a node of `n_populations` can get: `WORST_RATES_PENALTY`, plus
`MAX_RATE_PART` for each population's floor when `min_rate > 0` (only E's if just `min_rate_E > 0`) and 1 when `min_loop_gain > 0`.
"""
worst_rates_penalty(n_populations::Integer, min_rate::Real; min_rate_E::Real = 0.0, min_loop_gain::Real = 0.0) =
    WORST_RATES_PENALTY + (min_rate > 0 ? n_populations : min_rate_E > 0 ? 1 : 0) * MAX_RATE_PART + (min_loop_gain > 0)

"""
    resting_rates(params) -> Vector of rates

The firing rates (Hz) of the populations, (E, I) or (E, I, S), at each fixed point of the
model without noise (`find_fixed_points`).
"""
resting_rates(params) = [1000 .* (length(z) == 4 ? (z[1], z[2]) : (z[1], z[2], z[5])) for z in find_fixed_points(params)]

"""
    rates_penalty(rates; max_rate_E = 10, max_rate_S = 20, min_rate = 0, min_rate_E = 0) -> Float64
    rates_penalty(params; the same, min_loop_gain = 0, loop_gain_to_inhibitory = 0) -> Float64

How implausible the firing `rates` (Hz) of (E, I) or (E, I, S) are. The sum of

- how far I fires below E,
- how far E fires above `max_rate_E`,
- how far S fires above `max_rate_S`,
- with `min_rate > 0`, how far each population fires below `min_rate`,
- with `min_rate_E` above `min_rate`, how far E fires below `min_rate_E` instead,

each in doublings (1 = a factor of two), 0 when the rate is on the right side and at
most `MAX_RATE_PART`. From `params` it uses the `resting_rates`: with several fixed
points the worst one counts, since the node can be at any of them, and without one it
is `worst_rates_penalty`.

With `min_loop_gain > 0` a node that hardly answers input from other regions counts too: up to 1 more
(`loop_gain_penalty` of its `best_loop_gain`, with `loop_gain_to_inhibitory` times as much of the input onto I).
"""
function rates_penalty(rates::Tuple; max_rate_E::Real = 10.0, max_rate_S::Real = 20.0,
                       min_rate::Real = 0.0, min_rate_E::Real = 0.0)
    too_high(rate, limit) = clamp(log2(rate / limit), 0.0, MAX_RATE_PART)
    penalty = too_high(rates[1], rates[2]) + too_high(rates[1], max_rate_E)
    length(rates) == 2 || (penalty += too_high(rates[3], max_rate_S))
    floors = (max(min_rate, min_rate_E), ntuple(_ -> min_rate, length(rates) - 1)...)
    penalty += sum(floor > 0 ? too_high(floor, rate) : 0.0 for (floor, rate) in zip(floors, rates))
    return penalty
end
function rates_penalty(params; min_rate::Real = 0.0, min_rate_E::Real = 0.0, min_loop_gain::Real = 0.0,
                       loop_gain_to_inhibitory::Real = 0.0, limits...)
    penalty = maximum((rates_penalty(rates; min_rate, min_rate_E, limits...) for rates in resting_rates(params)); init = -Inf)
    isfinite(penalty) || return worst_rates_penalty(has_third_population(params) ? 3 : 2, min_rate; min_rate_E, min_loop_gain)
    min_loop_gain > 0 || return penalty
    return penalty + loop_gain_penalty(best_loop_gain(params; to_inhibitory = loop_gain_to_inhibitory), min_loop_gain)
end
