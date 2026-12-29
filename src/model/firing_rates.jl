# Whether a node's populations fire at plausible rates.
#
# Nothing in the burst statistics looks at the firing rates, so a fit can match the MEG with
# inhibitory cells that fire more slowly than the pyramidal cells. In recordings from single
# cells it is the other way round: in human cortex, fast-spiking cells fire about four times as
# fast as regular-spiking ones (about 2 against under 0.5 Hz, in sleep; Peyrache et al. 2012,
# PNAS 109:1731). The fitness term `[fitness] rates_weight` × `rates_penalty` asks for
# that order, and for E and S not to fire too fast. The upper limits are loose choices, not
# measurements. Like the near-Hopf term it is worked out without simulating.

"""The most each part of `rates_penalty` can add: a rate four times too high."""
const MAX_RATE_PART = 2.0

"""The largest `rates_penalty`: `MAX_RATE_PART` for each of its three parts."""
const WORST_RATES_PENALTY = 3 * MAX_RATE_PART

"""
    resting_rates(params) -> Vector of rates

The firing rates (Hz) of the populations, (E, I) or (E, I, S), at each fixed point of the
model without noise (`find_fixed_points`).
"""
resting_rates(params) = [1000 .* (length(z) == 4 ? (z[1], z[2]) : (z[1], z[2], z[5])) for z in find_fixed_points(params)]

"""
    rates_penalty(rates; max_rate_E = 10, max_rate_S = 20) -> Float64
    rates_penalty(params; max_rate_E = 10, max_rate_S = 20) -> Float64

How implausible the firing `rates` (Hz) of (E, I) or (E, I, S) are. The sum of

- how far I fires below E,
- how far E fires above `max_rate_E`,
- how far S fires above `max_rate_S`,

each in doublings (1 = a factor of two), 0 when the rate is on the right side and at
most `MAX_RATE_PART`. From `params` it uses the `resting_rates`: with several fixed
points the worst one counts, since the node can be at any of them, and without one it
is `WORST_RATES_PENALTY`.
"""
function rates_penalty(rates::Tuple; max_rate_E::Real = 10.0, max_rate_S::Real = 20.0)
    too_high(rate, limit) = clamp(log2(rate / limit), 0.0, MAX_RATE_PART)
    penalty = too_high(rates[1], rates[2]) + too_high(rates[1], max_rate_E)
    return length(rates) == 2 ? penalty : penalty + too_high(rates[3], max_rate_S)
end
rates_penalty(params; limits...) =
    maximum((rates_penalty(rates; limits...) for rates in resting_rates(params)); init = -Inf) |>
    penalty -> isfinite(penalty) ? penalty : WORST_RATES_PENALTY
