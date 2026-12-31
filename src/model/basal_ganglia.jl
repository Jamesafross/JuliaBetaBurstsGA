# A basal ganglia loop around a node: the subthalamic nucleus (STN, S) and the external globus pallidus (GPe, G),
# closed back onto cortex. For the longer beta bursts of Parkinson's disease.
#
# S and G are the firing-rate model of Holgado, Terry & Bogacz (2010), J Neurosci 30:12340, with its delays and its
# connection strengths in health and in parkinsonism (`STN_GPE_HEALTHY`, `STN_GPE_PARKINSONIAN`). Losing dopamine
# moves all five strengths from the first to the second: `kD` is how far, 0 to 1. In that paper cortex is a constant
# 27 spikes/s. Here that is only its mean, and it follows the rate of the node's own E population.
#
# STN then lowers the drive of E after 21.5 ms, the delay and the sign of the STN-to-cortex connection in Pavlides,
# Hogan & Bogacz (2015), PLoS Comput Biol 11:e1004609. That one connection stands for the output nucleus (GPi) and the
# thalamus. Its strength, `cB`, is what 1 spike/s of STN above its healthy resting rate takes off the drive of E.
#
# So a node has two more parameters, and none of the others is new or fitted. Equations, checks and limits: docs/src/basal_ganglia.md.

using StaticArrays

"""
The strengths of the connections of STN and GPe in health, from Holgado et al. (2010), table 3: STN to GPe (`SG`), GPe to
STN (`GS`), GPe to itself (`GG`), cortex to STN (`CS`) and striatum to GPe (`XG`).
"""
const STN_GPE_HEALTHY = (SG = 19.0, GS = 1.12, GG = 6.60, CS = 2.42, XG = 15.1)

"""The same strengths in parkinsonism (fitted there to recordings of monkeys given MPTP)."""
const STN_GPE_PARKINSONIAN = (SG = 20.0, GS = 10.7, GG = 12.3, CS = 9.2, XG = 139.4)

"""The time constants of STN and GPe (ms), and the mean rates of cortex and striatum (spikes/s), from the same paper."""
const STN_GPE = (τS = 6.0, τG = 14.0, cortex = 27.0, striatum = 2.0)

"""
The delays of the loop (ms): between STN and GPe either way and within GPe from Holgado et al. (2010), from cortex to
STN and from STN back to cortex from Pavlides et al. (2015).
"""
const LOOP_DELAYS_MS = (SG = 6.0, GS = 6.0, GG = 4.0, CS = 5.5, back = 21.5)

"""The loop is simulated in steps of at least this (ms), of which every delay is a multiple."""
const LOOP_STEP_MS = 0.1

"""The strengths after losing the share `kD` of the way from health (0) to parkinsonism (1), all five in proportion."""
stn_gpe_strengths(kD::Real) = map((healthy, ill) -> healthy + kD * (ill - healthy), STN_GPE_HEALTHY, STN_GPE_PARKINSONIAN)

"""The rate (spikes/s) that a population aims at for the input `x`: from 0 to `highest`, and `resting` without input."""
rate_for_input(x::Real, highest::Real, resting::Real) = highest / (1 + (highest - resting) / resting * exp(-4x / highest))
stn_rate(x::Real) = rate_for_input(x, 300, 17)
gpe_rate(x::Real) = rate_for_input(x, 400, 75)

"""The rates of STN and GPe (spikes/s) at rest in health, with cortex at its mean."""
const HEALTHY_RATES = let w = STN_GPE_HEALTHY, S = 20.0, G = 60.0
    for _ in 1:20_000
        S += 0.02 * (stn_rate(w.CS * STN_GPE.cortex - w.GS * G) - S)
        G += 0.02 * (gpe_rate(w.SG * S - w.GG * G - w.XG * STN_GPE.striatum) - G)
    end
    (; S, G)
end

"""STN's rate at rest in health (spikes/s), which the input back to cortex is measured from."""
const HEALTHY_STN_RATE = HEALTHY_RATES.S

"""The state of a node's basal ganglia loop during a simulation, with the recent rates that the delays need."""
mutable struct BasalGangliaLoop
    strength::Float64          # cB
    weights::NamedTuple{(:SG, :GS, :GG, :CS, :XG),NTuple{5,Float64}}
    usual_rate_E::Float64      # E's rate at rest without the loop, which counts as cortex's mean
    S::Float64
    G::Float64
    past_S::Vector{Float64}    # the last rates, in a circle
    past_G::Vector{Float64}
    past_cortex::Vector{Float64}
    delays::NamedTuple{(:SG, :GS, :GG, :CS, :back),NTuple{5,Int}}
    position::Int
    step_ms::Float64
    steps::Int                 # time steps of the node per step of the loop
    until_update::Int
    input::Float64
end

"""Whether a node with parameters `p` is in a loop with the basal ganglia."""
has_basal_ganglia(p) = p.cB != 0

"""
    resting_rate_E(p) -> Float64

The mean rate of E (spikes per ms) of a node with parameters `p` by itself: without noise, thalamic input or loop, over the last of 3 s.
"""
function resting_rate_E(p; dt::Real = 0.02)
    u = SVector{number_of_states(p),Float64}(zeros(number_of_states(p)))
    n = round(Int, 3000 / dt)
    total = 0.0
    for step in 1:n
        u += dt * mass_model_drift(u, p)
        step > 2n ÷ 3 && (total += u[1])
    end
    return total / (n - 2n ÷ 3)
end

"""
    basal_ganglia_loop(p, dt; usual_rate_E = resting_rate_E(p)) -> BasalGangliaLoop

The loop of a node with parameters `p` at the start of a trial, at its healthy resting rates. `usual_rate_E` is the
rate of E that drives STN as in the published model. Give that of the unchanged node to see what a change to the node does to STN.
"""
function basal_ganglia_loop(p, dt::Real; usual_rate_E::Real = has_basal_ganglia(p) ? resting_rate_E(p) : 1.0)
    has_basal_ganglia(p) && !(usual_rate_E > 0) && throw(ArgumentError("a node whose E population is silent can't drive the basal ganglia"))
    steps = max(1, round(Int, LOOP_STEP_MS / dt))
    step_ms = steps * dt
    delays = map(delay -> max(1, round(Int, delay / step_ms)), LOOP_DELAYS_MS)
    n = maximum(delays)
    (; S, G) = HEALTHY_RATES
    return BasalGangliaLoop(p.cB, stn_gpe_strengths(p.kD), usual_rate_E, S, G, fill(S, n), fill(G, n),
                            fill(STN_GPE.cortex, n), delays, 1, step_ms, steps, steps, 0.0)
end

"""The value `steps_back` updates ago in a circle whose oldest value is at `position`."""
@inline function delayed(past::Vector{Float64}, position::Int, steps_back::Int)
    index = position - steps_back
    return @inbounds past[index < 1 ? index + length(past) : index]
end

"""
STN's rate `steps_back` updates of the loop ago, above its healthy resting rate (spikes/s). This is all that the way back to
cortex needs from the basal ganglia, so thalamic populations can take the place of the fixed delay by being driven with it.
"""
@inline stn_above_rest(loop::BasalGangliaLoop, steps_back::Int) = delayed(loop.past_S, loop.position, steps_back) - HEALTHY_STN_RATE

"""What the loop takes off the drive of E in this time step, after moving STN and GPe on with E's rate `rE` (spikes per ms)."""
@inline function next_input!(loop::BasalGangliaLoop, rE::Real)
    input = loop.input
    loop.until_update -= 1
    if loop.until_update == 0
        loop.until_update = loop.steps
        advance_loop!(loop, rE)
        loop.input = loop.strength * stn_above_rest(loop, loop.delays.back)
    end
    return input
end

"""One Euler step of STN and GPe."""
function advance_loop!(loop::BasalGangliaLoop, rE::Real)
    w, d, at = loop.weights, loop.delays, loop.position
    into_S = w.CS * delayed(loop.past_cortex, at, d.CS) - w.GS * delayed(loop.past_G, at, d.GS)
    into_G = w.SG * delayed(loop.past_S, at, d.SG) - w.GG * delayed(loop.past_G, at, d.GG) - w.XG * STN_GPE.striatum
    loop.S += loop.step_ms / STN_GPE.τS * (stn_rate(into_S) - loop.S)
    loop.G += loop.step_ms / STN_GPE.τG * (gpe_rate(into_G) - loop.G)
    @inbounds loop.past_S[at] = loop.S
    @inbounds loop.past_G[at] = loop.G
    @inbounds loop.past_cortex[at] = STN_GPE.cortex * rE / loop.usual_rate_E
    loop.position = at == length(loop.past_S) ? 1 : at + 1
    return loop
end

"""The state `u` of a node after a time step `dt` in which the loop took `input` off the drive of E."""
@inline subtract_loop_input(u::SVector, input::Real, p, dt::Real) = setindex(u, u[3] - dt * input / p.τE, 3)
