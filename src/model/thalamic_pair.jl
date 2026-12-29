# A thalamic pair that drives the node ([thalamus] in config/ga/thalamus.toml): relay cells T and
# reticular cells R, each a QIF mean field like the node's own populations.
#
# T excites R (AMPA), R inhibits T through a fast and a slow synapse (GABA-A and GABA-B) and itself, and both have
# a low-threshold (T-type) calcium current, which lets them fire a burst after they have been inhibited. With noise the
# pair fires in irregular bursts, and its rate drives E and, half as strongly, I. Nothing goes back from
# the node to the pair, and S gets no input from it.
#
# The pair is one fixed parameter set, `THALAMIC_PAIR`, picked from 4000 random ones because it bursts irregularly by
# itself and gives a damped node MEG-like bursts. It is an example, not a measurement. Only the
# strength of its input, `cT`, is fitted: burst statistics can't pin down 18 more parameters.
#
# Sources and differences are in docs/src/thalamus.md.

"""
The parameters of the thalamic pair (times in ms, the rest in the node's dimensionless units): η excitability centres, Δ widths,
τ membrane time constants; strengths kE (T to R), kA and kB (R to T, GABA-A and GABA-B), kR (R to R); T-type
conductances gT and gTR, with half-activation vm, half-inactivation vh, slope km and inactivation time constant τh; noise SD σ and time constant τx.
"""
const THALAMIC_PAIR = (ηT = 2.0102, ΔT = 0.37624, τT = 17.653, ηR = -3.6181, ΔR = 2.5761, τR = 21.124,
                       kE = 92.440, kA = 16.070, kB = 1.0212, kR = 2.9218, gT = 1.8586, gTR = 0.38881,
                       vm = 0.16467, vh = -1.9810, km = 0.54319, τh = 149.67, σ = 0.82690, τx = 5.0)

"""The mean and SD of the relay rate (per ms) after its synapse, which `cT` is measured in: from 40 simulations of 60 s."""
const THALAMIC_RATE = (mean = 0.00507, sd = 0.00475)

"""The pair is simulated in steps of at least this (ms)."""
const THALAMIC_STEP_MS = 0.04

"""The decay of the synapse from the relay cells onto the node (ms), which has a rise as long."""
const THALAMIC_SYNAPSE_MS = 5.0

logistic(x::Real) = 1 / (1 + exp(-x))

"""
    thalamic_drift(u, p = THALAMIC_PAIR) -> SVector{14}

du/dt of the pair without its noise. The state: rates and voltages of T and R; the synapses T to R, R to T
fast, R to T slow (two stages), and R to R (each fast one from R has a shared first stage and a second); T-current availability of T and R; noise of T and R.
"""
@inline function thalamic_drift(u::SVector{14,Float64}, p = THALAMIC_PAIR)
    rT, vT, rR, vR, aE, sA, bB, sB, aR, sR, hT, hR, xT, xR = u
    # the T-current follows the mean voltage of the population
    calcium_T = p.gT * logistic((vT - p.vm) / p.km)^2 * hT
    calcium_R = p.gTR * logistic((vR - p.vm) / p.km)^2 * hR
    gE, gA, gB, gR = p.kE * aE, p.kA * sA, p.kB * sB, p.kR * sR
    return SVector{14,Float64}(
        (p.ΔT / (π * p.τT) + 2rT * vT - rT * (gA + gB + calcium_T)) / p.τT,
        (vT^2 + p.ηT - (π * p.τT * rT)^2 + gA * (-10 - vT) + gB * (-14 - vT) + calcium_T * (12 - vT) + xT) / p.τT,
        (p.ΔR / (π * p.τR) + 2rR * vR - rR * (gE + gR + calcium_R)) / p.τR,
        (vR^2 + p.ηR - (π * p.τR * rR)^2 + gE * (10 - vR) + gR * (-10 - vR) + calcium_R * (12 - vR) + xR) / p.τR,
        (rT - aE) / 3,
        (aR - sA) / 5, (rR - bB) / 80, (bB - sB) / 80, (rR - aR) / 2, (aR - sR) / 5,
        (logistic((p.vh - vT) / p.km) - hT) / p.τh, (logistic((p.vh - vR) / p.km) - hR) / p.τh,
        -xT / p.τx, -xR / p.τx)
end

"""The state of the thalamic input to a node during a simulation, with random numbers of its own."""
mutable struct ThalamicInput
    strength::Float64
    state::SVector{14,Float64}
    synapse::NTuple{2,Float64}
    step_ms::Float64
    steps::Int                 # time steps of the node per step of the pair
    until_update::Int
    input::Float64
    rng::Xoshiro
end

"""
    thalamic_input(p, dt, rng) -> ThalamicInput

The thalamic input of a node with parameters `p` at the start of a trial. Its generator is seeded from a copy
of `rng`, which is not changed, so the node's own noise is the same with and without it.
"""
function thalamic_input(p, dt::Real, rng::AbstractRNG)
    rest = SVector{14,Float64}(0.01, -1, 0.01, -1, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0, 0)
    p.cT == 0 && return ThalamicInput(0.0, rest, (0.0, 0.0), 0.0, 1, 1, 0.0, Xoshiro(0))
    own = Xoshiro(hash((rand(copy(rng), UInt64), "thalamus")))
    steps = max(1, round(Int, THALAMIC_STEP_MS / dt))
    # at its usual rate until the pair has settled, which takes less than the discarded start of a trial
    synapse = (THALAMIC_RATE.mean, THALAMIC_RATE.mean)
    return ThalamicInput(p.cT, rest, synapse, steps * dt, steps, steps, 0.0, own)
end

"""The input to E for this time step (I gets half), after moving the pair on: `cT` × the relay rate in SDs from its mean."""
@inline function next_input!(thalamus::ThalamicInput)
    input = thalamus.input
    thalamus.until_update -= 1
    if thalamus.until_update == 0
        thalamus.until_update = thalamus.steps
        advance_pair!(thalamus)
        thalamus.input = thalamus.strength * (thalamus.synapse[2] - THALAMIC_RATE.mean) / THALAMIC_RATE.sd
    end
    return input
end

"""One Euler-Maruyama step of the pair and of the synapse that carries its relay rate."""
function advance_pair!(thalamus::ThalamicInput)
    h, u, rng = thalamus.step_ms, thalamus.state, thalamus.rng
    kick = THALAMIC_PAIR.σ * sqrt(2h / THALAMIC_PAIR.τx)
    u += h * thalamic_drift(u)
    u = setindex(setindex(u, u[13] + kick * randn(rng), 13), u[14] + kick * randn(rng), 14)
    first_stage, second_stage = thalamus.synapse
    first_stage += h / THALAMIC_SYNAPSE_MS * (u[1] - first_stage)
    second_stage += h / THALAMIC_SYNAPSE_MS * (first_stage - second_stage)
    thalamus.state, thalamus.synapse = u, (first_stage, second_stage)
    return thalamus
end

"""The state `u` of a node after a time step `dt` with thalamic input `input`, which acts on the voltages of E and, by half, of I."""
@inline add_thalamic_input(u::SVector, input::Real, p, dt::Real) =
    setindex(setindex(u, u[3] + dt * input / p.τE, 3), u[4] + dt * input / 2p.τI, 4)

# ---------------------------------------------------------------------------
# Its strength in a fit
# ---------------------------------------------------------------------------

"""The strength of the thalamic input a node starts a fit with if it had none, or `nothing` if it is not fitted. Set with `set_thalamus!`."""
const START_THALAMUS = Ref{Union{Nothing,Float64}}(nothing)

"""
    set_thalamus!(mode; start_strength = 0.4)

Whether a fit has the thalamic pair: `"off"`, or `"pair"`, which gives the strength of its input, `cT`, a gene.
Call `set_populations!` and `set_noise_gate!` first.
"""
function set_thalamus!(mode::AbstractString; start_strength::Real = 0.4)
    mode in ("off", "pair") || throw(ArgumentError("unknown thalamus mode \"$mode\""))
    delete!(PARAM_BOUNDS, :cT)
    START_THALAMUS[] = nothing
    mode == "off" && return nothing
    PARAM_BOUNDS[:cT] = THALAMIC_STRENGTH_BOUNDS
    PARAM_BOUNDS[:ΔE] = (TWO_POPULATION_BOUNDS[:ΔE][1], GATED_ΔE_MAX)     # damped nodes, as with a gate
    return START_THALAMUS[] = Float64(start_strength)
end

"""The parameter of the thalamic input, if it is fitted."""
thalamus_params() = START_THALAMUS[] === nothing ? () : (:cT,)

"""`params` with the thalamic input that nodes have in this fit: their own, the start value if they had none, or none at all."""
with_thalamus_of_fit(params) = START_THALAMUS[] === nothing ? MassModelParameters(params; cT = 0.0) :
    params.cT == 0 ? MassModelParameters(params; cT = START_THALAMUS[]) : params
