# The neural mass model (excitatory E and inhibitory I populations with
# synaptic and gap-junction coupling) and its simulation.
#
# The state has 14 variables:
#   rE, rI           firing rates
#   vE, vI           mean membrane potentials
#   pXY, gXY         synaptic variables (four pairs: EE, IE, EI, II)
#   xE, xI           Ornstein-Uhlenbeck noise inputs
#
# With the optional third population S (slow, somatostatin-like inhibition; see
# `MassModelParameters`) there are 11 more, after those 14 so their positions stay the same:
#   rS, vS           its firing rate and mean membrane potential
#   pSE, gSE         synapses from E onto S
#   pS, gS           synapses from S onto E; the conductance is κSES * gS
#   xS               its noise input
#   pSI, gSI         synapses from I onto S
#   pIS, gIS         synapses from S onto I; the conductance is κSIS * gIS
#
# The length of the state says which model it is: `mass_model_drift` has a method for each.
#
# It is integrated with Euler-Maruyama: the same scheme as StochasticDiffEq's
# EM() with a fixed step (noise on xE, xI and xS only, multiplied by the slow gate of
# noise_gate.jl if the node has one), but on a
# stack-allocated state and without the solver's per-step overhead.

using StaticArrays

"""
    mass_model_drift(u, p) -> SVector{14}

Deterministic part of the model equations, du/dt, for state `u` and
parameters `p` (a `MassModelParameters`). The I-to-E gap-junction strength
equals the E-to-I one (κVIE = κVEI).
"""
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

"""
    mass_model_drift(u::SVector{25}, p) -> SVector{25}

The same with the third population S: the two-population equations, plus the synapses of S on E
and I, plus S's own equations. The gap junctions between S cells (κVSS) act as those
between I cells do: they only make S's rate leak, since all S cells have the same mean voltage.
"""
@inline function mass_model_drift(u::SVector{25,Float64}, p)
    @unpack τxS, κSSE, κSES, κSIS, αSE, αS, VsynSE, VsynEI, VsynII, ΔS, η_0S, τS, τE, τI,
            κSSI, κVSS, αII, αIS = p
    du = mass_model_drift(SVector{14,Float64}(ntuple(i -> @inbounds(u[i]), Val(14))), p)
    rE, rI, vE, vI = u[1], u[2], u[3], u[4]
    rS, vS, pSE, gSE, pS, gS, xS, pSI, gSI, pIS, gIS = u[15], u[16], u[17], u[18], u[19], u[20], u[21], u[22], u[23], u[24], u[25]
    κgES, κgIS = κSES * gS, κSIS * gIS
    return SVector{25,Float64}(
        du[1] - κgES * rE / τE,
        du[2] - κgIS * rI / τI,
        du[3] + κgES * (VsynEI - vE) / τE,
        du[4] + κgIS * (VsynII - vI) / τI,
        du[5], du[6], du[7], du[8], du[9], du[10], du[11], du[12], du[13], du[14],
        (1 / τS) * (-gSE * rS + 2 * rS * vS + ΔS / (τS * π)) - (gSI + κVSS) * rS / τS,
        (1 / τS) * (gSE * (VsynSE - vS) - τS^2 * π^2 * rS^2 + vS^2 + η_0S + xS) + gSI * (VsynII - vS) / τS,
        αSE * (-pSE + κSSE * rE), αSE * (-gSE + pSE),
        αS * (-pS + rS), αS * (-gS + pS),
        -xS / τxS,
        αII * (-pSI + κSSI * rI), αII * (-gSI + pSI),
        αIS * (-pIS + rS), αIS * (-gIS + pIS))
end

"""How many state variables a node with parameters `p` has: 25 with the third population, 14 without."""
number_of_states(p) = has_third_population(p) ? 25 : 14

"""
    noisy_rest_state(p, rng) -> Vector

The start of a trial: everything at rest (0) except the noise inputs, which are drawn at random.
"""
function noisy_rest_state(p, rng::AbstractRNG)
    state = zeros(number_of_states(p))
    state[13] = randn(rng)
    state[14] = randn(rng)
    has_third_population(p) && (state[21] = randn(rng))
    return state
end

"""One step's noise on a state of 14 or 25 variables: on xE and xI, and on xS if there is one."""
@inline noise_step(::Type{SVector{14,Float64}}, p, sqrt_dt, rng) =
    SVector{14,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, p.σE * sqrt_dt * randn(rng), p.σI * sqrt_dt * randn(rng))
@inline noise_step(::Type{SVector{25,Float64}}, p, sqrt_dt, rng) =
    SVector{25,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, p.σE * sqrt_dt * randn(rng), p.σI * sqrt_dt * randn(rng),
                        0, 0, 0, 0, 0, 0, p.σS * sqrt_dt * randn(rng), 0, 0, 0, 0)

"""
Which synaptic currents make up the model's output signal (the signal the
burst statistics are measured on), set from `[solver] output_currents` with
`set_output_currents!`:

- `:excitatory`: only the currents onto the E population,
  gEE(VsynEE - vE) + gEI(VsynEI - vE), and with a third population also
  κSES gS(VsynEI - vE). MEG mostly records the currents in
  pyramidal (excitatory) cells, so this is the closer match.
- `:all`: the currents onto both populations, the E ones plus
  gIE(VsynIE - vI) + gII(VsynII - vI) (and κSIS gIS(VsynII - vI)). S's own
  currents are left out. Every run before 21 Dec 2026 used this.
"""
const OUTPUT_CURRENTS = Ref(:all)

"""
    set_output_currents!(choice) -> Symbol

Set which currents make up the output signal: `"excitatory"` or `"all"`
(see `OUTPUT_CURRENTS`).
"""
function set_output_currents!(choice)
    choice = Symbol(choice)
    choice in (:all, :excitatory) ||
        throw(ArgumentError("output_currents must be \"all\" or \"excitatory\", not \"$choice\""))
    OUTPUT_CURRENTS[] = choice
    return choice
end

"""
    mass_model_current(u, p) -> Float64

The model's output signal: the synaptic currents Σ gXY (VsynXY - vX) onto
the E population only, or onto both populations, as `OUTPUT_CURRENTS` says.
"""
@inline function mass_model_current(u::SVector{14,Float64}, p)
    vE, vI, gEE, gIE, gEI, gII = u[3], u[4], u[6], u[8], u[10], u[12]
    current_onto_E = gEE * (p.VsynEE - vE) + gEI * (p.VsynEI - vE)
    OUTPUT_CURRENTS[] === :excitatory && return current_onto_E
    return current_onto_E + gIE * (p.VsynIE - vI) + gII * (p.VsynII - vI)
end

@inline function mass_model_current(u::SVector{25,Float64}, p)
    vE, vI, gS, gIS = u[3], u[4], u[20], u[25]
    current = mass_model_current(SVector{14,Float64}(ntuple(i -> @inbounds(u[i]), Val(14))), p) +
              p.κSES * gS * (p.VsynEI - vE)
    OUTPUT_CURRENTS[] === :excitatory && return current
    return current + p.κSIS * gIS * (p.VsynII - vI)
end

"""
    run_mass_model(u0, dt, time_range, p, time_span; rng, rate_E = nothing, rate_STN = nothing) -> Vector{Float64}

Euler-Maruyama integration of the neural mass model from `time_span[1]`
with step `dt` (ms), returning the output signal (`mass_model_current`) at
the times in `time_range` (which must lie on the step grid). Returns NaNs if
the state becomes non-finite. `u0` has `number_of_states(p)` values.

If `rate_E` is a vector (as long as `time_range`), it is filled with the E
firing rate rE at the same times, for `e_beta_ratio`. `rate_STN` is filled in the same way
with the rate of STN (spikes/s) if the node is in a loop with the basal ganglia. Other keywords go to `basal_ganglia_loop`.
"""
function run_mass_model(u0, dt::Real, time_range::AbstractVector, p, time_span;
                           rng::AbstractRNG = Random.default_rng(),
                           rate_E::Union{Nothing,AbstractVector} = nothing,
                           rate_STN::Union{Nothing,AbstractVector} = nothing, resting_rate_E...)
    rate_STN === nothing || has_basal_ganglia(p) || throw(ArgumentError("this node has no basal ganglia (cB is 0), so there is no STN rate"))
    check_state_length(u0, p)
    return run_mass_model(SVector{length(u0),Float64}(u0), dt, time_range, p, time_span, rng, rate_E, rate_STN, resting_rate_E)
end

"""Stop if a state does not have as many variables as a node with parameters `p`."""
check_state_length(u0, p) = length(u0) == number_of_states(p) ||
    throw(ArgumentError("a state of $(length(u0)) variables for a node that has $(number_of_states(p))"))

# the integration itself, compiled for each length of the state
function run_mass_model(u::State, dt::Real, time_range::AbstractVector, p, time_span, rng::AbstractRNG,
                        rate_E::Union{Nothing,AbstractVector}, rate_STN::Union{Nothing,AbstractVector},
                        resting_rate_E) where {State<:SVector}
    start_time = Float64(time_span[1])
    # The step number at which each output time is reached.
    output_steps = round.(Int, (time_range .- start_time) ./ dt)
    on_grid(step) = isapprox(start_time + step * dt,
                             time_range[searchsortedfirst(output_steps, step)]; rtol = 1e-9)
    all(on_grid, output_steps) || throw(ArgumentError("time_range is not on the dt grid"))

    current = Vector{Float64}(undef, length(time_range))
    sqrt_dt = sqrt(dt)
    gate = noise_gate(p, dt, rng)
    thalamus = thalamic_input(p, dt, rng)
    loop = basal_ganglia_loop(p, dt; resting_rate_E...)
    next_output = 1
    if output_steps[1] == 0
        current[1] = mass_model_current(u, p)
        rate_E === nothing || (rate_E[1] = u[1])
        rate_STN === nothing || (rate_STN[1] = loop.S)
        next_output = 2
    end
    for step in 1:output_steps[end]
        rE = u[1]
        u = u + dt * mass_model_drift(u, p) + next_factor!(gate) * noise_step(State, p, sqrt_dt, rng)
        p.cT == 0 || (u = add_thalamic_input(u, next_input!(thalamus, rE), p, dt))
        p.cB == 0 || (u = subtract_loop_input(u, next_input!(loop, rE), p, dt))
        if step == output_steps[next_output]
            value = mass_model_current(u, p)
            if !isfinite(value)
                fill!(current, NaN)
                return current
            end
            current[next_output] = value
            rate_E === nothing || (rate_E[next_output] = u[1])
            rate_STN === nothing || (rate_STN[next_output] = loop.S)
            next_output += 1
            next_output > length(output_steps) && break
        end
    end
    return current
end

"""Names of the state variables of the two-population model, in the order of the state vector."""
const MASS_MODEL_STATE_NAMES = (:rE, :rI, :vE, :vI, :pEE, :gEE, :pIE, :gIE,
                                :pEI, :gEI, :pII, :gII, :xE, :xI)

"""Names of the state variables of a node with parameters `p`, in the order of the state vector."""
state_names(p) = has_third_population(p) ?
    (MASS_MODEL_STATE_NAMES..., :rS, :vS, :pSE, :gSE, :pS, :gS, :xS, :pSI, :gSI, :pIS, :gIS) : MASS_MODEL_STATE_NAMES

"""
    run_mass_model_states(u0, dt, duration_ms, p; sample_every_ms = 1.0, rng)
        -> (times_ms, states)

The same Euler-Maruyama integration as `run_mass_model`, but keeping every
state variable instead of only the summed synaptic current. Runs from time 0
to `duration_ms` and saves the state every `sample_every_ms` (a multiple of
`dt`). `states` is time × state variables, columns in `state_names(p)` order.
Used to look at what the populations do (scripts/runs/plot_local_node.jl), not
by the fitting.
"""
function run_mass_model_states(u0, dt::Real, duration_ms::Real, p;
                               sample_every_ms::Real = 1.0,
                               rng::AbstractRNG = Random.default_rng())
    steps_per_sample = round(Int, sample_every_ms / dt)
    isapprox(steps_per_sample * dt, sample_every_ms; rtol = 1e-9) ||
        throw(ArgumentError("sample_every_ms must be a multiple of dt"))
    check_state_length(u0, p)
    n_samples = floor(Int, duration_ms / sample_every_ms) + 1
    times_ms = collect(0:n_samples - 1) .* sample_every_ms
    states = fill(NaN, n_samples, length(u0))
    fill_states!(states, SVector{length(u0),Float64}(u0), dt, steps_per_sample, p, rng)
    return times_ms, states
end

"""The integration of `run_mass_model_states`, compiled for each length of the state `u`."""
function fill_states!(states, u::State, dt::Real, steps_per_sample::Integer, p, rng::AbstractRNG) where {State<:SVector}
    states[1, :] .= u
    sqrt_dt = sqrt(dt)
    gate = noise_gate(p, dt, rng)
    thalamus = thalamic_input(p, dt, rng)
    loop = basal_ganglia_loop(p, dt)
    for sample in 2:size(states, 1)
        for _ in 1:steps_per_sample
            rE = u[1]
            u = u + dt * mass_model_drift(u, p) + next_factor!(gate) * noise_step(State, p, sqrt_dt, rng)
            p.cT == 0 || (u = add_thalamic_input(u, next_input!(thalamus, rE), p, dt))
            p.cB == 0 || (u = subtract_loop_input(u, next_input!(loop, rE), p, dt))
        end
        all(isfinite, u) || break       # blew up: the rest stays NaN
        states[sample, :] .= u
    end
    return states
end
