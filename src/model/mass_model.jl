# The neural mass model (excitatory E and inhibitory I populations with
# synaptic and gap-junction coupling) and its simulation.
#
# The state has 14 variables:
#   rE, rI           firing rates
#   vE, vI           mean membrane potentials
#   pXY, gXY         synaptic variables (four pairs: EE, IE, EI, II)
#   xE, xI           Ornstein-Uhlenbeck noise inputs
#
# It is integrated with Euler-Maruyama: the same scheme as StochasticDiffEq's
# EM() with a fixed step (additive noise on xE and xI only), but on a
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
Which synaptic currents make up the model's output signal (the signal the
burst statistics are measured on), set from `[solver] output_currents` with
`set_output_currents!`:

- `:excitatory`: only the currents onto the E population,
  gEE(VsynEE - vE) + gEI(VsynEI - vE). MEG mostly records the currents in
  pyramidal (excitatory) cells, so this is the closer match.
- `:all`: the currents onto both populations, the E ones plus
  gIE(VsynIE - vI) + gII(VsynII - vI). Every run before 21 Dec 2026 used this.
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

"""
    run_mass_model(u0, dt, time_range, p, time_span; rng, rate_E = nothing) -> Vector{Float64}

Euler-Maruyama integration of the neural mass model from `time_span[1]`
with step `dt` (ms), returning the output signal (`mass_model_current`) at
the times in `time_range` (which must lie on the step grid). Returns NaNs if
the state becomes non-finite.

If `rate_E` is a vector (as long as `time_range`), it is filled with the E
firing rate rE at the same times, for `e_beta_ratio`.
"""
function run_mass_model(u0, dt::Real, time_range::AbstractVector, p, time_span;
                           rng::AbstractRNG = Random.default_rng(),
                           rate_E::Union{Nothing,AbstractVector} = nothing)
    start_time = Float64(time_span[1])
    # The step number at which each output time is reached.
    output_steps = round.(Int, (time_range .- start_time) ./ dt)
    on_grid(step) = isapprox(start_time + step * dt,
                             time_range[searchsortedfirst(output_steps, step)]; rtol = 1e-9)
    all(on_grid, output_steps) || throw(ArgumentError("time_range is not on the dt grid"))

    current = Vector{Float64}(undef, length(time_range))
    u = SVector{14,Float64}(u0)
    noise_scale_E = p.σE * sqrt(dt)
    noise_scale_I = p.σI * sqrt(dt)
    next_output = 1
    if output_steps[1] == 0
        current[1] = mass_model_current(u, p)
        rate_E === nothing || (rate_E[1] = u[1])
        next_output = 2
    end
    for step in 1:output_steps[end]
        noise = SVector{14,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                    noise_scale_E * randn(rng), noise_scale_I * randn(rng))
        u = u + dt * mass_model_drift(u, p) + noise
        if step == output_steps[next_output]
            value = mass_model_current(u, p)
            if !isfinite(value)
                fill!(current, NaN)
                return current
            end
            current[next_output] = value
            rate_E === nothing || (rate_E[next_output] = u[1])
            next_output += 1
            next_output > length(output_steps) && break
        end
    end
    return current
end

"""Names of the 14 state variables, in the order of the state vector."""
const MASS_MODEL_STATE_NAMES = (:rE, :rI, :vE, :vI, :pEE, :gEE, :pIE, :gIE,
                                :pEI, :gEI, :pII, :gII, :xE, :xI)

"""
    run_mass_model_states(u0, dt, duration_ms, p; sample_every_ms = 1.0, rng)
        -> (times_ms, states)

The same Euler-Maruyama integration as `run_mass_model`, but keeping every
state variable instead of only the summed synaptic current. Runs from time 0
to `duration_ms` and saves the state every `sample_every_ms` (a multiple of
`dt`). `states` is time × 14, columns in `MASS_MODEL_STATE_NAMES` order.
Used to look at what the populations do (scripts/plot_local_node.jl), not
by the fitting.
"""
function run_mass_model_states(u0, dt::Real, duration_ms::Real, p;
                               sample_every_ms::Real = 1.0,
                               rng::AbstractRNG = Random.default_rng())
    steps_per_sample = round(Int, sample_every_ms / dt)
    isapprox(steps_per_sample * dt, sample_every_ms; rtol = 1e-9) ||
        throw(ArgumentError("sample_every_ms must be a multiple of dt"))
    n_samples = floor(Int, duration_ms / sample_every_ms) + 1
    times_ms = collect(0:n_samples - 1) .* sample_every_ms
    states = fill(NaN, n_samples, 14)

    u = SVector{14,Float64}(u0)
    states[1, :] .= u
    noise_scale_E = p.σE * sqrt(dt)
    noise_scale_I = p.σI * sqrt(dt)
    for sample in 2:n_samples
        for _ in 1:steps_per_sample
            noise = SVector{14,Float64}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                        noise_scale_E * randn(rng), noise_scale_I * randn(rng))
            u = u + dt * mass_model_drift(u, p) + noise
        end
        all(isfinite, u) || break       # blew up: the rest stays NaN
        states[sample, :] .= u
    end
    return times_ms, states
end
