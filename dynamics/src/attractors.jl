# What the deterministic skeleton settles into: a steady state or a limit
# cycle (a sustained oscillation). Steady states alone cannot show
# bistability between a steady state and an oscillation (as near a
# subcritical Hopf), so we also simulate from several starting states and
# see where each one ends up.

"""
An attractor reached by simulation.

- `kind`: :steady_state, :cycle or :blow_up
- `output_range`: (min, max) of the output signal on the attractor (equal for
  a steady state)
- `frequency`: oscillation frequency in Hz (0 for a steady state)
- `final_state`: the state at the end of the simulation
"""
struct Attractor
    kind::Symbol
    output_range::Tuple{Float64,Float64}
    frequency::Float64
    final_state::SVector{12,Float64}
end

"""Peak-to-peak size of the output signal on an attractor."""
amplitude(a::Attractor) = a.output_range[2] - a.output_range[1]

"""
    settle(state0, params; transient = 3000.0, window = 1000.0) -> Attractor

Simulate the skeleton from `state0` for `transient` ms, then compare the
output's swing over two further windows of `window` ms. No swing: a steady
state. A swing that is shrinking: still spiralling into a steady state
(close to a Hopf this can take many seconds), so it counts as a steady
state. Otherwise a cycle, whose frequency comes from the upward crossings
of the middle of its swing.
"""
function settle(state0::AbstractVector, params; transient::Real = 3000.0, window::Real = 1000.0)
    times, states = simulate_skeleton(state0, params, transient + 2 * window; save_every = 0.1)
    all(isfinite, states) || return Attractor(:blow_up, (NaN, NaN), NaN, SVector{12}(fill(NaN, 12)))
    output = [skeleton_output(view(states, :, k), params) for k in axes(states, 2)]
    first_window = output[transient .<= times .< transient + window]
    last_window = output[times .>= transient + window]
    final_state = SVector{12,Float64}(states[:, end])
    low, high = extrema(last_window)
    swing = high - low
    earlier_swing = maximum(first_window) - minimum(first_window)
    if swing < 1e-6 * (1 + abs(high)) || swing < 0.995 * earlier_swing
        return Attractor(:steady_state, (low, high), 0.0, final_state)
    end
    centre = (low + high) / 2
    upward = count(k -> last_window[k] < centre <= last_window[k+1], 1:length(last_window)-1)
    return Attractor(:cycle, (low, high), upward / (window / 1000), final_state)
end

"""
    starting_states(steady_states) -> Vector{SVector{12}}

Where to start the simulations: rest (all zeros, as in the GA's trials,
with a tiny rate so rE, rI > 0), and each steady state pushed a little and a
lot along its leading eigenvector and in the rates.
"""
function starting_states(steady_states::Vector{SteadyState}, params)
    starts = [SVector{12,Float64}(1e-3, 1e-3, zeros(10)...)]
    for ss in steady_states
        J = Matrix(skeleton_jacobian(ss.state, params))
        values, vectors = eigen(J)
        direction = real.(vectors[:, argmax(real.(values))])
        direction = direction / norm(direction)
        for size in (1e-3, 0.3), sign in (1, -1)
            start = collect(ss.state + sign * size * norm(ss.state) * SVector{12}(direction))
            start[1:2] .= max.(start[1:2], 1e-6)   # rates stay positive
            push!(starts, SVector{12}(start))
        end
        for factor in (0.2, 3.0)
            kicked = collect(ss.state)
            kicked[1] *= factor
            kicked[2] *= factor
            push!(starts, SVector{12}(kicked))
        end
    end
    return starts
end

"""
    find_attractors(params, steady_states) -> Vector{Attractor}

The distinct attractors reached from `starting_states`. Two steady states
are the same if their rates agree; two cycles if their output ranges do.
"""
function find_attractors(params, steady_states::Vector{SteadyState})
    attractors = Attractor[]
    for start in starting_states(steady_states, params)
        a = settle(start, params)
        a.kind === :blow_up && continue
        duplicate = any(attractors) do b
            b.kind === a.kind && (a.kind === :steady_state ?
                isapprox(a.final_state[1:2], b.final_state[1:2]; rtol = 1e-3) :
                isapprox(collect(a.output_range), collect(b.output_range); rtol = 1e-2, atol = 1e-6))
        end
        duplicate || push!(attractors, a)
    end
    return attractors
end
