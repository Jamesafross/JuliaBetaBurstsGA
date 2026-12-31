# A slow gate on a node's noise inputs ([gate] in config/ga/gate.toml).
#
# The MEG's beta spectrum is broad, so its beta dies away fast after a push, yet its bursts are
# longer than noise with that spectrum gives. A damped node only does both if something
# slow makes its input stronger and weaker. Here that is one hidden variable z per node,
#
#     dz = -z / τG dt + √(2 / τG) dW        (mean 0, SD 1, forgets itself in τG ms)
#
# and the noise of every population is multiplied by exp(dG z - dG²). The dG² keeps the mean
# noise power the same for every depth, so depth changes how unevenly the input comes, not
# how much there is of it. At dG = 0 the model is exactly the one without a gate.
#
# This says when the input is strong, not why: the gate is put in by hand and could stand for
# thalamic drive, arousal or input from other regions. State-dependent (multiplicative) noise as the
# source of intermittent rhythms is from Freyer et al. 2011 (J Neurosci 31:6353), where the
# node's own activity scales the noise. Here the factor is independent of the node's activity.
#
# The recordings differ in how slowly beta waxes and wanes, so a fit can give one node a gate
# per recording ([gate] mode = "per_recording"): trial 1 has the gate of recording 1, trial 2 that of
# recording 2 and so on (`recording_of_trial`), and each trial is scored against its own recording.

"""How often z is updated (ms). The update is exact whatever the step; τG is hundreds of ms."""
const GATE_STEP_MS = 1.0

"""The state of a node's gate during a simulation. Its own random numbers leave the node's noise as it is without a gate."""
mutable struct NoiseGate
    depth::Float64
    kept::Float64          # how much of z is left after one update
    kick::Float64          # the SD of what is added
    steps::Int             # time steps between updates
    until_update::Int
    z::Float64
    factor::Float64
    rng::Xoshiro
end

"""
    noise_gate(p, dt, rng) -> NoiseGate

The gate of a node with parameters `p` at the start of a trial, at a random z. It gets a random
number generator of its own, seeded from a copy of `rng`, which is not changed.
"""
function noise_gate(p, dt::Real, rng::AbstractRNG)
    p.dG == 0 && return NoiseGate(0.0, 0.0, 0.0, 1, 1, 0.0, 1.0, Xoshiro(0))
    own = Xoshiro(rand(copy(rng), UInt64))
    steps = max(1, round(Int, GATE_STEP_MS / dt))
    kept = exp(-steps * dt / p.τG)
    z = randn(own)
    return NoiseGate(p.dG, kept, sqrt(1 - kept^2), steps, steps, z, gate_factor(p.dG, z), own)
end

"""What the noise is multiplied by when the gate is at `z`."""
gate_factor(depth::Real, z::Real) = exp(depth * z - depth^2)

"""The factor for the noise of this time step (1 without a gate), after moving the gate one step on."""
@inline function next_factor!(gate::NoiseGate)
    gate.depth == 0 && return 1.0
    factor = gate.factor
    gate.until_update -= 1
    if gate.until_update == 0
        gate.z = gate.kept * gate.z + gate.kick * randn(gate.rng)
        gate.factor = gate_factor(gate.depth, gate.z)
        gate.until_update = gate.steps
    end
    return factor
end

# ---------------------------------------------------------------------------
# The gate's parameters in a fit
# ---------------------------------------------------------------------------

"""How many gates a node has in a fit: 0 (`"off"`), 1 (`"shared"`), or one per recording. Set with `set_noise_gate!`."""
const N_GATES = Ref(0)

"""Whether each recording has a gate of its own."""
const GATE_PER_RECORDING = Ref(false)

"""
The upper bound of ΔE in a fit with a gate. Without one it is 1, which is where the node of 29 Dec 2026
is damped enough for the MEG's broad spectrum, so the search needs room above it.
"""
const GATED_ΔE_MAX = 2.0

"""The gate a node starts a fit with if it had none: (depth, timescale in ms) of each gate. Set with `set_noise_gate!`."""
const START_GATES = Ref{Vector{NTuple{2,Float64}}}([])

"""
    set_noise_gate!(mode; recordings = 3, start_depth = [0.2], start_timescale = [500.0]) -> number of gates

Which gate parameters a fit has: none (`"off"`), `dG` and `τG` (`"shared"`), or `dG_k` and `τG_k` for each of
`recordings` recordings (`"per_recording"`). The start values are one number for all gates or one
per gate. Call `set_populations!` first.
"""
function set_noise_gate!(mode::AbstractString; recordings::Integer = 3, start_depth = [0.2], start_timescale = [500.0])
    mode in ("off", "shared", "per_recording") || throw(ArgumentError("unknown gate mode \"$mode\""))
    N_GATES[] = mode == "off" ? 0 : mode == "shared" ? 1 : recordings
    GATE_PER_RECORDING[] = mode == "per_recording"
    START_GATES[] = [(start_depth[min(k, end)], start_timescale[min(k, end)]) for k in 1:N_GATES[]]
    without_gate = TWO_POPULATION_BOUNDS[:ΔE]
    PARAM_BOUNDS[:ΔE] = mode == "off" ? without_gate : (without_gate[1], GATED_ΔE_MAX)
    foreach(name -> is_gate_param(name) && delete!(PARAM_BOUNDS, name), collect(keys(PARAM_BOUNDS)))
    for name in gate_params()
        PARAM_BOUNDS[name] = is_gate_timescale(name) ? GATE_TIMESCALE_BOUNDS : GATE_DEPTH_BOUNDS
    end
    return N_GATES[]
end

"""The value that the gate parameter `name` starts a fit with (`START_GATES`)."""
start_value(name::Symbol) = param_value(GATE_PER_RECORDING[] ? (; gates = START_GATES[]) :
                                        (dG = START_GATES[][1][1], τG = START_GATES[][1][2]), name)

"""The names of the gate parameters of the model in use, in order: none, `(:dG, :τG)`, or `(:dG_1, :τG_1, :dG_2, ...)`."""
gate_params() = !GATE_PER_RECORDING[] ? (N_GATES[] == 0 ? () : (:dG, :τG)) :
    Tuple(Symbol(kind, "_", k) for k in 1:N_GATES[] for kind in ("dG", "τG"))

"""Whether `name` is a parameter of a gate (`dG`, `τG`, `dG_2`, ...)."""
is_gate_param(name::Symbol) = occursin(r"^(dG|τG)(_\d+)?$", string(name))

"""Whether `name` is the timescale of a gate, which is coded on a log scale."""
is_gate_timescale(name::Symbol) = is_gate_param(name) && startswith(string(name), "τG")

"""The value of parameter `name`, also one of a recording's gate (`dG_2`) or thalamic input (`cT_2`, `cL_2`)."""
function param_value(params, name::Symbol)
    hasfield(typeof(params), name) && return getfield(params, name)
    if is_thalamus_param(name)
        kind, k = thalamus_kind(name)
        return (kind == :cT ? params.cTs : params.cLs)[k]
    end
    kind, k = match(r"^(dG|τG)_(\d+)$", string(name)).captures
    return params.gates[parse(Int, k)][kind == "dG" ? 1 : 2]
end

"""
    with_gates(params, gates) -> MassModelParameters

`params` with a gate per recording, each (depth, timescale). `dG` and `τG` become those of a typical
recording: the mean depth and the geometric mean timescale. Anything that simulates the node without a recording in mind uses them.
"""
function with_gates(params, gates)
    gates = Tuple((Float64(depth), Float64(timescale)) for (depth, timescale) in gates)
    return MassModelParameters(params; gates, dG = mean(first.(gates)), τG = exp(mean(log.(last.(gates)))))
end

"""
    with_gates_of_fit(params) -> MassModelParameters

`params` with the gates that nodes have in this fit (`set_noise_gate!`): its own if it has as many, its one
gate for every recording if it has one, and otherwise the `START_GATES`. Without gates in the fit, none.
"""
function with_gates_of_fit(params)
    n = N_GATES[]
    n == 0 && return MassModelParameters(params; dG = 0.0, τG = DEFAULT_GATE_TIMESCALE, gates = ())
    if !GATE_PER_RECORDING[]
        depth, timescale = params.dG == 0 ? only(START_GATES[]) : (params.dG, params.τG)
        return MassModelParameters(params; dG = depth, τG = timescale, gates = ())
    end
    length(params.gates) == n && return params
    return with_gates(params, params.dG == 0 ? START_GATES[] : fill((params.dG, params.τG), n))
end

"""The recording (1 to `n_recordings`) that trial number `trial` stands for: they take turns."""
recording_of_trial(trial::Integer, n_recordings::Integer) = mod1(trial, n_recordings)

"""The node as it is in trial number `trial`: with the gate and the thalamic input of that trial's recording, if it has one per recording."""
function params_of_trial(params, trial::Integer)
    of_recording(values) = values[recording_of_trial(trial, length(values))]
    if !isempty(params.gates)
        depth, timescale = of_recording(params.gates)
        params = MassModelParameters(params; dG = depth, τG = timescale, gates = ())
    end
    isempty(params.cLs) || (params = MassModelParameters(params; cL = of_recording(params.cLs), cLs = ()))
    isempty(params.cTs) && return params
    return MassModelParameters(params; cT = of_recording(params.cTs), cTs = ())
end

"""The gates of a node in words, e.g. "depth 0.21, 480 ms", one per recording with commas between."""
function fmt_gates(params)
    gates = isempty(params.gates) ? [(params.dG, params.τG)] : params.gates
    return join(("depth $(fmt(depth)), $(fmt(timescale)) ms" for (depth, timescale) in gates), "; ")
end

"""The gate and the thalamic input of a node in words, for a report: "none" if it has neither."""
function fmt_slow_input(params)
    parts = [params.dG == 0 ? "" : fmt_gates(params),
             params.cT == 0 ? "" : "strength " * join(fmt.(isempty(params.cTs) ? (params.cT,) : params.cTs), ", "),
             params.cT == 0 || params.cL == 0 ? "" : "loop " * join(fmt.(isempty(params.cLs) ? (params.cL,) : params.cLs), ", ") *
                                                     " (reticular × $(fmt(params.rL)), $(fmt(params.dL)) ms), time constants $(fmt(params.τsT)), $(fmt(params.τhT)), $(fmt(params.τAT)) ms"]
    filter!(!isempty, parts)
    return isempty(parts) ? "none" : join(parts, "; ")
end
