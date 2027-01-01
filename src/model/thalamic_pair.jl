# A thalamic pair that drives the node ([thalamus] in config/ga/thalamus.toml): relay cells T and
# reticular cells R, each a QIF mean field like the node's own populations.
#
# T excites R (AMPA), R inhibits T through a fast and a slow synapse (GABA-A and GABA-B) and itself, and both have
# a low-threshold (T-type) calcium current, which lets them fire a burst after they have been inhibited. With noise the
# pair fires in irregular bursts, and its rate drives E and, half as strongly, I. S gets no input from it.
#
# The loop can be closed ([thalamus] mode = "loop"): E's rate then goes back to T and R, `dL` ms later. The T-type current makes the
# pair answer to how strong the beta rhythm in E's rate is, not only to E's mean rate, so that strong beta calls up
# more thalamic bursts. At loop strength `cL` = 0 the pair only drives the node.
#
# The pair is one fixed parameter set, `THALAMIC_PAIR`, picked from 4000 random ones because it bursts irregularly by
# itself and gives a damped node MEG-like bursts. It is an example, not a measurement. Of the pair without a loop only the
# strength of its input, `cT` (or one per recording), is fitted: burst statistics can't pin down 18 more parameters. With the
# loop three time constants are too, those that decide how tall bursts are and how long beta stays strong.
#
# Sources and differences are in docs/src/thalamus.md.

"""
The parameters of the thalamic pair (times in ms, the rest in the node's dimensionless units): η excitability centres, Δ widths,
τ membrane time constants; strengths kE (T to R), kA and kB (R to T, GABA-A, which decays with τA, and GABA-B), kR (R to R); T-type
conductances gT and gTR, with half-activation vm, half-inactivation vh, slope km and inactivation time constant τh; noise SD σ and time constant τx.
"""
const THALAMIC_PAIR = (ηT = 2.0102, ΔT = 0.37624, τT = 17.653, ηR = -3.6181, ΔR = 2.5761, τR = 21.124,
                       kE = 92.440, kA = 16.070, τA = 5.0, kB = 1.0212, kR = 2.9218, gT = 1.8586, gTR = 0.38881,
                       vm = 0.16467, vh = -1.9810, km = 0.54319, τh = 149.67, σ = 0.82690, τx = 5.0)

"""The mean and SD of the relay rate (per ms) after its synapse, which `cT` is measured in, for `THALAMIC_PAIR`: from 40 simulations of 60 s."""
const THALAMIC_RATE = (mean = 0.00507, sd = 0.00475)

"""The pair is simulated in steps of at least this (ms)."""
const THALAMIC_STEP_MS = 0.04

"""
How far a voltage or rate of the pair may move by its own growth in one step: a step is cut into parts while it would be more. When many
cells fire at once their rate shoots up and down within about τ / |v|, 0.1 ms or less. A fixed step jumped over that and ended in infinity,
although the equations have no such solutions.
"""
const MAX_PAIR_GROWTH = 0.1

"""How many sets of time constants `relay_rate_of` remembers."""
const MAX_RELAY_RATES = 1000

const RELAY_RATES = Dict{NTuple{3,Float64},typeof(THALAMIC_RATE)}()
const RELAY_RATES_LOCK = ReentrantLock()

"""
    relay_rate_of(p) -> (mean, sd)

`THALAMIC_RATE` for a node whose thalamic pair may have other time constants (`τhT`, `τAT`, `τsT`), without a loop: from two minutes of
simulation with fixed random numbers. Takes a fraction of a second, once per set of time constants.
"""
function relay_rate_of(p)
    constants = (p.τhT, p.τAT, p.τsT)
    constants == (DEFAULT_THALAMIC_LOOP.τhT, DEFAULT_THALAMIC_LOOP.τAT, DEFAULT_THALAMIC_LOOP.τsT) && return THALAMIC_RATE
    return lock(RELAY_RATES_LOCK) do
        length(RELAY_RATES) >= MAX_RELAY_RATES && empty!(RELAY_RATES)
        get!(() -> measure_relay_rate(p), RELAY_RATES, constants)
    end
end

function measure_relay_rate(p; settle_ms = 2000.0, duration_ms = 120_000.0)
    thalamus = ThalamicInput(1.0, THALAMIC_REST, (THALAMIC_RATE.mean, THALAMIC_RATE.mean), THALAMIC_STEP_MS, 1, 1, 0.0, Xoshiro(1),
                             no_return_path(), pair_of(p), p.τsT, THALAMIC_RATE)
    n_settle, n = round.(Int, (settle_ms, duration_ms) ./ THALAMIC_STEP_MS)
    total = squares = 0.0
    for step in 1:(n_settle + n)
        advance_pair!(thalamus, 0.0)
        step > n_settle || continue
        rate = thalamus.synapse[2]
        total += rate
        squares += rate^2
    end
    average = total / n
    return (mean = average, sd = sqrt(max(squares / n - average^2, 0.0)))
end

"""The pair of a node with parameters `p`: `THALAMIC_PAIR` with the node's time constants."""
pair_of(p) = merge(THALAMIC_PAIR, (τh = p.τhT, τA = p.τAT))

"""The state the pair starts a trial in. It settles in less than the discarded start of the trial."""
const THALAMIC_REST = SVector{14,Float64}(0.01, -1, 0.01, -1, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0, 0)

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
        (aR - sA) / p.τA, (rR - bB) / 80, (bB - sB) / 80, (rR - aR) / 2, (aR - sR) / 5,
        (logistic((p.vh - vT) / p.km) - hT) / p.τh, (logistic((p.vh - vR) / p.km) - hR) / p.τh,
        -xT / p.τx, -xR / p.τx)
end

"""The decay of the synapses from E onto the pair (ms), as of those from T onto R."""
const CORTICOTHALAMIC_SYNAPSE_MS = 3.0

"""The way from E back to the pair: E's rate in the last `dL` ms, relative to its usual one, and the synapse it ends in."""
mutable struct ReturnPath
    strength::Float64          # onto T
    ratio::Float64             # onto R, as a multiple of that
    usual_rate::Float64
    on_the_way::Vector{Float64}
    position::Int
    synapse::Float64
end

no_return_path() = ReturnPath(0.0, 0.0, 1.0, Float64[], 1, 0.0)

"""The return path of a node with parameters `p`, with a pair that is updated every `step_ms`."""
function return_path(p, step_ms::Real)
    p.cL == 0 && return no_return_path()
    return ReturnPath(p.cL, p.rL, resting_rate_E(p), zeros(max(1, round(Int, p.dL / step_ms))), 1, 0.0)
end

"""The current onto the relay cells for the pair's next step of `step_ms`, now that E fires at `rate_E`: 0 at its usual rate."""
@inline function returned_current!(path::ReturnPath, rate_E::Real, step_ms::Real)
    path.strength == 0 && return 0.0
    arriving = path.on_the_way[path.position]
    path.on_the_way[path.position] = rate_E / path.usual_rate - 1
    path.position = path.position == length(path.on_the_way) ? 1 : path.position + 1
    path.synapse += step_ms / CORTICOTHALAMIC_SYNAPSE_MS * (arriving - path.synapse)
    return path.strength * path.synapse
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
    back::ReturnPath
    pair::typeof(THALAMIC_PAIR)
    synapse_ms::Float64
    usual_rate::typeof(THALAMIC_RATE)     # of the relay cells without a loop
end

"""
    thalamic_input(p, dt, rng) -> ThalamicInput

The thalamic input of a node with parameters `p` at the start of a trial. Its generator is seeded from a copy
of `rng`, which is not changed, so the node's own noise is the same with and without it.
"""
function thalamic_input(p, dt::Real, rng::AbstractRNG)
    p.cT == 0 && return ThalamicInput(0.0, THALAMIC_REST, (0.0, 0.0), 0.0, 1, 1, 0.0, Xoshiro(0), no_return_path(),
                                       THALAMIC_PAIR, 1.0, THALAMIC_RATE)
    own = Xoshiro(hash((rand(copy(rng), UInt64), "thalamus")))
    steps = max(1, round(Int, THALAMIC_STEP_MS / dt))
    # at its usual rate until the pair has settled, which takes less than the discarded start of a trial
    usual_rate = relay_rate_of(p)
    synapse = (usual_rate.mean, usual_rate.mean)
    return ThalamicInput(p.cT, THALAMIC_REST, synapse, steps * dt, steps, steps, 0.0, own, return_path(p, steps * dt),
                         pair_of(p), p.τsT, usual_rate)
end

"""
The input to E for this time step (I gets half), after moving the pair on: `cT` × the relay rate in SDs from its mean. `rate_E` is
E's rate now, which matters only with a loop.
"""
@inline function next_input!(thalamus::ThalamicInput, rate_E::Real = 0.0)
    input = thalamus.input
    thalamus.until_update -= 1
    if thalamus.until_update == 0
        thalamus.until_update = thalamus.steps
        advance_pair!(thalamus, returned_current!(thalamus.back, rate_E, thalamus.step_ms))
        thalamus.input = thalamus.strength * (thalamus.synapse[2] - thalamus.usual_rate.mean) / thalamus.usual_rate.sd
    end
    return input
end

"""
One Euler-Maruyama step of the pair, with `current` from E onto T, and of the synapse that carries its relay rate. While the cells fire
a volley it is taken in parts (`MAX_PAIR_GROWTH`). The noise, which is slower, gets its kick at the end.
"""
function advance_pair!(thalamus::ThalamicInput, current::Real)
    h, u, rng, pair = thalamus.step_ms, thalamus.state, thalamus.rng, thalamus.pair
    first_stage, second_stage = thalamus.synapse
    left = h
    while left > 0
        part = min(left, longest_step(u, pair))
        u += part * thalamic_drift(u, pair)
        if current != 0
            u = setindex(setindex(u, u[2] + part * current / pair.τT, 2), u[4] + part * thalamus.back.ratio * current / pair.τR, 4)
        end
        first_stage += part / thalamus.synapse_ms * (u[1] - first_stage)
        second_stage += part / thalamus.synapse_ms * (first_stage - second_stage)
        left -= part
    end
    kick = pair.σ * sqrt(2h / pair.τx)
    u = setindex(setindex(u, u[13] + kick * randn(rng), 13), u[14] + kick * randn(rng), 14)
    thalamus.state, thalamus.synapse = u, (first_stage, second_stage)
    return thalamus
end

"""The longest step (ms) the pair can take from state `u`: shorter the larger the voltages and rates (`MAX_PAIR_GROWTH`)."""
@inline function longest_step(u::SVector{14,Float64}, pair)
    growth = max(2max(abs(u[2]), π * pair.τT * abs(u[1])) / pair.τT, 2max(abs(u[4]), π * pair.τR * abs(u[3])) / pair.τR)
    growth < 1e6 || return Inf      # far beyond any volley: the trial is lost already, in another way
    return MAX_PAIR_GROWTH / growth
end

"""The state `u` of a node after a time step `dt` with thalamic input `input`, which acts on the voltages of E and, by half, of I."""
@inline add_thalamic_input(u::SVector, input::Real, p, dt::Real) =
    setindex(setindex(u, u[3] + dt * input / p.τE, 3), u[4] + dt * input / 2p.τI, 4)

# ---------------------------------------------------------------------------
# Its strength in a fit
# ---------------------------------------------------------------------------

"""The choices of `[thalamus] mode`."""
const THALAMUS_MODES = ("off", "pair", "per_recording", "loop")

"""Whether with this `[thalamus] mode` a node has a value for each recording: of `cT`, or of `cL` with a loop."""
thalamus_per_recording(mode::AbstractString) = mode in ("per_recording", "loop")

"""The `[thalamus] mode` in use. Set with `set_thalamus!`."""
const THALAMUS_MODE = Ref("off")

"""The strengths `cT` of the thalamic input a node starts a fit with if it had none: one, or one per recording (`"per_recording"`)."""
const START_THALAMUS = Ref{Vector{Float64}}([])

"""The strengths `cL` of the loop a node starts a fit with if it had none, one per recording. Empty without a loop."""
const START_LOOPS = Ref{Vector{Float64}}([])

"""
    set_thalamus!(mode; start_strength = 0.4, recordings = 3, start_strengths = [0.1], start_loops = [1.5], max_round_trip = 90)

Whether a fit has the thalamic pair, and which of its parameters are genes:

- `"off"`: none
- `"pair"`: the strength of its input, `cT`
- `"per_recording"`: a strength for each of `recordings` recordings (`cT_1`, `cT_2`, ...), which start at `start_strengths`
- `"loop"`: one `cT` for all (from the first of `start_strengths`), the ratio `rL` and delay `dL` of the loop back from E, three time
  constants of the pair (`τsT`, `τhT`, `τAT`), and the strength of the loop for each recording (`cL_1`, `cL_2`, ...), which start at `start_loops`.
  `dL` stays below `max_round_trip` (ms), also in a node that starts the fit with a longer one

Start values are one for all or one each. Call `set_populations!` and `set_noise_gate!` first.
"""
function set_thalamus!(mode::AbstractString; start_strength::Real = 0.4, recordings::Integer = 3, start_strengths = [0.1], start_loops = [1.5],
                       max_round_trip::Real = THALAMIC_LOOP_BOUNDS.dL[2])
    mode in THALAMUS_MODES || throw(ArgumentError("unknown thalamus mode \"$mode\""))
    foreach(name -> is_thalamus_param(name) && delete!(PARAM_BOUNDS, name), collect(keys(PARAM_BOUNDS)))
    THALAMUS_MODE[] = mode
    for_each(values) = [Float64(values[min(k, end)]) for k in 1:recordings]
    START_THALAMUS[] = mode == "off" ? [] : mode == "pair" ? [start_strength] : mode == "loop" ? [first(start_strengths)] : for_each(start_strengths)
    START_LOOPS[] = mode == "loop" ? for_each(start_loops) : []
    mode == "off" && return thalamus_params()
    for name in thalamus_params()
        kind = first(thalamus_kind(name))
        PARAM_BOUNDS[name] = kind != :cT ? THALAMIC_LOOP_BOUNDS[kind] : mode == "pair" ? THALAMIC_STRENGTH_BOUNDS : RECORDING_STRENGTH_BOUNDS
    end
    mode == "loop" && (PARAM_BOUNDS[:dL] = (THALAMIC_LOOP_BOUNDS.dL[1], Float64(max_round_trip)))
    PARAM_BOUNDS[:ΔE] = (TWO_POPULATION_BOUNDS[:ΔE][1], GATED_ΔE_MAX)     # damped nodes, as with a gate
    return thalamus_params()
end

"""The parameters of the thalamic input that are fitted (`set_thalamus!`), in order."""
function thalamus_params()
    mode = THALAMUS_MODE[]
    mode == "off" && return ()
    mode == "pair" && return (:cT,)
    mode == "per_recording" && return Tuple(Symbol("cT_", k) for k in eachindex(START_THALAMUS[]))
    return (:cT, keys(THALAMIC_LOOP_START)..., (Symbol("cL_", k) for k in eachindex(START_LOOPS[]))...)
end

"""Whether `name` is a parameter of the thalamic input (`cT`, `cT_2`, `cL`, `cL_2`, `rL`, `dL`, `τsT`, ...)."""
is_thalamus_param(name::Symbol) = occursin(r"^((cT|cL)(_\d+)?|rL|dL|τsT|τhT|τAT)$", string(name))

"""The parameter of the pair that `name` is, and the number of its recording (0: of all): `(:cL, 2)` for `cL_2`."""
function thalamus_kind(name::Symbol)
    parts = split(string(name), "_")
    return Symbol(parts[1]), length(parts) == 1 ? 0 : parse(Int, parts[2])
end

"""Whether the parameter `name` of the thalamic input is coded on a log scale: its time constants and `cT`, except in `"pair"`, where that can be 0 (as loop strengths can)."""
is_log_thalamus_param(name::Symbol) = name in (:τsT, :τhT, :τAT) || first(thalamus_kind(name)) == :cT && (name != :cT || THALAMUS_MODE[] == "loop")

"""The value that the parameter `name` (one of `thalamus_params`) starts a fit with."""
function start_strength(name::Symbol)
    kind, k = thalamus_kind(name)
    kind == :cT && return START_THALAMUS[][max(k, 1)]
    kind == :cL && return START_LOOPS[][max(k, 1)]
    kind == :dL && return min(THALAMIC_LOOP_START.dL, mean(PARAM_BOUNDS[:dL]))      # within max_round_trip
    return THALAMIC_LOOP_START[kind]
end

"""`params` with a strength of the thalamic input per recording. `cT` becomes their mean, for anything that simulates the node without a recording in mind."""
with_strengths(params, strengths) =
    MassModelParameters(params; cTs = Tuple(Float64.(strengths)), cT = mean(Float64.(strengths)))

"""The same with a strength of the loop per recording, and `cL` their mean."""
with_loops(params, strengths) =
    MassModelParameters(params; cLs = Tuple(Float64.(strengths)), cL = mean(Float64.(strengths)))

"""
`params` with the thalamic input that nodes have in this fit: their own, the start value if they had none, or none at
all. With a value per recording, a node with only one gets that for all.
"""
function with_thalamus_of_fit(params)
    mode, starts = THALAMUS_MODE[], START_THALAMUS[]
    mode == "off" && return MassModelParameters(params; cT = 0.0, cTs = (), cL = 0.0, cLs = (), DEFAULT_THALAMIC_LOOP...)
    if mode != "loop"
        params = MassModelParameters(params; cL = 0.0, cLs = (), DEFAULT_THALAMIC_LOOP...)
        mode == "pair" && return MassModelParameters(params; cT = params.cT == 0 ? only(starts) : params.cT, cTs = ())
        length(params.cTs) == length(starts) && return params
        return with_strengths(params, params.cT == 0 ? starts : fill(params.cT, length(starts)))
    end
    params = MassModelParameters(params; cT = params.cT == 0 ? only(starts) : params.cT, cTs = ())
    loops = START_LOOPS[]
    if length(params.cLs) != length(loops)
        params = params.cL == 0 ? with_loops(MassModelParameters(params; THALAMIC_LOOP_START...), loops) : with_loops(params, fill(params.cL, length(loops)))
    end
    return MassModelParameters(params; dL = min(params.dL, PARAM_BOUNDS[:dL][2]))
end
