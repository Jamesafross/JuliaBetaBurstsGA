# The ladder of models, from two populations to every mechanism, each with a node of its own, compared on the
# same people (scripts/runs/model_ladder.jl).
#
# A rung with more settings fits a person better by luck alone. So each person's settings are chosen on one half of
# their recording and scored on the other, with other random numbers in the model, and then the other way round.

"""
The rungs in order. `run` is the fit of the rung and `older` (or `""`) an earlier fit that stands in for it, made without today's fitness terms.
`adds_to` is the rung it adds something to (`:none` for the first), `input` what differs between people next to the damping (`LADDER_STRENGTHS`), and `fit`
the options of `bfit bg search` that make it with the settings of the run `LADDER_SETTINGS_FROM`.
"""
const LADDER = [
    (key = :two, title = "2 populations", run = "Ladder_2pop", older = "", adds_to = :none, input = :none,
     fit = "--thalamus.mode=off --genotype.populations=2", optional = false),
    (key = :three, title = "3 populations", run = "Ladder_3pop", older = "", adds_to = :two, input = :none,
     fit = "--thalamus.mode=off", optional = false),
    (key = :gate, title = "3 + gate", run = "Ladder_gate", older = "Search_fresh", adds_to = :three, input = :gate,
     fit = "--thalamus.mode=off --gate.mode=per_recording", optional = false),
    (key = :one_way, title = "3 + one-way thalamus", run = "Ladder_one_way", older = "Search_thalamus", adds_to = :three, input = :one_way,
     fit = "--thalamus.mode=per_recording", optional = false),
    (key = :loop, title = "3 + loop", run = "Search_loop", older = "", adds_to = :one_way, input = :loop, fit = "", optional = false),
    (key = :short_loop, title = "3 + loop, up to 20 ms", run = "Search_loop_short", older = "", adds_to = :one_way, input = :loop, fit = "", optional = false),
    (key = :all, title = "3 + short loop + gate", run = "Ladder_all", older = "", adds_to = :short_loop, input = :loop_and_gate,
     fit = "--thalamus.max_round_trip=20 --gate.mode=per_recording", optional = true),
]

"""The run whose settings the other fits of the ladder take, so that all have the same fitness terms, MEG and size of search."""
const LADDER_SETTINGS_FROM = "Search_loop"

"""The command that fits a rung of the `LADDER`, or what to do if it comes from elsewhere."""
function ladder_command(rung)
    isempty(rung.fit) || return "bfit bg search --search.settings_from=$LADDER_SETTINGS_FROM $(rung.fit) --search.out_dir=$(rung.run)"
    rung.key === :short_loop && return "the command that bfit thalamus_sweep $LADDER_SETTINGS_FROM $(LADDER[3].older) ends with"
    return "bfit bg search --search.settings_from=$(LADDER[3].older) --gate.mode=off --thalamus.mode=loop --search.out_dir=$(rung.run)"
end

"""
    ladder_runs(project_root, args) -> Vector of (; rung, folder, stands_in)

The run folder of every rung of the `LADDER`: the one in `args` ("gate=RUN"), its own, or the older one that `stands_in` for it; `nothing` if there
is none with a finished generation.
"""
function ladder_runs(project_root::AbstractString, args)
    given = Dict{Symbol,String}()
    for arg in args
        parts = split(arg, "="; limit = 2)
        length(parts) == 2 && Symbol(parts[1]) in getproperty.(LADDER, :key) ||
            throw(ArgumentError("cannot read \"$arg\": write RUNG=RUN, with RUNG one of $(join(getproperty.(LADDER, :key), ", "))"))
        given[Symbol(parts[1])] = parts[2]
    end
    function folder_of(name)
        isempty(name) && return nothing
        folder = find_run(project_root, name)
        isdir(folder) || return nothing
        folder = best_run_in(folder)
        return latest_generation(folder) === nothing || saved_settings(folder) === nothing ? nothing : folder
    end
    return map(LADDER) do rung
        if haskey(given, rung.key)
            folder = folder_of(given[rung.key])
            folder === nothing && throw(ArgumentError("$(given[rung.key]) is not a run with a finished generation"))
            return (; rung, folder, stands_in = false)
        end
        own = folder_of(rung.run)
        return own === nothing ? (; rung, folder = folder_of(rung.older), stands_in = true) : (; rung, folder = own, stands_in = false)
    end
end

"""The run whose settings the comparison uses: the fit that the others took theirs from, otherwise the first there is, or `nothing`."""
function ladder_reference_run(runs)
    found = filter(run -> run.folder !== nothing, runs)
    isempty(found) && return nothing
    with_loop = findfirst(run -> run.rung.key === :loop, found)
    return found[something(with_loop, 1)].folder
end

"""Factors on ΔE that every rung may choose from for a person."""
const LADDER_DAMPINGS = [0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75]

"""
The strengths a person may have of each kind of input: of a gate its depth, of the one-way thalamus `cT`, of the loop `cL`. Every rung with one
input has the same two settings per person, its strength and the damping.
"""
const LADDER_STRENGTHS = (gate = 0.05:0.05:0.5, one_way = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.4, 0.6, 0.9, 1.5],
                          loop = [0.0:0.2:2.4; 3.0; 4.0; 5.0; 6.0; 8.0])

"""Fewer of each for the rung with both, which has three settings per person: depths, loop strengths and dampings."""
const LADDER_BOTH = (gate = [0.0, 0.1, 0.2, 0.3], loop = [0.0, 0.8, 1.6, 2.4, 4.0, 6.0], dampings = [0.55, 0.85, 1.0, 1.3, 1.75])

"""
    ladder_points(input) -> Vector of (; damping, depth, strength, driven)

The settings a person may have with an `input` of the `LADDER`. All include those without any (`driven = false`: no thalamic input, and depth 0).
"""
function ladder_points(input::Symbol)
    plain = [(; damping, depth = 0.0, strength = 0.0, driven = false) for damping in LADDER_DAMPINGS]
    input === :none && return plain
    input === :gate && return [plain; [(; damping, depth, strength = 0.0, driven = false) for damping in LADDER_DAMPINGS for depth in LADDER_STRENGTHS.gate]]
    input in (:one_way, :loop) && return [plain; [(; damping, depth = 0.0, strength, driven = true) for damping in LADDER_DAMPINGS for strength in LADDER_STRENGTHS[input]]]
    input === :loop_and_gate && return [plain; [(; damping, depth, strength, driven = true) for damping in LADDER_BOTH.dampings for depth in LADDER_BOTH.gate for strength in LADDER_BOTH.loop]]
    throw(ArgumentError("unknown input :$input"))
end

"""How many settings a person has of their own with an `input` of the `LADDER`."""
ladder_settings(input::Symbol) = input === :none ? 1 : input === :loop_and_gate ? 3 : 2

"""The fitted node `params` with the settings `point` (`ladder_points`) of a person. What they do not say stays as fitted, for the gate its timescale."""
function ladder_node(params, input::Symbol, point)
    node = MassModelParameters(params; gates = (), cTs = (), cLs = (), dG = point.depth, ΔE = point.damping * params.ΔE)
    point.driven || return MassModelParameters(node; cT = 0.0, cL = 0.0)
    return input === :one_way ? MassModelParameters(node; cT = point.strength, cL = 0.0) : MassModelParameters(node; cL = point.strength)
end

"""The weighted misfit of `target` (one value per statistic) to every column of `grid` (statistics × points), `Inf` where a statistic is missing."""
function ladder_misfits(grid::AbstractMatrix, target, scale, weights)
    sums = vec(sum(weights .* abs.(grid .- target) ./ scale; dims = 1))
    return ifelse.(isfinite.(sums), sums, Inf)
end

"""
    held_out_misfits(grid, repeat, people, weights) -> (; misfit, terms, chosen, in_sample)

Score one rung on every person. `grid` is statistics × points and `repeat(point)` the statistics of a point with other random numbers (NaN if it ran away).
Each of `people` has a `scale` and the `halves` of their recording, both with one value per statistic.

The point nearest to one half is scored with its repeat on the other half, and the other way round. `misfit` is the mean of both, `terms` its
statistics × people, `chosen` the two points of each person. `in_sample` is the misfit of the nearest points on the halves and random numbers
they were chosen with: how far it is below `misfit` is what the choice gained by luck. A point that runs away in its repeat is used for nobody.
"""
function held_out_misfits(grid::AbstractMatrix, repeat, people, weights)
    grid = copy(grid)
    again = Dict{Int,Vector{Float64}}()
    while true
        chosen = [Tuple(argmin(ladder_misfits(grid, half, person.scale, weights)) for half in person.halves) for person in people]
        # argmin of nothing but Inf is point 1
        all(any(isfinite, ladder_misfits(grid, half, person.scale, weights)) for person in people for half in person.halves) ||
            throw(ArgumentError("activity runs away at every point of this rung"))
        new = setdiff(unique(Iterators.flatten(chosen)), keys(again))
        for point in new
            again[point] = repeat(point)
            all(isfinite, again[point]) || (grid[:, point] .= NaN)
        end
        isempty(new) || continue
        terms = reduce(hcat, map(people, chosen) do person, points
            mean(weights .* abs.(again[points[k]] .- person.halves[3 - k]) ./ person.scale for k in 1:2)
        end)
        in_sample = [mean(minimum(ladder_misfits(grid, half, person.scale, weights)) for half in person.halves) for person in people]
        return (; misfit = vec(sum(terms; dims = 1)), terms, chosen, in_sample)
    end
end

"""
The misfit of each person's halves to each other. Both halves vary by chance, and a model that is right about everyone does not, so it
would get about 0.7 of this (1/√2).
"""
halves_misfit(people, weights) = [sum(weights .* abs.(person.halves[1] .- person.halves[2]) ./ person.scale) for person in people]

"""
    paired_difference(a, b; draws = 5000, seed = 1) -> (; mean, low, high, n_better)

The mean over people of `a - b`, with the middle 95% of it over people drawn again, and for how many `a` is lower.
"""
function paired_difference(a::AbstractVector, b::AbstractVector; draws::Integer = 5000, seed::Integer = 1)
    length(a) == length(b) || throw(ArgumentError("not the same people: $(length(a)) and $(length(b))"))
    differences = a .- b
    rng = Xoshiro(seed)
    drawn = [mean(rand(rng, differences, length(differences))) for _ in 1:draws]
    low, high = quantile(drawn, (0.025, 0.975))
    return (; mean = mean(differences), low, high, n_better = count(<(0), differences))
end

"""The `[fitness]`, `[solver]` and other settings that must be the same for two fits to be compared, as (section, key)."""
const LADDER_SAME_SETTINGS = [
    [("fitness", key) for key in ("reference", "stats", "weights", "match", "scale", "regions", "e_beta_weight", "e_beta_band", "beta_share_target", "near_hopf_weight",
                                  "near_hopf_decay_rate", "rates_weight", "max_rate_E", "max_rate_S", "min_rate", "min_rate_E", "min_loop_gain")];
    [("solver", key) for key in ("dt", "buffer_period", "sampling_rate", "trial_duration_ms", "output_currents", "output_band")];
    [("genotype", key) for key in ("gap_junctions", "slow_inputs", "min_noise")]]

"""The `LADDER_SAME_SETTINGS` in which two runs' settings differ, in words: "min_rate_E 0.0 instead of 3.0"."""
function ladder_setting_differences(cfg::AbstractDict, reference::AbstractDict)
    return ["$key $(cfg[section][key]) instead of $(reference[section][key])" for (section, key) in LADDER_SAME_SETTINGS if cfg[section][key] != reference[section][key]]
end
