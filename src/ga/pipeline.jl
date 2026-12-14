# The two-stage pipeline (pipeline.jl): run the single-node GA until it is
# good enough or has stopped improving, then fit the whole-brain network
# (network_fit.jl) starting from the GA's best phenotype.
#
# This file holds the parts that decide when to switch, and the small state
# file that lets a stopped pipeline carry on: GA_data/pipeline_state.json.

"""
    pipeline_settings_from_config(cfg) -> NamedTuple

The `[pipeline]` settings:

- `target_fitness`: switch once the best elite's mean fitness is at or
  below this (0 turns it off);
- `max_generations`: switch after this many GA generations
  (0: `[ga] num_generations`);
- `plateau_generations`: switch once the best elite mean has not improved
  for this many generations (0 turns it off);
- `plateau_tolerance`: the relative drop that counts as an improvement,
  e.g. 0.01 = 1%, so noise-sized changes don't reset the count;
- `min_evaluations`: a phenotype's mean fitness counts only once it has been
  scored this many times (one lucky score is not enough);
- `network_out_dir`: output folder of the network fit;
- `network_threads`: Julia threads for the network fit (0: as many as the GA).

Keys left out take their value from `DEFAULT_PIPELINE_SETTINGS`.
"""
function pipeline_settings_from_config(cfg::AbstractDict)
    section = get(cfg, "pipeline", Dict{String,Any}())
    return NamedTuple{keys(DEFAULT_PIPELINE_SETTINGS)}(
        Tuple(get(section, String(name), default) for (name, default) in pairs(DEFAULT_PIPELINE_SETTINGS)))
end

"""
    best_elite(population; min_evaluations) -> (phenotype, index) or (nothing, nothing)

The phenotype with the lowest mean fitness among those scored at least
`min_evaluations` times. This is a steadier measure of progress than the
best single score of a generation, which is often just a lucky draw
(fitness noise is a few percent).
"""
function best_elite(population::Vector{Phenotype}; min_evaluations::Integer)
    best_index = nothing
    for (i, phenotype) in enumerate(population)
        length(phenotype.fitness_history) >= min_evaluations || continue
        if best_index === nothing || mean_fitness(phenotype) < mean_fitness(population[best_index])
            best_index = i
        end
    end
    return best_index === nothing ? (nothing, nothing) : (population[best_index], best_index)
end

"""
    generations_without_improvement(best_means; tolerance) -> Int

How many generations have passed since the best elite mean last improved,
given its value at each generation so far (`NaN` where no phenotype had
enough evaluations yet). An improvement is a value below
`(1 - tolerance) ×` the best value before it. The count starts at the
first generation with a value, so the early generations, before any
phenotype has been scored often enough, never look like a plateau.
"""
function generations_without_improvement(best_means::AbstractVector{<:Real}; tolerance::Real)
    best_so_far = Inf
    since_improvement = 0
    for value in best_means
        if isfinite(value) && value < (1 - tolerance) * best_so_far
            best_so_far = value
            since_improvement = 0
        elseif isfinite(best_so_far)
            since_improvement += 1
        end
    end
    return since_improvement
end

"""
    switch_reason(best_means, settings; n_generations_done) -> String or nothing

Why the GA should stop and hand over to the network fit, or `nothing` to
carry on. `best_means` holds the best elite mean fitness of every GA
generation so far (see `best_elite`) and `n_generations_done` how many GA
generations have run; `settings` comes from `pipeline_settings_from_config`
(with `max_generations` already filled in). The conditions are checked in
the order target, plateau, maximum.
"""
function switch_reason(best_means::AbstractVector{<:Real}, settings; n_generations_done::Integer)
    latest = isempty(best_means) ? NaN : last(best_means)
    if settings.target_fitness > 0 && isfinite(latest) && latest <= settings.target_fitness
        return "target reached: best elite mean fitness $(round(latest; digits = 3)) ≤ $(settings.target_fitness)"
    end
    if settings.plateau_generations > 0
        stalled = generations_without_improvement(best_means; tolerance = settings.plateau_tolerance)
        if stalled >= settings.plateau_generations
            return "plateau: no improvement over $(round(100 * settings.plateau_tolerance; digits = 2))% " *
                   "in the best elite mean fitness for $stalled generations"
        end
    end
    if n_generations_done >= settings.max_generations
        return "maximum of $(settings.max_generations) GA generations reached"
    end
    return nothing
end

"""
    load_pipeline_state(path) -> Dict

The saved pipeline state, or a new one (stage `"ga"`, no generations yet) if
`path` does not exist. Keys:

- `"stage"`: `"ga"` or `"network"`;
- `"generations"`, `"best_means"`: each finished GA generation and its best
  elite mean fitness (`nothing` in the file where there was none yet);
- `"switch"` (once switched): the generation, the reason and the phenotype
  file the network fit starts from.
"""
function load_pipeline_state(path::AbstractString)
    isfile(path) || return Dict{String,Any}("stage" => "ga", "generations" => Int[], "best_means" => Float64[])
    saved = JSON3.read(read(path, String), Dict{String,Any})
    saved["generations"] = Int.(saved["generations"])
    saved["best_means"] = [value === nothing ? NaN : Float64(value) for value in saved["best_means"]]
    return saved
end

"""Write the pipeline state to `path` (`NaN` saved as `null`)."""
function save_pipeline_state(path::AbstractString, state::AbstractDict)
    jsonable = copy(state)
    jsonable["best_means"] = [isfinite(value) ? value : nothing for value in state["best_means"]]
    open(io -> JSON3.pretty(io, jsonable), path, "w")
end

"""
    send_pipeline_email(email, subject, body)

Email a pipeline message if `[email]` is enabled. Never throws: a failure is
logged and the pipeline carries on.
"""
function send_pipeline_email(email, subject::AbstractString, body::AbstractString)
    email.enabled || return nothing
    try
        send_email(email, "$(email.subject_prefix) $subject", body)
        log_info("Pipeline email sent: $subject")
    catch e
        log_info("Pipeline email FAILED (the pipeline carries on): $(sprint(showerror, e))")
    end
    return nothing
end
