# How far a search (search.jl) has got: which stage, how much of all the work, and the time left.
#
# The work is counted in seconds of simulation, so that stages of different kinds add up. The
# parts that do it (the screen, the sweep, a CMA-ES generation) call `progress_step!`, which does
# nothing unless a search has set `SEARCH_PROGRESS`. The state is one line of text: printed now and
# then, and kept in the file that `bfit bg` names in RUN_PROGRESS_FILE, for `bfit progress`
# and `bfit jobs`.

"""What screening one node costs, in seconds of simulation (a guess: about 25 ms on one core)."""
const SCREEN_COST = 2.5

"""One part of a search: `steps` nodes to go through, each worth `cost` seconds of simulation. `kind` groups parts of the same speed."""
mutable struct SearchStage
    name::String
    kind::Symbol           # :screen, :sweep or :cmaes
    steps::Int
    cost::Float64
    group::Int             # nodes per generation (CMA-ES; the distribution mean counts once per candidate's worth of trials), otherwise 0
    done::Int
end

"""The state of a running search (see the top of this file)."""
mutable struct SearchProgress
    stages::Vector{SearchStage}
    current::Int
    started::Float64
    last_step::Float64                    # when the last node finished
    work::Dict{Symbol,Float64}            # done since the start of this process, per kind,
    seconds::Dict{Symbol,Float64}         # and how long that took: a carried-on search has done more, but not now
    warning::String                       # shown in the line; "": none
    file::String                          # "": none
    last_write::Float64
    lock::ReentrantLock
end
SearchProgress(stages; file = get(ENV, "RUN_PROGRESS_FILE", "")) =
    SearchProgress(stages, 0, time(), time(), Dict{Symbol,Float64}(), Dict{Symbol,Float64}(), "", file, 0.0, ReentrantLock())

"""The search in progress, or `nothing` (every program but search.jl)."""
const SEARCH_PROGRESS = Ref{Union{Nothing,SearchProgress}}(nothing)

"""
    search_stages(settings, sweep_settings, cmaes_settings) -> Vector{SearchStage}

Everything a search will do, in order.
"""
function search_stages(settings, sweep_settings, cmaes_settings)
    stages = SearchStage[]
    n_starts = settings.n_starts
    if isempty(settings.start)
        solver = sweep_settings.solver_parameters
        push!(stages, SearchStage("screen", :screen, sweep_settings.n_screen, SCREEN_COST, 0, 0))
        push!(stages, SearchStage("sweep", :sweep, sweep_settings.n_samples, solver.num_trials * trial_seconds(solver), 0, 0))
    else
        n_starts = length(split(settings.start, ","))
    end
    return vcat(stages, cmaes_stages(settings, cmaes_settings, n_starts))
end

"""The CMA-ES part of `search_stages`, from `n_starts` nodes."""
function cmaes_stages(settings, cmaes_settings, n_starts::Integer)
    solver = cmaes_settings.solver_parameters
    group = cmaes_settings.population_size + (cmaes_settings.evaluate_mean ? mean_trials_factor(cmaes_settings) : 0)
    stage(name, generations) = SearchStage(name, :cmaes, generations * group, solver.num_trials * trial_seconds(solver), group, 0)
    first_part = first_part_generations(settings, cmaes_settings, n_starts)
    stages = [stage(n_starts == 1 ? "CMA-ES" : "CMA-ES start $k of $n_starts", first_part) for k in 1:n_starts]
    first_part < cmaes_settings.num_generations &&
        push!(stages, stage("CMA-ES, the best start", cmaes_settings.num_generations - first_part))
    return stages
end

"""How many generations each start gets before only the best goes on: `first_generations + extra_generations` (all of them if there is one start)."""
first_part_generations(settings, cmaes_settings, n_starts::Integer) =
    n_starts == 1 || settings.first_generations == 0 ? cmaes_settings.num_generations :
    min(settings.first_generations + settings.extra_generations, cmaes_settings.num_generations)

"""
    enter_stage!(progress, k; done = 0, io = nothing)

Go on to stage `k`, of which `done` nodes were finished by an earlier process. The stages
before it count as finished, also if they needed fewer nodes than expected.
"""
function enter_stage!(progress::SearchProgress, k::Integer; done::Integer = 0, io = nothing)
    lock(progress.lock) do
        foreach(stage -> stage.done = stage.steps, progress.stages[1:k-1])
        progress.current = k
        progress.warning = ""
        k <= length(progress.stages) && (progress.stages[k].done = clamp(done, 0, progress.stages[k].steps))
        progress.last_step = time()
        write_progress(progress; force = true)
    end
    io === nothing || print_progress(io)
    return progress
end
enter_stage!(::Nothing, args...; kwargs...) = nothing

"""Count `n` more nodes as done in the current stage (does nothing outside a search). Can be called from several threads."""
function progress_step!(n::Integer = 1)
    progress = SEARCH_PROGRESS[]
    (progress === nothing || !(1 <= progress.current <= length(progress.stages))) && return nothing
    lock(progress.lock) do
        stage = progress.stages[progress.current]
        stage.done = min(stage.done + n, stage.steps)
        now = time()
        # the first node of a kind is slow, because Julia compiles its code then: leave it out of the speed
        first_of_kind = !haskey(progress.work, stage.kind)
        progress.work[stage.kind] = first_of_kind ? 0.0 : progress.work[stage.kind] + n * stage.cost
        progress.seconds[stage.kind] = first_of_kind ? 0.0 : progress.seconds[stage.kind] + now - progress.last_step
        progress.last_step = now
        write_progress(progress)
    end
    return nothing
end

"""Show `warning` in the search's progress line from now on ("" takes it away; does nothing outside a search)."""
function set_progress_warning!(warning::AbstractString)
    progress = SEARCH_PROGRESS[]
    progress === nothing || lock(() -> progress.warning = warning, progress.lock)
    return nothing
end

"""The share of all the work that is done, 0-1."""
progress_fraction(progress::SearchProgress) =
    sum(stage.done * stage.cost for stage in progress.stages) / sum(stage.steps * stage.cost for stage in progress.stages)

"""
    seconds_left(progress) -> Float64

The time the rest will take: each stage at the speed measured for its kind, or, before one of
that kind has started, at the speed of the simulations so far. NaN if that is not known yet: how fast the
screen goes says nothing about the simulations after it.
"""
function seconds_left(progress::SearchProgress)
    speed(work, seconds) = work > 0 && seconds > 0 ? work / seconds : NaN
    simulated(sums) = sum(value for (kind, value) in sums if kind !== :screen; init = 0.0)
    overall = speed(simulated(progress.work), simulated(progress.seconds))
    total = 0.0
    for stage in progress.stages
        left = (stage.steps - stage.done) * stage.cost
        left > 0 || continue
        measured = speed(get(progress.work, stage.kind, 0.0), get(progress.seconds, stage.kind, 0.0))
        total += left / (isnan(measured) ? overall : measured)
    end
    return total
end

"""The time the current stage still needs, at the speed measured for its kind. NaN if that is not known yet."""
function stage_seconds_left(progress::SearchProgress)
    stage = progress.stages[progress.current]
    work, seconds = get(progress.work, stage.kind, 0.0), get(progress.seconds, stage.kind, 0.0)
    return work > 0 && seconds > 0 ? (stage.steps - stage.done) * stage.cost * seconds / work : NaN
end

"""The state of a search in one line."""
function progress_line_of(progress::SearchProgress; width::Integer = 12)
    fraction = progress_fraction(progress)
    elapsed = fmt_duration(time() - progress.started)
    bar(filled) = "[" * "█"^filled * "░"^(width - filled) * "]"
    progress.current > length(progress.stages) && return "$(bar(width)) 100%  finished in $elapsed"
    percent = floor(Int, 100 * fraction)
    progress.current == 0 && return "$(bar(0))   0%  starting"
    stage = progress.stages[progress.current]
    where = stage.group == 0 ? "$(stage.name), $(stage.done) of $(stage.steps) nodes" :
            "$(stage.name), generation $(min(stage.done ÷ stage.group + 1, stage.steps ÷ stage.group)) of $(stage.steps ÷ stage.group)"
    left, stage_left = seconds_left(progress), stage_seconds_left(progress)
    return "$(bar(floor(Int, width * fraction))) $(lpad(percent, 3))%  " *
           (isempty(progress.warning) ? "" : "$(progress.warning)  ") *       # early in the line: bfit progress cuts it at the terminal's width
           (isfinite(left) ? "about $(fmt_duration(left)) left" :
            isfinite(stage_left) ? "$(stage.name) done in about $(fmt_duration(stage_left)), the rest not known yet" : "time left not known yet") * ", $elapsed so far  ·  $where"
end

"""Keep the state in the progress file, at most twice a second unless `force`d. Never stops the search."""
function write_progress(progress::SearchProgress; force::Bool = false)
    isempty(progress.file) && return nothing
    force || time() - progress.last_write > 0.5 || return nothing
    progress.last_write = time()
    try
        write(progress.file * ".new", progress_line_of(progress) * "\n")
        mv(progress.file * ".new", progress.file; force = true)
    catch e
        log_info("could not write $(progress.file): $(sprint(showerror, e))")
        progress.file = ""
    end
    return nothing
end

"""Print the state of the search (does nothing outside one)."""
function print_progress(io::IO)
    progress = SEARCH_PROGRESS[]
    progress === nothing && return nothing
    lock(progress.lock) do
        write_progress(progress; force = true)
        println(io, "\n", progress_line_of(progress)); flush(io)
    end
    return nothing
end

"""Print the state each time another tenth of the current stage is done (for the screen and the sweep)."""
function print_progress_tenths(io::IO, before::Integer, now::Integer, n::Integer)
    (10 * now) ÷ n > (10 * before) ÷ n && now < n && print_progress(io)
    return nothing
end
