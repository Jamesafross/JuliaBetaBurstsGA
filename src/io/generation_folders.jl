# Where each generation of a run is saved. A run folder (GA_data, a
# GA_data_rec<k>, CMAES_from_ga, Network_fit, ...) keeps its generations in a
# subfolder,
#
#   GA_data/generations/Gen1, Gen2, ...
#
# so the run's own files (progress.csv, ga_log.txt, configs, plots) are easy
# to see. Runs saved before this keep their generations directly in the run
# folder (GA_data/Gen1, ...): every function here reads both layouts.

"""Name of the subfolder of a run folder that holds its `Gen<g>` folders."""
const GENERATIONS_FOLDER = "generations"

"""
    generation_dir(run_dir, gen) -> String

The folder of generation `gen` of a run: `run_dir/generations/Gen<gen>`, or
the old `run_dir/Gen<gen>` if only that one exists.
"""
function generation_dir(run_dir::AbstractString, gen::Integer)
    new_layout = joinpath(run_dir, GENERATIONS_FOLDER, "Gen$(gen)")
    old_layout = joinpath(run_dir, "Gen$(gen)")
    return isdir(old_layout) && !isdir(new_layout) ? old_layout : new_layout
end

"""
    generation_numbers(run_dir) -> Vector{Int}

The numbers of every `Gen<g>` folder of a run (finished or not), from both
folder layouts, in order. Empty if there are none.
"""
function generation_numbers(run_dir::AbstractString)
    numbers = Int[]
    for folder in (run_dir, joinpath(run_dir, GENERATIONS_FOLDER))
        isdir(folder) || continue
        for name in readdir(folder)
            m = match(r"^Gen(\d+)$", name)
            m === nothing || push!(numbers, parse(Int, m.captures[1]))
        end
    end
    return sort!(unique!(numbers))
end

"""
    finished_generations(run_dir) -> Vector{Int}

The generations of a run that finished (their `Gen<g>` folder has a
`gen_info.json`), in order. Empty if there are none.
"""
finished_generations(run_dir::AbstractString) =
    filter(gen -> isfile(joinpath(generation_dir(run_dir, gen), "gen_info.json")), generation_numbers(run_dir))

"""
    latest_generation(run_dir) -> Int or nothing

The generation a run has got to: the last one in its `progress.csv`, which
gets a row as each generation finishes. The highest `Gen<g>` folder can be a
leftover of an earlier, longer run in the same folder (a run started again,
restarted from an earlier generation, or copied over an old one by
`cloud/gcp.sh pull`). Without a usable `progress.csv`, the highest finished
generation; `nothing` if none has finished.
"""
function latest_generation(run_dir::AbstractString)
    finished = finished_generations(run_dir)
    isempty(finished) && return nothing
    progress_file = joinpath(run_dir, "progress.csv")
    if isfile(progress_file)
        rows = filter(!isempty, readlines(progress_file))
        last_row = isempty(rows) ? nothing : tryparse(Int, first(split(last(rows), ",")))
        last_row in finished && return last_row
    end
    return last(finished)
end

"""
    node_of_generation(run_dir, generation) -> phenotype file or generation folder

The answer of a run after a generation: the distribution mean (Phenotype1) of a CMA-ES run that scores it
(`[cmaes] evaluate_mean`), unless it failed. Any other run: its generation folder, which stands for its best phenotype.
"""
function node_of_generation(run_dir::AbstractString, generation::Integer)
    folder = generation_dir(run_dir, generation)
    mean_file = joinpath(folder, "Phenotype1", "phenotype1.json")
    isfile(joinpath(run_dir, "cmaes_state.json")) && isfile(mean_file) || return folder
    saved = saved_settings(run_dir)
    saved !== nothing && setting(saved, "cmaes", "evaluate_mean", true) || return folder
    fitness = JSON3.read(read(mean_file, String)).current_fitness
    return fitness !== nothing && fitness < PENALTY_FITNESS ? mean_file : folder
end

"""The folders in `parent`, and in the searches there (`Search_x/CMAES_1`), that have a finished generation."""
function finished_runs(parent::AbstractString)
    folders = filter(name -> isdir(joinpath(parent, name)), readdir(parent))
    inner = [joinpath(name, run) for name in folders for run in readdir(joinpath(parent, name)) if occursin(r"^CMAES_\d+$", run)]
    found = filter(name -> isdir(joinpath(parent, name)) && !isempty(finished_generations(joinpath(parent, name))), [folders; inner])
    return isempty(found) ? ["none"] : sort(found)
end

"""The file in a search's folder that names the CMA-ES run it picked."""
const BEST_RUN_FILE = "best_run.txt"

"""
    best_run_in(folder) -> run folder

`folder` itself, or if it is a search's (search.jl), which has its CMA-ES runs in `CMAES_1`, `CMAES_2`, ..., the best
of those (`cmaes_score`) with a finished generation. That is the one the search
picked (`BEST_RUN_FILE`), once it has. Before, and in searches from before that file existed: the one that got furthest, then the best.
"""
function best_run_in(folder::AbstractString)
    isdir(folder) && isempty(finished_generations(folder)) || return folder
    runs = [joinpath(folder, name) for name in readdir(folder) if occursin(r"^CMAES_\d+$", name)]
    filter!(run -> isdir(run) && latest_generation(run) !== nothing && isfile(joinpath(run, "progress.csv")), runs)
    isempty(runs) && return folder
    picked = joinpath(folder, BEST_RUN_FILE)
    isfile(picked) && joinpath(folder, readchomp(picked)) in runs && return joinpath(folder, readchomp(picked))
    return argmin(run -> (-latest_generation(run), cmaes_score(run, latest_generation(run))), runs)
end

"""
    find_generation_path(path) -> String

`path` itself if it exists. Otherwise, for a path written the old way such
as `GA_data/Gen70`, the same generation in the new layout
(`GA_data/generations/Gen70`) if that exists. Lets every path option take
either form.
"""
function find_generation_path(path::AbstractString)
    ispath(path) && return path
    parts = splitpath(path)
    for (k, part) in enumerate(parts)
        occursin(r"^Gen\d+$", part) || continue
        moved = joinpath(parts[1:k-1]..., GENERATIONS_FOLDER, parts[k:end]...)
        ispath(moved) && return moved
    end
    return path
end
