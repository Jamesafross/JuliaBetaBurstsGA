# Finding a node without a GA (search.jl): a cheap screen, a short sweep, then CMA-ES from the
# best nodes that differ from each other. Or CMA-ES straight from given nodes.
#
# The screen and the sweep are a "screened" sweep (src/search/sweep.jl); CMA-ES is run_cmaes!.
# Each part carries on by itself where it stopped, so a rerun of the same command does too.

"""
    search_starts(settings, sweep_settings; project_root, io) -> Vector of phenotype files

The nodes CMA-ES starts from: those `[search] start` names, or the best ones of a screened
sweep in `out_dir/Sweep` (run here, or read back if it is finished).
"""
function search_starts(settings, sweep_settings; project_root::AbstractString, io::IO = stdout)
    if !isempty(settings.start)
        return [last(load_phenotype_parameters(path_in_project(project_root, String(strip(path)))))
                for path in split(settings.start, ",")]
    end
    println(io, "\nSteps 1 and 2: screen and sweep"); flush(io)
    enter_stage!(SEARCH_PROGRESS[], 1; io)
    run_sweep!(sweep_settings; io)
    files, fitnesses, genes = scored_sweep_nodes(sweep_settings.out_dir)
    isempty(files) && error("no node of the sweep in $(sweep_settings.out_dir) could be scored: raise sweep.n_screen or search.n_sweep")
    chosen = distinct_best(fitnesses, genes, settings.n_starts, settings.min_distance)
    return files[chosen]
end

"""
    parse_changes(text) -> Vector of (name => value)

What `[search] change` says, e.g. "ΔE=1.0, κSEE=2".
"""
function parse_changes(text::AbstractString)
    return map(split(text, ","; keepempty = false)) do change
        parts = strip.(split(change, "="))
        value = length(parts) == 2 ? tryparse(Float64, parts[2]) : nothing
        name = Symbol(first(parts))
        value === nothing && throw(ArgumentError("cannot read \"$change\"; write name=value, with commas between"))
        name in ALL_PARAMS || is_gate_param(name) || is_thalamus_param(name) || name in (:cB, :kD) || throw(ArgumentError("unknown parameter $name"))
        name => value
    end
end

"""
    start_genes(file, change, project_root) -> Vector{Float64}

The genes CMA-ES starts from: those of the node in `file`, with the parameters named in `change` (`parse_changes`) set to
new values. A node from before today's bounds is moved inside them; a new value outside them is an error.
"""
function start_genes(file::AbstractString, change::AbstractString, project_root::AbstractString)
    genes = clamp.(chromosome_from_json(file, project_root), 0.0, 1.0)
    for (name, value) in parse_changes(change)
        k = findfirst(==(name), fitted_params())
        k === nothing && throw(ArgumentError("search.change: $name is not fitted with these settings"))
        PARAM_BOUNDS[name][1] <= value <= PARAM_BOUNDS[name][2] || throw(ArgumentError("search.change: $name = $value is outside its bounds $(PARAM_BOUNDS[name])"))
        genes[k] = encode_param(name, value)
    end
    return genes
end

"""The phenotype files of a sweep that have a fitness, with those fitnesses and their genes."""
function scored_sweep_nodes(sweep_dir::AbstractString)
    files, fitnesses, genes = String[], Float64[], Vector{Float64}[]
    for folder in filter(startswith("Phenotype"), readdir(sweep_dir))
        file = joinpath(sweep_dir, folder, "phenotype$(chopprefix(folder, "Phenotype")).json")
        isfile(file) || continue
        history = JSON3.read(read(file, String)).fitness_history
        isempty(history) && continue
        push!(files, file)
        push!(fitnesses, mean(Float64.(history)))
        push!(genes, chromosome_from_json(file, sweep_dir))
    end
    return files, fitnesses, genes
end

"""How far apart two nodes are: the root mean square difference of their genes (each 0-1)."""
gene_distance(a, b) = sqrt(mean(abs2, a .- b))

"""
    distinct_best(fitnesses, genes, n, min_distance) -> indices

Up to `n` nodes, best fitness first, each at least `min_distance` (`gene_distance`) from
the ones before it. Fewer if there are not that many.
"""
function distinct_best(fitnesses, genes, n::Integer, min_distance::Real)
    chosen = Int[]
    for i in sortperm(fitnesses)
        length(chosen) == n && break
        all(j -> gene_distance(genes[i], genes[j]) >= min_distance, chosen) && push!(chosen, i)
    end
    return chosen
end

"""
    cmaes_score(run_dir, generation, n = 5) -> Float64

How good a CMA-ES run is by `generation`: the mean fitness of its distribution mean over the
last `n` generations up to there (one generation is noisy), or the generations' median
fitness if the distribution mean is not evaluated. Generations in which it failed are left out (`Inf` if all did). Runs with the same seed share their noise.
"""
function cmaes_score(run_dir::AbstractString, generation::Integer, n::Integer = 5)
    values, header = readdlm(joinpath(run_dir, "progress.csv"), ',', Any; header = true)
    column(name) = Float64.(values[:, findfirst(==(name), vec(header))])
    rows = findall(<=(generation), column("generation"))
    rows = rows[max(1, end - n + 1):end]
    fitness = column("mean_fitness")[rows]
    any(isnan, fitness) && (fitness = column("median_this_gen")[rows])
    scored = filter(<(PENALTY_FITNESS), fitness)
    return isempty(scored) ? Inf : mean(scored)
end

"""
    run_search!(settings, sweep_settings, cmaes_settings; project_root, save_config, io) -> folder of the best CMA-ES run

Find the starts (`search_starts`), run CMA-ES from each in `out_dir/CMAES_<k>` for
`first_generations + extra_generations`, then carry on only the best by its average over the last
`score_generations` of those (`cmaes_score`). `save_config(folder)` is
called for every folder made, so that each can be used as a run folder.
"""
function run_search!(settings, sweep_settings, cmaes_settings; project_root::AbstractString, save_config = identity,
                     io::IO = stdout)
    progress = SEARCH_PROGRESS[] = SearchProgress(search_stages(settings, sweep_settings, cmaes_settings))
    isempty(settings.start) && save_config(sweep_settings.out_dir)
    starts = search_starts(settings, sweep_settings; project_root, io)
    change = get(settings, :change, "")
    genes = [start_genes(file, change, project_root) for file in starts]
    folders = [joinpath(settings.out_dir, "CMAES_$k") for k in eachindex(starts)]
    println(io, "\nCMA-ES from $(length(starts)) node$(length(starts) == 1 ? "" : "s"):")
    foreach((folder, file) -> println(io, "  $(basename(folder))  $file", isempty(change) ? "" : "  with $change"), folders, starts)
    total = cmaes_settings.num_generations
    first_part = first_part_generations(settings, cmaes_settings, length(starts))
    n_before = isempty(settings.start) ? 2 : 0             # stages before CMA-ES; there can be fewer starts than asked for
    progress.stages = vcat(progress.stages[1:n_before], cmaes_stages(settings, cmaes_settings, length(starts)))
    group = progress.stages[end].group
    run_from(k, generations) = run_cmaes!(merge(cmaes_settings, (; start = genes[k], start_file = starts[k],
                                          out_dir = folders[k], num_generations = generations)); io)
    for k in eachindex(starts)
        println(io, "\nCMA-ES $k of $(length(starts)), to generation $first_part")
        save_config(folders[k])
        enter_stage!(progress, n_before + k; done = group * generations_done(folders[k]), io)
        run_from(k, first_part)
    end
    scores = [cmaes_score(folder, first_part, settings.score_generations) for folder in folders]
    best = argmin(scores)
    write(joinpath(settings.out_dir, BEST_RUN_FILE), basename(folders[best]) * "\n")
    if first_part < total
        println(io, "\n$(basename(folders[best])) has the best average over the last $(min(settings.score_generations, first_part)) of $first_part generations: carrying it on to $total")
        enter_stage!(progress, n_before + length(starts) + 1; done = group * (generations_done(folders[best]) - first_part), io)
        run_from(best, total)
    end
    enter_stage!(progress, length(progress.stages) + 1; io)
    SEARCH_PROGRESS[] = nothing
    println(io, "\n", search_report(folders, scores, genes, best, first_part, settings.score_generations))
    return folders[best]
end

"""The generations a CMA-ES run has finished (0 if it has not started)."""
function generations_done(run_dir::AbstractString)
    path = joinpath(run_dir, "cmaes_state.json")
    return isfile(path) ? load_cmaes_state(path)[2] : 0
end

"""One line per CMA-ES run: its score, and how far its node is from the best run's (now, and when they started)."""
function search_report(folders, scores, starts, best::Integer, generation::Integer, n::Integer)
    ends = [reflect_into_unit.(first(load_cmaes_state(joinpath(cmaes_state_dir(folder, generation), "cmaes_state.json"))).mean)
            for folder in folders]
    io = IOBuffer()
    println(io, "Fitness of the distribution mean by generation $generation (average of the last $(min(n, generation))), and distance from the best run's node (genes 0-1):")
    println(io, rpad("run", 12), lpad("fitness", 9), lpad("at start", 10), lpad("now", 8))
    for k in eachindex(folders)
        println(io, rpad(basename(folders[k]), 12), lpad(fmt(scores[k]), 9), lpad(fmt(gene_distance(starts[k], starts[best])), 10),
                lpad(fmt(gene_distance(ends[k], ends[best])), 8), k == best ? "  best" : "")
    end
    length(folders) > 1 && println(io, "Runs with about the same fitness that stay far apart mean the MEG's bursts do not tell those nodes apart.")
    print(io, "Best run: $(folders[best])")
    return String(take!(io))
end

"""The folder with a CMA-ES run's state after `generation`, or its latest if it stopped before (converged)."""
function cmaes_state_dir(run_dir::AbstractString, generation::Integer)
    folder = generation_dir(run_dir, generation)
    return isfile(joinpath(folder, "cmaes_state.json")) ? folder : run_dir
end
