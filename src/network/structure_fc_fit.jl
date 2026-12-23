# Fitting the network's beta functional connectivity (FC) to a target
# matrix with CMA-ES: the structural connectome (by default), the MEG FC, or
# the resting-state fMRI FC saved with the connectome (fc.csv, e.g. MICA-MICs
# from scripts/download_mica_mics.jl).
#
# This is a separate optimisation from network_fit.jl, which fits the burst
# statistics. Here a candidate's score is only how similar its beta
# amplitude envelope correlation (AEC, computed as for the MEG) is to the
# target, so no HMM is run and a candidate costs little more than its
# simulation:
#
#     fitness = 1 - similarity(model AEC, target)     (0 = perfect, lower is better)
#
# with similarity "pearson", "spearman" or "eigenmodes" (see
# src/network/structure_function.jl). Every candidate's AEC is also compared
# with the structure, the MEG and the fMRI FC by every measure, for the record.
#
# What is fitted (the genes) is the same kind of thing as in the burst fit
# (see `fit_genes` in network_model_fit.jl): global coupling, conduction
# velocity, optionally local model parameters and regional spreads. By
# default only the coupling and velocity are fitted, keeping the local
# parameters of the starting phenotype (which fit the burst statistics).
#
# Run with fc_fit.jl; settings in [fc_fit] in config/network/fc_fit.toml.

# The choices of target, measure and eigenmode basis are FC_TARGETS,
# SIMILARITY_MEASURES and EIGENMODE_BASES in network_config.jl.

"""
    fc_fit_settings_from_config(config; project_root) -> NamedTuple

Everything the FC fit needs: what it compares with (`target`, `measure`,
`eigenmode_basis`, `n_eigenmodes`) and the length of each network run from
`[fc_fit]`, plus the settings it shares with the burst fit
(`shared_fit_settings`), so the burst fit's gene and candidate functions
(`fit_genes`, `decode_candidate`, `simulate_candidate`) work unchanged. The
global coupling starts at `[coupling] global_coupling`.
"""
function fc_fit_settings_from_config(config::AbstractDict; project_root::AbstractString)
    fit = config["fc_fit"]
    objective = (target = fit["target"], measure = fit["measure"], eigenmode_basis = fit["eigenmode_basis"],
                 n_eigenmodes = fit["n_eigenmodes"], duration_ms = fit["duration_ms"], plots = fit["plots"],
                 bold_tr_s = fit["bold_tr_s"])
    return merge(objective, shared_fit_settings(fit, config; project_root),
                 (start_global_coupling = config["coupling"]["global_coupling"],))
end

"""
    fc_targets(settings, structure, meg_aec, fmri_fc = nothing) -> NamedTuple

The matrices the candidates are compared with: `structure` (the scaled
structural weights the network uses), `meg_aec` and `fmri_fc` (each may be
`nothing`), the structure's eigenmodes `modes`, and `target`, the one the
fitness uses. Throws if the fit targets a matrix that isn't there.
"""
function fc_targets(settings, structure::AbstractMatrix, meg_aec, fmri_fc = nothing)
    if settings.target == "meg" && meg_aec === nothing
        throw(ArgumentError("[fc_fit] target = \"meg\" needs the MEG beta AEC " *
                            "(run scripts/meg_functional_connectivity.jl, see [analysis] meg_fc)"))
    end
    if settings.target == "fmri" && fmri_fc === nothing
        throw(ArgumentError("[fc_fit] target = \"fmri\" needs fc.csv in the connectome folder " *
                            "(made by scripts/download_mica_mics.jl; see [connectome] dir)"))
    end
    if fmri_fc !== nothing && size(fmri_fc) != size(structure)
        throw(ArgumentError("the fMRI FC is $(size(fmri_fc, 1)) regions, the connectome $(size(structure, 1))"))
    end
    modes = structural_eigenmodes(structure; basis = settings.eigenmode_basis)
    target = settings.target == "structure" ? structure : settings.target == "meg" ? meg_aec : fmri_fc
    return (; structure, meg_aec, fmri_fc, modes, target)
end

"""
    compare_fc(aec, targets, settings) -> Dict{String,Float64}

Similarity of a candidate's AEC to the structure (every measure) and to the
MEG AEC and fMRI FC (Pearson and Spearman), keyed like `"structure_pearson"`
or `"fmri_spearman"`. Comparisons that can't be made are left out.
"""
function compare_fc(aec::AbstractMatrix, targets, settings)
    comparisons = Dict{String,Float64}()
    for measure in SIMILARITY_MEASURES
        comparisons["structure_$measure"] = matrix_similarity(aec, targets.structure; measure,
                                                              modes = targets.modes,
                                                              n_modes = settings.n_eigenmodes)
    end
    for (name, matrix) in (("meg", targets.meg_aec), ("fmri", get(targets, :fmri_fc, nothing)))
        matrix === nothing && continue
        for measure in ("pearson", "spearman")
            comparisons["$(name)_$measure"] = matrix_similarity(aec, matrix; measure)
        end
    end
    return comparisons
end

"""
    fc_fitness(comparisons, settings) -> Float64

1 minus the similarity the fit uses (`[fc_fit] target` and `measure`), or
`PENALTY_FITNESS` if it could not be computed.
"""
function fc_fitness(comparisons::AbstractDict, settings)
    similarity = get(comparisons, "$(settings.target)_$(settings.measure)", NaN)
    return isfinite(similarity) ? 1 - similarity : PENALTY_FITNESS
end

"""
    score_fc_candidate(candidate, setup; seed) -> NamedTuple

Simulate one candidate and compare its beta AEC with the targets. Returns
`(aec, comparisons, fitness, err, learned_parameter)` (the last as in
`simulate_candidate`); on failure `aec` is `nothing`, the
fitness is `PENALTY_FITNESS` and `err` says why.
"""
function score_fc_candidate(candidate::NetworkCandidate, setup; seed)
    failed(reason) = (aec = nothing, comparisons = Dict{String,Float64}(), fitness = PENALTY_FITNESS, err = reason,
                      learned_parameter = nothing)
    output, learned_parameter = simulate_candidate(candidate, setup.connectome, setup.weights, setup.network_settings,
                                setup.settings; seed)
    output === nothing && return failed("simulation blew up")
    aec = candidate_beta_aec(output, number_of_regions(setup.connectome),
                             setup.network_settings.sampling_rate, setup.fc;
                             bold_tr_s = setup.settings.target == "fmri" ? get(setup.settings, :bold_tr_s, 0) : 0)
    comparisons = compare_fc(aec, setup.targets, setup.settings)
    fitness = fc_fitness(comparisons, setup.settings)
    return (; aec, comparisons, fitness, err = fitness < PENALTY_FITNESS ? nothing : "FC similarity not finite",
            learned_parameter)
end

"""
    save_fc_candidate(candidate_dir, index, candidate, x, result, gen)

Save a candidate: `beta_aec.csv`, `phenotype<index>.json` (the shared model
parameters, in the GA's format) and `network<index>.json` (fitness, genes,
fitted values and every similarity).
"""
function save_fc_candidate(candidate_dir::AbstractString, index::Integer, candidate::NetworkCandidate,
                           x::AbstractVector, result, gen::Integer)
    mkpath(candidate_dir)
    result.aec === nothing || writedlm(joinpath(candidate_dir, "beta_aec.csv"), result.aec, ',')
    phenotype = from_chromosome_phenotype(encode_params(candidate.base_params), gen)
    push!(phenotype.fitness_history, result.fitness)
    save_phenotype_json(phenotype, joinpath(candidate_dir, "phenotype$(index).json"))
    similarities = Dict(name => (isfinite(value) ? value : nothing) for (name, value) in result.comparisons)
    network = Dict{String,Any}("fitness" => result.fitness, "genes" => collect(x),
                               "values" => Dict(candidate.values), "similarity" => similarities,
                               "aec_vs_meg" => get(similarities, "meg_pearson", nothing))
    open(io -> JSON3.pretty(io, network), joinpath(candidate_dir, "network$(index).json"), "w")
    return candidate_dir
end

"""The similarities of a candidate on one line, e.g. `structure_pearson 0.31 ...`."""
fmt_comparisons(comparisons::AbstractDict) =
    join(("$name $(fmt(comparisons[name]))" for name in sort(collect(keys(comparisons)))), ", ")

"""
    evaluate_fc_generation(candidates_x, gen_dir, setup; seed, gen, io) -> Vector{NamedTuple}

Simulate and score the candidates (one gene vector each) of one generation,
in parallel on the Julia threads, all with the same noise. Candidate `i` is
saved in `gen_dir/Phenotype<i>/`. Returns each candidate's result (see
`score_fc_candidate`).
"""
function evaluate_fc_generation(candidates_x::Vector{Vector{Float64}}, gen_dir::AbstractString, setup;
                                seed, gen::Integer, io::IO = stdout)
    n = length(candidates_x)
    candidates = [decode_candidate(x, setup.genes, setup.start_params, setup.settings) for x in candidates_x]
    println(io, "  simulating $n networks × $(setup.settings.num_trials) trials ",
            "($(setup.network_settings.duration_ms / 1000) s each) on $(Threads.nthreads()) threads ..."); flush(io)
    results = Vector{Any}(undef, n)
    elapsed = @elapsed Threads.@threads :dynamic for i in 1:n
        results[i] = try
            score_fc_candidate(candidates[i], setup; seed)
        catch e
            log_info("FC fit gen $gen candidate $i FAILED: $(sprint(showerror, e))")
            (aec = nothing, comparisons = Dict{String,Float64}(), fitness = PENALTY_FITNESS,
             err = "failed: $(first(sprint(showerror, e), 100))", learned_parameter = nothing)
        end
    end
    println(io, "  done in $(round(elapsed / 60; digits = 1)) min"); flush(io)
    for i in 1:n
        save_fc_candidate(joinpath(gen_dir, "Phenotype$(i)"), i, candidates[i], candidates_x[i], results[i], gen)
        learned_parameter = results[i].learned_parameter
        if learned_parameter !== nothing
            save_learned_parameter(joinpath(gen_dir, "Phenotype$(i)", "learned_parameter.csv"),
                                    learned_parameter, setup.connectome.labels)
            log_info("FC fit gen $gen candidate $i: $(describe_learned_parameter(learned_parameter))")
        end
        problem = results[i].err === nothing ? "" : "  [$(results[i].err)]"
        line = "  $(lpad(i, 3))  fitness $(rpad(fmt(results[i].fitness), 8)) " *
               "$(fmt_comparisons(results[i].comparisons))$problem\n       $(fmt_candidate(candidates[i]))"
        println(io, line); flush(io)
        log_info("FC fit gen $gen candidate $i: $line")
    end
    return results
end

"""
What is fitted and against what. Saved with the CMA-ES state, so a run is
not resumed with other genes or another objective.
"""
fc_fit_settings_id(genes::Vector{FitGene}, settings) =
    merge(fit_settings_id(genes),
          Dict{String,Any}("objective" => "$(settings.target) $(settings.measure)" *
                           (settings.measure == "eigenmodes" ?
                            " $(settings.eigenmode_basis) $(settings.n_eigenmodes)" : "")))

"""
    save_fc_fit_reference(out_dir, connectome, targets, settings)

Write what scripts/plot_fc.py needs next to the candidates:
`region_labels.txt`, `structure.csv` (the scaled structural weights),
`meg_beta_aec.csv` and `fmri_fc.csv` (if there are) and `fc_target.txt`
(what the fit targets: "structure", "meg" or "fmri").
"""
function save_fc_fit_reference(out_dir::AbstractString, connectome::Connectome, targets, settings)
    mkpath(out_dir)
    writedlm(joinpath(out_dir, "region_labels.txt"), connectome.labels)
    writedlm(joinpath(out_dir, "structure.csv"), targets.structure, ',')
    targets.meg_aec === nothing || writedlm(joinpath(out_dir, "meg_beta_aec.csv"), targets.meg_aec, ',')
    fmri_fc = get(targets, :fmri_fc, nothing)
    fmri_fc === nothing || writedlm(joinpath(out_dir, "fmri_fc.csv"), fmri_fc, ',')
    write(joinpath(out_dir, "fc_target.txt"), settings.target * "\n")
    return out_dir
end

"""
    run_fc_fit!(setup; io = stdout) -> CMAESState

Fit the network's beta FC to the target with CMA-ES. `setup` holds the
settings, genes, starting parameters, connectome, network and AEC settings
and the targets (see fc_fit.jl). Each generation:

1. draw `λ` candidates around the current mean (plus the mean itself
   first, with `evaluate_mean`);
2. simulate and score them all on the same noise;
3. update the CMA-ES distribution from the ranking (failures last);
4. write `Gen<g>/summary.txt`, `progress.csv`, `Gen<g>/fc_fit.png` (with
   `[fc_fit] plots`; see fc_fit_plots.jl) and the state.
"""
function run_fc_fit!(setup; io::IO = stdout)
    settings, genes = setup.settings, setup.genes
    params = fit_cmaes_parameters(settings, length(genes))
    settings_id = fc_fit_settings_id(genes, settings)
    add_plasticity_to_settings_id!(settings_id, settings.inhibitory_plasticity)
    state, first_gen = resume_or_start_fit(setup, settings_id; name = "FC fit",
        other_settings_message = "was saved with other genes, another objective or other inhibitory plasticity; use a new --fc_fit.out_dir")
    setup = keep_start_params_of_fit(setup, first_gen; name = "FC fit")
    save_fc_fit_reference(settings.out_dir, setup.connectome, setup.targets, settings)

    for gen in first_gen:settings.num_generations
        gen_dir = generation_dir(settings.out_dir, gen)
        mkpath(gen_dir)
        println(io, "Generation $gen of $(settings.num_generations): $(fmt_cmaes_state(state))"); flush(io)
        start_time = time()

        sampled, candidates_x = draw_fit_candidates(state, params, settings, gen, "FC fit candidates")
        results = evaluate_fc_generation(candidates_x, gen_dir, setup;
                                         seed = generation_seed(settings.seed, gen), gen, io)
        fitnesses = [result.fitness for result in results]
        n_scored = update_fit_distribution!(state, sampled, fitnesses, params;
                                            evaluate_mean = settings.evaluate_mean)

        best = argmin(fitnesses)
        mean_fitness = settings.evaluate_mean ? fitnesses[1] : NaN
        mean_candidate = decode_candidate(reflect_into_unit.(state.mean), genes, setup.start_params, settings)
        elapsed = time() - start_time
        summary = """
            FC fit ($(settings.target), $(settings.measure)), generation $gen ($(round(elapsed / 60; digits = 1)) min)
            best this generation: Phenotype$best, fitness $(fmt(fitnesses[best]))
              $(fmt_comparisons(results[best].comparisons))
            $(settings.evaluate_mean ? "distribution mean (Phenotype1): fitness $(fmt(mean_fitness))\n" : "")\
            $n_scored of $(params.λ) sampled candidates scored
            new mean: $(fmt_candidate(mean_candidate))
            CMA-ES: $(fmt_cmaes_state(state))
            """
        print(io, summary); flush(io)
        write(joinpath(gen_dir, "summary.txt"), summary)
        log_info(summary)

        scored = fitnesses[fitnesses .< PENALTY_FITNESS]
        best_similarity(name) = get(results[best].comparisons, name, NaN)
        append_progress_csv(joinpath(settings.out_dir, "progress.csv"), (
            generation = gen,
            mean_fitness = mean_fitness,
            best_this_gen = isempty(scored) ? NaN : minimum(scored),
            median_this_gen = isempty(scored) ? NaN : median(scored),
            best_phenotype = best,
            n_failed = length(fitnesses) - length(scored),
            best_structure_pearson = best_similarity("structure_pearson"),
            best_structure_spearman = best_similarity("structure_spearman"),
            best_structure_eigenmodes = best_similarity("structure_eigenmodes"),
            best_meg_pearson = best_similarity("meg_pearson"),
            best_fmri_pearson = best_similarity("fmri_pearson"),
            sigma = state.sigma,
            minutes = round(elapsed / 60; digits = 2),
        ))
        if get(settings, :plots, false) && results[best].aec !== nothing
            try
                plot_fc_fit_generation(joinpath(gen_dir, "fc_fit.png"), settings.out_dir, gen, results[best].aec,
                                       setup.targets, settings, setup.connectome.labels)
            catch e
                log_info("FC fit gen $gen: figure not made: $(sprint(showerror, e))")
            end
        end
        save_cmaes_state_files("fit_state.json", settings.out_dir, gen_dir, state; generation = gen, settings_id)
    end
    return state
end
