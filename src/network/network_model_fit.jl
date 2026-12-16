# Fitting the 78-region network to the MEG burst statistics with CMA-ES.
#
# The single-region GA scores one parameter set by its trials; every trial
# is a copy of the same region, so the model's burst statistics can't spread
# as widely as the MEG's, which pool 78 different regions × 3 recordings.
# Here the "trials" are the 78 regions of one network run: each region gets
# the long-range input of its own connections (and optionally its own
# randomly spread parameters), and their burst statistics are pooled and
# scored with the same fitness as the GA (sum over statistics of the
# Wasserstein-1 distance to the MEG, divided by the MEG standard deviation).
#
# The genes, each in [0, 1] (see `fit_genes`):
#
#   global_coupling          G, between [fit] global_coupling_range
#   conduction_velocity      v (m/s), between [fit] conduction_velocity_range (log10-coded)
#   <parameter>              each [fit] local_parameters entry, within the GA's
#                            PARAM_BOUNDS (coded as in the GA)
#   spread_<parameter>       for each [fit] spread_parameters entry, the
#                            standard deviation of its regional spread as a
#                            fraction of its GA range, between 0 and [fit] max_spread
#
# Every candidate's beta-band functional connectivity (amplitude envelope
# correlation, computed as for the MEG) is saved too, with its correlation
# with the MEG AEC. It is not part of the fitness (yet): it is a record of
# how the coupling shapes the network's connectivity.
#
# CMA-ES itself is the code in src/ga/cmaes.jl, used unchanged. Run with
# network_fit.jl; settings in [fit] of network.toml.

"""
One fitted quantity: its `name`, its range (`low`, `high`) and whether its
gene is coded on a log10 scale between them. A gene of 0 means `low`, 1 means
`high`.
"""
struct FitGene
    name::String
    low::Float64
    high::Float64
    log_scale::Bool
end

"""Value of `gene` (in [0, 1]) for a fitted quantity."""
function gene_to_value(gene::FitGene, x::Real)
    gene.log_scale && return exp10(log10(gene.low) + x * (log10(gene.high) - log10(gene.low)))
    return gene.low + x * (gene.high - gene.low)
end

"""Gene (in [0, 1]) of `value` for a fitted quantity, clamped to its range."""
function value_to_gene(gene::FitGene, value::Real)
    x = gene.log_scale ? (log10(value) - log10(gene.low)) / (log10(gene.high) - log10(gene.low)) :
                         (value - gene.low) / (gene.high - gene.low)
    return clamp(Float64(x), 0.0, 1.0)
end

"""
    network_fit_settings_from_config(config; project_root) -> NamedTuple

Everything the network fit needs, from the `[fit]` section of network.toml
plus the simulation, coupling and heterogeneity settings it starts from.
"""
function network_fit_settings_from_config(config::AbstractDict; project_root::AbstractString)
    fit = config["fit"]
    out_dir = isabspath(fit["out_dir"]) ? fit["out_dir"] : joinpath(project_root, fit["out_dir"])
    return (
        local_parameters          = Symbol.(fit["local_parameters"]),
        spread_parameters         = Symbol.(fit["spread_parameters"]),
        global_coupling_range     = Tuple(fit["global_coupling_range"]),
        conduction_velocity_range = Tuple(fit["conduction_velocity_range"]),
        max_spread                = fit["max_spread"],
        start_spread              = fit["start_spread"],
        start_global_coupling     = fit["start_global_coupling"],
        start_conduction_velocity = config["coupling"]["conduction_velocity"],
        num_generations           = fit["num_generations"],
        population_size           = fit["population_size"],
        start_sigma               = fit["start_sigma"],
        num_trials                = fit["num_trials"],
        evaluate_mean             = fit["evaluate_mean"],
        save_fc                   = fit["save_fc"],
        seed                      = fit["seed"],
        out_dir                   = out_dir,
        heterogeneity             = heterogeneity_settings_from_config(config),
    )
end

"""
    fit_genes(settings) -> Vector{FitGene}

The fitted quantities, in gene order: global coupling, conduction velocity,
the local model parameters, then one spread per spread parameter.
"""
function fit_genes(settings)
    genes = [FitGene("global_coupling", settings.global_coupling_range..., false),
             FitGene("conduction_velocity", settings.conduction_velocity_range..., true)]
    for name in settings.local_parameters
        push!(genes, FitGene(string(name), PARAM_BOUNDS[name]..., is_log_scaled(name)))
    end
    for name in settings.spread_parameters
        push!(genes, FitGene("spread_$(name)", 0.0, settings.max_spread, false))
    end
    return genes
end

"""
    starting_genes(genes, settings, base_params) -> Vector{Float64}

Where the search starts: [fit] start_global_coupling (0 by default, so the
first mean is the GA's uncoupled region), the conduction velocity of
[coupling], the local parameters of the starting phenotype, and every
spread at [fit] start_spread.
"""
function starting_genes(genes::Vector{FitGene}, settings, base_params::MassModelParameters)
    function start_value(gene)
        gene.name == "global_coupling" && return settings.start_global_coupling
        gene.name == "conduction_velocity" && return settings.start_conduction_velocity
        startswith(gene.name, "spread_") && return settings.start_spread
        return getfield(base_params, Symbol(gene.name))
    end
    return [value_to_gene(gene, start_value(gene)) for gene in genes]
end

"""
A decoded candidate: the model parameters shared by every region
(`base_params`), the network `global_coupling` and `conduction_velocity`,
and the regional `spread` of each spread parameter (as a fraction of its
GA range). `values` holds every fitted quantity by name, for reports.
"""
struct NetworkCandidate
    base_params::MassModelParameters
    global_coupling::Float64
    conduction_velocity::Float64
    spread::Vector{Float64}
    values::Vector{Pair{String,Float64}}
end

"""
    decode_candidate(x, genes, start_params, settings) -> NetworkCandidate

The candidate coded by genes `x` (each in [0, 1]); parameters that are not
fitted keep their values in `start_params`.
"""
function decode_candidate(x::AbstractVector{<:Real}, genes::Vector{FitGene},
                          start_params::MassModelParameters, settings)
    values = [gene.name => gene_to_value(gene, xi) for (gene, xi) in zip(genes, x)]
    lookup = Dict(values)
    local_values = (name => lookup[string(name)] for name in settings.local_parameters)
    base_params = MassModelParameters(; (name => getfield(start_params, name) for name in GA_PARAM_ORDER)...,
                                      local_values...)
    spread = [lookup["spread_$(name)"] for name in settings.spread_parameters]
    return NetworkCandidate(base_params, lookup["global_coupling"], lookup["conduction_velocity"],
                            spread, values)
end

"""
    candidate_region_parameters(candidate, n_regions, settings) -> Vector{MassModelParameters}

One parameter set per region: the candidate's parameters with its regional
spread added. The random pattern of the spread comes from [heterogeneity]
seed, so it is the same in every candidate (only its size is fitted), and a
regional map from [heterogeneity] is applied too if one is set.
"""
function candidate_region_parameters(candidate::NetworkCandidate, n_regions::Integer, settings)
    h = settings.heterogeneity
    heterogeneity = HeterogeneitySettings(spread_parameters = settings.spread_parameters,
                                          spread = candidate.spread, map_file = h.map_file,
                                          map_parameters = h.map_parameters,
                                          map_scaling = h.map_scaling, seed = h.seed)
    return regional_parameters(candidate.base_params, n_regions, heterogeneity)
end

"""
    simulate_candidate(candidate, connectome, weights, network_settings, settings; seed) -> Matrix

Run the candidate's network `settings.num_trials` times (trial `t` with
noise seed `(seed, t)`, so every candidate of a generation gets the same
noise) and stack the outputs: (regions × trials) × samples. Returns
`nothing` if any run blew up.
"""
function simulate_candidate(candidate::NetworkCandidate, connectome::Connectome, weights::AbstractMatrix,
                            network_settings::NetworkSettings, settings; seed)
    params = candidate_region_parameters(candidate, number_of_regions(connectome), settings)
    run_settings = NetworkSettings(network_settings; global_coupling = candidate.global_coupling,
                                   conduction_velocity = candidate.conduction_velocity)
    outputs = Matrix{Float64}[]
    for trial in 1:settings.num_trials
        output = simulate_network(params, connectome, run_settings; weights,
                                  seed = hash((seed, trial)))
        all(isfinite, output) || return nothing
        push!(outputs, output)
    end
    return reduce(vcat, outputs)
end

"""
    silent_regions_as_zero_rate(stats) -> NamedTuple

Burst statistics with a rate of 0 for every region whose HMM collapsed to
one state. A region with no bursts usually collapses, which leaves all its
statistics NaN, and the fitness skips NaN values: without this, a candidate
that silences some regions loses nothing for it (the regions just drop out
of the comparison). With a rate of 0 they count against the rate term.
Their duration and amplitude stay NaN, as there are no bursts to measure.
"""
function silent_regions_as_zero_rate(stats)
    num_bursts = copy(stats.num_bursts)
    num_bursts[stats.collapsed] .= 0.0
    return merge(stats, (; num_bursts))
end

"""
    score_candidate(output, candidate_dir, sampling_rate, meg_data_dir) -> NamedTuple

Burst statistics of every region of every trial (the HMM pipeline of the
GA, with silent regions given a rate of 0: see
`silent_regions_as_zero_rate`), written to `candidate_dir` as
`pop_current_burst_*.txt`, and their fitness against the MEG. Returns
`(fitness, terms, n_without_bursts, err)`; on failure the fitness is `PENALTY_FITNESS` and `err` says why.
"""
function score_candidate(output, candidate_dir::AbstractString, sampling_rate::Real,
                         meg_data_dir::AbstractString)
    mkpath(candidate_dir)
    output === nothing && return (fitness = PENALTY_FITNESS, terms = nothing,
                                  n_without_bursts = 0, err = "simulation blew up")
    stats = silent_regions_as_zero_rate(hmm_burst_stats(output, sampling_rate; hmm_options...))
    write_burst_stats(candidate_dir, stats)
    log_hmm_problems(candidate_dir, stats)
    n_without_bursts = count(!isfinite, stats.duration)
    try
        terms = fitness_terms(meg_data_dir, candidate_dir; fitness_options...)
        return (fitness = sum(terms), terms, n_without_bursts, err = nothing)
    catch e
        e isa ArgumentError && occursin("no finite values", e.msg) || rethrow()
        return (fitness = PENALTY_FITNESS, terms = nothing, n_without_bursts, err = "no bursts in any region")
    end
end

"""
    fc_settings_from_config(config, n_regions; meg_fc_path) -> NamedTuple

How the network fit computes each candidate's functional connectivity: the
envelope correlation settings of [analysis] in network.toml (`band`,
`orthogonalisation`, `window_s`) and the MEG beta AEC to compare with
(`meg_aec`, `nothing` if scripts/meg_functional_connectivity.jl has not been
run or its region count differs from the network's).
"""
function fc_settings_from_config(config::AbstractDict, n_regions::Integer; meg_fc_path::AbstractString)
    analysis = config["analysis"]
    meg_fc = load_meg_connectivity(meg_fc_path)
    meg_aec = meg_fc === nothing ? nothing : meg_fc[:aec]
    if meg_aec !== nothing && size(meg_aec, 1) != n_regions
        log_info("MEG AEC in $meg_fc_path has $(size(meg_aec, 1)) regions, the network $n_regions: not compared")
        meg_aec = nothing
    end
    return (band = Tuple(analysis["band"]), orthogonalisation = analysis["orthogonalisation"],
            window_s = analysis["envelope_window_s"], meg_aec)
end

"""
    candidate_beta_aec(output, n_regions, sampling_rate, fc_settings) -> Matrix

Beta-band amplitude envelope correlation (regions × regions) of a
candidate's network output, as stacked by `simulate_candidate`
((regions × trials) × samples). Each trial is resampled to the HMM rate and
goes through `envelope_correlation`, exactly as each MEG recording does in
scripts/meg_functional_connectivity.jl; the trials' matrices are averaged
(as the MEG recordings' are).
"""
function candidate_beta_aec(output::AbstractMatrix, n_regions::Integer, sampling_rate::Real, fc_settings)
    analysis_fs = Float64(get(hmm_options, :new_fs, 100.0))
    n_trials = size(output, 1) ÷ n_regions
    trial_aecs = map(1:n_trials) do trial
        regions = (trial - 1) * n_regions + 1:trial * n_regions
        resampled = resample_rows(output[regions, :], sampling_rate, analysis_fs)
        envelope_correlation(resampled, analysis_fs; band = fc_settings.band,
                             orthogonalisation = fc_settings.orthogonalisation,
                             window_s = fc_settings.window_s)
    end
    return mean(trial_aecs)
end

"""
    save_candidate_fc(candidate_dir, aec, aec_vs_meg, fc_settings)

Save a candidate's beta AEC as `beta_aec.csv` (the plain matrix, regions in
network.toml's region order) and `functional_connectivity.jld2` (the matrix,
its correlation with the MEG AEC and the settings used).
"""
function save_candidate_fc(candidate_dir::AbstractString, aec::AbstractMatrix, aec_vs_meg::Real, fc_settings)
    writedlm(joinpath(candidate_dir, "beta_aec.csv"), aec, ',')
    JLD2.jldsave(joinpath(candidate_dir, "functional_connectivity.jld2"); aec, aec_vs_meg,
                 band = collect(fc_settings.band), orthogonalisation = fc_settings.orthogonalisation,
                 window_s = fc_settings.window_s)
    return candidate_dir
end

"""
    candidate_fc(output, candidate_dir, n_regions, sampling_rate, fc_settings) -> Float64

Compute and save a candidate's beta AEC; returns its correlation with the
MEG AEC (upper triangles), or NaN without MEG AEC or when the simulation
failed. Any error is logged, not thrown: the connectivity is a record and
must not stop the fit.
"""
function candidate_fc(output, candidate_dir::AbstractString, n_regions::Integer, sampling_rate::Real, fc_settings)
    output === nothing && return NaN
    try
        aec = candidate_beta_aec(output, n_regions, sampling_rate, fc_settings)
        aec_vs_meg = fc_settings.meg_aec === nothing ? NaN : connectivity_similarity(aec, fc_settings.meg_aec)
        save_candidate_fc(candidate_dir, aec, aec_vs_meg, fc_settings)
        return aec_vs_meg
    catch e
        log_info("$candidate_dir: functional connectivity FAILED: $(sprint(showerror, e))")
        return NaN
    end
end

"""
    save_fc_reference(out_dir, connectome, fc_settings)

Write what the plots of the candidates' connectivity need next to them
(scripts/plot_fc.py): `region_labels.txt` (one region name per line, in the
order of the matrices) and `meg_beta_aec.csv` (the MEG beta AEC, if there is
one).
"""
function save_fc_reference(out_dir::AbstractString, connectome::Connectome, fc_settings)
    mkpath(out_dir)
    writedlm(joinpath(out_dir, "region_labels.txt"), connectome.labels)
    fc_settings.meg_aec === nothing || writedlm(joinpath(out_dir, "meg_beta_aec.csv"), fc_settings.meg_aec, ',')
    return out_dir
end

"""
    save_candidate(candidate_dir, index, candidate, x, fitness, gen; aec_vs_meg = NaN)

Save a candidate as `phenotype<index>.json` (the shared model parameters,
in the GA's format, so scripts/plot_violins.py can read the run) and
`network<index>.json` (every fitted value and gene, and the correlation of
its beta AEC with the MEG's, `null` when not computed).
"""
function save_candidate(candidate_dir::AbstractString, index::Integer, candidate::NetworkCandidate,
                        x::AbstractVector, fitness::Real, gen::Integer; aec_vs_meg::Real = NaN)
    phenotype = from_chromosome_phenotype(encode_params(candidate.base_params), gen)
    push!(phenotype.fitness_history, fitness)
    save_phenotype_json(phenotype, joinpath(candidate_dir, "phenotype$(index).json"))
    network = Dict{String,Any}("fitness" => fitness, "genes" => collect(x),
                               "values" => Dict(candidate.values),
                               "aec_vs_meg" => isfinite(aec_vs_meg) ? aec_vs_meg : nothing)
    open(io -> JSON3.pretty(io, network), joinpath(candidate_dir, "network$(index).json"), "w")
    return candidate_dir
end

"""Fitted values of a candidate as `name=value` pairs on one line."""
fmt_candidate(candidate::NetworkCandidate) =
    join(("$name=$(round(value; sigdigits = 3))" for (name, value) in candidate.values), " ")

"""
    save_network_violins(gen, gen_dir, fitnesses, meg_data_dir; n_top = 5)

Save `gen_dir/violins.png`: the burst statistics of the `n_top` best scored
candidates (their 78 regions pooled) next to the MEG's, as the GA does for
its phenotypes. A failed plot is logged and never stops the fit.
"""
function save_network_violins(gen, gen_dir, fitnesses, meg_data_dir; n_top::Integer = 5)
    scored = findall(<(PENALTY_FITNESS), fitnesses)
    isempty(scored) && return nothing
    top = scored[sortperm(fitnesses[scored])][1:min(n_top, length(scored))]
    try
        plot_generation_violins(joinpath(gen_dir, "violins.png"), gen_dir, top, meg_data_dir;
                                gen, fitness = fitnesses[top])
    catch e
        log_info("Network fit violin plot for generation $gen FAILED: $(sprint(showerror, e))")
    end
    return nothing
end

"""
    evaluate_network_generation(candidates_x, gen_dir, setup; seed, io) -> (fitnesses, aec_vs_meg)

Evaluate the candidates (one gene vector each) of one generation. All
network simulations run first, in parallel on the Julia threads (each one
is single-threaded); then each candidate's regions go through the HMM (which
is threaded over regions), the fitness and, if `setup.fc` is given (see
`fc_settings_from_config`), the beta AEC. Candidate `i` is saved in
`gen_dir/Phenotype<i>/`. Returns the fitnesses (`PENALTY_FITNESS` for
failures) and each candidate's AEC correlation with the MEG (NaN when not
computed).
"""
function evaluate_network_generation(candidates_x::Vector{Vector{Float64}}, gen_dir::AbstractString,
                                     setup; seed, gen::Integer, io::IO = stdout)
    n = length(candidates_x)
    candidates = [decode_candidate(x, setup.genes, setup.start_params, setup.settings) for x in candidates_x]

    println(io, "  simulating $n networks × $(setup.settings.num_trials) trials ",
            "($(setup.network_settings.duration_ms / 1000) s each) on $(Threads.nthreads()) threads ..."); flush(io)
    simulation_time = @elapsed begin
        outputs = Vector{Any}(nothing, n)
        Threads.@threads :dynamic for i in 1:n
            outputs[i] = try
                simulate_candidate(candidates[i], setup.connectome, setup.weights, setup.network_settings,
                                   setup.settings; seed)
            catch e
                log_info("Gen $gen candidate $i: simulation FAILED: $(sprint(showerror, e))")
                nothing
            end
        end
    end
    println(io, "  simulated in $(round(simulation_time / 60; digits = 1)) min"); flush(io)

    fitnesses = fill(PENALTY_FITNESS, n)
    aec_vs_meg = fill(NaN, n)
    fc_settings = get(setup, :fc, nothing)
    stats = fitness_options_term_names()
    for i in 1:n
        candidate_dir = joinpath(gen_dir, "Phenotype$(i)")
        start_time = time()
        result = try
            score_candidate(outputs[i], candidate_dir, setup.network_settings.sampling_rate, setup.meg_data_dir)
        catch e
            log_info("Gen $gen candidate $i: HMM/fitness FAILED: $(sprint(showerror, e))")
            (fitness = PENALTY_FITNESS, terms = nothing, n_without_bursts = 0,
             err = "HMM failed: $(first(sprint(showerror, e), 100))")
        end
        if fc_settings !== nothing
            aec_vs_meg[i] = candidate_fc(outputs[i], candidate_dir, number_of_regions(setup.connectome),
                                         setup.network_settings.sampling_rate, fc_settings)
        end
        outputs[i] = nothing     # free the memory
        fitnesses[i] = result.fitness
        save_candidate(candidate_dir, i, candidates[i], candidates_x[i], result.fitness, gen;
                       aec_vs_meg = aec_vs_meg[i])
        terms = result.terms === nothing ? "" :
                join(("$(name) $(fmt(getproperty(result.terms, name)))" for name in stats), ", ")
        problem = result.err !== nothing ? "  [$(result.err)]" :
                  result.n_without_bursts > 0 ? "  [$(result.n_without_bursts) regions without bursts]" : ""
        fc_text = isfinite(aec_vs_meg[i]) ? "  AEC vs MEG r $(fmt(aec_vs_meg[i]))" : ""
        line = "  $(lpad(i, 3))  fitness $(rpad(fmt(result.fitness), 8)) $terms$fc_text  " *
               "($(round(time() - start_time; digits = 0)) s)$problem\n       $(fmt_candidate(candidates[i]))"
        println(io, line); flush(io)
        log_info("Gen $gen candidate $i: $line")
    end
    return (; fitnesses, aec_vs_meg)
end

"""
What the genes mean (names and ranges). Saved with the CMA-ES state, so a
run is not resumed with different genes.
"""
fit_settings_id(genes::Vector{FitGene}) =
    Dict{String,Any}("genes" => join(("$(g.name)[$(g.low),$(g.high)$(g.log_scale ? ",log" : "")]" for g in genes), " "))

"""
    start_network_fit_state(setup) -> (state, first_gen)

The latest saved state in the output folder if there is one (a stopped run
carries on), otherwise a fresh CMA-ES state at the starting genes.
"""
function start_network_fit_state(setup)
    path = joinpath(setup.settings.out_dir, "fit_state.json")
    if isfile(path)
        state, generation, settings_id = load_cmaes_state(path)
        settings_id == fit_settings_id(setup.genes) || throw(ArgumentError(
            "$path was saved with other fitted genes ($(settings_id["genes"])); use a new --fit.out_dir"))
        log_info("Resuming the network fit from $path (generation $generation)")
        return state, generation + 1
    end
    return initial_cmaes_state(starting_genes(setup.genes, setup.settings, setup.start_params),
                               setup.settings.start_sigma), 1
end

"""
    aec_summary(aec_vs_meg, best, highest, fc_settings, evaluate_mean) -> String

The summary line on the candidates' beta AEC vs the MEG AEC, or why there is
no comparison: `[fit] save_fc` is off, or there is no MEG AEC file (made by
scripts/meg_functional_connectivity.jl from the raw MEG recordings).
"""
function aec_summary(aec_vs_meg, best, highest, fc_settings, evaluate_mean)
    fc_settings === nothing && return "beta AEC vs MEG: not computed ([fit] save_fc = false)"
    fc_settings.meg_aec === nothing &&
        return "beta AEC vs MEG: no MEG AEC to compare with (run scripts/meg_functional_connectivity.jl); " *
               "each candidate's AEC is still saved"
    mean_text = evaluate_mean ? ", mean $(fmt(aec_vs_meg[1]))" : ""
    return "beta AEC vs MEG (r): best phenotype $(fmt(aec_vs_meg[best]))$mean_text, highest $(fmt(highest))"
end

"""
    run_network_fit!(setup; io = stdout) -> CMAESState

Fit the network with CMA-ES. `setup` holds the settings, genes, starting
parameters, connectome and MEG folder (see network_fit.jl). Each generation:

1. draw `λ` candidates around the current mean (plus the mean itself first,
   with `evaluate_mean`, as the least noisy view of progress);
2. evaluate them all on the same noise (`evaluate_network_generation`);
3. update the CMA-ES distribution from the ranking (failures last);
4. write `Gen<g>/summary.txt`, `Gen<g>/violins.png` (best 5 vs MEG),
   `progress.csv` and the state (for restarts).
"""
function run_network_fit!(setup; io::IO = stdout)
    settings, genes = setup.settings, setup.genes
    n_genes = length(genes)
    population_size = settings.population_size > 0 ? settings.population_size : default_cmaes_population(n_genes)
    params = cmaes_parameters(n_genes, population_size)
    state, first_gen = start_network_fit_state(setup)
    fc_settings = get(setup, :fc, nothing)
    fc_settings === nothing || save_fc_reference(settings.out_dir, setup.connectome, fc_settings)
    offset = settings.evaluate_mean ? 1 : 0

    for gen in first_gen:settings.num_generations
        gen_dir = joinpath(settings.out_dir, "Gen$(gen)")
        mkpath(gen_dir)
        println(io, "Generation $gen of $(settings.num_generations): $(fmt_cmaes_state(state))"); flush(io)
        start_time = time()

        rng = Xoshiro(hash((settings.seed, gen, "network fit candidates")))
        sampled = sample_candidates(state, params.λ, rng)
        candidates_x = [reflect_into_unit.(column) for column in eachcol(sampled)]
        settings.evaluate_mean && pushfirst!(candidates_x, reflect_into_unit.(state.mean))
        fitnesses, aec_vs_meg = evaluate_network_generation(candidates_x, gen_dir, setup;
                                                            seed = generation_seed(settings.seed, gen), gen, io)

        sampled_fitnesses = fitnesses[(1 + offset):end]
        n_scored = count(<(PENALTY_FITNESS), sampled_fitnesses)
        if n_scored == 0
            state.sigma /= 2     # nothing to learn from: search closer to the mean
        else
            ranking = cmaes_ranking(sampled_fitnesses, fill(NaN, params.λ), falses(params.λ))
            update_cmaes!(state, sampled, ranking, params; n_scored, max_sigma = CMAES_MAX_SIGMA)
        end

        best = argmin(fitnesses)
        mean_fitness = settings.evaluate_mean ? fitnesses[1] : NaN
        mean_candidate = decode_candidate(reflect_into_unit.(state.mean), genes, setup.start_params, settings)
        best_aec_vs_meg = isempty(filter(isfinite, aec_vs_meg)) ? NaN : maximum(filter(isfinite, aec_vs_meg))
        elapsed = time() - start_time
        summary = """
            Network fit, generation $gen ($(round(elapsed / 60; digits = 1)) min)
            best this generation: Phenotype$best, fitness $(fmt(fitnesses[best]))
            $(settings.evaluate_mean ? "distribution mean (Phenotype1): fitness $(fmt(mean_fitness))\n" : "")\
            $n_scored of $(params.λ) sampled candidates scored
            $(aec_summary(aec_vs_meg, best, best_aec_vs_meg, fc_settings, settings.evaluate_mean))
            new mean: $(fmt_candidate(mean_candidate))
            CMA-ES: $(fmt_cmaes_state(state))
            """
        print(io, summary); flush(io)
        write(joinpath(gen_dir, "summary.txt"), summary)
        log_info(summary)
        save_network_violins(gen, gen_dir, fitnesses, setup.meg_data_dir)

        scored = fitnesses[fitnesses .< PENALTY_FITNESS]
        append_progress_csv(joinpath(settings.out_dir, "progress.csv"), (
            generation = gen,
            mean_fitness = mean_fitness,
            best_this_gen = isempty(scored) ? NaN : minimum(scored),
            median_this_gen = isempty(scored) ? NaN : median(scored),
            best_phenotype = best,
            n_failed = length(fitnesses) - length(scored),
            aec_vs_meg_best = aec_vs_meg[best],
            aec_vs_meg_mean = settings.evaluate_mean ? aec_vs_meg[1] : NaN,
            aec_vs_meg_highest = best_aec_vs_meg,
            sigma = state.sigma,
            minutes = round(elapsed / 60; digits = 2),
        ))
        settings_id = fit_settings_id(genes)
        save_cmaes_state(joinpath(gen_dir, "fit_state.json"), state; generation = gen, settings_id)
        save_cmaes_state(joinpath(settings.out_dir, "fit_state.json"), state; generation = gen, settings_id)
    end
    return state
end
