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
#                            (with [fit] fixed_coupling = true, G and v are held at
#                            their starting values and are not genes)
#   weight_exponent          with [fit] fit_weight_exponent: γ of the connection weights,
#                            streamlines^γ, between [fit] weight_exponent_range
#   <parameter>              each [fit] local_parameters entry, within the GA's
#                            PARAM_BOUNDS (coded as in the GA)
#   spread_<parameter>       for each [fit] spread_parameters entry, the
#                            standard deviation of its regional spread as a
#                            fraction of its GA range, between 0 and [fit] max_spread
#
# With [fit] regional_parameters each region instead has its own genes for those
# parameters and its own fitness, at a fixed G and v: see regional_fit.jl.
#
# Every candidate's beta-band functional connectivity (amplitude envelope
# correlation, computed as for the MEG) is saved too, with its correlation
# with the MEG AEC. With [fit] fc_weight > 0 it is part of the fitness (see
# `fc_term`), so the fit looks for bursts and connectivity like the MEG's
# together; with 0 it is only a record.
#
# CMA-ES itself is the code in src/ga/cmaes.jl, used unchanged. Run with
# network_fit.jl; settings in [fit] in config/network/fit.toml.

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
    shared_fit_settings(section, config; project_root) -> NamedTuple

The settings that the burst fit (`[fit]`) and the FC fit (`[fc_fit]`) in
config/network have in common: what is fitted and its ranges, where the
search starts, how long CMA-ES runs and where the output goes.
"""
function shared_fit_settings(section::AbstractDict, config::AbstractDict; project_root::AbstractString)
    return (
        local_parameters          = Symbol.(section["local_parameters"]),
        spread_parameters         = Symbol.(section["spread_parameters"]),
        global_coupling_range     = Tuple(section["global_coupling_range"]),
        conduction_velocity_range = Tuple(section["conduction_velocity_range"]),
        max_spread                = section["max_spread"],
        start_spread              = section["start_spread"],
        start_conduction_velocity = config["coupling"]["conduction_velocity"],
        num_generations           = section["num_generations"],
        population_size           = section["population_size"],
        start_sigma               = section["start_sigma"],
        num_trials                = section["num_trials"],
        evaluate_mean             = section["evaluate_mean"],
        seed                      = section["seed"],
        out_dir                   = path_in_project(project_root, section["out_dir"]),
        heterogeneity             = heterogeneity_settings_from_config(config),
        inhibitory_plasticity     = plasticity_from_config(config),
    )
end

"""
    network_fit_settings_from_config(config; project_root) -> NamedTuple

Everything the network fit needs: the settings it shares with the FC fit
(`shared_fit_settings` of `[fit]`), plus where the global coupling starts
(`[fit] start_global_coupling`), whether it and the velocity stay there
(`[fit] fixed_coupling`), whether each candidate's functional
connectivity is saved (`[fit] save_fc`) and how much its match with the MEG
counts (`[fit] fc_weight`, and `fc_pattern_weight` for the pattern without
the regions' overall strengths, `fc_ssim_weight` for the SSIM), and what a rhythm outside beta costs
(`beta_weight`, `beta_target`). `[fit] regional_parameters` are the parameters fitted
region by region (regional_fit.jl); if there are any, nothing else is fitted except, with
`fit_to_inhibitory`, the long-range E-to-I strength, from `[coupling] to_inhibitory`. `[fit] fit_weight_exponent`
fits the exponent of the connection weights too, from `[connectome] weight_exponent`.
"""
function network_fit_settings_from_config(config::AbstractDict; project_root::AbstractString)
    fit = config["fit"]
    return merge(shared_fit_settings(fit, config; project_root),
                 (start_global_coupling = fit["start_global_coupling"], save_fc = fit["save_fc"],
                  fc_weight = fit["fc_weight"], fc_pattern_weight = fit["fc_pattern_weight"],
                  fc_ssim_weight = fit["fc_ssim_weight"],
                  beta_weight = fit["beta_weight"], beta_target = fit["beta_target"],
                  fixed_coupling = fit["fixed_coupling"],
                  regional_parameters = Symbol.(fit["regional_parameters"]),
                  regional_stats = Symbol.(fit["regional_stats"]),
                  regional_weights = fit["regional_weights"],
                  difference_weight = fit["difference_weight"],
                  fit_to_inhibitory = fit["fit_to_inhibitory"],
                  start_to_inhibitory = config["coupling"]["to_inhibitory"],
                  fit_weight_exponent = fit["fit_weight_exponent"],
                  weight_exponent_range = Tuple(fit["weight_exponent_range"]),
                  weight_transform = config["connectome"]["weight_transform"],
                  start_weight_exponent = config["connectome"]["weight_exponent"]))
end

"""Whether a network fit also fits the exponent of the connection weights (`[fit] fit_weight_exponent`; the FC fit never does)."""
fits_weight_exponent(settings) = get(settings, :fit_weight_exponent, false)

"""True if global coupling and velocity are held at their starting values (`[fit] fixed_coupling`; the FC fit always fits them)."""
has_fixed_coupling(settings) = get(settings, :fixed_coupling, false)

"""
    fit_genes(settings) -> Vector{FitGene}

The fitted quantities, in gene order: global coupling and conduction velocity
(unless `[fit] fixed_coupling` holds them), the exponent of the connection weights (with
`[fit] fit_weight_exponent`), the local model parameters, then one spread per spread parameter.
With `[fit] regional_parameters`, only those: the genes that every region has.
"""
function fit_genes(settings)
    is_regional(settings) && return [FitGene(string(name), PARAM_BOUNDS[name]..., is_log_scaled(name))
                                     for name in settings.regional_parameters]
    genes = FitGene[]
    if !has_fixed_coupling(settings)
        push!(genes, FitGene("global_coupling", settings.global_coupling_range..., false),
                     FitGene("conduction_velocity", settings.conduction_velocity_range..., true))
    end
    fits_weight_exponent(settings) &&
        push!(genes, FitGene("weight_exponent", settings.weight_exponent_range..., false))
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
[coupling], the weight exponent of [connectome], the local parameters of the starting phenotype, and every
spread at [fit] start_spread.
"""
function starting_genes(genes::Vector{FitGene}, settings, base_params::MassModelParameters)
    function start_value(gene)
        gene.name == "global_coupling" && return settings.start_global_coupling
        gene.name == "conduction_velocity" && return settings.start_conduction_velocity
        gene.name == "weight_exponent" && return settings.start_weight_exponent
        startswith(gene.name, "spread_") && return settings.start_spread
        return getfield(base_params, Symbol(gene.name))
    end
    return [value_to_gene(gene, start_value(gene)) for gene in genes]
end

"""
A decoded candidate: the model parameters shared by every region
(`base_params`), the network `global_coupling` and `conduction_velocity`,
and the regional `spread` of each spread parameter (as a fraction of its
GA range). `values` holds every fitted quantity by name, for reports, with
the global coupling and velocity first even when they are held fixed.
`region_params` holds each region's parameters in a fit region by region
(regional_fit.jl), otherwise `nothing`. `to_inhibitory` is the long-range E-to-I
strength if it is fitted; `nothing` leaves it at `[coupling] to_inhibitory`. `weight_exponent` is
the exponent of the connection weights if it is fitted; `nothing` leaves them as configured.
"""
struct NetworkCandidate
    base_params::MassModelParameters
    global_coupling::Float64
    conduction_velocity::Float64
    spread::Vector{Float64}
    values::Vector{Pair{String,Float64}}
    region_params::Union{Nothing,Vector{MassModelParameters}}
    to_inhibitory::Union{Nothing,Float64}
    weight_exponent::Union{Nothing,Float64}
end

"""
    decode_candidate(x, genes, start_params, settings) -> NetworkCandidate

The candidate coded by genes `x` (each in [0, 1]); parameters that are not
fitted keep their values in `start_params`, and with `[fit] fixed_coupling`
the global coupling and velocity are the starting ones in `settings`.
"""
function decode_candidate(x::AbstractVector{<:Real}, genes::Vector{FitGene},
                          start_params::MassModelParameters, settings)
    is_regional(settings) && return decode_regional_candidate(x, genes, start_params, settings)
    values = [gene.name => gene_to_value(gene, xi) for (gene, xi) in zip(genes, x)]
    if has_fixed_coupling(settings)
        pushfirst!(values, "global_coupling" => settings.start_global_coupling,
                           "conduction_velocity" => settings.start_conduction_velocity)
    end
    lookup = Dict(values)
    local_values = (name => lookup[string(name)] for name in settings.local_parameters)
    base_params = MassModelParameters(start_params; local_values...)
    spread = [lookup["spread_$(name)"] for name in settings.spread_parameters]
    return NetworkCandidate(base_params, lookup["global_coupling"], lookup["conduction_velocity"],
                            spread, values, nothing, nothing, get(lookup, "weight_exponent", nothing))
end

"""
    candidate_weights(candidate, setup) -> Matrix

The scaled connection weights of a candidate: `setup.weights`, or, when their exponent is
fitted, `setup.weights_at(exponent)`.
"""
candidate_weights(candidate::NetworkCandidate, setup) =
    candidate.weight_exponent === nothing ? setup.weights : setup.weights_at(candidate.weight_exponent)

"""
    candidate_region_parameters(candidate, n_regions, settings) -> Vector{MassModelParameters}

One parameter set per region: the candidate's parameters with its regional
spread added. The random pattern of the spread comes from [heterogeneity]
seed, so it is the same in every candidate (only its size is fitted), and a
regional map from [heterogeneity] is applied too if one is set. In a fit region
by region the candidate already has them.
"""
function candidate_region_parameters(candidate::NetworkCandidate, n_regions::Integer, settings)
    candidate.region_params === nothing || return candidate.region_params
    h = settings.heterogeneity
    heterogeneity = HeterogeneitySettings(spread_parameters = settings.spread_parameters,
                                          spread = candidate.spread, map_file = h.map_file,
                                          map_parameters = h.map_parameters,
                                          map_scaling = h.map_scaling, seed = h.seed,
                                          region_file = h.region_file)
    return regional_parameters(candidate.base_params, n_regions, heterogeneity)
end

"""
    simulate_candidate(candidate, connectome, weights, network_settings, settings; seed)
        -> (output, learned_parameter)

Run the candidate's network `settings.num_trials` times (trial `t` with
noise seed `(seed, t)`, so every candidate of a generation gets the same
noise) and stack the outputs: (regions × trials) × samples. `output` is
`nothing` if any run blew up.

With [inhibitory_plasticity] on, the candidate's network first learns each
region's η_0E or κSEI in a burn-in (once, shared by its trials), aiming at the
candidate's own uncoupled rate; `learned_parameter` is the result
(`nothing` when off). See network_plasticity.jl.
"""
function simulate_candidate(candidate::NetworkCandidate, connectome::Connectome, weights::AbstractMatrix,
                            network_settings::NetworkSettings, settings; seed)
    params = candidate_region_parameters(candidate, number_of_regions(connectome), settings)
    run_settings = NetworkSettings(network_settings; global_coupling = candidate.global_coupling,
                                   conduction_velocity = candidate.conduction_velocity,
                                   coupling_to_inhibitory = something(candidate.to_inhibitory,
                                                                      network_settings.coupling_to_inhibitory))
    params, learned_parameter = apply_homeostatic_plasticity(
        params, candidate.base_params, connectome, run_settings, settings.inhibitory_plasticity;
        weights, seed = hash(seed))
    outputs = Matrix{Float64}[]
    for trial in 1:settings.num_trials
        output = simulate_network(params, connectome, run_settings; weights, seed = hash((seed, trial)),
                                  start_states = start_states_after(learned_parameter))
        all(isfinite, output) || return (; output = nothing, learned_parameter)
        push!(outputs, output)
    end
    return (; output = reduce(vcat, outputs), learned_parameter)
end

"""
    score_candidate(output, candidate_dir, sampling_rate, meg_data_dir) -> NamedTuple

Burst statistics of every region of every trial (found as in the
GA, with silent regions given a rate of 0: see
`silent_rows_as_zero_rate`), written to `candidate_dir` as
`pop_current_burst_*.txt`, and their fitness against the MEG. Returns
`(fitness, terms, n_without_bursts, err, stats)`; on failure the fitness is `PENALTY_FITNESS` and `err` says why.
"""
function score_candidate(output, candidate_dir::AbstractString, sampling_rate::Real,
                         meg_data_dir::AbstractString)
    mkpath(candidate_dir)
    output === nothing && return (fitness = PENALTY_FITNESS, terms = nothing,
                                  n_without_bursts = 0, err = "simulation blew up", stats = nothing)
    stats = silent_rows_as_zero_rate(burst_stats(output, sampling_rate, burst_options))
    write_burst_stats(candidate_dir, stats)
    log_burst_problems(candidate_dir, stats)
    n_without_bursts = count(!isfinite, stats.duration)
    try
        terms = fitness_terms(meg_data_dir, candidate_dir; fitness_options...)
        return (fitness = sum(terms), terms, n_without_bursts, err = nothing, stats)
    catch e
        is_no_bursts_error(e) || rethrow()
        return (fitness = PENALTY_FITNESS, terms = nothing, n_without_bursts, err = "no bursts in any region",
                stats = nothing)
    end
end

"""
    fc_settings_from_config(config, n_regions; meg_fc_path) -> NamedTuple

How the network fit computes each candidate's functional connectivity: the
envelope correlation settings of [analysis] in config/network/analysis.toml (`band`,
`orthogonalisation`, `window_s`) and the MEG beta AEC to compare with
(`meg_aec`, `nothing` if scripts/meg_functional_connectivity.jl has not been
run or its region count differs from the network's).
"""
function fc_settings_from_config(config::AbstractDict, n_regions::Integer; meg_fc_path::AbstractString)
    analysis = config["analysis"]
    meg_fc = load_meg_connectivity(meg_fc_path, analysis)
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
((regions × trials) × samples). Each trial is resampled to the burst detection rate and
goes through `envelope_correlation`, exactly as each MEG recording does in
scripts/meg_functional_connectivity.jl; the trials' matrices are averaged
(as the MEG recordings' are). With `bold_tr_s > 0` it is the BOLD-like FC
(`bold_correlation`) instead, for comparing with fMRI.
"""
function candidate_beta_aec(output::AbstractMatrix, n_regions::Integer, sampling_rate::Real, fc_settings;
                            bold_tr_s::Real = 0)
    analysis_fs = burst_sampling_rate(burst_options)
    n_trials = size(output, 1) ÷ n_regions
    trial_aecs = map(1:n_trials) do trial
        regions = (trial - 1) * n_regions + 1:trial * n_regions
        resampled = resample_rows(output[regions, :], sampling_rate, analysis_fs)
        bold_tr_s > 0 && return bold_correlation(resampled, analysis_fs; band = fc_settings.band, tr_s = bold_tr_s)
        envelope_correlation(resampled, analysis_fs; band = fc_settings.band,
                             orthogonalisation = fc_settings.orthogonalisation,
                             window_s = fc_settings.window_s)
    end
    return mean(trial_aecs)
end

"""
    save_candidate_fc(candidate_dir, aec, fc_match, fc_settings)

Save a candidate's beta AEC as `beta_aec.csv` (the plain matrix, regions in
config/network's region order) and `functional_connectivity.jld2` (the matrix,
its `match_with_meg` and the settings used).
"""
function save_candidate_fc(candidate_dir::AbstractString, aec::AbstractMatrix, fc_match::NamedTuple, fc_settings)
    writedlm(joinpath(candidate_dir, "beta_aec.csv"), aec, ',')
    JLD2.jldsave(joinpath(candidate_dir, "functional_connectivity.jld2"); aec, fc_match...,
                 band = collect(fc_settings.band), orthogonalisation = fc_settings.orthogonalisation,
                 window_s = fc_settings.window_s)
    return candidate_dir
end

"""How `without_region_strengths` removes the strengths, saved with each candidate's pattern r (scripts/fc_pattern.py reads it)."""
const PATTERN_DEFINITION = "strengths multiplied"

"""The match of a candidate whose connectivity could not be compared with the MEG's."""
const NO_FC_MATCH = (aec_vs_meg = NaN, pattern_vs_meg = NaN, ssim_vs_meg = NaN)

"""
    match_with_meg(aec, meg_aec) -> (; aec_vs_meg, pattern_vs_meg, ssim_vs_meg)

Correlation of a beta AEC matrix with the MEG's (upper triangles), the
same without the regions' overall strengths (`without_region_strengths`), and
their `structural_similarity`.
NaN without MEG AEC.
"""
function match_with_meg(aec::AbstractMatrix, meg_aec)
    meg_aec === nothing && return NO_FC_MATCH
    return (aec_vs_meg = connectivity_similarity(aec, meg_aec),
            pattern_vs_meg = connectivity_similarity(without_region_strengths(aec), without_region_strengths(meg_aec)),
            ssim_vs_meg = structural_similarity(aec, meg_aec))
end

"""
    candidate_fc(output, candidate_dir, n_regions, sampling_rate, fc_settings) -> NamedTuple

Compute and save a candidate's beta AEC; returns it (`aec`) and its `match_with_meg` as
`fc_match` (`nothing` and `NO_FC_MATCH` when the simulation failed). Any error is logged, not thrown: the connectivity is a record and
must not stop the fit.
"""
function candidate_fc(output, candidate_dir::AbstractString, n_regions::Integer, sampling_rate::Real, fc_settings)
    output === nothing && return (aec = nothing, fc_match = NO_FC_MATCH)
    try
        aec = candidate_beta_aec(output, n_regions, sampling_rate, fc_settings)
        fc_match = match_with_meg(aec, fc_settings.meg_aec)
        save_candidate_fc(candidate_dir, aec, fc_match, fc_settings)
        return (; aec, fc_match)
    catch e
        log_info("$candidate_dir: functional connectivity FAILED: $(sprint(showerror, e))")
        return (aec = nothing, fc_match = NO_FC_MATCH)
    end
end

"""
    fc_term(weight, r) -> Float64

What a match with the MEG's connectivity (a correlation or the SSIM) adds to a candidate's fitness:
`weight × (1 - r)` (0 = perfect match). 0 when `weight` is 0;
`PENALTY_FITNESS` if `r` could not be computed.
"""
function fc_term(weight::Real, r::Real)
    weight == 0 && return 0.0
    return isfinite(r) ? weight * (1 - r) : PENALTY_FITNESS
end

"""
    fc_fitness_terms(fc_match, settings) -> (; fc, pattern, ssim)

The `fc_term` of a candidate's whole beta AEC (`fc_weight`), of its pattern
without region strengths (`fc_pattern_weight`) and of its SSIM (`fc_ssim_weight`).
"""
fc_fitness_terms(fc_match::NamedTuple, settings) =
    (fc = fc_term(get(settings, :fc_weight, 0.0), fc_match.aec_vs_meg),
     pattern = fc_term(get(settings, :fc_pattern_weight, 0.0), fc_match.pattern_vs_meg),
     ssim = fc_term(get(settings, :fc_ssim_weight, 0.0), fc_match.ssim_vs_meg))

"""A candidate's match with the MEG's connectivity for its line of the log (empty without one)."""
function describe_fc_match(fc_match::NamedTuple, fc_terms::NamedTuple)
    isfinite(fc_match.aec_vs_meg) || return ""
    in_fitness(term) = term > 0 ? " (FC term $(fmt(term)))" : ""
    return "  AEC vs MEG r $(fmt(fc_match.aec_vs_meg))$(in_fitness(fc_terms.fc)), " *
           "pattern r $(fmt(fc_match.pattern_vs_meg))$(in_fitness(fc_terms.pattern)), " *
           "SSIM $(fmt(fc_match.ssim_vs_meg))$(in_fitness(fc_terms.ssim))"
end

"""
    beta_shares(output, fs) -> Vector

Power at 13-30 Hz as a share of the power at 13-48 Hz, for each row
of `output`: near 1 when the main rhythm is beta, low when it is faster. The
beta burst statistics and the beta FC can look right beside a faster rhythm,
which they do not see. In the MEG it is about 0.67.
"""
function beta_shares(output::AbstractMatrix, fs::Real)
    window = round(Int, 2 * fs)
    shares = zeros(size(output, 1))
    Threads.@threads for row in axes(output, 1)
        signal = output[row, :]
        spectrum = welch_pgram(signal .- mean(signal), window, window ÷ 2; fs, window = hanning)
        power_between(low, high) = sum(spectrum.power[low .<= spectrum.freq .< high])
        shares[row] = power_between(13, 30) / power_between(13, 48)
    end
    return shares
end

"""The mean of `beta_shares` over the rows of `output`, NaN without output."""
beta_share(output, fs::Real) = output === nothing ? NaN : mean(beta_shares(output, fs))

"""
    beta_term(share, settings) -> Float64

What a rhythm outside beta adds to the fitness: `beta_weight × (beta_target -
share)` when the `beta_share` is below the target, otherwise 0.
"""
function beta_term(share::Real, settings)
    weight = get(settings, :beta_weight, 0.0)
    weight == 0 && return 0.0
    return isfinite(share) ? weight * max(settings.beta_target - share, 0.0) : PENALTY_FITNESS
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
    save_candidate(candidate_dir, index, candidate, x, fitness, gen; fc_match = NO_FC_MATCH, beta = (share = NaN, term = 0.0))

Save a candidate as `phenotype<index>.json` (the shared model parameters,
in the GA's format, so scripts/plot_violins.py can read the run) and
`network<index>.json` (every fitted value and gene, and its
`match_with_meg` and `beta_share`, `null` when not computed, and `beta_term`).
"""
function save_candidate(candidate_dir::AbstractString, index::Integer, candidate::NetworkCandidate,
                        x::AbstractVector, fitness::Real, gen::Integer; fc_match::NamedTuple = NO_FC_MATCH,
                        beta::NamedTuple = (share = NaN, term = 0.0))
    phenotype = from_chromosome_phenotype(encode_params(candidate.base_params), gen)
    push!(phenotype.fitness_history, fitness)
    save_phenotype_json(phenotype, joinpath(candidate_dir, "phenotype$(index).json"))
    network = Dict{String,Any}("fitness" => fitness, "genes" => collect(x),
                               "values" => Dict(candidate.values), "pattern_definition" => PATTERN_DEFINITION,
                               "beta_share" => isfinite(beta.share) ? beta.share : nothing, "beta_term" => beta.term,
                               (String(name) => (isfinite(r) ? r : nothing) for (name, r) in pairs(fc_match))...)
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
    evaluate_network_generation(candidates_x, gen_dir, setup; seed, io)
        -> (; fitnesses, fc_matches, beta_shares, region_fitnesses)

Evaluate the candidates (one gene vector each) of one generation. All
network simulations run first, in parallel on the Julia threads (each one
is single-threaded); then each candidate's regions go through the HMM (which
is threaded over regions), the fitness and, if `setup.fc` is given (see
`fc_settings_from_config`), the beta AEC. Candidate `i` is saved in
`gen_dir/Phenotype<i>/`. Returns the fitnesses (`PENALTY_FITNESS` for
failures) and each candidate's `match_with_meg` and `beta_share`. In a fit region by
region a candidate's fitness is the mean of its regions' (`region_fitness`), which are returned as
`region_fitnesses` (regions × candidates; otherwise `nothing`), and each candidate folder gets a
`regional_parameters.csv`.
"""
function evaluate_network_generation(candidates_x::Vector{Vector{Float64}}, gen_dir::AbstractString,
                                     setup; seed, gen::Integer, io::IO = stdout)
    n = length(candidates_x)
    candidates = [decode_candidate(x, setup.genes, setup.start_params, setup.settings) for x in candidates_x]

    println(io, "  simulating $n networks × $(setup.settings.num_trials) trials ",
            "($(setup.network_settings.duration_ms / 1000) s each) on $(Threads.nthreads()) threads ..."); flush(io)
    simulation_time = @elapsed begin
        outputs = Vector{Any}(nothing, n)
        learned_parameter = Vector{Any}(nothing, n)
        Threads.@threads :dynamic for i in 1:n
            outputs[i], learned_parameter[i] = try
                simulate_candidate(candidates[i], setup.connectome, candidate_weights(candidates[i], setup),
                                   setup.network_settings, setup.settings; seed)
            catch e
                log_info("Gen $gen candidate $i: simulation FAILED: $(sprint(showerror, e))")
                (nothing, nothing)
            end
        end
    end
    println(io, "  simulated in $(round(simulation_time / 60; digits = 1)) min"); flush(io)

    fitnesses = fill(PENALTY_FITNESS, n)
    fc_matches = fill(NO_FC_MATCH, n)
    mean_beta_shares = fill(NaN, n)
    n_regions = number_of_regions(setup.connectome)
    targets = is_regional(setup.settings) ? region_targets(setup.meg_data_dir, n_regions; region_target_options(setup.settings, fitness_options)...) : nothing
    region_fitnesses = targets === nothing ? nothing : fill(PENALTY_FITNESS, n_regions, n)
    fc_settings = get(setup, :fc, nothing)
    stats = fitness_options_term_names()
    for i in 1:n
        candidate_dir = joinpath(gen_dir, "Phenotype$(i)")
        start_time = time()
        result = try
            score_candidate(outputs[i], candidate_dir, setup.network_settings.sampling_rate, setup.meg_data_dir)
        catch e
            log_info("Gen $gen candidate $i: bursts/fitness FAILED: $(sprint(showerror, e))")
            (fitness = PENALTY_FITNESS, terms = nothing, n_without_bursts = 0,
             err = "burst detection failed: $(first(sprint(showerror, e), 100))", stats = nothing)
        end
        aec = nothing
        if fc_settings !== nothing
            aec, fc_matches[i] = candidate_fc(outputs[i], candidate_dir, n_regions,
                                              setup.network_settings.sampling_rate, fc_settings)
        end
        shares = outputs[i] === nothing ? [NaN] : beta_shares(outputs[i], setup.network_settings.sampling_rate)
        mean_beta_shares[i] = mean(shares)
        outputs[i] = nothing     # free the memory
        fc_terms = fc_fitness_terms(fc_matches[i], setup.settings)
        beta = (share = mean_beta_shares[i], term = beta_term(mean_beta_shares[i], setup.settings))
        fitnesses[i] = min(result.fitness + sum(fc_terms) + beta.term, PENALTY_FITNESS)
        regions_text = ""
        if targets !== nothing && fitnesses[i] < PENALTY_FITNESS
            burst_values = region_burst_values(result.stats, targets, n_regions)
            region_shares = vec(mean(reshape(shares, n_regions, :); dims = 2))
            region_fitnesses[:, i] = region_fitness(burst_values, targets, aec, fc_settings === nothing ? nothing : fc_settings.meg_aec,
                                                    region_shares, setup.settings) .+
                                     region_difference_term(region_genes(candidates_x[i], setup.settings), length(setup.genes),
                                                            setup.settings)
            fitnesses[i] = mean(region_fitnesses[:, i])
            save_region_table(joinpath(candidate_dir, "regional_parameters.csv"), setup.connectome.labels,
                              candidates[i], setup.genes, burst_values, targets, region_fitnesses[:, i])
            regions_text = "\n       regions vs their MEG region: " *
                           join(("$name r $(fmt(r))" for (name, r) in match_of_regions(burst_values, targets)), ", ")
        end
        save_candidate(candidate_dir, i, candidates[i], candidates_x[i], fitnesses[i], gen;
                       fc_match = fc_matches[i], beta)
        if learned_parameter[i] !== nothing
            save_learned_parameter(joinpath(candidate_dir, "learned_parameter.csv"), learned_parameter[i],
                                    setup.connectome.labels)
            log_info("Gen $gen candidate $i: $(describe_learned_parameter(learned_parameter[i]))")
        end
        terms = result.terms === nothing ? "" :
                join(("$(name) $(fmt(getproperty(result.terms, name)))" for name in stats), ", ")
        problem = result.err !== nothing ? "  [$(result.err)]" :
                  result.n_without_bursts > 0 ? "  [$(result.n_without_bursts) regions without bursts]" : ""
        fc_text = describe_fc_match(fc_matches[i], fc_terms) *
                  (isfinite(beta.share) ? "  beta share $(fmt(beta.share))" * (beta.term > 0 ? " (term $(fmt(beta.term)))" : "") : "")
        line = "  $(lpad(i, 3))  fitness $(rpad(fmt(fitnesses[i]), 8)) $terms$fc_text  " *
               "($(round(time() - start_time; digits = 0)) s)$problem\n       $(fmt_candidate(candidates[i]))$regions_text"
        println(io, line); flush(io)
        log_info("Gen $gen candidate $i: $line")
    end
    return (; fitnesses, fc_matches, beta_shares = mean_beta_shares, region_fitnesses)
end

"""
What the genes mean (names and ranges). Saved with the CMA-ES state, so a
run is not resumed with different genes.
"""
fit_settings_id(genes::Vector{FitGene}) =
    Dict{String,Any}("genes" => join(("$(g.name)[$(g.low),$(g.high)$(g.log_scale ? ",log" : "")]" for g in genes), " "))

"""
Add the plasticity settings to a fit's settings id when it is on
(left out when off, so older runs still resume): it changes what a set of
genes does.
"""
function add_plasticity_to_settings_id!(settings_id::AbstractDict, plasticity)
    plasticity.enabled || return settings_id
    target = plasticity.target_rate === nothing ? "uncoupled rate" : "$(1000 * plasticity.target_rate) Hz"
    settings_id["inhibitory_plasticity"] =
        "$(plasticity.rule), learning rate $(plasticity.learning_rate), target $target, burn-in $(plasticity.burn_in_ms) ms"
    return settings_id
end

"""
    fit_cmaes_parameters(settings, n_genes) -> CMAESParameters

The CMA-ES constants of a network fit: `settings.population_size`
candidates per generation, or Hansen's default for `n_genes` genes when it
is 0.
"""
function fit_cmaes_parameters(settings, n_genes::Integer)
    population_size = settings.population_size > 0 ? settings.population_size : default_cmaes_population(n_genes)
    return cmaes_parameters(n_genes, population_size)
end

"""
    resume_or_start_fit(setup, settings_id; name, other_settings_message) -> (state, first_gen)

Where a network fit (`name`, e.g. "network fit") starts: the latest state
saved in its output folder (`fit_state.json`) if there is one, so a stopped
fit carries on, otherwise a fresh CMA-ES state at the starting genes
(`starting_genes`) with step size `[fit] start_sigma`. A saved state made
with other genes (another `settings_id`) is refused with
`other_settings_message`.
"""
function resume_or_start_fit(setup, settings_id::AbstractDict; name::AbstractString,
                             other_settings_message::AbstractString)
    path = joinpath(setup.settings.out_dir, "fit_state.json")
    if isfile(path)
        state, generation, saved_settings_id = load_fit_state(path)
        saved_settings_id == settings_id ||
            throw(ArgumentError("$path $other_settings_message (saved with $(saved_settings_id))"))
        log_info("Resuming the $name from $path (generation $generation)")
        return state, generation + 1
    end
    if is_regional(setup.settings)
        start = regional_starting_genes(setup.genes, setup.settings, setup.start_params, number_of_regions(setup.connectome))
        n_genes = length(setup.genes)
        regions = [initial_cmaes_state(start[region_gene_range(i, n_genes)], setup.settings.start_sigma)
                   for i in 1:length(start) ÷ n_genes]
        shared = fits_to_inhibitory(setup.settings) ?
                 initial_cmaes_state([setup.settings.start_to_inhibitory], TO_INHIBITORY_START_SIGMA) : nothing
        return RegionalCMAESState(regions, shared), 1
    end
    return initial_cmaes_state(starting_genes(setup.genes, setup.settings, setup.start_params),
                               setup.settings.start_sigma), 1
end

"""
    load_fit_state(path) -> (state, generation, settings_id)

Read the saved state of a network fit: a single CMA-ES, or one per region
(`RegionalCMAESState`).
"""
function load_fit_state(path::AbstractString)
    saved = JSON3.read(read(path, String))
    haskey(saved, :regions) || return load_cmaes_state(path)
    settings_id = Dict{String,Any}(String(key) => value for (key, value) in pairs(saved.settings_id))
    shared = haskey(saved, :to_inhibitory) ? cmaes_state_from_dict(saved.to_inhibitory) : nothing
    return RegionalCMAESState([cmaes_state_from_dict(region) for region in saved.regions], shared),
           Int(saved.generation), settings_id
end

"""The genes at the centre of the search."""
distribution_mean(state::CMAESState) = state.mean

"""The step size of the search."""
step_size(state::CMAESState) = state.sigma

"""
    keep_start_params_of_fit(setup, first_gen; name) -> setup

A fit that is carried on (`first_gen > 1`) keeps the starting phenotype it
began with. `[model] phenotype` may name another one by now (a run folder
means its latest generation), and the parameters that are not fitted would
change halfway while the CMA-ES state stays. They are read back from the first
generation's Phenotype1, where they are saved unchanged.
"""
function keep_start_params_of_fit(setup, first_gen::Integer; name::AbstractString)
    first_gen > 1 || return setup
    saved = joinpath(generation_dir(setup.settings.out_dir, 1), "Phenotype1", "phenotype1.json")
    isfile(saved) || return setup
    start_params, _ = load_phenotype_parameters(saved)
    has_third_population(start_params) == has_third_population(setup.start_params) ||
        error("the $name in $(setup.settings.out_dir) started from a node with another number of populations than the " *
              "phenotype given now: give the same --model.phenotype as before, or a new out_dir")
    fitted = is_regional(setup.settings) ? setup.settings.regional_parameters : setup.settings.local_parameters
    changed = [parameter for parameter in param_order() if !(parameter in fitted) &&
               !isapprox(getfield(start_params, parameter), getfield(setup.start_params, parameter); rtol = 1e-6)]
    isempty(changed) && return setup
    message = "Carrying on the $name in $(setup.settings.out_dir) with the parameters it started from, not those " *
              "of the phenotype given now ($(length(changed)) differ). Use a new out_dir to fit that one."
    println(message); log_info(message)
    return merge(setup, (; start_params))
end

"""
    draw_fit_candidates(state, params, settings, gen, label) -> (sampled, candidates_x)

The candidates of generation `gen` of a network fit. The `λ` draws are
seeded from `(settings.seed, gen, label)`, so a rerun draws the same ones.
`sampled` holds the raw draws (one column each), which the CMA-ES update
needs; `candidates_x` holds the gene vectors that are evaluated: each draw
reflected into [0, 1], with the distribution mean first when
`settings.evaluate_mean`.
"""
function draw_fit_candidates(state, params::CMAESParameters, settings, gen::Integer,
                             label::AbstractString)
    rng = Xoshiro(hash((settings.seed, gen, label)))
    sampled = sample_candidates(state, params.λ, rng)
    candidates_x = [reflect_into_unit.(column) for column in eachcol(sampled)]
    settings.evaluate_mean && pushfirst!(candidates_x, reflect_into_unit.(distribution_mean(state)))
    return sampled, candidates_x
end

"""
    update_fit_distribution!(state, sampled, fitnesses, params; evaluate_mean) -> n_scored

Move the CMA-ES distribution of a network fit after one generation. Only
the sampled candidates count (the distribution mean, evaluated first with
`evaluate_mean`, is left out); they are ranked by fitness, failures last,
and passed to `update_or_shrink!`. Returns how many of them were scored.
"""
function update_fit_distribution!(state::CMAESState, sampled::AbstractMatrix, fitnesses::AbstractVector,
                                  params::CMAESParameters; evaluate_mean::Bool)
    sampled_fitnesses = fitnesses[(evaluate_mean ? 2 : 1):end]
    n_scored = count(<(PENALTY_FITNESS), sampled_fitnesses)
    ranking = cmaes_ranking(sampled_fitnesses, fill(NaN, params.λ), falses(params.λ))
    update_or_shrink!(state, sampled, ranking, params; n_scored, max_sigma = CMAES_MAX_SIGMA)
    return n_scored
end

"""
    aec_summary(fc_matches, best, fc_settings, evaluate_mean) -> String

The summary lines on the candidates' beta AEC vs the MEG AEC, or why there is
no comparison: `[fit] save_fc` is off, or there is no MEG AEC file (made by
scripts/meg_functional_connectivity.jl from the raw MEG recordings).
"""
function aec_summary(fc_matches, best, fc_settings, evaluate_mean)
    fc_settings === nothing && return "beta AEC vs MEG: not computed ([fit] save_fc = false)"
    fc_settings.meg_aec === nothing &&
        return "beta AEC vs MEG: no MEG AEC to compare with (run scripts/meg_functional_connectivity.jl); " *
               "each candidate's AEC is still saved"
    function summary_line(label, measure)
        r = getproperty.(fc_matches, measure)
        mean_text = evaluate_mean ? ", mean $(fmt(r[1]))" : ""
        return "$label: best phenotype $(fmt(r[best]))$mean_text, highest $(fmt(highest_finite(r)))"
    end
    return summary_line("beta AEC vs MEG (r)", :aec_vs_meg) * "\n" *
           summary_line("its pattern without region strengths (r)", :pattern_vs_meg) * "\n" *
           summary_line("beta AEC vs MEG (SSIM)", :ssim_vs_meg)
end

"""The highest of `values` that is not NaN (NaN if none is)."""
function highest_finite(values)
    finite = filter(isfinite, values)
    return isempty(finite) ? NaN : maximum(finite)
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
    params = fit_cmaes_parameters(settings, length(genes))
    settings_id = fit_settings_id(genes)
    is_regional(settings) && (settings_id["region by region"] =
        "start file '$(settings.heterogeneity.region_file)', difference_weight $(settings.difference_weight)")
    # (left out when empty, so older runs still resume)
    regional_stats = get(settings, :regional_stats, Symbol[])
    is_regional(settings) && !isempty(regional_stats) && (settings_id["regional_stats"] = join(regional_stats, ", "))
    regional_weights = get(settings, :regional_weights, Float64[])
    is_regional(settings) && !isempty(regional_weights) && (settings_id["regional_weights"] = join(regional_weights, ", "))
    fits_to_inhibitory(settings) && (settings_id["to_inhibitory"] = "fitted, from $(settings.start_to_inhibitory)")
    # another FC weight is another fitness (left out when 0, so older runs still resume)
    fc_weight = get(settings, :fc_weight, 0.0)
    fc_weight > 0 && (settings_id["fc_weight"] = fc_weight)
    fc_pattern_weight = get(settings, :fc_pattern_weight, 0.0)
    # (with how the region strengths are removed: until 26 Dec 2026 they were added, not multiplied)
    fc_pattern_weight > 0 && (settings_id["fc_pattern_weight"] = "$fc_pattern_weight, $PATTERN_DEFINITION")
    fc_ssim_weight = get(settings, :fc_ssim_weight, 0.0)
    fc_ssim_weight > 0 && (settings_id["fc_ssim_weight"] = fc_ssim_weight)
    get(settings, :beta_weight, 0.0) > 0 &&
        (settings_id["beta"] = "$(settings.beta_weight) × ($(settings.beta_target) - share)")
    # the genes don't show at which G and v they were fixed
    has_fixed_coupling(settings) && (settings_id["fixed_coupling"] =
        "G $(settings.start_global_coupling), v $(settings.start_conduction_velocity) m/s")
    # nor the exponent of the weights if it is not fitted (left out for the other transforms, so older runs still resume)
    get(settings, :weight_transform, "log") == "power" && !fits_weight_exponent(settings) &&
        (settings_id["weight_exponent"] = settings.start_weight_exponent)
    add_plasticity_to_settings_id!(settings_id, settings.inhibitory_plasticity)
    state, first_gen = resume_or_start_fit(setup, settings_id; name = "network fit",
        other_settings_message = "was saved with other fitted genes, fixed G or velocity, weight exponent, regional_stats, regional_weights, fc_weight, fc_pattern_weight, fc_ssim_weight, beta_weight, beta_target or inhibitory plasticity; use a new --fit.out_dir")
    setup = keep_start_params_of_fit(setup, first_gen; name = "network fit")
    fc_settings = get(setup, :fc, nothing)
    fc_settings === nothing || save_fc_reference(settings.out_dir, setup.connectome, fc_settings)

    for gen in first_gen:settings.num_generations
        gen_dir = generation_dir(settings.out_dir, gen)
        mkpath(gen_dir)
        println(io, "Generation $gen of $(settings.num_generations): $(fmt_cmaes_state(state))"); flush(io)
        start_time = time()

        sampled, candidates_x = draw_fit_candidates(state, params, settings, gen, "network fit candidates")
        (; fitnesses, fc_matches, beta_shares, region_fitnesses) =
            evaluate_network_generation(candidates_x, gen_dir, setup; seed = generation_seed(settings.seed, gen), gen, io)
        n_scored = update_fit_distribution!(state, sampled, something(region_fitnesses, fitnesses), params;
                                            evaluate_mean = settings.evaluate_mean)

        best = argmin(fitnesses)
        mean_fitness = settings.evaluate_mean ? fitnesses[1] : NaN
        mean_candidate = decode_candidate(reflect_into_unit.(distribution_mean(state)), genes, setup.start_params, settings)
        elapsed = time() - start_time
        summary = """
            Network fit, generation $gen ($(round(elapsed / 60; digits = 1)) min)
            best this generation: Phenotype$best, fitness $(fmt(fitnesses[best]))
            $(settings.evaluate_mean ? "distribution mean (Phenotype1): fitness $(fmt(mean_fitness))\n" : "")\
            $n_scored of $(params.λ) sampled candidates scored
            $(aec_summary(fc_matches, best, fc_settings, settings.evaluate_mean))
            beta share of the 13-48 Hz power: best phenotype $(fmt(beta_shares[best]))\
            $(settings.evaluate_mean ? ", mean $(fmt(beta_shares[1]))" : "")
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
            aec_vs_meg_best = fc_matches[best].aec_vs_meg,
            aec_vs_meg_mean = settings.evaluate_mean ? fc_matches[1].aec_vs_meg : NaN,
            aec_vs_meg_highest = highest_finite(getproperty.(fc_matches, :aec_vs_meg)),
            sigma = step_size(state),
            minutes = round(elapsed / 60; digits = 2),
            # new columns go last, so that the rows of a run started before them stay right
            pattern_vs_meg_best = fc_matches[best].pattern_vs_meg,
            pattern_vs_meg_mean = settings.evaluate_mean ? fc_matches[1].pattern_vs_meg : NaN,
            pattern_vs_meg_highest = highest_finite(getproperty.(fc_matches, :pattern_vs_meg)),
            beta_share_best = beta_shares[best],
            beta_share_mean = settings.evaluate_mean ? beta_shares[1] : NaN,
            ssim_vs_meg_best = fc_matches[best].ssim_vs_meg,
            ssim_vs_meg_mean = settings.evaluate_mean ? fc_matches[1].ssim_vs_meg : NaN,
            ssim_vs_meg_highest = highest_finite(getproperty.(fc_matches, :ssim_vs_meg)),
        ))
        save_cmaes_state_files("fit_state.json", settings.out_dir, gen_dir, state; generation = gen, settings_id)
    end
    return state
end
