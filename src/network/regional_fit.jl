# Fitting parameters region by region ([fit] regional_parameters): every region
# of the network gets its own values of these parameters, so that its burst
# statistics match those of its own MEG region. Used by network_fit.jl; the
# settings are in [fit] in config/network/fit.toml.
#
# All parameters of all regions in one CMA-ES would be a search in 78 × k
# dimensions, far too many for the few hundred network runs a fit can afford.
# But one network run shows how well all 78 regions do at once. So each region
# has its own small CMA-ES (k genes, the code in cmaes.jl), and they share the
# network runs: candidate network c is made of draw c of every region, and each
# region ranks its draws by its own fitness. A generation costs as many network
# runs as a fit with parameters shared by all regions.
#
# A region's fitness (`region_fitness`) is
#
#   Σ_stats weight × |model - MEG| / scale      its own burst statistics ([fit] regional_stats)
#   + fc_weight × its share of 1 - r            its row of the beta FC
#   + fc_ssim_weight × (1 - SSIM)               of the whole network, the same for every region
#   + beta_weight × (beta_target - its beta share), if that is lower
#   + difference_weight × Σ_genes ((its gene - the mean region's) / 0.01)²
#
# The last part keeps regions alike unless their bursts ask for a difference. One run's burst
# statistics are noisy, and two parameters can do the same job, so without it the regions drift
# apart in ways the bursts hardly show, and that costs the FC.
#
# The mean over the regions of the FC part is exactly fc_weight × (1 - r) of the whole
# network (`region_fc_mismatch`), so a network's fitness, the mean over its regions,
# has the same FC term as in the other network fits.
#
# G and v are held fixed: they belong to no region. The long-range E-to-I strength
# ([coupling] to_inhibitory) belongs to none either, but can be fitted along with the regions
# ([fit] fit_to_inhibitory): one value for the whole network, with a CMA-ES of its own that ranks
# the candidates by the network's fitness. It is the last gene of a candidate, coded
# directly (0 to 1, as a share of the long-range input onto E).

"""
First step size of the long-range E-to-I strength. The FC and the bursts change slowly with
it (0.25 to 0.75 made little difference in tests), so it takes larger steps than the regions' genes.
"""
const TO_INHIBITORY_START_SIGMA = 0.05

"""
The search distributions of a fit region by region: one CMA-ES state per region, all with the
same genes, and one for the network's E-to-I strength (`nothing` when that is not fitted).
"""
struct RegionalCMAESState
    regions::Vector{CMAESState}
    to_inhibitory::Union{Nothing,CMAESState}
end

"""Whether a network fit gives each region its own parameters (`[fit] regional_parameters`)."""
is_regional(settings) = !isempty(get(settings, :regional_parameters, Symbol[]))

"""Whether a fit region by region also fits the network's long-range E-to-I strength (`[fit] fit_to_inhibitory`)."""
fits_to_inhibitory(settings) = is_regional(settings) && get(settings, :fit_to_inhibitory, false)

"""The genes of the regions in a candidate's gene vector: all, except the E-to-I strength at the end if that is fitted."""
region_genes(x::AbstractVector, settings) = fits_to_inhibitory(settings) ? x[1:end-1] : x

"""Position of region `i`'s genes in a candidate's gene vector, with `n_genes` genes per region."""
region_gene_range(i::Integer, n_genes::Integer) = (i - 1) * n_genes + 1:i * n_genes

"""
    regional_starting_genes(genes, settings, start_params, n_regions) -> Vector

Where the search starts in every region, one region after the other: the
starting phenotype, or, with [heterogeneity] set (e.g. `region_file`, the result of
an earlier fit), that region's parameters.
"""
function regional_starting_genes(genes::Vector{FitGene}, settings, start_params::MassModelParameters, n_regions::Integer)
    region_params = regional_parameters(start_params, n_regions, settings.heterogeneity)
    return [value_to_gene(gene, getfield(params, Symbol(gene.name))) for params in region_params for gene in genes]
end

"""
    decode_regional_candidate(x, genes, start_params, settings) -> NetworkCandidate

The network coded by `x`, which has the genes of each region one after the
other, then the E-to-I strength if that is fitted. Its `region_params` are the regions' parameters, its `base_params` the
mean region, and its `values` the mean and standard deviation over regions of each
fitted parameter.
"""
function decode_regional_candidate(x::AbstractVector{<:Real}, genes::Vector{FitGene},
                                   start_params::MassModelParameters, settings)
    region_x = region_genes(x, settings)
    to_inhibitory = fits_to_inhibitory(settings) ? Float64(x[end]) : nothing
    n_regions = length(region_x) ÷ length(genes)
    names = Symbol.(getproperty.(genes, :name))
    start_regions = regional_parameters(start_params, n_regions, settings.heterogeneity)
    fitted = [gene_to_value(genes[k], region_x[region_gene_range(i, length(genes))[k]]) for i in 1:n_regions, k in eachindex(genes)]
    region_params = [MassModelParameters(start_regions[i]; (names .=> fitted[i, :])...) for i in 1:n_regions]
    base_params = MassModelParameters(start_params; (names .=> vec(mean(fitted; dims = 1)))...)
    values = ["global_coupling" => settings.start_global_coupling,
              "conduction_velocity" => settings.start_conduction_velocity]
    to_inhibitory === nothing || push!(values, "to_inhibitory" => to_inhibitory)
    for (k, name) in enumerate(names)
        push!(values, "$(name)_mean" => mean(fitted[:, k]), "$(name)_sd" => std(fitted[:, k]))
    end
    return NetworkCandidate(base_params, settings.start_global_coupling, settings.start_conduction_velocity,
                            Float64[], values, region_params, to_inhibitory, nothing)
end

# ---------------------------------------------------------------------------
# The fitness of each region
# ---------------------------------------------------------------------------

"""
    region_target_options(settings, fitness_options) -> NamedTuple

The settings `region_targets` takes: those of the GA's fitness, but with the statistics
in `[fit] regional_stats`, if any are given, weighted by `[fit] regional_weights` (all 1 if empty).
"""
function region_target_options(settings, fitness_options::NamedTuple)
    stats = get(settings, :regional_stats, Symbol[])
    isempty(stats) && return fitness_options
    given = get(settings, :regional_weights, Float64[])
    weights = isempty(given) ? ntuple(_ -> 1.0, length(stats)) : Tuple(given)
    return merge(fitness_options, (; stats = Tuple(stats), weights))
end

"""
    region_targets(meg_data_dir, n_regions; stats, scale, weights, recording, ...) -> NamedTuple

What each region is fitted to: `values` (regions × statistics), the MEG
region's mean over recordings (or its value in `recording`), and per statistic
the `scale` it is divided by, the same as in the GA's fitness (e.g. the
standard deviation over all regions and recordings), and its `weights`. NaN where the MEG has no
value. Takes the settings of `fitness_options_from_config`; the ones about
distributions are not used. The columns of the MEG files must be the network's regions, in its order.
"""
function region_targets(meg_data_dir::AbstractString, n_regions::Integer; stats = (:duration, :power, :num_bursts),
                        scale::Symbol = :meg_std, weights = ntuple(_ -> 1.0, length(stats)),
                        recording::Integer = 0, other_options...)
    values = zeros(n_regions, length(stats))
    scales = zeros(length(stats))
    for (k, name) in enumerate(stats)
        path = joinpath(meg_data_dir, "real_data_$(stat_suffix(name)).txt")
        recordings = Float64.(readdlm(path))      # recordings × regions
        size(recordings, 2) == n_regions || throw(ArgumentError(
            "$path has $(size(recordings, 2)) regions, the network $n_regions: they cannot be fitted region by region"))
        scales[k] = stat_scale(read_meg_stat(path, recording), scale)
        used = recording == 0 ? recordings : recordings[recording:recording, :]
        values[:, k] = [mean_of_finite(column) for column in eachcol(used)]
    end
    return (; stats = Tuple(stats), values, scales, weights = collect(Float64, weights))
end

"""Mean of the values that are not NaN or infinite; NaN if there are none."""
function mean_of_finite(values)
    finite = filter(isfinite, values)
    return isempty(finite) ? NaN : mean(finite)
end

"""
    region_burst_values(stats, targets, n_regions) -> Matrix

Each region's burst statistics (regions × statistics of `targets`), the mean over the
network runs in `stats` (`burst_stats` of the stacked runs). A region without bursts gets 0.
"""
function region_burst_values(stats, targets, n_regions::Integer)
    region_means(name) = [mean_of_finite(run) for run in eachrow(reshape(getproperty(stats, name), n_regions, :))]
    values = reduce(hcat, [region_means(name) for name in targets.stats])
    return replace(values, NaN => 0.0)
end

"""
    region_fc_mismatch(fc, meg_fc) -> Vector

Each region's share of how far a connectivity matrix is from the MEG's. With
both matrices' upper triangles brought to mean 0 and standard deviation 1, it is
half the mean squared difference over the region's connections. Its mean
over the regions is `1 - connectivity_similarity(fc, meg_fc)`.
"""
function region_fc_mismatch(fc::AbstractMatrix, meg_fc::AbstractMatrix)
    function standardised(matrix)
        symmetric = (matrix .+ matrix') ./ 2
        connections = upper_triangle(symmetric)
        return (symmetric .- mean(connections)) ./ std(connections; corrected = false)
    end
    squared_differences = (standardised(fc) .- standardised(meg_fc)) .^ 2
    squared_differences[diagind(squared_differences)] .= 0
    return vec(sum(squared_differences; dims = 2)) ./ (2 * (size(fc, 1) - 1))
end

"""
    region_fitness(burst_values, targets, aec, meg_aec, shares, settings) -> Vector

The fitness of every region (lower is better; see the top of this file):
`burst_values` from `region_burst_values`, `aec` the network's beta AEC and
`shares` each region's `beta_shares` (mean over runs). `aec` and `meg_aec` are only used with
an FC weight above 0.
"""
function region_fitness(burst_values::AbstractMatrix, targets, aec, meg_aec, shares::AbstractVector, settings)
    distances = abs.(burst_values .- targets.values) .* (targets.weights ./ targets.scales)'
    fitness = vec(sum(replace(distances, NaN => 0.0); dims = 2))     # NaN: the MEG has no value there
    if settings.fc_weight > 0
        fitness .+= settings.fc_weight .* region_fc_mismatch(aec, meg_aec)
    end
    if settings.fc_pattern_weight > 0
        fitness .+= settings.fc_pattern_weight .*
                    region_fc_mismatch(without_region_strengths(aec), without_region_strengths(meg_aec))
    end
    if settings.fc_ssim_weight > 0
        fitness .+= fc_term(settings.fc_ssim_weight, structural_similarity(aec, meg_aec))
    end
    return fitness .+ beta_term.(shares, Ref(settings))
end

"""
    region_difference_term(x, n_genes, settings) -> Vector

What each region's difference from the mean region costs: `difference_weight` × the sum
over its genes of the squared difference in steps of 0.01 gene. `x` holds the genes of
one region after the other.
"""
function region_difference_term(x::AbstractVector{<:Real}, n_genes::Integer, settings)
    genes = reshape(x, n_genes, :)                  # genes × regions
    steps = (genes .- mean(genes; dims = 2)) ./ 0.01
    return settings.difference_weight .* vec(sum(abs2, steps; dims = 1))
end

"""
    match_of_regions(burst_values, targets) -> Vector{Pair}

For each burst statistic, the correlation over the regions between the
network's values and the MEG's: whether the right regions have the long
(strong, frequent) bursts, which the pooled distributions do not show.
"""
function match_of_regions(burst_values::AbstractMatrix, targets)
    return map(enumerate(targets.stats)) do (k, name)
        usable = isfinite.(targets.values[:, k])
        name => cor(burst_values[usable, k], targets.values[usable, k])
    end
end

"""
    save_region_table(path, labels, candidate, genes, burst_values, targets, fitness)

One row per region: its name, fitted parameters, burst statistics next to the
MEG's (`<stat>`, `<stat>_meg`) and fitness. [heterogeneity] `region_file` reads the parameters back.
"""
function save_region_table(path::AbstractString, labels, candidate, genes::Vector{FitGene},
                           burst_values::AbstractMatrix, targets, fitness::AbstractVector)
    names = [gene.name for gene in genes]
    header = ["region"; names; reduce(vcat, [["$stat", "$(stat)_meg"] for stat in targets.stats]); "fitness"]
    open(path, "w") do io
        println(io, join(header, ','))
        for (i, params) in enumerate(candidate.region_params)
            bursts = reduce(vcat, [[burst_values[i, k], targets.values[i, k]] for k in eachindex(targets.stats)])
            println(io, join([labels[i]; [getfield(params, Symbol(name)) for name in names]; bursts; fitness[i]], ','))
        end
    end
    return path
end

# ---------------------------------------------------------------------------
# One CMA-ES per region: the same steps as for a single one
# ---------------------------------------------------------------------------

"""The states of all searches, in the order of their genes in a candidate."""
all_searches(state::RegionalCMAESState) =
    state.to_inhibitory === nothing ? state.regions : [state.regions; state.to_inhibitory]

"""The genes at the centre of the search, all regions one after the other (then the E-to-I strength, if fitted)."""
distribution_mean(state::RegionalCMAESState) = reduce(vcat, [search.mean for search in all_searches(state)])

"""The step size: for a fit region by region, the median over the regions."""
step_size(state::RegionalCMAESState) = median(region.sigma for region in state.regions)

function sample_candidates(state::RegionalCMAESState, λ::Integer, rng::AbstractRNG)
    return reduce(vcat, [sample_candidates(search, λ, rng) for search in all_searches(state)])
end

"""
    update_fit_distribution!(state::RegionalCMAESState, sampled, region_fitnesses, params; evaluate_mean)

As for a single CMA-ES, but every region moves its own distribution by its own ranking of
the candidates (`region_fitnesses`: regions × candidates). The E-to-I strength, if fitted, goes
by the mean over the regions, the fitness of the whole network.
"""
function update_fit_distribution!(state::RegionalCMAESState, sampled::AbstractMatrix, region_fitnesses::AbstractMatrix,
                                  params::CMAESParameters; evaluate_mean::Bool)
    n_scored = [update_fit_distribution!(region, sampled[region_gene_range(i, params.n), :], region_fitnesses[i, :],
                                         params; evaluate_mean) for (i, region) in enumerate(state.regions)]
    if state.to_inhibitory !== nothing
        update_fit_distribution!(state.to_inhibitory, sampled[end:end, :], vec(mean(region_fitnesses; dims = 1)),
                                 cmaes_parameters(1, params.λ); evaluate_mean)
    end
    return minimum(n_scored)
end

function fmt_cmaes_state(state::RegionalCMAESState)
    sigmas = [region.sigma for region in state.regions]
    return "one search per region, sigma median $(fmt(median(sigmas))) " *
           "(from $(fmt(minimum(sigmas))) to $(fmt(maximum(sigmas))), genes 0-1)" *
           (state.to_inhibitory === nothing ? "" : "; to_inhibitory sigma $(fmt(state.to_inhibitory.sigma))")
end

function cmaes_state_to_dict(state::RegionalCMAESState; generation::Integer, settings_id::AbstractDict)
    regions = [cmaes_state_to_dict(region; generation, settings_id = Dict{String,Any}()) for region in state.regions]
    saved = Dict{String,Any}("generation" => generation, "settings_id" => settings_id, "regions" => regions)
    if state.to_inhibitory !== nothing
        saved["to_inhibitory"] = cmaes_state_to_dict(state.to_inhibitory; generation, settings_id = Dict{String,Any}())
    end
    return saved
end
