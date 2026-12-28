# Different model parameters for different regions.
#
# By default every region of the network uses the same GA-fitted parameters.
# Optional ways to make them differ, which can be combined:
#
# 0. Each region's own values of some parameters, read from the
#    regional_parameters.csv of a network fit region by region (regional_fit.jl).
#    The two below are added to these.
#
# 1. Random spread: each chosen parameter gets an independent random offset
#    per region, p_i = p0 + spread * (high - low) * z_i with z_i ~ N(0, 1),
#    where (low, high) is the parameter's GA range (PARAM_BOUNDS). So
#    spread = 0.05 means a standard deviation of 5% of the GA range. Values
#    are kept inside the GA range.
#
# 2. A regional map: a value per region read from a file (for example a
#    T1w/T2w myelin map or a gene-expression gradient in the same region
#    order), rescaled to [0, 1]; each chosen parameter becomes
#    p_i = p0 * (1 + scaling * map_i).
#
# The spread and scaling values are the quantities one would later fit so
# that the spread of burst statistics across regions matches the MEG.

"""
Settings of regional heterogeneity (both parts are off when their lists
are empty).

- `spread_parameters`, `spread`: parameters given a random spread, and the
  standard deviation of each as a fraction of its GA range.
- `map_file`: a text file with one value per region (same region order as
  the connectome); `""` for none.
- `map_parameters`, `map_scaling`: parameters scaled by the map, and how
  strongly (`p = p0 * (1 + scaling * map)`).
- `region_file`: a `regional_parameters.csv` with each region's own parameters; `""` for none.
- `seed`: for the random spread (a fixed seed keeps the same regional
  pattern across simulations, e.g. throughout a sweep).
"""
Base.@kwdef struct HeterogeneitySettings
    spread_parameters::Vector{Symbol} = Symbol[]
    spread::Vector{Float64} = Float64[]
    map_file::String = ""
    map_parameters::Vector{Symbol} = Symbol[]
    map_scaling::Vector{Float64} = Float64[]
    seed::Int = 1
    region_file::String = ""
end

"""
    load_region_file(path, n_regions) -> Dict

The parameters in a `regional_parameters.csv` (`save_region_table`): name =>
one value per region. Its other columns are left out.
"""
function load_region_file(path::AbstractString, n_regions::Integer)
    table, header = readdlm(path, ',', Any; header = true)
    size(table, 1) == n_regions || error("$path has $(size(table, 1)) regions, the network $n_regions")
    of_S = [name for name in vec(header) if Symbol(name) in THIRD_POPULATION_PARAMS && !(Symbol(name) in param_order())]
    isempty(of_S) || error("$path has $(join(of_S, ", ")), but the starting phenotype has no third population")
    columns = [(Symbol(name), k) for (k, name) in enumerate(vec(header)) if Symbol(name) in param_order()]
    isempty(columns) && error("$path has no model parameters")
    return Dict(name => Float64.(table[:, k]) for (name, k) in columns)
end

"""
    load_regional_map(path, n_regions) -> Vector{Float64}

A regional map from a text file (one number per line, one line per region),
rescaled to run from 0 (lowest region) to 1 (highest).
"""
function load_regional_map(path::AbstractString, n_regions::Integer)
    values = vec(readdlm(path, Float64))
    length(values) == n_regions ||
        error("$path has $(length(values)) values but the network has $n_regions regions")
    low, high = extrema(values)
    high > low || error("$path: every region has the same value")
    return (values .- low) ./ (high - low)
end

"""
    regional_parameters(base, n_regions, heterogeneity) -> Vector{MassModelParameters}

One parameter set per region: `base` everywhere (or the region's own values in `region_file`), then the random spread and
the map scaling of `heterogeneity` applied.
"""
function regional_parameters(base::MassModelParameters, n_regions::Integer,
                             heterogeneity::HeterogeneitySettings = HeterogeneitySettings())
    h = heterogeneity
    length(h.spread) == length(h.spread_parameters) ||
        throw(ArgumentError("give one spread value per spread parameter"))
    length(h.map_scaling) == length(h.map_parameters) ||
        throw(ArgumentError("give one map scaling value per map parameter"))
    for name in [h.spread_parameters; h.map_parameters]
        name in param_order() || throw(ArgumentError("unknown model parameter $name"))
    end

    values = Dict(name => fill(getfield(base, name), n_regions) for name in param_order())
    isempty(h.region_file) || merge!(values, load_region_file(h.region_file, n_regions))

    rng = Xoshiro(h.seed)
    for (name, spread) in zip(h.spread_parameters, h.spread)
        low, high = PARAM_BOUNDS[name]
        values[name] .= clamp.(values[name] .+ spread * (high - low) .* randn(rng, n_regions), low, high)
    end

    if !isempty(h.map_parameters)
        isempty(h.map_file) && throw(ArgumentError("map parameters are set but there is no map file"))
        regional_map = load_regional_map(h.map_file, n_regions)
        for (name, scaling) in zip(h.map_parameters, h.map_scaling)
            values[name] .*= 1 .+ scaling .* regional_map
        end
    end

    return [MassModelParameters(base; (name => values[name][i] for name in param_order())...)
            for i in 1:n_regions]
end

"""Whether any heterogeneity is switched on."""
is_heterogeneous(h::HeterogeneitySettings) =
    !isempty(h.spread_parameters) || !isempty(h.map_parameters) || !isempty(h.region_file)
