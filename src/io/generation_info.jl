# Per-generation JSON summaries of the best phenotypes:
#   GA_data/generations/Gen<g>/gen_info.json  - this generation's top phenotypes
#   <project>/gen_info.json       - one entry appended per generation

"""
    top_phenotype_info(phenotype, index; with_params = false) -> Dict

JSON-friendly summary of one top phenotype: its index in the population
(1-based), its best and mean fitness, and optionally its parameters.
"""
function top_phenotype_info(phenotype::Phenotype, index::Int; with_params::Bool = false)
    info = Dict{String,Any}(
        "index"        => index,
        "fitness_min"  => minimum(phenotype.fitness_history),
        "fitness_mean" => mean(phenotype.fitness_history),
    )
    with_params && (info["params"] = phenotype.params)
    return info
end

"""Summary of the long-run top phenotype, or `nothing` if there is none yet."""
function top_mean_info(top_mean, idx_mean; with_params::Bool = false)
    (isnothing(top_mean) || isnothing(idx_mean)) && return nothing
    return top_phenotype_info(top_mean, idx_mean; with_params)
end

"""
    save_generation_info(gen, gen_dir, top_min, idx_min, top_mean, idx_mean)

Write `gen_dir/gen_info.json` with the generation's best phenotype by mean
fitness (`top_min`) and its best long-run phenotype (`top_mean`, may be
`nothing`), including their parameters.
"""
function save_generation_info(gen::Int,
                              gen_dir::AbstractString,
                              top_min::Phenotype,
                              idx_min::Int,
                              top_mean::Union{Nothing, Phenotype},
                              idx_mean::Union{Nothing, Int})
    mkpath(gen_dir)
    gen_info = Dict(
        "generation" => gen,
        "top_min"    => top_phenotype_info(top_min, idx_min; with_params = true),
        "top_mean"   => top_mean_info(top_mean, idx_mean; with_params = true),
    )
    out_path = joinpath(gen_dir, "gen_info.json")
    open(io -> JSON3.pretty(io, gen_info), out_path, "w")
    log_info("Saved generation info to $out_path")
end

"""
    save_gen_summary(gen, project_dir, top_min, idx_min, top_mean, idx_mean,
                     stagnation, mutation_strength, mutation_rate)

Append this generation's entry (top phenotypes, stagnation count and
mutation settings) to the JSON array in `project_dir/gen_info.json`. If the
file can't be read it is started again, with a warning in the log.
"""
function save_gen_summary(gen::Int,
                          project_dir::AbstractString,
                          top_min::Phenotype,
                          idx_min::Int,
                          top_mean::Union{Nothing, Phenotype},
                          idx_mean::Union{Nothing, Int},
                          stagnation::Int,
                          mutation_strength::Float64,
                          mutation_rate::Float64)
    entry = Dict(
        "generation"        => gen,
        "stagnation"        => stagnation,
        "mutation_rate"     => mutation_rate,
        "mutation_strength" => mutation_strength,
        "top_min"           => top_phenotype_info(top_min, idx_min),
        "top_mean"          => top_mean_info(top_mean, idx_mean),
    )
    out_path = joinpath(project_dir, "gen_info.json")

    entries = Any[]
    if isfile(out_path)
        try
            saved = open(JSON3.read, out_path)   # an array, or one old-style object
            if saved isa AbstractVector
                append!(entries, saved)
            elseif !isnothing(saved)
                push!(entries, saved)
            end
        catch e
            log_warn("Failed to parse existing gen_info.json, overwriting. Error: $e")
        end
    end
    push!(entries, entry)
    open(io -> JSON3.pretty(io, entries), out_path, "w")
    log_info("Appended generation $gen info to $out_path")
end
