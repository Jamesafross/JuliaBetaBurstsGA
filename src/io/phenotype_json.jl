# Saving a phenotype as JSON (GA_data/generations/Gen<g>/Phenotype<i>/phenotype<i>.json),
# which is what restart.jl and the scripts read back.

"""
    to_jsonable(x)

`x` as plain numbers, strings, arrays and dictionaries that JSON3 can
write. Structs become dictionaries of their fields.
"""
function to_jsonable(x)
    if x isa Number || x isa AbstractString || x isa Bool || x === nothing
        return x
    elseif x isa Union{AbstractArray,Tuple}
        return Any[to_jsonable(element) for element in x]
    elseif x isa Dict
        return Dict(string(key) => to_jsonable(value) for (key, value) in x)
    else
        return Dict(string(field) => to_jsonable(getfield(x, field))
                    for field in fieldnames(typeof(x)))
    end
end

"""
    phenotype_to_json(phenotype) -> Dict

All fields of the phenotype, plus `current_fitness` (its latest score, or
`nothing` if it has not been evaluated).
"""
function phenotype_to_json(phenotype::Phenotype)
    data = to_jsonable(phenotype)
    history = phenotype.fitness_history
    data["current_fitness"] = isempty(history) ? nothing : history[end]
    return data
end

"""Write `phenotype` to `path` as pretty-printed JSON."""
function save_phenotype_json(phenotype::Phenotype, path::AbstractString)
    open(io -> JSON3.pretty(io, phenotype_to_json(phenotype)), path, "w")
end
