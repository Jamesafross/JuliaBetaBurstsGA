# Reading a saved generation back in, to restart the GA from it.

"""
    make_population_from_data(gen_dir, pop_size) -> Vector{Phenotype}

Rebuild a population from the `Phenotype<i>/phenotype<i>.json` files of an
evaluated generation folder.
"""
function make_population_from_data(gen_dir::AbstractString, pop_size::Integer)
    population = Phenotype[]
    for i in 1:pop_size
        saved = open(JSON3.read, joinpath(gen_dir, "Phenotype$(i)", "phenotype$(i).json"))
        # Rebuild the genes from the saved parameter values, so a generation
        # saved with another coding (e.g. before log scaling) keeps its
        # parameters; old files without param_vec fall back to the genes.
        chromosome = haskey(saved, :param_vec) ?
                     encode_params(vector_to_params(Float64.(saved.param_vec))) :
                     Float64.(saved.chromosome)
        push!(population, from_file_phenotype(chromosome, Float64.(saved.fitness_history),
                                              Int(saved.generations),
                                              Int(saved.birth_generation),
                                              Bool(saved.elite)))
    end
    return population
end
