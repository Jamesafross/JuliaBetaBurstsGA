# Reading a saved generation back in, to restart the GA from it.

"""
    make_population_from_data(gen_dir, pop_size) -> Vector{Phenotype}

Rebuild a population from the `Phenotype<i>/phenotype<i>.json` files of an
evaluated generation folder. The separate fitness terms of each evaluation
(`objective_history`) are read too when the file has them (files saved
before they were recorded start with none).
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
        objective_history = haskey(saved, :objective_history) ?
                            [Float64.(terms) for terms in saved.objective_history] :
                            Vector{Float64}[]
        push!(population, from_file_phenotype(chromosome, Float64.(saved.fitness_history),
                                              Int(saved.generations),
                                              Int(saved.birth_generation),
                                              Bool(saved.elite); objective_history))
    end
    return population
end
