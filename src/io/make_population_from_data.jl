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

"""
    population_to_carry_on(run_dir, gen, pop_size) -> Vector{Phenotype}

The saved generation `gen` of a run, ready to be scored again as the next
generation (restart.jl and pipeline.jl):

- extra copies of a phenotype, possible in generations saved before
  duplicates were prevented, are swapped for random phenotypes;
- early-stopped and failed phenotypes lose their penalty score, which would
  otherwise stay in their mean fitness (see `forget_penalty_scores!`).
"""
function population_to_carry_on(run_dir::AbstractString, gen::Integer, pop_size::Integer)
    population = make_population_from_data(generation_dir(run_dir, gen), pop_size)
    n_replaced = replace_duplicates_with_random!(population, gen)
    n_replaced > 0 && log_info("Replaced $n_replaced duplicate phenotypes with random ones")
    n_cleared = forget_penalty_scores!(population)
    n_cleared > 0 && log_info("Cleared the penalty score of $n_cleared early-stopped or failed phenotypes")
    return population
end
