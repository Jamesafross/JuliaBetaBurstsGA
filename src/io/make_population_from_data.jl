"""
    make_population_from_data(gen_dir, pop_size) -> Vector{Phenotype}

Rebuild a population from the `Phenotype<i>/phenotype<i>.json` files of an
evaluated generation folder.
"""
function make_population_from_data(gen_dir::AbstractString, pop_size::Integer)
   
    population = Vector{Phenotype}()

    for i in 1:pop_size
        json_path = joinpath(gen_dir, "Phenotype$(i)", "phenotype$(i).json")

        phen_json = open(json_path, "r") do io
            JSON3.read(io)
        end

    
        # Rebuild the genes from the saved parameter values, so a generation
        # saved with another coding (e.g. before log scaling) keeps its
        # parameters; old files without param_vec fall back to the genes.
        chromosome = haskey(phen_json, :param_vec) ?
                     encode_params(vector_to_params(Float64.(phen_json.param_vec))) :
                     Float64.(phen_json.chromosome)
        fitness_history  = Float64.(phen_json.fitness_history)
        generations      = Int(phen_json.generations)
        birth_generation = Int(phen_json.birth_generation)
        elite = Bool(phen_json.elite)

        ph = from_file_phenotype(chromosome, fitness_history, generations, birth_generation, elite)


        push!(population, ph)
    end

    return population
end
