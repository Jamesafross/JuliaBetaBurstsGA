# Creating phenotypes: one candidate set of neural mass model parameters,
# with its chromosome (the parameters scaled to [0, 1]) and the history of
# its fitness scores.

"""
    new_phenotype(chromosome; birth_gen, fitness_history = Float64[],
                  generations = 0, elite = false,
                  objective_history = Vector{Float64}[]) -> Phenotype

A phenotype whose parameters are decoded from `chromosome`.
"""
function new_phenotype(chromosome::AbstractVector{<:Real}; birth_gen::Integer,
                       fitness_history::AbstractVector = Float64[],
                       generations::Integer = 0, elite::Bool = false,
                       objective_history::AbstractVector = Vector{Float64}[])
    params = decode_params(chromosome)
    return Phenotype(params, params_to_vector(params), chromosome, fitness_history,
                     generations, birth_gen, elite, objective_history)
end

"""
    random_phenotype(; birth_gen = 0, options = fitness_options) -> Phenotype

A phenotype with every parameter drawn uniformly from its range in
`PARAM_BOUNDS`. With `[fitness] near_hopf_weight` above 0 it is the one with the lowest
near-Hopf penalty (`near_hopf_of`) of `NEAR_HOPF_DRAWS` such draws, since few are near
the bifurcation and checking one takes milliseconds, not a simulation.
"""
function random_phenotype(; birth_gen::Int = 0, options = fitness_options)
    get(options, :near_hopf_weight, 0.0) > 0 || return drawn_phenotype(birth_gen)
    return argmin(phenotype -> near_hopf_of(phenotype; options), [drawn_phenotype(birth_gen) for _ in 1:NEAR_HOPF_DRAWS])
end

"""How many random draws `random_phenotype` picks from when the fitness has a near-Hopf term."""
const NEAR_HOPF_DRAWS = 30

"""One phenotype drawn uniformly from `PARAM_BOUNDS`."""
function drawn_phenotype(birth_gen::Integer)
    params = random_mass_model_parameters()
    return Phenotype(params, params_to_vector(params), encode_params(params), Float64[],
                     0, birth_gen, false)
end

"""
    from_chromosome_phenotype(chromosome, birth_gen) -> Phenotype

A new (unevaluated) phenotype from a chromosome, e.g. a child made by
crossover and mutation.
"""
from_chromosome_phenotype(chromosome, birth_gen) = new_phenotype(chromosome; birth_gen)

"""
    from_file_phenotype(chromosome, fitness_history, generations, birth_gen, elite;
                        objective_history = Vector{Float64}[])

A phenotype rebuilt from a saved `phenotype<i>.json`, keeping its histories.
"""
function from_file_phenotype(chromosome, fitness_history, generations, birth_gen, elite::Bool;
                             objective_history = Vector{Float64}[])
    return new_phenotype(chromosome; birth_gen, fitness_history, generations, elite,
                         objective_history)
end

"""
    init_population(pop_size; init_gen = 0) -> Vector{Phenotype}

`pop_size` random phenotypes, all born in generation `init_gen`.
"""
function init_population(pop_size::Int; init_gen::Int = 0)
    return [random_phenotype(birth_gen = init_gen) for _ in 1:pop_size]
end

"""
    forget_penalty_scores!(population) -> number of phenotypes changed

Remove penalty scores (`PENALTY_FITNESS`: early-stopped or failed
evaluations) from the fitness and term histories of every phenotype that is
not an elite. Used when restarting: `restart.jl N` re-scores the whole saved
generation N-1, including phenotypes that were early-stopped there. In a
normal run those would never be scored again, so their penalty is not a real
score and must not be averaged into their mean fitness (a penalty of 1e9
averaged with one real score gives a mean of 5e8). Elites keep their
history unchanged.
"""
function forget_penalty_scores!(population::Vector{Phenotype})
    n_changed = 0
    for phenotype in population
        phenotype.elite && continue
        keep = phenotype.fitness_history .< PENALTY_FITNESS
        all(keep) && continue
        if length(phenotype.objective_history) == length(keep)
            phenotype.objective_history = phenotype.objective_history[keep]
        end
        phenotype.fitness_history = phenotype.fitness_history[keep]
        n_changed += 1
    end
    return n_changed
end
