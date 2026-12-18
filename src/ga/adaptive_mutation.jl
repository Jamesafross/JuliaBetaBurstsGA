# Adaptive mutation: the mutation rate and strength stay low while the GA is
# improving and ramp up when the best fitness has stagnated for a while.
# All the numbers come from [mutation] in config/ga/ga.toml (see
# mutation_settings_from_config); DEFAULT_MUTATION_SETTINGS (src/types.jl) are
# the values the GA used before they were configurable.

"""
    mutation_for_stagnation(stagnation, mutation_settings) -> (mutation_rate, mutation_strength)

`mutation_from_stagnation` with its limits taken from `mutation_settings`
(a NamedTuple like `DEFAULT_MUTATION_SETTINGS`).
"""
function mutation_for_stagnation(stagnation::Int, mutation_settings)
    m = mutation_settings
    return mutation_from_stagnation(stagnation;
                                    rate0 = m.rate, strength0 = m.strength,
                                    rate_max = m.rate_max, strength_max = m.strength_max,
                                    s_soft = m.stagnation_soft, s_hard = m.stagnation_hard)
end

"""
    update_progress!(progress, best_phenotype; tol = 0.0) -> (improved, best_fitness)

Compare this generation's best mean fitness with the best so far. On an
improvement (by more than `tol`) record it and reset the stagnation count;
otherwise add one to the count. A `tol` about the size of the fitness noise
stops lucky re-scores of the same basin from resetting the count, so the
mutation can grow when the GA is really stuck.
"""
function update_progress!(progress::ProgressState, best_phenotype::Phenotype; tol::Real = 0.0)
    best_fitness = mean_fitness(best_phenotype)
    improved = best_fitness < progress.best_so_far - tol
    if improved
        progress.best_so_far = best_fitness
        progress.stagnation = 0
    else
        progress.stagnation += 1
    end
    return improved, best_fitness
end

"""
    mutation_from_stagnation(stagnation; kwargs...) -> (mutation_rate, mutation_strength)

Mutation settings for the next generation, given how many generations the
best fitness has not improved for.

- No stagnation, or up to `s_soft` generations of it: the base values
  `rate0` and `strength0`.
- From `s_soft` to `s_hard` generations: both rise geometrically towards
  `rate_max` and `strength_max`, which they reach at `s_hard`.
"""
function mutation_from_stagnation(stagnation::Int;
                                  rate0::Float64 = 0.05, strength0::Float64 = 0.05,
                                  rate_max::Float64 = 0.2, strength_max::Float64 = 0.08,
                                  s_soft::Int = 8, s_hard::Int = 50)
    stagnation == 0 && return rate0, strength0
    # 0 before s_soft, rising to 1 at s_hard
    ramp = clamp((stagnation - s_soft) / (s_hard - s_soft), 0.0, 1.0)
    rate = rate0 * (rate_max / rate0)^ramp
    strength = strength0 * (strength_max / strength0)^ramp
    return rate, strength
end
