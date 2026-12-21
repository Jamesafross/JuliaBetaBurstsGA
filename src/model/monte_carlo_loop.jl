# Running many independent trials of the neural mass model for one phenotype.

"""
    monte_carlo_loop(phenotype, dt, time_range, time_span, mc_trials;
                     seed = nothing, first_trial = 1) -> Matrix

Simulate `mc_trials` independent trials of the neural mass model (threaded),
each starting from rest with random Ornstein-Uhlenbeck inputs. Returns
trials × time (the output signal, `mass_model_current`, at `time_range`).

With `seed`, trial `j` uses its own generator seeded from `(seed, j)`, so the
same seed gives every phenotype the same noise (common random numbers),
whatever the threading. `first_trial` numbers the rows from another trial:
row `r` is trial `first_trial + r - 1`, so trials can be run in batches and
still get the same draws as one call for all of them.
"""
function monte_carlo_loop(phenotype, dt, time_range, time_span, mc_trials;
                          seed = nothing, first_trial::Integer = 1)
    pop_current = zeros(mc_trials, length(time_range))
    params = phenotype.params
    Threads.@threads for row in 1:mc_trials
        trial = first_trial + row - 1
        rng = seed === nothing ? Random.default_rng() : Xoshiro(hash((seed, trial)))
        # Start from rest, with random values of the two noise inputs.
        initial_state = zeros(14)
        initial_state[13] = randn(rng)
        initial_state[14] = randn(rng)
        pop_current[row, :] .= run_mass_model(initial_state, dt, time_range, params, time_span; rng)
    end
    return pop_current
end
