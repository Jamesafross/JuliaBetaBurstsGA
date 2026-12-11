"""
    monte_carlo_loop(phenotype, dt, time_range, time_span, mc_trials) -> Matrix

Simulate `mc_trials` independent trials of the neural mass model (threaded),
each starting from rest with random Ornstein-Uhlenbeck inputs. Returns
trials × time (the summed synaptic current at `time_range`).

With `seed`, trial `j` uses its own generator seeded from `(seed, j)`, so the
same seed gives every phenotype the same noise (common random numbers),
whatever the threading.
"""
function monte_carlo_loop(phenotype, dt, time_range, time_span, mc_trials; seed = nothing)
    pop_current = zeros(mc_trials, length(time_range))
    p = phenotype.params
    Threads.@threads for j in 1:mc_trials
        rng = seed === nothing ? Random.default_rng() : Xoshiro(hash((seed, j)))
        u0 = zeros(14)
        u0[13] = randn(rng)
        u0[14] = randn(rng)
        pop_current[j, :] .= run_mass_model(u0, dt, time_range, p, time_span; rng)
    end
    return pop_current
end
