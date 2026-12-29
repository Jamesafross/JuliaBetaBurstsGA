# Running many independent trials of the neural mass model for one phenotype.

"""
    monte_carlo_loop(phenotype, dt, time_range, time_span, mc_trials;
                     seed = nothing, first_trial = 1, e_beta = nothing,
                     e_beta_band = (13.0, 30.0), beta_share_target = 0.0) -> Matrix

Simulate `mc_trials` independent trials of the neural mass model (threaded),
each starting from rest with random Ornstein-Uhlenbeck inputs. Returns
trials × time (the output signal, `mass_model_current`, at `time_range`).

With `seed`, trial `j` uses its own generator seeded from `(seed, j)`, so the
same seed gives every phenotype the same noise (common random numbers),
whatever the threading. `first_trial` numbers the rows from another trial:
row `r` is trial `first_trial + r - 1`, so trials can be run in batches and
still get the same draws as one call for all of them.

A node with a gate per recording (`gates`) has that of the trial's recording (`params_of_trial`).

If `e_beta` is a vector (one entry per trial), entry `r` is set to trial
`r`'s `beta_rhythm_score` in `e_beta_band` (Hz): how beta-heavy the E firing
rate is compared with the output and, with a `beta_share_target`, whether the
output's main rhythm is beta. NaN for a trial that blew up.
"""
function monte_carlo_loop(phenotype, dt, time_range, time_span, mc_trials;
                          seed = nothing, first_trial::Integer = 1,
                          e_beta::Union{Nothing,AbstractVector} = nothing, e_beta_band = (13.0, 30.0),
                          beta_share_target::Real = 0.0)
    pop_current = zeros(mc_trials, length(time_range))
    sampling_rate = e_beta === nothing ? NaN : 1000 / (time_range[2] - time_range[1])   # time_range in ms
    Threads.@threads for row in 1:mc_trials
        trial = first_trial + row - 1
        params = params_of_trial(phenotype.params, trial)
        rng = seed === nothing ? Random.default_rng() : Xoshiro(hash((seed, trial)))
        # Start from rest, with random values of the two noise inputs.
        initial_state = noisy_rest_state(params, rng)
        rate_E = e_beta === nothing ? nothing : zeros(length(time_range))
        pop_current[row, :] .= run_mass_model(initial_state, dt, time_range, params, time_span; rng, rate_E)
        if e_beta !== nothing
            output = view(pop_current, row, :)
            e_beta[row] = all(isfinite, output) ?
                          beta_rhythm_score(rate_E, output, sampling_rate, e_beta_band; beta_share_target) : NaN
        end
    end
    return pop_current
end
