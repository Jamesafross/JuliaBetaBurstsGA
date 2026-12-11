"""
    monte_carlo_loop(phenotype, dt, time_range, time_span, mc_trials) -> Matrix

Simulate `mc_trials` independent trials of the neural mass model (threaded),
each starting from rest with random Ornstein-Uhlenbeck inputs. Returns
trials × time (the summed synaptic current at `time_range`).
"""
function monte_carlo_loop(phenotype, dt, time_range, time_span, mc_trials)
    pop_current = zeros(mc_trials, length(time_range))
    p = phenotype.params
    Threads.@threads for j in 1:mc_trials
        u0 = zeros(14)
        u0[13] = randn()
        u0[14] = randn()
        pop_current[j, :] .= run_mass_model(u0, dt, time_range, p, time_span)
    end
    return pop_current
end
