function evaluate_phenotype!(
    ph::Phenotype,
    ph_dir::AbstractString,
    dt,
    time_range,
    time_span,
    num_trials,
    meg_data_dir::AbstractString,
    sampling_rate,
)::Float64
    mkpath(ph_dir)

    # --- 1) Monte Carlo simulation ---
    pop_current = nothing
    try
        log_info("Starting Monte Carlo loop for phenotype in $ph_dir")
        pop_current = monte_carlo_loop(ph, dt, time_range, time_span, num_trials)
    catch e
        log_info("Monte Carlo loop FAILED for $ph_dir: $(e)")
        log_info("MC stacktrace: $(catch_backtrace())")
        return PENALTY_FITNESS
    end

    SAVE_TIMESERIES && save_pop_current_jld2(ph_dir, pop_current)

    # --- 2) HMM burst statistics (HMMMAR.jl) ---
    try
        log_info("Running HMM for phenotype in $ph_dir")
        run_hmm_on_phenotype(ph_dir, pop_current, sampling_rate; hmm_options...)
    catch e
        log_info("HMM FAILED for $ph_dir: $(sprint(showerror, e))")
        log_info("HMM stacktrace: $(catch_backtrace())")
        return PENALTY_FITNESS
    end

    # --- 3) Compute fitness ---
    try
        log_info("Computing fitness for phenotype in $ph_dir")
        fitness = calculate_fitness(meg_data_dir, ph_dir)
        return fitness
    catch e
        log_info("calculate_fitness FAILED for $ph_dir: $(e)")
        log_info("Fitness stacktrace: $(catch_backtrace())")
        return PENALTY_FITNESS
    end
end

