
function run_monte_carlo(
    ph::Phenotype,
    dt,
    time_range,
    time_span,
    num_trials,
)
    log_info("Starting Monte Carlo")
    return monte_carlo_loop(ph, dt, time_range, time_span, num_trials)
end


function save_pop_current_jld2(ph_dir::AbstractString, pop_current)
    mkpath(ph_dir)
    path = joinpath(ph_dir, "pop_current.jld2")
    log_info("Saving pop_current.jld2 -> $path")
    @save path pop_current
    return path
end


function compute_fitness(ph_dir::AbstractString, meg_data_dir::AbstractString)::Float64
    log_info("Computing fitness in $ph_dir")
    return calculate_fitness(meg_data_dir, ph_dir; fitness_options...)
end


"""
    simulate_generation!(population, gen_dir, solver_parameters, sampling_rate) -> Vector{Bool}

For each phenotype: run the Monte Carlo simulations, then the HMM burst
pipeline (HMMMAR.jl) on them, writing `pop_current_burst_*.txt` to its
folder. Returns which phenotypes succeeded. The time series are kept only
when `SAVE_TIMESERIES` is set (config `[output] save_timeseries`).
"""
function simulate_generation!(
    population::Vector{Phenotype},
    gen_dir::AbstractString,
    solver_parameters::SolverParameters,
    sampling_rate,
)::Vector{Bool}

    mkpath(gen_dir)
    ok = fill(false, length(population))

    for (i, ph) in enumerate(population)
        ph_dir = joinpath(gen_dir, "Phenotype$(i)")
        mkpath(ph_dir)

        dt = solver_parameters.dt
        if ph.elite
            time_span  = solver_parameters.elite_time_span
            time_range = solver_parameters.elite_time_range
            num_trials = solver_parameters.elite_num_trials
        else
            time_span  = solver_parameters.time_span
            time_range = solver_parameters.time_range
            num_trials = solver_parameters.num_trials
        end

        pop_current = nothing
        try
            log_info("Phenotype$(i): Monte Carlo (elite=$(ph.elite))")
            pop_current = run_monte_carlo(ph, dt, time_range, time_span, num_trials)
        catch e
            log_info("Phenotype$(i): Monte Carlo FAILED: $(e)")
            log_info("MC stacktrace: $(catch_backtrace())")
            continue
        end

        if SAVE_TIMESERIES
            try
                save_pop_current_jld2(ph_dir, pop_current)
            catch e
                log_info("Phenotype$(i): saving time series FAILED: $(e)")
            end
        end

        try
            log_info("Phenotype$(i): HMM burst statistics")
            run_hmm_on_phenotype(ph_dir, pop_current, sampling_rate; hmm_options...)
            ok[i] = true
        catch e
            log_info("Phenotype$(i): HMM FAILED: $(sprint(showerror, e))")
            log_info("HMM stacktrace: $(catch_backtrace())")
        end
    end

    return ok
end


function score_generation!(
    population::Vector{Phenotype},
    meg_data_dir::AbstractString,
    gen_dir::AbstractString,
    ok::Vector{Bool},
)::Vector{Float64}

    fitnesses = fill(PENALTY_FITNESS, length(ok))

   for i in eachindex(ok)
    phenotype     = population[i]
    phenotype_dir = joinpath(gen_dir, "Phenotype$(i)")
    json_path     = joinpath(phenotype_dir, "phenotype$(i).json")

    # if this phenotype was skipped earlier => penalty, record, save, continue
    if !ok[i]
        fitnesses[i] = PENALTY_FITNESS
        push!(phenotype.fitness_history, fitnesses[i])

        try
            save_phenotype_json(phenotype, json_path)
        catch e
            log_info("Phenotype$(i): JSON save FAILED: $(e)")
            log_info("JSON stacktrace: $(catch_backtrace())")
        end

        continue
    end

    # otherwise compute fitness (or penalty on failure)
    try
        fitnesses[i] = compute_fitness(phenotype_dir, meg_data_dir)
    catch e
        log_info("Phenotype$(i): Fitness FAILED: $(e)")
        log_info("Fitness stacktrace: $(catch_backtrace())")
        fitnesses[i] = PENALTY_FITNESS
    end

    # record result and save phenotype JSON
    push!(phenotype.fitness_history, fitnesses[i])

    try
        save_phenotype_json(phenotype, json_path)
    catch e
        log_info("Phenotype$(i): JSON save FAILED: $(e)")
        log_info("JSON stacktrace: $(catch_backtrace())")
    end
end

    return fitnesses
end

function evaluate_generation!(
    population::Vector{Phenotype},
    gen_dir::AbstractString,solver_parameters::SolverParameters,
    meg_data_dir::AbstractString,
    sampling_rate,
)::Vector{Float64}

    # 1) Monte Carlo + HMM burst statistics, per phenotype
    ok = simulate_generation!(population, gen_dir, solver_parameters, sampling_rate)

    any(ok) || log_info("No phenotype produced burst statistics; penalising all.")

    # 3) Fitness: compute only for ok phenotypes, skipped ones keep penalty
    return score_generation!(population, meg_data_dir, gen_dir, ok)
end
