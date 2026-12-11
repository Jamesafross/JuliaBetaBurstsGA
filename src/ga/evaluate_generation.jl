function save_pop_current_jld2(ph_dir::AbstractString, pop_current)
    mkpath(ph_dir)
    path = joinpath(ph_dir, "pop_current.jld2")
    @save path pop_current
    return path
end

"""
    evaluate_phenotype(ph, ph_dir, solver_parameters, meg_data_dir, sampling_rate; seed)
        -> (fitness, terms, error)

Simulate one phenotype's trials, run the HMM burst pipeline on them (writing
`pop_current_burst_*.txt` to `ph_dir`) and score them against the MEG
statistics. On any failure returns `PENALTY_FITNESS`, `nothing` and a short
description of what failed.
"""
function evaluate_phenotype(ph::Phenotype, ph_dir::AbstractString, sp::SolverParameters,
                            meg_data_dir::AbstractString, sampling_rate; seed = nothing)
    mkpath(ph_dir)
    stage = "simulation"
    try
        pop_current = monte_carlo_loop(ph, sp.dt, sp.time_range, sp.time_span, sp.num_trials; seed)
        if !all(isfinite, pop_current)
            nbad = count(r -> !all(isfinite, r), eachrow(pop_current))
            return PENALTY_FITNESS, nothing, "simulation blew up ($nbad/$(size(pop_current, 1)) trials)"
        end
        SAVE_TIMESERIES && save_pop_current_jld2(ph_dir, pop_current)
        stage = "HMM"
        run_hmm_on_phenotype(ph_dir, pop_current, sampling_rate; hmm_options...)
        stage = "fitness"
        terms = fitness_terms(meg_data_dir, ph_dir; fitness_options...)
        return sum(terms), terms, nothing
    catch e
        log_info("$(ph_dir): $stage FAILED: $(sprint(showerror, e))")
        log_info("stacktrace: $(sprint(Base.show_backtrace, catch_backtrace()))")
        msg = stage == "fitness" && e isa ArgumentError && occursin("no finite values", e.msg) ?
              "no bursts found in any trial" : "$stage failed: $(first(sprint(showerror, e), 120))"
        return PENALTY_FITNESS, nothing, msg
    end
end

"""
    evaluate_generation!(population, gen_dir, solver_parameters, meg_data_dir,
                         sampling_rate; seed, gen) -> Vector{Float64}

Evaluate every phenotype in turn (simulation, HMM burst statistics,
fitness), append the fitness to its history, save `phenotype<i>.json`, and
print an aligned row for each to `io` (`progress_row`; the log gets the
longer `progress_line`). Failed phenotypes get
`PENALTY_FITNESS`.
"""
function evaluate_generation!(
    population::Vector{Phenotype},
    gen_dir::AbstractString,
    solver_parameters::SolverParameters,
    meg_data_dir::AbstractString,
    sampling_rate;
    seed = nothing,
    gen::Integer = 0,
    ngens = nothing,
    io::IO = stdout,
)::Vector{Float64}
    mkpath(gen_dir)
    n = length(population)
    stats = fitness_options_stats()
    println(io, progress_header(gen, n, solver_parameters, stats; ngens)); flush(io)
    fitnesses = fill(PENALTY_FITNESS, n)
    t0 = time()
    for (i, ph) in enumerate(population)
        ph_dir = joinpath(gen_dir, "Phenotype$(i)")
        t1 = time()
        f, terms, err = evaluate_phenotype(ph, ph_dir, solver_parameters, meg_data_dir,
                                           sampling_rate; seed)
        fitnesses[i] = f
        push!(ph.fitness_history, f)
        try
            save_phenotype_json(ph, joinpath(ph_dir, "phenotype$(i).json"))
        catch e
            log_info("Phenotype$(i): JSON save FAILED: $(e)")
        end
        best = minimum(fitnesses[1:i])
        dt, el = time() - t1, time() - t0
        println(io, progress_row(i, n, ph, f, terms, err, best, dt, el, stats)); flush(io)
        log_info(progress_line(gen, i, n, ph, f, terms, err, best, dt, el))
    end
    return fitnesses
end
