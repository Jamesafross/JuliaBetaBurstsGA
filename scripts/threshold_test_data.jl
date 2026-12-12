# Simulate a few random phenotypes and compare the threshold-based burst
# statistics (src/bursts/threshold_bursts.jl) with the HMM ones.
#
#   julia --project=. -t auto scripts/threshold_test_data.jl

include(joinpath(@__DIR__, "..", "init.jl"))

function generate_threshold_test_data(n_phenotypes::Int;
        solver_parameters::SolverParameters,
        num_trials::Int,
        sampling_rate::Real,
        q::Real = 0.80)

    thr_data_dir = joinpath(project_root, "threshold_test_data")
    mkpath(thr_data_dir)
    sp = solver_parameters
    population = init_population(n_phenotypes)

    for (i, ph) in enumerate(population)
        ph_dir = joinpath(thr_data_dir, "Phenotype$(i)")
        mkpath(ph_dir)
        pop_current = monte_carlo_loop(ph, sp.dt, sp.time_range, sp.time_span, num_trials)
        save_pop_current_jld2(ph_dir, pop_current)
        try
            dur, rate, peak, thr = threshold_stats_from_phenotype_dir(ph_dir; fs_in = sampling_rate, q)
            save_threshold_stats(ph_dir, dur, rate, peak, thr)
        catch e
            open(joinpath(ph_dir, "threshold_stats_failed.txt"), "w") do io
                println(io, sprint(showerror, e, catch_backtrace()))
            end
        end
    end

    run_hmm_on_generation(thr_data_dir, sampling_rate; hmm_options...)
    return thr_data_dir
end

generate_threshold_test_data(5; solver_parameters = ga_settings.solver_parameters,
                             num_trials = 50, sampling_rate)
