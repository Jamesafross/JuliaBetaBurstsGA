# Simulate a few random phenotypes and compare the threshold-based burst
# statistics (src/bursts/threshold_bursts.jl) with the HMM ones.
#
#   julia -t auto scripts/threshold_test_data.jl

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

"""
    generate_threshold_test_data(n_phenotypes; solver_parameters, num_trials, sampling_rate, q)

Simulate `n_phenotypes` random phenotypes into threshold_test_data/, save
their signals and threshold-based burst statistics (threshold at quantile
`q`), then run the HMM burst pipeline on the same signals so the two
methods can be compared.
"""
function generate_threshold_test_data(n_phenotypes::Int;
        solver_parameters::SolverParameters,
        num_trials::Int,
        sampling_rate::Real,
        q::Real = 0.80)

    output_dir = joinpath(project_root, "threshold_test_data")
    mkpath(output_dir)
    solver = solver_parameters
    population = init_population(n_phenotypes)

    for (i, phenotype) in enumerate(population)
        phenotype_dir = joinpath(output_dir, "Phenotype$(i)")
        mkpath(phenotype_dir)
        signals = monte_carlo_loop(phenotype, solver.dt, solver.time_range, solver.time_span, num_trials)
        save_pop_current_jld2(phenotype_dir, signals)
        try
            durations, rates, peaks, threshold = threshold_stats_from_phenotype_dir(phenotype_dir; fs_in = sampling_rate, q)
            save_threshold_stats(phenotype_dir, durations, rates, peaks, threshold)
        catch e
            open(joinpath(phenotype_dir, "threshold_stats_failed.txt"), "w") do io
                println(io, sprint(showerror, e, catch_backtrace()))
            end
        end
    end

    run_hmm_on_generation(output_dir, sampling_rate; hmm_options...)
    return output_dir
end

generate_threshold_test_data(5; solver_parameters = ga_settings.solver_parameters,
                             num_trials = 50, sampling_rate)
