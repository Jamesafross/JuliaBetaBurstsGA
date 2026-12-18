# Score saved phenotypes again on fresh noise, all on the same trials, so the
# final picks of different runs (GA, CMA-ES) can be compared fairly. A
# phenotype's fitness during a run is from that generation's noise only, and
# the best of many noisy scores is usually a lucky one; rescoring removes
# that bias.
#
#   julia -t auto scripts/rescore_phenotypes.jl FILE.json [FILE.json ...] [--section.key=value ...]
#
# e.g. the GA's best phenotype and CMA-ES's mean after 40 generations, on 80 trials:
#   scripts/rescore_phenotypes.jl GA_data/generations/Gen40/Phenotype3/phenotype3.json \
#       CMAES_data/Gen40/Phenotype1/phenotype1.json --ga.num_trials=80
#
# Trials: [ga] num_trials × [solver] trial_duration_ms. No early stopping.
# Each phenotype's burst statistics go to Rescore_data/<k>/.

const LOG_NAME = "rescore_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

paths = script_args()
isempty(paths) && error("usage: julia -t auto scripts/rescore_phenotypes.jl FILE.json [FILE.json ...]")

solver_parameters = ga_settings.solver_parameters
rescore_seed = hash(("rescore", cfg["ga"]["seed"]))   # different from every generation's noise
out_dir = joinpath(project_root, "Rescore_data")
stats = fitness_options_term_names()
println("Rescoring $(length(paths)) phenotypes on the same $(solver_parameters.num_trials) trials × ",
        "$(fmt(trial_seconds(solver_parameters))) s of fresh noise")
println(rpad("#", 4), lpad("fitness", 10), join(lpad.(short_stat.(stats), ROW_STATS_W)), "   phenotype")
for (k, path) in enumerate(paths)
    phenotype = from_chromosome_phenotype(chromosome_from_json(path, project_root), 0)
    outcome = evaluate_phenotype(phenotype, joinpath(out_dir, string(k)), solver_parameters,
                                 meg_data_dir, sampling_rate; seed = rescore_seed)
    terms = outcome.terms === nothing ? fill("-", length(stats)) : [fmt(outcome.terms[name]) for name in stats]
    fitness_text = outcome.err === nothing ? fmt(outcome.fitness) : "failed"
    println(rpad(k, 4), lpad(fitness_text, 10), join(lpad.(terms, ROW_STATS_W)), "   ", path,
            outcome.err === nothing ? "" : "  ($(outcome.err))")
    flush(stdout)
end
