# How many trials, and how long, does a phenotype need for a reliable score?
#
#   julia -t auto scripts/trial_noise.jl [RUN_DIR] [N_PHENOTYPES] [REPEATS] [LENGTHS] [COUNTS] [--section.key=value ...]
#
# e.g. the 6 best phenotypes of recording 1's run, each scored 6 times:
#   julia -t auto scripts/trial_noise.jl GA_data_rec1 6 6 --fitness.recording=1
# or only 240 s trials, counts 20 to 100:
#   julia -t auto scripts/trial_noise.jl GA_data_rec1 6 6 240 20,40,60,80,100 --fitness.recording=1
#
# Takes the N_PHENOTYPES (default 6) best phenotypes of the run's latest
# finished generation (lowest mean fitness over their scores) and scores each
# of them REPEATS times (default 6) on fresh noise, for every trial length in
# LENGTHS (seconds, default 120,240). Each repeat simulates the largest of
# COUNTS (default 10,20,30,40,60,80) trials once; the score
# on n trials uses the first n of them, so every trial count costs nothing
# extra. All phenotypes share the noise of a repeat, as in a GA generation.
#
# For each trial length and count it prints
#   mean fitness   average score (a few trials give a higher, biased score)
#   noise CV       median over phenotypes of std / mean of its REPEATS scores
#   rank agreement mean Spearman correlation of the phenotypes' scores between
#                  two repeats: 1 = the order of these close contenders is the
#                  same every time, 0 = selection between them is a coin toss
#   cost           seconds of simulation + HMM per score on this machine
# and saves it as <RUN_DIR>/trial_noise.csv.
#
# Trial length: the burst rate is counted per trial and compared with the MEG
# rate per region (recordings 240-290 s), so a trial length far from the MEG
# length changes the shape of the rate distribution, not just its noise. Look
# at the mean fitness column before picking a shorter or longer trial.
#
# Cost: N_PHENOTYPES × REPEATS × the largest count trials per trial length
# (defaults: 6 × 6 × 80 = 2880), about one GA generation per length.

const LOG_NAME = "trial_noise_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

"""
    best_phenotypes(gen_dir, n) -> Vector{Phenotype}

The `n` phenotypes of a saved generation with the lowest mean fitness over
their scores (failed and early-stopped scores left out).
"""
function best_phenotypes(gen_dir::AbstractString, n::Integer)
    n_saved = count(name -> startswith(name, "Phenotype"), readdir(gen_dir))
    population = make_population_from_data(gen_dir, n_saved)
    mean_score(phenotype) = (scores = filter(<(PENALTY_FITNESS), phenotype.fitness_history);
                             isempty(scores) ? Inf : mean(scores))
    return population[sortperm(mean_score.(population))[1:min(n, n_saved)]]
end

"""
    score_table(phenotypes, solver, meg, repeats, trial_counts) -> (scores, seconds)

`scores[c, p, r]`: fitness of phenotype `p` in repeat `r` on its first
`trial_counts[c]` trials. `seconds`: simulation + HMM time per trial.
"""
function score_table(phenotypes, solver::SolverParameters, meg, repeats::Integer, trial_counts)
    max_trials = maximum(trial_counts)
    trials = 1:max_trials
    scores = fill(NaN, length(trial_counts), length(phenotypes), repeats)
    start = time()
    for r in 1:repeats, (p, phenotype) in enumerate(phenotypes)
        seed = hash(("trial_noise", r))      # all phenotypes of repeat r share its noise
        signals, e_beta = simulate_trials(phenotype, solver, trials; seed)
        all(isfinite, signals) || continue
        stats = burst_stats_of_trials(signals, sampling_rate, trials; e_beta, near_hopf = near_hopf_of(phenotype),
                                      rates = rates_penalty_of(phenotype))
        for (c, n) in enumerate(trial_counts)
            scores[c, p, r] = fitness_of_trials(meg, stats, collect(1:n))
        end
        print("."); flush(stdout)
    end
    println()
    return scores, (time() - start) / (repeats * length(phenotypes) * max_trials)
end

"""
    rank_agreement(scores) -> Float64

Mean Spearman correlation, over every pair of repeats, of the phenotypes'
scores (`scores[p, r]`). Phenotypes without a finite score are left out.
"""
function rank_agreement(scores::AbstractMatrix)
    usable = [all(isfinite, scores[p, :]) for p in axes(scores, 1)]
    count(usable) >= 3 || return NaN
    repeats = size(scores, 2)
    pairs = [(a, b) for a in 1:repeats for b in (a + 1):repeats]
    return mean(corspearman(scores[usable, a], scores[usable, b]) for (a, b) in pairs)
end

"""Median over phenotypes of the coefficient of variation of their scores (`scores[p, r]`)."""
noise_cv(scores::AbstractMatrix) =
    median(std(row) / mean(row) for row in eachrow(scores) if all(isfinite, row))

args = script_args()
run_dir = joinpath(project_root, get(args, 1, relpath(ga_data_dir, project_root)))
n_phenotypes = parse(Int, get(args, 2, "6"))
repeats = parse(Int, get(args, 3, "6"))
"""Read a comma-separated list of whole numbers such as "120,240"."""
int_list(text) = parse.(Int, split(text, ","))
trial_lengths = int_list(get(args, 4, "120,240"))       # seconds
trial_counts = sort(int_list(get(args, 5, "10,20,30,40,60,80")))

latest = latest_generation(run_dir)
latest === nothing && error("no finished generation in $run_dir")
gen_dir = generation_dir(run_dir, latest)
phenotypes = best_phenotypes(gen_dir, n_phenotypes)
meg = meg_reference(meg_data_dir; fitness_options...)
println("Scoring the $(length(phenotypes)) best phenotypes of $gen_dir $repeats times each, ",
        "up to $(maximum(trial_counts)) trials of $(join(trial_lengths, " or ")) s")

rows = []
for seconds in trial_lengths
    solver_cfg = load_config(; args = vcat(ARGS, ["--solver.trial_duration_ms=$(1000 * seconds)",
                                                  "--ga.num_trials=$(maximum(trial_counts))",
                                                  "--early_stop.enabled=false"]))
    solver = solver_parameters_from_config(solver_cfg)
    println("\n$seconds s trials")
    scores, seconds_per_trial = score_table(phenotypes, solver, meg, repeats, trial_counts)
    for (c, n) in enumerate(trial_counts)
        table = scores[c, :, :]
        push!(rows, (trial_seconds = seconds, n_trials = n, total_seconds = n * seconds,
                     mean_fitness = mean(filter(isfinite, table)), noise_cv = noise_cv(table),
                     rank_agreement = rank_agreement(table), cost_seconds = n * seconds_per_trial))
    end
end

println("\n", rpad("trial s", 9), rpad("trials", 8), rpad("total s", 9), rpad("mean fit", 10),
        rpad("noise CV", 10), rpad("rank agr", 10), "cost s")
for row in rows
    println(rpad(row.trial_seconds, 9), rpad(row.n_trials, 8), rpad(row.total_seconds, 9),
            rpad(fmt(row.mean_fitness), 10), rpad(fmt(100 * row.noise_cv) * "%", 10),
            rpad(fmt(row.rank_agreement), 10), fmt(row.cost_seconds))
end
csv_path = joinpath(run_dir, "trial_noise.csv")
open(csv_path, "w") do io
    println(io, join(keys(first(rows)), ","))
    foreach(row -> println(io, join(values(row), ",")), rows)
end
println("\nSaved $csv_path")
