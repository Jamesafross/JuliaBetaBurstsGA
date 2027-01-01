# Tests of the sweep, CMA-ES and the search that combines them. Run by runtests.jl.

@testset "sweep design" begin
    X = sweep_design(50, 25; seed = 3)
    @test size(X) == (50, 25) && all(0 .<= X .< 1)
    # Latin hypercube: one point per bin in every column
    @test all(j -> sort(floor.(Int, X[:, j] .* 50)) == 0:49, 1:25)
    @test X == sweep_design(50, 25; seed = 3) != sweep_design(50, 25; seed = 4)
    @test all(0 .<= sweep_design(20, 3; design = "random") .< 1)
    @test_throws ArgumentError sweep_design(5, 3; design = "sobol")
    # a box around a centre, kept inside the bounds; fixed parameters stay at the centre
    c = [0.5, 0.95, 0.3]
    Y = sweep_design(40, 3; center = c, width = 0.2, vary = [true, true, false])
    @test all(0.4 .<= Y[:, 1] .<= 0.6) && all(0.8 .<= Y[:, 2] .<= 1.0) && all(Y[:, 3] .== 0.3)

    cfg = load_config(GA_CONFIG_DIR; use_local = false, args = ["--sweep.num_trials=3",
          "--sweep.trial_duration_ms=10000", "--sweep.n_samples=4", "--sweep.out_dir=/tmp/x"])
    s = sweep_settings_from_config(cfg; project_root = "/p")
    @test s.solver_parameters.num_trials == 3 && s.n_samples == 4 && s.out_dir == "/tmp/x"
    @test length(s.solver_parameters.time_range) == 10_000 * cfg["solver"]["sampling_rate"] / 1000
    @test sweep_seed(s, 1) == sweep_seed(s, 2)
    @test sweep_seed(merge(s, (common_noise = false,)), 1) != sweep_seed(merge(s, (common_noise = false,)), 2)
    raw = read_config_files(GA_CONFIG_DIR)
    raw["sweep"]["vary"] = ["κSEE", "nope"]
    @test_throws ConfigError check_config(raw)
    c2 = load_config(GA_CONFIG_DIR; use_local = false, args = ["--sweep.vary=[\"κSEE\"]"])
    @test_throws ArgumentError sweep_settings_from_config(c2; project_root = "/p")  # needs a centre

    # [mutation] and [diversity]: missing keys give the GA's original settings
    raw = read_config_files(GA_CONFIG_DIR)
    delete!(raw, "mutation"); delete!(raw, "diversity"); delete!(raw, "ranking")
    s = ga_settings_from_config(check_config(raw); project_root = "/x")
    @test s.mutation == DEFAULT_MUTATION_SETTINGS
    @test s.diversity == DEFAULT_DIVERSITY_SETTINGS
    @test s.ranking == DEFAULT_RANKING_SETTINGS
    s = ga_settings_from_config(load_config(GA_CONFIG_DIR; use_local = false, args = ["--ranking.n_sigmas=1.5"]);
                                project_root = "/x")
    @test s.ranking.n_sigmas == 1.5
    c3 = load_config(GA_CONFIG_DIR; use_local = false,
                     args = ["--mutation.strength=0.12", "--diversity.n_local_random=5"])
    s = ga_settings_from_config(c3; project_root = "/x")
    @test s.mutation.strength == 0.12 && s.diversity.n_local_random == 5
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false,
                                         args = ["--diversity.n_local_random=500"])
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false,
                                         args = ["--mutation.stagnation_hard=2"])
end

@testset "rhythm measures of a sweep" begin
    # noise around a 20 Hz and around a 60 Hz rhythm
    fs, seconds = 200.0, 60
    rhythm(hz) = permutedims(sin.(2π * hz .* (1:round(Int, fs * seconds)) ./ fs) .+ 0.5 .* randn(Xoshiro(1), round(Int, fs * seconds)))
    params = first(load_phenotype_parameters(joinpath(@__DIR__, "..", "config", "nodes", "three_populations.json")))
    beta, gamma = rhythm_measures(params, rhythm(20), fs), rhythm_measures(params, rhythm(60), fs)
    @test keys(beta) == RHYTHM_MEASURES
    @test beta.peak_frequency ≈ 20 && beta.beta_share > 0.7
    @test gamma.peak_frequency ≈ 60 && gamma.beta_share < 0.2
    @test 0 < beta.decay_rate < 20
end

@testset "CMA-ES" begin
    # reflection into the gene box
    @test reflect_into_unit(0.3) == 0.3 && reflect_into_unit(1.0) == 1.0 && reflect_into_unit(0.0) == 0.0
    @test reflect_into_unit(1.2) ≈ 0.8 && reflect_into_unit(-0.1) ≈ 0.1 && reflect_into_unit(2.3) ≈ 0.3
    @test all(x -> 0 <= reflect_into_unit(x) <= 1, -5:0.37:5)

    # Hansen's default settings
    p = cmaes_parameters(25)
    @test p.λ == default_cmaes_population(25) == 13 && p.μ == 6
    @test sum(p.weights) ≈ 1 && issorted(p.weights; rev = true)
    @test 1 < p.μ_eff < p.μ
    @test 0 < p.c_1 + p.c_μ < 1 && 0 < p.c_σ < 1 && 0 < p.c_c < 1
    @test_throws ArgumentError cmaes_parameters(25, 1)

    # it finds the minimum of an ill-conditioned quadratic in 25-d (inside the box)
    target = range(0.2, 0.8; length = 25)
    scales = exp10.(range(0, 2; length = 25))     # axis scales 1 to 100
    f(genes) = sum(scales .* (genes .- target) .^ 2)
    state = initial_cmaes_state(fill(0.5, 25), 0.3)
    rng = Xoshiro(1)
    for _ in 1:600
        X = sample_candidates(state, p.λ, rng)
        fitnesses = [f(reflect_into_unit.(x)) for x in eachcol(X)]
        update_cmaes!(state, X, sortperm(fitnesses), p)
        spread_in_genes(state) < 1e-8 && break
    end
    @test maximum(abs.(reflect_into_unit.(state.mean) .- target)) < 1e-4
    @test axis_ratio(state) > 3          # it learnt the different scales
    # a minimum on the edge of the box is reached through the reflection
    edge_target = [0.0; fill(0.5, 4); 1.0]
    g(genes) = sum(abs2, genes .- edge_target)
    p6 = cmaes_parameters(6)
    state = initial_cmaes_state(fill(0.5, 6), 0.3)
    for _ in 1:300
        X = sample_candidates(state, p6.λ, rng)
        update_cmaes!(state, X, sortperm([g(reflect_into_unit.(x)) for x in eachcol(X)]), p6)
    end
    @test maximum(abs.(reflect_into_unit.(state.mean) .- edge_target)) < 1e-3

    # ranking: fully scored by fitness, then early-stopped by partial fitness, then failed
    P = PENALTY_FITNESS
    fitnesses = [3.0, P, 1.0, P, P, 2.0]
    partials  = [2.9, 9.0, 1.1, 5.0, NaN, NaN]
    stopped   = [false, true, false, true, false, false]
    @test cmaes_ranking(fitnesses, partials, stopped) == [3, 6, 1, 4, 2, 5]

    # only fully scored candidates are parents
    w, μ_eff = parent_weights(p, 3)
    @test length(w) == 3 && sum(w) ≈ 1 && μ_eff < p.μ_eff
    @test parent_weights(p, 100) == (p.weights, p.μ_eff) && length(parent_weights(p, 0)[1]) == 1
    state = initial_cmaes_state(fill(0.5, 25), 0.3)
    X = sample_candidates(state, p.λ, Xoshiro(4))
    update_cmaes!(state, X, collect(1:p.λ), p; n_scored = 2)
    @test state.mean ≈ X[:, 1:2] * parent_weights(p, 2)[1]
    # sigma is capped
    state = initial_cmaes_state(fill(0.5, 25), 0.49)
    update_cmaes!(state, 0.5 .+ 3 .* randn(Xoshiro(5), 25, p.λ), collect(1:p.λ), p; max_sigma = 0.5)
    @test state.sigma <= 0.5

    # start = "ga_best": the best phenotype of the last finished GA generation
    ga = mktempdir()
    for g in (3, 12)
        mkpath(joinpath(ga, "Gen$g"))
        write(joinpath(ga, "Gen$g", "gen_info.json"), "{\"top_min\": {\"index\": $(g == 12 ? 7 : 2)}}")
    end
    mkpath(joinpath(ga, "Gen13"))      # unfinished: no gen_info.json
    @test best_ga_phenotype_file(ga) == joinpath(ga, "Gen12", "Phenotype7", "phenotype7.json")
    @test_throws ArgumentError best_ga_phenotype_file(mktempdir())

    # the state saves and loads back exactly
    state = initial_cmaes_state(rand(Xoshiro(2), 25), 0.2)
    X = sample_candidates(state, p.λ, Xoshiro(3))
    update_cmaes!(state, X, collect(1:p.λ), p)
    path = joinpath(mktempdir(), "state.json")
    save_cmaes_state(path, state; generation = 7, settings_id = cmaes_settings_id())
    loaded, generation, settings_id = load_cmaes_state(path)
    @test generation == 7 && settings_id == cmaes_settings_id()
    @test loaded.mean == state.mean && loaded.covariance == state.covariance
    @test loaded.sigma == state.sigma && loaded.path_c == state.path_c &&
          loaded.path_sigma == state.path_sigma && loaded.updates == state.updates == 1

    # settings from [cmaes]
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    s = cmaes_settings_from_config(cfg; project_root = "/p")
    @test s.population_size == 60 && s.out_dir == "/p/runs/CMAES_from_ga" && s.sigma0 == 0.04
    # start = "ga_best" with no GA run falls back to the centre, with a warning
    @test s.start == fill(0.5, length(fitted_params())) && s.start_file == ""
    c0 = load_config(GA_CONFIG_DIR; use_local = false, args = ["--cmaes.population_size=0"])
    @test cmaes_settings_from_config(c0; project_root = "/p").population_size == 13
    @test s.solver_parameters.num_trials == cfg["ga"]["num_trials"]
    cfg = load_config(GA_CONFIG_DIR; use_local = false,
                      args = ["--cmaes.population_size=20", "--cmaes.num_trials=6"])
    s = cmaes_settings_from_config(cfg; project_root = "/p")
    @test s.population_size == 20 && s.solver_parameters.num_trials == 6
    raw = read_config_files(GA_CONFIG_DIR)
    raw["cmaes"]["sigma0"] = 0.0
    @test_throws ConfigError check_config(raw)
    raw["cmaes"]["sigma0"] = 0.3; raw["cmaes"]["population_size"] = 2
    @test_throws ConfigError check_config(raw)
end

@testset "stagnation warning" begin
    # the distribution mean's fitness in James's Search_three (29 Dec 2026, read off its plot), which went nowhere
    fitness = [4.3, 5.5, 5.4, 5.3, 5.6, 5.0, 5.3, 5.4, 4.5, 4.5, 4.5, 4.35, 3.45, 4.3, 5.7, 4.25, 4.3, 4.85, 5.1, 4.9, 3.9, 4.1,
               3.85, 4.65, 4.15, 4.0, 4.65, 4.9, 5.15, 4.4, 4.25, 4.35, 4.75, 4.25, 4.1]
    growing, shrinking = range(0.08, 0.11, 35), range(0.1, 0.02, 35)
    @test is_stagnating(fitness, growing, 10) && !is_stagnating(fitness[1:20], growing[1:20], 10)
    @test !is_stagnating(fitness, shrinking, 10)                    # flat but closing in: converging
    @test !is_stagnating(fitness, growing, 0) && !is_stagnating(fitness[1:19], growing[1:19], 10)
    @test !is_stagnating(range(9.0, 5.0, 35), growing, 10)          # still improving
    @test is_stagnating(fill(NaN, 20), fill(0.1, 20), 10)
    # from progress.csv: a generation run again counts once, a failed mean not at all
    dir = mktempdir()
    rows = [(generation = g, mean_fitness = f, median_this_gen = f, spread = s) for (g, f, s) in zip(1:35, fitness, growing)]
    foreach(row -> append_progress_csv(joinpath(dir, "progress.csv"), row), [rows[1:35]; rows[35]])
    @test occursin("not improving", stagnation_warning(dir, 35, 10)) && isempty(stagnation_warning(dir, 20, 10))
    @test isempty(stagnation_warning(dir, 35, 0))
    append_progress_csv(joinpath(dir, "progress.csv"), (generation = 36, mean_fitness = PENALTY_FITNESS, median_this_gen = 5.0, spread = 0.11))
    @test occursin("not improving", stagnation_warning(dir, 36, 10))
end

@testset "stopping when flat" begin
    # the distribution mean's fitness in James's Search_fresh/CMAES_2 (31 Dec 2026, read off its plot): flat from
    # generation 14, better again at 24 and 26, then flat until James stopped it at 38
    fitness = [2.98, 2.48, 1.91, 1.95, 1.82, 1.79, 1.76, 1.77, 1.73, 1.43, 1.57, 1.56, 1.46, 1.44, 1.66, 1.43, 1.72, 1.39, 1.81,
               1.4, 1.67, 1.29, 1.38, 1.14, 1.41, 1.21, 1.32, 1.24, 1.37, 1.3, 1.35, 1.37, 1.27, 1.45, 1.19, 1.42, 1.07, 1.37]
    flat_for(g) = generations_since_improvement(fitness[1:g], 5)
    @test flat_for(14) == 0 && flat_for(23) == 9 && flat_for(24) == 0 && flat_for(38) == 12
    @test findfirst(>=(10), flat_for.(1:38)) == 36                  # where the default would have stopped it
    @test generations_since_improvement([1.0; fill(5.0, 4); fill(3.0, 6)], 5) == 1       # one lucky first score is not the mark
    @test generations_since_improvement([4.0, 4, 4, 4, 4, NaN, 4], 5) == 2
    @test generations_since_improvement(fill(NaN, 20), 5) == 15 && generations_since_improvement(fitness[1:3], 5) == 0
    dir = mktempdir()
    settings = (out_dir = dir, stop_after_flat = 9, score_generations = 5)
    @test !is_flat(settings, 23)                                                          # nothing run yet
    foreach(g -> append_progress_csv(joinpath(dir, "progress.csv"), (generation = g, mean_fitness = fitness[g],
                                     median_this_gen = 9.0, spread = 0.1)), 1:38)
    @test is_flat(settings, 23) && !is_flat(settings, 22) && !is_flat(settings, 24)
    @test !is_flat(merge(settings, (; stop_after_flat = 0)), 23)
    # halving the step size starts the count again
    state = initial_cmaes_state(fill(0.5, 3), 0.04)
    @test !can_halve_step(settings) && can_halve_step(merge(settings, (; step_halvings = 1)))
    state.path_sigma .= 1.0
    halve_step!(state, settings, 23)
    @test state.sigma == 0.02 && all(iszero, state.path_sigma) && !can_halve_step(merge(settings, (; step_halvings = 1)))
    @test !is_flat(settings, 23) && !is_flat(settings, 34) && is_flat(settings, 36)
    forget_halvings_from!(dir, 24); @test step_halvings_done(dir) == [23]
    forget_halvings_from!(dir, 23); @test isempty(step_halvings_done(dir))
end

@testset "CMA-ES from a run folder" begin
    root = mktempdir()
    run_dir = mkpath(joinpath(root, "CMAES_old"))
    write(joinpath(run_dir, "config_latest.toml"), "[solver]\ndt = 0.02\ntrial_duration_ms = 8000.0\n[cmaes]\nnum_trials = 7\n")
    load(args...) = load_config(GA_CONFIG_DIR; use_local = false, args = collect(args))
    @test started_from_run("CMAES_old", root) == run_dir
    @test started_from_run("CMAES_old/generations/Gen1", root) === nothing
    @test started_from_run("ga_best", root) === nothing && started_from_run("", root) === nothing
    cfg = keep_trials_of_run!(load(), run_dir)
    @test cfg["solver"]["dt"] == 0.02 && cfg["solver"]["trial_duration_ms"] == 8000 && cfg["cmaes"]["num_trials"] == 0
    write(joinpath(run_dir, "cmaes_state.json"), "{}")             # now it is a CMA-ES run
    @test keep_trials_of_run!(load(), run_dir)["cmaes"]["num_trials"] == 7
    args = ["--cmaes.num_trials=3", "--solver.dt=0.01"]
    cfg = keep_trials_of_run!(load(args...), run_dir; args)
    @test cfg["cmaes"]["num_trials"] == 3 && cfg["solver"]["dt"] == 0.01
    # search.jl: settings_from, or else the run it starts from
    @test search_settings_run(load(), root) === nothing
    @test search_settings_run(load("--search.start=CMAES_old"), root) == run_dir
    @test search_settings_run(load("--search.settings_from=CMAES_old", "--search.start=x.json"), root) == run_dir
    @test_throws ArgumentError search_settings_run(load("--search.settings_from=nothing_here"), root)
    @test keep_trials_of_run!(load(), run_dir; carried_on = true)["cmaes"]["num_trials"] == 7
    # a run from before the distribution mean had more trials goes on without them; a new fit has them
    @test keep_trials_of_run!(load(), run_dir; carried_on = true)["cmaes"]["mean_trials_factor"] == 1
    @test keep_trials_of_run!(load(), run_dir)["cmaes"]["mean_trials_factor"] == 4
    # a new fit from an old run gets today's firing-rate settings and weights, but that run's statistics
    fitness_from(saved, args...) = begin
        write(joinpath(run_dir, "config_latest.toml"), "[fitness]\n" * saved)
        cfg = load(args...)
        today = deepcopy(cfg["fitness"])
        keep_settings_of_run!(cfg, run_dir; args)
        update_old_fitness!(cfg, run_dir, today; args)["fitness"]
    end
    stats = "stats = [\"duration\", \"power\", \"num_bursts\", \"power_excess\"]\nweights = [1.0, 1.0, 1.0, 0.7]\n"
    fitness = fitness_from(stats)
    @test fitness["weights"] == [0.5, 1.0, 0.5, 0.7] && length(fitness["stats"]) == 4
    @test fitness["rates_weight"] == 1 && fitness["min_rate"] == 1
    @test fitness["min_rate_E"] > 1 && fitness["min_loop_gain"] > 0        # newer still: today's, also for a run that has a floor
    # one that has the term but not the floor keeps its weight for the term
    @test (f = fitness_from(stats * "rates_weight = 2.0\n"); f["rates_weight"] == 2 && f["min_rate"] == 1)
    @test (f = fitness_from(stats * "rates_weight = 1.0\nmin_rate = 0.5\n"); f["min_rate"] == 0.5 && f["min_rate_E"] > 1 && f["min_loop_gain"] > 0)
    # one that has them all is followed; the command line wins
    fitness = fitness_from(stats * "rates_weight = 0.0\nmin_rate = 0.0\n")
    @test fitness["weights"] == [1.0, 1.0, 1.0, 0.7] && fitness["rates_weight"] == 0 && fitness["min_rate"] == 0
    @test fitness_from("", "--fitness.weights=[1.0, 2.0, 3.0]")["weights"] == [1.0, 2.0, 3.0]
end

@testset "the folder of a search as a start" begin
    root = mktempdir()
    @test best_run_in(joinpath(root, "none")) == joinpath(root, "none")
    # CMAES_1 is the better one after the same number of generations; CMAES_3 has got nowhere
    for (name, fitness, generations) in (("CMAES_1", 2.0, 2), ("CMAES_2", 3.0, 2), ("CMAES_3", 1.0, 0))
        run = mkpath(joinpath(root, "Search_a", name))
        rows = ["generation,mean_fitness,median_this_gen"; ["$g,$fitness,$fitness" for g in 1:generations]]
        write(joinpath(run, "progress.csv"), join(rows, "\n") * "\n")
        write(joinpath(run, "config_latest.toml"), "")
        for g in 1:generations
            write(joinpath(mkpath(joinpath(run, "generations", "Gen$g", "Phenotype1")), "phenotype1.json"), "{}")
            write(joinpath(run, "generations", "Gen$g", "gen_info.json"), "{}")
        end
    end
    search, best = joinpath(root, "Search_a"), joinpath(root, "Search_a", "CMAES_1")
    @test best_run_in(search) == best && best_run_in(best) == best && started_from_run("Search_a", root) == best
    @test finished_runs(root) == [joinpath("Search_a", "CMAES_1"), joinpath("Search_a", "CMAES_2")]
    # a CMA-ES run stands for its distribution mean, unless that failed or was not scored
    @test node_of_generation(best, 2) == generation_dir(best, 2)
    write(joinpath(best, "cmaes_state.json"), "{}")
    mean_file = joinpath(generation_dir(best, 2), "Phenotype1", "phenotype1.json")
    for (fitness, config, expected) in ((2.5, "", mean_file), (PENALTY_FITNESS, "", generation_dir(best, 2)),
                                        (2.5, "[cmaes]\nevaluate_mean = false\n", generation_dir(best, 2)))
        write(mean_file, "{\"current_fitness\": $fitness}")
        write(joinpath(best, "config_latest.toml"), config)
        @test node_of_generation(best, 2) == expected
    end
    # once the search has picked one, that one
    write(joinpath(search, BEST_RUN_FILE), "CMAES_2\n")
    @test best_run_in(search) == joinpath(search, "CMAES_2")
    mkpath(joinpath(root, "Search_b"))
    @test best_run_in(joinpath(root, "Search_b")) == joinpath(root, "Search_b")
    message = try load_phenotype_parameters(joinpath(root, "Search_b")) catch e; e.msg end
    @test occursin("no finished generation", message) && occursin(joinpath("Search_a", "CMAES_1"), message)
end

@testset "search: screen and starts" begin
    n_genes = length(fitted_params())
    chromosomes = rand(MersenneTwister(2), 60, n_genes)
    options = (near_hopf_weight = 1.0, near_hopf_decay_rate = 3.0, e_beta_band = (13.0, 30.0),
               rates_weight = 1.0, max_rate_E = 10.0, max_rate_S = 20.0)
    penalty(genes) = (p = from_chromosome_phenotype(genes, 0); near_hopf_of(p; options) + rates_penalty_of(p; options))
    kept = screen_design(chromosomes, 10; options, io = devnull)
    @test size(kept) == (10, n_genes)
    @test penalty.(eachrow(kept)) == sort(penalty.(eachrow(chromosomes)))[1:10]
    @test_throws ArgumentError screen_design(chromosomes, 10; options = (near_hopf_weight = 0.0,), io = devnull)
    # best first, leaving out nodes too close to a better one
    genes = [fill(0.5, 4), fill(0.51, 4), fill(0.9, 4), fill(0.1, 4)]
    @test distinct_best([1.0, 2.0, 4.0, 3.0], genes, 3, 0.2) == [1, 4, 3]
    @test distinct_best([1.0, 2.0, 4.0, 3.0], genes, 2, 0.0) == [1, 2]
    @test distinct_best([1.0, 2.0], genes[1:2], 2, 0.2) == [1]
    # the score of a CMA-ES run: its last generations up to the one asked for
    d = mktempdir()
    write(joinpath(d, "progress.csv"), "generation,mean_fitness,median_this_gen\n1,9,9\n2,6,7\n3,5,7\n4,4,7\n5,1,7\n")
    @test cmaes_score(d, 4, 3) == 5 && cmaes_score(d, 4) == 6 && cmaes_score(d, 5, 1) == 1 && cmaes_score(d, 1) == 9
    write(joinpath(d, "progress.csv"), "generation,mean_fitness,median_this_gen\n1,NaN,9\n2,NaN,7\n")
    @test cmaes_score(d, 2) == 8
    write(joinpath(d, "progress.csv"), "generation,mean_fitness,median_this_gen\n1,4,9\n2,$PENALTY_FITNESS,7\n3,2,7\n")
    @test cmaes_score(d, 3) == 3                                    # a failed one is left out
    # one bad generation at the end: the last value alone picks the steady run, the average the better one
    better, steady = mktempdir(), mktempdir()
    for (dir, fitness) in ((better, [1.3, 1.3, 1.3, 1.3, 1.85]), (steady, fill(1.5, 5)))
        write(joinpath(dir, "progress.csv"), "generation,mean_fitness,median_this_gen\n" * join(("$g,$f,$f\n" for (g, f) in enumerate(fitness))))
    end
    @test cmaes_score(better, 5, 1) > cmaes_score(steady, 5, 1) && cmaes_score(better, 5) < cmaes_score(steady, 5)
    # each start gets the extra generations before the choice, but never more than the whole run
    settings = (first_generations = 15, extra_generations = 3)
    @test first_part_generations(settings, (num_generations = 45,), 4) == 18
    @test first_part_generations(settings, (num_generations = 16,), 4) == 16
    @test first_part_generations(settings, (num_generations = 45,), 1) == 45
    @test first_part_generations((first_generations = 0, extra_generations = 3), (num_generations = 45,), 4) == 45
end

@testset "search: progress" begin
    solver(trials, seconds) = SolverParameters(0.01, (0.0, 1000.0 * seconds), 0.0:2.0:(1000.0 * seconds - 2), trials)
    settings = (start = "", n_starts = 2, first_generations = 2, extra_generations = 1)
    sweep = (n_screen = 40, n_samples = 10, solver_parameters = solver(2, 5))
    cmaes = (num_generations = 5, population_size = 4, evaluate_mean = true, solver_parameters = solver(2, 10))
    stages = search_stages(settings, sweep, cmaes)
    @test [stage.kind for stage in stages] == [:screen, :sweep, :cmaes, :cmaes, :cmaes]
    @test [stage.steps for stage in stages] == [40, 10, 15, 15, 10]        # 3 generations of 4 + the mean, then 2 more
    @test [stage.cost for stage in stages] == [SCREEN_COST, 10, 20, 20, 20]
    @test length(search_stages(merge(settings, (; start = "a,b,c")), sweep, cmaes)) == 4
    @test only(search_stages(merge(settings, (; start = "a")), sweep, cmaes)).steps == 25    # one start: all generations
    @test only(search_stages(merge(settings, (; start = "a")), sweep, merge(cmaes, (; mean_trials_factor = 4)))).steps == 40    # the mean counts 4 times
    file = joinpath(mktempdir(), "progress")
    progress = SEARCH_PROGRESS[] = SearchProgress(stages; file)
    try
        @test isnan(seconds_left(progress))
        enter_stage!(progress, 1)
        @test occursin("screen, 0 of 40", read(file, String)) && occursin("not known", read(file, String))
        Threads.@threads for _ in 1:40; progress_step!(); end
        @test stages[1].done == 40 && progress_fraction(progress) ≈ 100 / 1000
        @test progress.work[:screen] == 39 * SCREEN_COST          # the first one, slow from compiling, is not used for the speed
        # the screen's speed says when the screen is done, and nothing about the simulations after it
        @test isnan(seconds_left(progress)) && isfinite(stage_seconds_left(progress))
        @test occursin("screen done in about", progress_line_of(progress)) && !occursin("left", progress_line_of(progress))
        # carried on: 5 nodes done before count as progress, not as speed
        enter_stage!(progress, 4; done = 5)
        progress.work = Dict(:cmaes => 40.0); progress.seconds = Dict(:cmaes => 4.0)
        @test progress_fraction(progress) ≈ (100 + 100 + 300 + 100) / 1000
        @test seconds_left(progress) ≈ (200 + 200) / 10
        @test occursin("CMA-ES start 2 of 2, generation 2 of 3", progress_line_of(progress))
        set_progress_warning!("NOT IMPROVING")
        @test occursin("NOT IMPROVING", progress_line_of(progress))
        enter_stage!(progress, 6)
        @test occursin("100%  finished", read(file, String)) && isempty(progress.warning)
        progress_step!()                                          # after the end: nothing to count
    finally
        SEARCH_PROGRESS[] = nothing
    end
    @test progress_step!() === nothing && print_progress(devnull) === nothing
end

@testset "model ladder" begin
    # every rung has the points without any input, so more of a model is never fewer choices
    for rung in LADDER
        points = ladder_points(rung.input)
        @test allunique(points) && issubset(ladder_points(:none), points)
        @test rung.adds_to === :none || findfirst(other -> other.key === rung.adds_to, LADDER) < findfirst(==(rung), LADDER)
    end
    p = MassModelParameters(random_mass_model_parameters(Xoshiro(1)); gates = ((0.1, 300.0), (0.2, 600.0)), τG = 420.0, cT = 0.2, cL = 1.5, cLs = (1.0, 2.0))
    at(input; damping = 1.0, depth = 0.0, strength = 0.0, driven = true) = ladder_node(p, input, (; damping, depth, strength, driven))
    plain = at(:loop; damping = 1.3, driven = false)
    @test plain.ΔE ≈ 1.3p.ΔE && (plain.cT, plain.cL, plain.dG, plain.gates, plain.cLs) == (0.0, 0.0, 0.0, (), ())
    @test (at(:loop; strength = 3.0).cT, at(:loop; strength = 3.0).cL) == (0.2, 3.0) && (at(:one_way; strength = 0.6).cT, at(:one_way; strength = 0.6).cL) == (0.6, 0.0)
    @test (at(:gate; depth = 0.3, driven = false).dG, at(:gate; depth = 0.3, driven = false).τG) == (0.3, 420.0)

    # one statistic, a grid of 0, 1, 2, 3. The repeat adds 0.1, and runs away at 3
    people = [(scale = [1.0], halves = [[0.9], [2.2]]), (scale = [2.0], halves = [[3.0], [1.0]])]
    grid = [0.0 1.0 2.0 3.0]
    scores = held_out_misfits(grid, point -> point == 4 ? [NaN] : [grid[point] + 0.1], people, [1.0])
    @test scores.chosen == [(2, 3), (3, 2)]                                # person 2 gets the next best for 3
    @test scores.misfit ≈ [(abs(1.1 - 2.2) + abs(2.1 - 0.9)) / 2, (abs(2.1 - 1.0) + abs(1.1 - 3.0)) / 2 / 2]
    @test vec(scores.terms) ≈ scores.misfit && scores.in_sample ≈ [(0.1 + 0.2) / 2, (1.0 + 0.0) / 2 / 2] && grid[4] == 3
    @test_throws ArgumentError held_out_misfits(grid, point -> [NaN], people, [1.0])
    @test halves_misfit(people, [2.0]) ≈ [2.6, 2.0]

    # more choices that are only noise win on the half they were chosen with, not on the other
    rng = Xoshiro(3)
    noisy = [(scale = ones(4), halves = [randn(rng, 4), randn(rng, 4)]) for _ in 1:200]
    points = [zeros(4) randn(rng, 4, 150)]
    few, many = (held_out_misfits(points[:, 1:n], point -> points[:, point], noisy, ones(4)) for n in (1, 151))
    @test paired_difference(many.in_sample, few.in_sample).high < 0
    @test paired_difference(many.misfit, few.misfit).low > 0

    d = paired_difference([1.0, 2.0, 3.0], [2.0, 2.5, 2.9])
    @test d.mean ≈ -1.4 / 3 && d.low <= d.mean <= d.high && d.n_better == 2
    @test_throws ArgumentError paired_difference([1.0], [1.0, 2.0])

    # which runs are used
    root = mktempdir()
    @test all(run -> run.folder === nothing, ladder_runs(root, String[])) && ladder_reference_run(ladder_runs(root, String[])) === nothing
    @test_throws ArgumentError ladder_runs(root, ["gates=Search_x"])
    @test_throws ArgumentError ladder_runs(root, ["gate=Search_x"])
end

@testset "a fit without an input is comparable with one that has it" begin
    load(args...) = load_config(; use_local = false, args = collect(String, args))
    root = mktempdir()
    old = use_gate_fitness!(load("--thalamus.mode=loop", "--fitness.reference=groups", "--search.n_sweep=77"))
    foreach(folder -> (mkpath(joinpath(root, folder)); save_config_used(old, joinpath(root, folder))), ("Search_loop/Sweep", "Search_loop/CMAES_1"))
    settings(args...) = (args = ["--search.settings_from=Search_loop/CMAES_1", "--search.out_dir=New", args...]; carry_on_settings!(load(args...), "search.jl", root; args))
    options(cfg) = Base.structdiff(fitness_options_from_config(cfg), (;))
    for rung in filter(rung -> !isempty(rung.fit), LADDER)
        new = settings(split(rung.fit)...)
        @test options(new) == options(old) && options(new).recordings == 3
        @test isempty(ladder_setting_differences(new, old)) && new["search"]["n_sweep"] == 77
        use_node_settings!(new)
        @test PARAM_BOUNDS[:ΔE][2] == GATED_ΔE_MAX && POPULATIONS[] == (rung.key === :two ? 2 : 3)
    end
    use_node_settings!(load("--preset=old"))
    @test PARAM_BOUNDS[:ΔE][2] == 1 && POPULATIONS[] == 2
    plain = settings("--thalamus.mode=off")
    @test plain["genotype"]["wide_damping"] && settings()["genotype"]["wide_damping"] == false
    @test settings("--thalamus.mode=off", "--genotype.wide_damping=false", "--fitness.recordings=0")["fitness"]["recordings"] == 0
    @test load()["fitness"]["recordings"] == 0 && !load()["genotype"]["wide_damping"]
    @test_throws ConfigError load("--fitness.recordings=3", "--fitness.recording=2")
    # a fit that starts from a node keeps that node's populations
    args = ["--search.start=Search_loop/CMAES_1", "--search.out_dir=New", "--genotype.populations=2"]
    @test_throws ArgumentError carry_on_settings!(load(args...), "search.jl", root; args)
    @test ladder_setting_differences(load("--fitness.min_rate_E=0.0"), load()) == ["min_rate_E 0.0 instead of 3.0"]
end
