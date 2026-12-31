# Tests of the genetic algorithm. Run by runtests.jl.

@testset "genetic operators" begin
    Random.seed!(3)
    a, b = rand(25), rand(25)
    c1, c2 = crossover_intermediate(a, b; crossover_probability = 1.0)
    @test c1 .+ c2 ≈ a .+ b
    @test all(min.(a, b) .- 1e-12 .<= c1 .<= max.(a, b) .+ 1e-12)
    d1, d2 = crossover_intermediate(a, b; crossover_probability = 0.0)
    @test d1 == a && d2 == b && d1 !== a

    ph = random_phenotype()
    @test mutate(ph, 1; mutation_rate = 0.0).chromosome == ph.chromosome
    m = mutate(ph, 1; mutation_rate = 1.0, mutation_strength = 5.0)
    @test all(0 .<= m.chromosome .<= 1)
    @test m.birth_generation == 1 && isempty(m.fitness_history)

    kids = make_children([random_phenotype() for _ in 1:4], 2, 7)
    @test length(kids) == 7
    @test all(k -> k.birth_generation == 2, kids)
end

@testset "selection" begin
    pop = [random_phenotype() for _ in 1:6]
    for (i, ph) in enumerate(pop)
        ph.fitness_history = [10.0 - i, 20.0 - i, 5.0 + i, 5.0 + i, 5.0 + i, 5.0 + i]
    end
    # the minimum (10 - i) favours the last, but the mean ((50 + 2i) / 6)
    # favours the first: selection goes by the mean
    @test mean_fitness(pop[1]) ≈ 52 / 6
    elites = select_elites_best(pop, 2)
    @test elites == [pop[1], pop[2]]
    @test select_top_best(pop) == (pop[1], 1)
    # mean of the last 6 values favours the first
    em, rest = select_elites_mean(pop, 2)
    @test em == [pop[1], pop[2]]
    @test length(rest) == 4 && !(pop[1] in rest)
    @test select_top_mean(pop) == (pop[1], 1)
    @test all(ph -> ph === pop[1], tournament_select(pop, 5; k = 200))
    # one lucky score does not beat a consistently good phenotype
    lucky, steady = random_phenotype(), random_phenotype()
    lucky.fitness_history = [0.5, 9.0, 9.0]; steady.fitness_history = [2.0, 2.0, 2.0]
    @test select_elites_best([lucky, steady], 1) == [steady]
    @test select_elites_mean(pop, 0) == (Phenotype[], pop)

    # [ranking]: a newcomer scored once must beat a well-measured phenotype by a noise margin
    newcomer, measured = random_phenotype(), random_phenotype()
    newcomer.fitness_history = [0.97]; measured.fitness_history = fill(1.0, 9)
    @test noise_adjusted_fitness(newcomer, 0.03, 2.0) ≈ 0.97 * 1.06
    @test noise_adjusted_fitness(measured, 0.03, 2.0) ≈ 1.0 * 1.02
    @test noise_adjusted_fitness(measured, 0.03, 0.0) == 1.0
    plain, cv = ranking_function([newcomer, measured], DEFAULT_RANKING_SETTINGS)
    @test plain === mean_fitness && isnan(cv)
    rank, cv = ranking_function([newcomer, measured], (n_sigmas = 2.0, noise_cv = 0.03))
    @test cv == 0.03     # too few re-scored phenotypes to measure it: the config value
    @test select_elites_best([newcomer, measured], 1) == [newcomer]
    @test select_elites_best([newcomer, measured], 1; by = rank) == [measured]
    @test select_top_best([newcomer, measured]; by = rank) == (measured, 2)
    @test all(ph -> ph === measured, tournament_select([newcomer, measured], 5; k = 200, by = rank))
    # a clearly better newcomer still wins
    newcomer.fitness_history = [0.9]
    @test select_elites_best([newcomer, measured], 1; by = rank) == [newcomer]
    # measured from phenotypes with 3+ scores once there are enough of them
    noisy = [random_phenotype() for _ in 1:5]
    foreach(ph -> ph.fitness_history = [0.9, 1.0, 1.1], noisy)
    _, cv = ranking_function(noisy, (n_sigmas = 2.0, noise_cv = 0.03))
    @test cv ≈ 0.1
end

@testset "adaptive mutation" begin
    st = ProgressState(Inf, 0)
    ph = random_phenotype(); ph.fitness_history = [3.0]
    @test update_progress!(st, ph) == (true, 3.0)
    @test update_progress!(st, ph) == (false, 3.0)
    @test st.stagnation == 1
    @test mutation_from_stagnation(0) == (0.05, 0.05)
    r, s = mutation_from_stagnation(1000)
    @test r ≈ 0.2 && s ≈ 0.08
    # the configurable version gives the same numbers with the default settings
    @test mutation_for_stagnation(0, DEFAULT_MUTATION_SETTINGS) == (0.05, 0.05)
    @test all(mutation_for_stagnation(1000, DEFAULT_MUTATION_SETTINGS) .≈ (0.2, 0.08))
    custom = merge(DEFAULT_MUTATION_SETTINGS, (strength = 0.1, strength_max = 0.3,
                                               stagnation_soft = 2, stagnation_hard = 10))
    @test mutation_for_stagnation(2, custom)[2] ≈ 0.1
    @test mutation_for_stagnation(10, custom)[2] ≈ 0.3

    # an improvement smaller than the tolerance does not reset the stagnation count
    st = ProgressState(3.0, 4)
    ph.fitness_history = [2.99]
    @test update_progress!(st, ph; tol = 0.05) == (false, 2.99)
    @test st.stagnation == 5 && st.best_so_far == 3.0
    ph.fitness_history = [2.9]
    @test update_progress!(st, ph; tol = 0.05) == (true, 2.9)
    @test st.stagnation == 0
end

@testset "mutation of a minimum number of genes" begin
    Random.seed!(5)
    ph = random_phenotype()
    for _ in 1:20
        m = mutate(ph, 1; mutation_rate = 0.0, mutation_strength = 0.3, min_genes_mutated = 3)
        @test count(m.chromosome .!= ph.chromosome) == 3
    end
    @test mutate(ph, 1; mutation_rate = 0.0, min_genes_mutated = 0).chromosome == ph.chromosome
    # with no crossover, every child still differs from its parent
    parents = [random_phenotype() for _ in 1:3]
    kids = make_children(parents, 2, 20; crossover_probability = 0.0, mutation_rate = 0.0,
                         mutation_strength = 0.05, min_genes_mutated = 1)
    @test length(kids) == 20
end

@testset "diversity" begin
    Random.seed!(7)
    a = random_phenotype()
    near = new_phenotype(clamp.(a.chromosome .+ 0.001, 0, 1); birth_gen = 1)
    far = random_phenotype()
    @test gene_distance(a, a) == 0
    @test gene_distance(a, near) < 0.002
    @test gene_spread([a]) === NaN
    @test gene_spread([a, near]) ≈ gene_distance(a, near)
    # uniformly random phenotypes are about 0.41 apart
    @test 0.35 < gene_spread([random_phenotype() for _ in 1:40]) < 0.47

    @test pick_spread_out([a, near, far], 2) == [a, near]
    @test pick_spread_out([a, near, far], 2; min_distance = 0.05) == [a, far]
    # free slots are filled with the best of the rest
    @test pick_spread_out([a, near, far], 3; min_distance = 0.05) == [a, far, near]
    @test pick_spread_out([near, far], 2; min_distance = 0.05, already_chosen = [a]) == [far, near]

    # the elites skip a near copy of the best when elite_min_distance is set
    a.fitness_history = [1.0]; near.fitness_history = [1.1]; far.fitness_history = [2.0]
    @test select_elites_best([a, near, far], 2) == [a, near]
    @test select_elites_best([a, near, far], 2; min_distance = 0.05) == [a, far]
    # ...but not for a far phenotype that is much worse than the best
    @test select_elites_best([a, near, far], 2; min_distance = 0.05, max_fitness_ratio = 1.2) == [a, near]
    @test select_elites_best([a, near, far], 2; min_distance = 0.05, max_fitness_ratio = 2.0) == [a, far]

    locals = local_random_phenotypes(30, [a], [a]; spread = 0.05, birth_gen = 4)
    @test length(locals) == 30 && isempty(duplicate_indices(vcat([a], locals)))
    @test all(ph -> 0 < gene_distance(ph, a) < 0.15, locals)
    @test all(ph -> all(0 .<= ph.chromosome .<= 1) && ph.birth_generation == 4, locals)
end

@testset "next generation" begin
    s = (pop_size = 20, n_elites_min = 3, n_elites_mean = 2, n_selected = 6,
         n_children = 10, n_elite_offspring = 4)
    pop = [random_phenotype() for _ in 1:20]
    for (i, ph) in enumerate(pop)
        ph.fitness_history = fill(Float64(i), 6)
    end
    nxt = next_generation(pop, 3, s; mutation_rate = 0.1, mutation_strength = 0.05)
    @test length(nxt) == 20
    @test nxt[1:5] == pop[1:5]                    # best mean, then best min
    @test all(ph -> ph.elite, nxt[1:5])
    @test count(ph -> ph.birth_generation == 3, nxt) == 15   # 10 children + 5 random
    @test all(ph -> !ph.elite && isempty(ph.fitness_history), nxt[6:end])

    # with the diversity settings: spread-out elites, local random phenotypes
    pop = [random_phenotype() for _ in 1:20]
    for (i, ph) in enumerate(pop)
        ph.fitness_history = fill(Float64(i), 6)
    end
    pop[2] = new_phenotype(clamp.(pop[1].chromosome .+ 0.001, 0, 1); birth_gen = 1,
                           fitness_history = fill(2.0, 6))     # a near copy of the best
    s_div = merge(s, (mutation = merge(DEFAULT_MUTATION_SETTINGS, (min_genes_mutated = 1, tournament_size = 2)),
                      diversity = (elite_min_distance = 0.05, elite_fitness_ratio = 0.0, n_local_random = 3, local_random_spread = 0.05)))
    nxt = next_generation(pop, 3, s_div; mutation_rate = 0.1, mutation_strength = 0.05)
    @test length(nxt) == 20 && isempty(duplicate_indices(nxt))
    @test count(ph -> ph.elite, nxt) == 5
    @test pop[1] in nxt && !(pop[2] in nxt)                    # near copy skipped
    @test count(ph -> ph.birth_generation == 3, nxt) == 15
    # with a fitness ratio, poor far phenotypes can't take a spaced slot:
    # the near copy (fitness 2) is kept instead of ones with fitness 3 and up
    s_ratio = merge(s_div, (diversity = merge(s_div.diversity, (elite_fitness_ratio = 2.5,)),))
    nxt = next_generation(pop, 3, s_ratio; mutation_rate = 0.1, mutation_strength = 0.05)
    @test pop[1] in nxt && pop[2] in nxt && count(ph -> ph.elite, nxt) == 5
end

@testset "no duplicate phenotypes" begin
    Random.seed!(11)
    a = random_phenotype()
    twin = new_phenotype(a.chromosome .+ 1e-9; birth_gen = 1)
    other = random_phenotype()
    @test same_genes(a, twin) && !same_genes(a, other)
    @test is_duplicate(twin, [other, a]) && !is_duplicate(other, [a, twin])

    # the copy with the longest history is kept, wherever it is
    a.fitness_history = [1.0, 1.0]
    twin.fitness_history = [1.0, 1.0, 1.0]
    @test duplicate_indices([a, other, twin]) == [1]
    @test remove_duplicates([a, other, twin]) == [other, twin]

    # cloned parents never give cloned children, even with no crossover
    # and no mutation forced on any gene
    parents = [random_phenotype() for _ in 1:3]
    kids = make_children(parents, 2, 30; crossover_probability = 0.0, mutation_rate = 0.05,
                         mutation_strength = 0.05, existing = [other])
    @test length(kids) == 30
    @test isempty(duplicate_indices(vcat(parents, [other], kids)))
    @test_throws ErrorException make_children(parents, 2, 3; crossover_probability = 0.0, mutation_rate = 0.0,
                                              max_attempts = 50)

    # the elite and its clone (the GA's "#1 and #2") take one elite slot,
    # and the next best phenotype fills the other
    s = (pop_size = 20, n_elites_min = 3, n_elites_mean = 2, n_selected = 6,
         n_children = 10, n_elite_offspring = 4)
    pop = [random_phenotype() for _ in 1:20]
    for (i, ph) in enumerate(pop)
        ph.fitness_history = fill(Float64(i), 6)
    end
    clone = new_phenotype(copy(pop[1].chromosome); birth_gen = 1,
                          fitness_history = fill(1.0, 5))
    pop[20] = clone
    nxt = next_generation(pop, 3, s; mutation_rate = 0.0, mutation_strength = 0.05)
    @test length(nxt) == 20
    @test isempty(duplicate_indices(nxt))
    @test nxt[1:5] == pop[1:5]          # pop[1] kept (longer history), clone dropped
    @test !any(ph -> ph === clone, nxt)

    # a restart swaps a saved duplicate for a random phenotype
    saved = [pop[1], pop[2], new_phenotype(copy(pop[2].chromosome); birth_gen = 2)]
    @test replace_duplicates_with_random!(saved, 4) == 1
    @test isempty(duplicate_indices(saved)) && length(saved) == 3
    @test saved[3].birth_generation == 4
end

@testset "restart from saved generation" begin
    gen_dir = mktempdir()
    pop = [random_phenotype(birth_gen = 2) for _ in 1:3]
    for (i, ph) in enumerate(pop)
        ph.fitness_history = [1.0 * i, 2.0]
        ph.objective_history = [[1.0, 2.0, 3.0 * i], [0.5, 0.5, 1.0]]
        mkpath(joinpath(gen_dir, "Phenotype$i"))
        save_phenotype_json(ph, joinpath(gen_dir, "Phenotype$i", "phenotype$i.json"))
    end
    back = make_population_from_data(gen_dir, 3)
    @test [b.chromosome for b in back] ≈ [p.chromosome for p in pop]
    @test [b.fitness_history for b in back] == [p.fitness_history for p in pop]
    @test [b.objective_history for b in back] == [p.objective_history for p in pop]
    @test all(b -> b.birth_generation == 2, back)
    # files saved before the terms were recorded load with no term history
    json_path = joinpath(gen_dir, "Phenotype1", "phenotype1.json")
    saved = JSON3.read(read(json_path, String), Dict{String,Any})
    delete!(saved, "objective_history")
    open(io -> JSON3.write(io, saved), json_path, "w")
    @test isempty(make_population_from_data(gen_dir, 3)[1].objective_history)

    # a restart forgets the penalty of early-stopped non-elites, not of elites
    stopped = random_phenotype(birth_gen = 2)
    stopped.fitness_history = [PENALTY_FITNESS]
    stopped.objective_history = [fill(PENALTY_FITNESS, 3)]
    elite = random_phenotype(birth_gen = 1)
    elite.elite = true
    elite.fitness_history = [1.0, PENALTY_FITNESS]
    scored = random_phenotype(birth_gen = 2)
    scored.fitness_history = [1.5]
    @test forget_penalty_scores!([stopped, elite, scored]) == 1
    @test isempty(stopped.fitness_history) && isempty(stopped.objective_history)
    @test elite.fitness_history == [1.0, PENALTY_FITNESS]
    @test scored.fitness_history == [1.5]

    # restart.jl loads a generation without the penalties and without duplicates
    run_dir = mktempdir()
    for (i, phenotype) in enumerate([pop[1], pop[1], pop[2]])
        phenotype.elite = false
        phenotype.fitness_history = [i == 3 ? PENALTY_FITNESS : 1.5]
        phenotype.objective_history = Vector{Float64}[]
        folder = joinpath(generation_dir(run_dir, 5), "Phenotype$i")
        mkpath(folder)
        save_phenotype_json(phenotype, joinpath(folder, "phenotype$i.json"))
    end
    carried_on = population_to_carry_on(run_dir, 5, 3)
    @test isempty(duplicate_indices(carried_on))
    @test isempty(carried_on[3].fitness_history) && carried_on[3].chromosome ≈ pop[2].chromosome
    @test !any(phenotype -> PENALTY_FITNESS in phenotype.fitness_history, carried_on)
end

@testset "progress line" begin
    ph = random_phenotype(); ph.fitness_history = [2.0, 3.0]; ph.elite = true
    l = progress_line(3, 7, 140, ph, 3.0, (duration = 1.0, power = 1.5, num_bursts = 0.5),
                      nothing, 1.2, 21.0, 300.0)
    @test startswith(l, "[Gen 3] 7/140 Phenotype7  fitness 3.0 = dur 1.0 + pow 1.5 + rate 0.5")
    @test occursin("(elite, mean 2.5 over 2)", l) && occursin("ETA", l)
    l2 = progress_line(3, 8, 140, random_phenotype(), PENALTY_FITNESS, nothing,
                       "HMM failed: boom", 1.2, 5.0, 300.0)
    @test occursin("FAILED (HMM failed: boom)", l2)
    st = (:duration, :power, :num_bursts)
    r = progress_row(7, 140, ph, 3.0, (duration = 1.0, power = 1.5, num_bursts = 0.5),
                     nothing, 1.2, 21.0, 300.0, st)
    @test occursin("2.5 (2)*", r) && startswith(r, "    7")
    r2 = progress_row(8, 140, random_phenotype(), PENALTY_FITNESS, nothing, "HMM failed: boom",
                      1.2, 5.0, 300.0, st)
    @test occursin("failed   HMM failed: boom", r2)
    @test length(r2) == length(progress_row(9, 140, ph, 3.0, (duration = 1.0, power = 1.5, num_bursts = 0.5),
                                            nothing, 1.2, 5.0, 300.0, st))
    sp = SolverParameters(0.01, (0.0, 3000.0), collect(1010.0:10.0:3000.0), 4)
    @test occursin("Generation 2/9  ·  5 phenotypes × 4 trials × 2.0 s", progress_header(2, 5, sp, st; ngens = 9))
    d = mktempdir()
    writedlm(joinpath(d, "x_burst_duration.txt"), [1.0 NaN 3.0], ' ')
    s = burst_summary(d, "x")
    @test s.duration == 2.0 && isnan(s.power) && s.finite ≈ 2 / 3
    writedlm(joinpath(d, "real_data_burst_duration.txt"), [1.0 2.0 3.0; 10.0 20.0 NaN], ' ')
    @test burst_summary(d, "real_data").duration == 3.0                      # all recordings
    @test burst_summary(d, "real_data"; recording = 2).duration == 15.0      # recording 2 only
    @test meg_stat_values(d, :duration, 0) == [1.0, 10.0, 2.0, 20.0, 3.0]
    @test meg_stat_values(d, :duration, 2) == [10.0, 20.0]
    @test isempty(meg_stat_values(d, :power, 1))                             # missing file
    @test fmt(PENALTY_FITNESS) == "penalty" && fmt(1.23456) == "1.23"
end

@testset "summary emails" begin
    # off unless [email] enabled = true
    default_email = settings_from_section(
        check_config(read_config_files(GA_CONFIG_DIR)), "email", DEFAULT_EMAIL_SETTINGS)
    @test !default_email.enabled && !email_due(default_email, 1, 3)
    email = merge(default_email, (enabled = true, every_n_generations = 5, to = "a@x.org, b@y.org",
                                  username_env = "GA_TEST_NO_SUCH_USER", password_env = "GA_TEST_NO_SUCH_PASSWORD"))
    @test [email_due(email, g, 12) for g in 1:12] == [g in (5, 10, 12) for g in 1:12]
    @test email_recipients(email) == ["a@x.org", "b@y.org"]
    @test !isempty(email_setup_problems(email))

    # the MIME message carries the body and the attachment
    dir = mktempdir()
    png = joinpath(dir, "plot.png")
    write(png, rand(UInt8, 1000))
    message = email_message(; from = "ga@x.org", to = ["a@x.org"], subject = "Gen 5",
                            body = "best 0.9 σ", attachments = [png])
    @test occursin("Subject: Gen 5\r\n", message) && occursin("filename=\"plot.png\"", message)
    @test occursin(base64encode("best 0.9 σ"), message)
    @test all(length(line) <= 998 for line in split(message, "\r\n"))

    # fitness plot from progress.csv, including a row missing a later column
    csv = joinpath(dir, "progress.csv")
    for g in 1:4
        append_progress_csv(csv, (generation = g, best_mean_fitness = 2.0 / g,
                                  best_this_gen = 1.5 / g, median_this_gen = 3.0 / g))
    end
    @test isfile(plot_fitness_progress(csv, joinpath(dir, "fitness.png")))

    # a failed email never throws
    population = [random_phenotype(; birth_gen = 0) for _ in 1:3]
    for (i, ph) in enumerate(population)
        push!(ph.fitness_history, Float64(i))
    end
    @test send_generation_email(email, 5, 12, population, [1.0, 2.0, 3.0], "report",
                                dir, dir) === nothing
    body = generation_email_body(5, population, [1.0, 2.0, PENALTY_FITNESS], "report text")
    @test occursin("Median fitness this generation: 1.5", body) && occursin("report text", body)
end

@testset "end-to-end generation" begin
    Random.seed!(5)
    saveat = 10.0                       # 100 Hz
    buffer = 500.0
    tmax = buffer + 30_000.0            # 30 s per trial
    tr = collect(buffer + saveat:saveat:tmax)
    sp = SolverParameters(0.01, (0.0, tmax), tr, 2)
    root = mktempdir()
    meg = joinpath(root, "meg_data"); mkpath(meg)
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        writedlm(joinpath(meg, "real_data_$suffix.txt"), rand(2, 5), ' ')
    end
    s = (pop_size = 4, n_elites_min = 1, n_elites_mean = 0, n_selected = 2,
         n_children = 2, n_elite_offspring = 0, solver_parameters = sp,
         sampling_rate = 100, project_root = root, seed = 1, n_top = 3, plots = true,
         ga_data_dir = joinpath(root, "GA_data"), meg_data_dir = meg)
    pop = [random_phenotype() for _ in 1:4]
    out = IOBuffer()
    nxt = run_ga!(pop, 1:1, s; io = out)
    printed = String(take!(out))
    print(printed)
    lines = split(printed, '\n')
    @test any(l -> startswith(l, "Generation 1/1  ·  4 phenotypes × 2 trials"), lines)
    @test count(l -> occursin(r"^\s+[1-4]\s{2,}\S", l), lines) >= 4
    @test count(l -> occursin("[INFO] [Gen 1] ", l), readlines(LOGFILE[])) == 4
    @test occursin("Generation 1 finished", printed)
    @test occursin("MEG", printed)
    summary = read(joinpath(root, "GA_data", "generations", "Gen1", "summary.txt"), String)
    @test occursin("Top 3 by mean fitness", summary)
    csv = readlines(joinpath(root, "GA_data", "progress.csv"))
    @test length(csv) == 2 && startswith(csv[1], "generation,best_mean_fitness")
    fit = [only(ph.fitness_history) for ph in pop]
    # a random phenotype can blow up (penalty), but most should be scored
    @test all(f -> 0 < f <= PENALTY_FITNESS, fit)
    @test count(<(PENALTY_FITNESS), fit) >= 2
    @test length(nxt) == 4 && nxt[1].elite
    @test all(i -> isfile(joinpath(root, "GA_data", "generations", "Gen1", "Phenotype$i", "phenotype$i.json")), 1:4)
    @test isfile(joinpath(root, "GA_data", "generations", "Gen1", "gen_info.json"))
    @test isfile(joinpath(root, "GA_data", "gen_info.json"))
    @test filesize(joinpath(root, "GA_data", "generations", "Gen1", "violins.png")) > 10_000
    @test all(ph -> length(only(ph.objective_history)) == 3, pop)
    @test [sum(only(ph.objective_history)) for ph in pop if ph.fitness_history[1] < PENALTY_FITNESS] ≈
          [ph.fitness_history[1] for ph in pop if ph.fitness_history[1] < PENALTY_FITNESS]

    # parameter sweep: same pipeline, no selection, resumable
    sw = (n_samples = 3, design = "lhs", seed = 1, common_noise = true, concurrent = 2,
          center = nothing, width = 1.0, vary = trues(25), out_dir = joinpath(root, "Sweep"),
          solver_parameters = sp, sampling_rate = 100, meg_data_dir = meg)
    out = IOBuffer()
    csv = run_sweep!(sw; io = out)
    printed = String(take!(out)); print(printed)
    @test length(readlines(csv)) == 4
    for i in 1:3
        j = JSON3.read(read(joinpath(root, "Sweep", "Phenotype$i", "phenotype$i.json"), String))
        @test j.sweep_index == i && j.status in ("ok", "blew_up", "no_bursts", "bursts_failed")
        j.status == "ok" && @test isfile(joinpath(root, "Sweep", "Phenotype$i", "pop_current_burst_duration.txt"))
        j.status == "ok" && @test j.peak_frequency >= 8 && 0 <= j.beta_share <= 1
    end
    X = readdlm(joinpath(root, "Sweep", "design.csv"), ','; skipstart = 2)
    @test size(X) == (3, 25)
    @test length(split(first(eachline(csv)), ",")) == length(split(last(readlines(csv)), ","))
    # rerun: nothing left to do; a larger sweep in the same folder is refused
    rm(joinpath(root, "Sweep", "Phenotype2", "phenotype2.json"))
    run_sweep!(sw; io = out)
    @test occursin("2 done, 1 to go", String(take!(out)))
    @test length(readlines(csv)) == 5
    @test_throws ArgumentError run_sweep!(merge(sw, (n_samples = 5,)); io = out)

    # CMA-ES: same pipeline, 4 candidates + the mean, resumable
    cm = (num_generations = 2, population_size = 4, sigma0 = 0.2, start = fill(0.5, 25),
          start_file = "", evaluate_mean = true, mean_trials_factor = 2, seed = 1, stop_spread = 0.0, stagnation_generations = 1,
          out_dir = joinpath(root, "CMAES"), solver_parameters = sp, sampling_rate = 100,
          meg_data_dir = meg, n_top = 3, plots = false,
          early_stop = (enabled = false, first_trials = 1, margin = 1.5, quantile = 0.75, min_reference = 5))
    out = IOBuffer()
    state1 = run_cmaes!(merge(cm, (num_generations = 1,)); io = out)
    printed = String(take!(out)); print(printed)
    @test occursin("λ = 4 candidates", printed) && occursin("Generation 1/1  ·  5 phenotypes", printed)
    @test occursin("Distribution mean (Phenotype1): fitness", printed)
    @test occursin("CMA-ES after generation 1: sigma", printed)
    @test state1.updates == 1 && state1.mean != fill(0.5, 25)
    gen1 = joinpath(root, "CMAES", "generations", "Gen1")
    @test all(i -> isfile(joinpath(gen1, "Phenotype$i", "phenotype$i.json")), 1:5)
    @test isfile(joinpath(gen1, "summary.txt")) && isfile(joinpath(gen1, "cmaes_state.json"))
    # Phenotype1 is the starting mean, on twice the trials
    n_trials(i) = length(readdlm(joinpath(gen1, "Phenotype$i", "pop_current_num_bursts.txt")))
    @test n_trials(1) == 4 && n_trials(2) == 2
    j = JSON3.read(read(joinpath(gen1, "Phenotype1", "phenotype1.json"), String))
    @test Float64.(j.chromosome) ≈ fill(0.5, 25)
    # a rerun carries on at generation 2 from the saved state
    state2 = run_cmaes!(cm; io = out)
    printed = String(take!(out))
    @test occursin("generations 2-2", printed) && state2.updates == 2
    csv = readlines(joinpath(root, "CMAES", "progress.csv"))
    @test length(csv) == 3 && startswith(csv[1], "generation,mean_fitness")
    @test isempty(stagnation_warning(joinpath(root, "CMAES"), 1, 1))        # too early to tell
    @test occursin("not improving", stagnation_warning(joinpath(root, "CMAES"), 2, 1)) == occursin("WARNING: not improving", printed)
    # restarting at generation 2 again draws the same candidates and gets the same state
    state2b = run_cmaes!(cm; restart_gen = 2, io = out)
    @test state2b.mean ≈ state2.mean && state2b.sigma ≈ state2.sigma

    # a flat run stops, and does not go on when it is rerun, unless the rule is switched off
    flat = merge(cm, (num_generations = 5, stop_after_flat = 1, score_generations = 2, out_dir = joinpath(root, "Flat")))
    mkpath(flat.out_dir)
    cp(joinpath(root, "CMAES", "cmaes_state.json"), joinpath(flat.out_dir, "cmaes_state.json"))
    table = readdlm(joinpath(root, "CMAES", "progress.csv"), ',', Any)[1:3, :]
    table[2:3, findfirst(==("mean_fitness"), table[1, :])] .= 1e-6           # so good that no later generation improves on it
    writedlm(joinpath(flat.out_dir, "progress.csv"), table, ',')
    run_cmaes!(flat; io = out)           # after generation 2: not flat yet, so generation 3 runs
    @test generations_done(flat.out_dir) == 3 && occursin("stopped after generation 3", String(take!(out)))
    run_cmaes!(flat; io = out)
    @test generations_done(flat.out_dir) == 3 && occursin("stopped after generation 3", String(take!(out)))
    run_cmaes!(merge(flat, (num_generations = 4, stop_after_flat = 0)); io = out)
    @test generations_done(flat.out_dir) == 4

    # with a halving, the first time it is flat it goes on with half the step size, also when that is found on a rerun
    halving = merge(flat, (step_halvings = 1, num_generations = 6))
    sigma_before = first(load_cmaes_state(joinpath(flat.out_dir, "cmaes_state.json"))).sigma
    run_cmaes!(halving; io = out)
    @test step_halvings_done(flat.out_dir) == [4] && generations_done(flat.out_dir) == 5       # flat again one generation later
    @test first(load_cmaes_state(joinpath(flat.out_dir, "cmaes_state.json"))).sigma < 0.8 * sigma_before
    @test occursin("step size halved", String(take!(out)))
    run_cmaes!(halving; io = out)
    @test generations_done(flat.out_dir) == 5
    # and within a run, where the saved state has the smaller step; running those generations again forgets it
    run_cmaes!(merge(halving, (step_halvings = 1, num_generations = 6)); restart_gen = 4, io = out)
    @test step_halvings_done(flat.out_dir) == [4] && generations_done(flat.out_dir) == 5

    # a search from two nodes: each gets 1 + 1 generations, then the best on average goes on to the third
    files = [joinpath(gen1, "Phenotype$i", "phenotype$i.json") for i in 1:2]
    search = (start = join(files, ","), n_starts = 4, min_distance = 0.0, first_generations = 1, extra_generations = 1,
              score_generations = 2, out_dir = joinpath(root, "Search"))
    best = run_search!(search, nothing, merge(cm, (num_generations = 3, start = nothing)); project_root = root, io = out)
    printed = String(take!(out))
    runs = [joinpath(root, "Search", "CMAES_$k") for k in 1:2]
    @test best == runs[argmin(cmaes_score.(runs, 2, 2))]
    @test best_run_in(joinpath(root, "Search")) == best
    @test sort(generations_done.(runs)) == [2, 3] && generations_done(best) == 3
    @test occursin("$(basename(best)) has the best average over the last 2 of 2 generations", printed)
end
