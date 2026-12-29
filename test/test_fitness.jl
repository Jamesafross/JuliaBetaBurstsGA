# Tests of the fitness and the evaluation of a phenotype. Run by runtests.jl.

@testset "wasserstein1d / EMD" begin
    x = randn(MersenneTwister(1), 50)
    @test wasserstein1d(x, x) ≈ 0 atol = 1e-12
    @test wasserstein1d(x, x .+ 2.5) ≈ 2.5
    @test wasserstein1d([0.0, 1.0], [0.0, 0.0, 1.0, 1.0]) ≈ 0 atol = 1e-12
    @test wasserstein1d([0.0], [1.0, 3.0]) ≈ 2.0
    @test EMD([1.0, 2.0], [1.0, 2.0]) == 0
end

@testset "fitness" begin
    meg, model = mktempdir(), mktempdir()
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        writedlm(joinpath(meg, "real_data_$suffix.txt"), [1.0 2.0 3.0; 4.0 5.0 6.0], ' ')
    end
    writedlm(joinpath(model, "pop_current_burst_duration.txt"), [1.0 2.0 3.0 4.0 5.0 6.0 NaN], ' ')
    writedlm(joinpath(model, "pop_current_burst_power.txt"), [2.0 3.0 4.0 5.0 6.0 7.0], ' ')
    writedlm(joinpath(model, "pop_current_num_bursts.txt"), [1.0 2.0 3.0 4.0 5.0 6.0], ' ')
    # NaN (collapsed trial) is dropped; only power differs, by a shift of 1
    @test calculate_fitness(meg, model; scale = :none) ≈ 1.0
    # MEG power values 1..6: std 1.8708, mean 3.5
    @test calculate_fitness(meg, model) ≈ 1 / std(1.0:6.0)
    @test calculate_fitness(meg, model; scale = :meg_mean) ≈ 1 / 3.5
    terms = fitness_terms(meg, model; scale = :none, weights = (1.0, 3.0, 1.0))
    @test keys(terms) == (:duration, :power, :num_bursts)
    @test terms.power ≈ 3.0
    @test terms.duration ≈ 0 atol = 1e-12
    @test calculate_fitness(meg, model; stats = (:duration,), weights = (1.0,)) ≈ 0 atol = 1e-12
    @test_throws ArgumentError calculate_fitness(meg, model; scale = :bogus)
    @test_throws ArgumentError calculate_fitness(meg, model; weights = (1.0,))
    # units no longer matter: duration in seconds or ms gives the same fitness
    model2 = mktempdir(); meg2 = mktempdir()
    for (suffix, f) in (("burst_duration", 1000.0), ("burst_power", 1.0), ("num_bursts", 1.0))
        writedlm(joinpath(meg2, "real_data_$suffix.txt"), [1.0 2.0 4.0] .* f, ' ')
        writedlm(joinpath(model2, "pop_current_$suffix.txt"), [2.0 3.0 5.0] .* f, ' ')
    end
    @test calculate_fitness(meg2, model2) ≈ 3 / std([1.0, 2.0, 4.0])
    # one recording only: row 2 of the MEG files is 4, 5, 6
    @test read_meg_stat(joinpath(meg, "real_data_num_bursts.txt"), 2) == [4.0, 5.0, 6.0]
    @test read_meg_stat(joinpath(meg, "real_data_num_bursts.txt"), 0) == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    @test_throws ArgumentError read_meg_stat(joinpath(meg, "real_data_num_bursts.txt"), 3)
    @test fitness_terms(meg, model; scale = :none, recording = 1).power ≈ 2.5   # W1({1,2,3}, {2,...,7})
    # width terms: |IQR(model) - IQR(MEG)| / IQR(MEG); IQR of 1..6 is 4.75 - 2.25 = 2.5
    @test interquartile_range(collect(1.0:6.0)) ≈ 2.5
    @test width_term(collect(1.0:6.0), collect(2.0:7.0)) ≈ 0 atol = 1e-12    # same spread, shifted
    @test width_term(collect(1.0:6.0), [3.5, 3.5]) ≈ 1                     # no spread at all
    @test width_term(collect(1.0:6.0), collect(2.0:2.0:12.0)) ≈ 1          # twice the spread
    @test_throws ArgumentError width_term([2.0, 2.0, 2.0], [1.0, 3.0])
    @test fitness_term_names((:duration, :power), 0.0) == (:duration, :power)
    @test fitness_term_names((:duration, :power), 0.5) == (:duration, :power, :duration_width, :power_width)
    @test short_stat(:num_bursts_width) == "rate_w" && short_stat(:duration) == "dur"
    # off by default: the same terms and fitness as before
    @test fitness_terms(meg, model; width_weight = 0.0) == fitness_terms(meg, model)
    writedlm(joinpath(model, "pop_current_burst_power.txt"), [3.5 3.5], ' ')   # no spread
    with_width = fitness_terms(meg, model; scale = :none, weights = (1.0, 2.0, 1.0), width_weight = 0.5)
    @test keys(with_width) == (:duration, :power, :num_bursts, :duration_width, :power_width, :num_bursts_width)
    @test with_width.power ≈ 2 * 1.5                         # W1(1..6, {3.5, 3.5}) = 1.5
    @test with_width.power_width ≈ 2 * 0.5 * 1               # weight × width_weight × width term
    @test with_width.duration_width ≈ 0 atol = 1e-12
    @test calculate_fitness(meg, model; scale = :none, weights = (1.0, 2.0, 1.0), width_weight = 0.5) ≈ 4.0
    # one recording only: the width compares with that recording's spread (row 1: 1, 2, 3, IQR 1)
    @test fitness_terms(meg, model; recording = 1, width_weight = 1.0).power_width ≈ 1
    # per-stat width factors: drop the power width term, keep the others
    no_power_width = fitness_terms(meg, model; scale = :none, weights = (1.0, 2.0, 1.0), width_weight = 0.5,
                                   width_weights = (1.0, 0.0, 1.0))
    @test no_power_width.power_width == 0 && no_power_width.power ≈ with_width.power
    @test_throws ArgumentError fitness_terms(meg, model; width_weight = 0.5, width_weights = (1.0, 0.0))
    # match = :typical compares the medians only: MEG 3.5, model 4.5 with this file
    writedlm(joinpath(model, "pop_current_burst_power.txt"), [4.0 4.5 100.0], ' ')
    @test fitness_terms(meg, model; scale = :none, match = :typical).power ≈ 1.0
    @test fitness_terms(meg, model; scale = :none).power > 30
    @test_throws ArgumentError fitness_terms(meg, model; match = :bogus)
    typical = meg_reference(meg; match = :typical)
    trial_stats = (duration = [4.0, 4.5, 4.5], power = [4.5, 4.5, 4.5], num_bursts = [3.5, 3.5, 3.5])
    @test fitness_of_trials(typical, trial_stats, 1:3) ≈ 2 / std(1.0:6.0)
    writedlm(joinpath(model, "pop_current_burst_power.txt"), [3.5 3.5], ' ')
    # before [fitness] width_from_generation the width terms are computed but not counted
    set_width_terms_count!(false)
    @test fitness_total(with_width) ≈ with_width.duration + with_width.power + with_width.num_bursts
    @test calculate_fitness(meg, model; scale = :none, weights = (1.0, 2.0, 1.0), width_weight = 0.5) ≈ 3.0
    set_width_terms_count!(true)
    @test fitness_total(with_width) ≈ sum(with_width)
    writedlm(joinpath(model, "pop_current_num_bursts.txt"), [NaN NaN], ' ')
    @test_throws ArgumentError calculate_fitness(meg, model)
end

@testset "fitness from statistics in memory" begin
    # fitness from statistics in memory = fitness from the files
    d = mktempdir()
    rng = MersenneTwister(3)
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        writedlm(joinpath(d, "real_data_$suffix.txt"), rand(rng, 2, 6), ' ')
    end
    trial_stats(offset) = (duration = rand(rng, 8) .+ offset, power = rand(rng, 8) .+ offset,
                           num_bursts = rand(rng, 8) .+ offset)
    near = trial_stats(0.0)
    near.duration[2] = NaN                                     # a trial with no bursts
    write_burst_stats(d, merge(near, (interval = fill(1.0, 8),)))
    meg = meg_reference(d)
    @test fitness_of_trials(meg, near, 1:8) ≈ calculate_fitness(d, d)
    @test fitness_of_trials(meg_reference(d; width_weight = 0.7), near, 1:8) ≈
          calculate_fitness(d, d; width_weight = 0.7)
    @test fitness_of_trials(meg, near, [2, 2]) == Inf
end

@testset "staged evaluation and early stopping" begin
    tmax = 500.0 + 20_000.0             # 20 s per trial at 100 Hz
    sp = SolverParameters(0.01, (0.0, tmax), collect(510.0:10.0:tmax), 4)
    root = mktempdir()
    meg = joinpath(root, "meg_data"); mkpath(meg)
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        writedlm(joinpath(meg, "real_data_$suffix.txt"), rand(MersenneTwister(1), 2, 5), ' ')
    end
    # a phenotype that is scored (random ones can blow up or have no bursts)
    Random.seed!(21)
    ph, full = nothing, nothing
    for _ in 1:20
        ph = random_phenotype()
        full = evaluate_phenotype(ph, joinpath(root, "full"), sp, meg, 100; seed = 7)
        full.err === nothing && break
    end
    @test full.err === nothing && !full.stopped && isnan(full.partial)
    # in two batches: the same fitness, plus a partial fitness on the first 2 trials
    staged = evaluate_phenotype(ph, joinpath(root, "staged"), sp, meg, 100; seed = 7, first_trials = 2)
    @test staged.fitness ≈ full.fitness && !staged.stopped
    @test isfinite(staged.partial)
    @test readdlm(joinpath(root, "staged", "pop_current_burst_duration.txt")) ≈
          readdlm(joinpath(root, "full", "pop_current_burst_duration.txt")) nans = true
    # the partial fitness is the fitness of the first two trials alone
    sp2 = SolverParameters(sp.dt, sp.time_span, sp.time_range, 2)
    first2 = evaluate_phenotype(ph, joinpath(root, "first2"), sp2, meg, 100; seed = 7)
    @test staged.partial ≈ first2.fitness
    # stopped when the partial fitness is above the cutoff
    st = evaluate_phenotype(ph, joinpath(root, "stop"), sp, meg, 100; seed = 7, first_trials = 2,
                            cutoff = staged.partial / 2)
    @test st.stopped && st.fitness == PENALTY_FITNESS && st.partial ≈ staged.partial
    @test startswith(st.err, "stopped after 2 trials")
    @test length(vec(readdlm(joinpath(root, "stop", "pop_current_burst_duration.txt")))) == 2

    # a generation: the elite runs in full; a cutoff below everything stops all non-elites
    el = from_chromosome_phenotype(copy(ph.chromosome), 0); el.elite = true; el.fitness_history = [1.0]
    pop = [from_chromosome_phenotype(copy(ph.chromosome), 0) for _ in 1:4]
    pop[2] = el
    es = (enabled = true, first_trials = 2, margin = 1.0, quantile = 0.0, min_reference = 1)
    out = IOBuffer()
    es0 = merge(es, (margin = 1e-9,))
    fit, stopped = evaluate_generation!(pop, joinpath(root, "Gen1"), sp, meg, 100;
                                        seed = 7, gen = 7, early_stop = es0, io = out)
    printed = String(take!(out)); print(printed)
    @test fit[2] ≈ full.fitness && !stopped[2]
    @test stopped == [true, false, true, true] && all(fit[[1, 3, 4]] .== PENALTY_FITNESS)
    @test occursin("stopped", printed)
    @test occursin("early stop after 2 trials", printed)
    # the report and progress.csv count them
    rep = generation_report(1, joinpath(root, "Gen1"), pop, fit, meg; n_top = 2, stopped)
    @test occursin("0 failed, 3 stopped early", rep)
    # disabled: nobody stopped
    pop2 = [from_chromosome_phenotype(copy(p.chromosome), 0) for p in pop]
    fit2, stopped2 = evaluate_generation!(pop2, joinpath(root, "Gen1b"), sp, meg, 100; seed = 7,
                                          early_stop = merge(es0, (enabled = false,)), io = out)
    @test !any(stopped2) && fit2[2] ≈ full.fitness

end

@testset "width terms switched on at a generation" begin
    pop = [random_phenotype() for _ in 1:3]
    foreach(ph -> (ph.fitness_history = [1.0, 1.1]; ph.objective_history = [[0.5, 0.5], [0.5, 0.6]]), pop)
    st = ProgressState(0.9, 7)
    start_width_terms!(pop, st, 5, 10; io = devnull)        # before the switch: not counted, nothing cleared
    @test !WIDTH_TERMS_COUNT[] && all(ph -> length(ph.fitness_history) == 2, pop)
    start_width_terms!(pop, st, 10, 10; io = devnull)       # the switch: counted, scores and progress cleared
    @test WIDTH_TERMS_COUNT[] && all(ph -> isempty(ph.fitness_history) && isempty(ph.objective_history), pop)
    @test st.best_so_far == Inf && st.stagnation == 0
    foreach(ph -> push!(ph.fitness_history, 2.0), pop)
    start_width_terms!(pop, st, 11, 10; io = devnull)       # after: counted, kept
    @test WIDTH_TERMS_COUNT[] && all(ph -> ph.fitness_history == [2.0], pop)
    start_width_terms!(pop, st, 1, 0; io = devnull)         # 0: always counted
    @test WIDTH_TERMS_COUNT[] && all(ph -> ph.fitness_history == [2.0], pop)
end
