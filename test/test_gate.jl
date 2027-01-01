# Tests of the slow gate on the noise, the statistics it is fitted with, and fitting one node with a gate per recording. Run by runtests.jl.

"""Run `f` with a three-population node and `[gate] mode`, and put everything back afterwards."""
function with_gate_mode(f, mode; settings...)
    try
        set_populations!(3); set_gap_junctions!("inhibitory"); set_noise_gate!(mode; settings...)
        f()
    finally
        set_thalamus!("off"); set_noise_gate!("off"); set_gap_junctions!("all"); set_populations!(2)
    end
end

@testset "gate on the noise" begin
    p = with_gate_mode(() -> random_mass_model_parameters(MersenneTwister(4)), "off")
    gated = MassModelParameters(p; dG = 0.3, τG = 400.0)
    times = 1.0:1.0:400.0
    run(q, rng = Xoshiro(2)) = run_mass_model(noisy_rest_state(q, Xoshiro(1)), 0.01, times, q, (0.0, 400.0); rng)

    # a gate of depth 0 changes nothing, whatever its timescale, and one of depth nearly 0 next to nothing
    @test isequal(run(MassModelParameters(p; τG = 900.0)), run(p))
    @test run(MassModelParameters(p; dG = 1e-9)) ≈ run(p) rtol = 1e-4
    @test run(gated) != run(p)
    # kept states and output are the same simulation
    _, states = run_mass_model_states(noisy_rest_state(gated, Xoshiro(1)), 0.01, 400.0, gated; rng = Xoshiro(2))
    @test [mass_model_current(SVector{25,Float64}(states[k, :]), gated) for k in 2:401] == run(gated)

    # the gate itself: mean power 1, and remembered for τG
    dt, τG, depth = 0.5, 300.0, 0.3
    gate = noise_gate((dG = depth, τG = τG), dt, Xoshiro(1))
    factors = [next_factor!(gate) for _ in 1:(20_000 * 300)]        # 10,000 timescales
    @test mean(abs2, factors) ≈ 1 atol = 0.03
    z = (log.(factors[1:2:end]) .+ depth^2) ./ depth                # one value per ms
    @test mean(z) ≈ 0 atol = 0.05
    @test std(z) ≈ 1 atol = 0.03
    @test autocor(z, [300])[1] ≈ exp(-1) atol = 0.04
    @test all(next_factor!(noise_gate((dG = 0.0, τG = 500.0), 0.01, Xoshiro(1))) == 1 for _ in 1:3)

    # the network does not have it yet, and says so
    three = Connectome(["a", "b", "c"], [0 1 1; 1 0 1; 1 1 0.0], fill(50.0, 3, 3) - 50I)
    @test_throws ArgumentError start_network(gated, three, NetworkSettings())
end

@testset "gate per recording" begin
    # trials take turns, each with its recording's gate
    @test recording_of_trial.(1:7, 3) == [1, 2, 3, 1, 2, 3, 1]
    p = with_gate_mode(() -> random_mass_model_parameters(MersenneTwister(4)), "off")
    node = with_gates(p, [(0.1, 300), (0.2, 600), (0.3, 1200)])
    @test node.dG ≈ 0.2 && node.τG ≈ 600
    @test params_of_trial(p, 5) == p
    @test params_of_trial(node, 5) == MassModelParameters(p; dG = 0.2, τG = 600.0)
    at(q, trials; first_trial = 1) = monte_carlo_loop((params = q,), 0.01, 1.0:1.0:50.0, (0.0, 50.0), trials; seed = 3, first_trial)
    @test at(node, 6)[6, :] == at(params_of_trial(node, 3), 6)[6, :]
    @test at(node, 6)[4:6, :] == at(node, 3; first_trial = 4)

    # as genes, and saved and read back
    n_without = with_gate_mode(() -> length(fitted_params()), "off")
    with_gate_mode("per_recording"; start_depth = [0.25, 0.2, 0.15], start_timescale = [400.0]) do
        @test fitted_params()[end-5:end] == [:dG_1, :τG_1, :dG_2, :τG_2, :dG_3, :τG_3] && length(fitted_params()) == n_without + 6
        @test is_log_scaled(:τG_2) && !is_log_scaled(:dG_2) && PARAM_BOUNDS[:ΔE][2] == GATED_ΔE_MAX
        phenotype = from_chromosome_phenotype(rand(Xoshiro(1), length(fitted_params())), 0)
        @test encode_params(phenotype.params) ≈ phenotype.chromosome
        path = joinpath(mktempdir(), "phenotype1.json")
        save_phenotype_json(phenotype, path)
        @test chromosome_from_json(path, "") ≈ phenotype.chromosome
        @test first(load_phenotype_parameters(path)) == phenotype.params
        # an older node gets the gates to start with, one per recording or the same for all
        old = vector_to_params([getfield(p, name) for name in ALL_PARAMS])
        @test old.gates == ((0.25, 400.0), (0.2, 400.0), (0.15, 400.0)) && old.κSEE == p.κSEE
        @test with_gates_of_fit(MassModelParameters(p; dG = 0.4, τG = 700.0)).gates == ((0.4, 700.0), (0.4, 700.0), (0.4, 700.0))
        @test start_value(:dG_3) == 0.15 && start_value(:τG_2) == 400

        # another number of gates: a node with three can be read in a fit without a gate, or with a shared one
        set_noise_gate!("shared")
        @test gate_params() == (:dG, :τG)
        @test decode_params(chromosome_from_json(path, "")).dG ≈ phenotype.params.dG
        set_noise_gate!("off")
        @test length(chromosome_from_json(path, "")) == n_without && PARAM_BOUNDS[:ΔE][2] == 1 && !haskey(PARAM_BOUNDS, :dG)
    end
    @test_throws ArgumentError set_noise_gate!("sometimes")
end

@testset "beta spread and envelope similarity" begin
    fs, seconds = 200, 130
    noise = randn(Xoshiro(1), 2, fs * seconds)
    beta(x) = filtfilt(digitalfilter(Bandpass(13, 30), Butterworth(3); fs), x)
    # noise that waxes and wanes over about a second, and noise that does not
    slow = 1 .+ 0.8 .* sin.(2π .* (1:fs * seconds) ./ (5fs))
    signals = [beta(noise[1, :])'; (beta(noise[1, :]) .* slow)'; sin.(2π * 20 .* (1:fs * seconds) ./ fs)'; zeros(1, fs * seconds)]
    stats = beta_shape_stats(signals, fs)
    @test all(isnan, (values[4] for values in stats))
    @test stats.beta_spread[1] > 14 && stats.beta_spread[3] < 1
    @test abs(stats.similarity_500[1]) < 0.08 && stats.similarity_500[2] > 0.3
    @test beta_shape_stats(signals, fs; threaded = false).similarity_1000[1:3] == stats.similarity_1000[1:3]

    # measured with the bursts if the fitness asks for it, not on every noise copy
    args = ["--bursts.method=threshold", "--fitness.stats=[\"duration\", \"duration_excess\", \"beta_spread\"]", "--fitness.weights=[1, 1, 1]"]
    options = burst_options_from_config(load_config(; use_local = false, args))
    @test options.shape_stats && !burst_options_from_config(load_config(; use_local = false)).shape_stats
    measured = burst_stats(signals[1:2, :], fs, merge(options, (; n_surrogates = 2)))
    @test measured.beta_spread == stats.beta_spread[1:2] && haskey(measured, :duration_excess) && !haskey(measured, :beta_spread_excess)
    dir = write_burst_stats(mktempdir(), measured)
    @test vec(readdlm(joinpath(dir, "pop_current_beta_spread.txt"))) ≈ measured.beta_spread
end

@testset "spectrum without simulating" begin
    p = with_gate_mode(() -> random_mass_model_parameters(MersenneTwister(4)), "off")
    # a stable node's linear spectrum is that of a simulation with weak noise
    found = nothing
    for seed in 1:40
        q = MassModelParameters(with_gate_mode(() -> random_mass_model_parameters(Xoshiro(seed)), "off"); σE = 0.002, σI = 0.002, σS = 0.002)
        points = find_fixed_points(q)
        length(points) == 1 && linear_spectrum(q, only(points), [20.0]) !== nothing || continue
        found = q
        break
    end
    signal = monte_carlo_loop((params = found,), 0.01, 1004.0:4.0:61000.0, (0.0, 61000.0), 4; seed = 1)
    f, powers = power_spectra(signal, 250.0; window_s = 1)
    band = 13 .<= f .<= 45
    simulated, linear = vec(mean(powers; dims = 1))[band], linear_spectrum(found, only(find_fixed_points(found)), f[band])
    @test cor(log.(simulated), log.(linear)) > 0.95
    @test only(beta_spread_and_share(found)).spread ≈ effective_bandwidth(f[band], linear) rtol = 0.05

    # the screen prefers nodes with the MEG's spread
    targets = [(spread = 16.0, scale = 1.0)]
    options = (stats = (:duration, :beta_spread), weights = (1.0, 2.0), e_beta_weight = 1.0, beta_share_target = 0.5)
    @test shape_penalty(found, []; options) == 0
    @test shape_penalty(found, [(spread = only(beta_spread_and_share(found)).spread, scale = 1.0)]; options) < 1 + 1e-9
    chromosomes = rand(MersenneTwister(2), 40, length(fitted_params()))
    kept = screen_design(chromosomes, 5; options, targets, io = devnull)
    penalty(genes) = shape_penalty(decode_params(genes), targets; options)
    @test penalty.(eachrow(kept)) == sort(penalty.(eachrow(chromosomes)))[1:5]

    # and its burst amplitude, which follows the share of beta in the 1-48 Hz power
    X = filtfilt(digitalfilter(Bandpass(1, 48), Butterworth(3); fs = 250.0), signal')'
    f, powers = power_spectra(Matrix(X), 250.0; window_s = 1)
    total = vec(mean(powers; dims = 1))
    share = sum(total[13 .<= f .<= 30]) / sum(total[1 .<= f .<= 48])
    amplitude = only(beta_spread_and_share(found)).amplitude
    @test amplitude ≈ AMPLITUDE_PER_ROOT_SHARE * sqrt(share) rtol = 0.15       # most of this node's power is near 48 Hz, where the filter cuts in
    with_power = (stats = (:beta_spread, :power), weights = (1.0, 2.0))
    target(a) = [(spread = 16.0, scale = 1.0, amplitude = a, amplitude_scale = 0.1)]
    @test shape_penalty(found, target(amplitude + 0.1); options = with_power) ≈ shape_penalty(found, target(amplitude); options = with_power) + 2
end

@testset "fitness of one node against several recordings" begin
    meg, model = mktempdir(), mktempdir()
    # recording 1 has regions of 100-140 ms, recording 2 of 240-280 (all long) except one
    writedlm(joinpath(meg, "real_data_burst_duration.txt"), [100.0 120 140; 200 240 280], ' ')
    writedlm(joinpath(meg, "real_data_beta_spread.txt"), [10.0 11 12; 5 15 17], ' ')
    writedlm(joinpath(model, "pop_current_burst_duration.txt"), [120.0 250 120 250 120 NaN], ' ')
    writedlm(joinpath(model, "pop_current_beta_spread.txt"), [11.0 14 11 14 11 14], ' ')
    options = (stats = (:duration, :beta_spread), weights = (1.0, 1.0), match = :typical, scale = :none)
    @test read_meg_stat(joinpath(meg, "real_data_beta_spread.txt"), 2; regions = :long) == [15.0, 17.0]
    @test_throws ArgumentError read_meg_stat(joinpath(meg, "real_data_beta_spread.txt"), 1; regions = :long)
    terms = fitness_terms(meg, model; options..., recordings = 2)
    @test terms.duration ≈ (0 + 10) / 2 && terms.beta_spread ≈ (0 + 1) / 2
    stats = (duration = [120.0, 250, 120, 250, 120, NaN], beta_spread = [11.0, 14, 11, 14, 11, 14])
    @test fitness_of_trials(meg_reference(meg; options..., recordings = 2), stats, 1:6) ≈ sum(terms)
    @test fitness_of_trials(meg_reference(meg; options..., recordings = 2), stats, [1, 3]) == Inf       # none of recording 2
    long = fitness_terms(meg, model; options..., recording = 2, regions = :long)
    @test long.duration ≈ 260 - 120 && long.beta_spread ≈ 16 - 12.5
    @test isempty(shape_targets(meg; options = (stats = (:duration,),)))
    @test [target.spread for target in shape_targets(meg; options = merge(options, (; recordings = 2)))] == [11, 15]
    p = with_gates(random_mass_model_parameters(Xoshiro(1)), [(0.1, 300), (0.2, 600)])
    report = shape_report(model, meg, p; options = merge(options, (; recordings = 2)))
    @test occursin("rec 2", report) && occursin("depth 0.2, 600.0 ms", report)
    @test shape_report(model, meg, p; options = (stats = (:duration,),)) == ""
end

@testset "settings of a fit with a gate" begin
    load(args...) = load_config(; use_local = false, args = collect(String, args))
    per_recording = "--gate.mode=per_recording"
    @test load()["gate"]["mode"] == "off" && fitness_options_from_config(load()).recordings == 1
    @test fitness_options_from_config(load(per_recording)).recordings == 3
    @test_throws ConfigError load(per_recording, "--fitness.recording=2")
    @test_throws ConfigError load(per_recording, "--gate.start_depth=[0.1, 0.2]")
    @test_throws ConfigError load(per_recording, "--early_stop.first_trials=2")
    @test_throws ConfigError load("--gate.start_depth=[0.9]")

    # a new fit gets the terms the gate needs; without a gate, or when told otherwise, nothing changes
    root = mktempdir()
    settings(args...) = carry_on_settings!(load("--search.out_dir=New", args...), "search.jl", root; args = collect(String, args))
    @test settings()["fitness"] == load()["fitness"]
    fitness = settings(per_recording)["fitness"]
    @test issubset(first.(GATE_FITNESS_STATS), fitness["stats"]) && length(fitness["weights"]) == length(fitness["stats"])
    @test fitness["near_hopf_weight"] == load()["fitness"]["near_hopf_weight"] && fitness["near_hopf_decay_rate"] == GATE_DECAY_RATE && fitness["match"] == "typical" && fitness["regions"] == "long"
    @test settings("--gate.mode=shared")["fitness"]["regions"] == "all"
    chosen = settings(per_recording, "--fitness.regions=all", "--fitness.near_hopf_decay_rate=5.0", "--fitness.stats=[\"duration\"]", "--fitness.weights=[1.0]")["fitness"]
    @test chosen["regions"] == "all" && chosen["near_hopf_decay_rate"] == 5 && chosen["stats"] == ["duration"]
    # a run from before the gate has none when it is carried on, and one with it keeps it
    mkpath(joinpath(root, "New"))
    write(joinpath(root, "New", "config_latest.toml"), "[genotype]\npopulations = 2\n[fitness]\nnear_hopf_weight = 1.0\n")
    @test settings()["gate"]["mode"] == "off"
    save_config_used(load(per_recording, "--gate.start_depth=[0.1]", "--fitness.near_hopf_weight=0.3"), joinpath(root, "New"))
    kept = settings()
    @test kept["gate"]["mode"] == "per_recording" && kept["gate"]["start_depth"] == [0.1] && kept["fitness"]["near_hopf_weight"] == 0.3

    # changing the node a search starts from
    @test parse_changes("ΔE=1.0, κSEE = 2") == [:ΔE => 1.0, :κSEE => 2.0] && isempty(parse_changes(""))
    @test_throws ConfigError load("--search.start=x.json", "--search.change=ΔE")
    @test_throws ConfigError load("--search.start=x.json", "--search.change=nothing=1")
    @test_throws ConfigError load("--search.change=ΔE=1")
    phenotype = random_phenotype()
    path = joinpath(root, "phenotype1.json")
    save_phenotype_json(phenotype, path)
    changed = decode_params(start_genes(path, "ΔE=0.9", root))
    @test changed.ΔE ≈ 0.9 && changed.κSII ≈ phenotype.params.κSII
    @test_throws ArgumentError start_genes(path, "ΔE=1.5", root)
end

@testset "thalamic input" begin
    p = with_gate_mode(() -> random_mass_model_parameters(MersenneTwister(4)), "off")
    driven = MassModelParameters(p; cT = 0.6)
    times = 1.0:1.0:400.0
    run(q) = run_mass_model(noisy_rest_state(q, Xoshiro(1)), 0.01, times, q, (0.0, 400.0); rng = Xoshiro(2))
    @test run(driven) != run(p)
    @test run(MassModelParameters(p; cT = 1e-9)) ≈ run(p) rtol = 1e-4    # the same noise in the node
    _, states = run_mass_model_states(noisy_rest_state(driven, Xoshiro(1)), 0.01, 400.0, driven; rng = Xoshiro(2))
    @test [mass_model_current(SVector{25,Float64}(states[k, :]), driven) for k in 2:401] == run(driven)

    # the input has mean 0 and SD cT, up to the spread between runs, and comes in brief bursts
    inputs = map(1:12) do seed
        thalamus = thalamic_input(MassModelParameters(p; cT = 0.5), 0.04, Xoshiro(seed))
        [next_input!(thalamus) for _ in 1:(63_000 * 25)][75_001:25:end]
    end
    @test abs(mean(mean.(inputs))) < 0.05
    @test mean(std.(inputs)) ≈ 0.5 rtol = 0.1
    @test mean(kurtosis.(inputs)) > 1

    # a gene of its own, alone and next to a gate; read back; an older node gets the start value
    n = with_gate_mode(() -> length(fitted_params()), "off")
    for (mode, n_gate) in (("off", 0), ("per_recording", 6))
        with_gate_mode(mode) do
            set_thalamus!("pair"; start_strength = 0.3)
            @test length(fitted_params()) == n + n_gate + 1 && last(fitted_params()) == :cT && PARAM_BOUNDS[:ΔE][2] == GATED_ΔE_MAX
            phenotype = from_chromosome_phenotype(rand(Xoshiro(1), n + n_gate + 1), 0)
            path = joinpath(mktempdir(), "phenotype1.json")
            save_phenotype_json(phenotype, path)
            @test chromosome_from_json(path, "") ≈ phenotype.chromosome && first(load_phenotype_parameters(path)) == phenotype.params
            @test vector_to_params(phenotype.param_vec) == phenotype.params
            @test vector_to_params([getfield(p, name) for name in ALL_PARAMS]).cT == 0.3
            set_thalamus!("off")
            @test decode_params(chromosome_from_json(path, "")).cT == 0
        end
    end
    @test_throws ArgumentError set_thalamus!("closed")
    three = Connectome(["a", "b", "c"], [0 1 1; 1 0 1; 1 1 0.0], fill(50.0, 3, 3) - 50I)
    @test_throws ArgumentError start_network(driven, three, NetworkSettings())
    load(args...) = load_config(; use_local = false, args = collect(String, args))
    fitness = carry_on_settings!(load("--thalamus.mode=pair"), "search.jl", mktempdir())["fitness"]
    @test "beta_spread" in fitness["stats"] && fitness["near_hopf_decay_rate"] == GATE_DECAY_RATE
    @test fitness["regions"] == "long" && fitness["match"] == "typical"
    @test_throws ConfigError load("--thalamus.start_strength=0")
end

@testset "thalamic input per recording" begin
    p = with_gate_mode(() -> random_mass_model_parameters(MersenneTwister(4)), "off")
    driven = with_strengths(p, [0.05, 0.2, 0.8])
    @test driven.cT ≈ 0.35 && params_of_trial(driven, 5) == MassModelParameters(p; cT = 0.2)
    at(q, trials) = monte_carlo_loop((; params = q), 0.01, 100.0:1.0:400.0, (0.0, 400.0), trials; seed = 1)
    @test at(driven, 3)[3, :] == at(MassModelParameters(p; cT = 0.8), 3)[3, :]
    @test fmt_slow_input(driven) == "strength 0.05, 0.2, 0.8" && fmt_slow_input(p) == "none"

    # a gene for each, alone and next to a gate per recording
    n = with_gate_mode(() -> length(fitted_params()), "off")
    for (mode, n_gate) in (("off", 0), ("per_recording", 6))
        with_gate_mode(mode) do
            set_thalamus!("per_recording"; start_strengths = [0.05, 0.1, 0.2])
            @test length(fitted_params()) == n + n_gate + 3 && last(fitted_params()) == :cT_3
            @test decode_param(:cT_1, 0.0) ≈ 0.01 && decode_param(:cT_1, 0.5) ≈ sqrt(0.01 * 1.5)
            phenotype = from_chromosome_phenotype(rand(Xoshiro(1), n + n_gate + 3), 0)
            path = joinpath(mktempdir(), "phenotype1.json")
            save_phenotype_json(phenotype, path)
            @test chromosome_from_json(path, "") ≈ phenotype.chromosome && first(load_phenotype_parameters(path)) == phenotype.params
            @test vector_to_params(phenotype.param_vec) == phenotype.params && length(phenotype.params.cTs) == 3
            # an older node gets the start values, one with a single strength that for all
            @test vector_to_params([getfield(p, name) for name in ALL_PARAMS]).cTs == (0.05, 0.1, 0.2)
            @test with_thalamus_of_fit(MassModelParameters(p; cT = 0.3)).cTs == (0.3, 0.3, 0.3)
            set_thalamus!("pair")
            @test thalamus_params() == (:cT,) && !haskey(PARAM_BOUNDS, :cT_1)
            single = decode_params(chromosome_from_json(path, ""))
            @test single.cT ≈ phenotype.params.cT && single.cTs == ()
            set_thalamus!("off")
            @test decode_params(chromosome_from_json(path, "")).cT == 0 && thalamus_params() == ()
        end
    end

    load(args...) = load_config(; use_local = false, args = collect(String, args))
    cfg = load("--thalamus.mode=per_recording", "--fitness.reference=groups")
    @test fitness_options_from_config(cfg).recordings == 3
    fitness = use_gate_fitness!(cfg)["fitness"]
    @test "similarity_1000" in fitness["stats"] && fitness["match"] == "typical" && fitness["regions"] == "all"
    @test_throws ConfigError load("--thalamus.mode=per_recording", "--fitness.recording=2")
    @test_throws ConfigError load("--thalamus.mode=per_recording", "--thalamus.start_strengths=[0.1, 0.2]")
    @test_throws ConfigError load("--thalamus.mode=per_recording", "--gate.mode=per_recording", "--gate.recordings=4")
end

@testset "loop from E back to the thalamus" begin
    p = with_gate_mode(() -> params_from_json(JSON3.read(read(joinpath(@__DIR__, "..", "config", "nodes", "three_populations.json"), String))), "off")
    one_way = MassModelParameters(p; ΔE = 1.0, cT = 0.2)
    closed = MassModelParameters(one_way; cL = 3.0)
    times = 1.0:1.0:400.0
    run(q) = run_mass_model(noisy_rest_state(q, Xoshiro(1)), 0.01, times, q, (0.0, 400.0); rng = Xoshiro(2))
    # strength 0 is the one-way pair, whatever the loop's other values; without thalamic input there is no loop
    @test run(MassModelParameters(one_way; rL = 1.0, dL = 20.0)) == run(one_way) != run(closed)
    @test run(MassModelParameters(closed; cT = 0.0)) == run(MassModelParameters(one_way; cT = 0.0))
    _, states = run_mass_model_states(noisy_rest_state(closed, Xoshiro(1)), 0.01, 400.0, closed; rng = Xoshiro(2))
    @test [mass_model_current(SVector{25,Float64}(states[k, :]), closed) for k in 2:401] == run(closed)

    # E's usual rate is that of the fixed point, and at it nothing goes back
    @test resting_rate_E(closed) ≈ only(find_fixed_points(closed))[1] rtol = 1e-3
    path = return_path(closed, 0.04)
    @test all(_ -> abs(returned_current!(path, path.usual_rate, 0.04)) < 1e-12, 1:2000)
    # twice the usual rate arrives after the delay, and settles at the loop's strength
    currents = [returned_current!(path, 2path.usual_rate, 0.04) for _ in 1:2000]
    @test findfirst(>(0), currents) * 0.04 ≈ closed.dL atol = 0.1
    @test last(currents) ≈ closed.cL rtol = 1e-3

    # strong loops call up volleys of the thalamic cells that are shorter than the pair's step: they must not end in infinity
    strong = (; params = MassModelParameters(one_way; cT = 1.0, cL = 8.0, dL = 37.8, rL = 3.76))
    @test all(isfinite, monte_carlo_loop(strong, 0.02, 2.0:2.0:10_000.0, (0.0, 10_000.0), 8; seed = 7))
    # steps are cut only in volleys
    rate_of_growth(voltage) = longest_step(setindex(THALAMIC_REST, voltage, 2), THALAMIC_PAIR)
    @test rate_of_growth(-1.0) > THALAMIC_STEP_MS > rate_of_growth(100.0) > 0

    # a beta rhythm in E's rate with an unchanged mean makes the relay cells fire more, the more the stronger it is
    relay_rate(amplitude) = begin
        thalamus = thalamic_input(closed, 0.04, Xoshiro(3))
        usual = resting_rate_E(closed)
        mean(1:750_000) do step
            next_input!(thalamus, usual * (1 + amplitude * sin(2π * 18 * step * 0.04e-3)))
            thalamus.state[1]
        end
    end
    @test relay_rate(0.0) < relay_rate(0.15) < relay_rate(0.3)

    # other time constants have a mean and SD of their own, so that the input is still in SDs from its mean
    slower = MassModelParameters(one_way; τsT = 10.0)
    @test relay_rate_of(one_way) == THALAMIC_RATE && relay_rate_of(slower) === relay_rate_of(slower)
    @test relay_rate_of(slower).mean ≈ THALAMIC_RATE.mean rtol = 0.1
    @test relay_rate_of(slower).sd < 0.9 * THALAMIC_RATE.sd

    # the genes of a fit, saved and read back
    n = with_gate_mode(() -> length(fitted_params()), "off")
    for (mode, n_gate) in (("off", 0), ("per_recording", 6))
        with_gate_mode(mode) do
            set_thalamus!("loop"; start_strengths = [0.2], start_loops = [0.0, 1.0, 2.0])
            @test fitted_params()[(end - 8):end] == [:cT, :rL, :dL, :τsT, :τhT, :τAT, :cL_1, :cL_2, :cL_3]
            @test length(fitted_params()) == n + n_gate + 9
            @test decode_param(:cL_1, 0.0) == 0 && decode_param(:cL_3, 1.0) == 8       # none at all is possible
            @test decode_param(:cT, 0.0) ≈ 0.01 && decode_param(:τhT, 0.5) ≈ sqrt(80 * 350)
            @test all(name -> decode_param(name, encode_param(name, start_strength(name))) ≈ start_strength(name), thalamus_params())
            phenotype = from_chromosome_phenotype(rand(Xoshiro(1), n + n_gate + 9), 0)
            file = joinpath(mktempdir(), "phenotype1.json")
            save_phenotype_json(phenotype, file)
            @test chromosome_from_json(file, "") ≈ phenotype.chromosome && first(load_phenotype_parameters(file)) == phenotype.params
            @test vector_to_params(phenotype.param_vec) == phenotype.params && length(phenotype.params.cLs) == 3
            @test params_of_trial(phenotype.params, 2).cL == phenotype.params.cLs[2]
            # nodes from other fits: the start values, but their own strength of the input
            old = with_thalamus_of_fit(with_strengths(p, [0.1, 0.3]))
            @test old.cT ≈ 0.2 && old.cTs == () && old.cLs == (0.0, 1.0, 2.0) && old.τsT == THALAMIC_LOOP_START.τsT
            # a shorter longest round trip: the gene stays below it, and so does a node that starts with a longer one
            set_thalamus!("loop"; max_round_trip = 20)
            @test PARAM_BOUNDS[:dL] == (10.0, 20.0) && with_thalamus_of_fit(MassModelParameters(p; cT = 0.1, cL = 1.0, dL = 38.0)).dL == 20
            @test with_thalamus_of_fit(MassModelParameters(p; cT = 0.1, cL = 1.0, dL = 14.0)).dL == 14
            @test start_strength(:dL) == 15 && 0 <= encode_param(:dL, start_strength(:dL)) <= 1
            # and back
            set_thalamus!("per_recording")
            back = decode_params(chromosome_from_json(file, ""))
            @test back.cL == 0 && back.cLs == () && back.τsT == DEFAULT_THALAMIC_LOOP.τsT && all(≈(phenotype.params.cT), back.cTs)
        end
    end
    @test occursin("loop 1.0, 2.0 (", fmt_slow_input(with_loops(one_way, [1.0, 2.0])))

    load(args...) = load_config(; use_local = false, args = collect(String, args))
    cfg = load("--thalamus.mode=loop", "--fitness.reference=groups", "--thalamus.start_loops=[1, 2, 3]")
    @test fitness_options_from_config(cfg).recordings == 3
    @test "beta_spread" in use_gate_fitness!(cfg)["fitness"]["stats"]
    @test_throws ConfigError load("--thalamus.mode=loop", "--thalamus.start_loops=[1, 2]")
    @test_throws ConfigError load("--thalamus.mode=loop", "--thalamus.start_loops=[9]")
    @test_throws ConfigError load("--thalamus.mode=loop", "--thalamus.start_strengths=[0.1, 0.1, 0.1]")
    @test_throws ConfigError load("--thalamus.mode=loop", "--gate.mode=per_recording", "--gate.recordings=4")
end

@testset "a search as large as another one" begin
    load(args...) = load_config(; use_local = false, args = collect(String, args))
    root = mktempdir()
    mkpath(joinpath(root, "Old", "Sweep"))
    old = load("--search.n_sweep=77", "--sweep.num_trials=30", "--cmaes.num_generations=45", "--gate.mode=per_recording")
    foreach(folder -> save_config_used(old, joinpath(root, folder)), ("Old", "Old/CMAES_1", "Alone"))
    size_of(cfg) = (cfg["search"]["n_sweep"], cfg["sweep"]["num_trials"], cfg["cmaes"]["num_generations"])
    args = ["--search.settings_from=Old/CMAES_1", "--cmaes.num_generations=50", "--gate.mode=off", "--thalamus.mode=per_recording", "--search.out_dir=New"]
    new = carry_on_settings!(load(args...), "search.jl", root; args)
    @test size_of(new) == (77, 30, 50)
    @test new["gate"]["mode"] == "off" && new["thalamus"]["mode"] == "per_recording"
    # carried on it stays as large, also with a shorter command
    save_config_used(new, joinpath(root, "New")); mkpath(joinpath(root, "New", "Sweep"))
    again = ["--search.out_dir=New"]
    carried_on = carry_on_settings!(load(again...), "search.jl", root; args = again)
    @test size_of(carried_on) == (77, 30, 50) && carried_on["thalamus"]["mode"] == "per_recording"
    # settings from a CMA-ES run that is not part of a search say nothing about the size
    alone = ["--search.settings_from=Alone", "--search.out_dir=Other"]
    @test size_of(carry_on_settings!(load(alone...), "search.jl", root; args = alone)) == size_of(load())
end

@testset "least noise into each population" begin
    before = copy(PARAM_BOUNDS)
    @test set_min_noise!(0.02) == 0.02
    @test all(name -> !haskey(PARAM_BOUNDS, name) || PARAM_BOUNDS[name] == (0.02, 0.1), (:σE, :σI, :σS))
    @test decode_param(:σE, 0.0) ≈ 0.02
    merge!(PARAM_BOUNDS, before)
end
