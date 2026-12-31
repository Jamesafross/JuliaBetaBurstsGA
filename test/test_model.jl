# Tests of the neural mass model, its parameters and the fitness terms read from the node itself. Run by runtests.jl.

@testset "parameter coding" begin
    rng = MersenneTwister(2)
    p = random_mass_model_parameters(rng)
    for name in GA_PARAM_ORDER
        lo, hi = PARAM_BOUNDS[name]
        @test lo <= getfield(p, name) <= hi
    end
    x = encode_params(p)
    @test all(0 .<= x .<= 1)
    p2 = decode_params(x)
    @test params_to_vector(p2) ≈ params_to_vector(p)
    @test params_to_vector(vector_to_params(params_to_vector(p))) == params_to_vector(p)
end

@testset "log10 parameter coding" begin
    @test Set(DEFAULT_LOG_SCALED) == LOG_SCALED
    lo, hi = PARAM_BOUNDS[:σE]
    # half-way along the gene is the geometric mean for a log-coded parameter
    @test decode_param(:σE, 0.5) ≈ sqrt(lo * hi)
    @test encode_param(:σE, sqrt(lo * hi)) ≈ 0.5
    @test decode_param(:σE, 0.0) ≈ lo && decode_param(:σE, 1.0) ≈ hi
    # equal gene steps are equal ratios
    @test decode_param(:αEE, 0.2) / decode_param(:αEE, 0.1) ≈ decode_param(:αEE, 0.9) / decode_param(:αEE, 0.8)
    # linear parameters are unchanged
    lo2, hi2 = PARAM_BOUNDS[:τxE]
    @test decode_param(:τxE, 0.5) ≈ (lo2 + hi2) / 2
    # random phenotypes are still drawn uniformly between the bounds
    ps = [random_mass_model_parameters(MersenneTwister(i)) for i in 1:2000]
    @test 0.4 < count(p -> p.σE < (lo + hi) / 2, ps) / 2000 < 0.6
    # switchable, and checked
    p = random_mass_model_parameters(MersenneTwister(9))
    try
        set_log_scaled!(String[])
        @test decode_param(:σE, 0.5) ≈ (lo + hi) / 2
        @test params_to_vector(decode_params(encode_params(p))) ≈ params_to_vector(p)
        set_log_scaled!(["σE"])
        @test is_log_scaled(:σE) && !is_log_scaled(:σI)
        @test_throws ArgumentError set_log_scaled!(["κSEE"])   # lower bound 0
        @test_throws ArgumentError set_log_scaled!(["nope"])
    finally
        set_log_scaled!(DEFAULT_LOG_SCALED)
    end
    # a generation saved with another coding keeps its parameter values
    gen_dir = mktempdir()
    ph = random_phenotype(); ph.fitness_history = [1.0]
    try
        set_log_scaled!(String[])
        ph_lin = from_chromosome_phenotype(encode_params(ph.params), 0)
        mkpath(joinpath(gen_dir, "Phenotype1"))
        save_phenotype_json(ph_lin, joinpath(gen_dir, "Phenotype1", "phenotype1.json"))
    finally
        set_log_scaled!(DEFAULT_LOG_SCALED)
    end
    back = only(make_population_from_data(gen_dir, 1))
    @test back.param_vec ≈ ph.param_vec
    @test back.chromosome ≈ ph.chromosome
    # config
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    @test Set(Symbol.(cfg["genotype"]["log_scale"])) == Set(DEFAULT_LOG_SCALED)
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false,
                                         args = ["--genotype.log_scale=[\"κSEE\"]"])
    @test load_config(GA_CONFIG_DIR; use_local = false,
                      args = ["--genotype.log_scale=[]"])["genotype"]["log_scale"] == String[]
    # MEG reference files: a clear error when one is missing
    d = mktempdir()
    @test_throws ArgumentError check_meg_reference(d)
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        write(joinpath(d, "real_data_$suffix.txt"), "1 2 3\n")
    end
    @test check_meg_reference(d) === nothing
    @test_throws ArgumentError check_meg_reference(d; stats = (:duration, :interval))
    rm(joinpath(d, "real_data_burst_power.txt"))
    @test occursin("real_data_burst_power.txt", sprint(showerror, try check_meg_reference(d) catch e; e end))
    # config.local.toml in the project folder: its keys win, the rest is kept
    d = mktempdir()
    ga_dir = joinpath(d, "config", "ga")
    mkpath(dirname(ga_dir))
    cp(GA_CONFIG_DIR, ga_dir)
    @test local_config_path(ga_dir) == joinpath(d, "config.local.toml")
    @test local_config_path(joinpath(d, "config", "network")) == joinpath(d, "network.local.toml")
    @test local_config_path(joinpath(d, "saved.toml")) == joinpath(d, "saved.local.toml")
    write(joinpath(d, "config.local.toml"), "[email]\nto = \"me@example.com\"\n[ga]\nnum_generations = 7\n")
    tracked = load_config(ga_dir; use_local = false)
    merged = load_config(ga_dir)
    @test merged["email"]["to"] == "me@example.com" && merged["ga"]["num_generations"] == 7
    @test merged["ga"]["population_size"] == tracked["ga"]["population_size"]
    @test merged["email"]["smtp_url"] == tracked["email"]["smtp_url"]
    @test load_config(ga_dir; args = ["--ga.num_generations=9"])["ga"]["num_generations"] == 9
    write(joinpath(d, "config.local.toml"), "[ga]\nnum_generationz = 7\n")
    @test_throws ConfigError load_config(ga_dir)   # typos still caught
    # a folder of settings is the same as one file holding every section
    one_file = joinpath(d, "all_settings.toml")
    open(io -> TOML.print(io, read_config_files(GA_CONFIG_DIR)), one_file, "w")
    @test load_config(one_file; use_local = false) == tracked
    # a section in two files of the folder is refused
    write(joinpath(ga_dir, "zz_extra.toml"), "[ga]\nnum_generations = 3\n")
    @test_throws ConfigError load_config(ga_dir; use_local = false)
end

@testset "third population" begin
    @test load_config(; use_local = false)["genotype"]["populations"] == 3
    @test_throws ConfigError load_config(; use_local = false, args = ["--genotype.populations=4"])
    two_populations, three = ["--genotype.populations=2"], ["--genotype.populations=3"]
    @test load_config(; use_local = false, args = three)["genotype"]["populations"] == 3
    @test_throws ConfigError load_config(; use_local = false, args = [two_populations; "--sweep.vary=[\"τS\"]"])
    @test load_config(; use_local = false, args = [three; "--sweep.vary=[\"τS\"]"])["sweep"]["vary"] == ["τS"]
    @test TWO_POPULATION_BOUNDS == PARAM_BOUNDS
    @test isempty(intersect(GA_PARAM_ORDER, THIRD_POPULATION_PARAMS))
    @test Set(fieldnames(MassModelParameters)) == Set((GA_PARAM_ORDER..., THIRD_POPULATION_PARAMS..., :dG, :τG, :gates, :cT, :cTs, :cB, :kD, :cL, keys(DEFAULT_THALAMIC_LOOP)..., :cLs))
    # each population keeps its own time scale: I's membrane is the fastest, and I's synapses beat all of S's
    bounds = THREE_POPULATION_BOUNDS
    @test bounds[:τI][2] <= min(bounds[:τE][1], bounds[:τS][1])
    @test bounds[:αS][2] < min(bounds[:αEI][1], bounds[:αII][1])
    @test bounds[:αS][2] < min(bounds[:αEE][1], bounds[:αIE][1], bounds[:αSE][1], bounds[:αIS][1])
    two = random_mass_model_parameters(MersenneTwister(3))
    @test !has_third_population(two) && number_of_states(two) == 14 && state_names(two) == MASS_MODEL_STATE_NAMES
    @test_throws ArgumentError set_populations!(1)
    dir = mktempdir()
    try
        set_populations!(3)
        @test length(param_order()) == 39 && fmt_populations() == "E, I and S (slow inhibition)"
        @test length(fitted_params()) == 39 && allunique(fitted_params())
        @test is_log_scaled(:αS) && !is_log_scaled(:κSES)
        phenotype = random_phenotype(; options = (;))
        p = phenotype.params
        @test has_third_population(p) && number_of_states(p) == 25 && length(state_names(p)) == 25
        @test all(PARAM_BOUNDS[name][1] <= getfield(p, name) <= PARAM_BOUNDS[name][2] for name in param_order())
        @test params_to_vector(decode_params(phenotype.chromosome)) ≈ phenotype.param_vec
        @test params_to_vector(vector_to_params(phenotype.param_vec)) == phenotype.param_vec
        # values from a two-population run do not fit
        @test_throws ArgumentError vector_to_params(params_to_vector(two)[1:25])
        set_gap_junctions!("inhibitory")
        @test length(fitted_params()) == 37 && fmt_gap_junctions() == "I-I, S-S"
        set_gap_junctions!("all")

        # a sweep can be centred on a run folder: its latest generation's best node
        phenotype.fitness_history = [1.0]
        path = joinpath(dir, "run", "generations", "Gen1", "Phenotype1", "phenotype1.json")
        mkpath(dirname(path))
        save_phenotype_json(phenotype, path)
        write(joinpath(dir, "run", "generations", "Gen1", "gen_info.json"), "{}")
        write(joinpath(dir, "run", "config_latest.toml"), "")
        @test sweep_center(joinpath(dir, "run")) ≈ phenotype.chromosome
        @test run_folder_of(path) == joinpath(dir, "run") && run_folder_of(dir) === nothing
        set_populations!(2)
        @test_throws ArgumentError sweep_center(path)
        # S's parameters can be varied around a run that has S, though the config itself says two populations
        around_run = load_config(; use_local = false, args = ["--sweep.center=$(joinpath(dir, "run"))", "--sweep.vary=[\"κSSE\"]"])
        @test_throws ArgumentError sweep_settings_from_config(merge(around_run, Dict("sweep" => merge(around_run["sweep"], Dict("center" => "")))); project_root = dir)
        set_populations!(3)
        @test count(sweep_settings_from_config(around_run; project_root = dir).vary) == 1
        # a table of regional parameters with S's is not read into a network without S
        table = joinpath(dir, "regions.csv")
        write(table, "region,κSSE,duration\na,5.0,200\nb,6.0,210\n")
        @test [q.κSSE for q in regional_parameters(p, 2, HeterogeneitySettings(region_file = table))] == [5.0, 6.0]
        set_populations!(2)
        @test_throws ErrorException regional_parameters(two, 2, HeterogeneitySettings(region_file = table))
        set_populations!(3)

        # the equations, written out with every conductance by its own name
        rng = MersenneTwister(5)
        u = randn(rng, 25)
        du = mass_model_drift(SVector{25}(u), p)
        rE, rI, vE, vI = u[1:4]
        rS, vS, pSE, gSE, pS, gS, xS, pSI, gSI, pIS, gIS = u[15:25]
        base = zeros(14)
        reference_f!(base, u[1:14], p, 0.0)
        expected = [base; (-gSE * rS - gSI * rS - p.κVSS * rS + 2rS * vS + p.ΔS / (p.τS * π)) / p.τS;
                    (gSE * (p.VsynSE - vS) + gSI * (p.VsynII - vS) - (π * p.τS * rS)^2 + vS^2 + p.η_0S + xS) / p.τS;
                    p.αSE * (p.κSSE * rE - pSE); p.αSE * (pSE - gSE); p.αS * (rS - pS); p.αS * (pS - gS); -xS / p.τxS;
                    p.αII * (p.κSSI * rI - pSI); p.αII * (pSI - gSI); p.αIS * (rS - pIS); p.αIS * (pIS - gIS)]
        expected[1] -= p.κSES * gS * rE / p.τE
        expected[2] -= p.κSIS * gIS * rI / p.τI
        expected[3] += (p.κSES * gS * (p.VsynEI - vE)) / p.τE
        expected[4] += p.κSIS * gIS * (p.VsynII - vI) / p.τI
        @test du ≈ expected
        onto_E = u[6] * (p.VsynEE - vE) + (u[10] + p.κSES * gS) * (p.VsynEI - vE)
        onto_I = u[8] * (p.VsynIE - vI) + (u[12] + p.κSIS * gIS) * (p.VsynII - vI)
        @test mass_model_current(SVector{25}(u), p) ≈ onto_E + (OUTPUT_CURRENTS[] === :all ? onto_I : 0)

        # without S's effect on E and I, they do exactly what the two-population node does, noise apart
        changed(; kwargs...) = MassModelParameters(; (k => getfield(p, k) for k in param_order())..., kwargs...)
        quiet = (σE = 0.0, σI = 0.0, σS = 0.0)
        cut, none = changed(; quiet..., κSES = 0.0, κSIS = 0.0), changed(; quiet..., κSES = 0.0, κSIS = 0.0, κSSE = 0.0)
        @test number_of_states(cut) == 25 && number_of_states(none) == 14
        times = collect(1.0:1.0:200.0)
        @test isequal(run_mass_model(zeros(25), 0.01, times, cut, (0.0, 200.0)), run_mass_model(zeros(14), 0.01, times, none, (0.0, 200.0)))
        @test_throws ArgumentError run_mass_model(zeros(14), 0.01, times, p, (0.0, 200.0))
        start = noisy_rest_state(p, MersenneTwister(1))
        _, states = run_mass_model_states(start, 0.01, 200.0, p; rng = MersenneTwister(2))
        output = run_mass_model(start, 0.01, times, p, (0.0, 200.0); rng = MersenneTwister(2))
        @test size(states) == (201, 25)
        @test isequal([mass_model_current(SVector{25,Float64}(states[k, :]), p) for k in 2:201], output) || any(isnan, output)
        @test isequal(monte_carlo_loop(phenotype, 0.01, times, (0.0, 200.0), 2; seed = 3),
                      monte_carlo_loop(phenotype, 0.01, times, (0.0, 200.0), 2; seed = 3))

        # fixed points really are fixed, and the slowest oscillation is a finite one
        points = reduce(vcat, [find_fixed_points(random_mass_model_parameters(MersenneTwister(k))) for k in 1:3])
        @test !isempty(points) && all(length(z) == 6 && all(>(0), z[SVector(1, 2, 5)]) for z in points)
        for z in find_fixed_points(p)
            @test maximum(abs, mass_model_drift(settled_state(z, p), p)) < 1e-6
        end
        @test 0 <= near_hopf_penalty(p) <= WORST_NEAR_HOPF_PENALTY

        # inhibition from I and gap junctions between S cells each quieten S, and only S if it is not connected back
        lone(; kwargs...) = changed(; quiet..., κSES = 0.0, κSIS = 0.0, kwargs...)
        rates_of(q) = vec(mean(run_mass_model_states(zeros(25), 0.01, 500.0, q)[2][251:end, [1, 2, 15]]; dims = 1))
        node, _ = load_phenotype_parameters(joinpath(@__DIR__, "..", "config", "nodes", "three_populations.json"))
        @test node.κSSI == 0 && node.κVSS == 0 && node.αIS == node.αS       # saved before they existed
        p_random, p = p, node
        plain = rates_of(lone())
        for with in (lone(κSSI = 5.0), lone(κVSS = 0.5))
            @test rates_of(with)[1:2] == plain[1:2] && 0 < rates_of(with)[3] < 0.99 * plain[3]
            @test all(z -> maximum(abs, mass_model_drift(settled_state(z, with), with)) < 1e-6, find_fixed_points(with))
        end
        p = p_random

        # runs from before those two: held at 0, they have no gene, and the saved values still fit
        old_values = params_to_vector(node)[1:36]
        @test vector_to_params(old_values) == node && vector_to_params([params_to_vector(node); 0; 0]) == node && vector_to_params(params_to_vector(p)) == p
        set_slow_inputs!("excitatory"); set_gap_junctions!("inhibitory")
        @test length(fitted_params()) == 34 && fmt_gap_junctions() == "I-I"
        @test params_to_vector(decode_params(encode_params(node))) ≈ params_to_vector(node)
        @test PARAM_BOUNDS[:κSSE] == (0.0, 20.0)
        old_draw = drawn_phenotype(0).params
        @test old_draw.κSSI == 0 && old_draw.κVSS == 0 && old_draw.αIS == old_draw.αS && old_draw.κVII > 0
        set_slow_inputs!("all"); set_gap_junctions!("all")
        @test length(fitted_params()) == 39 && isempty(TIED_PARAMS)
        @test PARAM_BOUNDS == merge(TWO_POPULATION_BOUNDS, THREE_POPULATION_BOUNDS) && PARAM_BOUNDS[:κSSE][1] > 0 && PARAM_BOUNDS[:κSSI][1] == 0
        @test_throws ArgumentError set_slow_inputs!("some")

        # nodes of 29 Dec 2026 that adapt, which the model no longer does
        @test_throws ArgumentError vector_to_params([params_to_vector(node); 50; 80])

        # saved and read back
        phenotype.fitness_history = [1.0]
        mkpath(joinpath(dir, "Phenotype1"))
        path = joinpath(dir, "Phenotype1", "phenotype1.json")
        save_phenotype_json(phenotype, path)
        @test only(make_population_from_data(dir, 1)).param_vec ≈ phenotype.param_vec
        @test first(load_phenotype_parameters(path)) == p
        fit_of_S = Dict("fit" => Dict("regional_parameters" => ["κSES"]))
        @test check_parameter_names(fit_of_S, param_order()) === nothing
        @test_throws ErrorException check_parameter_names(fit_of_S, GA_PARAM_ORDER)
        set_populations!(2)
        @test_throws ArgumentError make_population_from_data(dir, 1)
    finally
        set_gap_junctions!("all")
        set_slow_inputs!("all")
        set_populations!(2)
    end
    @test length(fitted_params()) == 25 && PARAM_BOUNDS == TWO_POPULATION_BOUNDS
    @test first(load_phenotype_parameters(joinpath(@__DIR__, "..", "dynamics", "example_phenotype.json"))).κSSE == 0
    # a run that is carried on keeps its number
    run_dir = mktempdir()
    kept(args = String[]) = keep_settings_of_run!(load_config(; use_local = false, args), run_dir; args)["genotype"]["populations"]
    @test kept() == 3 && kept(two_populations) == 2
    write(joinpath(run_dir, "config_latest.toml"), "[genotype]\npopulations = 3\n")
    @test kept() == 3 && kept(three) == 3
    @test_throws ArgumentError kept(["--genotype.populations=2"])
    # and what S receives: only excitation if it started before there was more, unless told otherwise
    slow(dir, args = String[]) = keep_settings_of_run!(load_config(; use_local = false, args), dir; args)["genotype"]["slow_inputs"]
    @test slow(mktempdir()) == "all" && slow(run_dir) == "excitatory" && slow(run_dir, ["--genotype.slow_inputs=all"]) == "all"
    new_run = mktempdir()
    save_config_used(load_config(; use_local = false, args = three), new_run)
    @test slow(new_run) == "all"
    @test_throws ConfigError load_config(; use_local = false, args = [three; "--genotype.slow_inputs=excitatory"; "--sweep.vary=[\"κVSS\"]"])
    write(joinpath(run_dir, "config_latest.toml"), "[genotype]\ngap_junctions = \"all\"\n")
    @test kept() == 2
    @test_throws ArgumentError kept(three)
end

@testset "inhibitory gap junctions only" begin
    @test load_config(; use_local = false)["genotype"]["gap_junctions"] == "inhibitory"
    @test_throws Exception load_config(; use_local = false, args = ["--genotype.gap_junctions=some"])
    inhibitory = ["--genotype.gap_junctions=inhibitory"]
    @test_throws Exception load_config(; use_local = false, args = [inhibitory; "--sweep.vary=[\"κVEE\"]"])
    old_fit = random_phenotype()                 # fitted with every gap junction
    @test length(old_fit.chromosome) == 25
    try
        set_gap_junctions!("inhibitory")
        @test length(fitted_params()) == 23 && :κVII in fitted_params()
        no_gaps(ph) = ph.params.κVEE == 0 && ph.params.κVEI == 0
        parents = [random_phenotype() for _ in 1:4]
        @test all(ph -> no_gaps(ph) && length(ph.chromosome) == 23, parents)
        @test allunique(ph.params.κVII for ph in parents)
        children = make_children(parents, 10, 1; mutation_rate = 0.5, mutation_strength = 0.3)
        @test all(no_gaps, children) && all(no_gaps, local_random_phenotypes(5, parents, parents; spread = 0.2, birth_gen = 1))
        @test params_to_vector(decode_params(parents[1].chromosome)) ≈ parents[1].param_vec
        # an older fit loses its E-E and E-I gap junctions and keeps the rest
        without = decode_params(encode_params(old_fit.params))
        @test without.κVEE == 0 && without.κVEI == 0 && without.κVII ≈ old_fit.params.κVII && without.τI ≈ old_fit.params.τI
        @test fmt_gap_junctions() == "I-I"
    finally
        set_gap_junctions!("all")
    end
    @test length(fitted_params()) == 25 && fmt_gap_junctions() == "E-E, E-I, I-I"

    # a run that is carried on keeps its choice; one older than the setting has them all
    run_dir = mktempdir()
    kept(args = String[]) = keep_settings_of_run!(load_config(; use_local = false, args), run_dir; args)["genotype"]["gap_junctions"]
    @test kept(inhibitory) == "inhibitory"       # a new run
    save_config_used(load_config(; use_local = false, args = inhibitory), run_dir)
    @test kept() == "inhibitory" && kept(["--genotype.gap_junctions=all"]) == "all"
    write(joinpath(run_dir, "config_latest.toml"), "[genotype]\nlog_scale = []\n")
    @test kept() == "all"
end

@testset "mass model" begin
    rng = MersenneTwister(7)
    p = random_mass_model_parameters(rng)
    # the drift matches the original in-place model equations
    for _ in 1:20
        u = randn(rng, 14)
        du = zeros(14)
        reference_f!(du, u, p, 0.0)
        @test mass_model_drift(SVector{14}(u), p) ≈ du
    end
    # Euler-Maruyama matches a plain reference loop draw for draw
    dt, tr, tspan = 0.01, collect(10.0:10.0:500.0), (0.0, 500.0)
    u0 = [zeros(12); 0.3; -0.2]
    got = run_mass_model(u0, dt, tr, p, tspan; rng = MersenneTwister(8))
    r = MersenneTwister(8)
    u = copy(u0); du = zeros(14); ref = Float64[]
    for n in 1:round(Int, 500 / dt)
        reference_f!(du, u, p, 0.0)
        u .+= dt .* du
        u[13] += p.σE * sqrt(dt) * randn(r)
        u[14] += p.σI * sqrt(dt) * randn(r)
        n % 1000 == 0 && push!(ref, u[6] * (p.VsynEE - u[3]) + u[10] * (p.VsynEI - u[3]) +
                                    u[8] * (p.VsynIE - u[4]) + u[12] * (p.VsynII - u[4]))
    end
    @test got ≈ ref nans = true
    @test_throws ArgumentError run_mass_model(u0, dt, [10.005], p, tspan)
    # keeping every state variable gives the same trajectory, draw for draw
    times, states = run_mass_model_states(u0, dt, 500.0, p; sample_every_ms = 10.0, rng = MersenneTwister(8))
    @test times == collect(0.0:10.0:500.0) && size(states) == (51, 14)
    @test [mass_model_current(SVector{14,Float64}(states[k, :]), p) for k in 2:51] ≈ ref nans = true
    @test_throws ArgumentError run_mass_model_states(u0, dt, 500.0, p; sample_every_ms = 0.005)
    # output_currents = "excitatory": only the currents onto E
    u_test = SVector{14,Float64}(0.1, 0.2, -0.5, 0.3, 0, 0.4, 0, 0.6, 0, 0.7, 0, 0.8, 0, 0)
    both = mass_model_current(u_test, p)
    set_output_currents!("excitatory")
    onto_E = mass_model_current(u_test, p)
    set_output_currents!("all")
    @test onto_E ≈ 0.4 * (p.VsynEE + 0.5) + 0.7 * (p.VsynEI + 0.5)
    @test both ≈ onto_E + 0.6 * (p.VsynIE - 0.3) + 0.8 * (p.VsynII - 0.3)
    @test mass_model_current(u_test, p) == both
    @test_throws ArgumentError set_output_currents!("inhibitory")
    # a blow-up gives NaNs rather than an error
    bad = MassModelParameters(; (k => getfield(p, k) for k in GA_PARAM_ORDER)..., η_0E = 1e6)
    @test all(isnan, run_mass_model(u0, dt, tr, bad, tspan))
    X = monte_carlo_loop((params = p,), dt, tr, tspan, 3)
    @test size(X) == (3, length(tr))
    # common random numbers: the same seed gives the same draws, per trial
    A = monte_carlo_loop((params = p,), dt, tr, tspan, 4; seed = 11)
    @test A == monte_carlo_loop((params = p,), dt, tr, tspan, 4; seed = 11)
    @test A[1:2, :] == monte_carlo_loop((params = p,), dt, tr, tspan, 2; seed = 11)
    @test A[3:4, :] == monte_carlo_loop((params = p,), dt, tr, tspan, 2; seed = 11, first_trial = 3)
    @test A != monte_carlo_loop((params = p,), dt, tr, tspan, 4; seed = 12)
    @test A[1, :] != A[2, :]
    @test generation_seed(1, 3) == generation_seed(1, 3) != generation_seed(1, 4)
end

@testset "output filter" begin
    fs = 500
    t = (0:(60 * fs - 1)) ./ fs
    beta, drift, gamma = sin.(2pi * 20 .* t), 3 .* sin.(2pi * 0.1 .* t), sin.(2pi * 90 .* t)
    signals = permutedims([beta .+ drift .+ gamma .+ 50 fill(NaN, length(t))])
    @test filter_output!(copy(signals), fs)[1, :] == signals[1, :]              # off by default
    try
        set_output_band!([1, 48])
        filtered = filter_output!(copy(signals), fs)
        middle = (5 * fs):(55 * fs)
        @test maximum(abs, filtered[1, middle] .- beta[middle]) < 0.05          # drift, gamma and offset gone, no time shift
        @test all(isnan, filtered[2, :])                                        # a blown-up trial stays recognisable
        @test_throws ArgumentError filter_output!(copy(signals), 90)

        # the GA's trials and the network's regions are filtered, the E-beta ratio is measured before it
        phenotype = random_phenotype(birth_gen = 0)
        phenotype.params = first(load_phenotype_parameters(joinpath(@__DIR__, "..", "dynamics", "example_phenotype.json")))
        solver = SolverParameters(0.01, (0.0, 5000.0), collect(1002.0:2.0:5000.0), 2)
        connectome = Connectome(["A", "B"], [0.0 1.0; 1.0 0.0], [0.0 50.0; 50.0 0.0])
        network() = simulate_network(phenotype.params, connectome,
                                     NetworkSettings(duration_ms = 2000.0, buffer_ms = 100.0, sampling_rate = 500.0); seed = 1)
        signal, e_beta = simulate_trials(phenotype, solver, 1:2; seed = 3)
        regions = network()
        set_output_band!([])
        raw_signal, raw_e_beta = simulate_trials(phenotype, solver, 1:2; seed = 3)
        raw_regions = network()
        set_output_band!([1, 48])
        @test signal == filter_output!(raw_signal, 500) && e_beta == raw_e_beta
        @test regions == filter_output!(raw_regions, 500)
    finally
        set_output_band!([])
    end
    @test_throws ArgumentError set_output_band!([48, 1])
end

@testset "E-beta term" begin
    fs = 500.0
    t = collect(0:1 / fs:20)
    rng = MersenneTwister(5)
    beta = sin.(2π * 20 .* t)
    slow = cumsum(randn(rng, length(t))) ./ 50          # random walk: power at low frequencies
    @test band_power_fraction(beta, fs, (13.0, 30.0)) > 0.95
    @test band_power_fraction(slow, fs, (13.0, 30.0)) < 0.05
    @test isnan(band_power_fraction(fill(2.0, length(t)), fs, (13.0, 30.0)))
    output = beta .+ 0.1 .* randn(rng, length(t))
    @test e_beta_ratio(beta .+ 0.01 .* slow, output, fs, (13.0, 30.0)) > 0.9    # E oscillates with the output
    @test e_beta_ratio(slow, output, fs, (13.0, 30.0)) < 0.1                     # E only drifts
    # a 70 Hz rhythm with a little beta: E and the output agree, but the output's rhythm is not beta
    fast = 10 .* sin.(2π * 70 .* t) .+ beta
    @test e_beta_ratio(fast, fast, fs, (13.0, 30.0)) ≈ 1
    @test beta_rhythm_share(beta, fs, (13.0, 30.0)) > 0.95 && beta_rhythm_share(fast, fs, (13.0, 30.0)) < 0.05
    @test beta_rhythm_share(beta .+ 10 .* sin.(2π * 150 .* t), fs, (13.0, 30.0)) < 0.05    # nor above 100 Hz
    @test beta_rhythm_score(fast, fast, fs, (13.0, 30.0)) ≈ 1
    @test beta_rhythm_score(fast, fast, fs, (13.0, 30.0); beta_share_target = 0.5) < 0.1
    @test beta_rhythm_score(beta, beta, fs, (13.0, 30.0); beta_share_target = 0.5) ≈ 1
    @test beta_rhythm_score(slow, output, fs, (13.0, 30.0); beta_share_target = 0.5) < 0.1
    @test e_beta_term([1.0, 2.0]) == 0.0
    @test e_beta_term([0.25, 0.75]) ≈ 0.5
    @test e_beta_term([NaN, 1.0]) ≈ 0.5
    @test e_beta_term(Float64[]) == 1.0
    @test fitness_term_names((:duration,), 0.0, 1.0) == (:duration, :e_beta)
    @test fitness_term_names((:duration,), 0.5, 1.0) == (:duration, :duration_width, :e_beta)
    @test short_stat(:e_beta) == "Ebeta"
    # in the fitness: read from the saved ratios; off by default
    d = mktempdir()
    rng = MersenneTwister(3)
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        writedlm(joinpath(d, "real_data_$suffix.txt"), rand(rng, 2, 6), ' ')
    end
    stats = (duration = rand(rng, 4), power = rand(rng, 4), num_bursts = rand(rng, 4),
             interval = fill(1.0, 4), e_beta = [0.0, 0.5, 1.5, NaN])
    write_burst_stats(d, stats)
    @test vec(readdlm(joinpath(d, E_BETA_FILE)))[1:3] == [0.0, 0.5, 1.5]
    @test fitness_terms(d, d) == fitness_terms(d, d; e_beta_weight = 0.0)
    with_e_beta = fitness_terms(d, d; e_beta_weight = 2.0)
    @test keys(with_e_beta) == (:duration, :power, :num_bursts, :e_beta)
    @test with_e_beta.e_beta ≈ 2.0 * (1.0 + 0.5 + 0.0 + 1.0) / 4
    @test calculate_fitness(d, d; e_beta_weight = 2.0) ≈ calculate_fitness(d, d) + with_e_beta.e_beta
    # counted with the width terms switched off too
    set_width_terms_count!(false)
    @test calculate_fitness(d, d; width_weight = 1.0, e_beta_weight = 2.0) ≈ calculate_fitness(d, d) + with_e_beta.e_beta
    set_width_terms_count!(true)
    # the same from the statistics in memory
    meg = meg_reference(d; e_beta_weight = 2.0)
    @test fitness_of_trials(meg, stats, 1:4) ≈ calculate_fitness(d, d; e_beta_weight = 2.0)
    # the simulation fills one ratio per trial and leaves the signals unchanged
    p = random_mass_model_parameters(MersenneTwister(7))
    dt, tr, tspan = 0.01, collect(10.0:2.0:3000.0), (0.0, 3000.0)
    ratios = fill(-1.0, 3)
    X = monte_carlo_loop((params = p,), dt, tr, tspan, 3; seed = 4, e_beta = ratios)
    @test X == monte_carlo_loop((params = p,), dt, tr, tspan, 3; seed = 4)
    @test all(r -> isnan(r) || r >= 0, ratios)
    rate_E = zeros(length(tr))
    run_mass_model([zeros(12); 0.3; -0.2], dt, tr, p, tspan; rng = MersenneTwister(8), rate_E)
    @test all(isfinite, rate_E) || all(isnan, run_mass_model([zeros(12); 0.3; -0.2], dt, tr, p, tspan;
                                                             rng = MersenneTwister(8)))
end

@testset "firing-rate term" begin
    @test rates_penalty((5.0, 10.0)) == 0 && rates_penalty((5.0, 10.0, 15.0)) == 0
    @test rates_penalty((8.0, 4.0)) ≈ 1                       # I at half of E
    @test rates_penalty((20.0, 40.0, 40.0)) ≈ 2               # E and S at twice their limits
    @test rates_penalty((20.0, 40.0, 40.0); max_rate_E = 20, max_rate_S = 40) == 0
    @test rates_penalty((500.0, 0.1, 500.0)) == WORST_RATES_PENALTY
    # the floor: each population below min_rate, in doublings, capped; off by default
    @test rates_penalty((5.0, 10.0, 15.0); min_rate = 1.0) == 0
    @test rates_penalty((0.5, 10.0, 15.0); min_rate = 1.0) ≈ 1 && rates_penalty((5.0, 10.0, 0.5); min_rate = 1.0) ≈ 1
    @test rates_penalty((0.001, 0.001, 0.001); min_rate = 1.0) ≈ 3 * MAX_RATE_PART
    @test rates_penalty((0.001, 0.001); min_rate = 1.0) ≈ 2 * MAX_RATE_PART
    # a higher floor for E alone replaces its general one
    @test rates_penalty((2.0, 2.5, 2.5); min_rate = 1.0, min_rate_E = 4.0) ≈ 1 && rates_penalty((2.0, 2.5, 2.5); min_rate_E = 4.0) ≈ 1
    @test rates_penalty((0.5, 1.0, 1.0); min_rate = 1.0, min_rate_E = 0.5) ≈ 1
    @test worst_rates_penalty(3, 0.0) == WORST_RATES_PENALTY && worst_rates_penalty(3, 1.0) == WORST_RATES_PENALTY + 3 * MAX_RATE_PART
    @test fitness_options_from_config(Dict("fitness" => Dict("min_rate" => 2.0))).min_rate == 2.0
    params, _ = load_phenotype_parameters(joinpath(@__DIR__, "..", "config", "nodes", "igaps_fc.json"))
    rates = resting_rates(params)
    @test length(only(rates)) == 2 && rates_penalty(params) == rates_penalty(only(rates))
    # in the fitness: read from the saved penalty; off by default; the same from memory
    @test fitness_term_names((:duration,), 0.0, 1.0, 1.0, 1.0) == (:duration, :e_beta, :near_hopf, :rates)
    @test short_stat(:rates) == "fire"
    rng, d = MersenneTwister(5), mktempdir()
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        writedlm(joinpath(d, "real_data_$suffix.txt"), rand(rng, 2, 6), ' ')
    end
    stats = (duration = rand(rng, 4), power = rand(rng, 4), num_bursts = rand(rng, 4), interval = fill(1.0, 4),
             rates = fill(0.4, 4))
    write_burst_stats(d, stats)
    @test :rates ∉ keys(fitness_terms(d, d))
    @test fitness_terms(d, d; rates_weight = 2.0).rates ≈ 0.8
    @test fitness_of_trials(meg_reference(d; rates_weight = 2.0), stats, 1:4) ≈
          calculate_fitness(d, d; rates_weight = 2.0)
end

@testset "near-Hopf term" begin
    # a node fitted to the MEG's beta connectivity: close to the onset, at about 26 Hz
    node = (σE = 0.00507, σI = 0.0363, τxE = 21.5, τxI = 37.3, κSEE = 4.34, κSIE = 11.6, κSEI = 2.79, κSII = 7.75,
            αEE = 0.702, αIE = 0.482, αEI = 0.307, αII = 0.247, κVEE = 0.294, κVEI = 0.115, κVII = 0.0705,
            VsynEE = 13.2, VsynIE = 11.7, VsynEI = -11.7, VsynII = -11.8, ΔE = 0.239, ΔI = 1.4,
            η_0E = 3.29, η_0I = 3.82, τE = 19.7, τI = 9.76)
    params(; changes...) = MassModelParameters(; node..., changes...)
    points = find_fixed_points(params())
    @test length(points) == 1
    @test maximum(abs, mass_model_drift(settled_state(points[1], params()), params())) < 1e-6
    mode = leading_mode(params(), points[1])
    @test 24 < mode.frequency < 28 && 0 < mode.decay_rate < 3
    @test near_hopf_penalty(params()) == 0
    # farther from the onset without the E-E gap junctions; back near it with other parameters changed
    far = near_hopf_penalty(params(κVEE = 0.0, κVEI = 0.0))
    @test 0.3 < far < 0.7
    @test near_hopf_penalty(params(κVEE = 0.0, κVEI = 0.0, ΔE = 0.072, κSEE = 3.7)) == 0
    @test near_hopf_penalty(params(κVEE = 0.0, κVEI = 0.0); max_decay_rate = 20.0) == 0
    # the noise-free model agrees: a small push dies away at the decay rate
    p = params(κVEE = 0.0, κVEI = 0.0)
    rest = settled_state(find_fixed_points(p)[1], p)
    swing = let u = rest + 1e-4 * setindex(zero(rest), 1.0, 3), dt = 0.01, peaks = zeros(2)
        for step in 1:60_000                      # 600 ms, Runge-Kutta 4
            k1 = mass_model_drift(u, p); k2 = mass_model_drift(u + dt / 2 * k1, p)
            k3 = mass_model_drift(u + dt / 2 * k2, p); k4 = mass_model_drift(u + dt * k3, p)
            u += dt / 6 * (k1 + 2k2 + 2k3 + k4)
            time_ms = step * dt
            200 < time_ms <= 300 && (peaks[1] = max(peaks[1], abs(u[3] - rest[3])))
            500 < time_ms <= 600 && (peaks[2] = max(peaks[2], abs(u[3] - rest[3])))
        end
        peaks
    end
    @test log(swing[1] / swing[2]) / 0.3 ≈ leading_mode(p, find_fixed_points(p)[1]).decay_rate rtol = 0.15
    # always between 0 and the worst value, and the same every time
    rng = MersenneTwister(5)
    penalties = [near_hopf_penalty(random_mass_model_parameters(rng)) for _ in 1:50]
    @test all(x -> 0 <= x <= WORST_NEAR_HOPF_PENALTY, penalties) && length(unique(penalties)) > 10
    @test near_hopf_penalty(params(ΔE = 0.5)) == near_hopf_penalty(params(ΔE = 0.5))
    # in the fitness: read from the saved penalty; off by default; the same from memory
    @test fitness_term_names((:duration,), 0.0, 1.0, 1.0) == (:duration, :e_beta, :near_hopf)
    d = mktempdir()
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        writedlm(joinpath(d, "real_data_$suffix.txt"), rand(rng, 2, 6), ' ')
    end
    stats = (duration = rand(rng, 4), power = rand(rng, 4), num_bursts = rand(rng, 4), interval = fill(1.0, 4),
             near_hopf = fill(0.4, 4))
    write_burst_stats(d, stats)
    @test :near_hopf ∉ keys(fitness_terms(d, d))
    @test fitness_terms(d, d; near_hopf_weight = 2.0).near_hopf ≈ 0.8
    @test fitness_of_trials(meg_reference(d; near_hopf_weight = 2.0), stats, 1:4) ≈
          calculate_fitness(d, d; near_hopf_weight = 2.0)
    # with the term on, random phenotypes start closer to the onset
    options = (near_hopf_weight = 1.0, near_hopf_decay_rate = 3.0, e_beta_band = (13.0, 30.0))
    Random.seed!(1)
    drawn = mean(near_hopf_of(drawn_phenotype(0); options) for _ in 1:40)
    @test mean(near_hopf_of(random_phenotype(; options); options) for _ in 1:10) < drawn - 0.3
end
