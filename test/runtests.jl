# Tests for JuliaBetaBurstsGA.
#
#   julia -t auto test/runtests.jl
#
# Set GA_TEST_FAST=1 to skip the end-to-end generation test (it runs the
# neural mass model and the HMM, a minute or two).

include(joinpath(@__DIR__, "..", "src", "setup", "activate_project.jl"))
using Test
using TOML, LinearAlgebra, StaticArrays, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2

const PENALTY_FITNESS = 1e9
const SAVE_TIMESERIES = false
const burst_options = (method = :hmm, hmm = (seed = 1,), threshold = NamedTuple())
const fitness_options = NamedTuple()

include(joinpath(@__DIR__, "..", "src", "load_code.jl"))

logger_init(mktempdir())

# The original in-place model equations (used with StochasticDiffEq before),
# kept as a reference for the hand-written Euler-Maruyama.
function reference_f!(du, u, p, t)
    @unpack σE, σI, τxE, τxI,
    κSEE, κSIE, κSEI, κSII,
    αEE, αIE, αEI, αII,
    κVEE, κVEI, κVII,
    VsynEE, VsynIE, VsynEI, VsynII, ΔE, ΔI, η_0E, η_0I, τE, τI = p

    κVIE = κVEI;

    rE = u[1]
    rI = u[2]
    vE = u[3]
    vI = u[4]
    pEE = u[5]
    gEE = u[6]
    pIE = u[7]
    gIE = u[8]
    pEI = u[9]
    gEI = u[10]
    pII = u[11]
    gII = u[12]
    #rE
    du[1] = (1.0 / τE) * (-gEE * rE - gEI * rE - κVEE * rE - κVEI * rE + 2.0 * rE * vE + (ΔE / (τE * π)))
    #rI
    du[2] = (1.0 / τI) * (-gII * rI - gIE * rI - κVIE * rI - κVII * rI + 2.0 * rI * vI + (ΔI / (τI * π)))
    #vE
    du[3] = (1.0 / τE) * (gEE * (VsynEE - vE) + gEI * (VsynEI - vE) + κVEI * (vI - vE) - (τE^2.0) * (π^2.0) * (rE^2) + vE^2.0 + η_0E + u[13])
    #vI
    du[4] = (1.0 / τI) * (gIE * (VsynIE - vI) + gII * (VsynII - vI) + κVIE * (vE - vI) - (τI^2.0) * (π^2.0) * (rI^2) + vI^2.0 + η_0I + u[14])
    #pEE
    du[5] = αEE * (-pEE + κSEE * rE)
    #gEE
    du[6] = αEE * (-gEE + pEE)
    #pIE
    du[7] = αIE * (-pIE + κSIE * rE)
    #gIE
    du[8] = αIE * (-gIE + pIE)
    #pEI
    du[9] = αEI * (-pEI + κSEI * rI)
    #gEI
    du[10] = αEI * (-gEI + pEI)
    #pII
    du[11] = αII * (-pII + κSII * rI)
    #gII
    du[12] = αII * (-gII + pII)

    du[13] = -u[13] / τxE

    du[14] = -u[14] / τxI


end



"""Signal with 20 Hz bursts of random length in pink-ish noise."""
function bursty_signal(n, fs; rng)
    x = cumsum(randn(rng, n)) .* 0.02
    x .-= range(x[1], x[end]; length = n)
    t = (0:n-1) ./ fs
    on = falses(n)
    i = 1
    while i < n
        i += round(Int, fs * (0.5 + 1.5 * rand(rng)))
        len = round(Int, fs * (0.1 + 0.3 * rand(rng)))
        on[i:min(i + len, n)] .= true
        i += len
    end
    return x .+ 0.3 .* randn(rng, n) .+ 2.0 .* on .* sin.(2π * 20 .* t)
end

@testset "JuliaBetaBurstsGA" begin

@testset "wasserstein1d / EMD" begin
    x = randn(MersenneTwister(1), 50)
    @test wasserstein1d(x, x) ≈ 0 atol = 1e-12
    @test wasserstein1d(x, x .+ 2.5) ≈ 2.5
    @test wasserstein1d([0.0, 1.0], [0.0, 0.0, 1.0, 1.0]) ≈ 0 atol = 1e-12
    @test wasserstein1d([0.0], [1.0, 3.0]) ≈ 2.0
    @test EMD([1.0, 2.0], [1.0, 2.0]) == 0
end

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
    @test load_config(; use_local = false)["genotype"]["populations"] == 2
    @test_throws ConfigError load_config(; use_local = false, args = ["--genotype.populations=4"])
    three = ["--genotype.populations=3"]
    @test load_config(; use_local = false, args = three)["genotype"]["populations"] == 3
    @test_throws ConfigError load_config(; use_local = false, args = ["--sweep.vary=[\"τS\"]"])
    @test load_config(; use_local = false, args = [three; "--sweep.vary=[\"τS\"]"])["sweep"]["vary"] == ["τS"]
    @test TWO_POPULATION_BOUNDS == PARAM_BOUNDS
    @test isempty(intersect(GA_PARAM_ORDER, THIRD_POPULATION_PARAMS))
    @test Set(fieldnames(MassModelParameters)) == Set((GA_PARAM_ORDER..., THIRD_POPULATION_PARAMS...))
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
        @test length(param_order()) == 41 && fmt_populations() == "E, I and S (slow inhibition), E adapts"
        @test length(fitted_params()) == 41 && allunique(fitted_params())
        @test is_log_scaled(:αS) && !is_log_scaled(:κSES)
        phenotype = random_phenotype(; options = (;))
        p = phenotype.params
        @test has_third_population(p) && number_of_states(p) == 27 && length(state_names(p)) == 27
        @test all(PARAM_BOUNDS[name][1] <= getfield(p, name) <= PARAM_BOUNDS[name][2] for name in param_order())
        @test params_to_vector(decode_params(phenotype.chromosome)) ≈ phenotype.param_vec
        @test params_to_vector(vector_to_params(phenotype.param_vec)) == phenotype.param_vec
        # values from a two-population run do not fit
        @test_throws ArgumentError vector_to_params(params_to_vector(two)[1:25])
        set_gap_junctions!("inhibitory")
        @test length(fitted_params()) == 39 && fmt_gap_junctions() == "I-I, S-S"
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
        u = randn(rng, 27)
        du = mass_model_drift(SVector{27}(u), p)
        rE, rI, vE, vI = u[1:4]
        rS, vS, pSE, gSE, pS, gS, xS, pSI, gSI, pIS, gIS = u[15:25]
        AE, BE = u[26:27]
        base = zeros(14)
        reference_f!(base, u[1:14], p, 0.0)
        expected = [base; (-gSE * rS - gSI * rS - p.κVSS * rS + 2rS * vS + p.ΔS / (p.τS * π)) / p.τS;
                    (gSE * (p.VsynSE - vS) + gSI * (p.VsynII - vS) - (π * p.τS * rS)^2 + vS^2 + p.η_0S + xS) / p.τS;
                    p.αSE * (p.κSSE * rE - pSE); p.αSE * (pSE - gSE); p.αS * (rS - pS); p.αS * (pS - gS); -xS / p.τxS;
                    p.αII * (p.κSSI * rI - pSI); p.αII * (pSI - gSI); p.αIS * (rS - pIS); p.αIS * (pIS - gIS);
                    BE / p.τAE; (p.κAE * rE - 2BE - AE) / p.τAE]
        expected[1] -= p.κSES * gS * rE / p.τE
        expected[2] -= p.κSIS * gIS * rI / p.τI
        expected[3] += (p.κSES * gS * (p.VsynEI - vE) - AE) / p.τE
        expected[4] += p.κSIS * gIS * (p.VsynII - vI) / p.τI
        @test du ≈ expected
        onto_E = u[6] * (p.VsynEE - vE) + (u[10] + p.κSES * gS) * (p.VsynEI - vE)
        onto_I = u[8] * (p.VsynIE - vI) + (u[12] + p.κSIS * gIS) * (p.VsynII - vI)
        @test mass_model_current(SVector{27}(u), p) ≈ onto_E + (OUTPUT_CURRENTS[] === :all ? onto_I : 0)

        # without S's effect on E and I, they do exactly what the two-population node does, noise apart
        changed(; kwargs...) = MassModelParameters(; (k => getfield(p, k) for k in param_order())..., kwargs...)
        quiet = (σE = 0.0, σI = 0.0, σS = 0.0)
        cut, none = changed(; quiet..., κSES = 0.0, κSIS = 0.0, κAE = 0.0), changed(; quiet..., κSES = 0.0, κSIS = 0.0, κSSE = 0.0)
        @test number_of_states(cut) == 27 && number_of_states(none) == 14
        times = collect(1.0:1.0:200.0)
        @test isequal(run_mass_model(zeros(27), 0.01, times, cut, (0.0, 200.0)), run_mass_model(zeros(14), 0.01, times, none, (0.0, 200.0)))
        @test_throws ArgumentError run_mass_model(zeros(14), 0.01, times, p, (0.0, 200.0))
        start = noisy_rest_state(p, MersenneTwister(1))
        _, states = run_mass_model_states(start, 0.01, 200.0, p; rng = MersenneTwister(2))
        output = run_mass_model(start, 0.01, times, p, (0.0, 200.0); rng = MersenneTwister(2))
        @test size(states) == (201, 27)
        @test isequal([mass_model_current(SVector{27,Float64}(states[k, :]), p) for k in 2:201], output) || any(isnan, output)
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
        rates_of(q) = vec(mean(run_mass_model_states(zeros(27), 0.01, 500.0, q)[2][251:end, [1, 2, 15]]; dims = 1))
        node, _ = load_phenotype_parameters(joinpath(@__DIR__, "..", "config", "nodes", "three_populations.json"))
        @test node.κSSI == 0 && node.κVSS == 0 && node.αIS == node.αS && node.κAE == 0        # saved before they existed
        p_random, p = p, node
        plain = rates_of(lone())
        for with in (lone(κSSI = 5.0), lone(κVSS = 0.5))
            @test rates_of(with)[1:2] == plain[1:2] && 0 < rates_of(with)[3] < 0.99 * plain[3]
            @test all(z -> maximum(abs, mass_model_drift(settled_state(z, with), with)) < 1e-6, find_fixed_points(with))
        end
        p = p_random

        # adaptation of E (Gast et al. 2020): with E's rate held, AE follows the paper's kernel t exp(-t/τ) / τ²
        rate, τ, steps = 0.02, 80.0, 30_000
        AE, BE, dt = 0.0, 0.0, 0.01
        for _ in 1:steps
            du = mass_model_drift(SVector{27}([rate; zeros(24); AE; BE]), changed(; κAE = 50.0, τAE = τ))
            AE, BE = AE + dt * du[26], BE + dt * du[27]
        end
        t = steps * dt
        @test AE ≈ 50.0 * rate * (1 - (1 + t / τ) * exp(-t / τ)) rtol = 1e-3
        # it slows E down, and raising E's drive by the adaptation at rest gives back the same resting state
        adapting = MassModelParameters(node; quiet..., κAE = 50.0, τAE = τ)
        at_rest = only(find_fixed_points(node))
        @test only(find_fixed_points(adapting))[1] < at_rest[1]
        @test maximum(abs, mass_model_drift(settled_state(only(find_fixed_points(adapting)), adapting), adapting)) < 1e-6
        @test only(find_fixed_points(MassModelParameters(adapting; η_0E = node.η_0E + 50.0 * at_rest[1]))) ≈ at_rest rtol = 1e-6
        # runs from before it have no genes for it
        set_adaptation!(false)
        @test length(fitted_params()) == 39 && drawn_phenotype(0).params.κAE == 0 && fmt_populations() == "E, I and S (slow inhibition), no adaptation"
        @test vector_to_params(params_to_vector(node)[1:39]) == node
        set_adaptation!(true)
        @test length(fitted_params()) == 41
        @test PARAM_BOUNDS[:κAE][1] > 0 && PARAM_BOUNDS[:τAE][1] > PARAM_BOUNDS[:τE][2]        # E certainly adapts, and slower than its membrane

        # runs from before those two: held at 0, they have no gene, and the saved values still fit
        old_values = params_to_vector(node)[1:36]
        @test vector_to_params(old_values) == node && vector_to_params([old_values; 0; 0]) == node && vector_to_params(params_to_vector(p)) == p
        set_slow_inputs!("excitatory"); set_gap_junctions!("inhibitory"); set_adaptation!(false)
        @test length(fitted_params()) == 34 && fmt_gap_junctions() == "I-I"
        @test params_to_vector(decode_params(encode_params(node))) ≈ params_to_vector(node)
        @test PARAM_BOUNDS[:κSSE] == (0.0, 20.0)
        old_draw = drawn_phenotype(0).params
        @test old_draw.κSSI == 0 && old_draw.κVSS == 0 && old_draw.αIS == old_draw.αS && old_draw.κVII > 0
        set_slow_inputs!("all"); set_gap_junctions!("all"); set_adaptation!(true)
        @test length(fitted_params()) == 41 && isempty(TIED_PARAMS)
        @test PARAM_BOUNDS == merge(TWO_POPULATION_BOUNDS, THREE_POPULATION_BOUNDS) && PARAM_BOUNDS[:κSSE][1] > 0 && PARAM_BOUNDS[:κSSI][1] == 0
        @test_throws ArgumentError set_slow_inputs!("some")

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
        set_adaptation!(true)
        set_populations!(2)
    end
    @test length(fitted_params()) == 25 && PARAM_BOUNDS == TWO_POPULATION_BOUNDS
    @test first(load_phenotype_parameters(joinpath(@__DIR__, "..", "dynamics", "example_phenotype.json"))).κSSE == 0
    # a run that is carried on keeps its number
    run_dir = mktempdir()
    kept(args = String[]) = keep_populations_of_run!(load_config(; use_local = false, args), run_dir; args)["genotype"]["populations"]
    @test kept(three) == 3
    write(joinpath(run_dir, "config_latest.toml"), "[genotype]\npopulations = 3\n")
    @test kept() == 3 && kept(three) == 3
    @test_throws ArgumentError kept(["--genotype.populations=2"])
    # and what S receives: only excitation if it started before there was more, unless told otherwise
    slow(dir, args = String[]) = keep_slow_inputs_of_run!(load_config(; use_local = false, args), dir; args)["genotype"]["slow_inputs"]
    @test slow(mktempdir()) == "all" && slow(run_dir) == "excitatory" && slow(run_dir, ["--genotype.slow_inputs=all"]) == "all"
    new_run = mktempdir()
    save_config_used(load_config(; use_local = false, args = three), new_run)
    @test slow(new_run) == "all"
    # and whether E adapts: not if it started before that existed
    adapts(dir, args = String[]) = keep_adaptation_of_run!(load_config(; use_local = false, args), dir; args)["genotype"]["adaptation"]
    @test adapts(mktempdir()) && adapts(new_run) && !adapts(run_dir) && adapts(run_dir, ["--genotype.adaptation=true"])
    @test_throws ConfigError load_config(; use_local = false, args = [three; "--genotype.adaptation=false"; "--sweep.vary=[\"κAE\"]"])
    @test_throws ConfigError load_config(; use_local = false, args = [three; "--genotype.slow_inputs=excitatory"; "--sweep.vary=[\"κVSS\"]"])
    write(joinpath(run_dir, "config_latest.toml"), "[genotype]\ngap_junctions = \"all\"\n")
    @test kept() == 2
    @test_throws ArgumentError kept(three)
end

@testset "inhibitory gap junctions only" begin
    @test load_config(; use_local = false)["genotype"]["gap_junctions"] == "all"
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
        @test length(prior_to_chromosome(fill(0.5, 23), "parameters")) == 23
        @test fmt_gap_junctions() == "I-I"
    finally
        set_gap_junctions!("all")
    end
    @test length(fitted_params()) == 25 && fmt_gap_junctions() == "E-E, E-I, I-I"

    # a run that is carried on keeps its choice; one older than the setting has them all
    run_dir = mktempdir()
    kept(args = String[]) = keep_gap_junctions_of_run!(load_config(; use_local = false, args), run_dir; args)["genotype"]["gap_junctions"]
    @test kept(inhibitory) == "inhibitory"       # a new run
    save_config_used(load_config(; use_local = false, args = inhibitory), run_dir)
    @test kept() == "inhibitory" && kept(["--genotype.gap_junctions=all"]) == "all"
    write(joinpath(run_dir, "config_latest.toml"), "[genotype]\nlog_scale = []\n")
    @test kept() == "all"
end

@testset "early stopping settings" begin
    es = (enabled = true, first_trials = 2, margin = 1.5, quantile = 0.5, min_reference = 3)
    @test early_stop_cutoff([1.0, 2.0], Float64[], es) == Inf
    @test early_stop_cutoff([1.0, 2.0], [10.0], es) ≈ 1.5 * 2.0       # too few elites: all scored
    @test early_stop_cutoff([1.0, 2.0, 3.0], [100.0, 200.0], es) ≈ 1.5 * 2.0  # elites only
    # noise rule: margin = 1 + n_sigmas × cv × sqrt(num_trials / first_trials)
    noise = (es..., rule = :noise, noise_cv = 0.03, measure_noise = true, n_sigmas = 3.0, first_trials = 20)
    @test early_stop_margin(es, 60) == 1.5                                   # fixed margin rule
    @test early_stop_margin(noise, 60) ≈ 1 + 3 * 0.03 * sqrt(3)              # config noise_cv
    @test early_stop_margin(noise, 60; measured_cv = 0.02) ≈ 1 + 3 * 0.02 * sqrt(3)
    @test early_stop_margin((noise..., measure_noise = false), 60; measured_cv = 0.02) ≈ 1 + 3 * 0.03 * sqrt(3)
    @test early_stop_cutoff([1.0, 2.0, 3.0], Float64[], es; margin = 1.1) ≈ 1.1 * 2.0
    # measured noise: median CV of the phenotypes with ≥ 3 real scores
    a, b, c = random_phenotype(), random_phenotype(), random_phenotype()
    a.fitness_history = [1.0, 1.1, 0.9]
    b.fitness_history = [2.0, 2.0, 2.0, PENALTY_FITNESS]
    c.fitness_history = [5.0, PENALTY_FITNESS, PENALTY_FITNESS]              # too few real scores
    cv, n = measured_fitness_cv([a, b, c])
    @test n == 2 && cv ≈ median([std([1.0, 1.1, 0.9]), 0.0])
    @test isnan(first(measured_fitness_cv([c])))
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    e = early_stop_from_config(cfg)
    @test e.enabled && e.first_trials == cfg["early_stop"]["first_trials"] && e.margin >= 1
    @test ga_settings_from_config(cfg; project_root = "/p").early_stop == e
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false,
                                         args = ["--ga.num_trials=4", "--early_stop.first_trials=4"])
    @test load_config(GA_CONFIG_DIR; use_local = false,
                      args = ["--ga.num_trials=4", "--early_stop.first_trials=4",
                              "--early_stop.enabled=false"])["early_stop"]["enabled"] == false
    ph = random_phenotype()
    r = progress_row(5, 10, ph, PENALTY_FITNESS, nothing, "stopped after 8 trials: 9.1 > cutoff 3.0",
                     1.0, 2.0, 20.0, (:duration, :power, :num_bursts); done = 4, stopped = true)
    @test occursin("stopped   stopped after 8 trials", r)
    @test occursin("EARLY STOP (", progress_line(1, 5, 10, ph, PENALTY_FITNESS, nothing, "x", 1.0,
                                                 2.0, 20.0; stopped = true))
    sp = SolverParameters(0.01, (0.0, 3000.0), collect(1010.0:10.0:3000.0), 4)
    @test occursin("early stop after 2 trials",
                   progress_header(1, 5, sp, (:duration,); first_trials = 2))
    d = mktempdir(); path = joinpath(d, "p.csv")
    append_progress_csv(path, (a = 1, b = 2))
    append_progress_csv(path, (a = 3, b = 4, c = 5))
    @test readlines(path) == ["a,b,c", "1,2", "3,4,5"]
end

@testset "racing settings and test" begin
    @test racing_batches(10, 10, 35) == [1:10, 11:20, 21:30, 31:35]
    @test racing_batches(10, 5, 10) == [1:10]
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    r = racing_from_config(cfg)
    @test !r.enabled && r.first_trials <= r.max_trials       # off by default
    @test ga_settings_from_config(cfg; project_root = "/p").racing == r
    @test !racing_from_config(Dict{String,Any}()).enabled
    @test load_config(GA_CONFIG_DIR; use_local = false,
                      args = ["--racing.enabled=true", "--racing.max_trials=80"])["racing"]["max_trials"] == 80
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false,
                                         args = ["--racing.first_trials=20", "--racing.max_trials=10"])
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false,
                                         args = ["--racing.confidence=1.0"])
    # fitness from statistics in memory = fitness from the files
    d = mktempdir()
    rng = MersenneTwister(3)
    for suffix in ("burst_duration", "burst_power", "num_bursts")
        writedlm(joinpath(d, "real_data_$suffix.txt"), rand(rng, 2, 6), ' ')
    end
    trial_stats(offset) = (duration = rand(rng, 8) .+ offset, power = rand(rng, 8) .+ offset,
                           num_bursts = rand(rng, 8) .+ offset)
    near, far = trial_stats(0.0), trial_stats(3.0)
    near.duration[2] = NaN                                     # a trial with no bursts
    write_burst_stats(d, merge(near, (interval = fill(1.0, 8),)))
    meg = meg_reference(d)
    @test fitness_of_trials(meg, near, 1:8) ≈ calculate_fitness(d, d)
    @test fitness_of_trials(meg_reference(d; width_weight = 0.7), near, 1:8) ≈
          calculate_fitness(d, d; width_weight = 0.7)
    @test fitness_of_trials(meg, near, [2, 2]) == Inf
    # the paired bootstrap: far from the MEG values never beats near
    @test chance_better(meg, far, near, 8, 200, Xoshiro(1)) == 0.0
    @test chance_better(meg, near, far, 8, 200, Xoshiro(1)) == 1.0
    @test chance_better(meg, near, near, 8, 50, Xoshiro(1)) == 0.5
    # who is dropped: far is clearly worse than the best (n_leaders = 1), unless elite
    settings = (n_leaders = 1, confidence = 0.95, n_bootstrap = 200)
    stats3 = [near, far, trial_stats(0.0)]
    scores = [fitness_of_trials(meg, st, 1:8) for st in stats3]
    @test 2 in phenotypes_to_drop(scores, trues(3), falses(3), stats3, meg, 8, settings, Xoshiro(1))
    @test 2 ∉ phenotypes_to_drop(scores, trues(3), [false, true, false], stats3, meg, 8, settings, Xoshiro(1))
    @test isempty(phenotypes_to_drop(scores, trues(3), falses(3), stats3, meg, 8,
                                     merge(settings, (n_leaders = 3,)), Xoshiro(1)))
    @test occursin("racing: 10 trials", fmt_racing(r))
end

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

@testset "config" begin
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    s = ga_settings_from_config(cfg; project_root = "/x")
    sp = s.solver_parameters
    @test s.pop_size == cfg["ga"]["population_size"]
    @test s.meg_data_dir == joinpath("/x", "meg_data")
    @test s.ga_data_dir == joinpath("/x", "GA_data")
    other_run = load_config(GA_CONFIG_DIR; use_local = false,
                            args = ["--output.out_dir=GA_data_recording1"])
    @test ga_settings_from_config(other_run; project_root = "/x").ga_data_dir == "/x/GA_data_recording1"
    fs = cfg["solver"]["sampling_rate"]
    @test length(sp.time_range) == cfg["solver"]["trial_duration_ms"] * fs / 1000
    @test first(sp.time_range) > cfg["solver"]["buffer_period"]
    @test sp.num_trials == cfg["ga"]["num_trials"]
    @test s.seed == cfg["ga"]["seed"]
    bad = read_config_files(GA_CONFIG_DIR); bad["ga"]["n_children"] = 10_000
    @test_throws ConfigError check_config(bad)
end

@testset "generation folders" begin
    mktempdir() do run
        @test generation_dir(run, 3) == joinpath(run, "generations", "Gen3")    # new runs
        mkpath(joinpath(run, "Gen1")); write(joinpath(run, "Gen1", "gen_info.json"), "{}")   # an old run
        mkpath(joinpath(run, "Gen2"))                                                        # unfinished
        @test generation_dir(run, 1) == joinpath(run, "Gen1")
        mkpath(joinpath(run, "generations", "Gen4")); write(joinpath(run, "generations", "Gen4", "gen_info.json"), "{}")
        @test finished_generations(run) == [1, 4]
        @test isempty(finished_generations(joinpath(run, "missing")))
        @test latest_generation(joinpath(run, "missing")) === nothing
        @test latest_generation(run) == 4                           # no progress.csv: the highest
        # Gen4 is a leftover of an earlier run: this one has only got to generation 1
        write(joinpath(run, "progress.csv"), "generation,best\n3,1.0\n4,0.9\n1,2.0\n")
        @test latest_generation(run) == 1
        write(joinpath(run, "progress.csv"), "generation,best\n")   # no rows yet
        @test latest_generation(run) == 4
        @test find_generation_path(joinpath(run, "Gen4")) == joinpath(run, "generations", "Gen4")
        mkpath(joinpath(run, "generations", "Gen4", "Phenotype2"))
        @test find_generation_path(joinpath(run, "Gen4", "Phenotype2")) ==
              joinpath(run, "generations", "Gen4", "Phenotype2")
        @test find_generation_path(joinpath(run, "Gen1")) == joinpath(run, "Gen1")
        @test find_generation_path(joinpath(run, "nothing")) == joinpath(run, "nothing")
    end
end

@testset "config checking" begin
    raw = read_config_files(GA_CONFIG_DIR)
    c = check_config(deepcopy(raw))
    @test c["hmm"]["lags"] == 11 && c["output"]["plots"] isa Bool
    @test c["fitness"]["weights"] == [0.5, 1.0, 0.5] && c["fitness"]["min_rate"] == 1.0
    bad(f) = (r = deepcopy(raw); f(r); try check_config(r); "" catch e; sprint(showerror, e) end)
    @test occursin("unknown key ga.populaton_size", bad(r -> r["ga"]["populaton_size"] = 3))
    @test occursin("unknown section [gaa]", bad(r -> r["gaa"] = Dict()))
    @test occursin("missing required key ga.num_trials", bad(r -> delete!(r["ga"], "num_trials")))
    @test occursin("should be Int", bad(r -> r["ga"]["num_trials"] = "many"))
    @test occursin("must be between 0 and 1", bad(r -> (r["hmm"] = get(r, "hmm", Dict()); r["hmm"]["gamma_thresh"] = 1.5)))
    @test occursin("exceeds population_size", bad(r -> r["ga"]["n_children"] = 1000))
    @test occursin("multiples of dt", bad(r -> r["solver"]["dt"] = 0.03))
    @test occursin("fitness.weights has 2 entries", bad(r -> (r["fitness"] = Dict("weights" => [1, 2]))))
    # several problems are reported together
    e = bad(r -> (r["ga"]["foo"] = 1; delete!(r["ga"], "seed"); r["ga"]["num_trials"] = 0))
    @test occursin("ga.foo", e) && occursin("num_trials = 0 must be ≥ 1", e)
    # command-line overrides
    r = deepcopy(raw)
    rest = apply_overrides!(r, ["7", "--ga.population_size=200", "--fitness.scale=none",
                                "--hmm.band=[15,25]", "--output.plots=false", "--cmaes.sigma0=0.2"])
    @test rest == ["7"]
    c = check_config(r)
    @test c["ga"]["population_size"] == 200 && c["fitness"]["scale"] == "none"
    @test c["hmm"]["band"] == [15.0, 25.0] && c["output"]["plots"] == false
    @test c["cmaes"]["sigma0"] == 0.2        # keys and sections may contain digits
    @test_throws ConfigError apply_overrides!(deepcopy(raw), ["--population_size=3"])
    # a list of numbers given as a range (first,last,how many)
    r = Dict{String,Any}()
    apply_overrides!(r, ["--sweep.conduction_velocity=(7.5,9,3)", "--sweep.global_coupling=(1.1, 1.3, 3)"])
    @test r["sweep"]["conduction_velocity"] == [7.5, 8.25, 9.0]
    @test r["sweep"]["global_coupling"] == [1.1, 1.2, 1.3]       # no 1.2000000000000002
    @test range_values("7.5...9:3") == [7.5, 8.25, 9.0] && range_values("1...2:3") == [1.0, 1.5, 2.0]
    @test range_values("7.5:9:3") == [7.5, 8.25, 9.0] && range_values("-1:1e0:3") == [-1.0, 0.0, 1.0]
    for not_a_range in ("[7.5,9,3]", "none", "7.5", "C:/data/run", "GA_data/a:b:3")
        @test range_values(not_a_range) === nothing
    end
    for wrong in ("7.5:9", "7.5...9", "1.1:0.1:1.3", "2:2:5", "(7.5,9)", "(7.5,9,1)", "(7.5,9,2.5)", "(a,9,3)")
        @test_throws ConfigError range_values(wrong)
    end
    @test script_args(["3", "--ga.seed=2"]) == ["3"]
    # the resolved config is saved and reads back the same
    d = mktempdir()
    p = save_config_used(c, d)
    @test check_config(TOML.parsefile(p)) == c
    @test isfile(joinpath(d, "config_latest.toml"))
end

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

@testset "NSGA-II selection" begin
    # dominance: lower is better; a tolerance needs a clear margin
    @test dominates([1.0, 1.0], [2.0, 1.0])
    @test !dominates([1.0, 1.0], [1.0, 1.0])
    @test !dominates([1.0, 3.0], [2.0, 1.0]) && !dominates([2.0, 1.0], [1.0, 3.0])
    @test !dominates([1.0, 1.0], [1.05, 1.0]; tolerance = 0.1)
    @test dominates([1.0, 1.05], [1.5, 1.0]; tolerance = 0.1)

    # fronts: (1,3), (2,2), (3,1) trade off; (3,3) is behind (2,2); (4,4) last
    points = [[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [3.0, 3.0], [4.0, 4.0]]
    fronts = pareto_fronts(points)
    @test sort(fronts[1]) == [1, 2, 3] && fronts[2] == [4] && fronts[3] == [5]
    # crowding: the two ends of a front are infinite, the middle finite
    crowd = crowding_distances(points, [1, 2, 3])
    @test isinf(crowd[1]) && isinf(crowd[3]) && crowd[2] ≈ 2.0
    @test nsga2_order([1, 1, 2], [1.0, Inf, Inf]) == [2, 1, 3]

    # picking one fit: lowest sum, or the closest to the ideal corner
    @test pick_from_front([[0.0, 3.0], [1.6, 1.6], [3.0, 0.0]], [1, 2, 3]; rule = :knee) == 2
    @test pick_from_front([[0.0, 3.0], [1.6, 1.6], [3.0, 0.0]], [1, 2, 3]; rule = :lowest_sum) == 1
    @test_throws ArgumentError pick_from_front(points, [1]; rule = :middle)

    # objectives are averaged over evaluations; no terms yet = ranked last
    ph = random_phenotype()
    @test all(==(PENALTY_FITNESS), mean_objectives(ph, 3))
    ph.objective_history = [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]
    @test mean_objectives(ph, 3) == [2.0, 2.0, 2.0]

    # the next generation: survivors by front, then children and random ones
    Random.seed!(3)
    s = (pop_size = 20, n_elites_min = 3, n_elites_mean = 2, n_selected = 6,
         n_children = 10, n_elite_offspring = 4, nsga2 = (dominance_tolerance = 0.0, pick = :lowest_sum))
    pop = [random_phenotype() for _ in 1:20]
    for (i, ph) in enumerate(pop)
        # phenotypes 1-4 trade off against each other; the rest are worse
        terms = i <= 4 ? [Float64(i), Float64(5 - i), 1.0] : [5.0 + i, 5.0 + i, 5.0]
        ph.objective_history = [terms]
        ph.fitness_history = [sum(terms)]
    end
    nxt = next_generation_nsga2(pop, 3, s; mutation_rate = 0.1, mutation_strength = 0.05)
    @test length(nxt) == 20 && isempty(duplicate_indices(nxt))
    @test all(ph -> ph in nxt[1:5], pop[1:4])          # the whole first front survives
    @test all(ph -> ph.elite, nxt[1:5])
    @test count(ph -> ph.birth_generation == 3, nxt) == 15
    @test all(ph -> !ph.elite && isempty(ph.fitness_history), nxt[6:end])

    # the CSV and summary of a ranked generation
    gen_dir = mktempdir()
    pareto = record_pareto_front(pop, gen_dir, (nsga2 = (dominance_tolerance = 0.0, pick = :knee),))
    @test pareto.front_size == 4 && pareto.picked in 1:4
    rows = readlines(joinpath(gen_dir, "pareto_front.csv"))
    @test rows[1] == "phenotype,front,crowding,duration,power,num_bursts,sum,n_evaluations,picked"
    @test length(rows) == 21 && count(r -> endswith(r, ",1"), rows[2:end]) == 1
    @test occursin("Pareto front 1: 4 phenotypes", pareto.report)

    # config: single is the default, nsga2 and its settings are checked
    raw = read_config_files(GA_CONFIG_DIR)
    @test ga_settings_from_config(check_config(deepcopy(raw)); project_root = "/x").mode == :single
    r = deepcopy(raw)
    apply_overrides!(r, ["--ga.mode=nsga2", "--nsga2.pick=knee", "--nsga2.dominance_tolerance=0.05"])
    settings = ga_settings_from_config(check_config(r); project_root = "/x")
    @test settings.mode == :nsga2 && settings.nsga2 == (dominance_tolerance = 0.05, pick = :knee)
    r = deepcopy(raw); r["ga"]["mode"] = "pareto"
    @test_throws ConfigError check_config(r)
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

    # restart.jl and pipeline.jl load a generation without the penalties and without duplicates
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

@testset "a run that is carried on keeps its settings" begin
    run_dir = mktempdir()
    current() = load_config(; use_local = false)
    @test keep_fitness_target_of_run!(current(), run_dir)["fitness"] == current()["fitness"]     # a new run
    save_config_used(load_config(; use_local = false, args = ["--fitness.recording=2", "--fitness.scale=meg_mean", "--fitness.match=typical",
                                 "--fitness.stats=[\"duration\",\"power\"]", "--fitness.weights=[2.0,1.0]"]), run_dir)
    kept = keep_fitness_target_of_run!(current(), run_dir)["fitness"]
    @test kept["recording"] == 2 && kept["scale"] == "meg_mean" && kept["match"] == "typical"
    @test kept["stats"] == ["duration", "power"] && kept["weights"] == [2.0, 1.0]
    args = ["--fitness.recording=1"]
    @test keep_fitness_target_of_run!(load_config(; use_local = false, args), run_dir; args)["fitness"]["recording"] == 1
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nscale = \"meg_std\"\n")   # from before recording existed
    @test keep_fitness_target_of_run!(load_config(; use_local = false, args), run_dir)["fitness"]["recording"] == 0
    @test keep_fitness_target_of_run!(load_config(; use_local = false, args = ["--fitness.match=typical"]), run_dir)["fitness"]["match"] == "distribution"

    # the network uses the output signal its starting phenotype was fitted with
    phenotype_file = joinpath(run_dir, "generations", "Gen3", "Phenotype7", "phenotype7.json")
    @test output_settings_of_phenotype(phenotype_file, current()["solver"]) ==
          (output_currents = "all", output_band = Float64[])          # a run older than the settings
    write(joinpath(run_dir, "config_latest.toml"), "[solver]\noutput_currents = \"excitatory\"\noutput_band = [2, 40]\n")
    for path in (phenotype_file, dirname(phenotype_file), run_dir)
        @test output_settings_of_phenotype(path, Dict()) == (output_currents = "excitatory", output_band = [2.0, 40.0])
    end
    @test output_settings_of_phenotype(joinpath(mktempdir(), "phenotype1.json"), current()["solver"]) ==
          (output_currents = "excitatory", output_band = [1.0, 48.0])  # config/ga/simulation.toml

    # a run that is carried on keeps its output filter: none if it is older than the setting
    band_kept(dir; args = String[]) = redirect_stdout(devnull) do
        keep_output_band_of_run!(load_config(; use_local = false, args), dir; args)["solver"]["output_band"]
    end
    @test band_kept(run_dir) == [2.0, 40.0]
    @test band_kept(run_dir; args = ["--solver.output_band=[1, 45]"]) == [1.0, 45.0]
    @test band_kept(mktempdir()) == [1.0, 48.0]                                # a new run
    write(joinpath(run_dir, "config_latest.toml"), "[solver]\ndt = 0.01\n")
    @test isempty(band_kept(run_dir))
    @test_throws Exception load_config(; use_local = false, args = ["--solver.output_band=[48, 1]"])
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

@testset "fitness options from config" begin
    o = fitness_options_from_config(Dict{String,Any}())
    @test o == (stats = (:duration, :power, :num_bursts), match = :distribution, scale = :meg_std, weights = (1.0, 1.0, 1.0),
                recording = 0, width_weight = 0.0, width_weights = (1.0, 1.0, 1.0),
                e_beta_weight = 0.0, e_beta_band = (13.0, 30.0), beta_share_target = 0.0,
                near_hopf_weight = 0.0, near_hopf_decay_rate = 3.0,
                rates_weight = 0.0, max_rate_E = 10.0, max_rate_S = 20.0, min_rate = 0.0)
    o = fitness_options_from_config(Dict("fitness" => Dict("stats" => ["duration", "interval"],
                                                            "scale" => "none", "weights" => [2, 1],
                                                            "recording" => 2, "width_weight" => 0.5)))
    @test o == (stats = (:duration, :interval), match = :distribution, scale = :none, weights = (2.0, 1.0), recording = 2,
                width_weight = 0.5, width_weights = (1.0, 1.0), e_beta_weight = 0.0, e_beta_band = (13.0, 30.0), beta_share_target = 0.0,
                near_hopf_weight = 0.0, near_hopf_decay_rate = 3.0,
                rates_weight = 0.0, max_rate_E = 10.0, max_rate_S = 20.0, min_rate = 0.0)
    o = fitness_options_from_config(Dict("fitness" => Dict("width_weight" => 1.0, "width_weights" => [1, 0, 1])))
    @test o.width_weights == (1.0, 0.0, 1.0)
    # the typical region has no width terms, whatever width_weight says
    o = fitness_options_from_config(Dict("fitness" => Dict("match" => "typical", "width_weight" => 1.0)))
    @test o.match === :typical && o.width_weight == 0
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = ["--fitness.match=mean"])
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    @test fitness_options_from_config(cfg).match === :distribution
    @test fitness_options_from_config(cfg).scale === :meg_std
    @test fitness_options_from_config(cfg).width_weight == 1.0          # on in config/ga/fitness.toml
    # a carried-on run keeps the width_weight it started with (0 if saved before width terms)
    run_dir = mktempdir()
    keep_width_weight_of_run!(cfg, run_dir)                            # no saved config: new run
    @test cfg["fitness"]["width_weight"] == 1.0
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nscale = \"meg_std\"\n")
    keep_width_weight_of_run!(cfg, run_dir)
    @test cfg["fitness"]["width_weight"] == 0.0
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nwidth_weight = 0.5\n")
    keep_width_weight_of_run!(cfg, run_dir)
    @test cfg["fitness"]["width_weight"] == 0.5
    cfg["fitness"]["width_weight"] = 2.0
    keep_width_weight_of_run!(cfg, run_dir; args = ["--fitness.width_weight=2"])   # command line wins
    @test cfg["fitness"]["width_weight"] == 2.0
    # width_weights and width_from_generation are kept too
    write(joinpath(run_dir, "config_latest.toml"),
          "[fitness]\nwidth_weight = 1.0\nwidth_weights = [1.0, 0.0, 1.0]\nwidth_from_generation = 30\n")
    cfg["fitness"]["width_from_generation"] = 40          # as the command-line override below set it
    keep_width_weight_of_run!(cfg, run_dir; args = ["--fitness.width_from_generation=40"])
    @test cfg["fitness"]["width_weights"] == [1.0, 0.0, 1.0]
    @test cfg["fitness"]["width_from_generation"] == 40
    # a carried-on run keeps its output_currents ("all" if saved before the setting)
    @test cfg["solver"]["output_currents"] == "excitatory"            # config/ga/simulation.toml
    keep_output_currents_of_run!(cfg, run_dir)
    @test cfg["solver"]["output_currents"] == "all"
    write(joinpath(run_dir, "config_latest.toml"), "[solver]\noutput_currents = \"excitatory\"\n")
    keep_output_currents_of_run!(cfg, run_dir)
    @test cfg["solver"]["output_currents"] == "excitatory"
    cfg["solver"]["output_currents"] = "all"
    keep_output_currents_of_run!(cfg, run_dir; args = ["--solver.output_currents=all"])   # command line wins
    @test cfg["solver"]["output_currents"] == "all"
    @test_throws Exception load_config(GA_CONFIG_DIR; use_local = false, args = ["--solver.output_currents=inhibitory"])
    c = load_config(GA_CONFIG_DIR; use_local = false, args = ["--fitness.width_weights=[1.0, 0.0, 1.0]",
                                                              "--fitness.width_from_generation=30"])
    @test fitness_options_from_config(c).width_weights == (1.0, 0.0, 1.0)
    @test ga_settings_from_config(c; project_root = "/x").width_from_generation == 30
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = ["--fitness.width_weights=[1.0]"])
    @test load_config(GA_CONFIG_DIR; use_local = false,
                      args = ["--fitness.width_weight=1"])["fitness"]["width_weight"] == 1.0
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false,
                                         args = ["--fitness.width_weight=-1"])
    # the E-beta term: on in config/ga/fitness.toml; a carried-on run keeps its own (0 if saved before it)
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    @test fitness_options_from_config(cfg).e_beta_weight == 1.0
    @test fitness_options_from_config(cfg).e_beta_band == (13.0, 30.0)
    @test fitness_options_from_config(cfg).beta_share_target == 0.5
    @test fitness_options_from_config(cfg).near_hopf_weight == 1.0
    @test fitness_options_from_config(cfg).rates_weight == 1.0
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nwidth_weight = 1.0\n")
    keep_e_beta_of_run!(cfg, run_dir)
    @test cfg["fitness"]["e_beta_weight"] == 0.0 && cfg["fitness"]["beta_share_target"] == 0.0
    @test cfg["fitness"]["near_hopf_weight"] == 0.0 && cfg["fitness"]["rates_weight"] == 0.0
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\ne_beta_weight = 0.5\ne_beta_band = [15.0, 25.0]\n")
    keep_e_beta_of_run!(cfg, run_dir)
    @test cfg["fitness"]["e_beta_weight"] == 0.5 && cfg["fitness"]["e_beta_band"] == [15.0, 25.0]
    cfg["fitness"]["e_beta_weight"] = 2.0
    keep_e_beta_of_run!(cfg, run_dir; args = ["--fitness.e_beta_weight=2"])     # command line wins
    @test cfg["fitness"]["e_beta_weight"] == 2.0
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = ["--fitness.e_beta_band=[30.0, 13.0]"])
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
    # racing scores the same from the statistics in memory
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

@testset "HMM options from config" begin
    cfg = Dict("hmm" => Dict("new_fs" => 100, "lags" => 7, "n_states" => 4,
                             "band" => [15, 25], "gamma_thresh" => 0.5))
    o = hmm_options_from_config(cfg)
    @test Dict(pairs(o)) == Dict(:new_fs => 100, :lags => 7, :K => 4,
                                 :gamma_thresh => 0.5, :band => (15, 25))
    @test hmm_options_from_config(Dict{String,Any}()) == NamedTuple()
    training = hmm_options_from_config(Dict("hmm" => Dict("init_repeats" => 2, "tolerance" => 1e-4)))
    @test training == (hmm_options = (initrep = 2, tol = 1e-4),)
end

@testset "HMM burst statistics" begin
    rng = MersenneTwister(4)
    fs = 200
    X = permutedims(reduce(hcat, [bursty_signal(60 * fs, fs; rng) for _ in 1:3]))
    s = hmm_burst_stats(X, fs; seed = 1)
    @test length(s.duration) == 3
    ok = .!s.collapsed
    @test any(ok)
    @test all(s.duration[ok] .> 0) && all(s.num_bursts[ok] .> 0)
    @test all(s.power[ok] .> 0) && all(s.interval[ok] .> 0)

    # a large mean (the model's output has one) must not change the statistics
    with_offset = hmm_burst_stats(X .+ 200 .* std(X), fs; seed = 1)
    for name in (:duration, :power, :num_bursts, :interval)
        @test getproperty(with_offset, name) ≈ getproperty(s, name) rtol = 1e-6 nans = true
    end

    # a trial with no separate bursts (HMM collapsed) counts as a rate of 0, not as missing
    steady = permutedims([sin(2π * 36 * t / fs) for t in 1:60 * fs] .+ 1e-3 .* randn(rng, 60 * fs))
    @test only(hmm_burst_stats(steady, fs; seed = 1).collapsed)
    @test only(burst_stats_of_trials(steady, fs, 1:1).num_bursts) == 0

    dir = mktempdir()
    save_phenotype_bursts(dir, X, fs, burst_options)
    for suffix in values(BURST_STAT_SUFFIXES)
        @test isfile(joinpath(dir, "pop_current_$suffix.txt"))
    end
    @test vec(readdlm(joinpath(dir, "pop_current_burst_duration.txt"))) ≈ s.duration nans = true

    # A trial the HMM cannot analyse (here a constant one) gets NaN statistics
    # and a log line; the other trials of the phenotype are still scored.
    X_bad = vcat(X, zeros(1, size(X, 2)))
    dir_bad = mktempdir()
    s_bad = save_phenotype_bursts(dir_bad, X_bad, fs, burst_options)
    @test s_bad.failed == [false, false, false, true]
    @test s_bad.duration[1:3] ≈ s.duration nans = true
    @test isnan(s_bad.duration[4])
    @test any(l -> occursin("burst detection failed on 1 of 4 trials", l), readlines(LOGFILE[]))
    @test any(l -> occursin("reason: data are constant", l), readlines(LOGFILE[]))

    # MEG reference: one .mat stored time × regions, one .jld2 regions × time
    raw = mktempdir()
    matwrite(joinpath(raw, "a.mat"), Dict("VE" => permutedims(X)))
    jldsave(joinpath(raw, "b.jld2"); VE = X)
    matwrite(joinpath(raw, "b.mat"), Dict("VE" => X))      # .jld2 copy is preferred
    files = meg_files(raw)
    @test basename.(files) == ["a.mat", "b.jld2"]
    @test size(load_meg_matrix(files[1]; varname = "VE")) == size(X)
    out = mktempdir()
    ref = meg_reference_stats(files, fs, burst_options; varname = "VE", outdir = out)
    @test size(ref.duration) == (2, 3)
    @test ref.duration[1, :] ≈ s.duration nans = true
    @test size(readdlm(joinpath(out, "real_data_burst_duration.txt"))) == (2, 3)
    @test readlines(joinpath(out, "real_data_files.txt")) == ["a.mat", "b.jld2"]
    # the model and the MEG side are identical here, so the fitness is 0
    @test calculate_fitness(out, dir) ≈ 0 atol = 1e-12
end

include(joinpath(@__DIR__, "..", "ThresholdBursts", "test", "runtests.jl"))

@testset "noise with the spectrum of a recording" begin
    signals = permutedims(reduce(hcat, [bursty_signal(1000, 100; rng = MersenneTwister(k)) for k in 1:2]))
    for n in (1000, 999)
        noise = phase_shuffled(signals[:, 1:n], Xoshiro(1))
        for row in 1:2
            @test abs.(DSP.rfft(noise[row, :])) ≈ abs.(DSP.rfft(signals[row, 1:n]))
            @test abs(cor(noise[row, :], signals[row, 1:n])) < 0.3
        end
    end
    @test region_correlation([1.0, 2.0, NaN, 4.0], [10.0, 20.0, 5.0, 90.0]) ≈ 1
    @test isnan(region_correlation([1.0, NaN, 3.0], [1.0, 2.0, 3.0]))
end

@testset "power spectra and the beta peak" begin
    frequencies = collect(0:0.25:60)
    peak(centre, width) = 1 ./ (1 .+ ((frequencies .- centre) ./ (width / 2)) .^ 2)     # Lorentzian: `width` at half height
    @test spectral_peak(frequencies, peak(20, 3)).frequency == 20
    @test spectral_peak(frequencies, peak(20, 3)).width ≈ 3 atol = 0.05
    @test isnan(spectral_peak(frequencies, 1 ./ (1 .+ frequencies)).frequency)           # falls all the way: no peak
    @test spectral_peak(frequencies, 2 .+ peak(20, 3)).frequency == 20                   # a peak, but never down to half
    @test isnan(spectral_peak(frequencies, 2 .+ peak(20, 3)).width)
    @test effective_bandwidth(frequencies, ones(length(frequencies))) ≈ 17.25        # 69 bins of 0.25 Hz
    @test effective_bandwidth(frequencies, peak(20, 1)) < effective_bandwidth(frequencies, peak(20, 3)) < 10

    fs = 600
    f, powers = power_spectra(permutedims([sin.(2π * 20 .* (1:60fs) ./ fs) sin.(2π * 11 .* (1:60fs) ./ fs)]), fs)
    @test size(powers) == (2, length(f))
    @test f[argmax(powers[1, :])] == 20 && f[argmax(powers[2, :])] == 11
    @test sum(powers[1, :]) * (f[2] - f[1]) ≈ 0.5 rtol = 0.01                        # a sine's variance
end

@testset "excess over noise with the same spectrum" begin
    # off by default; asked for by naming an excess statistic, and only with the threshold method
    plain = load_config(GA_CONFIG_DIR; use_local = false)
    @test burst_options_from_config(plain).n_surrogates == 0
    excess_args = ["--bursts.method=threshold", "--bursts.n_surrogates=3",
                   "--fitness.stats=[\"duration_excess\", \"power_excess\", \"num_bursts\"]"]
    cfg = load_config(GA_CONFIG_DIR; use_local = false, args = excess_args)
    options = burst_options_from_config(cfg)
    @test options.n_surrogates == 3
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = excess_args[2:3])
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = ["--bursts.n_surrogates=0"])

    # planted bursts (rows 1-4) and noise with their spectrum (rows 5-8)
    fs = 200
    bursty = permutedims(reduce(hcat, [bursty_signal(120 * fs, fs; rng = MersenneTwister(k)) for k in 1:4]))
    X = [bursty; phase_shuffled(bursty, Xoshiro(1))]
    raw = burst_stats(X, fs, merge(options, (; n_surrogates = 0)))
    stats = burst_stats(X, fs, options)
    @test !haskey(raw, :duration_excess) && all(isequal(stats[name], raw[name]) for name in keys(raw))
    @test all(stats.power_excess[1:4] .> 0)
    @test mean(stats.power_excess[1:4]) > 5 * abs(mean(stats.power_excess[5:8]))
    @test isequal(burst_stats(X, fs, options; threaded = false).duration_excess, stats.duration_excess)
    # the excess is the statistic minus the mean of 3 noises, made at the detector's 100 Hz
    resampled = permutedims(resample_signal(X[2, :], fs, 100.0))
    rng = Xoshiro(hash(("burst noise", 2)))
    noise = [burst_stats(phase_shuffled(resampled, rng), 100.0, merge(options, (; n_surrogates = 0))) for _ in 1:3]
    @test stats.duration_excess[2] ≈ raw.duration[2] - mean(only(found.duration) for found in noise)
    # a trial's noise doesn't depend on its batch; an unusable row stays NaN and doesn't stop the others
    @test burst_stats(X[3:4, :], fs, options; seed_offset = 2).num_bursts_excess ≈ stats.num_bursts_excess[3:4]
    with_bad = burst_stats([X[1:1, :]; fill(NaN, 1, size(X, 2))], fs, options)
    @test with_bad.duration_excess[1] ≈ stats.duration_excess[1] && isnan(with_bad.duration_excess[2])

    # MEG reference, model files and fitness, with raw and excess statistics side by side
    root, model = mktempdir(), mktempdir()
    recording = joinpath(root, "recording.jld2")
    jldsave(recording; VE = X)
    meg = meg_reference_dir(root, cfg)
    meg_reference_stats([recording], fs, options; outdir = meg)
    save_reference_settings(meg, cfg)
    write_burst_stats(model, stats)
    chosen = fitness_options_from_config(cfg)
    @test check_meg_reference(meg; stats = chosen.stats) === nothing
    terms = fitness_terms(meg, model; chosen..., e_beta_weight = 0.0, near_hopf_weight = 0.0, rates_weight = 0.0)
    @test keys(terms) == (:duration_excess, :power_excess, :num_bursts,
                          :duration_excess_width, :power_excess_width, :num_bursts_width)
    @test sum(terms) ≈ 0 atol = 1e-10
    write_burst_stats(model, map(values -> values isa Vector{Float64} ? values .+ 1 : values, stats))
    reference = meg_reference(meg; chosen..., e_beta_weight = 0.0, near_hopf_weight = 0.0, rates_weight = 0.0)
    @test fitness_of_trials(reference, map(values -> values isa Vector{Float64} ? values .+ 1 : values, stats), 1:8) ≈
          calculate_fitness(meg, model; chosen..., e_beta_weight = 0.0, near_hopf_weight = 0.0, rates_weight = 0.0)
    @test short_stat(:duration_excess) == "durx" && short_stat(:num_bursts_excess_width) == "ratx_w"

    # the reference must be made with as many noises as the model's, but only when the excess is used
    @test check_reference_settings(meg, cfg) === nothing
    more = deepcopy(cfg)
    more["bursts"]["n_surrogates"] = 4
    @test_throws ArgumentError check_reference_settings(meg, more)
    more["fitness"]["stats"] = ["duration"]
    @test check_reference_settings(meg, more) === nothing
    # a carried-on run keeps its number of noises
    save_config_used(cfg, root)
    @test keep_bursts_of_run!(load_config(GA_CONFIG_DIR; use_local = false), root)["bursts"]["n_surrogates"] == 3
end

@testset "threshold burst method" begin
    args = ["--bursts.method=threshold", "--threshold.percentile=80", "--threshold.min_duration_ms=120"]
    cfg = load_config(GA_CONFIG_DIR; use_local = false, args)
    options = burst_options_from_config(cfg)
    @test options.method === :threshold && options.threshold.rule === :percentile
    @test options.threshold.envelope === :wavelet
    @test options.threshold.percentile == 80 && options.threshold.band == (13.0, 30.0)
    @test burst_sampling_rate(options) == 100
    @test burst_options_from_config(load_config(GA_CONFIG_DIR; use_local = false)).method === :hmm
    for bad in ("--bursts.method=wavelet", "--threshold.percentile=100", "--threshold.rule=mean",
                "--threshold.band=[13, 60]",
                "--threshold.envelope=square", "--threshold.peak_halfwidth=20")
        @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = [bad])
    end
    # handed to another program as options, the settings come out the same
    again = load_config(GA_CONFIG_DIR; use_local = false, args = burst_override_args(cfg))
    @test all(again[section] == cfg[section] for section in BURST_SECTIONS)

    # both methods return the same fields, so either fits the GA
    fs = 200
    rng = MersenneTwister(4)
    X = permutedims(reduce(hcat, [bursty_signal(60 * fs, fs; rng) for _ in 1:3]))
    stats = burst_stats(X, fs, options)
    @test keys(stats) == keys(burst_stats(X, fs, burst_options))
    @test stats.duration == detect_bursts(X, fs; options.threshold...).duration
    @test all(stats.duration .>= 120) && !any(stats.collapsed) && !any(stats.failed)
    @test_throws ArgumentError burst_stats(X, fs, merge(options, (method = :wavelet,)))

    # each method has its own reference folder, with the settings it was made with
    root, dir = mktempdir(), mktempdir()
    @test meg_reference_dir("/x", "hmm") == "/x/meg_data"
    @test ga_settings_from_config(cfg; project_root = "/x").meg_data_dir == "/x/meg_data/threshold"
    raw = joinpath(root, "recording.jld2")
    jldsave(raw; VE = X)
    out = meg_reference_dir(root, cfg)
    reference = meg_reference_stats([raw], fs, options; outdir = out)
    save_reference_settings(out, cfg)
    @test vec(reference.duration) == stats.duration
    save_phenotype_bursts(dir, X, fs, options)
    @test calculate_fitness(out, dir) ≈ 0 atol = 1e-12
    @test check_reference_settings(out, cfg) === nothing
    changed = deepcopy(cfg)
    changed["threshold"]["percentile"] = 90.0
    @test_throws ArgumentError check_reference_settings(out, changed)
    changed["bursts"]["method"] = "hmm"
    @test check_reference_settings(out, changed) === nothing

    # a carried-on run keeps its method and settings; one saved before the choice existed used the HMM
    run_dir = mktempdir()
    save_config_used(cfg, run_dir)
    fresh() = load_config(GA_CONFIG_DIR; use_local = false)
    @test keep_bursts_of_run!(fresh(), run_dir)["threshold"] == cfg["threshold"]
    @test keep_bursts_of_run!(fresh(), run_dir)["bursts"]["method"] == "threshold"
    @test keep_bursts_of_run!(fresh(), run_dir; args = ["--bursts.method=hmm"])["bursts"]["method"] == "hmm"
    # a threshold run saved before there were wavelets used the Hilbert envelope
    write(joinpath(run_dir, "config_latest.toml"), "[bursts]\nmethod = \"threshold\"\n[threshold]\npercentile = 80.0\n")
    @test keep_bursts_of_run!(fresh(), run_dir)["threshold"]["envelope"] == "hilbert"
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nwidth_weight = 1.0\n")
    @test keep_bursts_of_run!(deepcopy(cfg), run_dir)["bursts"]["method"] == "hmm"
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
    @test s.population_size == 60 && s.out_dir == "/p/CMAES_from_ga" && s.sigma0 == 0.04
    # start = "ga_best" with no GA run falls back to the centre, with a warning
    @test s.start == fill(0.5, 25) && s.start_file == ""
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

if get(ENV, "GA_TEST_FAST", "0") != "1"
@testset "ABC-SMC" begin
    rng = Xoshiro(3)
    n_genes = length(GA_PARAM_ORDER)

    # weighted covariance: equal weights give the (uncorrected) sample covariance
    X = rand(rng, 3, 50)
    @test weighted_covariance(X, fill(1 / 50, 50)) ≈ cov(X; dims = 2, corrected = false)
    # a particle with weight 1 alone has no spread
    @test all(iszero, weighted_covariance(X, [1.0; zeros(49)]))

    @test effective_sample_size(fill(0.25, 4)) ≈ 4
    @test effective_sample_size([1.0, 0, 0, 0]) ≈ 1
    @test log_sum_exp([-1000.0, -1000.0]) ≈ -1000 + log(2)
    @test log_sum_exp([1.0, 2.0, 3.0]) ≈ log(sum(exp, [1.0, 2.0, 3.0]))
    @test is_accepted(0.5, 1.0) && !is_accepted(1.5, 1.0) && is_accepted(3.0, Inf) && !is_accepted(PENALTY_FITNESS, Inf)

    # prior coordinates: with "parameters" u is the linear position between the bounds,
    # so a log-coded parameter's gene sits high (u = 0.5 is the middle value, near the top decade)
    log_gene = findfirst(==(:ΔE), collect(GA_PARAM_ORDER))     # log-coded over more than a decade (not gene 1 or 2, which the toy problem fits)
    linear_gene = findfirst(!is_log_scaled, collect(GA_PARAM_ORDER))
    low, high = PARAM_BOUNDS[GA_PARAM_ORDER[log_gene]]
    middle = prior_to_chromosome(fill(0.5, n_genes), "parameters")
    @test decode_param(GA_PARAM_ORDER[log_gene], middle[log_gene]) ≈ (low + high) / 2
    @test middle[log_gene] > 0.7 && middle[linear_gene] ≈ 0.5
    @test prior_to_chromosome(fill(0.3, n_genes), "genes") == fill(0.3, n_genes)
    point = rand(rng, n_genes)
    for prior in ("parameters", "genes")
        @test chromosome_to_prior(prior_to_chromosome(point, prior), prior) ≈ point
    end
    @test_throws ArgumentError prior_to_chromosome(point, "flat")

    # the kernel: twice each gene's weighted variance; proposals stay inside the box
    population = ABCPopulation(rand(rng, n_genes, 40), fill(1 / 40, 40), rand(rng, 40),
                               [rand(rng, 3) for _ in 1:40], 1.0)
    kernel = perturbation_kernel(population)
    @test kernel.scales .^ 2 ≈ 2 .* diag(weighted_covariance(population.particles, population.weights))
    @test all(inside_unit_box(propose(rng, population, kernel)) for _ in 1:200)
    # normal CDF against known values
    @test normal_cdf(0) ≈ 0.5 atol = 1e-6
    @test normal_cdf(1.96) ≈ 0.9750021 atol = 1e-6
    @test normal_cdf(-1) ≈ 0.1586553 atol = 1e-6
    # the truncated kernel is a density on the box: it integrates to 1 per gene, also at the edge
    one_gene = PerturbationKernel([0.3])
    grid = range(0, 1; length = 20_001)
    for centre in (0.5, 0.0, 0.9)
        @test sum(exp(log_kernel_density([x], [centre], one_gene)) for x in grid) * step(grid) / sqrt(2π) ≈ 1 atol = 1e-3
    end
    # and perturb draws from it: at the edge the steps all point inwards
    draws = [only(perturb(rng, [0.0], one_gene)) for _ in 1:20_000]
    @test all(>=(0), draws) && abs(mean(draws) - 0.3 * sqrt(2 / π)) < 0.01      # half-normal mean
    @test next_epsilon(population, 0.5) ≈ median(population.distances)
    @test next_epsilon(population, 0.5; min_epsilon = 2.0) == 2.0

    # A toy problem with a known answer. Distance = |gene1 - 0.3| + |gene2 - 0.7|, no noise:
    # at tolerance epsilon the posterior is uniform on that diamond around (0.3, 0.7), and every
    # other gene keeps its prior (uniform in the genes). The weights must keep those genes
    # uniform (mean 0.5, std 1/√12 ≈ 0.29) although the proposals come from perturbed particles.
    toy_distance(genes) = abs(genes[1] - 0.3) + abs(genes[2] - 0.7)
    scored_batches = Int[]
    function toy_scores(chromosomes, batch, epsilon)
        push!(scored_batches, batch)
        return [(toy_distance(c), [abs(c[1] - 0.3), abs(c[2] - 0.7)]) for c in chromosomes]
    end
    population = nothing
    epsilons = Float64[]
    for gen in 1:6
        epsilon = population === nothing ? Inf : next_epsilon(population, 0.5)
        population, n_proposed = abc_generation(toy_scores, population, epsilon; n_particles = 300,
                                                batch_size = 100, seed = 1, gen, prior = "genes")
        push!(epsilons, epsilon)
        @test length(population) == 300 && n_proposed % 100 == 0
        @test sum(population.weights) ≈ 1 && all(>(0), population.weights)
        @test all(population.distances .<= epsilon)
        @test population.terms[1] ≈ [abs(population.particles[1, 1] - 0.3), abs(population.particles[2, 1] - 0.7)]
    end
    @test issorted(epsilons; rev = true) && epsilons[end] < 0.15
    w = Weights(population.weights)
    @test abs(mean(population.particles[1, :], w) - 0.3) < 0.02
    @test abs(mean(population.particles[2, :], w) - 0.7) < 0.02
    @test maximum(abs.(population.particles[1:2, :] .- [0.3, 0.7])) <= epsilons[end]
    other_genes = vec(population.particles[3:end, :])
    other_weights = Weights(repeat(population.weights', n_genes - 2)[:])
    @test abs(mean(other_genes, other_weights) - 0.5) < 0.05
    @test abs(std(other_genes, other_weights; corrected = false) - 1 / sqrt(12)) < 0.04
    @test effective_sample_size(population.weights) > 50
    # with the "parameters" prior every parameter the toy ignores keeps that prior: uniform in
    # prior coordinates, whatever its gene coding, and the weights stay healthy
    parameters_population = nothing
    for gen in 1:4
        epsilon = parameters_population === nothing ? Inf : next_epsilon(parameters_population, 0.5)
        parameters_population, _ = abc_generation(toy_scores, parameters_population, epsilon; n_particles = 300,
                                                  batch_size = 100, seed = 2, gen, prior = "parameters")
    end
    parameters_weights = Weights(parameters_population.weights)
    @test abs(mean(parameters_population.particles[log_gene, :], parameters_weights) - 0.5) < 0.06
    κSEE = findfirst(==(:κSEE), GA_PARAM_ORDER)     # linearly coded
    @test abs(mean(parameters_population.particles[κSEE, :], parameters_weights) - 0.5) < 0.06
    @test effective_sample_size(parameters_population.weights) > 50

    # the same seed proposes the same chromosomes (what lets a stopped run reuse its batches)
    again, _ = abc_generation(toy_scores, nothing, Inf; n_particles = 5, batch_size = 5, seed = 7, gen = 1, prior = "genes")
    once_more, _ = abc_generation(toy_scores, nothing, Inf; n_particles = 5, batch_size = 5, seed = 7, gen = 1, prior = "genes")
    @test again.particles == once_more.particles
    # a tolerance nothing can reach gives up after max_proposals
    impossible, n_proposed = abc_generation(toy_scores, population, -1.0; n_particles = 10, batch_size = 10,
                                            seed = 1, gen = 7, prior = "genes", max_proposals = 30)
    @test impossible === nothing && n_proposed == 30

    # settings, batch scores and populations on disk
    cfg = load_config(GA_CONFIG_DIR; use_local = false, args = ["--abc.n_particles=50", "--abc.min_acceptance_rate=0.07"])
    settings = abc_settings_from_config(cfg; project_root = "/x")
    @test settings.out_dir == "/x/ABC_data" && settings.n_particles == 50
    @test settings.solver_parameters.num_trials == cfg["ga"]["num_trials"]
    @test max_proposals_per_generation(settings) == 720       # 50 / 0.07 = 715 → whole batches of 20
    first_trials, cutoff = early_reject_cutoff(settings, 2.0)
    @test first_trials == cfg["early_stop"]["first_trials"] && cutoff > 2.0
    @test early_reject_cutoff(settings, Inf) == (0, Inf)
    @test early_reject_cutoff(merge(settings, (early_reject = false,)), 2.0) == (0, Inf)

    dir = mktempdir()
    chromosomes = [rand(rng, n_genes) for _ in 1:3]
    proposals = [ABCProposal(4, i, chromosomes[i], i == 2 ? PENALTY_FITNESS : 0.5i, i == 2 ? Float64[] : [0.1, 0.2],
                             i == 2 ? "simulation blew up" : "") for i in 1:3]
    path = save_batch_scores(joinpath(dir, "batch_scores.json"), proposals)
    loaded = load_batch_scores(path, 4, chromosomes)
    @test [p.distance for p in loaded] == [p.distance for p in proposals] && loaded[2].error == "simulation blew up"
    @test loaded[3].terms == [0.1, 0.2] && loaded[1].chromosome == chromosomes[1]
    @test load_batch_scores(path, 4, reverse(chromosomes)) === nothing      # other proposals: score again
    @test load_batch_scores(joinpath(dir, "none.json"), 4, chromosomes) === nothing

    path = save_abc_population(joinpath(dir, "population.json"), population; generation = 6, n_proposed = 900,
                               term_names = (:duration, :power), prior = "genes")
    reloaded, generation = load_abc_population(path, "genes")
    @test_throws ArgumentError load_abc_population(path, "parameters")
    @test generation == 6 && reloaded.particles == population.particles && reloaded.weights == population.weights
    @test reloaded.terms == population.terms && reloaded.epsilon == population.epsilon
    summary = abc_summary(population, 6, 900, (:duration, :power), "genes"; elapsed = 60)
    @test occursin("300 particles accepted from 900 proposals", summary) && occursin("κSEE", summary)
    write_particles_csv(joinpath(dir, "particles.csv"), population, (:duration, :power), "genes")
    lines = readlines(joinpath(dir, "particles.csv"))
    @test length(lines) == 301 && startswith(lines[1], "particle,weight,distance,duration,power,σE")
    write_proposals_csv(joinpath(dir, "proposals.csv"), proposals, 1.2, (:duration, :power))
    lines = readlines(joinpath(dir, "proposals.csv"))
    @test length(lines) == 4 && occursin(",true,", lines[2]) && occursin(",false,", lines[3]) && occursin(",false,", lines[4])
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

    # racing: trials 1-2, then 3, then 4. The elite runs all 4 and gets the
    # fitness of a single-batch evaluation; the far-off phenotypes are dropped.
    pop3 = [from_chromosome_phenotype(copy(ph.chromosome), 0), from_chromosome_phenotype(copy(ph.chromosome), 0)]
    pop3[1].elite = true
    racing = (enabled = true, first_trials = 2, batch_trials = 1, max_trials = 4,
              n_leaders = 1, confidence = 0.5, n_bootstrap = 50)
    sp_one = SolverParameters(sp.dt, sp.time_span, sp.time_range, 1)   # num_trials is replaced by max_trials
    out = IOBuffer()
    fit3, stopped3, partials3 = race_generation!(pop3, joinpath(root, "Gen2"), sp_one, meg, 100;
                                                 seed = 7, gen = 2, racing, io = out)
    printed = String(take!(out)); print(printed)
    @test fit3[1] ≈ full.fitness && !stopped3[1] && isnan(partials3[1])
    @test fit3[2] ≈ full.fitness && !stopped3[2]          # tied with the elite: never clearly worse
    @test occursin("racing: 2 trials", printed) && occursin("Round 3 (trials 4-4)", printed)
    @test length(vec(readdlm(joinpath(root, "Gen2", "Phenotype2", "pop_current_burst_duration.txt")))) == 4
    @test all(p -> length(p.fitness_history) == 1, pop3)
    # a different phenotype against the better of the two as elite: the worse one is dropped
    other, other_full = nothing, nothing
    for _ in 1:20
        other = random_phenotype()
        other_full = evaluate_phenotype(other, joinpath(root, "other"), sp, meg, 100; seed = 7)
        other_full.err === nothing && abs(other_full.fitness - full.fitness) > 0.2 && break
    end
    better, worse = other_full.fitness < full.fitness ? (other, ph) : (ph, other)
    pop4 = [from_chromosome_phenotype(copy(p.chromosome), 0) for p in (better, worse)]
    pop4[1].elite = true
    fit4, stopped4, partials4 = race_generation!(pop4, joinpath(root, "Gen3"), sp_one, meg, 100;
                                                 seed = 7, gen = 3, racing, io = out)
    printed = String(take!(out)); print(printed)
    @test fit4[1] ≈ min(full.fitness, other_full.fitness)
    @test stopped4 == [false, true] && fit4[2] == PENALTY_FITNESS && isfinite(partials4[2])
    # after the first or the second round, depending on which random phenotypes were drawn
    dropped_after = match(r"dropped after (\d) trials", printed)
    @test dropped_after !== nothing && dropped_after[1] in ("2", "3")
    @test length(vec(readdlm(joinpath(root, "Gen3", "Phenotype2", "pop_current_burst_duration.txt")))) ==
          parse(Int, dropped_after[1])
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

@testset "GA to network pipeline" begin
    settings = merge(settings_from_section(
        check_config(read_config_files(GA_CONFIG_DIR)), "pipeline", DEFAULT_PIPELINE_SETTINGS),
        (target_fitness = 0.0, max_generations = 50, plateau_generations = 3, plateau_tolerance = 0.02))

    # only phenotypes scored min_evaluations times count, so one lucky score can't win
    lucky = random_phenotype(); lucky.fitness_history = [0.5]
    steady = random_phenotype(); steady.fitness_history = [1.0, 1.1, 0.9]
    @test best_elite([lucky, steady]; min_evaluations = 3)[2] == 2
    @test best_elite([lucky]; min_evaluations = 3) == (nothing, nothing)

    # plateau: drops under 2% (or a mean that rises) don't count as improvement
    @test generations_without_improvement([2.0, 1.5, 1.49, 1.48]; tolerance = 0.02) == 2
    @test generations_without_improvement([NaN, NaN, 2.0]; tolerance = 0.02) == 0
    @test switch_reason([2.0, 1.5, 1.49, 1.48], settings; n_generations_done = 4) === nothing
    @test startswith(switch_reason([2.0, 1.5, 1.49, 1.48, 1.6], settings; n_generations_done = 5), "plateau")
    @test switch_reason([NaN, NaN, NaN, NaN], settings; n_generations_done = 4) === nothing

    # target, then maximum number of generations
    @test startswith(switch_reason([2.0, 0.85], merge(settings, (target_fitness = 0.9,));
                                   n_generations_done = 2), "target reached")
    @test startswith(switch_reason([2.0, 1.0], settings; n_generations_done = 50), "maximum")
    @test switch_reason([2.0, 1.0], merge(settings, (plateau_generations = 0,)); n_generations_done = 49) === nothing

    # the state file round-trips, NaN included
    path = joinpath(mktempdir(), "pipeline_state.json")
    state = load_pipeline_state(path)
    @test state["stage"] == "ga" && isempty(state["generations"])
    append!(state["generations"], [1, 2]); append!(state["best_means"], [NaN, 1.25])
    save_pipeline_state(path, state)
    loaded = load_pipeline_state(path)
    @test loaded["generations"] == [1, 2] && isnan(loaded["best_means"][1]) && loaded["best_means"][2] == 1.25

    # emails are skipped when [email] is off
    @test send_pipeline_email(DEFAULT_EMAIL_SETTINGS, "subject", "body") === nothing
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
    @test isfile(joinpath(root, "gen_info.json"))
    @test filesize(joinpath(root, "GA_data", "generations", "Gen1", "violins.png")) > 10_000
    @test all(ph -> length(only(ph.objective_history)) == 3, pop)
    @test [sum(only(ph.objective_history)) for ph in pop if ph.fitness_history[1] < PENALTY_FITNESS] ≈
          [ph.fitness_history[1] for ph in pop if ph.fitness_history[1] < PENALTY_FITNESS]

    # the same generation with NSGA-II selection
    s_nsga2 = merge(s, (mode = :nsga2, nsga2 = (dominance_tolerance = 0.0, pick = :knee),
                        ga_data_dir = joinpath(root, "GA_nsga2"), plots = false))
    out = IOBuffer()
    nxt = run_ga!([random_phenotype() for _ in 1:4], 1:1, s_nsga2; io = out)
    printed = String(take!(out))
    @test occursin("selection by Pareto front", printed) && occursin("Pareto front 1:", printed)
    @test isfile(joinpath(root, "GA_nsga2", "generations", "Gen1", "pareto_front.csv"))
    csv = readlines(joinpath(root, "GA_nsga2", "progress.csv"))
    @test length(csv) == 2 && endswith(csv[1], "pareto_front_size,picked_phenotype,picked_mean_fitness")
    @test length(nxt) == 4 && nxt[1].elite

    # stop_after (pipeline.jl) ends the GA once a generation is saved, returning it as evaluated
    s_stop = merge(s, (ga_data_dir = joinpath(root, "GA_stop"), plots = false))
    stopped_at = Int[]
    evaluated = run_ga!([random_phenotype() for _ in 1:4], 1:3, s_stop; io = IOBuffer(),
                        stop_after = (gen, population) -> (push!(stopped_at, gen); true))
    @test stopped_at == [1] && all(ph -> length(ph.fitness_history) == 1, evaluated)
    @test isdir(joinpath(root, "GA_stop", "generations", "Gen1")) && !isdir(joinpath(root, "GA_stop", "generations", "Gen2"))

    # ABC-SMC: same pipeline, two tiny generations, and a rerun that carries on
    abc = (n_particles = 3, batch_size = 3, num_generations = 2, epsilon_quantile = 0.9, min_epsilon = 0.0,
           min_acceptance_rate = 0.34, prior = "parameters", early_reject = true, seed = 1,
           out_dir = joinpath(root, "ABC"), solver_parameters = sp, sampling_rate = 100, meg_data_dir = meg,
           early_stop = (enabled = true, first_trials = 1, rule = :margin, margin = 1.5, noise_cv = 0.03,
                         measure_noise = false, n_sigmas = 3.0, quantile = 0.75, min_reference = 1))
    out = IOBuffer()
    result = run_abc!(abc; io = out)
    printed = String(take!(out)); print(printed)
    gen1 = joinpath(root, "ABC", "generations", "Gen1")
    @test occursin("ABC-SMC generation 1: epsilon none (prior)", printed)
    @test isfile(joinpath(gen1, "population.json")) && isfile(joinpath(gen1, "batch1", "batch_scores.json"))
    @test length(readlines(joinpath(gen1, "particles.csv"))) == 4
    @test isfile(joinpath(gen1, "batch1", "Phenotype1", "phenotype1.json"))
    # generation 2 either fills its population or gives up within 9 proposals
    gen2_done = isfile(joinpath(root, "ABC", "generations", "Gen2", "population.json"))
    @test gen2_done ? length(result) == 3 : occursin("ABC-SMC stopped in generation 2", printed)
    @test length(readlines(joinpath(root, "ABC", "progress.csv"))) == (gen2_done ? 3 : 2)
    # a rerun after generation 1 reuses every batch it scored
    out = IOBuffer()
    run_abc!(abc; restart_gen = 2, io = out)
    @test count(l -> occursin("reusing the scores", l), readlines(LOGFILE[])) >= 1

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
          start_file = "", evaluate_mean = true, seed = 1, stop_spread = 0.0, stagnation_generations = 1,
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
    # Phenotype1 is the starting mean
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
end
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
    # a new fit from an old run gets today's firing-rate settings and weights, but that run's statistics
    fitness_from(saved, args...) = begin
        write(joinpath(run_dir, "config_latest.toml"), "[fitness]\n" * saved)
        cfg = load(args...)
        today = deepcopy(cfg["fitness"])
        keep_fitness_target_of_run!(cfg, run_dir; args)
        keep_e_beta_of_run!(cfg, run_dir; args)
        update_old_fitness!(cfg, run_dir, today; args)["fitness"]
    end
    stats = "stats = [\"duration\", \"power\", \"num_bursts\", \"power_excess\"]\nweights = [1.0, 1.0, 1.0, 0.7]\n"
    fitness = fitness_from(stats)
    @test fitness["weights"] == [0.5, 1.0, 0.5, 0.7] && length(fitness["stats"]) == 4
    @test fitness["rates_weight"] == 1 && fitness["min_rate"] == 1
    # one that has the term but not the floor keeps its weight for the term
    @test (f = fitness_from(stats * "rates_weight = 2.0\n"); f["rates_weight"] == 2 && f["min_rate"] == 1)
    # one that has them all is followed; the command line wins
    fitness = fitness_from(stats * "rates_weight = 0.0\nmin_rate = 0.0\n")
    @test fitness["weights"] == [1.0, 1.0, 1.0, 0.7] && fitness["rates_weight"] == 0 && fitness["min_rate"] == 0
    @test fitness_from("", "--fitness.weights=[1.0, 2.0, 3.0]")["weights"] == [1.0, 2.0, 3.0]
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
    # the score of a CMA-ES run: its last three generations up to the one asked for
    d = mktempdir()
    write(joinpath(d, "progress.csv"), "generation,mean_fitness,median_this_gen\n1,9,9\n2,6,7\n3,5,7\n4,4,7\n5,1,7\n")
    @test cmaes_score(d, 4) == 5 && cmaes_score(d, 1) == 9
    write(joinpath(d, "progress.csv"), "generation,mean_fitness,median_this_gen\n1,NaN,9\n2,NaN,7\n")
    @test cmaes_score(d, 2) == 8
end

@testset "search: progress" begin
    solver(trials, seconds) = SolverParameters(0.01, (0.0, 1000.0 * seconds), 0.0:2.0:(1000.0 * seconds - 2), trials)
    settings = (start = "", n_starts = 2, first_generations = 3)
    sweep = (n_screen = 40, n_samples = 10, solver_parameters = solver(2, 5))
    cmaes = (num_generations = 5, population_size = 4, evaluate_mean = true, solver_parameters = solver(2, 10))
    stages = search_stages(settings, sweep, cmaes)
    @test [stage.kind for stage in stages] == [:screen, :sweep, :cmaes, :cmaes, :cmaes]
    @test [stage.steps for stage in stages] == [40, 10, 15, 15, 10]        # 3 generations of 4 + the mean, then 2 more
    @test [stage.cost for stage in stages] == [SCREEN_COST, 10, 20, 20, 20]
    @test length(search_stages(merge(settings, (; start = "a,b,c")), sweep, cmaes)) == 4
    @test only(search_stages(merge(settings, (; start = "a")), sweep, cmaes)).steps == 25    # one start: all generations
    file = joinpath(mktempdir(), "progress")
    progress = SEARCH_PROGRESS[] = SearchProgress(stages; file)
    try
        @test isnan(seconds_left(progress))
        enter_stage!(progress, 1)
        @test occursin("screen, 0 of 40", read(file, String)) && occursin("not known", read(file, String))
        Threads.@threads for _ in 1:40; progress_step!(); end
        @test stages[1].done == 40 && progress_fraction(progress) ≈ 100 / 1000
        @test progress.work[:screen] == 39 * SCREEN_COST          # the first one, slow from compiling, is not used for the speed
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
    @test worst_rates_penalty(3, 0.0) == WORST_RATES_PENALTY && worst_rates_penalty(3, 1.0) == WORST_RATES_PENALTY + 3 * MAX_RATE_PART
    @test fitness_options_from_config(Dict("fitness" => Dict("min_rate" => 2.0))).min_rate == 2.0
    params, _ = load_phenotype_parameters(joinpath(@__DIR__, "..", "config", "nodes", "igaps_fc.json"))
    rates = resting_rates(params)
    @test length(only(rates)) == 2 && rates_penalty(params) == rates_penalty(only(rates))
    # in the fitness: read from the saved penalty; off by default; racing agrees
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
    # in the fitness: read from the saved penalty; off by default; racing agrees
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

end

include(joinpath(@__DIR__, "test_network.jl"))
