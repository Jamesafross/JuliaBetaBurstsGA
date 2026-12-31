# Tests of reading and checking the settings, and which ones a carried-on run keeps. Run by runtests.jl.

@testset "config" begin
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    s = ga_settings_from_config(cfg; project_root = "/x")
    sp = s.solver_parameters
    @test s.pop_size == cfg["ga"]["population_size"]
    @test s.meg_data_dir == joinpath("/x", "meg_data", "threshold")
    @test s.ga_data_dir == joinpath("/x", "runs", "GA_data")
    other_run = load_config(GA_CONFIG_DIR; use_local = false,
                            args = ["--output.out_dir=GA_data_recording1"])
    @test ga_settings_from_config(other_run; project_root = "/x").ga_data_dir == "/x/runs/GA_data_recording1"
    fs = cfg["solver"]["sampling_rate"]
    @test length(sp.time_range) == cfg["solver"]["trial_duration_ms"] * fs / 1000
    @test first(sp.time_range) > cfg["solver"]["buffer_period"]
    @test sp.num_trials == cfg["ga"]["num_trials"]
    @test s.seed == cfg["ga"]["seed"]
    bad = read_config_files(GA_CONFIG_DIR); bad["ga"]["n_children"] = 10_000
    @test_throws ConfigError check_config(bad)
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

@testset "a run that is carried on keeps its settings" begin
    run_dir = mktempdir()
    current() = load_config(; use_local = false)
    @test keep_settings_of_run!(current(), run_dir)["fitness"] == current()["fitness"]     # a new run
    save_config_used(load_config(; use_local = false, args = ["--fitness.recording=2", "--fitness.scale=meg_mean", "--fitness.match=typical",
                                 "--fitness.stats=[\"duration\",\"power\"]", "--fitness.weights=[2.0,1.0]"]), run_dir)
    kept = keep_settings_of_run!(current(), run_dir)["fitness"]
    @test kept["recording"] == 2 && kept["scale"] == "meg_mean" && kept["match"] == "typical"
    @test kept["stats"] == ["duration", "power"] && kept["weights"] == [2.0, 1.0]
    args = ["--fitness.recording=1"]
    @test keep_settings_of_run!(load_config(; use_local = false, args), run_dir; args)["fitness"]["recording"] == 1
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nscale = \"meg_std\"\n")   # from before recording existed
    @test keep_settings_of_run!(load_config(; use_local = false, args), run_dir)["fitness"]["recording"] == 0
    @test keep_settings_of_run!(load_config(; use_local = false, args = ["--fitness.match=typical"]), run_dir)["fitness"]["match"] == "distribution"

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
        keep_settings_of_run!(load_config(; use_local = false, args), dir; args)["solver"]["output_band"]
    end
    @test band_kept(run_dir) == [2.0, 40.0]
    @test band_kept(run_dir; args = ["--solver.output_band=[1, 45]"]) == [1.0, 45.0]
    @test band_kept(mktempdir()) == [1.0, 48.0]                                # a new run
    write(joinpath(run_dir, "config_latest.toml"), "[solver]\ndt = 0.01\n")
    @test isempty(band_kept(run_dir))
    @test_throws Exception load_config(; use_local = false, args = ["--solver.output_band=[48, 1]"])
end

@testset "presets" begin
    load(args...) = load_config(; use_local = false, args = collect(args))
    today, old = load(), load("--preset=old")
    chosen(cfg) = (cfg["bursts"]["method"], cfg["genotype"]["populations"], cfg["genotype"]["gap_junctions"])
    @test chosen(today) == ("threshold", 3, "inhibitory") && chosen(old) == ("hmm", 2, "all")
    # nothing else differs, and a setting on the command line wins, wherever it stands
    @test old == load("--bursts.method=hmm", "--genotype.populations=2", "--genotype.gap_junctions=all")
    @test chosen(load("--genotype.populations=3", "--preset=old")) == ("hmm", 3, "all")
    @test_throws "choose from: old" load("--preset=older")
    # a network program gives its arguments to config/network too, which has no presets
    @test load_network_config(; use_local = false, args = ["--preset=old"]) == load_network_config(; use_local = false)
end

@testset "settings of removed features" begin
    old = read_config_files(GA_CONFIG_DIR)
    old["ga"]["mode"] = "single"
    old["racing"] = Dict("enabled" => false, "max_trials" => 60)
    old["abc"] = Dict("n_particles" => 100)
    @test check_config(deepcopy(old)) == load_config(; use_local = false)          # off: left out
    @test load_config(; use_local = false, args = ["--genotype.adaptation=false"]) == load_config(; use_local = false)
    for switched_on in (["--ga.mode=nsga2"], ["--racing.enabled=true"], ["--genotype.adaptation=true", "--genotype.populations=3"])
        @test_throws "was removed" load_config(; use_local = false, args = switched_on)
    end
    @test load_network_config(; use_local = false, args = ["--inhibitory_plasticity.enabled=false"]) == load_network_config(; use_local = false)
    @test_throws "was removed" load_network_config(; use_local = false, args = ["--inhibitory_plasticity.enabled=true"])
end

@testset "which run a program takes its settings from" begin
    root = mktempdir()
    old_run = mkpath(joinpath(root, "Old_run"))
    config = "[fitness]\nrates_weight = 2.0\nmin_rate = 0.5\n[solver]\ndt = 0.02\noutput_band = []\n[cmaes]\nnum_trials = 7\n"
    write(joinpath(old_run, "config_latest.toml"), config * "[genotype]\npopulations = 3\n")
    settings(program, args...) = redirect_stdout(devnull) do
        carry_on_settings!(load_config(; use_local = false, args = collect(args)), program, root; args = collect(args))
    end
    untouched = load_config(; use_local = false)
    @test settings("main.jl") == settings("cmaes.jl") == settings("search.jl") == settings("sweep.jl") == untouched
    # the GA carries on in its folder with that run's fitness and node, but simulates as config/ga says
    carried_on = settings("restart.jl", "--output.out_dir=Old_run")
    @test carried_on["genotype"]["populations"] == 3 && carried_on["genotype"]["slow_inputs"] == "excitatory"
    @test carried_on["fitness"]["rates_weight"] == 2 && isempty(carried_on["solver"]["output_band"]) && carried_on["solver"]["dt"] == 0.01
    @test_throws ErrorException settings("restart.jl", "--output.out_dir=Old_run", "--genotype.slow_inputs=all")
    # a new fit from it also simulates like it
    for new_fit in (settings("cmaes.jl", "--cmaes.start=Old_run"), settings("search.jl", "--search.settings_from=Old_run"))
        @test new_fit["solver"]["dt"] == 0.02 && new_fit["fitness"]["min_rate"] == 0.5 && new_fit["cmaes"]["num_trials"] == 0
    end
    # a fit that has started is carried on with the settings it saved
    mkpath(joinpath(root, "New_fit"))
    write(joinpath(root, "New_fit", "config_latest.toml"), replace(config, "2.0" => "3.0"))
    carried_on = settings("search.jl", "--search.start=Old_run", "--search.out_dir=New_fit")
    @test carried_on["fitness"]["rates_weight"] == 3 && carried_on["cmaes"]["num_trials"] == 7
    # so are a CMA-ES run and a sweep, whatever they started from, though today's defaults are others
    node(cfg) = (cfg["genotype"]["populations"], cfg["genotype"]["gap_junctions"])
    @test node(untouched) == (3, "inhibitory")
    two = "[genotype]\npopulations = 2\ngap_junctions = \"all\"\n"
    write(joinpath(root, "New_fit", "config_latest.toml"), "[bursts]\nmethod = \"hmm\"\n" * two)
    for carried_on in (settings("cmaes.jl", "--cmaes.out_dir=New_fit"), settings("sweep.jl", "--sweep.out_dir=New_fit"),
                       settings("search.jl", "--search.out_dir=New_fit"), settings("generation_report.jl", "--output.out_dir=New_fit"),
                       settings("trial_noise.jl", "New_fit", "6"))
        @test node(carried_on) == (2, "all") && carried_on["bursts"]["method"] == "hmm"
    end
    # a new fit from a node of a run takes that node's parameters, but is otherwise as config/ga says
    write(joinpath(mkpath(joinpath(root, "GA_data")), "config_latest.toml"), "[bursts]\nmethod = \"hmm\"\n" * two)
    for new_fit in (settings("cmaes.jl"), settings("cmaes.jl", "--cmaes.start=GA_data/generations/Gen3"),
                    settings("search.jl", "--search.start=GA_data/Gen3/Phenotype1/phenotype1.json, Old_run/Gen1"),
                    settings("rescore_phenotypes.jl", "GA_data/Gen3/Phenotype1/phenotype1.json"))
        @test node(new_fit) == (2, "all") && new_fit["bursts"]["method"] == "threshold"
        @test new_fit["fitness"] == untouched["fitness"]
    end
    @test node(settings("cmaes.jl", "--cmaes.start=")) == node(settings("search.jl")) == (3, "inhibitory")
    @test node(settings("cmaes.jl", "--genotype.gap_junctions=inhibitory")) == (2, "inhibitory")
    # but not one that used a feature that is gone
    write(joinpath(root, "New_fit", "config_latest.toml"), "[genotype]\npopulations = 3\nadaptation = true\n")
    @test_throws "was removed" settings("search.jl", "--search.out_dir=New_fit")
end

@testset "fitness options from config" begin
    o = fitness_options_from_config(Dict{String,Any}())
    @test o == (stats = (:duration, :power, :num_bursts), match = :distribution, scale = :meg_std, weights = (1.0, 1.0, 1.0),
                recording = 0, regions = :all, long_burst_ms = 230.0, recordings = 1, width_weight = 0.0, width_weights = (1.0, 1.0, 1.0),
                e_beta_weight = 0.0, e_beta_band = (13.0, 30.0), beta_share_target = 0.0,
                near_hopf_weight = 0.0, near_hopf_decay_rate = 3.0,
                rates_weight = 0.0, max_rate_E = 10.0, max_rate_S = 20.0, min_rate = 0.0,
                min_rate_E = 0.0, min_loop_gain = 0.0)
    o = fitness_options_from_config(Dict("fitness" => Dict("stats" => ["duration", "interval"],
                                                            "scale" => "none", "weights" => [2, 1],
                                                            "recording" => 2, "width_weight" => 0.5)))
    @test o == (stats = (:duration, :interval), match = :distribution, scale = :none, weights = (2.0, 1.0), recording = 2, regions = :all, long_burst_ms = 230.0, recordings = 1,
                width_weight = 0.5, width_weights = (1.0, 1.0), e_beta_weight = 0.0, e_beta_band = (13.0, 30.0), beta_share_target = 0.0,
                near_hopf_weight = 0.0, near_hopf_decay_rate = 3.0,
                rates_weight = 0.0, max_rate_E = 10.0, max_rate_S = 20.0, min_rate = 0.0,
                min_rate_E = 0.0, min_loop_gain = 0.0)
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
    keep_settings_of_run!(cfg, run_dir)                            # no saved config: new run
    @test cfg["fitness"]["width_weight"] == 1.0
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nscale = \"meg_std\"\n")
    keep_settings_of_run!(cfg, run_dir)
    @test cfg["fitness"]["width_weight"] == 0.0
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nwidth_weight = 0.5\n")
    keep_settings_of_run!(cfg, run_dir)
    @test cfg["fitness"]["width_weight"] == 0.5
    cfg["fitness"]["width_weight"] = 2.0
    keep_settings_of_run!(cfg, run_dir; args = ["--fitness.width_weight=2"])   # command line wins
    @test cfg["fitness"]["width_weight"] == 2.0
    # width_weights and width_from_generation are kept too
    write(joinpath(run_dir, "config_latest.toml"),
          "[fitness]\nwidth_weight = 1.0\nwidth_weights = [1.0, 0.0, 1.0]\nwidth_from_generation = 30\n")
    cfg["fitness"]["width_from_generation"] = 40          # as the command-line override below set it
    keep_settings_of_run!(cfg, run_dir; args = ["--fitness.width_from_generation=40"])
    @test cfg["fitness"]["width_weights"] == [1.0, 0.0, 1.0]
    @test cfg["fitness"]["width_from_generation"] == 40
    # a carried-on run keeps its output_currents ("all" if saved before the setting)
    cfg = load_config(GA_CONFIG_DIR; use_local = false)
    @test cfg["solver"]["output_currents"] == "excitatory"            # config/ga/simulation.toml
    keep_settings_of_run!(cfg, run_dir)
    @test cfg["solver"]["output_currents"] == "all"
    write(joinpath(run_dir, "config_latest.toml"), "[solver]\noutput_currents = \"excitatory\"\n")
    keep_settings_of_run!(cfg, run_dir)
    @test cfg["solver"]["output_currents"] == "excitatory"
    cfg["solver"]["output_currents"] = "all"
    keep_settings_of_run!(cfg, run_dir; args = ["--solver.output_currents=all"])   # command line wins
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
    keep_settings_of_run!(cfg, run_dir)
    @test cfg["fitness"]["e_beta_weight"] == 0.0 && cfg["fitness"]["beta_share_target"] == 0.0
    @test cfg["fitness"]["near_hopf_weight"] == 0.0 && cfg["fitness"]["rates_weight"] == 0.0
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\ne_beta_weight = 0.5\ne_beta_band = [15.0, 25.0]\n")
    keep_settings_of_run!(cfg, run_dir)
    @test cfg["fitness"]["e_beta_weight"] == 0.5 && cfg["fitness"]["e_beta_band"] == [15.0, 25.0]
    cfg["fitness"]["e_beta_weight"] = 2.0
    keep_settings_of_run!(cfg, run_dir; args = ["--fitness.e_beta_weight=2"])     # command line wins
    @test cfg["fitness"]["e_beta_weight"] == 2.0
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = ["--fitness.e_beta_band=[30.0, 13.0]"])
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

@testset "where runs are" begin
    root = mktempdir()
    at(path) = path_in_project(root, path)
    in_runs, at_top = joinpath(root, "runs"), root
    # a new run goes in runs/, data and settings never do
    @test at("Search_a") == joinpath(in_runs, "Search_a")
    @test at("runs/Search_a") == joinpath(in_runs, "Search_a")
    @test at("meg_data/meg_fc.jld2") == joinpath(at_top, "meg_data/meg_fc.jld2")
    @test at("/elsewhere/Search_a") == "/elsewhere/Search_a"
    # a run from before runs/ is found, and carried on, where it is
    mkpath(joinpath(at_top, "Search_old", "CMAES_1"))
    @test at("Search_old") == joinpath(at_top, "Search_old")
    @test at("Search_old/CMAES_1/generations/Gen9") == joinpath(at_top, "Search_old/CMAES_1/generations/Gen9")
    # and after it moved, by the same name
    mkpath(in_runs)
    mv(joinpath(at_top, "Search_old"), joinpath(in_runs, "Search_old"))
    @test at("Search_old/CMAES_1") == joinpath(in_runs, "Search_old/CMAES_1")
    # an archived run can be read by name, but a new run with its name is new; runs/ comes first
    mkpath(joinpath(root, "archive", "Search_done", "CMAES_1"))
    @test find_run(root, "Search_done/CMAES_1") == joinpath(root, "archive", "Search_done/CMAES_1") == find_run(root, "archive/Search_done/CMAES_1")
    @test at("Search_done") == joinpath(in_runs, "Search_done")
    @test find_run(root, "Search_old") == joinpath(in_runs, "Search_old")
    @test find_run(root, "Search_none") == joinpath(in_runs, "Search_none")
    mkpath(joinpath(in_runs, "Search_done"))
    @test find_run(root, "Search_done") == joinpath(in_runs, "Search_done")
    # other things in the project folder
    write(joinpath(at_top, "node.json"), "{}")
    @test at("node.json") == joinpath(at_top, "node.json")
end
