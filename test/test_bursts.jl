# Tests of the burst detectors and the excess over noise. Run by runtests.jl.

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
    @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = ["--bursts.method=hmm"; excess_args[2:3]])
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
    @test keep_settings_of_run!(load_config(GA_CONFIG_DIR; use_local = false), root)["bursts"]["n_surrogates"] == 3
end

@testset "threshold burst method" begin
    args = ["--bursts.method=threshold", "--threshold.percentile=80", "--threshold.min_duration_ms=120"]
    cfg = load_config(GA_CONFIG_DIR; use_local = false, args)
    options = burst_options_from_config(cfg)
    @test options.method === :threshold && options.threshold.rule === :percentile
    @test options.threshold.envelope === :wavelet
    @test options.threshold.percentile == 80 && options.threshold.band == (13.0, 30.0)
    @test burst_sampling_rate(options) == 100
    @test burst_options_from_config(load_config(GA_CONFIG_DIR; use_local = false)).method === :threshold
    for bad in ("--bursts.method=wavelet", "--threshold.percentile=100", "--threshold.rule=mean",
                "--threshold.band=[13, 60]",
                "--threshold.envelope=square", "--threshold.peak_halfwidth=20")
        @test_throws ConfigError load_config(GA_CONFIG_DIR; use_local = false, args = [bad])
    end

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
    @test keep_settings_of_run!(fresh(), run_dir)["threshold"] == cfg["threshold"]
    @test keep_settings_of_run!(fresh(), run_dir)["bursts"]["method"] == "threshold"
    @test keep_settings_of_run!(load_config(GA_CONFIG_DIR; use_local = false, args = ["--bursts.method=hmm"]), run_dir; args = ["--bursts.method=hmm"])["bursts"]["method"] == "hmm"
    # a threshold run saved before there were wavelets used the Hilbert envelope
    write(joinpath(run_dir, "config_latest.toml"), "[bursts]\nmethod = \"threshold\"\n[threshold]\npercentile = 80.0\n")
    @test keep_settings_of_run!(fresh(), run_dir)["threshold"]["envelope"] == "hilbert"
    write(joinpath(run_dir, "config_latest.toml"), "[fitness]\nwidth_weight = 1.0\n")
    @test keep_settings_of_run!(deepcopy(cfg), run_dir)["bursts"]["method"] == "hmm"
end

@testset "Differences between subjects" begin
    rng = MersenneTwister(11)
    people = 10 .+ 2 .* randn(rng, 4000)
    halves = [people .+ 1.5 .* randn(rng, 4000) for _ in 1:2]
    found = subject_differences(halves...)
    @test found.lasting ≈ 2 rtol = 0.05
    @test found.spread ≈ sqrt(4 + 1.5^2 / 2) rtol = 0.05        # chance widens the spread but not the lasting part
    @test found.repeat_r > 0.55

    by_chance = subject_differences(randn(rng, 4000), randn(rng, 4000))
    @test by_chance.lasting < 0.25 && abs(by_chance.repeat_r) < 0.06
    @test subject_differences([1.0, NaN, 2.0, 3.0], [1.0, 5.0, 2.0, 3.0]).n == 3
    @test isnan(subject_differences([1.0, 2.0], [1.0, 2.0]).lasting)

    names = ["subj10.mat", "subj2.mat", "subj1.mat", "3001_a.mat"]
    @test names[in_number_order(names)] == ["3001_a.mat", "subj1.mat", "subj2.mat", "subj10.mat"]
end

@testset "Groups of subjects as a target" begin
    @test subject_groups([5.0, 1.0, NaN, 3.0, 2.0, 4.0, 6.0], 3) == [[2, 5], [4, 6], [1, 7]]
    @test sort(length.(subject_groups(collect(1.0:55), 3))) == [18, 18, 19]
    @test_throws ArgumentError subject_groups([1.0, NaN], 2)

    root = mktempdir()
    @test_throws ArgumentError subjects_dir(root)
    for name in ("a", "b")
        writedlm(joinpath(mkpath(joinpath(root, "meg_data", "subjects", name)), "real_data_files.txt"), ["subj1.mat"])
        name == "a" && @test basename(subjects_dir(root)) == "a"
    end
    @test_throws ArgumentError subjects_dir(root)
    @test basename(subjects_dir(root, "meg_data/subjects/b/")) == "b"

    # a fit to a reference of its own, with a gate per group: all regions, and a carried-on run keeps the reference
    args = ["--fitness.reference=groups", "--gate.mode=per_recording"]
    cfg = load_config(GA_CONFIG_DIR; use_local = false, args)
    @test meg_reference_dir("/x", cfg) == "/x/meg_data/groups"
    cfg["fitness"]["regions"] = "long"            # as taken from a run that was fitted to recordings
    @test use_gate_fitness!(cfg; args)["fitness"]["regions"] == "all" && cfg["fitness"]["match"] == "typical"
    run_dir = mktempdir()
    save_config_used(cfg, run_dir)
    @test keep_settings_of_run!(load_config(GA_CONFIG_DIR; use_local = false), run_dir)["fitness"]["reference"] == "groups"
    # groups of different sizes: the rows are filled up with NaN
    writedlm(joinpath(root, "real_data_burst_duration.txt"), [200.0 210 220 230; 240 250 NaN NaN], ' ')
    @test read_meg_stat(joinpath(root, "real_data_burst_duration.txt"), 2) == [240.0, 250.0]
end
