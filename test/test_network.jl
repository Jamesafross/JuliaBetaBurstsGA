# Tests of the network model and the functional connectivity analysis.
# Included at the end of runtests.jl (which loads the code first).

@testset "network" begin

@testset "connectome" begin
    for order in ("nottingham", "aal")
        labels = aal78_labels(order)
        @test length(labels) == 78 && allunique(labels)
        @test !any(occursin("Thalamus", l) || occursin("Hippocampus", l) for l in labels)
    end
    @test Set(aal78_labels("nottingham")) == Set(aal78_labels("aal"))
    @test aal78_labels("nottingham")[1] == "Rectus_L" && aal78_labels("nottingham")[40] == "Rectus_R"
    @test aal78_labels("aal")[1:2] == ["Precentral_L", "Precentral_R"]
    @test_throws ArgumentError aal78_labels("destrieux")

    weights = [0 4 1; 4 0 2; 1 2 0.0]
    lengths = [0 10 20; 10 0 30; 20 30 0.0]
    connectome = Connectome(["a", "b", "c"], weights, lengths)
    swapped = reorder_connectome(connectome, ["c", "a"])
    @test swapped.weights == [0 1; 1 0.0] && swapped.tract_lengths_mm == [0 20; 20 0.0]
    @test_throws ArgumentError reorder_connectome(connectome, ["a", "z"])

    scaled = scale_weights(weights; transform = "none")
    @test mean(sum(scaled; dims = 2)) ≈ 1 && all(iszero, diag(scaled))
    @test maximum(scale_weights(weights; normalisation = "max")) ≈ 1
    @test conduction_delays_ms(connectome, 10.0)[1, 3] ≈ 2.0       # 20 mm at 10 m/s
    @test all(iszero, conduction_delays_ms(connectome, Inf))

    dir = mktempdir()
    save_connectome(dir, connectome)
    loaded = load_connectome(dir)
    @test loaded.labels == connectome.labels && loaded.weights == weights && loaded.tract_lengths_mm == lengths

    inputs = network_inputs(scaled, conduction_delays_ms(connectome, 10.0), 0.1)
    @test inputs.sources[1] == [2, 3] && inputs.delay_steps[1] == [10, 20]
    @test inputs.longest_delay_steps == 30
end

params = random_mass_model_parameters(Xoshiro(36))      # a parameter set with a beta rhythm
three_regions = Connectome(["a", "b", "c"], [0 1 1; 1 0 1; 1 1 0.0], fill(50.0, 3, 3) - 50I)

@testset "network simulation" begin
    settings = NetworkSettings(global_coupling = 1.0, duration_ms = 1000.0, buffer_ms = 100.0)
    output = simulate_network(params, three_regions, settings; seed = 1)
    @test size(output) == (3, 100) && all(isfinite, output)
    @test output == simulate_network(params, three_regions, settings; seed = 1)
    @test output != simulate_network(params, three_regions, settings; seed = 2)
    # without coupling a region of the network is the single-region model
    uncoupled = simulate_network(params, three_regions, NetworkSettings(global_coupling = 0.0, duration_ms = 1000.0); seed = 1)
    @test all(isfinite, uncoupled) && abs(std(uncoupled[1, :]) / std(uncoupled[2, :]) - 1) < 1
    # blow-ups give NaNs, as for one region
    unstable = MassModelParameters(; (k => getfield(params, k) for k in GA_PARAM_ORDER)..., η_0E = 1e6)
    @test all(isnan, simulate_network(unstable, three_regions, settings; seed = 1))
    @test_throws ArgumentError simulate_network(params, three_regions,
                                                NetworkSettings(coupling_step_ms = 0.015); seed = 1)
end

@testset "regional heterogeneity" begin
    same = regional_parameters(params, 4)
    @test length(same) == 4 && all(p -> p == params, same)
    spread = regional_parameters(params, 50, HeterogeneitySettings(spread_parameters = [:η_0E], spread = [0.1]))
    η = [p.η_0E for p in spread]
    @test std(η) > 0 && all(p -> p.κSEE == params.κSEE, spread)
    @test all(x -> PARAM_BOUNDS[:η_0E][1] <= x <= PARAM_BOUNDS[:η_0E][2], η)
    map_file = joinpath(mktempdir(), "map.txt")
    writedlm(map_file, [2.0, 4.0, 3.0])
    mapped = regional_parameters(params, 3, HeterogeneitySettings(map_file = map_file,
                                                                   map_parameters = [:κSEE], map_scaling = [0.5]))
    @test [p.κSEE for p in mapped] ≈ params.κSEE .* [1.0, 1.5, 1.25]
    @test_throws ArgumentError regional_parameters(params, 3, HeterogeneitySettings(spread_parameters = [:nope], spread = [0.1]))
    output = simulate_network(mapped, three_regions, NetworkSettings(duration_ms = 500.0); seed = 1)
    @test size(output) == (3, 50)
end

@testset "functional connectivity" begin
    fs = 100.0
    t = (0:6000 - 1) ./ fs
    rng = Xoshiro(1)
    slow = DSP.filtfilt(digitalfilter(Lowpass(0.5), Butterworth(2); fs), randn(rng, length(t)))
    shared_envelope = 1 .+ 0.8 .* slow ./ std(slow)
    noise() = 0.2 .* randn(rng, length(t))
    # a and b share an envelope with different carrier phases; c is
    # independent; d is a zero-lag copy of a (what leakage looks like)
    a = shared_envelope .* sin.(2π * 20 .* t) .+ noise()
    b = shared_envelope .* sin.(2π * 20 .* t .+ π / 2) .+ noise()
    c = (1 .+ 0.8 .* randn(rng, length(t))) .* sin.(2π * 18 .* t) .+ noise()
    d = a .+ 0.05 .* noise()
    data = permutedims(hcat(a, b, c, d))

    plain = envelope_correlation(data, fs; orthogonalisation = "none")
    pairwise = envelope_correlation(data, fs; orthogonalisation = "pairwise")
    symmetric = envelope_correlation(data, fs; orthogonalisation = "symmetric")
    @test issymmetric(pairwise) && all(iszero, diag(pairwise))
    @test plain[1, 2] > 0.5 && pairwise[1, 2] > 0.5 && symmetric[1, 2] > 0.3
    @test abs(pairwise[1, 3]) < 0.3
    @test plain[1, 4] > 0.9 && pairwise[1, 4] < plain[1, 4] - 0.3     # leakage removed
    @test dot(orthogonalise(b, a), a) ≈ 0 atol = 1e-6
    orthogonal = symmetric_orthogonalise(randn(Xoshiro(2), 500, 4))
    @test norm(orthogonal' * orthogonal - Diagonal(diag(orthogonal' * orthogonal))) < 1e-6

    mask = falses(3, 1000)
    mask[1, 1:100] .= true; mask[2, 1:100] .= true; mask[3, 501:600] .= true
    bursts = burst_coincidence(mask)
    @test bursts.coincidence_ratio[1, 2] ≈ 10 && bursts.coincidence_ratio[1, 3] == 0
    @test bursts.overlap[1, 2] ≈ 1 && all(iszero, diag(bursts.overlap))

    @test upper_triangle([1 2 3; 2 1 4; 3 4 1]) == [2, 3, 4]
    @test connectivity_similarity(pairwise, pairwise) ≈ 1
end

@testset "analysis of a simulation" begin
    settings = NetworkSettings(global_coupling = 1.0, duration_ms = 40_000.0)
    output = simulate_network(params, three_regions, settings; seed = 1)
    result = analyse_recording(output, settings.sampling_rate; bursts = true, hmm_options = (seed = 1,))
    @test size(result.fc.aec) == (3, 3) && size(result.fc.burst_coincidence_ratio) == (3, 3)
    @test length(result.burst_stats.duration) == 3
    @test all(f -> 0 < f < 1, filter(isfinite, result.burst_stats.fraction_bursting))
    comparison = compare_with_meg(result.fc, Dict(:aec => result.fc.aec), three_regions.weights)
    @test comparison["model_vs_meg_aec"] ≈ 1
    # resampling (as for 600 Hz MEG) keeps the length right
    @test size(resample_rows(randn(2, 6000), 600, 100)) == (2, 1000)
end

@testset "network.toml" begin
    config = load_network_config(joinpath(@__DIR__, "..", "network.toml"))
    @test config["coupling"]["global_coupling"] isa Float64
    @test network_settings_from_config(config) isa NetworkSettings
    @test !is_heterogeneous(heterogeneity_settings_from_config(config))
    overridden = load_network_config(joinpath(@__DIR__, "..", "network.toml");
                                     args = ["--coupling.global_coupling=2.5", "--coupling.conduction_velocity=inf"])
    @test overridden["coupling"]["global_coupling"] == 2.5
    @test network_settings_from_config(overridden).conduction_velocity == Inf
    @test_throws ConfigError load_network_config(joinpath(@__DIR__, "..", "network.toml");
                                                 args = ["--coupling.global_coupplng=1"])
    @test_throws ConfigError load_network_config(joinpath(@__DIR__, "..", "network.toml");
                                                 args = ["--heterogeneity.spread_parameters=[\"η_0E\"]"])
end

end
