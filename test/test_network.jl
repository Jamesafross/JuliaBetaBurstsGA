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

    # the region order check finds the order that leaky signals were made in
    orders = Dict(candidate_region_orders())
    @test orders["nottingham"] == aal78_labels("nottingham") && orders["aal"] == aal78_labels("aal")
    @test all(allunique(labels) && Set(labels) == Set(orders["aal"]) for labels in values(orders))
    for (true_name, true_labels) in orders
        leakage = exp.(-region_distances_mm(true_labels) ./ 20)
        similarity = signal_similarity(leakage * randn(Xoshiro(1), 78, 5000))
        scores = Dict(name => closeness_score(similarity, labels) for (name, labels) in orders)
        @test argmax(scores) == true_name && scores[true_name] > 0.5
        @test median(row_position_errors_mm(similarity, true_labels)) < 20
    end
    nottingham = orders["nottingham"]
    far_back = [-centre[2] for centre in region_centres_mm(nottingham)]
    @test posterior_score(far_back, nottingham) ≈ 1
    @test z_against_shuffles(labels -> posterior_score(far_back, labels), nottingham) > 4
    @test sensorimotor_score(Float64.(in.(nottingham, Ref(("Precentral_L", "Postcentral_R")))), nottingham) > 0
    alpha_wave = sin.(2π * 10 .* (1:6000) ./ 100)'
    @test only(band_share(alpha_wave, 100, (8, 13))) > 0.95
    block_pairs = [abs(i - j) == 39 ? 1.0 : 0.0 for i in 1:78, j in 1:78]
    @test first(strongest_row_offsets(block_pairs)) == (39, 1.0)
    pairs_only = [a[1:end-2] == b[1:end-2] ? 1.0 : 0.0 for a in orders["aal"], b in orders["aal"]]
    @test homotopic_contrast(pairs_only, orders["aal"]) == (homotopic = 1.0, other = 0.0)

    weights = [0 4 1; 4 0 2; 1 2 0.0]
    lengths = [0 10 20; 10 0 30; 20 30 0.0]
    connectome = Connectome(["a", "b", "c"], weights, lengths)
    swapped = reorder_connectome(connectome, ["c", "a"])
    @test swapped.weights == [0 1; 1 0.0] && swapped.tract_lengths_mm == [0 20; 20 0.0]
    @test_throws ArgumentError reorder_connectome(connectome, ["a", "z"])

    scaled = scale_weights(weights; transform = "none")
    @test mean(sum(scaled; dims = 2)) ≈ 1 && all(iszero, diag(scaled))
    @test maximum(scale_weights(weights; normalisation = "max")) ≈ 1
    # every region gets the same total input, shared between its sources as before
    equal_input = scale_weights(weights; transform = "none", normalisation = "region_input")
    @test all(sum(equal_input; dims = 2) .≈ 1) && all(iszero, diag(equal_input))
    @test equal_input[2, 1] / equal_input[2, 3] ≈ weights[2, 1] / weights[2, 3]
    @test scale_weights([0 1 0; 1 0 0; 0 0 0]; normalisation = "region_input") == [0 1 0; 1 0 0; 0 0 0]
    # powers of the weights: 1 = as they are, 0 = connected or not, and a missing connection stays missing
    gap = [0 100 0; 100 0 4; 0 4 0.0]
    @test scale_weights(gap; transform = "power") == scale_weights(gap; transform = "none")
    @test scale_weights(gap; transform = "power", exponent = 0, normalisation = "none") == (gap .> 0)
    @test scale_weights(gap; transform = "power", exponent = 0.5, normalisation = "none") ≈ [0 10 0; 10 0 2; 0 2 0]
    @test mean(sum(scale_weights(gap; transform = "power", exponent = 0.3); dims = 2)) ≈ 1
    # a matrix with two directions is compared by their average
    @test connectivity_similarity(equal_input, (equal_input .+ equal_input') ./ 2) ≈ 1
    # region strengths come out of a matrix that is only made of them, and nothing is left over
    strengths = [0.1, 0.3, 0.2, 0.6, 0.4]
    from_strengths = strengths .* strengths'
    @test region_strengths(from_strengths) ≈ strengths
    @test maximum(abs, upper_triangle(without_region_strengths(from_strengths))) < 1e-9
    # one stronger connection between two weak regions is what stands out
    twenty_strengths = range(0.2, 0.7; length = 20)
    one_stronger = twenty_strengths .* twenty_strengths'
    one_stronger[1, 2] = one_stronger[2, 1] += 0.1
    remainder = without_region_strengths(one_stronger)
    @test remainder[1, 2] == maximum(upper_triangle(remainder)) && remainder[1, 2] > 0.08
    @test all(isnan, region_strengths(fill(NaN, 3, 3))) && all(isfinite, region_strengths(zeros(4, 4)))
    @test conduction_delays_ms(connectome, 10.0)[1, 3] ≈ 2.0       # 20 mm at 10 m/s
    @test all(iszero, conduction_delays_ms(connectome, Inf))

    # homotopic boost: only mirror pairs change, found by name in any region order
    @test homotopic_pairs(["x_R", "y_L", "mid", "x_L", "z_L"]) == [(4, 1)]
    for order in ("nottingham", "aal")
        labels = aal78_labels(order)
        pairs = homotopic_pairs(labels)
        @test length(pairs) == 39 && all(((l, r),) -> labels[l][1:end-1] == labels[r][1:end-1], pairs)
    end
    raw = [0 2 1 3; 2 0 4 1; 1 4 0 2; 3 1 2 0.0]                       # row sums 6, 7, 7, 6
    pairs = homotopic_pairs(["a_L", "b_L", "b_R", "a_R"])
    boosted = scale_weights(raw; transform = "none", normalisation = "none", homotopic_pairs = pairs, homotopic_boost = 0.1)
    @test boosted ≈ raw .+ [0 0 0 0.6; 0 0 0.7 0; 0 0.7 0 0; 0.6 0 0 0] && issymmetric(boosted)
    boosted = scale_weights(raw; homotopic_pairs = pairs, homotopic_boost = 0.1)
    @test mean(sum(boosted; dims = 2)) ≈ 1 && issymmetric(boosted)      # the same average input at any boost
    @test scale_weights(raw; homotopic_pairs = pairs) == scale_weights(raw)

    dir = mktempdir()
    save_connectome(dir, connectome)
    loaded = load_connectome(dir)
    @test loaded.labels == connectome.labels && loaded.weights == weights && loaded.tract_lengths_mm == lengths

    connections = network_connections(scaled, conduction_delays_ms(connectome, 10.0), 0.1)
    @test connections.weights == scaled && connections.delay_steps[1, 2:3] == [10, 20]
    @test connections.longest_delay_steps == 30
    unconnected = network_connections([0 1; 0 0.0], [0 5; 90 0.0], 0.1)
    @test unconnected.delay_steps == [0 50; 0 0] && unconnected.longest_delay_steps == 50

    # any parcellation: kept in its saved order, with its fMRI FC if saved
    @test load_connectome(dir; region_order = "as_saved").labels == ["a", "b", "c"]
    @test load_connectome_fc(dir) === nothing
    writedlm(joinpath(dir, "fc.csv"), [1 0.2 0.1; 0.2 1 0.3; 0.1 0.3 1], ',')
    @test load_connectome_fc(dir)[2, 3] == 0.3
end

@testset "group connectome (MICA-MICs)" begin
    # upper-triangle files are mirrored, full ones kept symmetric
    file = tempname()
    writedlm(file, [0 2 3; 0 0 4; 0 0 0.0], ' ')
    @test read_connectivity_matrix(file) == [0 2 3; 2 0 4; 3 4 0.0]
    writedlm(file, [1 0.5; 0.5 1], ',')
    @test read_connectivity_matrix(file) == [1 0.5; 0.5 1]

    # 1 subcortical row, then 4 cortical parcels of which parcel 2 (a medial wall) is empty
    function participant_sc(w)
        m = zeros(5, 5)
        m[1, 2:end] .= 9                       # subcortical connections: dropped
        m[[2, 4, 5], [2, 4, 5]] = [0 w 1; w 0 2; 1 2 0]
        return m
    end
    sc = [participant_sc(w) for w in (3.0, 0.0, 6.0)]
    rows = common_cortical_rows(sc, 1)
    @test rows == [2, 4, 5]
    @test cortical_rows(sc; n_non_cortical = 1) == [2, 4, 5]
    @test cortical_rows(sc; n_cortical = 2) == [4, 5]          # auto: last non-empty rows
    @test_throws ErrorException cortical_rows(sc)

    # medial walls that carry streamlines: the row search finds them wherever they are
    rng = Xoshiro(3)
    points = randn(rng, 8, 3)
    closeness = [exp(-sum(abs2, points[i, :] - points[j, :])) for i in 1:8, j in 1:8]
    points20 = randn(rng, 20, 3)
    closeness20 = [exp(-sum(abs2, points20[i, :] - points20[j, :]) / 4) for i in 1:20, j in 1:20]
    odd = fill(0.3, 24, 24)
    odd_rows = [3; 5:23]                       # walls at rows 4 and 24
    odd[odd_rows, odd_rows] = 100 .* closeness20
    refined, score = refine_rows(odd, closeness20, 1:20, 20)
    @test refined == odd_rows && score > 0.8
    check = hemisphere_check(100 .* closeness, closeness)
    @test check.left > 0.5 && check.right > 0.5
    weights, lengths = group_structural_connectivity([m[rows, rows] for m in sc],
                                                     [fill(10.0 * k, 3, 3) for k in 1:3]; consensus = 0.5)
    @test weights[1, 2] ≈ 3 && weights[2, 3] ≈ 2      # mean over everyone (zeros included)
    @test lengths[1, 2] ≈ 20                            # mean over the 2 who have it (10 and 30)
    @test all(iszero, diag(weights)) && all(iszero, diag(lengths))
    rare, _ = group_structural_connectivity([m[rows, rows] for m in sc], [ones(3, 3) for _ in 1:3]; consensus = 0.9)
    @test rare[1, 2] == 0 && rare[2, 3] > 0             # in 2 of 3 participants only

    # distance-dependent consensus: per length bin, as many connections as a
    # participant has there, the most consistent first
    lengths4 = [0 10 20 90; 10 0 30 80; 20 30 0 70; 90 80 70 0.0]
    function four(edges)
        m = falses(4, 4)
        for (i, j) in edges
            m[i, j] = m[j, i] = true
        end
        return m
    end
    present = [four([(1, 2), (1, 4)]), four([(1, 2), (2, 4)]), four([(1, 2), (1, 4)])]
    mask = distance_consensus_mask(present, lengths4, ["L", "L", "L", "L"]; n_bins = 2)
    @test mask[1, 2] && mask[1, 4] && !mask[2, 4] && !mask[1, 3]   # 1 short and 1 long kept
    @test sum(mask) ÷ 2 == 2                                         # a participant's density
    sc4 = [Float64.(m) for m in present]
    w, _ = group_structural_connectivity(sc4, [lengths4 for _ in 1:3]; method = "distance",
                                         hemisphere = ["L", "L", "L", "L"])
    @test w[1, 4] ≈ 2 / 3 && w[2, 4] == 0
    @test_throws ArgumentError group_structural_connectivity(sc4, [lengths4 for _ in 1:3]; method = "distance")

    fc = group_functional_connectivity([[1 0.5; 0.5 1], [1 -0.5; -0.5 1]])
    @test abs(fc[1, 2]) < 1e-12 && fc[1, 1] == 1
    @test group_functional_connectivity([[1 0.2; 0.2 1], [1 0.6; 0.6 1]])[1, 2] ≈ tanh((atanh(0.2) + atanh(0.6)) / 2)

    @test parcellation_size("schaefer100") == 100 && parcellation_size("glasser360") == 360
    @test parcellation_size("aparc") == 68 && parcellation_size("economo") === nothing
    labels = schaefer_labels(["1\t7Networks_LH_Vis_1\t120 18 131 0", "2\t7Networks_RH_SalVentAttn_Med_3\t1 2 3 0", ""])
    @test labels == ["Vis_1_L", "SalVentAttn_Med_3_R"]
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

"""
The network simulation written out region by region with no optimisation, as
a check on `simulate_network`: output signal, regions × samples (no buffer).
"""
function plain_network_simulation(region_params, connectome, weights, settings; seed, start_states)
    rng = Xoshiro(seed)
    n = length(region_params)
    steps_per_update = round(Int, settings.coupling_step_ms / settings.dt)
    steps_per_sample = round(Int, 1000 / settings.sampling_rate / settings.dt)
    delay_steps = round.(Int, conduction_delays_ms(connectome, settings.conduction_velocity) ./ settings.coupling_step_ms)
    states = [SVector{size(start_states, 2)}(row) for row in eachrow(start_states)]
    past_rates = [first.(states)]                                    # rE of every region at each coupling update
    inputs = zeros(n)
    output = zeros(n, round(Int, settings.duration_ms * settings.sampling_rate / 1000))
    for step in 0:steps_per_sample * size(output, 2) - 1
        if step % steps_per_update == 0
            step > 0 && push!(past_rates, first.(states))
            rate(j, delay) = past_rates[max(1, end - delay)][j]
            inputs = [settings.global_coupling * sum(weights[i, j] * rate(j, delay_steps[i, j]) for j in 1:n) for i in 1:n]
        end
        normal_draws = [(randn(rng), randn(rng)) for _ in 1:n]
        draws_S = size(start_states, 2) == 27 ? randn(rng, n) : zeros(n)     # after those of E and I
        for i in 1:n
            p = region_params[i]
            noise = [zeros(12); p.σE * normal_draws[i][1]; p.σI * normal_draws[i][2]; zeros(6); p.σS * draws_S[i]; zeros(6)]
            noise = SVector{size(start_states, 2)}(noise[1:size(start_states, 2)]) * sqrt(settings.dt)
            states[i] += settings.dt * region_drift(states[i], p, inputs[i], 0.0, 0.0, settings) + noise
        end
        (step + 1) % steps_per_sample == 0 &&
            (output[:, (step + 1) ÷ steps_per_sample] = mass_model_current.(states, region_params))
    end
    return output
end

@testset "network simulation matches the plain version" begin
    # ten regions, so that the vectorised loops have full blocks and a remainder
    n = 10
    rng = Xoshiro(5)
    lengths = 150 .* rand(rng, n, n)
    lengths = (lengths .+ lengths') ./ 2 - Diagonal(lengths)
    weights = rand(rng, n, n) .* (rand(rng, n, n) .> 0.4)            # not symmetric, some pairs unconnected
    weights[diagind(weights)] .= 0
    connectome = Connectome(string.(1:n), weights, lengths)
    two_populations = regional_parameters(params, n, HeterogeneitySettings(spread_parameters = [:η_0E, :κSEE], spread = [0.05, 0.05]))
    node_with_S, _ = load_phenotype_parameters(joinpath(@__DIR__, "..", "config", "nodes", "three_populations.json"))
    three_populations = try
        set_populations!(3)
        regional_parameters(node_with_S, n, HeterogeneitySettings(spread_parameters = [:η_0E, :κSES], spread = [0.05, 0.05]))
    finally
        set_populations!(2)
    end
    three_populations = [MassModelParameters(p; κSSI = 3.0 + i / 10, κVSS = 0.3, αIS = 0.6, κAE = 20.0 + i, τAE = 60.0) for (i, p) in enumerate(three_populations)]
    @test allunique(p.κSES for p in three_populations) && all(has_third_population, three_populations)
    for region_params in (two_populations, three_populations), (velocity, to_inhibitory) in ((7.5, 0.0), (Inf, 0.4))
        start_states = random_start_states(region_params, 0.01, Xoshiro(9))
        @test size(start_states) == (n, number_of_states(region_params[1])) && allunique(start_states[:, 1])
        settings = NetworkSettings(global_coupling = 1.5, conduction_velocity = velocity, buffer_ms = 0.0,
                                   coupling_to_inhibitory = to_inhibitory, duration_ms = 300.0)
        @test simulate_network(region_params, connectome, settings; seed = 3, start_states) ≈
              plain_network_simulation(region_params, connectome, weights, settings; seed = 3, start_states) rtol = 1e-10
    end
end

@testset "homeostatic plasticity" begin
    # a loop of E and I with rE around 31 Hz (random parameter sets often have rE ≈ 0, where the rule can't act)
    balanced = MassModelParameters(σE = 0.034, σI = 0.06, τxE = 10.2, τxI = 20.4,
        κSEE = 4.33, κSIE = 10.57, κSEI = 2.77, κSII = 12.31, αEE = 1.0, αIE = 0.26, αEI = 0.37, αII = 0.22,
        κVEE = 0.0, κVEI = 0.34, κVII = 0.35, VsynEE = 12.88, VsynIE = 10.96, VsynEI = -10.88, VsynII = -11.91,
        ΔE = 0.15, ΔI = 1.58, η_0E = 1.73, η_0I = 2.12, τE = 15.7, τI = 10.3)
    uneven = Connectome(["a", "b", "c"], [0 0.8 0.8; 0.8 0 0.1; 0.8 0.1 0], fill(50.0, 3, 3) - 50I)
    # G = 0.5: at G = 1 these three regions synchronise into one very strong rhythm, and its
    # rE-rI covariance keeps the mean rE about 3 Hz under the target (see network_plasticity.jl)
    settings = NetworkSettings(global_coupling = 0.5, duration_ms = 10_000.0)
    simulate_rates(params) = (rates = zeros(3); simulate_network(params, uneven, settings; seed = 1, mean_rate_E = rates); rates)

    # off (the default): nothing changes
    @test apply_homeostatic_plasticity(balanced, balanced, uneven, settings, HomeostaticPlasticity()) == (balanced, nothing)

    # on: the best-connected region needs the most inhibition, and every region ends near the target
    plasticity = HomeostaticPlasticity(enabled = true, burn_in_ms = 20_000.0)
    tuned, learned = apply_homeostatic_plasticity(balanced, balanced, uneven, settings, plasticity; seed = 1)
    target = uncoupled_excitatory_rate(balanced, settings)
    @test learned.target_rate == target && learned.fitted == fill(2.77, 3)
    @test [p.κSEI for p in tuned] == learned.values && argmax(learned.values) == 1 && all(>(2.77), learned.values)
    @test all(p -> p.κSIE == balanced.κSIE, tuned)                      # only κSEI is learned
    @test size(learned.history) == (3, 20) && remaining_drift(learned) < SETTLED_DRIFT
    error_with, error_without = (maximum(abs.(simulate_rates(p) .- target)) for p in (tuned, balanced))
    @test error_with < 0.05 * target && error_with < 0.5 * error_without

    # the excitability rule: only η_0E is learned, the best-connected region's falls most, and the rates
    # come back even at the coupling where the inhibition rule locks the regions together
    strong = NetworkSettings(settings; global_coupling = 1.0)
    excitability = HomeostaticPlasticity(enabled = true, rule = "excitability")
    lowered, learned_drive = apply_homeostatic_plasticity(balanced, balanced, uneven, strong, excitability; seed = 1)
    @test learned_drive.name == :η_0E && [p.η_0E for p in lowered] == learned_drive.values
    @test argmin(learned_drive.values) == 1 && all(<(1.73), learned_drive.values)
    @test all(p -> p.κSEI == balanced.κSEI, lowered) && remaining_drift(learned_drive) < SETTLED_DRIFT
    rates = zeros(3)
    simulate_network(lowered, uneven, strong; seed = 1, mean_rate_E = rates, start_states = start_states_after(learned_drive))
    @test all(rate -> isapprox(rate, target; rtol = 0.02), rates) && !left_working_point(rates, learned_drive)
    @test left_working_point([rates[1], rates[2], 0.001], learned_drive)      # one region nearly silent
    @test start_states_after(nothing) === nothing

    # the inhibition rule itself: dκSEI/dt = ε rI (rE - ρ0), and κSEI never below 0
    network = start_network(balanced, uneven, settings; seed = 1)
    network.states[1, 1] = 0.05                    # rE above the target
    network.states[2, 1] = 0.01                    # rE below it
    network.states[:, 2] .= 0.02                   # rI
    network.states[3, 1] = -1e9                    # far below: would take κSEI under 0
    apply_rule!(network, plasticity, 0.03)
    @test network.extra_κSEI ≈ [0.1 * 10 * 0.02 * 0.02, -0.1 * 10 * 0.02 * 0.02, -2.77]
    network.states[3, 1] = 0.03                    # exactly at the target
    apply_rule!(network, excitability, 0.03)                            # dη_0E/dt = -ε (rE - ρ0)
    @test network.extra_η_0E ≈ [-0.1 * 0.03 * 0.02, 0.1 * 0.03 * 0.02, 0.0]

    file = save_learned_parameter(joinpath(mktempdir(), "learned.csv"), learned, uneven.labels)
    @test length(readlines(file)) == 4 && startswith(readlines(file)[2], "a,2.77,")
    @test !occursin("NOT SETTLED", describe_learned_parameter(learned))

    config = load_network_config(NETWORK_CONFIG_DIR; use_local = false)
    @test !plasticity_from_config(config).enabled
    config = load_network_config(NETWORK_CONFIG_DIR; use_local = false, args = ["--inhibitory_plasticity.enabled=true",
                                                                                "--inhibitory_plasticity.target_rate_hz=30"])
    @test plasticity_from_config(config).target_rate ≈ 0.03   # Hz → per ms
    @test plasticity_from_config(config).learning_rate == PLASTICITY_RULES[plasticity_from_config(config).rule].learning_rate
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = ["--inhibitory_plasticity.rule=\"nope\""])
    settings_id = add_plasticity_to_settings_id!(Dict{String,Any}(), HomeostaticPlasticity())
    @test isempty(settings_id)                                          # off: older fits still resume
    @test haskey(add_plasticity_to_settings_id!(settings_id, plasticity), "inhibitory_plasticity")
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
    # the shortcut through the analytic signals is the same as orthogonalising and transforming each pair
    for samples_per_window in (100, 1, 0)
        @test orthogonalised_envelope(hilbert(b), hilbert(a), samples_per_window) ≈
              window_average(amplitude_envelope(orthogonalise(b, a)), samples_per_window)
    end
    phase = beta_coherence(data, fs)
    @test issymmetric(phase.coherence) && all(iszero, diag(phase.coherence)) && maximum(phase.coherence) <= 1 + 1e-12
    @test phase.coherence[1, 2] > 0.8 && phase.imaginary_coherence[1, 2] > 0.8         # constant 90° difference
    @test phase.coherence[1, 4] > 0.9 && phase.imaginary_coherence[1, 4] < 0.05        # zero-lag copy
    @test phase.coherence[1, 3] < 0.2                                                   # different frequencies
    @test beta_coherence(data .* [1, 5, 0.1, 2], fs).coherence ≈ phase.coherence        # the scale does not matter
    hrf = canonical_hrf(0.6)
    @test sum(hrf) ≈ 1 && 4 < 0.6 * (argmax(hrf) - 1) < 6          # peaks about 5 s after a burst
    bold = bold_correlation(data, fs; tr_s = 0.6)
    @test issymmetric(bold) && bold[1, 2] > 0.5 && abs(bold[1, 3]) < bold[1, 2]
    @test_throws ArgumentError bold_correlation(data[:, 1:2000], fs)  # 20 s: shorter than the response
    orthogonal = symmetric_orthogonalise(randn(Xoshiro(2), 500, 4))
    @test norm(orthogonal' * orthogonal - Diagonal(diag(orthogonal' * orthogonal))) < 1e-6

    mask = falses(3, 1000)
    mask[1, 1:100] .= true; mask[2, 1:100] .= true; mask[3, 501:600] .= true
    bursts = burst_coincidence(mask)
    @test bursts.coincidence_ratio[1, 2] ≈ 10 && bursts.coincidence_ratio[1, 3] == 0
    @test bursts.overlap[1, 2] ≈ 1 && all(iszero, diag(bursts.overlap))

    @test upper_triangle([1 2 3; 2 1 4; 3 4 1]) == [2, 3, 4]
    @test connectivity_similarity(pairwise, pairwise) ≈ 1
    # the SSIM also sees a wrong overall level, which the correlation does not
    @test structural_similarity(pairwise, pairwise) ≈ 1
    @test connectivity_similarity(2 .* pairwise, pairwise) ≈ 1 && structural_similarity(2 .* pairwise, pairwise) < 0.85
    @test connectivity_similarity(pairwise .+ 0.3, pairwise) ≈ 1 && structural_similarity(pairwise .+ 0.3, pairwise) < 0.95
    @test structural_similarity(fill(0.2, 4, 4), fill(0.2, 4, 4)) ≈ 1
    @test isnan(structural_similarity(fill(NaN, 4, 4), pairwise))
end

@testset "start-up left in the output" begin
    steady = randn(Xoshiro(2), 10, 100 * 30)
    @test !starts_with_transient(steady, 100)
    ringing = copy(steady)
    ringing[:, 1:100] .*= 4
    @test starts_with_transient(ringing, 100)
    @test !starts_with_transient(ringing[:, 1:1000], 100)      # too short to tell
    # by default no two regions start alike, and the same seed gives the same start
    states = random_start_states(fill(params, 5), 0.01, Xoshiro(1))
    @test size(states) == (5, 14) && allunique(states[:, 1]) && all(>(0), states[:, 1])
    @test states == random_start_states(fill(params, 5), 0.01, Xoshiro(1))
    # why it matters: independent regions look connected
    @test mean(upper_triangle(envelope_correlation(ringing, 100.0))) > 0.3
    @test abs(mean(upper_triangle(envelope_correlation(steady, 100.0)))) < 0.1
end

@testset "synchrony" begin
    fs, n_samples, n_regions = 100.0, 20_000, 12
    rng = Xoshiro(5)
    rhythm = vec(bandpass(randn(rng, 1, n_samples), fs; band = (20, 22)))
    lagged(region) = circshift(rhythm, region % 5)              # lags spread over a beta cycle
    independent = randn(rng, n_regions, n_samples)
    in_step = repeat(rhythm', n_regions) .+ 0.01 .* independent
    in_a_wave = reduce(vcat, [lagged(region)' for region in 1:n_regions]) .+ 0.01 .* independent

    apart, together, wave = synchrony_measures.((independent, in_step, in_a_wave), fs)
    chance = sqrt(π / (4 * n_regions))                          # mean R of random phases
    @test apart.synchrony ≈ chance atol = 0.03
    @test apart.phase_mode_share < 0.15 && apart.aec_mode_share < 0.25
    @test together.synchrony > 0.95 && together.metastability < 0.1
    @test together.phase_mode_share > 0.95 && together.mean_plv > 0.95
    # fixed lags: R(t) misses it, the phase pattern does not
    @test wave.synchrony < 0.5 && wave.phase_mode_share > 0.8
    # shifted in time, the regions keep their rhythm but not their timing
    shifted = synchrony_measures(shift_regions_in_time(in_step), fs)
    @test shifted.synchrony ≈ chance atol = 0.05
    @test shifted.phase_mode_share < 0.2
    @test first_mode_share(zeros(4, 4)) ≈ 1 / 4 && first_mode_share(ones(4, 4)) ≈ 1
    tones = reduce(vcat, [sin.(2π * f .* (1:n_samples) ./ fs)' for f in (16, 24)])
    @test beta_frequencies(tones, fs) ≈ [16, 24] atol = 0.1
end

@testset "analysis of a simulation" begin
    settings = NetworkSettings(global_coupling = 1.0, duration_ms = 40_000.0)
    output = simulate_network(params, three_regions, settings; seed = 1)
    result = analyse_recording(output, settings.sampling_rate; bursts = true, burst_options)
    @test size(result.fc.aec) == (3, 3) && size(result.fc.burst_coincidence_ratio) == (3, 3)
    @test length(result.burst_stats.duration) == 3
    @test all(f -> 0 < f < 1, filter(isfinite, result.burst_stats.fraction_bursting))
    comparison = compare_with_meg(result.fc, Dict(:aec => result.fc.aec), three_regions.weights)
    @test comparison["model_vs_meg_aec"] ≈ 1 && comparison["strength_vs_meg_aec"] ≈ 1
    @test comparison["ssim_vs_meg_aec"] ≈ 1
    by_threshold = analyse_recording(output, settings.sampling_rate;
                                     burst_options = merge(burst_options, (method = :threshold,)))
    @test by_threshold.fc.aec == result.fc.aec      # the burst method only changes the bursts
    @test all(f -> 0 < f <= 0.25, by_threshold.burst_stats.fraction_bursting)
    @test size(by_threshold.fc.burst_coincidence_ratio) == (3, 3)
    # resampling (as for 600 Hz MEG) keeps the length right
    @test size(resample_rows(randn(2, 6000), 600, 100)) == (2, 1000)
    # independent regions with a large mean must not look connected (edge steps in the resampling)
    offsets = [200.0, 300.0, 400.0]
    independent = randn(Xoshiro(3), 3, 60_000) .+ offsets
    resampled = resample_rows(independent, 500, 100)
    @test maximum(abs.(resampled)) < 5 && all(row -> abs(mean(row)) < 0.01, eachrow(resampled))
    @test maximum(abs.(envelope_correlation(resampled, 100.0))) < 0.3
end

@testset "network.toml" begin
    config = load_network_config(NETWORK_CONFIG_DIR)
    @test config["coupling"]["global_coupling"] isa Float64
    @test network_settings_from_config(config) isa NetworkSettings
    @test !is_heterogeneous(heterogeneity_settings_from_config(config))
    overridden = load_network_config(NETWORK_CONFIG_DIR;
                                     args = ["--coupling.global_coupling=2.5", "--coupling.conduction_velocity=inf"])
    @test overridden["coupling"]["global_coupling"] == 2.5
    @test config["analysis"]["fc_measure"] == "aec"          # corrected for source leakage
    @test config["connectome"]["homotopic_boost"] == 0 && isempty(config["sweep"]["homotopic_boost"])
    @test load_network_config(NETWORK_CONFIG_DIR;
                              args = ["--sweep.homotopic_boost=0...0.2:3"])["sweep"]["homotopic_boost"] == [0.0, 0.1, 0.2]
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = ["--connectome.homotopic_boost=-0.1"])
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = ["--analysis.fc_measure=plv"])
    @test network_settings_from_config(overridden).conduction_velocity == Inf
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR;
                                                 args = ["--coupling.global_coupplng=1"])
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR;
                                                 args = ["--heterogeneity.spread_parameters=[\"η_0E\"]"])
end

@testset "trial-averaged FC" begin
    first_trial = (aec = [0 0.2 0.4; 0.2 0 0.1; 0.4 0.1 0], burst_overlap = [0 NaN 1; NaN 0 NaN; 1 NaN 0])
    second_trial = (aec = [0 0.4 0.6; 0.4 0 0.3; 0.6 0.3 0], burst_overlap = [0 0.5 3; 0.5 0 NaN; 3 NaN 0])
    average = average_connectivity([first_trial, second_trial])
    @test average.aec ≈ [0 0.3 0.5; 0.3 0 0.2; 0.5 0.2 0]
    @test average.burst_overlap[1, 2] == 0.5 && average.burst_overlap[1, 3] == 2     # NaN trials left out
    @test isnan(average.burst_overlap[2, 3])
    @test average_connectivity([first_trial]).aec == first_trial.aec
    @test similarity_between_trials([first_trial.aec, second_trial.aec]) ≈ 1
    @test isnan(similarity_between_trials([first_trial.aec]))
    # how high the model-vs-MEG correlation can go
    @test meg_similarity_ceiling([first_trial.aec, first_trial.aec]).ceiling ≈ 1
    @test meg_similarity_ceiling([first_trial.aec, -first_trial.aec]).ceiling == 0
end

@testset "MEG functional connectivity script" begin
    # two short "recordings" of 4 regions at 600 Hz, through the script itself
    mktempdir() do dir
        for file in 1:2
            recording = randn(Xoshiro(file), 4, 600 * 20)
            JLD2.jldsave(joinpath(dir, "recording$file.jld2"); recording)
        end
        output_path = joinpath(dir, "meg_fc.jld2")
        script = joinpath(@__DIR__, "..", "scripts", "meg_functional_connectivity.jl")
        run(pipeline(`$(Base.julia_cmd()) $script $dir --analysis.bursts=false --analysis.meg_fc=$output_path`;
                     stdout = devnull))

        analysis = load_network_config(NETWORK_CONFIG_DIR; use_local = false)["analysis"]
        recording_aecs = load_meg_recording_fcs(output_path)
        @test load_meg_connectivity(output_path, analysis)[:aec] ≈ mean(recording_aecs)
        recordings = load_meg_recordings(output_path, [:aec])
        @test recordings.names == ["recording1.jld2", "recording2.jld2"]
        @test [only(fcs) for fcs in recordings.fcs] == [:aec => matrix for matrix in recording_aecs]
        meg_fc = load_meg_connectivity(output_path, analysis)
        @test meg_matrix(meg_fc, :coherence) ≈ mean(load_meg_recording_fcs(output_path, :coherence))
        @test meg_matrix(Dict(:aec => zeros(4, 4)), :coherence) === nothing      # a file from before the coherence
        @test meg_matrix(nothing, :coherence) === nothing
        @test length(recording_aecs) == 2 && size(first(recording_aecs)) == (4, 4)
        # MEG and model computed with different settings are not compared
        other_analysis = merge(analysis, Dict("orthogonalisation" => "none"))
        @test_throws ArgumentError load_meg_connectivity(output_path, other_analysis)
        @test load_meg_connectivity(joinpath(dir, "missing.jld2"), analysis) === nothing
    end
end

@testset "network against a brute-force simulation" begin
    # the whole rate history kept in a list instead of a ring buffer, with one-way
    # connections and a delay that depends on the direction
    weights = [0 0.5 1.0; 0.2 0 0; 0.7 0.3 0]
    lengths_mm = [0 150.0 40; 80 0 60; 200 33 0]
    settings = NetworkSettings(global_coupling = 3.0, conduction_velocity = 7.0, coupling_to_inhibitory = 0.4,
                               duration_ms = 200.0, buffer_ms = 100.0, sampling_rate = 500.0)
    rng = Xoshiro(4)
    start_states = random_start_states(fill(params, 3), 0.01, Xoshiro(9))
    states = [Vector(row) for row in eachrow(start_states)]
    rates, input, output = Vector{Float64}[], zeros(3), zeros(3, 100)
    for step in 0:29_999                    # 300 ms in steps of 0.01 ms
        if step % 10 == 0                   # the coupling step, 0.1 ms
            push!(rates, first.(states))
            for i in 1:3
                delays = round.(Int, lengths_mm[i, :] ./ 7.0 ./ 0.1)       # mm / (m/s) = ms
                input[i] = 3.0 * sum(weights[i, j] * rates[max(1, end - delays[j])][j] for j in 1:3)
            end
        end
        for i in 1:3
            change = Vector(mass_model_drift(SVector{14}(states[i]), params))
            change[5] += params.αEE * input[i]
            change[7] += params.αIE * 0.4 * input[i]
            states[i] = states[i] .+ 0.01 .* change
            states[i][13] += params.σE * sqrt(0.01) * randn(rng)
            states[i][14] += params.σI * sqrt(0.01) * randn(rng)
        end
        sample, remainder = divrem(step + 1 - 10_000, 200)
        sample > 0 && remainder == 0 &&
            (output[:, sample] = [mass_model_current(SVector{14}(state), params) for state in states])
    end
    connectome = Connectome(["a", "b", "c"], weights, lengths_mm)
    @test simulate_network(params, connectome, settings; seed = 4, start_states) ≈ output rtol = 1e-9
end

@testset "a run folder means the generation the run has got to" begin
    run_dir = mktempdir()
    for (gen, η_0E) in ((2, 1.0), (9, 5.0))         # Gen9 is a leftover of an earlier run
        folder = joinpath(run_dir, "generations", "Gen$gen", "Phenotype1")
        mkpath(folder)
        phenotype = from_chromosome_phenotype(encode_params(MassModelParameters(params; η_0E)), 0)
        push!(phenotype.fitness_history, 1.0)
        save_phenotype_json(phenotype, joinpath(folder, "phenotype1.json"))
        write(joinpath(dirname(folder), "gen_info.json"), """{"top_min": {"index": 1}}""")
    end
    write(joinpath(run_dir, "progress.csv"), "generation,best\n9,1.0\n1,1.0\n2,1.0\n")
    @test load_phenotype_parameters(run_dir)[1].η_0E ≈ 1.0
    @test occursin("Gen2", best_ga_phenotype_file(run_dir))
end

@testset "sweep FC figures" begin
    sweep_dir = mktempdir()
    structure = [0 1 0.5; 1 0 0.2; 0.5 0.2 0]
    write(joinpath(sweep_dir, "network.toml"), "[sweep]\nglobal_coupling = [0.0, 1.0]\nconduction_velocity = [5.0, 10.0]\n")
    @test isempty(plot_sweep_fc(sweep_dir, structure))          # no matrices saved
    # one of the four points is missing, as when it blew up
    for (g, v) in ((0.0, 5.0), (0.0, 10.0), (1.0, 5.0))
        JLD2.jldsave(joinpath(sweep_dir, "point_G$(g)_v$(v).jld2"); fc = Dict("aec" => (g - 0.5) .* structure),
                     global_coupling = g, conduction_velocity = v)
    end
    for meg in (nothing, structure, zeros(5, 5))                # a MEG matrix of another size is left out
        figures = plot_sweep_fc(sweep_dir, structure; meg)
        @test basename.(figures) == ["fc_matrices.png", "fc_matrices_own_scale.png"]
        @test all(path -> filesize(path) > 10_000, figures)
    end
    @test_throws "no coherence" plot_sweep_fc(sweep_dir, structure; measure = :coherence)     # an old sweep
    # several homotopic boosts: one figure for each, of its own points
    boost_dir = mktempdir()
    cp(joinpath(sweep_dir, "network.toml"), joinpath(boost_dir, "network.toml"))
    for boost in (0.0, 0.1)
        JLD2.jldsave(joinpath(boost_dir, "point_G1.0_v5.0_h$boost.jld2"); fc = Dict("coherence" => structure),
                     global_coupling = 1.0, conduction_velocity = 5.0, homotopic_boost = boost)
    end
    figures = plot_sweep_fc(boost_dir, structure; measure = :coherence, homotopic_boost = 0.1, suffix = "_h0.1")
    @test basename.(figures) == ["fc_matrices_h0.1.png", "fc_matrices_own_scale_h0.1.png"] && all(isfile, figures)
    @test isempty(plot_sweep_fc(boost_dir, structure; measure = :coherence, homotopic_boost = 0.2))
    # a grid of other settings, as scripts/node_differences.jl draws
    path = plot_sweep_matrices(joinpath(sweep_dir, "differences.png"), [0.0, 0.02], 1:2,
                               Dict((0.0, 1) => structure, (0.02, 2) => structure), structure;
                               point_name = (spread, pattern) -> "spread $spread, pattern $pattern")
    @test filesize(path) > 10_000
end

@testset "sweep scores against each recording" begin
    pattern(seed) = (m = randn(Xoshiro(seed), 6, 6); m + m')
    recordings = (; names = ["one.mat", "two.mat"], fcs = [Dict(:aec => pattern(1)), Dict(:aec => pattern(2))])
    model = (; aec = pattern(1), coherence = pattern(3))         # the recordings have no coherence
    scores = compare_with_recordings(model, recordings.fcs)
    between = connectivity_similarity(pattern(1), pattern(2))
    @test Set(keys(scores)) == Set("model_vs_meg_aec_" .* ["rec1", "rec2", "recordings_mean"])
    @test scores["model_vs_meg_aec_rec1"] ≈ 1 && scores["model_vs_meg_aec_rec2"] ≈ between
    @test scores["model_vs_meg_aec_recordings_mean"] ≈ (1 + between) / 2
    @test isempty(compare_with_recordings(model, Dict{Symbol,Matrix{Float64}}[]))    # no MEG

    # the results table, with a point that blew up
    path = joinpath(mktempdir(), "sweep_results.csv")
    point(k, g, results) = merge(Dict{String,Any}("point" => k, "global_coupling" => g, "conduction_velocity" => 5.0,
                                                  "homotopic_boost" => 0.0, "blew_up" => isempty(results)), results)
    rows = [point(1, 0.5, merge(scores, Dict("model_vs_meg_aec" => 0.1))), point(2, 1.0, Dict())]
    write_sweep_results(path, rows)
    @test startswith(readline(path), "point,global_coupling,conduction_velocity,homotopic_boost,blew_up,")
    saved = read_sweep_results(path)
    @test all(isequal(saved[1][name], rows[1][name]) for name in keys(rows[1]))
    @test saved[2]["blew_up"] == true && isnan(saved[2]["model_vs_meg_aec"])

    @test best_row(saved, "model_vs_meg_aec")["point"] == 1 && best_row(saved, "missing") === nothing
    text = join(describe_meg_match(saved, :aec, recordings; label = "beta AEC"), "\n")
    @test occursin("recording 1 (one.mat): best 1.0 at G 0.5, 5.0 m/s", text)
    @test occursin("the other recordings match it at $(round(between; digits = 3))", text)
    @test occursin("beta AEC pattern matrices correlate", text)
    @test isempty(describe_meg_match([point(1, 0.5, Dict())], :aec, recordings; label = "beta AEC"))
end

@testset "an old sweep folder is tidied" begin
    sweep_dir = mktempdir()
    phenotype(folder) = joinpath(mkpath(joinpath(folder, "generations", "Gen1", "Phenotype1")), "phenotype1.json")
    write(phenotype(sweep_dir), "new")
    kept = joinpath(sweep_dir, "bursts", "generations", "Gen1", "my_violins.png")
    write(phenotype(joinpath(sweep_dir, "bursts")), "old")       # half tidied before
    write(kept, "mine")
    for name in ("point_G1.0_v5.0.jld2", "fc_matrices.png", "violins_best.png", "config_latest.toml", "network.toml",
                 "mean_aec.png", "mean_aec_h0.1.png", "my_figure.png")
        write(joinpath(sweep_dir, name), name)
    end
    move_to_sweep_folders(sweep_dir)
    @test read(phenotype(joinpath(sweep_dir, "bursts")), String) == "new" && isfile(kept)
    @test all(isfile, joinpath.(sweep_dir, ["data/point_G1.0_v5.0.jld2", "fc/fc_matrices.png", "bursts/violins_best.png",
                                            "bursts/config_latest.toml", "network.toml"]))
    @test sweep_point_files(sweep_dir) == [joinpath(sweep_dir, "data", "point_G1.0_v5.0.jld2")]
    # only the maps whose values are in the results are deleted
    @test remove_old_sweep_maps(sweep_dir, ["mean_aec"]) == 2
    @test filter(endswith(".png"), readdir(sweep_dir)) == ["my_figure.png"]
end

@testset "sweep maps" begin
    sweep_dir = mktempdir()
    rows = [Dict{String,Any}("global_coupling" => g, "conduction_velocity" => v, "model_vs_meg_aec" => g * v,
                             "model_vs_meg_aec_rec1" => g, "model_vs_meg_aec_recordings_mean" => g,
                             "mean_aec" => 0.1, "burst_fitness" => NaN) for g in (0.0, 1.0) for v in (5.0, 10.0)]
    draw(rows, boosts) = draw_sweep_maps(sweep_dir, rows; couplings = [0.0, 1.0], velocities = [5.0, 10.0], boosts,
                                         measure = :aec, recording_names = ["one.mat"])
    # no figure for the measures without a value; one value everywhere (mean_aec) is fine
    @test basename.(draw(rows, [0.0])) == ["meg_match.png", "fc.png"]
    @test all(name -> filesize(joinpath(sweep_dir, "maps", name)) > 10_000, ["meg_match.png", "fc.png"])
    parts = [merge(row, Dict("strength_vs_meg_aec" => row["global_coupling"], "pattern_vs_meg_aec" => 0.1)) for row in rows]
    @test basename.(draw(parts, [0.0])) == ["meg_match.png", "meg_match_parts.png", "fc.png"]
    boosted = [merge(row, Dict("homotopic_boost" => 0.1)) for row in rows[1:3]]          # one point is missing
    @test basename.(draw(boosted, [0.0, 0.1])) == ["meg_match_h0.1.png", "fc_h0.1.png"]
end

@testset "sweep map ticks" begin
    @test short_labels([0.0, 0.2222222, 12.88888889, 5.0, 0.5]) == ["0", "0.22", "12.89", "5", "0.5"]
    @test short_labels([0.001, 0.002]) == ["0.001", "0.002"]    # not both "0"
    @test short_labels([5.0, Inf]) == ["5", "Inf"]
    @test short_labels(1:3) == ["1", "2", "3"]
    couplings = range(0, 2; length = 20)
    @test grid_ticks(couplings, 10) == (1:2:19, short_labels(couplings)[1:2:19])
    @test grid_ticks([0.1, 0.2], 10) == (1:1:2, ["0.1", "0.2"])
    path = plot_sweep(joinpath(mktempdir(), "map.png"), couplings, range(2, 20; length = 20), rand(20, 20); label = "map")
    @test filesize(path) > 10_000
end

@testset "burst summaries skip regions without bursts" begin
    @test finite_mean([1.0, NaN, 3.0]) == 2.0 && isnan(finite_mean([NaN]))
    @test count_silent_regions([1.0, 0.1, NaN, 0.2]) == 2
end

@testset "[node_differences] settings" begin
    with_settings(settings) = check_network_config(Dict("model" => Dict("phenotype" => "phenotype1.json"),
                                                        "node_differences" => settings))["node_differences"]
    @test with_settings(Dict())["parameter"] == "η_0E" && with_settings(Dict())["num_patterns"] == 3
    @test_throws "node_differences.parameter" with_settings(Dict("parameter" => "nope"))
    @test_throws "node_differences.spread" with_settings(Dict("spread" => [-0.1]))
end

@testset "network fit" begin
    config = load_network_config(NETWORK_CONFIG_DIR)
    settings = merge(network_fit_settings_from_config(config; project_root = mktempdir()),
                     (local_parameters = [:η_0E, :σE], spread_parameters = [:η_0I]))
    genes = fit_genes(settings)
    @test [g.name for g in genes] == ["global_coupling", "conduction_velocity", "η_0E", "σE", "spread_η_0I"]
    for gene in genes, x in (0.0, 0.3, 1.0)
        @test value_to_gene(gene, gene_to_value(gene, x)) ≈ x atol = 1e-12
    end
    @test gene_to_value(genes[2], 0.5) ≈ sqrt(prod(settings.conduction_velocity_range))   # log-coded
    @test value_to_gene(genes[2], Inf) == 1.0                                              # clamped

    start = starting_genes(genes, settings, params)
    candidate = decode_candidate(start, genes, params, settings)
    @test candidate.global_coupling ≈ config["fit"]["start_global_coupling"]
    @test candidate.base_params.η_0E ≈ params.η_0E && candidate.base_params.σE ≈ params.σE
    @test candidate.base_params.κSEE == params.κSEE                 # not fitted: unchanged
    @test candidate.spread ≈ [settings.start_spread]

    # the regional pattern is the same in every candidate; only its size changes
    small = candidate_region_parameters(candidate, 40, settings)
    bigger = NetworkCandidate(candidate.base_params, 1.0, 10.0, 2 .* candidate.spread, candidate.values, nothing, nothing, nothing)
    large = candidate_region_parameters(bigger, 40, settings)
    offsets(ps) = [p.η_0I - params.η_0I for p in ps]
    @test std(offsets(small)) > 0 && all(p -> p.η_0E == params.η_0E, small)
    low, high = PARAM_BOUNDS[:η_0I]
    inside = [low < params.η_0I + o < high for o in offsets(large)]     # not clamped at a bound
    @test offsets(large)[inside] ≈ 2 .* offsets(small)[inside]

    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR;
                                                 args = ["--fit.local_parameters=[\"nope\"]"])
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR;
                                                 args = ["--fit.start_spread=0.5"])

    # fixed_coupling: G and v are no genes and stay at their starting values
    fixed_args = ["--fit.fixed_coupling=true", "--fit.start_global_coupling=1.2", "--coupling.conduction_velocity=7",
                  "--fit.spread_parameters=[]"]
    fixed = network_fit_settings_from_config(load_network_config(NETWORK_CONFIG_DIR; args = fixed_args);
                                             project_root = mktempdir())
    fixed_genes = fit_genes(fixed)
    @test [g.name for g in fixed_genes] == ["η_0E", "η_0I", "σE", "σI"]
    fixed_candidate = decode_candidate(fill(0.5, 4), fixed_genes, params, fixed)
    @test fixed_candidate.global_coupling == 1.2 && fixed_candidate.conduction_velocity == 7
    @test first.(fixed_candidate.values) == ["global_coupling", "conduction_velocity", "η_0E", "η_0I", "σE", "σI"]
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = ["--fit.fixed_coupling=true"])
    uncoupled = ["--fit.fixed_coupling=true", "--fit.regional_parameters=[\"ΔE\"]"]       # regions as separate nodes
    @test load_network_config(NETWORK_CONFIG_DIR; args = uncoupled, use_local = false)["fit"]["start_global_coupling"] == 0
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = [fixed_args; "--fit.local_parameters=[]"])

    # the exponent of the connection weights as one more gene, also at a fixed coupling
    @test load_network_config(NETWORK_CONFIG_DIR; use_local = false)["connectome"]["weight_transform"] == "log"
    power = ["--connectome.weight_transform=power", "--connectome.weight_exponent=0.25"]
    power_settings(args) = network_fit_settings_from_config(load_network_config(NETWORK_CONFIG_DIR; args, use_local = false);
                                                            project_root = mktempdir())
    exponent_settings = power_settings([fixed_args; power; "--fit.fit_weight_exponent=true"; "--fit.local_parameters=[]"])
    exponent_genes = fit_genes(exponent_settings)
    @test [g.name for g in exponent_genes] == ["weight_exponent"]
    @test starting_genes(exponent_genes, exponent_settings, params) ≈ [0.25]
    exponent_candidate = decode_candidate([0.6], exponent_genes, params, exponent_settings)
    @test exponent_candidate.weight_exponent ≈ 0.6 && Dict(exponent_candidate.values)["weight_exponent"] ≈ 0.6
    @test candidate_weights(exponent_candidate, (weights = [1.0;;], weights_at = γ -> [γ;;])) ≈ [0.6;;]
    @test candidate_weights(candidate, (; weights = [1.0;;])) == [1.0;;]
    @test !fits_weight_exponent(power_settings([fixed_args; power]))
    for bad in (["--connectome.weight_exponent=0.25"], ["--fit.fit_weight_exponent=true"],
                [power; "--fit.fit_weight_exponent=true"; "--fit.weight_exponent_range=[0.3,1.0]"],
                [power; "--fit.fit_weight_exponent=true"; "--connectome.weight_normalisation=max"],
                [uncoupled; power; "--fit.fit_weight_exponent=true"])
        @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = bad, use_local = false)
    end

    # a region whose HMM collapsed (no bursts) counts as a rate of 0, not as missing
    stats = (duration = [200.0, NaN, NaN], num_bursts = [1.1, NaN, NaN],
             collapsed = [false, true, false])
    @test isequal(silent_rows_as_zero_rate(stats).num_bursts, [1.1, 0.0, NaN])
    @test isequal(silent_rows_as_zero_rate(stats).duration, stats.duration)

    # two generations of a tiny fit (3 regions, 20 s runs) against made-up MEG statistics
    meg = mktempdir()
    for (k, suffix) in enumerate(values(BURST_STAT_SUFFIXES))
        writedlm(joinpath(meg, "real_data_$suffix.txt"), [100.0, 0.5, 1.0, 150.0][k] .* (1 .+ 0.2 .* rand(Xoshiro(k), 2, 3)), ' ')
    end
    out_dir = mktempdir()
    tiny = merge(settings, (out_dir = out_dir, num_generations = 1, population_size = 3,
                            global_coupling_range = (0.0, 2.0), start_global_coupling = 0.5))
    setup = (settings = tiny, genes = fit_genes(tiny), start_params = params, connectome = three_regions,
             weights = three_regions.weights, meg_data_dir = meg,
             fc = (band = (13, 30), orthogonalisation = "pairwise", window_s = 1.0,
                   meg_aec = [0 0.3 0.1; 0.3 0 0.2; 0.1 0.2 0]),
             network_settings = NetworkSettings(duration_ms = 20_000.0, buffer_ms = 500.0, sampling_rate = 500.0))
    log = IOBuffer()
    state1 = run_network_fit!(setup; io = log)
    @test isfile(joinpath(out_dir, "generations", "Gen1", "Phenotype1", "pop_current_burst_duration.txt"))
    @test length(vec(readdlm(joinpath(out_dir, "generations", "Gen1", "Phenotype2", "pop_current_burst_duration.txt")))) == 3
    @test isfile(joinpath(out_dir, "generations", "Gen1", "Phenotype4", "network4.json"))
    saved = JSON3.read(read(joinpath(out_dir, "generations", "Gen1", "Phenotype1", "phenotype1.json"), String))
    @test length(saved.fitness_history) == 1
    @test isfile(joinpath(out_dir, "progress.csv")) && isfile(joinpath(out_dir, "fit_state.json"))
    @test filesize(joinpath(out_dir, "generations", "Gen1", "violins.png")) > 10_000
    # every candidate's beta AEC is saved, with its correlation with the MEG AEC
    aec = readdlm(joinpath(out_dir, "generations", "Gen1", "Phenotype2", "beta_aec.csv"), ',')
    @test size(aec) == (3, 3) && aec ≈ aec' && all(iszero, diag(aec))
    fc = JLD2.load(joinpath(out_dir, "generations", "Gen1", "Phenotype2", "functional_connectivity.jld2"))
    @test fc["aec"] ≈ aec && fc["aec_vs_meg"] ≈ connectivity_similarity(aec, setup.fc.meg_aec)
    network = JSON3.read(read(joinpath(out_dir, "generations", "Gen1", "Phenotype2", "network2.json"), String))
    @test network.aec_vs_meg ≈ fc["aec_vs_meg"]
    @test readdlm(joinpath(out_dir, "meg_beta_aec.csv"), ',') ≈ setup.fc.meg_aec
    @test readlines(joinpath(out_dir, "region_labels.txt")) == three_regions.labels
    @test occursin("aec_vs_meg_best", first(readlines(joinpath(out_dir, "progress.csv"))))
    # with fc_weight the FC term is added to the burst fitness of the same candidates
    fc_dir = mktempdir()
    with_fc = merge(setup, (settings = merge(tiny, (out_dir = fc_dir, fc_weight = 2.0)),))
    run_network_fit!(with_fc; io = log)
    network_fc = JSON3.read(read(joinpath(fc_dir, "generations", "Gen1", "Phenotype2", "network2.json"), String))
    @test network_fc.aec_vs_meg ≈ network.aec_vs_meg
    @test network_fc.ssim_vs_meg ≈ structural_similarity(aec, setup.fc.meg_aec)
    @test network_fc.fitness ≈ network.fitness + 2 * (1 - network.aec_vs_meg)
    @test_throws ArgumentError run_network_fit!(merge(with_fc, (settings = merge(with_fc.settings, (fc_weight = 1.0,)),)); io = log)
    # the pattern term: a high r from the regions' strengths alone does not satisfy it
    five_strengths = [0.1, 0.3, 0.2, 0.6, 0.4]
    pattern = 0.03 .* [0 1 -1 0 0; 1 0 0 -1 0; -1 0 0 1 0; 0 -1 1 0 0; 0 0 0 0 0]
    fc_match = match_with_meg(five_strengths .* five_strengths' .- pattern ./ 5, five_strengths .* five_strengths' .+ pattern)
    @test fc_match.aec_vs_meg > 0.8 && fc_match.pattern_vs_meg < -0.8
    @test fc_fitness_terms(fc_match, (fc_weight = 0.0, fc_pattern_weight = 3.0)) ==
          (fc = 0.0, pattern = fc_term(3.0, fc_match.pattern_vs_meg), ssim = 0.0)
    @test fc_fitness_terms(fc_match, (fc_ssim_weight = 2.0,)).ssim ≈ 2 * (1 - fc_match.ssim_vs_meg)
    @test_throws ArgumentError run_network_fit!(merge(with_fc, (settings = merge(with_fc.settings, (fc_ssim_weight = 1.0,)),)); io = log)
    @test sum(fc_fitness_terms(NO_FC_MATCH, (fc_pattern_weight = 3.0,))) == PENALTY_FITNESS
    @test_throws ArgumentError run_network_fit!(merge(with_fc, (settings = merge(with_fc.settings, (fc_pattern_weight = 1.0,)),)); io = log)
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = ["--fit.fc_pattern_weight=1", "--fit.save_fc=false"])
    # a rhythm in beta costs nothing, a faster one does
    times = (1:20_000) ./ 500
    rhythm(frequency) = permutedims(sin.(2π * frequency .* times))
    @test beta_share(rhythm(20), 500) > 0.99 && beta_share(rhythm(38), 500) < 0.01 && isnan(beta_share(nothing, 500))
    @test beta_share(vcat(rhythm(20), rhythm(38)), 500) ≈ 0.5 atol = 0.01
    beta_settings = (beta_weight = 10.0, beta_target = 0.67)
    @test beta_term(0.9, beta_settings) == 0 && beta_term(0.32, beta_settings) ≈ 3.5
    @test beta_term(NaN, (;)) == 0 && beta_term(NaN, beta_settings) == PENALTY_FITNESS
    @test_throws ArgumentError run_network_fit!(merge(with_fc, (settings = merge(with_fc.settings, beta_settings),)); io = log)
    @test fc_term(0.0, NaN) == 0 && fc_term(1.0, NaN) == PENALTY_FITNESS
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = ["--fit.fc_weight=1", "--fit.save_fc=false"])
    # which phenotype a run started from is recorded, and kept when a fit is carried on
    record_dir = mktempdir()
    first_file, other_file = joinpath(record_dir, "a.json"), joinpath(record_dir, "b.json")
    write(first_file, "{}"); write(other_file, "[]")
    save_start_phenotype(record_dir, first_file)
    @test readchomp(joinpath(record_dir, "start_phenotype.txt")) == first_file
    @test read(joinpath(record_dir, "start_phenotype.json"), String) == "{}"
    write(joinpath(record_dir, "fit_state.json"), "{}")
    save_start_phenotype(record_dir, other_file)
    @test readchomp(joinpath(record_dir, "start_phenotype.txt")) == first_file
    # each candidate gets the weights of its own exponent; a fixed exponent is not carried on at another
    exponent_dir = mktempdir()
    tiny_exponent = merge(tiny, (out_dir = exponent_dir, fixed_coupling = true, local_parameters = Symbol[], spread_parameters = Symbol[],
                                 fit_weight_exponent = true, weight_transform = "power", start_weight_exponent = 0.5, start_sigma = 0.2))
    used_exponents = Channel{Float64}(100)
    weights_at(γ) = (put!(used_exponents, γ); scale_weights(three_regions.weights; transform = "power", exponent = γ))
    exponent_setup = merge(setup, (; settings = tiny_exponent, genes = fit_genes(tiny_exponent), weights_at))
    run_network_fit!(exponent_setup; io = log)
    fitted_exponents = [JSON3.read(read(joinpath(exponent_dir, "generations", "Gen1", "Phenotype$i", "network$i.json"), String)).values.weight_exponent
                        for i in 1:4]
    close(used_exponents)
    @test sort(collect(used_exponents)) ≈ sort(fitted_exponents) && allunique(fitted_exponents) && fitted_exponents[1] ≈ 0.5
    held = merge(tiny_exponent, (out_dir = mktempdir(), fit_weight_exponent = false, local_parameters = [:η_0E], num_generations = 0))
    held_setup = merge(setup, (settings = held, genes = fit_genes(held)))
    save_cmaes_state_files("fit_state.json", held.out_dir, mktempdir(), initial_cmaes_state([0.5], 0.1); generation = 1,
        settings_id = merge(fit_settings_id(held_setup.genes),
                            Dict{String,Any}("fixed_coupling" => "G 0.5, v $(held.start_conduction_velocity) m/s", "weight_exponent" => 0.5)))
    @test run_network_fit!(held_setup; io = log) isa CMAESState
    @test_throws ArgumentError run_network_fit!(merge(held_setup, (settings = merge(held, (start_weight_exponent = 0.3,)),)); io = log)
    # a fit at a fixed G and v is not carried on at another
    fixed_dir = mktempdir()
    tiny_fixed = merge(tiny, (out_dir = fixed_dir, fixed_coupling = true, start_conduction_velocity = 7.0))
    fixed_setup = merge(setup, (settings = tiny_fixed, genes = fit_genes(tiny_fixed)))
    run_network_fit!(fixed_setup; io = log)
    for i in 1:4
        saved_values = JSON3.read(read(joinpath(fixed_dir, "generations", "Gen1", "Phenotype$i", "network$i.json"), String)).values
        @test saved_values.global_coupling == 0.5 && saved_values.conduction_velocity == 7
    end
    @test_throws ArgumentError run_network_fit!(merge(fixed_setup, (settings = merge(tiny_fixed, (start_global_coupling = 0.6,)),)); io = log)
    # running again carries on at generation 2
    # even when [model] phenotype now gives other parameters (e.g. the GA has moved on), those not
    # fitted stay as they were at the start of the fit
    other_params = MassModelParameters(params; κSEE = params.κSEE + 1)
    state2 = run_network_fit!(merge(setup, (settings = merge(tiny, (num_generations = 2,)), start_params = other_params)); io = log)
    second, _ = load_phenotype_parameters(joinpath(out_dir, "generations", "Gen2", "Phenotype1", "phenotype1.json"))
    @test second.κSEE ≈ params.κSEE
    @test isdir(joinpath(out_dir, "generations", "Gen2")) && length(readlines(joinpath(out_dir, "progress.csv"))) == 3
end

@testset "network fit region by region" begin
    # the regions' shares of the FC mismatch average to 1 - r
    rng = Xoshiro(3)
    random_fc() = (a = rand(rng, 6, 6); (a .+ a') ./ 2)
    model_fc, meg_fc = random_fc(), random_fc()
    @test mean(region_fc_mismatch(model_fc, meg_fc)) ≈ 1 - connectivity_similarity(model_fc, meg_fc)
    @test region_fc_mismatch(2 .* meg_fc .+ 1, meg_fc) ≈ zeros(6) atol = 1e-12

    # targets: each region's mean over the recordings, without missing values
    meg = mktempdir()
    durations = [200.0 300 250; 220 NaN 270]
    for suffix in values(BURST_STAT_SUFFIXES)
        writedlm(joinpath(meg, "real_data_$suffix.txt"), durations, ' ')
    end
    targets = region_targets(meg, 3; stats = (:duration, :num_bursts), weights = (1.0, 2.0))
    @test targets.values[:, 1] == [210, 300, 260] && targets.scales[1] ≈ std([200.0, 300, 250, 220, 270])
    @test region_targets(meg, 3; recording = 1).values[:, 2] == [200, 300, 250]
    @test_throws ArgumentError region_targets(meg, 4)
    # two runs of three regions; the third has no bursts in either
    stats = (duration = [200.0, 310, NaN, 220, 290, NaN], num_bursts = [210.0, 300, 0, 210, 300, 0])
    burst_values = region_burst_values(stats, targets, 3)
    @test burst_values == [210 210; 300 300; 0 0]
    no_extras = (fc_weight = 0.0, fc_pattern_weight = 0.0, fc_ssim_weight = 0.0, beta_weight = 0.0, beta_target = 0.67)
    @test region_fitness(burst_values, targets, nothing, nothing, ones(3), no_extras) ≈ [0, 0, 3 * 260 / targets.scales[1]]
    with_beta = region_fitness(burst_values, targets, nothing, nothing, [0.9, 0.57, 0.9], merge(no_extras, (beta_weight = 10.0,)))
    @test with_beta[1:2] ≈ [0, 1]
    # the SSIM is one number for the network, so it costs every region the same
    aec, meg_aec = [0 0.4 0.2; 0.4 0 0.6; 0.2 0.6 0], [0 0.2 0.1; 0.2 0 0.3; 0.1 0.3 0]
    with_ssim = region_fitness(burst_values, targets, aec, meg_aec, ones(3), merge(no_extras, (fc_ssim_weight = 10.0,)))
    @test with_ssim[1:2] ≈ fill(10 * (1 - structural_similarity(aec, meg_aec)), 2)

    # [fit] regional_stats: only those statistics, whatever the GA's fitness has
    ga_options = (stats = (:duration, :power, :num_bursts), weights = (1.0, 1.0, 3.0), scale = :meg_std, recording = 0)
    @test region_target_options((regional_stats = Symbol[],), ga_options) == ga_options
    two_stats = region_targets(meg, 3; region_target_options((regional_stats = [:duration, :power],), ga_options)...)
    @test two_stats.stats == (:duration, :power) && two_stats.weights == [1, 1] && size(two_stats.values) == (3, 2)
    weighted = region_target_options((regional_stats = [:duration, :power, :num_bursts], regional_weights = [0.5, 1.0, 0.5]), ga_options)
    @test weighted.weights == (0.5, 1.0, 0.5) && region_targets(meg, 3; weighted...).weights == [0.5, 1, 0.5]
    regional = ["--fit.regional_parameters=[\"ΔE\"]", "--fit.fixed_coupling=true"]
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; use_local = false,
                                                 args = [regional; "--fit.regional_stats=[\"duration\"]"; "--fit.regional_weights=[0.5,1.0]"])
    chosen = load_network_config(NETWORK_CONFIG_DIR; args = [regional; "--fit.regional_stats=[\"duration\",\"power\"]"], use_local = false)
    @test network_fit_settings_from_config(chosen; project_root = mktempdir()).regional_stats == [:duration, :power]
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = ["--fit.regional_stats=[\"duration\"]"], use_local = false)
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = [regional; "--fit.regional_stats=[\"duration_excess\"]"], use_local = false)

    # a region pays for being away from the mean region (0.51 and 0.3 here), per gene
    @test region_difference_term([0.50, 0.3, 0.51, 0.3, 0.52, 0.3], 2, (difference_weight = 0.2,)) ≈ [0.2, 0, 0.2] atol = 1e-12

    # settings: only at a fixed coupling
    args = ["--fit.regional_parameters=[\"αII\",\"η_0E\"]", "--fit.fixed_coupling=true", "--fit.start_global_coupling=0.5"]
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = args[1:1], use_local = false)
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = [args; "--inhibitory_plasticity.enabled=true"], use_local = false)
    config = load_network_config(NETWORK_CONFIG_DIR; args, use_local = false)
    out_dir = mktempdir()
    settings = merge(network_fit_settings_from_config(config; project_root = out_dir),
                     (out_dir = out_dir, num_generations = 1, population_size = 3, fc_weight = 2.0))
    genes = fit_genes(settings)
    @test [gene.name for gene in genes] == ["αII", "η_0E"]
    # the genes of one region after the other
    x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    candidate = decode_candidate(x, genes, params, settings)
    regions = candidate_region_parameters(candidate, 3, settings)
    @test [p.η_0E for p in regions] ≈ [gene_to_value(genes[2], gene) for gene in (0.2, 0.4, 0.6)]
    @test regions[3].αII ≈ gene_to_value(genes[1], 0.5) && all(p -> p.κSEE == params.κSEE, regions)
    @test Dict(candidate.values)["η_0E_mean"] ≈ mean(p.η_0E for p in regions)

    # every region follows its own fitness: each finds its own optimum from the same candidates
    optimum = [0.2 0.7; 0.6 0.4; 0.5 0.5]'
    state = RegionalCMAESState([initial_cmaes_state([0.5, 0.5], 0.1) for _ in 1:3], nothing)
    cmaes = fit_cmaes_parameters((population_size = 10,), 2)
    for gen in 1:40
        sampled = sample_candidates(state, 10, Xoshiro(gen))
        distances = [norm(sampled[region_gene_range(i, 2), c] .- optimum[:, i]) for i in 1:3, c in 1:10]
        update_fit_distribution!(state, sampled, distances, cmaes; evaluate_mean = false)
    end
    @test distribution_mean(state) ≈ vec(optimum) atol = 0.01

    # a tiny fit, carried on from its saved state
    setup = (settings = settings, genes = genes, start_params = params, connectome = three_regions,
             weights = three_regions.weights, meg_data_dir = meg,
             fc = (band = (13, 30), orthogonalisation = "pairwise", window_s = 1.0, meg_aec = [0 0.3 0.1; 0.3 0 0.2; 0.1 0.2 0]),
             network_settings = NetworkSettings(duration_ms = 20_000.0, buffer_ms = 500.0, sampling_rate = 500.0))
    log = IOBuffer()
    first_state = run_network_fit!(setup; io = log)
    region_file = joinpath(out_dir, "generations", "Gen1", "Phenotype2", "regional_parameters.csv")
    table, header = readdlm(region_file, ',', Any; header = true)
    network = JSON3.read(read(joinpath(out_dir, "generations", "Gen1", "Phenotype2", "network2.json"), String))
    @test table[:, 1] == three_regions.labels && network.fitness ≈ mean(table[:, end])
    resumed, next_generation, _ = load_fit_state(joinpath(out_dir, "fit_state.json"))
    @test distribution_mean(resumed) == distribution_mean(first_state) && next_generation == 1
    run_network_fit!(merge(setup, (settings = merge(settings, (num_generations = 2,)),)); io = log)
    @test isdir(joinpath(out_dir, "generations", "Gen2")) && occursin("regions vs their MEG region", String(take!(log)))

    # the fitted regions can be run again, or start another fit
    saved_regions = regional_parameters(params, 3, HeterogeneitySettings(region_file = region_file))
    fitted = decode_candidate(Float64.(network.genes), genes, params, settings).region_params
    @test [p.αII for p in saved_regions] ≈ [p.αII for p in fitted] && [p.η_0E for p in saved_regions] ≈ [p.η_0E for p in fitted]
    from_file = merge(settings, (heterogeneity = HeterogeneitySettings(region_file = region_file),))
    @test regional_starting_genes(genes, from_file, params, 3) ≈ Float64.(network.genes)
    @test_throws ErrorException regional_parameters(params, 4, HeterogeneitySettings(region_file = region_file))

    # the long-range E-to-I strength fitted too: the last gene, one value for the network
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; args = ["--fit.fit_to_inhibitory=true"], use_local = false)
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR; use_local = false,
                                                 args = [args; "--fit.fit_to_inhibitory=true"; "--coupling.to_inhibitory=1.5"])
    config = load_network_config(NETWORK_CONFIG_DIR; use_local = false,
                                 args = [args; "--fit.fit_to_inhibitory=true"; "--coupling.to_inhibitory=0.4"])
    shared_dir = mktempdir()
    shared_settings = merge(network_fit_settings_from_config(config; project_root = shared_dir),
                            (out_dir = shared_dir, num_generations = 1, population_size = 3))
    with_e_to_i = decode_candidate([x; 0.7], genes, params, shared_settings)
    @test with_e_to_i.to_inhibitory == 0.7 && Dict(with_e_to_i.values)["to_inhibitory"] == 0.7
    @test [p.αII for p in with_e_to_i.region_params] == [p.αII for p in regions]
    # the same network as with that value in the network settings
    simulated(candidate, to_inhibitory) = simulate_candidate(
        candidate, three_regions, three_regions.weights,
        NetworkSettings(setup.network_settings; coupling_to_inhibitory = to_inhibitory), shared_settings; seed = 1).output
    @test simulated(with_e_to_i, 0.0) == simulated(candidate, 0.7) != simulated(candidate, 0.0)
    # it follows the network's fitness while the regions follow their own
    state = RegionalCMAESState([initial_cmaes_state([0.5, 0.5], 0.1) for _ in 1:3], initial_cmaes_state([0.4], 0.05))
    for gen in 1:40
        sampled = sample_candidates(state, 10, Xoshiro(gen))
        distances = [norm(sampled[region_gene_range(i, 2), c] .- optimum[:, i]) + abs(sampled[end, c] - 0.8) for i in 1:3, c in 1:10]
        update_fit_distribution!(state, sampled, distances, cmaes; evaluate_mean = false)
    end
    @test distribution_mean(state)[end] ≈ 0.8 atol = 0.05
    # a tiny fit saves it, and carries on from it
    shared_setup = merge(setup, (settings = shared_settings,))
    shared_state = run_network_fit!(shared_setup; io = log)
    resumed, _, _ = load_fit_state(joinpath(shared_dir, "fit_state.json"))
    @test length(distribution_mean(resumed)) == 7 && distribution_mean(resumed) == distribution_mean(shared_state)
    network = JSON3.read(read(joinpath(shared_dir, "generations", "Gen1", "Phenotype1", "network1.json"), String))
    @test network.values.to_inhibitory ≈ 0.4
    run_network_fit!(merge(shared_setup, (settings = merge(shared_settings, (num_generations = 2,)),)); io = log)
    @test isdir(joinpath(shared_dir, "generations", "Gen2"))
end

@testset "FC by band" begin
    rng, fs, n_regions, n_samples = MersenneTwister(5), 100, 12, 100 * 200
    slow_wave() = repeat(randn(rng, n_samples ÷ 200); inner = 200)      # a new amplitude every 2 s
    # two groups of regions with amplitudes in common, split differently in alpha and beta
    beta_group(region) = region <= n_regions ÷ 2 ? 1 : 2
    alpha_group(region) = isodd(region) ? 1 : 2
    function rhythms(group, band)
        amplitudes = [exp.(0.5 .* slow_wave()) for _ in 1:2]
        carriers = bandpass(randn(rng, n_regions, n_samples), fs; band)
        return reduce(vcat, [(amplitudes[group(r)] .* carriers[r, :] ./ std(carriers[r, :]))' for r in 1:n_regions])
    end
    recording(alpha) = band_aecs(rhythms(alpha, (9, 12)) .+ rhythms(beta_group, (15, 28)) .+ 0.1 .* randn(rng, n_regions, n_samples), fs)
    band_index = [findfirst(==(name), first.(FC_BANDS)) for name in ("alpha", "beta")]
    alpha_and_beta(recordings) = [[r[band] for r in recordings] for band in band_index]

    same = similarity_between_bands(alpha_and_beta([recording(beta_group) for _ in 1:3])...)
    different = similarity_between_bands(alpha_and_beta([recording(alpha_group) for _ in 1:3])...)
    @test 0.85 < same.corrected < 1.15
    @test different.corrected < 0.3
    one_recording = [randn(rng, 5, 5)]
    @test isnan(similarity_between_bands(one_recording, one_recording).corrected)
end

@testset "indirect structural paths" begin
    # a chain 1 - 2 - 3 and a weak direct connection 1 - 3
    weights = [0 4 1; 4 0 4; 1 4 0.0]
    @test path_efficiency(weights) ≈ [0 4 2; 4 0 4; 2 4 0]              # 1 to 3 is shorter through 2
    @test shortest_path_probability(weights)[1, 3] ≈ 4 / 5 * 4 / 8
    @test shortest_path_probability(weights)[1, 2] ≈ 4 / 5
    @test two_step_paths(weights)[1, 3] ≈ 4 * 4 / (sqrt(5 * 8) * sqrt(8 * 5))
    normalised = normalised_weights(weights)
    series = sum(normalised^k / factorial(k) for k in 0:15)
    @test communicability(weights) ≈ zero_diagonal(series)
    # no path, no link
    apart = [0 1 0; 1 0 0; 0 0 0.0]
    @test path_efficiency(apart) == apart
    @test shortest_path_probability(apart) == apart

    rng = MersenneTwister(3)
    shared, x_noise, y_noise = (randn(rng, 5000) for _ in 1:3)
    @test abs(partial_correlation(shared .+ x_noise, shared .+ y_noise, [shared])) < 0.05
    symmetric(m) = zero_diagonal(m .+ m')
    target, noise = symmetric(randn(rng, 40, 40)), symmetric(randn(rng, 40, 40))
    low, high = similarity_gain_interval(target, noise, target; n_resamples = 200)
    @test 0 < low < high
    @test all(similarity_gain_interval(noise, noise, target; n_resamples = 20) .== 0)
end

@testset "structure-function similarity" begin
    rng = Xoshiro(3)
    structure = rand(rng, 12, 12); structure = structure .+ structure'; structure[diagind(structure)] .= 0
    for basis in ("laplacian", "adjacency")
        modes = structural_eigenmodes(structure; basis)
        @test modes' * modes ≈ I(12) atol = 1e-10
        # any function of the matrix the modes come from is diagonal in them
        built_from_modes = modes * Diagonal(randn(rng, 12)) * modes'
        @test eigenmode_alignment(built_from_modes, modes) ≈ 1
        random_fc = randn(rng, 12, 12)
        @test eigenmode_alignment(random_fc, modes) < 0.5
        @test eigenmode_alignment(built_from_modes, modes; n_modes = 3) < 1
    end
    # the adjacency modes diagonalise the structure itself; smoothest Laplacian mode first
    @test eigenmode_alignment(structure, structural_eigenmodes(structure; basis = "adjacency")) ≈ 1
    strength = vec(sum(structure; dims = 2))
    first_mode = structural_eigenmodes(structure)[:, 1]
    @test abs(dot(first_mode, sqrt.(strength) ./ norm(sqrt.(strength)))) ≈ 1
    @test_throws ArgumentError structural_eigenmodes(structure; basis = "nope")

    @test matrix_similarity(structure, structure; measure = "pearson") ≈ 1
    @test matrix_similarity(structure, 2 .* structure .^ 3; measure = "spearman") ≈ 1   # ranks only
    @test matrix_similarity(structure, structure; measure = "pearson") >
          matrix_similarity(structure .^ 3, structure; measure = "pearson")
    @test_throws ArgumentError matrix_similarity(structure, structure; measure = "eigenmodes")
end

@testset "FC fit" begin
    uneven = Connectome(["a", "b", "c"], [0 2 1; 2 0 0.5; 1 0.5 0.0], fill(50.0, 3, 3) - 50I)
    config = load_network_config(NETWORK_CONFIG_DIR)
    settings = fc_fit_settings_from_config(config; project_root = mktempdir())
    @test settings.target == "structure" && settings.measure == "pearson"
    @test [g.name for g in fit_genes(settings)] == ["global_coupling", "conduction_velocity"]
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR;
                                                 args = ["--fc_fit.measure=\"cosine\""])
    @test_throws ConfigError load_network_config(NETWORK_CONFIG_DIR;
                                                 args = ["--fc_fit.measure=\"eigenmodes\"", "--fc_fit.target=\"meg\""])
    @test_throws ArgumentError fc_targets(merge(settings, (target = "meg",)), uneven.weights, nothing)
    @test_throws ArgumentError fc_targets(merge(settings, (target = "fmri",)), uneven.weights, nothing)
    @test_throws ArgumentError fc_targets(merge(settings, (target = "fmri",)), uneven.weights, nothing, ones(2, 2))
    fmri_fc = [1 0.4 0.2; 0.4 1 0.1; 0.2 0.1 1]
    fmri_targets = fc_targets(merge(settings, (target = "fmri",)), uneven.weights, nothing, fmri_fc)
    @test fmri_targets.target === fmri_fc
    fmri_comparisons = compare_fc(fmri_fc, fmri_targets, merge(settings, (target = "fmri",)))
    @test fmri_comparisons["fmri_pearson"] ≈ 1
    @test fc_fitness(fmri_comparisons, merge(settings, (target = "fmri",))) ≈ 0 atol = 1e-12

    # fitness = 1 - the chosen similarity
    targets = fc_targets(settings, uneven.weights, nothing)
    comparisons = compare_fc(uneven.weights, targets, settings)
    @test comparisons["structure_pearson"] ≈ 1 && !haskey(comparisons, "meg_pearson")
    @test fc_fitness(comparisons, settings) ≈ 0 atol = 1e-12
    @test fc_fitness(Dict("structure_pearson" => NaN), settings) == PENALTY_FITNESS

    # two generations of a tiny fit (3 regions, 20 s runs) against the structure
    meg_aec = [0 0.3 0.1; 0.3 0 0.2; 0.1 0.2 0]
    out_dir = mktempdir()
    tiny = merge(settings, (out_dir = out_dir, num_generations = 1, population_size = 3,
                            measure = "spearman", global_coupling_range = (0.0, 2.0), start_global_coupling = 0.5))
    fc = (band = (13, 30), orthogonalisation = "pairwise", window_s = 1.0, meg_aec)
    setup = (settings = tiny, genes = fit_genes(tiny), start_params = params, connectome = uneven,
             weights = uneven.weights, fc, targets = fc_targets(tiny, uneven.weights, meg_aec),
             network_settings = NetworkSettings(duration_ms = 20_000.0, buffer_ms = 500.0, sampling_rate = 500.0))
    log = IOBuffer()
    run_fc_fit!(setup; io = log)
    aec = readdlm(joinpath(out_dir, "generations", "Gen1", "Phenotype2", "beta_aec.csv"), ',')
    @test size(aec) == (3, 3) && aec ≈ aec' && all(iszero, diag(aec))
    network = JSON3.read(read(joinpath(out_dir, "generations", "Gen1", "Phenotype2", "network2.json"), String))
    @test network.fitness ≈ 1 - rank_similarity(aec, uneven.weights)
    @test network.similarity.meg_pearson ≈ connectivity_similarity(aec, meg_aec)
    @test haskey(network.similarity, :structure_eigenmodes)
    @test readdlm(joinpath(out_dir, "structure.csv"), ',') ≈ uneven.weights
    @test strip(read(joinpath(out_dir, "fc_target.txt"), String)) == "structure"
    @test occursin("best_structure_pearson", first(readlines(joinpath(out_dir, "progress.csv"))))
    # running again carries on at generation 2; another objective is refused
    other_params = MassModelParameters(setup.start_params; κSII = setup.start_params.κSII / 2)
    run_fc_fit!(merge(setup, (settings = merge(tiny, (num_generations = 2,)), start_params = other_params)); io = log)
    second, _ = load_phenotype_parameters(joinpath(tiny.out_dir, "generations", "Gen2", "Phenotype1", "phenotype1.json"))
    @test second.κSII ≈ setup.start_params.κSII        # not fitted: as at the start of the fit
    @test isdir(joinpath(out_dir, "generations", "Gen2")) && length(readlines(joinpath(out_dir, "progress.csv"))) == 3
    @test_throws ArgumentError run_fc_fit!(merge(setup, (settings = merge(tiny, (num_generations = 3,
                                                                                 measure = "pearson")),)); io = log)
    # with inhibitory plasticity each candidate's learned κSEI is saved
    plastic = merge(tiny, (out_dir = mktempdir(), inhibitory_plasticity =
                           HomeostaticPlasticity(enabled = true, burn_in_ms = 4000.0)))
    run_fc_fit!(merge(setup, (settings = plastic,)); io = log)
    @test isfile(joinpath(plastic.out_dir, "generations", "Gen1", "Phenotype2", "learned_parameter.csv"))
end

end
