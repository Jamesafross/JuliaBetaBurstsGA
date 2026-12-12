# Tests for the drive-plane analysis code in dynamics/src.
#
#   julia --project=dynamics dynamics/test_dynamics.jl

using Test
include(joinpath(@__DIR__, "load_dynamics.jl"))

example = load_phenotype_params(joinpath(@__DIR__, "example_phenotype.json"))
Random.seed!(7)
random_params = [random_phenotype().params for _ in 1:15]

@testset "drive-plane analysis" begin
    @testset "skeleton matches the GA's model with the noise off" begin
        for p in (example, random_params[1:3]...)
            u = rand(12) .+ 0.01
            full = mass_model_drift(SVector{14,Float64}(u..., 0.0, 0.0), p)
            @test skeleton_drift(u, p) ≈ full[1:12]
            state = SVector{12,Float64}(u)
            @test skeleton_output(state, p) ≈ mass_model_current(SVector{14,Float64}(u..., 0.0, 0.0), p)
        end
        p = with_drives(example, 1.0, -2.0)
        @test (p.η_0E, p.η_0I, p.κSEE) == (1.0, -2.0, example.κSEE)
    end

    @testset "Jacobian agrees with finite differences" begin
        u = SVector{12,Float64}(rand(12) .+ 0.01)
        J = skeleton_jacobian(u, example)
        h = 1e-6
        for k in 1:12
            e = SVector{12,Float64}(ntuple(i -> i == k ? h : 0.0, 12))
            column = (skeleton_drift(u + e, example) - skeleton_drift(u - e, example)) / 2h
            @test isapprox(J[:, k], column; rtol = 1e-5, atol = 1e-7)
        end
    end

    @testset "every steady state found, three ways" begin
        for p in (example, random_params...)
            homotopy = unique_rates(steady_state_rates_homotopy(p))
            for (rE, rI) in homotopy
                state = state_from_rates(rE, rI, p)
                @test norm(skeleton_drift(state, p)) < 1e-8 * (1 + norm(state))
            end
            # the grid scan finds the same set inside its range
            in_range = filter(r -> all(1e-6 .< r .< 1e2), homotopy)
            @test compare_root_sets("grid scan", in_range, steady_state_rates_scan(p; n_grid = 300))
            # Newton from random starts finds nothing the homotopy missed
            multistart = [(s[1], s[2]) for s in steady_states_multistart(p; n_starts = 300)]
            @test compare_root_sets("multi-start Newton", homotopy, multistart; may_miss = true)
        end
    end

    @testset "stability" begin
        ss = classify_steady_state(fitted_steady_state(find_steady_states(example)).state, example)
        @test ss.stable
        @test ss.growth_rate < 0
        @test 13 < ss.mode_frequency < 30
        @test ss.mode_damping > 0
    end

    @testset "attractors" begin
        # far below the Hopf in η_0I the steady state attracts everything
        p = with_drives(example, example.η_0E, example.η_0I - 1.5)
        steady = find_steady_states(p)
        attractors = find_attractors(p, steady)
        @test any(a -> a.kind === :steady_state, attractors)
        @test !any(a -> a.kind === :cycle, attractors)
        # past it, the steady state is unstable and there is a beta-ish cycle
        p = with_drives(example, example.η_0E, example.η_0I + 1.0)
        steady = find_steady_states(p)
        @test !any(ss -> ss.stable, steady)
        attractors = find_attractors(p, steady)
        @test any(a -> a.kind === :cycle && 10 < a.frequency < 60, attractors)
    end

    @testset "noise on the drives" begin
        trial = simulate_noisy_trial(example; duration = 60_000, rng = Xoshiro(1))
        spread = drive_noise_std(example)
        @test isapprox(std(trial.drive_E), spread.E; rtol = 0.15)
        @test isapprox(std(trial.drive_I), spread.I; rtol = 0.15)
        @test size(trial.states) == (12, 30000)   # 500 Hz by default
        slow = downsample_trial(trial, 100)
        @test size(slow.states) == (12, 6000)
        @test slow.output[1] ≈ mean(trial.output[1:5])
        @test slow.times[1] ≈ trial.times[5]
        @test_throws ArgumentError downsample_trial(trial, 300)
    end

    @testset "HMM bursts line up with the downsampled trial" begin
        trials = [simulate_noisy_trial(example; duration = 20_000, rng = Xoshiro(k)) for k in 1:2]
        bursts = bursts_of_trials(trials; seed = 1)
        @test bursts.fs == 100
        @test size(bursts.burst_mask, 2) == length(downsample_trial(trials[1], bursts.fs).times)
    end

    @testset "small helpers" begin
        @test runs_of_true([false, true, true, false, true]) == [(2, 3), (5, 5)]
        @test trailing_mean([1.0, 2.0, 3.0, 4.0], 2) == [1.0, 1.5, 2.5, 3.5]
        drives = fill(0.5, 40)
        mask = vcat(trues(10), falses(30))
        map = burst_probability_map(drives, drives, mask, [0.0, 1.0], [0.0, 1.0])
        @test map[1, 1] ≈ 0.25
        @test isnan(burst_probability_map(drives[1:5], drives[1:5], mask[1:5], [0.0, 1.0], [0.0, 1.0])[1, 1])
    end
end
