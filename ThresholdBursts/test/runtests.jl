# Tests of ThresholdBursts on its own:
#   julia --project=ThresholdBursts -e 'using Pkg; Pkg.test()'
# JuliaBetaBurstsGA's test/runtests.jl also runs them.

using Test, Random
if isdefined(@__MODULE__, :ThresholdBursts)
    using .ThresholdBursts      # already included, by JuliaBetaBurstsGA's tests
else
    using ThresholdBursts
end

"""Noise with 20 Hz bursts of `burst_s` seconds starting at the times `starts` (s)."""
function signal_with_bursts(starts, burst_s; seconds = 60, fs = 500, noise = 0.1, seed = 1)
    times = (0:(seconds * fs - 1)) ./ fs
    in_burst = [any(start -> start <= t < start + burst_s, starts) for t in times]
    return in_burst .* sin.(2pi * 20 .* times) .+ noise .* randn(MersenneTwister(seed), length(times))
end

@testset "ThresholdBursts" begin

@testset "envelope" begin
    fs = 100
    times = (0:(20 * fs - 1)) ./ fs
    middle = (5 * fs):(15 * fs)     # away from the ends of the recording
    # a 20 Hz sine of amplitude 3 has a flat envelope of 3; one at 5 Hz is filtered out
    @test all(isapprox.(band_envelope(3 .* sin.(2pi * 20 .* times), fs)[middle], 3; atol = 0.05))
    @test all(<(0.05), band_envelope(3 .* sin.(2pi * 5 .* times), fs)[middle])
    @test_throws ArgumentError band_envelope(randn(1000), 100; band = (13, 60))
    @test_throws ArgumentError band_envelope(randn(1000), 100; band = (30, 13))
end

@testset "resampling" begin
    # 80 Hz would alias to 20 Hz at 100 Hz: it must be filtered out, not folded into beta
    times = (0:(20 * 600 - 1)) ./ 600
    resampled = resample_signal(5 .+ sin.(2pi * 80 .* times), 600, 100)
    @test length(resampled) == 2000
    @test maximum(abs, resampled[200:1800]) < 0.02
    @test resample_signal([1.0, 2.0, 3.0], 100, 100) == [-1.0, 0.0, 1.0]
end

@testset "threshold" begin
    envelope = collect(0.0:100.0)
    @test envelope_threshold(envelope; percentile = 75) == 75
    @test envelope_threshold(envelope; rule = :median, median_multiple = 1.5) == 75
    @test_throws ArgumentError envelope_threshold(envelope; percentile = 100)
    @test_throws ArgumentError envelope_threshold(envelope; rule = :mean)
end

@testset "bursts from an envelope" begin
    # at 100 Hz a sample is 10 ms: bursts of 60, 20 and 70 ms, gaps of 20 and 100 ms
    envelope = Float64[0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, zeros(10)..., 1, 1, 1, 1, 1, 1, 1, 0]
    find(; kwargs...) = find_bursts(envelope, 0.5, 100; kwargs...)
    @test find(min_duration_ms = 0) == [2:7, 10:11, 22:28]
    @test find(min_duration_ms = 50) == [2:7, 22:28]
    @test find(min_duration_ms = 60) == [2:7, 22:28]                      # exactly the minimum is kept
    @test find(min_duration_ms = 50, merge_gap_ms = 20) == [2:11, 22:28]  # joined before short ones are dropped
    @test find(min_duration_ms = 50, merge_gap_ms = 100) == [2:28]
    @test find_bursts(envelope, 2.0, 100) == UnitRange{Int}[]
    @test find_bursts(ones(10), 0.5, 100) == [1:10]
end

@testset "statistics" begin
    envelope = zeros(100)
    envelope[11:20] .= 2.0
    envelope[15] = 3.0
    envelope[41:60] .= 5.0
    stats = burst_statistics([11:20, 41:60], envelope, 100)
    @test stats.duration ≈ 150 && stats.amplitude ≈ 4 && stats.rate ≈ 2
    @test stats.interval ≈ 200 && stats.fraction_bursting ≈ 0.3
    # a burst cut off by the end counts in the rate, not in the duration or amplitude
    envelope[91:100] .= 9.0
    cut_off = burst_statistics([11:20, 41:60, 91:100], envelope, 100)
    @test cut_off.duration ≈ 150 && cut_off.amplitude ≈ 4 && cut_off.rate ≈ 3
    none = burst_statistics(UnitRange{Int}[], envelope, 100)
    @test none.rate == 0 && none.fraction_bursting == 0
    @test isnan(none.duration) && isnan(none.amplitude) && isnan(none.interval)
end

@testset "known bursts are found" begin
    starts = 2:3:56                              # 19 bursts of 300 ms in 60 s
    signal = signal_with_bursts(starts, 0.3)
    result = detect_bursts(signal, 500; rule = :median, median_multiple = 4)
    @test length(result.bursts) == length(starts)
    @test all(isapprox.((first.(result.bursts) .- 1) ./ result.fs, starts; atol = 0.05))
    @test 250 < result.duration < 380
    @test result.rate ≈ length(starts) / 60
    # the units of the signal make no difference
    @test detect_bursts(1e-12 .* signal .+ 1e-9, 500; rule = :median, median_multiple = 4).bursts == result.bursts
    # with bursts 10% of the time, the 75th percentile still calls about 25% burst
    @test detect_bursts(signal, 500; min_duration_ms = 0).fraction_bursting ≈ 0.25 atol = 0.01
end

@testset "a constant-amplitude rhythm" begin
    times = (0:(60 * 500 - 1)) ./ 500
    rhythm = sin.(2pi * 20 .* times) .+ 0.05 .* randn(MersenneTwister(1), length(times))
    @test detect_bursts(rhythm, 500; rule = :median).rate == 0
    @test detect_bursts(rhythm, 500; rule = :percentile).rate > 0     # a percentile always finds some
end

@testset "matrix of recordings" begin
    first_row = signal_with_bursts(2:3:56, 0.3)
    second_row = signal_with_bursts(2:6:56, 0.5; seed = 2)
    data = permutedims([first_row second_row zero(first_row) fill(NaN, length(first_row))])
    result = detect_bursts(data, 500)
    @test result.failed == [false, false, true, true]
    @test result.failure_reason == ["", "", "data are constant", "data contain NaN or Inf values"]
    @test size(result.burst_mask) == (4, 6000) == size(result.envelope)
    alone = detect_bursts(second_row, 500)
    for name in (:duration, :amplitude, :rate, :interval, :fraction_bursting, :threshold)
        @test getproperty(result, name)[2] == getproperty(alone, name)
        @test all(isnan, getproperty(result, name)[3:4])
    end
    @test sum(result.burst_mask[2, :]) == sum(length, alone.bursts)
    @test !any(result.burst_mask[3:4, :])
    @test isequal(detect_bursts(data, 500; threaded = false).duration, result.duration)
    @test size(detect_bursts(zeros(2, 600), 600).burst_mask) == (2, 100)      # nothing usable
end

end
