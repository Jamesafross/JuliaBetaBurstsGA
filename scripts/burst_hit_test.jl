# How many real bursts does each burst method find, and how many does it make up?
#
#   ./run scripts/burst_hit_test.jl [N_REGIONS] [--section.key=value ...]
#
# Real MEG can't answer this, because nobody knows when its bursts really are.
# So this makes signals with bursts planted at known times and compares what the
# HMM and the threshold method find with what was planted, burst by burst.
#
# The signals: 240 s of background noise filtered to 1-48 Hz, whose power falls
# with frequency (as f^-0.7, close to the MEG's spread over the bands), plus
# about one burst per second of 15-28 Hz with a median length of 250 ms (most
# are 150-420 ms). The strength of the bursts is their peak amplitude over the
# standard deviation of the background within the beta band; 0 is noise alone.
# Every strength has N_REGIONS signals (default 24).
#
# A found burst and a planted one match if they share at least half of the
# shorter one. Reported for each strength and method:
#   - hits:         share of the planted bursts that were found. In brackets what
#                   chance gives (the found bursts shifted in time): a method that
#                   calls more of the time a burst gets more hits by chance.
#   - false:        share of the found bursts that match no planted one.
#   - false/min:    the same, as a number per minute.
#   - start, end:   found minus planted (ms) for the hits: median, and the median
#                   size of the error in brackets. The planted start and end are where the burst
#                   is at half of its peak.
#   - ms, per s, amplitude: the burst statistics, to compare with the MEG's.
# The settings of both methods come from config/ga/bursts.toml. "peak band" is the
# threshold method on 3 Hz either side of each signal's own beta peak.

const LOG_NAME = "burst_hit_test_log.txt"
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

const FS = 600.0                              # Hz, as the MEG
const SECONDS = 240
const STRENGTHS = [0.0, 1.0, 1.5, 2.0, 3.0, 4.0]

"""Noise of SD 1 between 1 and 48 Hz, with power falling as f^-0.7."""
function background_noise(n::Integer, rng::AbstractRNG)
    frequencies = (0:(n ÷ 2)) .* (FS / n)
    gain = [1 <= f <= 48 ? f^-0.35 : 0.0 for f in frequencies]
    noise = DSP.irfft(DSP.rfft(randn(rng, n)) .* gain, n)
    return noise ./ std(noise)
end

"""SD of `signal` within the beta band (13-30 Hz)."""
beta_sd(signal) = std(filtfilt(digitalfilter(Bandpass(13, 30), Butterworth(4); fs = FS), signal))

"""
    plant_bursts(n, rng) -> (bursts, times)

A signal of `n` samples that is zero except for bursts with a peak of 1, and
the (start, end) of each burst in seconds, where it is at half its peak.
"""
function plant_bursts(n::Integer, rng::AbstractRNG)
    signal = zeros(n)
    times = Tuple{Float64,Float64}[]
    t = 0.5 + rand(rng)
    while true
        duration = clamp(0.25 * exp(0.4 * randn(rng)), 0.1, 0.8)   # at half height
        whole = 2 * duration                                       # a Hann window is above half for half its length
        t + whole < n / FS - 0.5 || break
        samples = round(Int, t * FS):round(Int, (t + whole) * FS)
        window = sin.(range(0, π; length = length(samples))) .^ 2
        frequency, phase = 15 + 13 * rand(rng), 2π * rand(rng)
        signal[samples] .+= window .* sin.(2π * frequency .* (samples ./ FS) .+ phase)
        push!(times, (t + duration / 2, t + 3 * duration / 2))
        t += whole + 0.45 * randexp(rng)                           # about one burst per second
    end
    return signal, times
end

"""The bursts of one row of a burst mask, as (start, end) in seconds."""
function found_bursts(mask::AbstractVector{Bool}, fs::Real)
    edges = diff([false; mask; false])
    return [((first - 1) / fs, (last - 1) / fs) for (first, last) in zip(findall(==(1), edges), findall(==(-1), edges))]
end

"""True if two bursts share at least half of the shorter one."""
is_match(a, b) = min(a[2], b[2]) - max(a[1], b[1]) >= 0.5 * min(a[2] - a[1], b[2] - b[1])

"""For each burst of `these`, the index of the burst of `others` that overlaps it most among its matches (0: none)."""
function matches(these, others)
    return map(these) do burst
        overlap = [is_match(burst, other) ? min(burst[2], other[2]) - max(burst[1], other[1]) : -Inf for other in others]
        isempty(overlap) || maximum(overlap) == -Inf ? 0 : argmax(overlap)
    end
end

"""Move every burst `shift` seconds later, wrapping around the end of the signal."""
shifted(bursts, shift) = [(s, s + b[2] - b[1]) for b in bursts for s in (mod(b[1] + shift, SECONDS),)]

percent(x) = isfinite(x) ? "$(round(Int, 100x))%" : "-"
middle(values) = isempty(values) ? NaN : median(values)
whole_ms(x) = isfinite(x) ? string(round(Int, 1000x)) : "-"

n_regions = parse(Int, get(script_args(), 1, "24"))
around_peak = merge(burst_options.threshold, (; peak_halfwidth = 3.0))
methods = ["HMM" => merge(burst_options, (; method = :hmm)),
           "threshold" => merge(burst_options, (; method = :threshold)),
           "peak band" => merge(burst_options, (; method = :threshold, threshold = around_peak))]
println("$n_regions signals of $SECONDS s per strength; threshold settings: ",
        join(("$key = $value" for (key, value) in pairs(burst_options.threshold)), ", "), "\n")
println(rpad("strength", 10), rpad("method", 12), rpad("hits (chance)", 15), rpad("false", 7), rpad("false/min", 11),
        rpad("start ms", 13), rpad("end ms", 13), rpad("ms", 6), rpad("per s", 7), "amplitude")
for strength in STRENGTHS
    n = round(Int, SECONDS * FS)
    rng = Xoshiro(1)                      # the same noise and bursts at every strength
    planted = Vector{Vector{Tuple{Float64,Float64}}}(undef, n_regions)
    signals = zeros(n_regions, n)
    for region in 1:n_regions
        noise = background_noise(n, rng)
        bursts, planted[region] = plant_bursts(n, rng)
        signals[region, :] = noise .+ strength * beta_sd(noise) .* bursts
        strength == 0 && empty!(planted[region])
    end
    for (label, options) in methods
        stats = burst_stats(signals, FS, options)
        found = [found_bursts(stats.burst_mask[region, :], burst_sampling_rate(options)) for region in 1:n_regions]
        hit = [matches(planted[region], found[region]) for region in 1:n_regions]
        by_chance = [matches(planted[region], shifted(found[region], shift)) for region in 1:n_regions for shift in (37, 91, 153)]
        n_false = sum(count(==(0), matches(found[region], planted[region])) for region in 1:n_regions)
        share(m) = mean(reduce(vcat, m) .> 0)
        errors(edge) = [found[r][k][edge] - planted[r][p][edge] for r in 1:n_regions for (p, k) in enumerate(hit[r]) if k > 0]
        error_text(edge) = "$(whole_ms(middle(errors(edge)))) ($(whole_ms(middle(abs.(errors(edge))))))"
        println(rpad(strength, 10), rpad(label, 12),
                rpad(strength == 0 ? "-" : "$(percent(share(hit))) ($(percent(share(by_chance))))", 15),
                rpad(percent(n_false / sum(length, found)), 7), rpad(fmt(60 * n_false / (n_regions * SECONDS)), 11),
                rpad(strength == 0 ? "-" : error_text(1), 13), rpad(strength == 0 ? "-" : error_text(2), 13),
                rpad(fmt(middle(filter(isfinite, stats.duration))), 6), rpad(fmt(median(stats.num_bursts)), 7),
                fmt(middle(filter(isfinite, stats.power))))
        flush(stdout)
    end
end
