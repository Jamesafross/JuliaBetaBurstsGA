# The drive plane around a fitted phenotype: hold every parameter at its
# fitted value and vary only the two drives, η_0E and η_0I, which is where
# the noise enters the model. Finds every steady state and its eigenvalues
# across the plane, the Hopf and fold curves, any oscillations, and then
# shows where the noise takes the effective drive (η + x) and the state,
# and when the HMM calls a burst.
#
#   julia --project=dynamics -t auto dynamics/analyse_drive_plane.jl PHENOTYPE.json [OUT_DIR]
#
# e.g.
#   julia --project=dynamics -t auto dynamics/analyse_drive_plane.jl \
#       GA_data/generations/Gen50/Phenotype1/phenotype1.json
#
# Options (after the paths): --grid=41 (points per side of each map),
# --window=4 (half-width of the local map in noise SDs), --trials=4 and
# --seconds=60 (noisy trials for the burst figures), --no-scan (skip the
# burst statistics scan across the Hopf, the slowest part).
#
# Output (default runs/dynamics_output/<phenotype file name>/): see
# docs/src/dynamics.md for what each figure shows, and summary.txt for the
# numbers in words.

include(joinpath(@__DIR__, "load_dynamics.jl"))

"""Read `--name=value` options and the positional arguments."""
function read_arguments(args)
    options = Dict{String,String}()
    positional = String[]
    for arg in args
        m = match(r"^--([a-z\-]+)(?:=(.*))?$", arg)
        m === nothing ? push!(positional, arg) : (options[m.captures[1]] = something(m.captures[2], "true"))
    end
    return positional, options
end

positional, options = read_arguments(ARGS)
isempty(positional) && error("usage: dynamics/analyse_drive_plane.jl PHENOTYPE.json [OUT_DIR] [--grid=41]")
const project_root = normpath(joinpath(@__DIR__, ".."))
phenotype_path = isfile(positional[1]) ? positional[1] : path_in_project(project_root, positional[1])
out_dir = length(positional) >= 2 ? positional[2] :
          joinpath(path_in_project(project_root, "dynamics_output"), splitext(basename(phenotype_path))[1])
mkpath(out_dir)
n_grid = parse(Int, get(options, "grid", "41"))
n_std = parse(Float64, get(options, "window", "4"))
n_trials = parse(Int, get(options, "trials", "4"))
seconds = parse(Float64, get(options, "seconds", "60"))
hmm_settings = (seed = 1,)   # HMMMAR defaults, as in config/ga/bursts.toml [hmm]

params = load_phenotype_params(phenotype_path)
spread = drive_noise_std(params)
summary = IOBuffer()
"""Print a line and also keep it for summary.txt."""
say(lines...) = (println(lines...); println(summary, lines...))

say("Phenotype: ", phenotype_path)
say("Fitted drives: η_0E = ", round(params.η_0E, sigdigits = 4), ", η_0I = ", round(params.η_0I, sigdigits = 4))
say("Noise on the drives (SD of the OU input, σ √(τx/2)): E ", round(spread.E, sigdigits = 3),
    ", I ", round(spread.I, sigdigits = 3))

# 1. Steady states at the fitted point, with both cross-checks.
say("\n1. Steady states with the noise off (homotopy; checked by grid scan and multi-start Newton)")
steady = find_steady_states(params; cross_check = true)
for ss in steady
    say("   ", rpad(ss.kind, 16), " rE = ", round(ss.state[1], sigdigits = 4), ", rI = ", round(ss.state[2], sigdigits = 4),
        ";  oscillatory mode: damping ", round(ss.mode_damping, sigdigits = 3), " /s, ",
        round(ss.mode_frequency, sigdigits = 3), " Hz")
end
home = fitted_steady_state(steady)
attractors = find_attractors(params, steady)
say("   Attractors found by simulation: ",
    join([a.kind === :cycle ? "cycle ($(round(a.frequency, digits = 1)) Hz)" : "steady state" for a in attractors], ", "))
open(joinpath(out_dir, "steady_states.txt"), "w") do io
    for ss in steady
        println(io, ss.kind, "  ", join(["$(name)=$(v)" for (name, v) in zip(SKELETON_VARIABLES, ss.state)], " "))
        println(io, "  eigenvalues (1/ms): ", join(string.(round.(ss.eigenvalues, sigdigits = 5)), ", "))
    end
end

# 2. One-drive bifurcation diagrams over ±2 window widths.
say("\n2. One drive at a time (the other fixed)")
sweeps = (E = one_parameter_sweep(params, :E, range(params.η_0E - 2n_std * spread.E, params.η_0E + 2n_std * spread.E; length = 81)),
          I = one_parameter_sweep(params, :I, range(params.η_0I - 2n_std * spread.I, params.η_0I + 2n_std * spread.I; length = 81)))
for drive in (:E, :I)
    fitted = drive === :E ? params.η_0E : params.η_0I
    for b in getproperty(sweeps, drive).bifurcations
        say("   ", b.kind, " at η_0", drive, " = ", round(b.drive, sigdigits = 5), "  (",
            round((b.drive - fitted) / getproperty(spread, drive), sigdigits = 3), " noise SDs from the fit)")
    end
end
plot_one_parameter(joinpath(out_dir, "one_drive_diagrams.png"), params, sweeps)

# 3. Two-drive maps: local (± n_std noise SDs) and wide (the parameter bounds).
say("\n3. Drive-plane maps ($(n_grid) × $(n_grid))")
window = drive_window(params; n_std)
local_E = range(window[1]...; length = n_grid)
local_I = range(window[2]...; length = n_grid)
@time local_grid = drive_plane_map(params, local_E, local_I)
wide_E = range(PARAM_BOUNDS[:η_0E]...; length = n_grid)
wide_I = range(PARAM_BOUNDS[:η_0I]...; length = n_grid)
@time wide_grid = drive_plane_map(params, wide_E, wide_I)

# Hopf and fold curves by continuation from the points found on the 1-D sweeps.
curves = NamedTuple[]
for drive in (:E, :I)
    range_ = drive === :E ? (wide_E[1], wide_E[end]) : (wide_I[1], wide_I[end])
    branch = continue_in_drive(params, home.state, drive, range_)
    append!(curves, two_parameter_curves(params, branch, (wide_E[1], wide_E[end]), (wide_I[1], wide_I[end])))
end
say("   Hopf/fold curves followed by continuation: ", length(curves))
for (name, grid) in (("local", local_grid), ("wide", wide_grid))
    counts = Dict(r => count(==(r), regime.(grid)) for (r, _) in REGIMES)
    say("   $name map: ", join(["$(label): $(round(100 * counts[r] / length(grid), digits = 1))%"
                                for (r, label) in REGIMES if counts[r] > 0], ", "))
end
for (name, grid) in (("local", local_grid), ("wide", wide_grid))
    say("   $name map: an independent (rE, rI) scan agrees with the homotopy steady states at ",
        count(p -> p.scan_agrees, grid), " of ", length(grid), " points")
end
hopf = nearest_hopf(params, wide_grid, wide_E, wide_I)
local_hopf = nearest_hopf(params, local_grid, local_E, local_I)
hopf = local_hopf === nothing ? hopf : local_hopf
if hopf === nothing
    say("   No Hopf found in the maps.")
else
    say("   Nearest Hopf: η_0E = ", round(hopf.point[1], sigdigits = 4), ", η_0I = ", round(hopf.point[2], sigdigits = 4),
        ", ", round(hopf.distance_in_sd, sigdigits = 3), " noise SDs from the fitted drives")
end

# 4. Noisy trials, recorded in full, and their HMM bursts.
say("\n4. Noisy trials ($n_trials × $(seconds) s) and HMM bursts")
trials = Vector{NoisyTrial}(undef, n_trials)
Threads.@threads for k in 1:n_trials
    trials[k] = simulate_noisy_trial(params; duration = seconds * 1000, rng = Xoshiro(hash((1, k))))
end
bursts = bursts_of_trials(trials; hmm_settings...)
# the trials at the HMM's rate, lined up with its burst mask
trials = [downsample_trial(t, bursts.fs) for t in trials]
all_drive_E = reduce(vcat, [t.drive_E for t in trials])
all_drive_I = reduce(vcat, [t.drive_I for t in trials])
all_mask = vec(permutedims(bursts.burst_mask))
say("   Mean burst duration ", round(mean(filter(isfinite, bursts.burst_dur)), digits = 1), " ms, ",
    round(mean(filter(isfinite, bursts.burst_rate)), digits = 2), " bursts/s, ",
    round(100 * mean(all_mask), digits = 1), "% of time in bursts")

# Where the effective drive is when the model is bursting. The model takes
# time to respond, so use the drive averaged over the previous 100 ms.
lagged_E = reduce(vcat, [trailing_mean(t.drive_E, 10) for t in trials])
lagged_I = reduce(vcat, [trailing_mean(t.drive_I, 10) for t in trials])
edges_E = range(window[1]...; length = 21)
edges_I = range(window[2]...; length = 21)
"""Bin centres from bin edges."""
centres(edges) = (edges[1:end-1] .+ edges[2:end]) ./ 2
burst_map = (centres_E = centres(edges_E), centres_I = centres(edges_I),
             probability = burst_probability_map(lagged_E, lagged_I, all_mask, edges_E, edges_I))

# Fraction of time the effective drive is past the Hopf (on the
# oscillating side of the zero-damping line of the local map).
"""Damping of the least-damped oscillatory mode at the local-map grid point nearest the drives."""
function damping_at(drive_E, drive_I)
    i = clamp(searchsortedlast(local_E, drive_E), 1, n_grid)
    j = clamp(searchsortedlast(local_I, drive_I), 1, n_grid)
    return mode_damping(local_grid[i, j])
end
past_hopf = [damping_at(e, i) < 0 for (e, i) in zip(lagged_E, lagged_I)]
say("   Effective drive past the Hopf (oscillating side) ", round(100 * mean(past_hopf), digits = 1), "% of the time; ",
    "P(burst | past Hopf) = ", round(mean(all_mask[past_hopf]); digits = 2),
    ", P(burst | not past) = ", round(mean(all_mask[.!past_hopf]); digits = 2))

for (name, lagged, sd) in (("η_0E", lagged_E, spread.E), ("η_0I", lagged_I, spread.I))
    shift = (mean(lagged[all_mask]) - mean(lagged[.!all_mask])) / sd
    say("   Drive to ", name[end], " over the 100 ms before each sample: ",
        round(shift, sigdigits = 2), " noise SDs higher in bursts than outside")
end

cloud = (all_drive_E[1:5:end], all_drive_I[1:5:end])
plot_drive_plane(joinpath(out_dir, "drive_plane_local.png"), params, local_grid, local_E, local_I, curves;
                 cloud, burst_map, title = "Drive plane around the fitted point (± $(n_std) noise SDs)")
plot_drive_plane(joinpath(out_dir, "drive_plane_wide.png"), params, wide_grid, wide_E, wide_I, curves;
                 cloud, title = "Drive plane over the GA's parameter bounds")

first_mask = bursts.burst_mask[1, :]
plot_phase_portrait(joinpath(out_dir, "phase_portrait.png"), params, steady, attractors, trials[1], first_mask)
plot_bursts_in_state_space(joinpath(out_dir, "bursts_in_state_space.png"), params, trials[1], first_mask,
                           home.state, bursts.envelope[1, :])
distance = distance_from_steady_state(trials[1].states, home.state)
say("   Distance from the steady state (scaled): in bursts ", round(median(distance[first_mask]), sigdigits = 3),
    ", outside ", round(median(distance[.!first_mask]), sigdigits = 3), " (medians, trial 1)")

# 5. Burst statistics along a line across the Hopf, at three noise levels.
if !haskey(options, "no-scan")
    say("\n5. Burst statistics with the mean drive moved across the Hopf, and the noise scaled")
    direction = towards_hopf_direction(params)
    say("   Direction (noise SDs): η_0E ", round(direction[1], digits = 2), ", η_0I ", round(direction[2], digits = 2))
    scan = burst_stats_scan(params, direction; offsets_in_sd = -3:1.0:3, n_trials,
                            duration = seconds * 1000, hmm_settings...)
    plot_burst_stats_scan(joinpath(out_dir, "burst_stats_across_hopf.png"), scan)
    open(joinpath(out_dir, "burst_stats_across_hopf.csv"), "w") do io
        println(io, join(keys(scan.rows[1]), ","))
        foreach(row -> println(io, join(values(row), ",")), scan.rows)
    end
    for row in scan.rows
        say("   σ×", row.noise_scale, ", offset ", row.offset, " SD: damping ",
            round(row.damping, sigdigits = 3), " /s, duration ", round(row.duration, digits = 1), " ms, ",
            round(row.num_bursts, digits = 2), " /s, power ", round(row.power, sigdigits = 3),
            ", in bursts ", round(100 * row.fraction, digits = 1), "%")
    end
end

write(joinpath(out_dir, "summary.txt"), String(take!(summary)))
println("\nFigures and summary.txt written to ", out_dir)
