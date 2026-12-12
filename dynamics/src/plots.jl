# Figures for the drive-plane analysis (CairoMakie). Each function draws
# one figure and saves it as a PNG.

using CairoMakie

"""Colours used across the figures (bursts vs not, regimes, curves)."""
const DYN_COLOURS = (
    burst = "#f47230", quiet = "#257de0", hopf = "#191919", fold = "#6a4ce2",
    fitted = "#ec4647", noise = "#191919",
    steady = "#e6e6e6", oscillating = "#f47230", bistable_steady = "#257de0",
    bistable_cycle = "#00b894", none = "#666666",
)

"""Regime labels in plotting order, with their colours and legend names."""
const REGIMES = [(:steady, "1 stable state"),
                 (:oscillating, "oscillation"),
                 (:bistable_steady, "2 stable states"),
                 (:bistable_cycle, "stable state\n+ oscillation"),
                 (:none, "blow-up")]

"""
    draw_overlays!(ax, params, curves; cloud = nothing)

Draw on a drive-plane axis: Hopf (solid) and fold (dashed) curves, ellipses
at 1, 2 and 3 noise standard deviations around the fitted drives, an
optional cloud of effective-drive samples, and the fitted point (star).
"""
function draw_overlays!(ax, params, curves; cloud = nothing)
    if cloud !== nothing
        scatter!(ax, cloud[1], cloud[2]; color = (DYN_COLOURS.noise, 0.08), markersize = 2)
    end
    for c in curves
        lines!(ax, c.drive_E, c.drive_I; color = c.kind === :hopf ? DYN_COLOURS.hopf : DYN_COLOURS.fold,
               linewidth = 2, linestyle = c.kind === :hopf ? :solid : :dash)
    end
    spread = drive_noise_std(params)
    angles = range(0, 2π; length = 200)
    for n in 1:3
        lines!(ax, params.η_0E .+ n * spread.E .* cos.(angles),
               params.η_0I .+ n * spread.I .* sin.(angles);
               color = (DYN_COLOURS.noise, 0.6), linewidth = 1, linestyle = :dot)
    end
    scatter!(ax, [params.η_0E], [params.η_0I]; marker = :star5, markersize = 18,
             color = DYN_COLOURS.fitted, strokecolor = :white, strokewidth = 1.5)
    return ax
end

"""
    plot_drive_plane(path, params, grid, drives_E, drives_I, curves;
                     cloud = nothing, burst_map = nothing, title = "")

Heatmaps over the drive plane: the damping rate of the least-damped
oscillatory mode (−Re λ in 1/s, 0 at a Hopf), its frequency (Im λ / 2π in
Hz, 13 and 30 Hz outlined), the regime
(how many stable states/oscillations), and optionally the probability of
being in a burst given the current effective drive.
"""
function plot_drive_plane(path, params, grid, drives_E, drives_I, curves;
                          cloud = nothing, burst_map = nothing, title = "")
    n_panels = burst_map === nothing ? 3 : 4
    fig = Figure(size = (520 * min(n_panels, 2), 440 * cld(n_panels, 2)), fontsize = 13)
    position(k) = (cld(k, 2), mod1(k, 2))
    axis(k, label) = Axis(fig[position(k)...][1, 1]; title = label, xlabel = "η_0E (drive to E)",
                          ylabel = "η_0I (drive to I)", aspect = 1,
                          limits = (extrema(drives_E), extrema(drives_I)))

    damping = mode_damping.(grid)
    finite = filter(isfinite, damping)
    limit = isempty(finite) ? 1.0 : max(quantile(abs.(finite), 0.95), 1e-9)
    ax = axis(1, "Damping of the oscillatory mode (1/s); 0 = Hopf")
    hm = heatmap!(ax, drives_E, drives_I, damping; colormap = Reverse(:balance),
                  colorrange = (-limit, limit), nan_color = :grey85)
    length(finite) > 1 && contour!(ax, drives_E, drives_I, damping; levels = [0.0], color = :black, linewidth = 1)
    draw_overlays!(ax, params, curves; cloud)
    Colorbar(fig[position(1)...][1, 2], hm; label = "> 0 rings and dies away; < 0 grows into an oscillation")

    frequency = mode_frequency.(grid)
    ax = axis(2, "Frequency of the oscillatory mode (Hz); 13 and 30 Hz outlined")
    hm = heatmap!(ax, drives_E, drives_I, frequency; colormap = :Blues, nan_color = :grey85)
    any(isfinite, frequency) && contour!(ax, drives_E, drives_I, frequency; levels = [13.0, 30.0],
                                          color = DYN_COLOURS.burst, linewidth = 2)
    draw_overlays!(ax, params, curves)
    Colorbar(fig[position(2)...][1, 2], hm)

    codes = [findfirst(r -> r[1] === regime(point), REGIMES) for point in grid]
    ax = axis(3, "What the noise-free model settles into")
    colours = [getproperty(DYN_COLOURS, r[1]) for r in REGIMES]
    heatmap!(ax, drives_E, drives_I, codes; colormap = cgrad(colours; categorical = true),
             colorrange = (0.5, length(REGIMES) + 0.5))
    draw_overlays!(ax, params, curves)
    present = sort(unique(codes))
    Legend(fig[position(3)...][1, 2],
           [PolyElement(color = colours[k]) for k in present], [REGIMES[k][2] for k in present];
           framevisible = false, labelsize = 11)

    if burst_map !== nothing
        ax = axis(4, "P(burst | current effective drive)")
        hm = heatmap!(ax, burst_map.centres_E, burst_map.centres_I, burst_map.probability;
                      colormap = :Oranges, colorrange = (0, 1), nan_color = :transparent)
        draw_overlays!(ax, params, curves)
        Colorbar(fig[position(4)...][1, 2], hm)
    end
    Label(fig[0, :], title; fontsize = 15, font = :bold)
    save(path, fig; px_per_unit = 2)
    return path
end

"""
    plot_one_parameter(path, params, sweeps)

Bifurcation diagrams in each drive with the other held at its fitted value:
the output signal at each steady state (solid stable, dashed unstable),
limit cycle min/max from simulation (dots), Hopf and fold points, and the
fitted drive ± 2 noise standard deviations (shaded). `sweeps` is a
NamedTuple with fields E and I, each from `one_parameter_sweep`.
"""
function plot_one_parameter(path, params, sweeps)
    fig = Figure(size = (1040, 420), fontsize = 13)
    spread = drive_noise_std(params)
    for (column, drive) in enumerate((:E, :I))
        sweep = getproperty(sweeps, drive)
        fitted = drive === :E ? params.η_0E : params.η_0I
        ax = Axis(fig[1, column]; xlabel = drive === :E ? "η_0E (η_0I fixed)" : "η_0I (η_0E fixed)",
                  ylabel = "output (summed synaptic current)")
        width = 2 * getproperty(spread, drive)
        vspan!(ax, [fitted - width], [fitted + width]; color = (DYN_COLOURS.noise, 0.1))
        vlines!(ax, [fitted]; color = DYN_COLOURS.fitted, linewidth = 1.5)
        stable_x, stable_y, unstable_x, unstable_y = Float64[], Float64[], Float64[], Float64[]
        for (drive_value, steady) in zip(sweep.drives, sweep.steady_states), ss in steady
            y = skeleton_output(ss.state, params)
            push!(ss.stable ? stable_x : unstable_x, drive_value)
            push!(ss.stable ? stable_y : unstable_y, y)
        end
        scatter!(ax, stable_x, stable_y; color = :black, markersize = 3)
        scatter!(ax, unstable_x, unstable_y; color = (:black, 0.35), markersize = 2, marker = :xcross)
        for (drive_value, attractors) in zip(sweep.drives, sweep.attractors), a in attractors
            a.kind === :cycle || continue
            scatter!(ax, [drive_value, drive_value], collect(a.output_range);
                     color = DYN_COLOURS.burst, markersize = 4)
        end
        for (kind, colour, marker) in ((:hopf, DYN_COLOURS.hopf, :diamond), (:fold, DYN_COLOURS.fold, :rect))
            points = filter(b -> b.kind === kind, sweep.bifurcations)
            isempty(points) || scatter!(ax, [b.drive for b in points], [b.output for b in points];
                                        color = :white, strokecolor = colour, strokewidth = 2,
                                        marker, markersize = 12)
        end
    end
    Legend(fig[2, 1:2],
           [MarkerElement(color = :black, marker = :circle, markersize = 6),
            MarkerElement(color = (:black, 0.35), marker = :xcross, markersize = 6),
            MarkerElement(color = DYN_COLOURS.burst, marker = :circle, markersize = 6),
            MarkerElement(color = :white, strokecolor = DYN_COLOURS.hopf, strokewidth = 2, marker = :diamond, markersize = 10),
            MarkerElement(color = :white, strokecolor = DYN_COLOURS.fold, strokewidth = 2, marker = :rect, markersize = 10),
            PolyElement(color = (DYN_COLOURS.noise, 0.1))],
           ["stable steady state", "unstable steady state", "limit cycle min/max",
            "Hopf", "fold", "fitted drive ± 2 SD of noise"];
           orientation = :horizontal, framevisible = false, labelsize = 11)
    save(path, fig; px_per_unit = 2)
    return path
end

"""
    plot_phase_portrait(path, params, steady_states, attractors, trial, mask;
                        n_samples = 3000)

The noisy path over the deterministic picture, in two projections
((vE, rE) and (vE, vI)): noise-free trajectories from several starts
(grey), steady states (filled stable, open unstable), limit cycles (orange
line) and `n_samples` of the noisy trial coloured by burst (orange) or not
(blue).
"""
function plot_phase_portrait(path, params, steady_states, attractors, trial, mask; n_samples = 3000)
    fig = Figure(size = (1040, 460), fontsize = 13)
    projections = ((3, 1, "vE", "rE"), (3, 4, "vE", "vI"))
    shown = 1:min(n_samples, length(trial.times))
    starts = starting_states(steady_states, params)
    for (column, (ix, iy, xname, yname)) in enumerate(projections)
        ax = Axis(fig[1, column]; xlabel = xname, ylabel = yname)
        for start in starts[1:min(end, 8)]
            _, path_states = simulate_skeleton(start, params, 400.0; save_every = 0.5)
            ok = findall(k -> all(isfinite, view(path_states, :, k)), axes(path_states, 2))
            lines!(ax, path_states[ix, ok], path_states[iy, ok]; color = (:grey50, 0.5), linewidth = 1)
        end
        for a in attractors
            a.kind === :cycle || continue
            _, cycle = simulate_skeleton(a.final_state, params, 200.0; save_every = 0.2)
            lines!(ax, cycle[ix, :], cycle[iy, :]; color = DYN_COLOURS.burst, linewidth = 3)
        end
        x, y = trial.states[ix, shown], trial.states[iy, shown]
        burst = mask[shown]
        scatter!(ax, x[.!burst], y[.!burst]; color = (DYN_COLOURS.quiet, 0.35), markersize = 3)
        scatter!(ax, x[burst], y[burst]; color = (DYN_COLOURS.burst, 0.5), markersize = 3)
        for ss in steady_states
            scatter!(ax, [ss.state[ix]], [ss.state[iy]]; markersize = 14,
                     color = ss.stable ? :black : :white, strokecolor = :black, strokewidth = 2)
        end
    end
    Legend(fig[2, 1:2],
           [LineElement(color = (:grey50, 0.6)), LineElement(color = DYN_COLOURS.burst, linewidth = 3),
            MarkerElement(color = :black, marker = :circle, markersize = 10),
            MarkerElement(color = :white, strokecolor = :black, strokewidth = 2, marker = :circle, markersize = 10),
            MarkerElement(color = DYN_COLOURS.quiet, marker = :circle, markersize = 6),
            MarkerElement(color = DYN_COLOURS.burst, marker = :circle, markersize = 6)],
           ["noise-free trajectories", "limit cycle", "stable steady state", "unstable steady state",
            "noisy path, no burst", "noisy path, burst (HMM)"];
           orientation = :horizontal, framevisible = false, labelsize = 11)
    save(path, fig; px_per_unit = 2)
    return path
end

"""
    plot_bursts_in_state_space(path, params, trial, mask, steady_state; seconds = 6)

How bursts relate to the state: (top) a stretch of the output with HMM
bursts shaded and the effective drives under it; (bottom left) distance
from the steady state in and out of bursts; (bottom right) the beta-band
envelope against that distance.
"""
function plot_bursts_in_state_space(path, params, trial, mask, steady_state, envelope; seconds = 6)
    fig = Figure(size = (1040, 760), fontsize = 13)
    shown = 1:min(length(trial.times), round(Int, seconds * trial.sampling_rate))
    t = trial.times[shown] ./ 1000
    shade!(ax) = for (start, stop) in runs_of_true(mask[shown])
        vspan!(ax, [t[start]], [t[stop]]; color = (DYN_COLOURS.burst, 0.2))
    end
    ax = Axis(fig[1, 1:2]; ylabel = "output", xticklabelsvisible = false)
    shade!(ax)
    lines!(ax, t, trial.output[shown]; color = :black, linewidth = 1)
    ax2 = Axis(fig[2, 1:2]; xlabel = "time (s)", ylabel = "effective drive − fitted")
    shade!(ax2)
    lines!(ax2, t, trial.drive_E[shown] .- params.η_0E; color = DYN_COLOURS.quiet, label = "η_0E + xE")
    lines!(ax2, t, trial.drive_I[shown] .- params.η_0I; color = DYN_COLOURS.fold, label = "η_0I + xI")
    axislegend(ax2; position = :rt, framevisible = false)
    linkxaxes!(ax, ax2)

    distance = distance_from_steady_state(trial.states, steady_state)
    ax3 = Axis(fig[3, 1]; xlabel = "distance from steady state (scaled)", ylabel = "density")
    hist!(ax3, distance[.!mask]; bins = 60, normalization = :pdf, color = (DYN_COLOURS.quiet, 0.6), label = "no burst")
    hist!(ax3, distance[mask]; bins = 60, normalization = :pdf, color = (DYN_COLOURS.burst, 0.6), label = "burst")
    axislegend(ax3; position = :rt, framevisible = false)
    ax4 = Axis(fig[3, 2]; xlabel = "distance from steady state (scaled)", ylabel = "beta envelope")
    scatter!(ax4, distance[.!mask], envelope[.!mask]; color = (DYN_COLOURS.quiet, 0.4), markersize = 4)
    scatter!(ax4, distance[mask], envelope[mask]; color = (DYN_COLOURS.burst, 0.5), markersize = 4)
    rowsize!(fig.layout, 3, Relative(0.45))
    save(path, fig; px_per_unit = 2)
    return path
end

"""
    runs_of_true(mask) -> Vector{Tuple{Int,Int}}

(start, stop) indices of each run of `true` in `mask`.
"""
function runs_of_true(mask::AbstractVector{Bool})
    runs = Tuple{Int,Int}[]
    start = 0
    for k in eachindex(mask)
        if mask[k] && start == 0
            start = k
        elseif !mask[k] && start != 0
            push!(runs, (start, k - 1))
            start = 0
        end
    end
    start != 0 && push!(runs, (start, length(mask)))
    return runs
end

"""
    plot_burst_stats_scan(path, scan)

Burst statistics (duration, rate, power, fraction of time in bursts) as
the mean drives move along a line across the Hopf curve, for several noise
scales. The x axis is the offset in noise SDs (0 = fitted, increasing
towards and past the Hopf); the damping of the oscillatory mode at each
offset is printed under the axis. `scan` comes from `burst_stats_scan`.
"""
function plot_burst_stats_scan(path, scan)
    # where the damping changes sign along the line (σ does not move it)
    rows = filter(r -> r.noise_scale == scan.noise_scales[1], scan.rows)
    crossing = findfirst(k -> sign(rows[k].damping) != sign(rows[k+1].damping), 1:length(rows)-1)
    hopf_offset = crossing === nothing ? nothing :
        rows[crossing].offset + rows[crossing].damping / (rows[crossing].damping - rows[crossing+1].damping) *
        (rows[crossing+1].offset - rows[crossing].offset)
    fig = Figure(size = (1040, 720), fontsize = 13)
    panels = ((:duration, "burst duration (ms)"), (:num_bursts, "bursts per second"),
              (:power, "burst power"), (:fraction, "fraction of time in bursts"))
    colours = ["#257de0", "#f47230", "#00b894"]
    for (k, (name, label)) in enumerate(panels)
        ax = Axis(fig[cld(k, 2), mod1(k, 2)];
                  xlabel = "mean drive moved towards the Hopf (noise SDs; 0 = fitted)", ylabel = label)
        if hopf_offset !== nothing
            vlines!(ax, [hopf_offset]; color = DYN_COLOURS.hopf, linestyle = :dash)
            k == 2 && text!(ax, hopf_offset, 0; text = " Hopf", space = :data, align = (:left, :bottom),
                            offset = (2, 2), fontsize = 11)
        end
        for (c, noise_scale) in enumerate(scan.noise_scales)
            rows = filter(r -> r.noise_scale == noise_scale, scan.rows)
            x = [r.offset for r in rows]
            y = [getproperty(r, name) for r in rows]
            e = [getproperty(r, Symbol(name, :_sd)) for r in rows]
            errorbars!(ax, x, y, e; color = colours[c])
            scatterlines!(ax, x, y; color = colours[c], label = "σ × $(noise_scale)")
        end
        k == 1 && axislegend(ax; position = :lt, framevisible = false)
    end
    save(path, fig; px_per_unit = 2)
    return path
end
