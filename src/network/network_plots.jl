# Figures for network runs: connectivity matrices side by side, and the
# coupling × velocity sweep maps.

using CairoMakie

"""
    plot_connectivity(path, matrices; title = "", colormap = :viridis)

Heatmaps of several regions × regions matrices in one row, e.g.
`["Structure" => weights, "Model AEC" => aec, "MEG AEC" => meg_aec]`. Each
has its own colour scale (from its 2nd to 98th percentile off the
diagonal). Saved to `path`.
"""
function plot_connectivity(path::AbstractString, matrices::AbstractVector{<:Pair}; title::AbstractString = "",
                           colormap = :viridis)
    figure = Figure(size = (380 * length(matrices), 420), fontsize = 13)
    for (column, (name, matrix)) in enumerate(matrices)
        off_diagonal = filter(isfinite, upper_triangle(matrix))
        limits = isempty(off_diagonal) ? (0.0, 1.0) : (quantile(off_diagonal, 0.02), quantile(off_diagonal, 0.98))
        limits[2] > limits[1] || (limits = (limits[1] - 1e-9, limits[1] + 1e-9))
        shown = copy(matrix)
        shown[diagind(shown)] .= NaN
        axis = Axis(figure[1, 2column - 1]; title = name, aspect = DataAspect(), yreversed = true,
                    xlabel = "region", ylabel = "region")
        image = heatmap!(axis, shown; colorrange = limits, colormap, nan_color = :white)
        Colorbar(figure[1, 2column], image; height = Relative(0.7))
    end
    isempty(title) || Label(figure[0, :], title; fontsize = 15)
    save(path, figure)
    return path
end

"""
    short_labels(values; digits = 2) -> Vector{String}

`values` as short text for axis ticks and titles: rounded to `digits`
decimals, without trailing zeros (`12.888889` → `12.89`, `5.0` → `5`). Values
closer together than that get the extra decimals that tell them apart.
"""
function short_labels(values; digits::Integer = 2)
    shorten(x, digits) = (r = round(x; digits); isinteger(r) ? string(round(Int, r)) : string(r))
    labels = [isfinite(x) ? shorten(x, digits) : string(x) for x in values]
    more_needed = length(unique(labels)) < length(unique(values)) && digits < 10
    return more_needed ? short_labels(values; digits = digits + 1) : labels
end

"""Ticks for a heatmap axis with one cell per value: every cell, or every 2nd, 3rd, ... to have at most `max_ticks`."""
function grid_ticks(values, max_ticks::Integer)
    shown = 1:max(1, cld(length(values), max_ticks)):length(values)
    return (shown, short_labels(values)[shown])
end

"""
    plot_sweep(path, couplings, velocities, values; label, xlabel, ylabel)

Heatmap of one sweep result (`values[i, j]` for `couplings[i]`,
`velocities[j]`), saved to `path`. For a grid of other settings, name them with
`xlabel` and `ylabel`. Tick labels are rounded, and thinned out on large grids.
"""
function plot_sweep(path::AbstractString, couplings, velocities, values::AbstractMatrix; label::AbstractString,
                    xlabel::AbstractString = "global coupling", ylabel::AbstractString = "conduction velocity (m/s)")
    figure = Figure(size = (560, 440), fontsize = 13)
    axis = Axis(figure[1, 1]; xlabel, ylabel,
                title = label, xticks = grid_ticks(couplings, 10), yticks = grid_ticks(velocities, 20))
    image = heatmap!(axis, 1:length(couplings), 1:length(velocities), values; colormap = :viridis, nan_color = :grey80)
    Colorbar(figure[1, 2], image)
    save(path, figure)
    return path
end

"""Colour limits from the finite values of `matrices`, a little apart if they are all the same."""
function colour_limits(matrices)
    finite_values = [x for matrix in matrices for x in matrix if isfinite(x)]
    isempty(finite_values) && return (0.0, 1.0)
    low, high = extrema(finite_values)
    return high > low ? (low, high) : (low - max(abs(low), 1) * 1e-3, high + max(abs(high), 1) * 1e-3)
end

"""
    plot_sweep_maps(path, couplings, velocities, panels; title = "", shared_scale = false,
                    mark_highest = false, columns = 3)

Heatmaps of several sweep results next to each other, `columns` per row, saved to
`path`. `panels` has a `title => values` pair for each, with `values[i, j]` for
`couplings[i]` and `velocities[j]`; points without a value (blown up) are grey. Each has its
own colours, or with `shared_scale` all have the same. `mark_highest` puts a
star on the highest value of each. Tick labels are rounded, and thinned out
on large grids.
"""
function plot_sweep_maps(path::AbstractString, couplings, velocities, panels::AbstractVector{<:Pair};
                         title::AbstractString = "", shared_scale::Bool = false, mark_highest::Bool = false,
                         columns::Integer = 3)
    n_columns, n_rows = min(columns, length(panels)), cld(length(panels), columns)
    figure = Figure(size = (400 * n_columns + 40, 340 * n_rows + 50), fontsize = 13)
    common_limits = colour_limits(last.(panels))
    for (k, (name, values)) in enumerate(panels)
        row, column = fldmod1(k, columns)
        cell = figure[row, column] = GridLayout()
        axis = Axis(cell[1, 1]; title = name, xlabel = "global coupling", ylabel = "conduction velocity (m/s)",
                    xticks = grid_ticks(couplings, 8), yticks = grid_ticks(velocities, 12))
        image = heatmap!(axis, 1:length(couplings), 1:length(velocities), values; colormap = :inferno,
                         colorrange = shared_scale ? common_limits : colour_limits([values]), nan_color = :grey80)
        Colorbar(cell[1, 2], image)
        if mark_highest && any(isfinite, values)
            best = argmax(map(x -> isfinite(x) ? x : -Inf, values))
            scatter!(axis, [best[1]], [best[2]]; marker = :star5, markersize = 18, color = :cyan,
                     strokecolor = :black, strokewidth = 1)
        end
    end
    isempty(title) || Label(figure[0, 1:n_columns], title; fontsize = 15)
    save(path, figure)
    return path
end

"""Top of a colour scale that starts at 0: the 98th percentile of |value| over the off-diagonal of `matrices`."""
function colour_scale_top(matrices)
    values = [abs(x) for matrix in matrices for x in upper_triangle(matrix) if isfinite(x)]
    return isempty(values) ? 1.0 : max(quantile(values, 0.98), 1e-9)
end

"""
    plot_sweep_matrices(path, couplings, velocities, matrices, structure; meg = nothing, shared_scale = true, label = "beta AEC", point_name)

The functional connectivity matrix of every sweep point: one column per
coupling, one row per conduction velocity. `matrices[(g, v)]` is the matrix at
coupling `g` and velocity `v`; points without one (blown up) stay empty. The
left column shows the `structure`, and the MEG matrix below it if given, each
with its own colour bar. Each model panel's title gives its correlation with
the structure (and the MEG).

Colours (inferno) run from 0 up, so negative values are black like 0; the
diagonal is grey.

With `shared_scale` every model matrix has the same colours, so the strength
can be compared between points; without it each has its own scale, which shows
the pattern of weak matrices (but makes noise look strong too).

For a grid of other settings, `point_name(column value, row value)` gives the
title of a panel (default: the rounded coupling and velocity).
"""
function plot_sweep_matrices(path::AbstractString, couplings, velocities, matrices::AbstractDict,
                             structure::AbstractMatrix; meg = nothing, shared_scale::Bool = true,
                             label::AbstractString = "beta AEC",
                             point_name = nothing)
    if point_name === nothing
        coupling_names = Dict(zip(couplings, short_labels(couplings)))
        velocity_names = Dict(zip(velocities, short_labels(velocities)))
        point_name = (g, v) -> "G $(coupling_names[g]), $(velocity_names[v]) m/s"
    end
    n_rows = max(length(velocities), meg === nothing ? 1 : 2)
    figure = Figure(size = (230 * (length(couplings) + 1) + 160, 250 * n_rows + 60), fontsize = 13)
    function matrix_panel!(row, column, matrix; title, top)
        axis = Axis(figure[row, column]; title, aspect = DataAspect(), yreversed = true)
        hidedecorations!(axis)
        shown = Float64.(matrix)
        shown[diagind(shown)] .= NaN
        return heatmap!(axis, shown; colormap = :inferno, colorrange = (0, top), nan_color = :grey60)
    end

    # columns: structure and MEG, their colour bars, the couplings, the model's colour bar
    image = matrix_panel!(1, 1, structure; title = "structure", top = colour_scale_top([structure]))
    Colorbar(figure[1, 2], image; label = "scaled weight", height = Relative(0.8))
    if meg !== nothing
        image = matrix_panel!(2, 1, meg; title = "MEG", top = colour_scale_top([meg]))
        Colorbar(figure[2, 2], image; label = "MEG $label (negative: black)", height = Relative(0.8))
    end

    common_top = colour_scale_top(values(matrices))
    for (row, v) in enumerate(velocities), (column, g) in enumerate(couplings)
        if !haskey(matrices, (g, v))
            Label(figure[row, column + 2], "$(point_name(g, v))\nblew up"; tellwidth = false, tellheight = false)
            continue
        end
        matrix = matrices[(g, v)]
        top = shared_scale ? common_top : colour_scale_top([matrix])
        similarity(target) = round(connectivity_similarity(matrix, target); digits = 2)
        comparison = "r structure $(similarity(structure))" * (meg === nothing ? "" : ", MEG $(similarity(meg))")
        scale = shared_scale ? "" : " (0 to $(round(top; sigdigits = 2)))"
        matrix_panel!(row, column + 2, matrix; title = "$(point_name(g, v))$scale\n$comparison", top)
    end
    shared_scale && Colorbar(figure[1:n_rows, length(couplings) + 3]; colormap = :inferno,
                             colorrange = (0, common_top), label = "model $label (negative: black)")
    save(path, figure)
    return path
end

"""
    plot_sweep_fc(sweep_dir, structure; meg = nothing, measure = :aec,
                  homotopic_boost = nothing, suffix = "") -> Vector{String}

Draw one connectivity `measure` of every point saved in a
scripts/network/network_sweep.jl folder (`data/point_G<g>_v<v>.jld2`), in
`fc/fc_matrices<suffix>.png` (all points on one colour scale) and
`fc/fc_matrices_own_scale<suffix>.png` (each on its own). `meg` is the MEG's matrix of
the same measure; it is left out if its regions are not the network's. For a
sweep over several homotopic boosts, `homotopic_boost` picks the points of one.
"""
function plot_sweep_fc(sweep_dir::AbstractString, structure::AbstractMatrix; meg = nothing, measure::Symbol = :aec,
                       homotopic_boost = nothing, suffix::AbstractString = "")
    matrices = Dict{Tuple{Float64,Float64},Matrix{Float64}}()
    for file in sweep_point_files(sweep_dir)
        point = JLD2.load(file)
        homotopic_boost === nothing || point["homotopic_boost"] == homotopic_boost || continue
        haskey(point["fc"], string(measure)) || error("$(basename(file)) has no $measure: it was saved before that measure " *
            "existed, use --analysis.fc_measure=aec")
        matrices[(point["global_coupling"], point["conduction_velocity"])] = point["fc"][string(measure)]
    end
    isempty(matrices) && return String[]
    settings = TOML.parsefile(joinpath(sweep_dir, "network.toml"))["sweep"]
    meg !== nothing && size(meg) != size(structure) && (meg = nothing)
    return [plot_sweep_matrices(sweep_path(sweep_dir, :fc, file), Float64.(settings["global_coupling"]),
                                Float64.(settings["conduction_velocity"]), matrices, structure; meg, shared_scale,
                                label = FC_MEASURE_NAMES[string(measure)])
            for (file, shared_scale) in (("fc_matrices$suffix.png", true), ("fc_matrices_own_scale$suffix.png", false))]
end

"""
    plot_synchrony(path, groups, versions)

Distributions behind the table of scripts/network/synchrony_check.jl. One row per entry of `versions`
("raw", "corrected"); columns: R(t) over time, the PLV over pairs, and the share of the
AEC in each of its first 10 modes. `groups` has a `name => results` pair per line, where
`results[k][version]` is a `synchrony_measures` result. Runs are pooled (first two) or averaged (modes).
"""
function plot_synchrony(path::AbstractString, groups, versions)
    figure = Figure(size = (1150, 330 * length(versions) + 40), fontsize = 13)
    model_colours = cgrad(:viridis, max(length(groups), 2); categorical = true, rev = true)
    for (row, version) in enumerate(versions)
        alignment_axis = Axis(figure[row, 1]; title = "$version: phase alignment R(t)", xlabel = "R", ylabel = "density",
                              limits = (0, 1, 0, nothing))
        plv_axis = Axis(figure[row, 2]; title = "$version: phase locking of pairs", xlabel = "PLV", ylabel = "density",
                        limits = (0, 1, 0, nothing))
        mode_axis = Axis(figure[row, 3]; title = "$version: modes of the AEC", xlabel = "mode", ylabel = "share",
                         limits = (nothing, nothing, 0, 1), xticks = 1:10)
        for (k, (name, results)) in enumerate(groups)
            line = (; label = name, color = name == "MEG" ? :black : model_colours[k], linewidth = 2)
            pooled(field, values) = reduce(vcat, [values(getfield(result[version], field)) for result in results])
            for (axis, sample) in ((alignment_axis, pooled(:order_parameter, identity)), (plv_axis, pooled(:plv, upper_triangle)))
                counts = fit(Histogram, sample, 0:0.02:1).weights
                lines!(axis, 0.01:0.02:0.99, counts ./ (sum(counts) * 0.02); line...)
            end
            modes = mean(sort(eigvals(Symmetric(result[version].aec + I)); rev = true) for result in results)
            shown = 1:min(10, length(modes))
            scatterlines!(mode_axis, shown, modes[shown] ./ length(modes); line...)
        end
        row == 1 && axislegend(mode_axis; position = :rt)
    end
    save(path, figure)
    return path
end
