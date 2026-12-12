# Figures for network runs: connectivity matrices side by side, and the
# coupling × velocity sweep maps.

using CairoMakie

"""
    plot_connectivity(path, matrices; title = "")

Heatmaps of several regions × regions matrices in one row, e.g.
`["Structure" => weights, "Model AEC" => aec, "MEG AEC" => meg_aec]`. Each
has its own colour scale (from its 2nd to 98th percentile off the
diagonal). Saved to `path`.
"""
function plot_connectivity(path::AbstractString, matrices::AbstractVector{<:Pair}; title::AbstractString = "")
    figure = Figure(size = (380 * length(matrices), 420), fontsize = 13)
    for (column, (name, matrix)) in enumerate(matrices)
        off_diagonal = filter(isfinite, upper_triangle(matrix))
        limits = isempty(off_diagonal) ? (0.0, 1.0) : (quantile(off_diagonal, 0.02), quantile(off_diagonal, 0.98))
        limits[2] > limits[1] || (limits = (limits[1] - 1e-9, limits[1] + 1e-9))
        shown = copy(matrix)
        shown[diagind(shown)] .= NaN
        axis = Axis(figure[1, 2column - 1]; title = name, aspect = DataAspect(), yreversed = true,
                    xlabel = "region", ylabel = "region")
        image = heatmap!(axis, shown; colorrange = limits, colormap = :viridis, nan_color = :white)
        Colorbar(figure[1, 2column], image; height = Relative(0.7))
    end
    isempty(title) || Label(figure[0, :], title; fontsize = 15)
    save(path, figure)
    return path
end

"""
    plot_sweep(path, couplings, velocities, values; label)

Heatmap of one sweep result (`values[i, j]` for `couplings[i]`,
`velocities[j]`), saved to `path`.
"""
function plot_sweep(path::AbstractString, couplings, velocities, values::AbstractMatrix; label::AbstractString)
    figure = Figure(size = (560, 440), fontsize = 13)
    axis = Axis(figure[1, 1]; xlabel = "global coupling", ylabel = "conduction velocity (m/s)",
                title = label, xticks = (1:length(couplings), string.(couplings)),
                yticks = (1:length(velocities), string.(velocities)))
    image = heatmap!(axis, 1:length(couplings), 1:length(velocities), values; colormap = :viridis, nan_color = :grey80)
    Colorbar(figure[1, 2], image)
    save(path, figure)
    return path
end
