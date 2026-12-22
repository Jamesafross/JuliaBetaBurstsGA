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

"""Limit of a colour scale centred on 0: the 98th percentile of |value| over the off-diagonal of `matrices`."""
function symmetric_limit(matrices)
    values = [abs(x) for matrix in matrices for x in upper_triangle(matrix) if isfinite(x)]
    return isempty(values) ? 1.0 : max(quantile(values, 0.98), 1e-9)
end

"""
    plot_sweep_matrices(path, couplings, velocities, matrices, structure; meg = nothing, shared_scale = true, label = "beta AEC")

The functional connectivity matrix of every sweep point: one column per
coupling, one row per conduction velocity. `matrices[(g, v)]` is the matrix at
coupling `g` and velocity `v`; points without one (blown up) stay empty. The
left column shows the `structure`, and the MEG matrix below it if given. Each
panel's title gives its correlation with the structure (and the MEG).

With `shared_scale` every model matrix has the same colours, so the strength
can be compared between points; without it each has its own scale, which shows
the pattern of weak matrices (but makes noise look strong too).
"""
function plot_sweep_matrices(path::AbstractString, couplings, velocities, matrices::AbstractDict,
                             structure::AbstractMatrix; meg = nothing, shared_scale::Bool = true,
                             label::AbstractString = "beta AEC")
    n_rows = max(length(velocities), meg === nothing ? 1 : 2)
    figure = Figure(size = (230 * (length(couplings) + 1) + 90, 250 * n_rows + 60), fontsize = 13)
    function matrix_panel!(row, column, matrix; title, colormap, colorrange)
        axis = Axis(figure[row, column]; title, aspect = DataAspect(), yreversed = true)
        hidedecorations!(axis)
        shown = Float64.(matrix)
        shown[diagind(shown)] .= NaN
        return heatmap!(axis, shown; colormap, colorrange, nan_color = :white)
    end

    matrix_panel!(1, 1, structure; title = "structure", colormap = :Blues,
                  colorrange = (0, symmetric_limit([structure])))
    if meg !== nothing
        limit = symmetric_limit([meg])
        matrix_panel!(2, 1, meg; title = "MEG (±$(round(limit; sigdigits = 2)))", colormap = Reverse(:RdBu),
                      colorrange = (-limit, limit))
    end

    common_limit = symmetric_limit(values(matrices))
    for (row, v) in enumerate(velocities), (column, g) in enumerate(couplings)
        if !haskey(matrices, (g, v))
            Label(figure[row, column + 1], "G $g, $v m/s\nblew up"; tellwidth = false, tellheight = false)
            continue
        end
        matrix = matrices[(g, v)]
        limit = shared_scale ? common_limit : symmetric_limit([matrix])
        similarity(target) = round(connectivity_similarity(matrix, target); digits = 2)
        comparison = "r structure $(similarity(structure))" * (meg === nothing ? "" : ", MEG $(similarity(meg))")
        scale = shared_scale ? "" : " (±$(round(limit; sigdigits = 2)))"
        matrix_panel!(row, column + 1, matrix; title = "G $g, $v m/s$scale\n$comparison",
                      colormap = Reverse(:RdBu), colorrange = (-limit, limit))
    end
    shared_scale && Colorbar(figure[1:n_rows, length(couplings) + 2]; colormap = Reverse(:RdBu),
                             colorrange = (-common_limit, common_limit), label)
    save(path, figure)
    return path
end

"""
    plot_sweep_fc(sweep_dir, structure; meg = nothing) -> Vector{String}

Draw the beta AEC of every point saved in a scripts/network_sweep.jl folder
(`point_G<g>_v<v>.jld2`), in `fc_matrices.png` (all points on one colour
scale) and `fc_matrices_own_scale.png` (each on its own). `meg` is the MEG
AEC; it is left out if its regions are not the network's.
"""
function plot_sweep_fc(sweep_dir::AbstractString, structure::AbstractMatrix; meg = nothing)
    matrices = Dict{Tuple{Float64,Float64},Matrix{Float64}}()
    for file in filter(name -> startswith(name, "point_") && endswith(name, ".jld2"), readdir(sweep_dir))
        point = JLD2.load(joinpath(sweep_dir, file))
        matrices[(point["global_coupling"], point["conduction_velocity"])] = point["fc"]["aec"]
    end
    isempty(matrices) && return String[]
    settings = TOML.parsefile(joinpath(sweep_dir, "network.toml"))["sweep"]
    meg !== nothing && size(meg) != size(structure) && (meg = nothing)
    return [plot_sweep_matrices(joinpath(sweep_dir, file), Float64.(settings["global_coupling"]),
                                Float64.(settings["conduction_velocity"]), matrices, structure; meg, shared_scale)
            for (file, shared_scale) in (("fc_matrices.png", true), ("fc_matrices_own_scale.png", false))]
end
