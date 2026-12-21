# The figure the FC fit (fc_fit.jl) saves after every generation:
# Gen<g>/fc_fit.png, showing how the best candidates' beta AEC compares with
# the target (the fMRI FC, MEG AEC or structure).
#
#   top row:    the target | this generation's best AEC | mean AEC of the best
#               few candidates so far (all generations)
#   bottom row: fitness over the generations | every pair of regions, best
#               candidate vs target | each region's mean AEC vs mean target
#
# Regions are drawn left hemisphere then right and, for Schaefer
# parcellations (names like "Vis_1_L"), grouped by network, with lines
# between the groups. scripts/plot_connectome.py --fit draws more (network
# means, any generation, the best N side by side).

using CairoMakie

"""The 7 Schaefer resting-state networks, in their usual order."""
const SCHAEFER_NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]

"""Network of a region name (`"Vis_1_L"` → `"Vis"`), or `""`."""
region_network(label::AbstractString) = (first_part = first(split(label, '_')); first_part in SCHAEFER_NETWORKS ? String(first_part) : "")

"""Hemisphere of a region name (`"…_L"` → `"L"`), or `""`."""
region_hemisphere(label::AbstractString) = endswith(label, "_L") ? "L" : endswith(label, "_R") ? "R" : ""

"""
    display_order(labels) -> (order, boundaries)

Region order for the figures (left before right, then by Schaefer network,
otherwise as saved) and the positions where the hemisphere or network changes.
"""
function display_order(labels::AbstractVector{<:AbstractString})
    group(i) = (region_hemisphere(labels[i]) == "R",
                something(findfirst(==(region_network(labels[i])), SCHAEFER_NETWORKS), 0))
    order = sort(collect(eachindex(labels)); by = i -> (group(i)..., i))
    boundaries = [k for k in 2:length(order) if group(order[k]) != group(order[k - 1])]
    return order, boundaries
end

"""
    best_fc_candidates(out_dir, n) -> Vector{NamedTuple}

The `n` best scored candidates of an FC fit so far (lowest fitness, over all
generations), each `(fitness, gen, index, aec)`; the same genes count once.
"""
function best_fc_candidates(out_dir::AbstractString, n::Integer)
    found = NamedTuple[]
    seen = Set{Vector{Float64}}()
    gen = 1
    while isdir(generation_dir(out_dir, gen))
        gen_dir = generation_dir(out_dir, gen)
        for folder in readdir(gen_dir)
            startswith(folder, "Phenotype") || continue
            index = parse(Int, folder[length("Phenotype") + 1:end])
            json_file = joinpath(gen_dir, folder, "network$(index).json")
            aec_file = joinpath(gen_dir, folder, "beta_aec.csv")
            (isfile(json_file) && isfile(aec_file)) || continue
            info = JSON3.read(read(json_file, String))
            genes = round.(Float64.(info.genes); digits = 6)
            (info.fitness < PENALTY_FITNESS && !(genes in seen)) || continue
            push!(seen, genes)
            push!(found, (fitness = Float64(info.fitness), gen, index, aec_file))
        end
        gen += 1
    end
    best = first(sort(found; by = c -> c.fitness), n)
    return [(fitness = c.fitness, gen = c.gen, index = c.index, aec = readdlm(c.aec_file, ',', Float64)) for c in best]
end

"""Heatmap of a matrix in display order, diagonal blank, group boundaries marked."""
function draw_fc_matrix!(cell, matrix, order, boundaries, title; colormap = :viridis, symmetric = false)
    shown = matrix[order, order]
    shown[diagind(shown)] .= NaN
    values = filter(isfinite, upper_triangle(shown))
    low, high = isempty(values) ? (0.0, 1.0) : (quantile(values, 0.02), quantile(values, 0.98))
    symmetric && ((low, high) = (-max(abs(low), abs(high)), max(abs(low), abs(high))))
    high > low || (high = low + 1e-9)
    axis = Axis(cell[1, 1]; title, aspect = DataAspect(), yreversed = true, titlesize = 12)
    hidedecorations!(axis)
    image = heatmap!(axis, shown; colorrange = (low, high), colormap, nan_color = :white)
    for b in boundaries
        hlines!(axis, [b - 0.5]; color = :white, linewidth = 0.6)
        vlines!(axis, [b - 0.5]; color = :white, linewidth = 0.6)
    end
    Colorbar(cell[1, 2], image; height = Relative(0.7))
    return axis
end

"""Scatter of `y` against `x` with their correlation in the title."""
function draw_fc_scatter!(cell, x, y; xlabel, ylabel, title_prefix = "", markersize = 3)
    usable = isfinite.(x) .& isfinite.(y)
    r = count(usable) > 2 ? cor(x[usable], y[usable]) : NaN
    axis = Axis(cell; xlabel, ylabel, title = "$(title_prefix)r = $(round(r; digits = 3))", titlesize = 12)
    scatter!(axis, x[usable], y[usable]; markersize, color = (:steelblue, markersize > 3 ? 0.8 : 0.4))
    return axis
end

"""
    plot_fc_fit_generation(path, out_dir, gen, best_aec, targets, settings, labels; n_top = 5)

Save the FC fit's figure for generation `gen` (see the top of this file).
`best_aec` is this generation's best candidate's AEC.
"""
function plot_fc_fit_generation(path::AbstractString, out_dir::AbstractString, gen::Integer, best_aec::AbstractMatrix,
                                targets, settings, labels::AbstractVector{<:AbstractString}; n_top::Integer = 5)
    target_name = Dict("fmri" => "fMRI FC", "meg" => "MEG beta AEC", "structure" => "structure")[settings.target]
    target = targets.target
    order, boundaries = display_order(labels)
    top = best_fc_candidates(out_dir, n_top)

    figure = Figure(size = (1500, 950), fontsize = 12)
    draw_fc_matrix!(figure[1, 1], target, order, boundaries, "target: $target_name";
                    colormap = settings.target == "fmri" ? Reverse(:RdBu) : :viridis, symmetric = settings.target == "fmri")
    draw_fc_matrix!(figure[1, 2], best_aec, order, boundaries, "best of generation $gen: model beta AEC")
    if !isempty(top)
        mean_top = sum(c.aec for c in top) ./ length(top)
        r_top = cor(upper_triangle(mean_top), upper_triangle(target))
        draw_fc_matrix!(figure[1, 3], mean_top, order, boundaries,
                        "mean of the best $(length(top)) so far (r = $(round(r_top; digits = 3)))")
    end

    progress_file = joinpath(out_dir, "progress.csv")
    if isfile(progress_file)
        table, header = readdlm(progress_file, ','; header = true)
        column(name) = (k = findfirst(==(name), vec(header)); k === nothing ? Float64[] :
                        [x isa Number ? Float64(x) : NaN for x in table[:, k]])
        gens, best = column("generation"), column("best_this_gen")
        axis = Axis(figure[2, 1]; xlabel = "generation", ylabel = "fitness = 1 - similarity",
                    title = "fit progress", titlesize = 12)
        lines!(axis, gens, best; label = "best of generation")
        scatter!(axis, gens, best; markersize = 6)
        lines!(axis, gens, accumulate(min, replace(best, NaN => Inf)); linestyle = :dash, label = "best so far")
        median_values = column("median_this_gen")
        isempty(median_values) || lines!(axis, gens, median_values; linestyle = :dot, label = "median")
        axislegend(axis; position = :rt, labelsize = 10)
    end
    draw_fc_scatter!(figure[2, 2], upper_triangle(target), upper_triangle(best_aec);
                     xlabel = target_name, ylabel = "model AEC", title_prefix = "every pair, best of gen $gen: ")
    n = size(target, 1)
    region_mean(m) = (vec(sum(m; dims = 2)) .- diag(m)) ./ (n - 1)
    draw_fc_scatter!(figure[2, 3], region_mean(target), region_mean(best_aec);
                     xlabel = "region's mean $target_name", ylabel = "region's mean model AEC",
                     title_prefix = "regions: ", markersize = 7)
    Label(figure[0, :], "FC fit $(basename(normpath(out_dir))), generation $gen"; fontsize = 15)
    save(path, figure)
    return path
end
