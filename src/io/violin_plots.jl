# Violin plots of the burst statistics of the best phenotypes against the MEG
# data, saved at the end of each generation.

using CairoMakie

const VIOLIN_STATS = (
    duration   = "Burst duration (ms)",
    power      = "Burst amplitude",
    num_bursts = "Burst rate (per s)",
    interval   = "Time between bursts (ms)",
)

"""Finite values of one burst statistic file, or an empty vector if it is missing."""
function stat_values(dir::AbstractString, prefix::AbstractString, name::Symbol)
    path = joinpath(dir, "$(prefix)_$(getproperty(BURST_STAT_SUFFIXES, name)).txt")
    isfile(path) || return Float64[]
    return filter(isfinite, vec(Float64.(readdlm(path))))
end

"""
    plot_generation_violins(path, gen_dir, top, meg_data_dir; gen, fitness) -> path

One panel per burst statistic, each with a violin for the MEG data (regions)
and one per phenotype in `top` (its simulated trials), in rank order. The
MEG median is drawn as a dashed line across each panel.
"""
function plot_generation_violins(path::AbstractString, gen_dir::AbstractString,
                                 top::AbstractVector{<:Integer}, meg_data_dir::AbstractString;
                                 gen = "", fitness = nothing)
    labels = vcat("MEG", ["#$i" for i in top])
    if fitness !== nothing
        labels[2:end] .= ["#$i\n$(fmt(f))" for (i, f) in zip(top, fitness)]
    end
    # The MEG data first, then each phenotype's simulated trials.
    colors = vcat([:gray60], Makie.wong_colors()[mod1.(1:length(top), 7)])
    fig = Figure(size = (300 + 140 * length(labels), 760), fontsize = 14)
    for (n, (name, title)) in enumerate(pairs(VIOLIN_STATS))
        ax = Axis(fig[(n - 1) ÷ 2 + 1, (n - 1) % 2 + 1]; title,
                  xticks = (1:length(labels), labels), xgridvisible = false)
        groups = vcat([stat_values(meg_data_dir, "real_data", name)],
                      [stat_values(joinpath(gen_dir, "Phenotype$i"), "pop_current", name) for i in top])
        for (position, values) in enumerate(groups)
            isempty(values) && continue
            color = colors[position]
            if length(values) >= 3 && std(values) > 0
                violin!(ax, fill(position, length(values)), values; color = (color, 0.6),
                        strokewidth = 1, datalimits = extrema, strokecolor = color,
                        show_median = true, mediancolor = :black)
            end
            jitter = 0.08 .* randn(length(values))
            scatter!(ax, position .+ jitter, values; color = (color, 0.5), markersize = 4)
        end
        if isempty(groups[1])
            text!(ax, 1, 0; text = "no MEG\ndata", align = (:center, :bottom), space = :data,
                  fontsize = 11, color = :gray40)
        else
            hlines!(ax, [median(groups[1])]; color = :gray40, linestyle = :dash)
        end
        xlims!(ax, 0.4, length(labels) + 0.6)
    end
    Label(fig[0, :], "Generation $gen: best phenotypes (simulated trials) vs MEG (regions)";
          fontsize = 18, font = :bold)
    save(path, fig)
    return path
end
