# Violin plots of the burst statistics of the best phenotypes against the MEG
# data, saved at the end of each generation.

using CairoMakie

const VIOLIN_STATS = (
    duration   = "Burst duration (ms)",
    power      = "Burst amplitude",
    num_bursts = "Burst rate (per s)",
    interval   = "Time between bursts (ms)",
)

"""The titles of the panels of the shape statistics (`SHAPE_STAT_SUFFIXES`)."""
const SHAPE_TITLES = (beta_spread = "Beta spread (Hz)", similarity_300 = "Envelope similarity, 0.3 s",
                      similarity_500 = "Envelope similarity, 0.5 s", similarity_1000 = "Envelope similarity, 1 s",
                      similarity_2000 = "Envelope similarity, 2 s")

"""The panels of the violin plots: the raw statistics, then any excess and shape statistics the fitness uses."""
function violin_panels()
    excess = filter(name -> haskey(EXCESS_STAT_SUFFIXES, name), fitness_options_stats())
    titles = map(name -> VIOLIN_STATS[Symbol(chopsuffix(string(name), "_excess"))] * ", above noise", excess)
    shape = filter(name -> haskey(SHAPE_STAT_SUFFIXES, name), fitness_options_stats())
    return merge(VIOLIN_STATS, NamedTuple{excess}(titles), NamedTuple{shape}(map(name -> SHAPE_TITLES[name], shape)))
end

"""Finite values of one burst statistic file, or an empty vector if it is missing."""
function stat_values(dir::AbstractString, prefix::AbstractString, name::Symbol)
    path = joinpath(dir, "$(prefix)_$(stat_suffix(name)).txt")
    isfile(path) || return Float64[]
    return filter(isfinite, vec(Float64.(readdlm(path))))
end

"""
    meg_stat_values(meg_data_dir, name, recording) -> Vector{Float64}

Finite MEG values of one burst statistic: every recording (`recording = 0`)
or only recording `recording`, as the fitness uses them ([fitness] recording).
Empty if the file is missing.
"""
function meg_stat_values(meg_data_dir::AbstractString, name::Symbol, recording::Integer)
    path = joinpath(meg_data_dir, "real_data_$(stat_suffix(name)).txt")
    isfile(path) || return Float64[]
    return read_meg_stat(path, recording)
end

"""
    plot_generation_violins(path, gen_dir, top, meg_data_dir; gen, fitness, recording, names, figure_title) -> path

One panel per burst statistic, each with a violin for the MEG data (regions)
and one per phenotype in `top` (its simulated trials), in rank order. The
MEG median is drawn as a dashed line across each panel. The MEG violin shows
the recording the run is fitted to (`recording`, default [fitness] recording;
0 = all recordings). `names` (one per phenotype) replaces the "#i" labels,
and `figure_title` the title above the panels.
"""
function plot_generation_violins(path::AbstractString, gen_dir::AbstractString,
                                 top::AbstractVector{<:Integer}, meg_data_dir::AbstractString;
                                 gen = "", fitness = nothing,
                                 recording::Integer = get(fitness_options, :recording, 0),
                                 names = ["#$i" for i in top], figure_title = nothing)
    meg_label = recording == 0 ? "MEG" : "MEG rec $recording"
    labels = vcat(meg_label, names)
    if fitness !== nothing
        labels[2:end] .= ["$name\n$(fmt(f))" for (name, f) in zip(names, fitness)]
    end
    # The MEG data first, then each phenotype's simulated trials.
    colors = vcat([:gray60], Makie.wong_colors()[mod1.(1:length(top), 7)])
    panels = violin_panels()
    fig = Figure(size = (300 + 140 * length(labels), 380 * cld(length(panels), 2)), fontsize = 14)
    for (n, (name, title)) in enumerate(pairs(panels))
        ax = Axis(fig[(n - 1) ÷ 2 + 1, (n - 1) % 2 + 1]; title,
                  xticks = (1:length(labels), labels), xgridvisible = false)
        groups = vcat([meg_stat_values(meg_data_dir, name, recording)],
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
    figure_title === nothing && (figure_title = "Generation $gen: best phenotypes (simulated trials) vs $meg_label (regions)")
    Label(fig[0, :], figure_title;
          fontsize = 18, font = :bold)
    save(path, fig)
    return path
end
