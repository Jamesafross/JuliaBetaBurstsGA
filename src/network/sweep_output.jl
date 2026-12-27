# The output folder of scripts/network_sweep.jl: where each file goes, the
# results table, the scores against each MEG recording and the summary.
# scripts/redraw_sweep.jl uses the same functions on a finished sweep.

"""Subfolders of a sweep's output folder (made when something is written to them)."""
const SWEEP_FOLDERS = (maps = "maps", fc = "fc", bursts = "bursts", data = "data")

"""First columns of `sweep_results.csv`: which grid point a row is."""
const SWEEP_POINT_COLUMNS = ["point", "global_coupling", "conduction_velocity", "homotopic_boost", "blew_up"]

"""Left in a sweep folder by scripts/redraw_sweep.jl, so that `cloud/gcp.sh pull` does not bring the old files back."""
const TIDIED_MARKER = ".tidied"

"""Path of `file` in one of the `SWEEP_FOLDERS` of a sweep, making the folder if needed."""
sweep_path(sweep_dir::AbstractString, folder::Symbol, file::AbstractString) =
    joinpath(mkpath(joinpath(sweep_dir, SWEEP_FOLDERS[folder])), file)

"""
    sweep_point_files(sweep_dir) -> Vector{String}

Paths of the saved matrices of every grid point (`point_*.jld2`), in `data/`
or, for a sweep from before the subfolders, in the sweep folder itself.
"""
function sweep_point_files(sweep_dir::AbstractString)
    folders = filter(isdir, [joinpath(sweep_dir, SWEEP_FOLDERS.data), sweep_dir])
    return [joinpath(folder, name) for folder in folders for name in readdir(folder)
            if startswith(name, "point_") && endswith(name, ".jld2")]
end

"""
    load_meg_recordings(path, measures) -> (; names, fcs)

The MEG recordings saved by scripts/meg_functional_connectivity.jl: their file
names, and for each a Dict of its connectivity matrices, only those in `measures` (the
ones of the averaged MEG connectivity that can be compared with the model).
"""
function load_meg_recordings(path::AbstractString, measures)
    saved = JLD2.load(path)
    fcs = [Dict{Symbol,Matrix{Float64}}(measure => recording[string(measure)] for measure in measures
                                        if haskey(recording, string(measure)))
           for recording in saved["per_file_fc"]]
    return (; names = String.(saved["files"]), fcs)
end

"""
    compare_with_recordings(model_fc, recording_fcs) -> Dict{String,Float64}

How well the model's connectivity matches each MEG recording on its own:
`model_vs_meg_<measure>_rec<k>` for recording k, and their mean,
`model_vs_meg_<measure>_recordings_mean`.

These are the values to hold against how well two recordings match each
other. The match with the averaged MEG (`compare_with_meg`) is higher,
because averaging removes noise that a single recording still has.
"""
function compare_with_recordings(model_fc::NamedTuple, recording_fcs::AbstractVector{<:AbstractDict})
    comparison = Dict{String,Float64}()
    for name in keys(model_fc)
        all(recording -> haskey(recording, name), recording_fcs) && !isempty(recording_fcs) || continue
        matches = [connectivity_similarity(model_fc[name], recording[name]) for recording in recording_fcs]
        for (k, match) in enumerate(matches)
            comparison["model_vs_meg_$(name)_rec$k"] = match
        end
        comparison["model_vs_meg_$(name)_recordings_mean"] = mean(matches)
    end
    return comparison
end

"""
    write_sweep_results(path, rows)

Save the `rows` of a sweep (one Dict of column name => value per grid point) as
a CSV: the `SWEEP_POINT_COLUMNS` first, then the measures in alphabetical order. A
measure that a point does not have (it blew up) is NaN.
"""
function write_sweep_results(path::AbstractString, rows::AbstractVector{<:AbstractDict})
    measures = sort(unique(name for row in rows for name in keys(row) if !(name in SWEEP_POINT_COLUMNS)))
    columns = [SWEEP_POINT_COLUMNS; measures]
    open(path, "w") do io
        println(io, join(columns, ","))
        foreach(row -> println(io, join((get(row, name, NaN) for name in columns), ",")), rows)
    end
    return path
end

"""The rows of a `sweep_results.csv`, as given to `write_sweep_results`."""
function read_sweep_results(path::AbstractString)
    values, header = readdlm(path, ',', Any; header = true)
    return [Dict{String,Any}(String(name) => value for (name, value) in zip(vec(header), row)) for row in eachrow(values)]
end

"""The rows of the grid points that did not blow up and have a finite value in column `name`."""
rows_with(rows, name::AbstractString) = filter(row -> isfinite(get(row, name, NaN)), rows)

"""The row with the highest value in column `name`, or `nothing` if no point has one."""
function best_row(rows, name::AbstractString)
    scored = rows_with(rows, name)
    return isempty(scored) ? nothing : scored[argmax([row[name] for row in scored])]
end

"""A grid point's settings, for summaries (the homotopic boost only if there are several)."""
describe_sweep_point(row; several_boosts::Bool = false) =
    "G $(row["global_coupling"]), $(row["conduction_velocity"]) m/s" *
    (several_boosts ? ", homotopic boost $(row["homotopic_boost"])" : "")

"""
    describe_meg_match(rows, measure, recordings; label, several_boosts = false) -> Vector{String}

Lines for the summary of a sweep: the best grid point for the averaged MEG
connectivity, for each recording on its own and for the mean over recordings.
Next to each recording's best r stands how well the *other recordings* match
it (mean r), which is what another person's brain reaches. `recordings`
is the result of `load_meg_recordings`.
"""
function describe_meg_match(rows, measure::Symbol, recordings; label::AbstractString, several_boosts::Bool = false)
    column = "model_vs_meg_$measure"
    best = best_row(rows, column)
    best === nothing && return String[]
    shown(r) = string(round(r; digits = 3))
    at(row) = "at " * describe_sweep_point(row; several_boosts)
    lines = ["$label, model vs MEG (r):",
             "  average of the recordings: best $(shown(best[column])) $(at(best))"]
    for (part, part_label) in (("strength", "regions' overall strengths only"), ("pattern", "pattern without those strengths"))
        best_part = best_row(rows, "$(part)_vs_meg_$measure")
        best_part === nothing ||
            push!(lines, "    $part_label: best $(shown(best_part["$(part)_vs_meg_$measure"])) $(at(best_part)); " *
                         "$(shown(best["$(part)_vs_meg_$measure"])) at the point above")
    end
    best_ssim = best_row(rows, "ssim_vs_meg_$measure")
    best_ssim === nothing ||
        push!(lines, "    SSIM (also counts how strong the FC is): best $(shown(best_ssim["ssim_vs_meg_$measure"])) $(at(best_ssim)); " *
                     "$(shown(get(best, "ssim_vs_meg_$measure", NaN))) at the point above")
    fcs = [fc[measure] for fc in recordings.fcs if haskey(fc, measure)]
    if length(fcs) == length(recordings.names) > 1
        for (k, name) in enumerate(recordings.names)
            best = best_row(rows, "$(column)_rec$k")
            best === nothing && continue
            others = mean(connectivity_similarity(fcs[k], fcs[j]) for j in eachindex(fcs) if j != k)
            push!(lines, "  recording $k ($name): best $(shown(best["$(column)_rec$k"])) $(at(best)); " *
                         "the other recordings match it at $(shown(others))")
        end
        best = best_row(rows, "$(column)_recordings_mean")
        best === nothing ||
            push!(lines, "  mean over the recordings: best $(shown(best["$(column)_recordings_mean"])) $(at(best))")
    end
    push!(lines, "  " * describe_meg_ceiling(fcs; label))
    length(fcs) > 1 && push!(lines, "  " * describe_meg_ceiling(without_region_strengths.(fcs); label = "$label pattern"))
    return lines
end

"""The `describe_meg_match` lines of every connectivity measure in `measures`."""
sweep_meg_summary(rows, measures, recordings; several_boosts::Bool = false) =
    reduce(vcat, [describe_meg_match(rows, measure, recordings; label = FC_MEASURE_NAMES[string(measure)], several_boosts)
                  for measure in measures]; init = String[])

"""
    draw_sweep_maps(sweep_dir, rows; couplings, velocities, boosts, measure, recording_names = String[])

Maps over the grid of the results in `rows`, a few per figure, in `maps/`:

- `meg_match.png`: r of the model's connectivity `measure` with the averaged
  MEG, with each recording and the mean of those, on one colour scale, the best point starred;
- `meg_match_parts.png`: the match with the averaged MEG, split into the regions' overall
  strengths and the pattern without them, and the SSIM, each on its own colour scale, its best point starred;
- `fc.png`: its mean, r with the structure, and between trials;
- `burst_fitness.png`: the fitness against the MEG bursts and each of its terms;
- `bursts.png`: the burst measures and silent regions;
- `rates.png`: the excitatory rate, and what the plasticity learned.

A figure without results is not made. Other connectivity measures are only in
`sweep_results.csv`. Panels are named after their column there. With several
`boosts` each has its own figures, `<name>_h<boost>.png`.
"""
function draw_sweep_maps(sweep_dir::AbstractString, rows; couplings, velocities, boosts, measure::Symbol,
                         recording_names::AbstractVector{<:AbstractString} = String[])
    columns = unique(name for row in rows for name in keys(row))
    match = "model_vs_meg_$measure"
    titles = Dict(match => "average of the recordings", "$(match)_recordings_mean" => "mean over the recordings",
                  "strength_vs_meg_$measure" => "regions' overall strengths only",
                  "pattern_vs_meg_$measure" => "pattern without the strengths",
                  "ssim_vs_meg_$measure" => "SSIM (also counts how strong)",
                  ("$(match)_rec$k" => "recording $k\n$name" for (k, name) in enumerate(recording_names))...)
    learned = [chopsuffix(name, "_drift") for name in columns if endswith(name, "_drift")]
    label = FC_MEASURE_NAMES[string(measure)]
    figures = [
        ("meg_match", "r of the model's $label with the MEG's",
         [match; ["$(match)_rec$k" for k in eachindex(recording_names)]; "$(match)_recordings_mean"]),
        ("meg_match_parts", "r with the average MEG $label, its two parts, and the SSIM",
         ["strength_vs_meg_$measure" in columns ? match : "", "strength_vs_meg_$measure", "pattern_vs_meg_$measure",
          "ssim_vs_meg_$measure"]),
        ("fc", "Model $label", ["mean_$measure", "model_vs_structure_$measure", "$(measure)_between_trials"]),
        ("burst_fitness", "Fitness against the MEG burst statistics (lower is better)",
         ["burst_fitness"; sort(filter(startswith("fitness_"), columns))]),
        ("bursts", "Bursts", ["mean_burst_rate_per_s", "mean_burst_duration_ms", "mean_burst_amplitude",
                              "mean_burst_coincidence_ratio", "silent_regions", "rate_vs_input_weight"]),
        ("rates", "Excitatory rate", ["mean_rE_hz"; "rE_spread_hz";
                                      ["$prefix$name$suffix" for name in learned
                                       for (prefix, suffix) in (("min_", ""), ("mean_", ""), ("max_", ""), ("", "_drift"))]])]
    paths = String[]
    for boost in boosts
        several = length(boosts) > 1
        # (a sweep from before the homotopic boost has no such column)
        points = Dict((row["global_coupling"], row["conduction_velocity"]) => row for row in rows
                      if get(row, "homotopic_boost", boost) == boost)
        for (name, title, wanted) in figures
            panels = [get(titles, column, column) => [Float64(get(get(points, (g, v), Dict()), column, NaN))
                                                      for g in couplings, v in velocities]
                      for column in wanted if column in columns]
            filter!(panel -> any(isfinite, last(panel)), panels)
            isempty(panels) && continue
            push!(paths, plot_sweep_maps(sweep_path(sweep_dir, :maps, "$name$(several ? "_h$boost" : "").png"),
                                         couplings, velocities, panels; shared_scale = name == "meg_match",
                                         mark_highest = startswith(name, "meg_match"),
                                         title = title * (several ? ", homotopic boost $boost" : "")))
        end
    end
    return paths
end

"""Move `from` to `to`; where both are folders, move what is in them, replacing files of the same name."""
function move_into(from::AbstractString, to::AbstractString)
    if isdir(from) && isdir(to)
        foreach(name -> move_into(joinpath(from, name), joinpath(to, name)), readdir(from))
        rm(from)
    else
        mkpath(dirname(to))
        mv(from, to; force = true)
    end
    return to
end

"""
    move_to_sweep_folders(sweep_dir)

Move the files of a sweep from before the subfolders, all in the sweep folder
itself, to where scripts/network_sweep.jl puts them now. Its maps, one
picture per measure, are left for `remove_old_sweep_maps`.
"""
function move_to_sweep_folders(sweep_dir::AbstractString)
    has_bursts = isdir(joinpath(sweep_dir, GENERATIONS_FOLDER))
    for name in readdir(sweep_dir)
        folder = startswith(name, "point_") && endswith(name, ".jld2") ? :data :
                 startswith(name, "fc_matrices") && endswith(name, ".png") ? :fc :
                 name in (GENERATIONS_FOLDER, "violins_best.png") ? :bursts :
                 name == "config_latest.toml" && has_bursts ? :bursts : nothing
        folder === nothing || move_into(joinpath(sweep_dir, name), joinpath(sweep_dir, SWEEP_FOLDERS[folder], name))
    end
    return sweep_dir
end

"""
    remove_old_sweep_maps(sweep_dir, columns) -> Int

Delete the one-measure maps of a sweep from before the subfolders,
`<column>.png` and `<column>_h<boost>.png` in the sweep folder itself, for the
`columns` of its results (which hold the values they showed). Any other
picture stays. Returns how many were deleted.
"""
function remove_old_sweep_maps(sweep_dir::AbstractString, columns)
    old_maps = filter(readdir(sweep_dir)) do name
        endswith(name, ".png") && replace(chopsuffix(name, ".png"), r"_h[0-9.e-]+$" => "") in columns
    end
    foreach(name -> rm(joinpath(sweep_dir, name)), old_maps)
    return length(old_maps)
end
