# The MEG reference: burst statistics of the real MEG recordings, computed
# with the same method as the model (see burst_detection.jl) and saved as
# real_data_*.txt for the fitness function. Each method has its own folder, so
# switching method never mixes them up.

"""
    meg_reference_dir(project_root, method) -> String

Folder of the MEG reference made with a burst method (`"hmm"` or
`"threshold"`): `meg_data/` for the HMM, `meg_data/threshold/` for the
threshold. Given a config instead of a method, the folder of its `[bursts]
method`, or `meg_data/<[fitness] reference>/` if that is set.
"""
meg_reference_dir(project_root::AbstractString, method::AbstractString) =
    method == "hmm" ? joinpath(project_root, "meg_data") : joinpath(project_root, "meg_data", method)
function meg_reference_dir(project_root::AbstractString, cfg::AbstractDict)
    reference = get(get(cfg, "fitness", Dict{String,Any}()), "reference", "")
    return isempty(reference) ? meg_reference_dir(project_root, cfg["bursts"]["method"]) : joinpath(project_root, "meg_data", reference)
end

"""File in the threshold method's MEG reference folder with the `[threshold]` settings it was made with."""
const REFERENCE_SETTINGS_FILE = "threshold_settings.toml"

"""
    save_reference_settings(dir, cfg)

With the threshold method, note its settings next to the MEG reference in
`dir`, for `check_reference_settings`.
"""
function save_reference_settings(dir::AbstractString, cfg::AbstractDict)
    cfg["bursts"]["method"] == "threshold" || return nothing
    settings = merge(cfg["threshold"], Dict("n_surrogates" => cfg["bursts"]["n_surrogates"]))
    open(io -> TOML.print(io, settings; sorted = true), joinpath(dir, REFERENCE_SETTINGS_FILE), "w")
    return nothing
end

"""
    check_reference_settings(dir, cfg)

With the threshold method, stop if the MEG reference in `dir` was made with
other `[threshold]` settings: the model and the MEG would not be measured in
the same way. `[bursts] n_surrogates` is checked too if the fitness uses an
excess statistic. Nothing is checked if there is no reference yet.
"""
function check_reference_settings(dir::AbstractString, cfg::AbstractDict)
    path = joinpath(dir, REFERENCE_SETTINGS_FILE)
    (cfg["bursts"]["method"] == "threshold" && isfile(path)) || return nothing
    made_with = TOML.parsefile(path)
    settings = copy(cfg["threshold"])
    uses_excess_stats(cfg) && (settings["n_surrogates"] = cfg["bursts"]["n_surrogates"])
    changed = [key for key in sort(collect(keys(settings))) if get(made_with, key, nothing) != settings[key]]
    isempty(changed) && return nothing
    details = join(("$key was $(get(made_with, key, "not set")), now $(settings[key])" for key in changed), "; ")
    throw(ArgumentError("the MEG reference in $dir was made with other burst settings ($details). " *
                        "Rerun scripts/meg/make_meg_reference.jl with the new settings, or change them back."))
end

"""
    load_meg_matrix(path; varname = nothing) -> Matrix{Float64}

Read a regions × time matrix from a .mat or .jld2 file. With no `varname`,
the largest numeric matrix in the file is used. The matrix is transposed if
needed so that time is the longer dimension (columns).
"""
function load_meg_matrix(path::AbstractString; varname = nothing)
    ext = lowercase(splitext(path)[2])
    vars = ext == ".mat"  ? MAT.matread(path) :
           ext == ".jld2" ? JLD2.load(path) :
           throw(ArgumentError("unsupported file type: $path"))
    if varname !== nothing && !haskey(vars, varname)
        log_info("$(basename(path)) has no variable '$varname'; using its largest numeric matrix")
        varname = nothing
    end
    if varname === nothing
        matrices = [(name, value) for (name, value) in vars if value isa AbstractMatrix{<:Real}]
        isempty(matrices) && throw(ArgumentError("no numeric matrix in $path"))
        varname = first(matrices[argmax([length(value) for (_, value) in matrices])])
    end
    data = Matrix{Float64}(vars[varname])
    return size(data, 1) > size(data, 2) ? permutedims(data) : data
end

"""
    meg_files(raw_dir) -> Vector{String}

The .jld2 and .mat files in `raw_dir`, sorted, preferring the .jld2 copy
when a file exists in both formats.
"""
function meg_files(raw_dir::AbstractString)
    data_files = filter(f -> lowercase(splitext(f)[2]) in (".mat", ".jld2"), readdir(raw_dir))
    names = sort(unique(first.(splitext.(data_files))))
    pick(name) = (name * ".jld2") in data_files ? name * ".jld2" : name * ".mat"
    return [joinpath(raw_dir, pick(name)) for name in names]
end

"""
    meg_reference_stats(files, fs, burst_options; varname = nothing, outdir = nothing)

Burst statistics for each MEG file (one row of 78 regions per file). With
`outdir`, writes `real_data_<suffix>.txt`, one row per file, in the format
`calculate_fitness` reads, and `real_data_files.txt` with the file names in
row order. With `burst_options.n_surrogates` above 0 the excess statistics
(`excess_over_noise`) are included, and with `burst_options.shape_stats` the `beta_shape_stats`.
"""
function meg_reference_stats(files::AbstractVector{<:AbstractString}, fs::Real, burst_options::NamedTuple;
                             varname = nothing, outdir = nothing)
    rows = Dict{Symbol,Vector{Vector{Float64}}}()
    names = keys(BURST_STAT_SUFFIXES)
    for file in files
        data = load_meg_matrix(file; varname)
        seconds = round(size(data, 2) / fs; digits = 1)
        message = "$(basename(file)): $(size(data, 1)) regions × $(size(data, 2)) samples = $seconds s"
        println(message)
        log_info(message)
        stats = burst_stats(data, fs, burst_options)
        names = saved_stat_names(stats)
        for name in names
            push!(get!(rows, name, Vector{Float64}[]), getproperty(stats, name))
        end
    end
    # One matrix per statistic: files × regions.
    reference = (; (name => reduce(vcat, permutedims.(rows[name]))
                    for name in names)...)
    if outdir !== nothing
        mkpath(outdir)
        for name in names
            writedlm(joinpath(outdir, "real_data_$(stat_suffix(name)).txt"), getproperty(reference, name), ' ')
        end
        # which recording each row came from (used to label plots by recording)
        writedlm(joinpath(outdir, "real_data_files.txt"), basename.(files))
    end
    return reference
end
