# The MEG reference: burst statistics of the real MEG recordings, computed
# with the same HMM pipeline as the model (see hmm_bursts.jl) and saved as
# meg_data/real_data_*.txt for the fitness function.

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
    meg_reference_stats(files, fs; varname = nothing, outdir = nothing, kwargs...)

Burst statistics for each MEG file (one row of 78 regions per file). With
`outdir`, writes `real_data_<suffix>.txt`, one row per file, in the format
`calculate_fitness` reads, and `real_data_files.txt` with the file names in
row order. Extra keyword arguments go to `hmm_burst_stats`.
"""
function meg_reference_stats(files::AbstractVector{<:AbstractString}, fs::Real;
                             varname = nothing, outdir = nothing, kwargs...)
    rows = Dict(name => Vector{Vector{Float64}}() for name in keys(BURST_STAT_SUFFIXES))
    for file in files
        data = load_meg_matrix(file; varname)
        seconds = round(size(data, 2) / fs; digits = 1)
        message = "$(basename(file)): $(size(data, 1)) regions × $(size(data, 2)) samples = $seconds s"
        println(message)
        log_info(message)
        stats = hmm_burst_stats(data, fs; kwargs...)
        for name in keys(BURST_STAT_SUFFIXES)
            push!(rows[name], getproperty(stats, name))
        end
    end
    # One matrix per statistic: files × regions.
    reference = (; (name => reduce(vcat, permutedims.(rows[name]))
                    for name in keys(BURST_STAT_SUFFIXES))...)
    if outdir !== nothing
        mkpath(outdir)
        for (name, suffix) in pairs(BURST_STAT_SUFFIXES)
            writedlm(joinpath(outdir, "real_data_$(suffix).txt"), getproperty(reference, name), ' ')
        end
        # which recording each row came from (used to label plots by recording)
        writedlm(joinpath(outdir, "real_data_files.txt"), basename.(files))
    end
    return reference
end
