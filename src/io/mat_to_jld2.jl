# Converting MATLAB .mat files to .jld2, which Julia loads much faster.
# Used by scripts/meg/convert_meg_to_jld2.jl.

"""
    matdir_to_jld2(dir; outdir = dir, pattern = r"\\.mat\$", overwrite = false,
                   compress = true, drop_matlab_metadata = true)
        -> Vector{Pair{String,String}}

Convert every file in `dir` whose (lower-case) name matches `pattern` to a
.jld2 file of the same name in `outdir`, with the same variables. Existing
.jld2 files are skipped unless `overwrite`. MATLAB's `__header__`-style
entries are dropped unless `drop_matlab_metadata = false`. Returns the
`mat_path => jld2_path` pairs that were written.
"""
function matdir_to_jld2(dir::AbstractString;
                        outdir::AbstractString = dir,
                        pattern::Union{Regex,AbstractString} = r"\.mat$",
                        overwrite::Bool = false,
                        compress::Bool = true,
                        drop_matlab_metadata::Bool = true)
    isdir(dir) || throw(ArgumentError("dir does not exist or is not a directory: $dir"))
    mkpath(outdir)
    pattern = pattern isa Regex ? pattern : Regex(pattern)
    mat_paths = filter(path -> occursin(pattern, lowercase(path)), readdir(dir; join = true))

    written = Pair{String,String}[]
    for mat_path in mat_paths
        name = splitext(basename(mat_path))[1]
        jld2_path = joinpath(outdir, name * ".jld2")
        isfile(jld2_path) && !overwrite && continue

        variables = MAT.matread(mat_path)
        if drop_matlab_metadata
            for key in ("__header__", "__version__", "__globals__")
                pop!(variables, key, nothing)
            end
        end
        jldopen(jld2_path, "w"; compress) do file
            for (key, value) in variables
                file[key] = value
            end
        end
        push!(written, mat_path => jld2_path)
    end
    return written
end
