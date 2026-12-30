# Do people differ in a statistic, or does it only vary from one stretch of a recording to
# the next? Used by scripts/meg/subject_bursts.jl, which measures both halves of every recording.

"""
    subject_differences(first_half, second_half) -> NamedTuple

How much of the spread of a statistic over subjects repeats, from its value in the two halves of
each subject's recording (one value per subject):

- `spread`: SD over the subjects of the mean of the halves;
- `lasting`: SD of what the halves share, the square root of their covariance (0 if it is negative). Chance
  variation is independent in the two halves, so it widens `spread` but not `lasting`;
- `repeat_r`: rank correlation of the halves over the subjects, about 0 if the subjects only differ by chance;
- `n`: the subjects with a value in both halves.

What the halves share need not be a trait: it can also be the state someone was in for the whole recording.
"""
function subject_differences(first_half::AbstractVector{<:Real}, second_half::AbstractVector{<:Real})
    usable = isfinite.(first_half) .& isfinite.(second_half)
    a, b = first_half[usable], second_half[usable]
    length(a) < 3 && return (spread = NaN, lasting = NaN, repeat_r = NaN, n = length(a))
    return (spread = std((a .+ b) ./ 2), lasting = sqrt(max(cov(a, b), 0.0)), repeat_r = corspearman(a, b), n = length(a))
end

"""
    in_number_order(names) -> Vector{Int}

The order of `names` with the numbers in them read as numbers: subj2 before subj10.
"""
in_number_order(names) =
    sortperm([[isdigit(first(part.match)) ? (0, parse(Int, part.match), "") : (1, 0, String(part.match))
               for part in eachmatch(r"\d{1,18}|\D+", name)] for name in names])

"""
    subject_groups(values, n_groups) -> Vector of Vectors

The positions of the subjects in `n_groups` groups of about the same size, from the lowest `values` (one per subject) to
the highest. A subject without a finite value is in none.
"""
function subject_groups(values::AbstractVector{<:Real}, n_groups::Integer)
    usable = findall(isfinite, values)
    1 <= n_groups <= length(usable) || throw(ArgumentError("cannot make $n_groups groups of $(length(usable)) subjects"))
    ranked = usable[sortperm(values[usable])]
    limits = round.(Int, range(0, length(ranked); length = n_groups + 1))
    return [ranked[(limits[g] + 1):limits[g + 1]] for g in 1:n_groups]
end

"""
    subjects_dir(project_root, name = "") -> String

The folder in `meg_data/subjects` with the burst statistics of the dataset `name` (`bfit subject_bursts`). Without a
name, the only one there is.
"""
function subjects_dir(project_root::AbstractString, name::AbstractString = "")
    parent = joinpath(project_root, "meg_data", "subjects")
    found = isdir(parent) ? filter(folder -> isfile(joinpath(parent, folder, "real_data_files.txt")), readdir(parent)) : String[]
    isempty(found) && throw(ArgumentError("no subjects in $parent: run bfit subject_bursts DATA_DIR first"))
    isempty(name) && length(found) > 1 && throw(ArgumentError("which subjects? One of $(join(found, ", "))"))
    chosen = isempty(name) ? only(found) : basename(rstrip(name, '/'))
    chosen in found || throw(ArgumentError("no subjects called $chosen in $parent, only $(join(found, ", "))"))
    return joinpath(parent, chosen)
end
