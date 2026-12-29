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
