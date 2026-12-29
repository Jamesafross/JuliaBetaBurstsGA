# Building one group connectome from many participants' matrices, as shared
# by MICA-MICs (micapipe output; see scripts/network/download_mica_mics.jl):
#
#   - structural connectivity (SC): weighted streamline counts,
#   - edge lengths: mean tract length of each connection (mm),
#   - functional connectivity (FC): resting-state fMRI correlations.
#
# Each participant's matrix holds subcortical (and hippocampal, cerebellar)
# rows first, then the cortical parcels, with the medial wall as an empty
# parcel in each hemisphere. The
# network model is cortical only, so the subcortical rows and the empty
# parcels are dropped, then the participants are averaged:
#
#   - SC: mean weight over everyone, keeping the connections chosen by
#     distance-dependent consensus (default: the most consistent connections
#     in each tract-length bin, so long-range tracts survive) or by a plain
#     consensus threshold (at least half of the participants have it);
#   - edge lengths: mean over the participants who have the connection;
#   - FC: Fisher z mean (atanh, average, tanh back).

"""
    read_connectivity_matrix(path) -> Matrix{Float64}

Read one participant's matrix from a text file (spaces, tabs or commas) and
make it symmetric. micapipe saves some matrices as an upper triangle only (the
lower triangle all zero): those are mirrored. A full matrix is averaged with
its transpose. Non-finite values become 0.
"""
function read_connectivity_matrix(path::AbstractString)
    text = read(path, String)
    delimiter = occursin(',', text) ? ',' : ' '
    matrix = Float64.(readdlm(IOBuffer(replace(text, '\t' => ' ')), delimiter))
    size(matrix, 1) == size(matrix, 2) || error("$path is not square: $(size(matrix))")
    matrix[.!isfinite.(matrix)] .= 0
    upper, lower = triu(matrix, 1), tril(matrix, -1)
    if all(iszero, lower) && any(!iszero, upper)
        return upper + upper' + Diagonal(diag(matrix))
    end
    return (matrix + matrix') / 2
end

"""
    cortical_block(matrix, n_non_cortical) -> (block, kept)

The cortical part of a participant matrix: rows and columns after the first
`n_non_cortical` (the subcortical structures and hippocampus), without the
parcels that have no connections at all (the medial walls). `kept` are the
indices of the rows kept, in the full matrix.
"""
function cortical_block(matrix::AbstractMatrix, n_non_cortical::Integer)
    cortex = (n_non_cortical + 1):size(matrix, 1)
    has_connections(i) = any(j -> j != i && matrix[i, j] != 0, cortex)
    kept = filter(has_connections, collect(cortex))
    return matrix[kept, kept], kept
end

"""
    common_cortical_rows(matrices, n_non_cortical) -> Vector{Int}

The cortical rows that have connections in at least half of the participants,
so one participant with a missing parcel doesn't remove it for everyone
while the medial walls (empty in all) are still dropped.
"""
function common_cortical_rows(matrices::AbstractVector{<:AbstractMatrix}, n_non_cortical::Integer)
    n = size(first(matrices), 1)
    all(m -> size(m, 1) == n, matrices) || error("the participants' matrices are not all the same size")
    counts = zeros(Int, n)
    for matrix in matrices
        _, kept = cortical_block(matrix, n_non_cortical)
        counts[kept] .+= 1
    end
    return findall(>=(length(matrices) / 2), counts)
end

"""
    cortical_rows(matrices; n_non_cortical = nothing, n_cortical = nothing) -> Vector{Int}

Which rows of the participants' matrices are the cortical regions.

- With `n_non_cortical`: the rows after the first `n_non_cortical`, without
  the empty parcels (see `common_cortical_rows`).
- Without it ("auto"): drop the empty parcels (the medial walls) from the
  whole matrix and keep the last `n_cortical` rows, since micapipe puts the
  subcortex, hippocampus (and, in later versions, cerebellum) before the
  cortex. This works whatever the number of those rows.
"""
function cortical_rows(matrices::AbstractVector{<:AbstractMatrix}; n_non_cortical = nothing, n_cortical = nothing)
    n_non_cortical === nothing || return common_cortical_rows(matrices, n_non_cortical)
    n_cortical === nothing && error("unknown number of cortical parcels: give --non-cortical-rows N")
    rows = common_cortical_rows(matrices, 0)
    length(rows) >= n_cortical || error("only $(length(rows)) non-empty regions, fewer than the $n_cortical cortical parcels")
    return rows[(end - n_cortical + 1):end]
end

"""
    structure_function_agreement(sc, fc) -> Float64

Correlation of log(1 + SC) with FC over the pairs of regions (upper
triangle): high (≈ 0.3-0.6 for group matrices) when the SC and FC rows are
the same regions, and much lower when one is shifted against the other.
"""
function structure_function_agreement(sc::AbstractMatrix, fc::AbstractMatrix)
    pairs = triu(trues(size(sc)), 1)
    x, y = log1p.(max.(sc[pairs], 0)), fc[pairs]
    usable = isfinite.(x) .& isfinite.(y)
    return count(usable) > 2 ? cor(x[usable], y[usable]) : NaN
end

"""
    refine_rows(moving, fixed, fixed_rows, n_cortical) -> (rows, score)

Search every way of taking `n_cortical` rows out of the last `n_cortical`,
`n_cortical + 1` or `n_cortical + 2` rows of the group matrix `moving` (all
ways of leaving out 0, 1 or 2 rows, e.g. a medial wall anywhere in either
hemisphere), keeping the order, and return the rows whose matrix agrees best
with `fixed[fixed_rows, fixed_rows]` (`structure_function_agreement`, with
`moving` as the SC). This finds the medial-wall rows wherever they are
(before or after each hemisphere, merged, or none), even when they carry
streamlines and so can't be spotted as empty rows.
"""
function refine_rows(moving::AbstractMatrix, fixed::AbstractMatrix, fixed_rows::AbstractVector{<:Integer},
                     n_cortical::Integer; moving_is_sc::Bool = true)
    target = fixed[fixed_rows, fixed_rows]
    score(rows) = moving_is_sc ? structure_function_agreement(moving[rows, rows], target) :
                                 structure_function_agreement(target, moving[rows, rows])
    n_rows = size(moving, 1)
    best_rows, best_score = collect((n_rows - n_cortical + 1):n_rows), -Inf
    for n_left_out in 0:2
        block = (n_rows - n_cortical - n_left_out + 1):n_rows
        first(block) >= 1 || continue
        skips = n_left_out == 0 ? [Int[]] :
                n_left_out == 1 ? [[k] for k in 1:length(block)] :
                [[k, l] for k in 1:length(block) for l in (k + 1):length(block)]
        for skip in skips
            rows = [r for (k, r) in enumerate(block) if !(k in skip)]
            value = score(rows)
            if isfinite(value) && value > best_score + 1e-9
                best_rows, best_score = rows, value
            end
        end
    end
    return best_rows, best_score
end

"""
    hemisphere_check(sc, fc) -> NamedTuple

SC-FC agreement within the left hemisphere (first half of the regions),
within the right, and between them, for group matrices already cut to the
cortex. A hemisphere whose rows are shifted or mislabelled shows a much
lower value than the other.
"""
function hemisphere_check(sc::AbstractMatrix, fc::AbstractMatrix)
    half = size(sc, 1) ÷ 2
    left, right = 1:half, (half + 1):size(sc, 1)
    between(a, b) = (x = log1p.(max.(vec(sc[a, b]), 0)); y = vec(fc[a, b]); cor(x, y))
    return (left = structure_function_agreement(sc[left, left], fc[left, left]),
            right = structure_function_agreement(sc[right, right], fc[right, right]),
            between = between(left, right))
end

"""
    group_structural_connectivity(sc_matrices, length_matrices; method = "consensus",
                                  consensus = 0.5, hemisphere, n_bins = 40) -> (weights, lengths_mm)

Group SC and tract lengths from the participants' (already cut) matrices.
The weight of a connection is its mean over all participants; its length is
the mean over the participants who have it. Which connections are kept:

- `method = "consensus"`: those at least `consensus` (a fraction) of the
  participants have;
- `method = "distance"`: distance-dependent consensus (see
  `distance_consensus_mask`; needs `hemisphere`), which keeps the
  participants' density and their share of long tracts.

Connections not kept get weight 0 and length 0.
"""
function group_structural_connectivity(sc_matrices::AbstractVector{<:AbstractMatrix},
                                       length_matrices::AbstractVector{<:AbstractMatrix}; consensus::Real = 0.5,
                                       method::AbstractString = "consensus", hemisphere = nothing, n_bins::Integer = 40)
    present = [sc .> 0 for sc in sc_matrices]
    n_with = sum(present)
    length_sum = sum(lengths .* p for (lengths, p) in zip(length_matrices, present))
    lengths_mm = ifelse.(n_with .> 0, length_sum ./ max.(n_with, 1), 0.0)

    weights = mean(sc_matrices)
    if method == "consensus"
        keep = mean(present) .>= consensus
    elseif method == "distance"
        hemisphere === nothing && throw(ArgumentError("method \"distance\" needs each region's hemisphere"))
        keep = distance_consensus_mask(present, lengths_mm, hemisphere; n_bins, tie_break = weights)
    else
        throw(ArgumentError("unknown group SC method \"$method\" (\"consensus\" or \"distance\")"))
    end
    weights[.!keep] .= 0
    weights[diagind(weights)] .= 0
    lengths_mm[weights .== 0] .= 0
    lengths_mm[diagind(lengths_mm)] .= 0
    return weights, lengths_mm
end

"""
    distance_consensus_mask(present, lengths_mm, hemisphere; n_bins = 40) -> BitMatrix

Which connections the group SC keeps, by distance-dependent consensus
(Betzel et al. 2019, "Distance-dependent consensus thresholds for generating
group-representative structural brain networks", Network Neuroscience 3:475).

A plain consensus threshold (keep what ≥ half the participants have) keeps
mostly short tracts, because long tracts are tracked less reliably and so
less consistently, which makes the group network shorter-range than any
participant's. Here the connections are split by tract length (`n_bins`
equal-count bins), separately within and between hemispheres, and in each
bin the group keeps as many connections as a participant has there on
average, choosing the most consistent ones (ties broken by mean weight).
The group network then has the participants' typical density and their
distribution of tract lengths.

`present`: one BitMatrix per participant (connection there or not);
`lengths_mm`: group tract lengths; `hemisphere`: "L"/"R" per region.
"""
function distance_consensus_mask(present::AbstractVector{<:AbstractMatrix{Bool}}, lengths_mm::AbstractMatrix,
                                 hemisphere::AbstractVector; n_bins::Integer = 40,
                                 tie_break::AbstractMatrix = zeros(size(lengths_mm)))
    n = size(lengths_mm, 1)
    consistency = mean(present)
    keep = falses(n, n)
    pairs = [(i, j) for i in 1:n for j in (i + 1):n if consistency[i, j] > 0]
    for same_side in (true, false)
        group = filter(p -> (hemisphere[p[1]] == hemisphere[p[2]]) == same_side, pairs)
        isempty(group) && continue
        sorted = sort(group; by = p -> lengths_mm[p...])
        bins = Iterators.partition(sorted, cld(length(sorted), n_bins))
        for bin in bins
            # how many of these connections a participant has, on average
            n_keep = round(Int, mean(sum(m[p...] for p in bin) for m in present))
            ranked = sort(collect(bin); by = p -> (-consistency[p...], -tie_break[p...]))
            for (i, j) in ranked[1:min(n_keep, length(ranked))]
                keep[i, j] = keep[j, i] = true
            end
        end
    end
    return keep
end

"""
    group_functional_connectivity(fc_matrices) -> Matrix

Group FC: the Fisher z mean of the participants' correlations (atanh of each,
averaged, tanh back), with ones on the diagonal.
"""
function group_functional_connectivity(fc_matrices::AbstractVector{<:AbstractMatrix})
    z(fc) = atanh.(clamp.(fc, -0.999999, 0.999999))
    group = tanh.(mean(z.(fc_matrices)))
    group[diagind(group)] .= 1
    return group
end

"""
    parcellation_size(parcellation) -> Union{Int,Nothing}

Number of cortical parcels a parcellation name implies (`"schaefer100"` →
100, `"glasser360"` → 360, `"aparc"` → 68), or `nothing` if unknown. Used to
check that the subcortical rows and medial walls were removed correctly.
"""
function parcellation_size(parcellation::AbstractString)
    parcellation == "aparc" && return 68
    m = match(r"^(schaefer|glasser|vosdewael)-?(\d+)$", parcellation)
    return m === nothing ? nothing : parse(Int, m[2])
end

"""
    schaefer_labels(order_file_lines) -> Vector{String}

Region names from a Schaefer et al. (2018) `*_order.txt` file (lines like
`1  7Networks_LH_Vis_1  120 18 131 0`), written as `Vis_1_L` so the
hemisphere is the suffix, as for the AAL names. The network is the first part.
"""
function schaefer_labels(order_file_lines::AbstractVector{<:AbstractString})
    labels = String[]
    for line in order_file_lines
        fields = split(strip(line))
        length(fields) >= 2 || continue
        parts = split(fields[2], '_')          # "7Networks", "LH", "Vis", "1"
        hemisphere = parts[2] == "LH" ? "L" : "R"
        push!(labels, join(parts[3:end], '_') * "_" * hemisphere)
    end
    return labels
end
