# Building one group connectome from many participants' matrices, as shared
# by MICA-MICs (micapipe output; see scripts/download_mica_mics.jl):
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
    cortical_layouts(n_rows, n_cortical) -> Vector{Pair{String,Vector{Int}}}

The ways the last rows of a micapipe matrix can hold `n_cortical` parcels
(left hemisphere then right), as `description => rows`. micapipe puts the
subcortex (and hippocampus, cerebellum) first, then the cortex, with a
medial-wall parcel per hemisphere that may or may not be there, be empty, or
be merged into one:

- no medial walls: the last `n_cortical` rows;
- one medial wall (merged) before the cortex, or between the hemispheres;
- two medial walls: before each hemisphere, or after each hemisphere.

Used when the medial walls can't simply be spotted as empty rows (in some
micapipe versions they carry streamlines), to try each layout.
"""
function cortical_layouts(n_rows::Integer, n_cortical::Integer)
    half = n_cortical ÷ 2
    layouts = Pair{String,Vector{Int}}[]
    add(name, offsets, block) = n_rows >= block && push!(layouts, name => (n_rows - block) .+ offsets)
    add("no medial walls", collect(1:n_cortical), n_cortical)
    add("one medial wall, before the cortex", collect(2:(n_cortical + 1)), n_cortical + 1)
    add("one medial wall, between the hemispheres", [1:half; (half + 2):(n_cortical + 1)], n_cortical + 1)
    add("medial wall before each hemisphere", [2:(half + 1); (half + 3):(n_cortical + 2)], n_cortical + 2)
    add("medial wall after each hemisphere", [1:half; (half + 2):(n_cortical + 1)], n_cortical + 2)
    return layouts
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
    choose_cortical_rows(sc_matrices, fc_matrices, n_cortical) -> (sc_rows, fc_rows, table)

Pick the cortex rows of the SC and FC matrices: every layout of
`cortical_layouts` (and the empty-row rule of `cortical_rows`) for each,
scored by how well the group SC and FC agree on those rows
(`structure_function_agreement`); the best pair wins. `table` lists every
pair tried with its score, best first, so the choice can be checked.
"""
function choose_cortical_rows(sc_matrices::AbstractVector{<:AbstractMatrix},
                              fc_matrices::AbstractVector{<:AbstractMatrix}, n_cortical::Integer)
    candidates(matrices) = begin
        layouts = cortical_layouts(size(first(matrices), 1), n_cortical)
        empty_rule = try
            ["empty rows dropped, last $n_cortical" => cortical_rows(matrices; n_cortical)]
        catch
            Pair{String,Vector{Int}}[]
        end
        unique(p -> p.second, [empty_rule; layouts])
    end
    sc_mean, fc_mean = mean(sc_matrices), mean(fc_matrices)
    table = [(score = structure_function_agreement(sc_mean[s.second, s.second], fc_mean[f.second, f.second]),
              sc = s, fc = f) for s in candidates(sc_matrices) for f in candidates(fc_matrices)]
    sort!(table; by = t -> isfinite(t.score) ? -t.score : Inf)
    best = first(table)
    return best.sc.second, best.fc.second, table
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

"""The network of a Schaefer label (`"SomMot_4_L"` → `"SomMot"`), or `""`."""
schaefer_network(label::AbstractString) = occursin('_', label) ? String(first(split(label, '_'))) : ""
