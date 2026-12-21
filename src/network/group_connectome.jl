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
#   - SC: mean weight over everyone, keeping only connections that at least
#     `consensus` of the participants have (the usual "consensus" threshold,
#     which removes rare, probably false, tracts);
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
    group_structural_connectivity(sc_matrices, length_matrices; consensus = 0.5) -> (weights, lengths_mm)

Group SC and tract lengths from the participants' (already cut) matrices:
the weight of a connection is its mean over all participants, kept only if at
least `consensus` (a fraction) of them have it; its length is the mean over
the participants who have it. Missing connections get weight 0 and length 0.
"""
function group_structural_connectivity(sc_matrices::AbstractVector{<:AbstractMatrix},
                                       length_matrices::AbstractVector{<:AbstractMatrix}; consensus::Real = 0.5)
    present = [sc .> 0 for sc in sc_matrices]
    share_present = mean(present)
    weights = mean(sc_matrices)
    weights[share_present .< consensus] .= 0
    weights[diagind(weights)] .= 0

    n_with = sum(present)
    length_sum = sum(lengths .* p for (lengths, p) in zip(length_matrices, present))
    lengths_mm = ifelse.(n_with .> 0, length_sum ./ max.(n_with, 1), 0.0)
    lengths_mm[weights .== 0] .= 0
    lengths_mm[diagind(lengths_mm)] .= 0
    return weights, lengths_mm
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
