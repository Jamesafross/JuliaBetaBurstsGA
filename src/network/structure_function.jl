# How similar a functional connectivity (FC) matrix is to another matrix:
# the structural connectome or the MEG FC. These are the objectives of the
# FC fit (fc_fit.jl, src/network/structure_fc_fit.jl).
#
# Three measures, each between -1 and 1 (1 = perfect match):
#
# - "pearson": correlation between the upper triangles (each connection
#   once), the usual measure of a model's FC against data or against
#   structure (see `connectivity_similarity`).
# - "spearman": the same with ranks, so it does not care how strongly the
#   connection weights are spread out (structural weights are very skewed).
# - "eigenmodes": how much of the FC lies along the structural eigenmodes.
#   Write the structural matrix as U Λ Uᵀ, with one eigenmode (a pattern
#   across regions) per column of U. If the FC is any smooth function of the
#   structure (a diffusion or linear model, FC = f(SC)), the eigenmodes are
#   its eigenmodes too, so Uᵀ FC U is diagonal. The measure is the fraction
#   of the FC's energy (sum of squares) on that diagonal, using the first
#   `n_modes` modes (all by default). It needs the structure, so it is only
#   used with the structural target.

using StatsBase: corspearman

"""
    structural_eigenmodes(weights; basis = "laplacian") -> Matrix

The eigenmodes of a structural connectome, one per column, in the usual
order of each basis:

- `"laplacian"`: the normalised graph Laplacian I - D^(-1/2) W D^(-1/2)
  (D = each region's total weight), smoothest modes first (lowest
  eigenvalue). These are the "connectome harmonics" (Atasoy et al. 2016,
  Nat Commun 7) and the modes of network diffusion models (Abdelnour et
  al. 2014, NeuroImage 90).
- `"adjacency"`: the weight matrix itself, strongest modes first (highest
  eigenvalue).

The weights are made symmetric first.
"""
function structural_eigenmodes(weights::AbstractMatrix; basis::AbstractString = "laplacian")
    symmetric_weights = (weights .+ weights') ./ 2
    if basis == "laplacian"
        strength = vec(sum(symmetric_weights; dims = 2))
        scale = [s > 0 ? 1 / sqrt(s) : 0.0 for s in strength]
        laplacian = I - Diagonal(scale) * symmetric_weights * Diagonal(scale)
        return eigen(Symmetric(laplacian)).vectors            # ascending eigenvalues
    elseif basis == "adjacency"
        return reverse(eigen(Symmetric(symmetric_weights)).vectors; dims = 2)   # descending
    end
    throw(ArgumentError("eigenmode basis must be \"laplacian\" or \"adjacency\""))
end

"""
    eigenmode_alignment(fc, modes; n_modes = 0) -> Float64

Fraction of the energy of `fc` (sum of its squared entries) that lies on
the diagonal of `modesᵀ fc modes`, using the first `n_modes` columns of
`modes` (0 = all). 1 means the FC is built from the structural eigenmodes
alone (FC = f(SC)); a random symmetric matrix gives about 2/regions. Entries
that are not finite count as 0.
"""
function eigenmode_alignment(fc::AbstractMatrix, modes::AbstractMatrix; n_modes::Integer = 0)
    clean = [isfinite(x) ? Float64(x) : 0.0 for x in fc]
    clean = (clean .+ clean') ./ 2
    total = sum(abs2, clean)
    total > 0 || return NaN
    used = n_modes > 0 ? modes[:, 1:min(n_modes, size(modes, 2))] : modes
    power_per_mode = [dot(mode, clean, mode) for mode in eachcol(used)]
    return sum(abs2, power_per_mode) / total
end

"""
    rank_similarity(a, b) -> Float64

Spearman (rank) correlation between the upper triangles of two matrices,
leaving out pairs that are not finite in either.
"""
function rank_similarity(a::AbstractMatrix, b::AbstractMatrix)
    x, y = upper_triangle(a), upper_triangle(b)
    usable = isfinite.(x) .& isfinite.(y)
    count(usable) < 3 && return NaN
    return corspearman(x[usable], y[usable])
end

"""
    matrix_similarity(fc, target; measure = "pearson", modes = nothing, n_modes = 0) -> Float64

Similarity of `fc` to `target` with one of `SIMILARITY_MEASURES` (see the
top of this file). `"eigenmodes"` needs `modes` (from
`structural_eigenmodes`) and ignores `target`.
"""
function matrix_similarity(fc::AbstractMatrix, target::AbstractMatrix; measure::AbstractString = "pearson",
                           modes = nothing, n_modes::Integer = 0)
    measure == "pearson" && return connectivity_similarity(fc, target)
    measure == "spearman" && return rank_similarity(fc, target)
    if measure == "eigenmodes"
        modes === nothing && throw(ArgumentError("the \"eigenmodes\" measure needs the structural eigenmodes"))
        return eigenmode_alignment(fc, modes; n_modes)
    end
    throw(ArgumentError("measure must be one of $(join(repr.(SIMILARITY_MEASURES), ", "))"))
end
