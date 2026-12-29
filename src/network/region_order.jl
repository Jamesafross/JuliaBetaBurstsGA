# Which AAL78 region is in which row of the MEG data?
#
# The recordings hold no region names, but beamformer signals of neighbouring
# regions are alike (part of each region's signal leaks into the next), so
# their correlation falls with the distance between the regions. With the
# right names on the rows this shows clearly; with wrong names it vanishes.
# Recordings that were leakage-corrected before saving have little of this
# left, so the check also uses the envelope correlations and two well-known
# maps: alpha is strongest at the back of the head, beta over the sensorimotor
# cortex.
# Used by scripts/meg/check_meg_region_order.jl.

"""
Centre of each AAL region, (left, right), in MNI coordinates (x, y, z in mm).
Centres of mass of the AAL atlas volume, rounded to 1 mm.
"""
const AAL78_REGION_CENTRES_MM = Dict(
    "Rectus" => ((-5, 34, -21), (9, 34, -20)),
    "Olfactory" => ((-7, 10, -15), (11, 12, -14)),
    "Frontal_Sup_Orb" => ((-16, 49, -15), (20, 48, -15)),
    "Frontal_Med_Orb" => ((-6, 56, -9), (10, 52, -9)),
    "Frontal_Mid_Orb" => ((-27, 49, -12), (33, 51, -12)),
    "Frontal_Inf_Orb" => ((-36, 31, -13), (40, 31, -14)),
    "Frontal_Sup" => ((-18, 32, 40), (24, 27, 42)),
    "Frontal_Mid" => ((-31, 29, 34), (37, 29, 33)),
    "Frontal_Inf_Oper" => ((-46, 9, 20), (49, 10, 22)),
    "Frontal_Inf_Tri" => ((-44, 27, 12), (48, 26, 14)),
    "Frontal_Sup_Medial" => ((-5, 47, 30), (11, 48, 29)),
    "Supp_Motor_Area" => ((-6, 3, 58), (10, -1, 60)),
    "Paracentral_Lobule" => ((-7, -28, 65), (9, -35, 64)),
    "Precentral" => ((-37, -9, 49), (42, -11, 49)),
    "Rolandic_Oper" => ((-46, -9, 12), (53, -8, 13)),
    "Postcentral" => ((-43, -23, 45), (43, -26, 49)),
    "Parietal_Sup" => ((-23, -61, 57), (27, -60, 59)),
    "Parietal_Inf" => ((-40, -49, 45), (46, -48, 48)),
    "SupraMarginal" => ((-55, -35, 29), (56, -33, 33)),
    "Angular" => ((-43, -64, 34), (45, -61, 36)),
    "Precuneus" => ((-8, -59, 41), (12, -59, 38)),
    "Occipital_Sup" => ((-14, -87, 24), (23, -83, 26)),
    "Occipital_Mid" => ((-30, -85, 13), (36, -81, 17)),
    "Occipital_Inf" => ((-34, -84, -9), (38, -84, -10)),
    "Calcarine" => ((-7, -79, 4), (18, -76, 7)),
    "Cuneus" => ((-5, -81, 23), (13, -84, 24)),
    "Lingual" => ((-13, -71, -6), (16, -70, -5)),
    "Fusiform" => ((-29, -46, -20), (34, -44, -21)),
    "Heschl" => ((-38, -22, 8), (44, -21, 9)),
    "Temporal_Sup" => ((-51, -24, 6), (57, -24, 5)),
    "Temporal_Mid" => ((-54, -37, -3), (56, -41, -2)),
    "Temporal_Inf" => ((-47, -28, -26), (52, -32, -24)),
    "Temporal_Pole_Sup" => ((-39, 12, -20), (45, 11, -20)),
    "Temporal_Pole_Mid" => ((-35, 11, -36), (41, 11, -34)),
    "ParaHippocampal" => ((-19, -19, -23), (26, -17, -23)),
    "Cingulum_Ant" => ((-5, 34, 10), (9, 35, 11)),
    "Cingulum_Mid" => ((-6, -15, 39), (9, -7, 36)),
    "Cingulum_Post" => ((-4, -43, 22), (8, -43, 18)),
    "Insula" => ((-33, 4, 2), (39, 5, -1)),
)

"""
    region_distances_mm(labels) -> Matrix

Straight-line distances between the centres of AAL regions such as `Insula_L`.
"""
function region_distances_mm(labels)
    centre(label) = AAL78_REGION_CENTRES_MM[label[1:end-2]][endswith(label, "_L") ? 1 : 2]
    centres = [collect(Float64, centre(label)) for label in labels]
    return [norm(a - b) for a in centres, b in centres]
end

"""
    candidate_region_orders() -> Vector{Pair{String, Vector{String}}}

The orders an AAL78 recording could plausibly be saved in: the Nottingham and
the standard AAL region lists, each as left block then right block, as a left
block then a right block in reverse (mirrored), and with left and right
alternating. `"nottingham"` and `"aal"` are the ones `aal78_labels` knows.
"""
function candidate_region_orders()
    side(regions, suffix) = [region * suffix for region in regions]
    blocks(regions) = [side(regions, "_L"); side(regions, "_R")]
    mirrored(regions) = [side(regions, "_L"); side(reverse(regions), "_R")]
    alternating(regions) = [region * suffix for region in regions for suffix in ("_L", "_R")]

    nottingham = AAL78_REGIONS_NOTTINGHAM_ORDER
    aal = filter(region -> !(region in AAL_SUBCORTICAL_REGIONS), AAL90_REGIONS_STANDARD_ORDER)
    return ["nottingham" => blocks(nottingham),
            "aal" => alternating(aal),
            "nottingham, right side reversed" => mirrored(nottingham),
            "nottingham, L/R alternating" => alternating(nottingham),
            "aal, left then right" => blocks(aal),
            "aal, right side reversed" => mirrored(aal)]
end

"""
    signal_similarity(data) -> Matrix

|Correlation| of every pair of rows of `data` (regions × time). The absolute
value, because the sign of a beamformer signal is arbitrary.
"""
signal_similarity(data::AbstractMatrix) = abs.(cor(data; dims = 2))

"""
    closeness_score(similarity, labels) -> Float64

Minus the rank correlation between similarity and distance over all pairs of
regions, if the rows are named `labels`: clearly positive for the right names,
about 0 for wrong ones.
"""
function closeness_score(similarity::AbstractMatrix, labels)
    return -corspearman(upper_triangle(similarity), upper_triangle(region_distances_mm(labels)))
end

"""
    row_position_errors_mm(similarity, labels) -> Vector

For each row, the distance between the region its name says and the region its
similarities fit best (all other rows taken as named). Single rows are
noisy even in the right order, so judge an order by the median.
"""
function row_position_errors_mm(similarity::AbstractMatrix, labels)
    distances = region_distances_mm(labels)
    regions = axes(similarity, 1)
    return map(regions) do row
        fit(region) = (others = [k for k in regions if k != row && k != region];
                       -corspearman(similarity[row, others], distances[region, others]))
        distances[row, argmax(fit.(regions))]
    end
end

"""
    homotopic_contrast(connectivity, labels) -> (; homotopic, other)

Mean connectivity between the left and right copy of the same region, and
between all other left-right pairs. MEG envelope correlation is higher between
the two copies, so this tests the pairing of the hemispheres.
"""
function homotopic_contrast(connectivity::AbstractMatrix, labels)
    left = findall(endswith("_L"), labels)
    right = findall(endswith("_R"), labels)
    same_region(i, j) = labels[i][1:end-2] == labels[j][1:end-2]
    homotopic = [connectivity[i, j] for i in left, j in right if same_region(i, j)]
    other = [connectivity[i, j] for i in left, j in right if !same_region(i, j)]
    return (homotopic = mean(homotopic), other = mean(other))
end

"""
    band_share(data, fs, band) -> Vector

Share of each region's 2-45 Hz power that lies in `band` (Hz).
"""
function band_share(data::AbstractMatrix, fs::Real, band)
    window = round(Int, 2 * fs)
    return map(axes(data, 1)) do region
        signal = data[region, :]
        spectrum = welch_pgram(signal .- mean(signal), window, window ÷ 2; fs, window = hanning)
        power_in(low, high) = sum(spectrum.power[low .<= spectrum.freq .<= high])
        power_in(band...) / power_in(2, 45)
    end
end

region_centres_mm(labels) = [AAL78_REGION_CENTRES_MM[label[1:end-2]][endswith(label, "_L") ? 1 : 2] for label in labels]

"""Rank correlation of a per-region value with how far back in the head the region is."""
posterior_score(values, labels) = -corspearman(values, [centre[2] for centre in region_centres_mm(labels)])

"""Minus the rank correlation of a per-region value with the distance to the nearest pre- or postcentral gyrus."""
function sensorimotor_score(values, labels)
    distances = region_distances_mm(labels)
    sensorimotor = findall(in(("Precentral_L", "Precentral_R", "Postcentral_L", "Postcentral_R")), labels)
    return -corspearman(values, [minimum(distances[region, sensorimotor]) for region in eachindex(labels)])
end

"""
    z_against_shuffles(score, labels; n_shuffles = 500) -> Float64

`score(labels)` in standard deviations above its mean over random region
orders, so different kinds of score can be compared.
"""
function z_against_shuffles(score, labels; n_shuffles::Integer = 500)
    shuffled = [score(shuffle(Xoshiro(k), labels)) for k in 1:n_shuffles]
    return (score(labels) - mean(shuffled)) / std(shuffled)
end

"""
    strongest_row_offsets(connectivity; top = 5) -> Vector of (offset, mean connectivity)

Mean connectivity of rows `offset` apart, the highest first (offsets with
at least 20 pairs). Needs no region names: with a left block and then a right
block, the two copies of a region are 39 rows apart, so 39 stands out.
"""
function strongest_row_offsets(connectivity::AbstractMatrix; top::Integer = 5)
    n = size(connectivity, 1)
    offsets = [(offset, mean(diag(connectivity, offset))) for offset in 1:n-20]
    return first(sort(offsets; by = last, rev = true), top)
end
