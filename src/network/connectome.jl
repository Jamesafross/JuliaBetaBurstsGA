# The structural connectome used to couple the regions of the network:
# which regions there are, how strongly each pair is connected, and how long
# the fibre tract between them is (which sets the conduction delay).
#
# The 78-region AAL connectome is made by scripts/download_connectome.jl and
# saved in data/connectome/ (see data/connectome/README.md for its source).
# Connectomes in other parcellations (e.g. MICA-MICs, made by
# scripts/download_mica_mics.jl) are used in their saved order
# (region_order = "as_saved"), and may come with an fMRI FC (fc.csv).

"""
The 78 cortical AAL regions (the 90 AAL cerebral regions without the
hippocampus, amygdala, caudate, putamen, pallidum and thalamus), in the order
used by the Nottingham MEG group: all left-hemisphere regions, then the same
regions in the right hemisphere.
"""
const AAL78_REGIONS_NOTTINGHAM_ORDER = [
    "Rectus", "Olfactory", "Frontal_Sup_Orb", "Frontal_Med_Orb", "Frontal_Mid_Orb",
    "Frontal_Inf_Orb", "Frontal_Sup", "Frontal_Mid", "Frontal_Inf_Oper", "Frontal_Inf_Tri",
    "Frontal_Sup_Medial", "Supp_Motor_Area", "Paracentral_Lobule", "Precentral",
    "Rolandic_Oper", "Postcentral", "Parietal_Sup", "Parietal_Inf", "SupraMarginal",
    "Angular", "Precuneus", "Occipital_Sup", "Occipital_Mid", "Occipital_Inf", "Calcarine",
    "Cuneus", "Lingual", "Fusiform", "Heschl", "Temporal_Sup", "Temporal_Mid",
    "Temporal_Inf", "Temporal_Pole_Sup", "Temporal_Pole_Mid", "ParaHippocampal",
    "Cingulum_Ant", "Cingulum_Mid", "Cingulum_Post", "Insula",
]

"""
The 90 cerebral AAL regions (one name per hemisphere pair) in the standard
AAL order. The atlas lists each region as left then right, so region `k`
here is AAL label `2k - 1` (left) and `2k` (right).
"""
const AAL90_REGIONS_STANDARD_ORDER = [
    "Precentral", "Frontal_Sup", "Frontal_Sup_Orb", "Frontal_Mid", "Frontal_Mid_Orb",
    "Frontal_Inf_Oper", "Frontal_Inf_Tri", "Frontal_Inf_Orb", "Rolandic_Oper",
    "Supp_Motor_Area", "Olfactory", "Frontal_Sup_Medial", "Frontal_Med_Orb", "Rectus",
    "Insula", "Cingulum_Ant", "Cingulum_Mid", "Cingulum_Post", "Hippocampus",
    "ParaHippocampal", "Amygdala", "Calcarine", "Cuneus", "Lingual", "Occipital_Sup",
    "Occipital_Mid", "Occipital_Inf", "Fusiform", "Postcentral", "Parietal_Sup",
    "Parietal_Inf", "SupraMarginal", "Angular", "Precuneus", "Paracentral_Lobule",
    "Caudate", "Putamen", "Pallidum", "Thalamus", "Heschl", "Temporal_Sup",
    "Temporal_Pole_Sup", "Temporal_Mid", "Temporal_Pole_Mid", "Temporal_Inf",
]

"""Subcortical AAL regions that the 78-region cortical parcellation leaves out."""
const AAL_SUBCORTICAL_REGIONS = ["Hippocampus", "Amygdala", "Caudate", "Putamen", "Pallidum", "Thalamus"]

"""The 90 AAL labels in atlas order, e.g. `Precentral_L, Precentral_R, Frontal_Sup_L, ...`."""
aal90_labels() = [region * side for region in AAL90_REGIONS_STANDARD_ORDER for side in ("_L", "_R")]

"""
    aal78_labels(region_order) -> Vector{String}

The 78 cortical AAL labels in the given order:

- `"nottingham"`: left hemisphere first, then right, regions grouped by lobe
  (the order of the Nottingham MEG group's 78-region AAL beamformer output);
- `"aal"`: the standard AAL atlas order (left and right alternate) with the
  subcortical regions removed.
"""
function aal78_labels(region_order::AbstractString)
    if region_order == "nottingham"
        return [[region * "_L" for region in AAL78_REGIONS_NOTTINGHAM_ORDER];
                [region * "_R" for region in AAL78_REGIONS_NOTTINGHAM_ORDER]]
    elseif region_order == "aal"
        is_cortical(label) = !any(startswith(label, sub * "_") for sub in AAL_SUBCORTICAL_REGIONS)
        return filter(is_cortical, aal90_labels())
    else
        throw(ArgumentError("region_order must be \"nottingham\" or \"aal\", not \"$region_order\""))
    end
end

"""
A structural connectome.

- `labels`: region names, one per row/column of the matrices.
- `weights`: connection strengths (symmetric, zero diagonal). Row `i` holds
  the inputs to region `i`.
- `tract_lengths_mm`: fibre tract length between each pair of regions (mm).
"""
struct Connectome
    labels::Vector{String}
    weights::Matrix{Float64}
    tract_lengths_mm::Matrix{Float64}
end

"""Number of regions in the connectome."""
number_of_regions(connectome::Connectome) = length(connectome.labels)

"""
    reorder_connectome(connectome, labels) -> Connectome

The same connectome with its regions in the order of `labels` (which may
also be a subset of its regions).
"""
function reorder_connectome(connectome::Connectome, labels::AbstractVector{<:AbstractString})
    position = Dict(label => i for (i, label) in enumerate(connectome.labels))
    missing_labels = filter(label -> !haskey(position, label), labels)
    isempty(missing_labels) || throw(ArgumentError("regions not in the connectome: $(join(missing_labels, ", "))"))
    keep = [position[label] for label in labels]
    return Connectome(collect(labels), connectome.weights[keep, keep],
                      connectome.tract_lengths_mm[keep, keep])
end

"""
    save_connectome(dir, connectome)

Write `labels.txt`, `weights.csv` and `tract_lengths_mm.csv` to `dir`.
"""
function save_connectome(dir::AbstractString, connectome::Connectome)
    mkpath(dir)
    writedlm(joinpath(dir, "labels.txt"), connectome.labels)
    writedlm(joinpath(dir, "weights.csv"), connectome.weights, ',')
    writedlm(joinpath(dir, "tract_lengths_mm.csv"), connectome.tract_lengths_mm, ',')
    return dir
end

"""
    load_connectome(dir; region_order = nothing) -> Connectome

Read a connectome saved by `save_connectome`. With `region_order`
(`"nottingham"` or `"aal"`), its regions are put in that 78-region AAL order;
with `nothing` or `"as_saved"` they stay in the saved order (any parcellation).
"""
function load_connectome(dir::AbstractString; region_order = nothing)
    files = ("labels.txt", "weights.csv", "tract_lengths_mm.csv")
    for file in files
        isfile(joinpath(dir, file)) || error("$(joinpath(dir, file)) not found. " *
            "Run `julia scripts/download_connectome.jl` first.")
    end
    labels = String.(vec(readdlm(joinpath(dir, "labels.txt"), String)))
    weights = readdlm(joinpath(dir, "weights.csv"), ',', Float64)
    tract_lengths_mm = readdlm(joinpath(dir, "tract_lengths_mm.csv"), ',', Float64)
    connectome = Connectome(labels, weights, tract_lengths_mm)
    region_order in (nothing, "as_saved") && return connectome
    return reorder_connectome(connectome, aal78_labels(region_order))
end

"""
    load_connectome_fc(dir) -> Union{Matrix{Float64},Nothing}

The empirical (fMRI) functional connectivity saved with a connectome as
`fc.csv` (same regions and order as `labels.txt`), or `nothing` if there is
none (the AAL connectome has none).
"""
function load_connectome_fc(dir::AbstractString)
    path = joinpath(dir, "fc.csv")
    isfile(path) || return nothing
    return readdlm(path, ',', Float64)
end

"""
    scale_weights(weights; transform = "log", normalisation = "mean_input") -> Matrix

Prepare raw structural weights (such as streamline counts) for the model.

`transform`:
- `"log"`: `log(1 + w)`, which tames the very heavy tail of streamline counts;
- `"none"`: use the weights as they are.

`normalisation`, applied after the transform:
- `"mean_input"`: divide by the mean over regions of the total input (row
  sum), so that the average region receives a total weight of 1 and the
  global coupling strength is the average total long-range input gain;
- `"max"`: divide by the largest weight;
- `"none"`: no scaling.

The diagonal is always set to zero (no self-connections).
"""
function scale_weights(weights::AbstractMatrix; transform::AbstractString = "log",
                       normalisation::AbstractString = "mean_input")
    scaled = transform == "log"  ? log1p.(weights) :
             transform == "none" ? Float64.(weights) :
             throw(ArgumentError("unknown weight transform \"$transform\""))
    scaled[diagind(scaled)] .= 0
    if normalisation == "mean_input"
        scaled ./= mean(sum(scaled; dims = 2))
    elseif normalisation == "max"
        scaled ./= maximum(scaled)
    elseif normalisation != "none"
        throw(ArgumentError("unknown weight normalisation \"$normalisation\""))
    end
    return scaled
end

"""
    conduction_delays_ms(connectome, conduction_velocity) -> Matrix

Delay between each pair of regions (ms): tract length (mm) divided by the
conduction velocity (m/s, which is the same as mm/ms). An infinite velocity
gives no delays.
"""
conduction_delays_ms(connectome::Connectome, conduction_velocity::Real) =
    connectome.tract_lengths_mm ./ conduction_velocity
