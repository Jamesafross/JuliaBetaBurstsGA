# Download the MICA-MICs connectomes (50 healthy adults, 3T) from OSF and
# save one group connectome for the network model: structural weights, tract
# lengths and resting-state fMRI FC, cortical regions only.
#
#   julia scripts/download_mica_mics.jl [PARCELLATION] [options]
#
#   julia scripts/download_mica_mics.jl                  # schaefer100 (recommended)
#   julia scripts/download_mica_mics.jl aparc            # Desikan-Killiany, 68 regions
#   julia scripts/download_mica_mics.jl schaefer200
#   julia scripts/download_mica_mics.jl --list           # which parcellations there are
#   julia scripts/download_mica_mics.jl --local DIR      # use files you already have
#                                                        # (DIR holds the sub-HC* folders)
#
# Options:
#   --consensus 0.5         keep a structural connection if at least this share
#                           of the participants have it
#   --non-cortical-rows 14  rows before the cortex in each matrix (7 subcortical
#                           structures + hippocampus per hemisphere, as in the paper)
#
# Writes data/connectome_mica_mics_<PARCELLATION>/:
#   labels.txt, weights.csv, tract_lengths_mm.csv   the connectome, as
#                                                   scripts/download_connectome.jl writes it
#   fc.csv                  group resting-state fMRI FC (Pearson r, Fisher z mean)
#   subjects.txt            the participants used
#   README.md               source, licence and how it was made
# and keeps the downloaded participant files in data/mica_mics/ (a rerun
# downloads only what is missing).
#
# Then use it with --connectome.dir=data/connectome_mica_mics_<PARCELLATION>
# --connectome.region_order=as_saved (see docs/src/network.md).
#
# Source: Royer et al. (2022) "An open MRI dataset for multiscale
# neuroscience", Scientific Data 9:569, https://doi.org/10.1038/s41597-022-01682-y;
# OSF project https://osf.io/j532r/ (also on the CONP portal). Files are
# found through the OSF API (https://api.osf.io/v2/), no login needed.
# Matrices are micapipe output, named like
#   sub-HC001/ses-01/dwi/sub-HC001_ses-01_space-dwinative_atlas-schaefer100_desc-sc.txt
#   sub-HC001/ses-01/dwi/..._atlas-schaefer100_desc-edgeLength.txt
#   sub-HC001/ses-01/func/sub-HC001_ses-01_space-fsnative_atlas-schaefer100_desc-fc.txt

include(joinpath(@__DIR__, "..", "src", "setup", "activate_project.jl"))

using DelimitedFiles, JSON3, LinearAlgebra, Statistics
include(joinpath(@__DIR__, "..", "src", "network", "connectome.jl"))
include(joinpath(@__DIR__, "..", "src", "network", "group_connectome.jl"))

const OSF_PROJECT = "j532r"
const OSF_API = "https://api.osf.io/v2"
const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const DOWNLOAD_DIR = joinpath(PROJECT_ROOT, "data", "mica_mics")

# micapipe folders that never hold the matrices: not listed, to save requests
const FOLDERS_TO_SKIP = Set(["anat", "xfm", "QC", "logs", "parc", "maps", "surfaces", "volumetric", "fmap", "perf"])

# Schaefer region names (network and hemisphere), from the atlas authors, at
# the release with the corrected label names (the one nilearn uses)
schaefer_order_url(n) = "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/" *
    "v0.14.3-Update_Yeo2011_Schaefer2018_labelname/stable_projects/" *
    "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/Schaefer2018_$(n)Parcels_7Networks_order.txt"

matrix_file_pattern(parcellation) = Regex("_atlas-$(parcellation)_desc-(sc|edgeLength|fc)\\.txt\$")
const ANY_MATRIX_FILE = r"_atlas-([A-Za-z0-9.\-]+)_desc-(sc|edgeLength|fc)\.txt$"

# ---------------------------------------------------------------- arguments

function parse_arguments(args)
    options = Dict{String,Any}("parcellation" => "schaefer100", "consensus" => 0.5,
                               "non_cortical_rows" => 14, "local" => nothing, "list" => false)
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--list"
            options["list"] = true
        elseif arg in ("--local", "--consensus", "--non-cortical-rows")
            i < length(args) || error("$arg needs a value")
            value = args[i += 1]
            arg == "--local" && (options["local"] = abspath(value))
            arg == "--consensus" && (options["consensus"] = parse(Float64, value))
            arg == "--non-cortical-rows" && (options["non_cortical_rows"] = parse(Int, value))
        elseif startswith(arg, "--")
            error("unknown option $arg")
        else
            options["parcellation"] = arg
        end
        i += 1
    end
    return options
end

# ---------------------------------------------------------------- OSF

"""GET an OSF API url as JSON, retrying (with a pause) when OSF is busy."""
function osf_get(url::AbstractString)
    for attempt in 1:6
        try
            return JSON3.read(read(download(url), String))
        catch e
            attempt == 6 && rethrow()
            wait_s = 5 * 2^(attempt - 1)
            println("  OSF request failed ($(first(sprint(showerror, e), 80))); retrying in $wait_s s")
            sleep(wait_s)
        end
    end
end

"""Every item of a paged OSF API listing."""
function osf_list(url::AbstractString)
    items = Any[]
    while url !== nothing
        page = osf_get(url)
        append!(items, page.data)
        next = get(page.links, :next, nothing)
        url = next === nothing ? nothing : String(next)
    end
    return items
end

"""The OSF project and its components (derivatives first, raw data last)."""
function osf_nodes()
    children = osf_list("$OSF_API/nodes/$OSF_PROJECT/children/")
    nodes = [(String(c.id), String(c.attributes.title)) for c in children]
    derivative_first(node) = occursin(r"deriv"i, node[2]) ? 0 : occursin(r"raw"i, node[2]) ? 2 : 1
    return [sort(nodes; by = derivative_first); (OSF_PROJECT, "main project")]
end

"""
    find_matrix_files(wanted) -> Vector{(path, download_url)}

Walk the OSF storage of the project and its components and collect the
files whose name matches `wanted` (a Regex), as (path in the project,
download link). Archives are reported, not opened.
"""
function find_matrix_files(wanted::Regex)
    found = Tuple{String,String}[]
    for (node, title) in osf_nodes()
        println("Looking in OSF component \"$title\" ($node) ...")
        walk(url) = for item in osf_list(url)
            name = String(item.attributes.name)
            if item.attributes.kind == "folder"
                name in FOLDERS_TO_SKIP && continue
                walk(String(item.relationships.files.links.related.href))
            elseif occursin(wanted, name)
                push!(found, (lstrip(String(item.attributes.materialized_path), '/'), String(item.links.download)))
                length(found) % 25 == 0 && println("  $(length(found)) files found so far")
            elseif occursin(r"\.(zip|tar|tar\.gz|tgz)$", name)
                println("  (archive $(item.attributes.materialized_path) not opened)")
            end
        end
        try
            walk("$OSF_API/nodes/$node/files/osfstorage/")
        catch e
            println("  could not list it: $(first(sprint(showerror, e), 120))")
        end
        isempty(found) || return found          # the derivatives component had them
    end
    return found
end

"""Download the files not already in `DOWNLOAD_DIR` (keeping their OSF paths)."""
function download_missing(files)
    for (k, (path, url)) in enumerate(files)
        target = joinpath(DOWNLOAD_DIR, path)
        isfile(target) && continue
        mkpath(dirname(target))
        print("\r  downloading $k / $(length(files))")
        download(url, target * ".part")
        mv(target * ".part", target; force = true)
    end
    println("\r  all $(length(files)) files in $DOWNLOAD_DIR")
end

# ---------------------------------------------------------------- local files

"""Matrix files under `dir` matching `wanted`, as full paths."""
function local_matrix_files(dir::AbstractString, wanted::Regex)
    files = String[]
    for (root, _, names) in walkdir(dir), name in names
        occursin(wanted, name) && push!(files, joinpath(root, name))
    end
    return sort(files)
end

participant(path) = (m = match(r"sub-([A-Za-z0-9]+)", basename(path)); m === nothing ? "" : m[1])
kind(path) = match(r"_desc-(sc|edgeLength|fc)\.txt$", path)[1]

"""For each participant with all three matrices: (participant, sc, edge length, fc) file paths."""
function complete_participants(files)
    by_participant = Dict{String,Dict{String,String}}()
    for file in files
        get!(by_participant, participant(file), Dict{String,String}())[kind(file)] = file
    end
    complete = sort([p for (p, kinds) in by_participant if length(kinds) == 3])
    incomplete = setdiff(keys(by_participant), complete)
    isempty(incomplete) || println("  left out (not all of SC, edge length and FC): $(join(sort(collect(incomplete)), ", "))")
    return [(p, by_participant[p]["sc"], by_participant[p]["edgeLength"], by_participant[p]["fc"]) for p in complete]
end

# ---------------------------------------------------------------- labels

function region_labels(parcellation::AbstractString, n_regions::Integer)
    m = match(r"^schaefer-?(\d+)$", parcellation)
    if m !== nothing
        try
            lines = readlines(download(schaefer_order_url(m[1])))
            labels = schaefer_labels(lines)
            length(labels) == n_regions && return labels
            println("  Schaefer names: $(length(labels)) names for $n_regions regions; numbering instead")
        catch e
            println("  could not fetch the Schaefer region names ($(first(sprint(showerror, e), 80))); numbering instead")
        end
    end
    half = n_regions ÷ 2      # micapipe orders the cortex left hemisphere then right
    return iseven(n_regions) ? [[("region_$(lpad(i, 3, '0'))_L") for i in 1:half];
                                [("region_$(lpad(i, 3, '0'))_R") for i in 1:half]] :
                               ["region_$(lpad(i, 3, '0'))" for i in 1:n_regions]
end

# ---------------------------------------------------------------- main

function list_parcellations()
    println("Listing the parcellations of the first participant ...")
    files = find_matrix_files(ANY_MATRIX_FILE)
    first_participant = participant(first(files)[1])
    names = sort(unique(match(ANY_MATRIX_FILE, basename(p))[1] for (p, _) in files
                        if participant(p) == first_participant))
    println("Parcellations: ", join(names, ", "))
end

function build_group_connectome(options)
    parcellation = options["parcellation"]
    wanted = matrix_file_pattern(parcellation)
    if options["local"] === nothing
        files = find_matrix_files(wanted)
        isempty(files) && error("no *_atlas-$(parcellation)_desc-{sc,edgeLength,fc}.txt files on OSF. " *
                                "Check the name with --list.")
        println("Found $(length(files)) matrix files for $parcellation")
        download_missing(files)
        source_dir = DOWNLOAD_DIR
    else
        source_dir = options["local"]
    end
    files = local_matrix_files(source_dir, wanted)
    participants = complete_participants(files)
    isempty(participants) && error("no participant in $source_dir has SC, edge length and FC for $parcellation")
    println("$(length(participants)) participants")

    sc_full = [read_connectivity_matrix(p[2]) for p in participants]
    length_full = [read_connectivity_matrix(p[3]) for p in participants]
    fc_full = [read_connectivity_matrix(p[4]) for p in participants]
    n_skip = options["non_cortical_rows"]
    println("matrix sizes: SC $(size(sc_full[1], 1)), edge length $(size(length_full[1], 1)), FC $(size(fc_full[1], 1)); " *
            "dropping the first $n_skip rows and the empty parcels (medial walls)")

    sc_rows = common_cortical_rows(sc_full, n_skip)
    fc_rows = common_cortical_rows(fc_full, n_skip)
    length(sc_rows) == length(fc_rows) ||
        error("SC keeps $(length(sc_rows)) cortical regions, FC $(length(fc_rows)): they don't line up. " *
              "SC dropped rows $(setdiff((n_skip + 1):size(sc_full[1], 1), sc_rows)), " *
              "FC dropped $(setdiff((n_skip + 1):size(fc_full[1], 1), fc_rows)).")
    expected = parcellation_size(parcellation)
    if expected !== nothing && length(sc_rows) != expected
        error("$(length(sc_rows)) cortical regions left, but $parcellation has $expected. " *
              "Try another --non-cortical-rows (now $n_skip).")
    end
    n_regions = length(sc_rows)

    weights, lengths_mm = group_structural_connectivity([m[sc_rows, sc_rows] for m in sc_full],
                                                        [m[sc_rows, sc_rows] for m in length_full];
                                                        consensus = options["consensus"])
    fc = group_functional_connectivity([m[fc_rows, fc_rows] for m in fc_full])
    labels = region_labels(parcellation, n_regions)

    out_dir = joinpath(PROJECT_ROOT, "data", "connectome_mica_mics_$(parcellation)")
    save_connectome(out_dir, Connectome(labels, weights, lengths_mm))
    writedlm(joinpath(out_dir, "fc.csv"), fc, ',')
    writedlm(joinpath(out_dir, "subjects.txt"), [p[1] for p in participants])
    write(joinpath(out_dir, "README.md"), readme_text(parcellation, length(participants), n_regions, options))

    off_diagonal = .!I(n_regions)
    connected = weights .> 0
    sc_fc = cor(log1p.(weights[connected .& triu(off_diagonal)]), fc[connected .& triu(off_diagonal)])
    println("Saved $(normpath(out_dir)):")
    println("  $n_regions cortical regions, $(round(100 * mean(connected[off_diagonal]); digits = 1))% of pairs connected")
    println("  tract length: median $(round(median(lengths_mm[connected]); digits = 1)) mm, " *
            "max $(round(maximum(lengths_mm); digits = 1)) mm")
    println("  FC: mean r $(round(mean(fc[off_diagonal]); digits = 3)); SC-FC correlation (log SC, connected pairs) " *
            "$(round(sc_fc; digits = 3)) (usually 0.3-0.5)")
    println("Plot it:  python scripts/plot_connectome.py $(relpath(out_dir, PROJECT_ROOT))")
end

readme_text(parcellation, n_participants, n_regions, options) = """
    # MICA-MICs group connectome, $parcellation

    Made by `scripts/download_mica_mics.jl` from $n_participants healthy adults of
    MICA-MICs: Royer J. et al. (2022) "An open MRI dataset for multiscale
    neuroscience", Scientific Data 9:569, https://doi.org/10.1038/s41597-022-01682-y.
    Data: https://osf.io/j532r/ (also https://portal.conp.ca). Cite the paper when
    using it. Participants consented to open sharing of their anonymised data.

    - `weights.csv`: structural connectivity (micapipe SIFT2-weighted streamline
      counts), mean over participants, kept where at least $(options["consensus"]) of them
      have the connection.
    - `tract_lengths_mm.csv`: mean edge length (mm) over the participants who have it.
    - `fc.csv`: resting-state fMRI FC, Pearson r, Fisher z mean over participants.
    - `labels.txt`: $n_regions cortical regions (left hemisphere, then right); for
      Schaefer, network names from the atlas authors (ThomasYeoLab/CBIG).
    - The first $(options["non_cortical_rows"]) rows of each matrix (subcortex,
      hippocampus) and the empty medial-wall parcels were removed.
    - `subjects.txt`: the participants used.
    """

options = parse_arguments(ARGS)
options["list"] ? list_parcellations() : build_group_connectome(options)
