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
#   --sc-group distance     how the group SC picks its connections:
#                           "distance" (default): distance-dependent consensus
#                           (Betzel et al. 2019): in each tract-length bin, keep as
#                           many connections as a participant has there, the most
#                           consistent ones, so long-range tracts survive;
#                           "consensus": keep those at least --consensus of the
#                           participants have
#   --consensus 0.5         the share for --sc-group consensus
#   --non-cortical-rows N   rows before the cortex in each matrix. By default
#                           ("auto") every way the cortex can sit at the end of
#                           the matrices (with or without medial-wall rows, which
#                           may carry streamlines) is tried, and the one where the
#                           group SC and FC agree best is used; the scores are
#                           printed so the choice can be checked
#   --whole                 download the whole zip if OSF won't serve it in parts
#
# Needs python3 with numpy (as the plot scripts): scripts/mica_mics_zip.py
# reads the matrices out of the micapipe zips on OSF with HTTP range requests,
# so only a few MB are downloaded, not the whole archive.
#
# Writes data/connectome_mica_mics_<PARCELLATION>/:
#   labels.txt, weights.csv, tract_lengths_mm.csv   the connectome, as
#                                                   scripts/download_connectome.jl writes it
#   fc.csv                  group resting-state fMRI FC (Pearson r, Fisher z mean)
#   subjects.txt            the participants used
#   README.md               source, licence and how it was made
# and keeps the participants' matrices in data/mica_mics/extracted_<PARCELLATION>/
# (a rerun fetches only what is missing).
#
# Then use it with --connectome.dir=data/connectome_mica_mics_<PARCELLATION>
# --connectome.region_order=as_saved (see docs/src/network.md).
#
# Source: Royer et al. (2022) "An open MRI dataset for multiscale
# neuroscience", Scientific Data 9:569, https://doi.org/10.1038/s41597-022-01682-y;
# OSF project https://osf.io/j532r/ (also on the CONP portal). The micapipe
# output is in MICs/derivatives/micapipe/micapipe_MICs_v1.*.zip, found through
# the OSF API (https://api.osf.io/v2/), no login needed. Inside, the matrices
# are micapipe 0.1 text files (..._atlas-schaefer100_desc-sc.txt,
# _desc-edgeLength.txt, _desc-fc.txt) or micapipe 0.2 GIFTI files
# (..._atlas-schaefer-100_..._full-connectome.shape.gii etc.); both are read.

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

# ---------------------------------------------------------------- arguments

function parse_arguments(args)
    options = Dict{String,Any}("parcellation" => "schaefer100", "consensus" => 0.5, "sc_group" => "distance",
                               "non_cortical_rows" => nothing, "local" => nothing, "list" => false,
                               "whole" => false)
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--list"
            options["list"] = true
        elseif arg == "--whole"
            options["whole"] = true
        elseif arg in ("--local", "--consensus", "--non-cortical-rows", "--sc-group")
            i < length(args) || error("$arg needs a value")
            value = args[i += 1]
            arg == "--local" && (options["local"] = abspath(value))
            arg == "--consensus" && (options["consensus"] = parse(Float64, value))
            arg == "--sc-group" && (options["sc_group"] = value)
            arg == "--non-cortical-rows" && (options["non_cortical_rows"] = value == "auto" ? nothing : parse(Int, value))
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
    find_micapipe_zips() -> Vector{(name, download_url, size_bytes)}

The micapipe zips of the project (MICs/derivatives/micapipe/micapipe_MICs_v*.zip),
oldest version first. Looks along that path first, then walks the whole
project storage if the folders have moved.
"""
function find_micapipe_zips()
    zips = Tuple{String,String,Int}[]
    is_micapipe_zip(item) = item.attributes.kind == "file" && occursin(r"^micapipe.*\.zip$"i, String(item.attributes.name))
    record(item) = push!(zips, (String(item.attributes.name), String(item.links.download),
                                something(item.attributes.size, 0)))

    # the usual place: MICs/derivatives/micapipe in the main project
    url = "$OSF_API/nodes/$OSF_PROJECT/files/osfstorage/"
    for folder in ("MICs", "derivatives", "micapipe")
        items = osf_list(url)
        next_folder = findfirst(i -> i.attributes.kind == "folder" && i.attributes.name == folder, items)
        next_folder === nothing && (url = nothing; break)
        url = String(items[next_folder].relationships.files.links.related.href)
    end
    url === nothing || foreach(record, filter(is_micapipe_zip, osf_list(url)))

    if isempty(zips)       # moved: look everywhere
        for (node, title) in osf_nodes()
            println("Looking in OSF component \"$title\" ($node) ...")
            walk(url) = for item in osf_list(url)
                if item.attributes.kind == "folder"
                    String(item.attributes.name) in FOLDERS_TO_SKIP || walk(String(item.relationships.files.links.related.href))
                elseif is_micapipe_zip(item)
                    record(item)
                end
            end
            try
                walk("$OSF_API/nodes/$node/files/osfstorage/")
            catch e
                println("  could not list it: $(first(sprint(showerror, e), 120))")
            end
        end
    end
    return sort(zips; by = first)
end

"""
    extract_from_zips(zips, parcellation, out_dir; list_only = false, whole = false)

Run scripts/mica_mics_zip.py, which reads only the matrices out of the zips
(HTTP range requests) and saves them as text in `out_dir`. Python and numpy
are needed (set PYTHON to choose the interpreter).
"""
function extract_from_zips(zips, parcellation, out_dir; list_only = false, whole = false)
    for (name, _, size_bytes) in zips
        println("  $name ($(round(size_bytes / 1e9; digits = 1)) GB on OSF)")
    end
    python = get(ENV, "PYTHON", Sys.iswindows() ? "python" : "python3")
    helper = joinpath(@__DIR__, "mica_mics_zip.py")
    urls = [url for (_, url, _) in zips]
    options = list_only ? ["--list"] : ["--parcellation", parcellation, "--out", out_dir]
    whole && push!(options, "--whole")
    run(`$python $helper $options $urls`)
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
    println("Finding the micapipe zips on OSF ...")
    zips = find_micapipe_zips()
    isempty(zips) && error("no micapipe*.zip found in the OSF project $OSF_PROJECT")
    extract_from_zips(zips, "", ""; list_only = true)
end

function build_group_connectome(options)
    parcellation = options["parcellation"]
    wanted = matrix_file_pattern(parcellation)
    if options["local"] === nothing
        println("Finding the micapipe zips on OSF ...")
        zips = find_micapipe_zips()
        isempty(zips) && error("no micapipe*.zip found in the OSF project $OSF_PROJECT")
        source_dir = joinpath(DOWNLOAD_DIR, "extracted_$(parcellation)")
        extract_from_zips(zips, parcellation, source_dir; whole = options["whole"])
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
    expected = parcellation_size(parcellation)
    println("matrix sizes: SC $(size(sc_full[1], 1)), edge length $(size(length_full[1], 1)), FC $(size(fc_full[1], 1)); " *
            (n_skip === nothing ? "keeping the last $expected non-empty regions (the cortex)" :
                                  "dropping the first $n_skip rows and the empty parcels (medial walls)"))

    if n_skip === nothing && expected !== nothing
        # try each way the cortex can sit in the matrices; keep the one where
        # the group SC and FC agree best (a shift of one region ruins it)
        sc_rows, fc_rows, table = choose_cortical_rows(sc_full, fc_full, expected)
        println("  cortex rows: SC-FC agreement for each layout (SC layout | FC layout), best first:")
        for t in first(table, 6)
            println("    r = $(rpad(round(t.score; digits = 3), 6))  SC: $(t.sc.first) | FC: $(t.fc.first)")
        end
    else
        sc_rows = cortical_rows(sc_full; n_non_cortical = n_skip, n_cortical = expected)
        fc_rows = cortical_rows(fc_full; n_non_cortical = n_skip, n_cortical = expected)
    end
    println("  SC: cortex = rows $(first(sc_rows))-$(last(sc_rows)) without $(setdiff(first(sc_rows):last(sc_rows), sc_rows)); " *
            "FC: rows $(first(fc_rows))-$(last(fc_rows)) without $(setdiff(first(fc_rows):last(fc_rows), fc_rows))")
    length(sc_rows) == length(fc_rows) ||
        error("SC keeps $(length(sc_rows)) cortical regions, FC $(length(fc_rows)): they don't line up. " *
              "Give the number of rows before the cortex with --non-cortical-rows N.")
    if expected !== nothing && length(sc_rows) != expected
        error("$(length(sc_rows)) cortical regions left, but $parcellation has $expected. " *
              "Try another --non-cortical-rows (now $n_skip).")
    end
    n_regions = length(sc_rows)

    labels = region_labels(parcellation, n_regions)
    sc_cortex = [m[sc_rows, sc_rows] for m in sc_full]
    weights, lengths_mm = group_structural_connectivity(sc_cortex, [m[sc_rows, sc_rows] for m in length_full];
                                                        method = options["sc_group"], consensus = options["consensus"],
                                                        hemisphere = [label[end] for label in labels])
    fc_cortex = [m[fc_rows, fc_rows] for m in fc_full]
    fc = group_functional_connectivity(fc_cortex)

    out_dir = joinpath(PROJECT_ROOT, "data", "connectome_mica_mics_$(parcellation)")
    save_connectome(out_dir, Connectome(labels, weights, lengths_mm))
    writedlm(joinpath(out_dir, "fc.csv"), fc, ',')
    writedlm(joinpath(out_dir, "subjects.txt"), [p[1] for p in participants])
    # for the plots: how many participants have each connection, and how much
    # each participant's FC is like the group's
    writedlm(joinpath(out_dir, "sc_consistency.csv"), mean([m .> 0 for m in sc_cortex]), ',')
    upper_pairs = triu(trues(n_regions, n_regions), 1)
    writedlm(joinpath(out_dir, "fc_participant_vs_group.csv"),
             [cor(m[upper_pairs], fc[upper_pairs]) for m in fc_cortex], ',')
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
    sc_fc < 0.2 && println("  WARNING: SC and FC agree less than usual: their regions may not line up " *
                           "(check the rows above, or try --non-cortical-rows)")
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
      counts), mean over participants; connections chosen by
      $(options["sc_group"] == "distance" ? "distance-dependent consensus (Betzel et al. 2019, Network Neuroscience 3:475)" :
        "consensus: at least $(options["consensus"]) of the participants have them").
    - `sc_consistency.csv`: share of participants with each connection;
      `fc_participant_vs_group.csv`: each participant's FC correlation with the group FC.
    - `tract_lengths_mm.csv`: mean edge length (mm) over the participants who have it.
    - `fc.csv`: resting-state fMRI FC, Pearson r, Fisher z mean over participants.
    - `labels.txt`: $n_regions cortical regions (left hemisphere, then right); for
      Schaefer, network names from the atlas authors (ThomasYeoLab/CBIG).
    - Cortex only: the subcortical/hippocampal (and cerebellar) rows before the
      cortex and the empty medial-wall parcels were removed
      (--non-cortical-rows $(something(options["non_cortical_rows"], "auto"))).
    - `subjects.txt`: the participants used.
    """

options = parse_arguments(ARGS)
options["list"] ? list_parcellations() : build_group_connectome(options)
