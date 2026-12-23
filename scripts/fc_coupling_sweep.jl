# How the model's FC changes with the global coupling G.
#
#   julia -t auto scripts/fc_coupling_sweep.jl [G values] [--section.key=value ...]
#
#   julia -t auto scripts/fc_coupling_sweep.jl 0,1,2,5,10,20,40 \
#       --model.phenotype=GA_data_pooled \
#       --connectome.dir=data/connectome_mica_mics_schaefer100 --connectome.region_order=as_saved
#
# G values can also be a range, 0...2:5 for 5 values from 0 to 2.
# --model.phenotype takes a phenotype<i>.json, a Gen<g> folder or a run
# folder (its latest finished generation's best phenotype).
#
# For each G (default 0,0.5,1,2,4,8,16,32,64) the network is run once with
# the starting phenotype in every region, for [fc_fit] duration_ms, and its FC
# is computed the way the FC fit does it ([fc_fit] bold_tr_s > 0: BOLD-like,
# else beta AEC). Each FC is compared with the fMRI FC (fc.csv in the
# connectome folder, if there is one) and the structure. Values of G run in
# parallel on the Julia threads.
#
# Writes FC_sweep/<timestamp>/:
#   fc_sweep.csv      G, mean FC, r with the fMRI FC and the structure, mean rate
#   fc_G<g>.csv       the model FC at each G
#   fc_sweep.png      the FC matrices, and similarity and mean FC against G

include(joinpath(@__DIR__, "..", "src", "setup", "init_network.jl"))
using CairoMakie

config = network_config
"""The G values from the command line: a list `0,1,2`, a range `0...2:5` or the default."""
function couplings_from_args(args)
    given = filter(arg -> !startswith(arg, "--"), args)
    isempty(given) && return [0, 0.5, 1, 2, 4, 8, 16, 32, 64]
    values = range_values(only(given))
    return values === nothing ? parse.(Float64, split(only(given), ",")) : values
end
couplings = couplings_from_args(ARGS)
base_params, phenotype_file = load_phenotype_parameters(project_path(config["model"]["phenotype"]))
connectome, weights = load_network_connectome(config)
n_regions = number_of_regions(connectome)
fc_settings = fc_settings_from_config(config, n_regions; meg_fc_path = project_path(config["analysis"]["meg_fc"]))
fmri_fc = load_connectome_fc(project_path(config["connectome"]["dir"]))
duration_ms = config["fc_fit"]["duration_ms"]
bold_tr_s = fmri_fc === nothing ? 0.0 : config["fc_fit"]["bold_tr_s"]
network_settings = network_settings_from_config(config; duration_ms)
fc_name = bold_tr_s > 0 ? "BOLD-like FC" : "beta AEC"

out_dir = joinpath(project_root, "FC_sweep", Dates.format(now(), "yyyymmdd-HHMMSS"))
mkpath(out_dir)
println("FC against G for $(join(couplings, ", ")): $n_regions regions, $(duration_ms / 1000) s runs, ",
        "$fc_name, parameters from $phenotype_file")
println("  output in $out_dir")

"""Upper triangle of a matrix, as a vector."""
upper_triangle(m) = [m[i, j] for j in axes(m, 2) for i in axes(m, 1) if i < j]

"""Correlation of two matrices' upper triangles (NaN without a target)."""
similarity(fc, target) = target === nothing ? NaN : cor(upper_triangle(fc), upper_triangle(target))

"""Run the network at coupling `g` and return its FC and a row of results."""
function run_coupling(g)
    settings = NetworkSettings(network_settings; global_coupling = g)
    params, learned = apply_homeostatic_plasticity(base_params, base_params, connectome, settings,
                                                   plasticity_from_config(config); weights, seed = 1)
    output = simulate_network(params, connectome, settings; weights, seed = 1,
                              start_states = start_states_after(learned))
    all(isfinite, output) || return nothing, (; G = g, mean_fc = NaN, r_fmri = NaN, r_structure = NaN)
    fc = candidate_beta_aec(output, n_regions, settings.sampling_rate, fc_settings; bold_tr_s)
    return fc, (; G = g, mean_fc = mean(upper_triangle(fc)), r_fmri = similarity(fc, fmri_fc),
                r_structure = similarity(fc, weights))
end

results = Vector{Any}(undef, length(couplings))
Threads.@threads for k in eachindex(couplings)
    results[k] = run_coupling(couplings[k])
    row = results[k][2]
    println("  G = $(row.G): mean FC $(round(row.mean_fc; digits = 3)), r with fMRI $(round(row.r_fmri; digits = 3)), ",
            "r with structure $(round(row.r_structure; digits = 3))", results[k][1] === nothing ? " (blew up)" : "")
end

rows = [r[2] for r in results]
open(joinpath(out_dir, "fc_sweep.csv"), "w") do io
    println(io, "G,mean_fc,r_fmri,r_structure")
    for r in rows
        println(io, join((r.G, r.mean_fc, r.r_fmri, r.r_structure), ","))
    end
end
for (g, (fc, _)) in zip(couplings, results)
    fc === nothing || writedlm(joinpath(out_dir, "fc_G$(g).csv"), fc, ',')
end

# the figure: the fMRI FC and up to 5 model FCs on top, similarity and mean FC below
shown = [k for k in eachindex(couplings) if results[k][1] !== nothing]
isempty(shown) && error("every G blew up: try smaller values")
shown = shown[unique(round.(Int, range(1, length(shown); length = min(5, length(shown)))))]
figure = Figure(size = (300 * (length(shown) + 1), 650))
matrix_panel(column, m, title) = begin
    axis = Axis(figure[1, column]; title, aspect = DataAspect(), yreversed = true)
    hidedecorations!(axis)
    shown_m = copy(m); shown_m[diagind(shown_m)] .= NaN
    limit = maximum(abs, filter(isfinite, shown_m); init = 1e-9)
    heatmap!(axis, shown_m'; colormap = Reverse(:RdBu), colorrange = (-limit, limit))
end
fmri_fc === nothing || matrix_panel(1, fmri_fc, "fMRI FC")
for (column, k) in enumerate(shown)
    matrix_panel(column + 1, results[k][1], "G = $(couplings[k]): r = $(round(rows[k].r_fmri; digits = 2))")
end
positive = [r.G for r in rows] .> 0
xscale = count(positive) == length(rows) ? log10 : identity
similarity_axis = Axis(figure[2, 1:cld(length(shown) + 1, 2)]; xlabel = "G", ylabel = "r with target", xscale,
                       title = "$fc_name vs fMRI FC and structure")
lines!(similarity_axis, [r.G for r in rows], [r.r_fmri for r in rows]; label = "fMRI FC")
scatter!(similarity_axis, [r.G for r in rows], [r.r_fmri for r in rows])
lines!(similarity_axis, [r.G for r in rows], [r.r_structure for r in rows]; label = "structure", linestyle = :dash)
axislegend(similarity_axis; position = :lt)
mean_axis = Axis(figure[2, (cld(length(shown) + 1, 2) + 1):(length(shown) + 1)]; xlabel = "G", xscale,
                 ylabel = "mean model FC", title = "mean FC over pairs")
scatterlines!(mean_axis, [r.G for r in rows], [r.mean_fc for r in rows])
save(joinpath(out_dir, "fc_sweep.png"), figure)
println("Saved $(joinpath(out_dir, "fc_sweep.png"))")
