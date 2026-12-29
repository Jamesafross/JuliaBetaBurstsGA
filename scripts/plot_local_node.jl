# Plot what the populations of one local node (a single neural mass) do over
# time for a fitted phenotype: firing rates, membrane potentials, the four
# synaptic conductances (gEE, gEI, gIE, gII), the noise inputs, and the output
# signal the burst statistics are measured on ([solver] output_currents: the
# currents onto E, or onto E and I), next to all four synaptic currents. Rates are shown in Hz (the model's are per ms).
#
#   julia scripts/plot_local_node.jl [WHERE] [SECONDS] [SEED]
#
# WHERE is any of
#   - a run folder (GA_data_pooled, GA_data, GA_data_rec1, CMAES_from_ga, ...):
#     the best phenotype (lowest mean fitness) of its latest finished generation
#   - a generation folder (GA_data_pooled/generations/Gen40): its best phenotype
#   - a phenotype file (.../Phenotype3/phenotype3.json)
# and defaults to GA_data_pooled if it exists, otherwise the [output] out_dir run.
# SECONDS (default 5) is how much to show after the [solver] buffer_period;
# SEED (default 1) picks the noise, so the same seed gives the same trace.
#
# Saves local_node_<SECONDS>s_seed<SEED>.png and .csv (every state variable at
# 1 kHz, for plotting elsewhere) next to the phenotype's JSON file.

include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

using CairoMakie
using DSP: digitalfilter, Bandpass, Butterworth, filtfilt, hilbert

const SAMPLE_EVERY_MS = 1.0                 # 1 kHz: fine enough for any rhythm the model makes
const BETA_BAND_HZ = (13.0, 30.0)

"""
    phenotype_location(where) -> String

The generation folder or phenotype file to load: `where` itself, or, for a
run folder, its latest finished generation (latest started if none finished).
"""
function phenotype_location(where::AbstractString)
    where = find_generation_path(where)
    ispath(where) || error("$where does not exist")
    isfile(where) && return where
    occursin(r"^Gen\d+$", basename(normpath(where))) && return where
    latest = latest_generation(where)
    latest === nothing || return generation_dir(where, latest)
    generations = generation_numbers(where)
    isempty(generations) && error("no Gen<g> folders in $where")
    return generation_dir(where, generations[end])
end

"""The beta-band (13-30 Hz) part of `signal` and its amplitude envelope."""
function beta_band(signal::AbstractVector, fs::Real)
    beta_filter = digitalfilter(Bandpass(BETA_BAND_HZ...), Butterworth(4); fs)
    filtered = filtfilt(beta_filter, signal)
    return filtered, abs.(hilbert(filtered))
end

"""
    plot_local_node(path, times_s, states, signal, params; title)

One row per group of variables, all sharing the time axis: output signal,
its beta band, what each synaptic current adds to the output, the firing
rates (Hz), vE and vI, each conductance on its own axis (gEE, gEI, gIE, gII:
their sizes differ a lot), and the noise inputs (xE, xI).
"""
function plot_local_node(path, times_s, states, signal, params; title)
    column(name) = states[:, findfirst(==(name), state_names(params))]
    beta, envelope = beta_band(signal, 1000 / SAMPLE_EVERY_MS)
    e_colour, i_colour = Makie.wong_colors()[1], Makie.wong_colors()[2]
    # The output signal is the sum of the first two ([solver] output_currents =
    # "excitatory") or of all four ("all"); see mass_model_current.
    current(g, Vsyn, v) = column(g) .* (getfield(params, Vsyn) .- column(v))
    currents = [(current(:gEE, :VsynEE, :vE), "gEE(VsynEE-vE)", e_colour),
                (current(:gEI, :VsynEI, :vE), "gEI(VsynEI-vE)", i_colour),
                (current(:gIE, :VsynIE, :vI), "gIE(VsynIE-vI)", Makie.wong_colors()[3]),
                (current(:gII, :VsynII, :vI), "gII(VsynII-vI)", Makie.wong_colors()[4])]

    # the third population, if there is one
    s_colour = Makie.wong_colors()[5]
    third = has_third_population(params)
    if third
        push!(currents, (params.κSES .* current(:gS, :VsynEI, :vE), "gES(VsynEI-vE)", s_colour))
        push!(currents, (params.κSIS .* current(:gIS, :VsynII, :vI), "gIS(VsynII-vI)", Makie.wong_colors()[6]))
    end

    # Rates are per ms in the model (time is in ms), so ×1000 gives Hz.
    rows = [
        (OUTPUT_CURRENTS[] === :excitatory ? "output signal\n(currents onto E)" : "output signal\n(all currents)",
         [(signal, "signal", :black)]),
        ("beta band\n(13-30 Hz)", [(beta, "filtered", :gray40), (envelope, "envelope", :black)]),
        ("synaptic\ncurrents", currents),
        ("rE (Hz)", [(1000 .* column(:rE), "rE", e_colour)]),
        ("rI (Hz)", [(1000 .* column(:rI), "rI", i_colour)]),
    ]
    third && push!(rows, ("rS (Hz)", [(1000 .* column(:rS), "rS", s_colour)]))
    voltages = [(column(:vE), "vE", e_colour), (column(:vI), "vI", i_colour)]
    noises = [(column(:xE), "xE", e_colour), (column(:xI), "xI", i_colour)]
    if third
        push!(voltages, (column(:vS), "vS", s_colour))
        push!(noises, (column(:xS), "xS", s_colour))
    end
    append!(rows, [
        ("membrane\npotential", voltages),
        ("gEE\n(E → E)", [(column(:gEE), "gEE", e_colour)]),
        ("gEI\n(I → E)", [(column(:gEI), "gEI", i_colour)]),
        ("gIE\n(E → I)", [(column(:gIE), "gIE", e_colour)]),
        ("gII\n(I → I)", [(column(:gII), "gII", i_colour)]),
    ])
    third && append!(rows, [("gSE\n(E → S)", [(column(:gSE), "gSE", s_colour)]),
                            ("gES\n(S → E)", [(params.κSES .* column(:gS), "gES", s_colour)]),
                            ("gIS\n(S → I)", [(params.κSIS .* column(:gIS), "gIS", s_colour)]),
                            ("gSI\n(I → S)", [(column(:gSI), "gSI", i_colour)])])
    third && params.κAE != 0 && push!(rows, ("AE\n(adaptation of E)", [(column(:AE), "AE", e_colour)]))
    push!(rows, ("noise input", noises))

    fig = Figure(size = (1400, 150 * length(rows) + 80), fontsize = 14)
    Label(fig[0, 1], title; fontsize = 15, tellwidth = false, halign = :left)
    axes = Axis[]
    for (n, (ylabel, lines_to_draw)) in enumerate(rows)
        ax = Axis(fig[n, 1]; ylabel, xlabel = n == length(rows) ? "time (s)" : "",
                  xticklabelsvisible = n == length(rows))
        for (values, label, colour) in lines_to_draw
            lines!(ax, times_s, values; label, color = colour, linewidth = 1)
        end
        length(lines_to_draw) > 1 && axislegend(ax; position = :rt, framevisible = false,
                                                labelsize = 12, orientation = :horizontal)
        push!(axes, ax)
    end
    linkxaxes!(axes...)
    xlims!(axes[end], times_s[1], times_s[end])
    save(path, fig)
    return path
end

# --- which phenotype, how long, which noise ---------------------------------
args = script_args()
default_run = isdir(joinpath(project_root, "GA_data_pooled")) ? joinpath(project_root, "GA_data_pooled") : ga_data_dir
where   = get(args, 1, default_run)
seconds = parse(Float64, get(args, 2, "5"))
seed    = parse(Int, get(args, 3, "1"))

params, json_path = load_phenotype_parameters(phenotype_location(where))
saved = JSON3.read(read(json_path, String))
fitness_history = Float64.(saved.fitness_history)
fitness_text = isempty(fitness_history) ? "not scored" :
    "mean fitness $(round(mean(fitness_history); digits = 3)) over $(length(fitness_history)) scores"
println("Phenotype: $json_path ($fitness_text)")

# --- simulate one trial, as the GA does (from rest, random noise start) ------
solver = cfg["solver"]
buffer_ms = solver["buffer_period"]
rng = Xoshiro(seed)
times_ms, states = run_mass_model_states(noisy_rest_state(params, rng), solver["dt"], buffer_ms + 1000 * seconds, params;
                                         sample_every_ms = SAMPLE_EVERY_MS, rng)
shown = times_ms .>= buffer_ms
times_s = (times_ms[shown] .- buffer_ms) ./ 1000
states = states[shown, :]
signal = [mass_model_current(SVector{number_of_states(params),Float64}(states[k, :]), params) for k in axes(states, 1)]
any(isnan, signal) && @warn "The simulation blew up (non-finite state); the plot stops there."

# --- save ---------------------------------------------------------------------
out_dir = dirname(json_path)
stem = joinpath(out_dir, "local_node_$(round(seconds; digits = 3))s_seed$(seed)")
open("$stem.csv", "w") do io
    println(io, join(["time_s"; string.(state_names(params))...; "signal"], ","))
    writedlm(io, hcat(times_s, states, signal), ',')
end
phenotype_name = join(splitpath(json_path)[max(1, end - 2):end - 1], "/")   # e.g. Gen40/Phenotype3
plot_local_node("$stem.png", times_s, states, signal, params;
                title = "$phenotype_name  ($fitness_text)   seed $seed, after $(buffer_ms / 1000) s buffer")
println("Saved $stem.png and $stem.csv")
