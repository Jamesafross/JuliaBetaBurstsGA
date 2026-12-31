# Do the basal ganglia explain Parkinson's beta, OFF against ON medication, better than a change in cortex alone?
#
#   bfit basal_ganglia_fit RECORDINGS [NODE]
#
# RECORDINGS is the folder that bfit stn_recordings made: one .mat file per hemisphere, with STN and motor cortex
# recorded together, ON and OFF. NODE is a phenotype file or a run (default: config/nodes/damped_beta.json); a gate or thalamic
# input it has is taken off. The node gets a basal ganglia loop (docs/src/basal_ganglia.md), and is simulated with every
# strength of the loop (cB), loss of dopamine (kD), damping (a factor on ΔE) and change of the drive to E and I on a grid.
# Every hemisphere then gets the pair of grid points, one for ON and one for OFF, whose bursts are nearest to its own at both sites:
#
#   no change      OFF is the same as ON
#   dopamine       OFF differs from ON by more loss of dopamine
#   less drive     OFF differs from ON by a lower drive to E and I (Ross et al. 2026, bioRxiv 10.64898/2026.08.10.743870)
#   more drive     ... by a higher one
#
# The strength of the loop is one number for all hemispheres, chosen for each explanation. Damping, the loss of dopamine ON and the
# background of the STN signal are chosen per hemisphere. The last three have one number more, the change.
# The misfit is the root mean square log ratio of 12 statistics: burst duration, bursts per second and spread of beta at each site and
# state (`on_off_stats`). A table of the mean misfit for every strength of the loop says whether the return to cortex is needed. "swapped" is the misfit of "dopamine" to the same recordings with ON and OFF exchanged. If that is as
# good, the recordings do not say which way dopamine works in the model. "halves" is how far a recording's two halves are apart.
#
# Saves RECORDINGS/basal_ganglia_fit/: hemispheres.csv and basal_ganglia_fit.png.

const LOG_NAME = "basal_ganglia_fit_log.txt"
include(joinpath(@__DIR__, "..", "..", "src", "setup", "init.jl"))
using CairoMakie

const STRENGTHS = [1e-6, 0.03, 0.06, 0.08, 0.1, 0.15]      # the first is a loop that does not reach cortex
const LOSSES = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
const DAMPINGS = [0.7, 1.0, 1.4]
const DROPS = [0.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0]       # off η_0E and η_0I; below 0: a rise
const BACKGROUNDS = [0.0, 1.0, 2.0]                        # SD of the rest of the STN signal, 1-48 Hz (spikes/s)
const TRIALS, TRIAL_S, WARM_UP_MS, STEP_MS = 5, 60, 4000.0, 0.02
const MODEL_FS = 500

args = script_args()
isempty(args) && error("name the folder of recordings, e.g. bfit basal_ganglia_fit meg_data/stn_london")
data_dir = path_in_project(project_root, args[1])
files = sort(filter(endswith(".mat"), readdir(data_dir; join = true)))
isempty(files) && error("no .mat files in $data_dir: run bfit stn_recordings first")
node_file = path_in_project(project_root, get(args, 2, "config/nodes/damped_beta.json"))
saved_node = isdir(node_file) ? first(load_phenotype_parameters(best_run_in(node_file))) : first(load_phenotype_parameters(node_file))
const NODE = MassModelParameters(saved_node; dG = 0.0, gates = (), cT = 0.0, cTs = (), cB = 0.0, kD = 0.0)
out_dir = mkpath(joinpath(data_dir, "basal_ganglia_fit"))

# --- the recordings ---
"""The pieces of `signal` between its NaNs that last at least `shortest_s` seconds, filtered like the model's output."""
function pieces_of(signal::AbstractVector, fs::Real; shortest_s = 10)
    edges = findall(!=(0), diff([false; isfinite.(signal); false]))
    pieces = [Float64.(signal[first:(last - 1)]) for (first, last) in Iterators.partition(edges, 2) if last - first >= shortest_s * fs]
    return [vec(filter_output!(permutedims(piece), fs)) for piece in pieces]
end

"""`pieces` scaled to SD 1 over all of them. For cortex: the beamformer's unit is not the same ON and OFF."""
scaled(pieces) = (size = sqrt(sum(sum(abs2, piece) for piece in pieces) / sum(length, pieces)); [piece ./ size for piece in pieces])

hemispheres = map(files) do file
    saved = matread(file)
    fs = Float64(saved["fs"])
    signals = Dict(name => pieces_of(vec(saved[name]), fs) for name in ("stn_on", "stn_off", "ctx_on", "ctx_off"))
    isempty(signals["stn_on"]) || isempty(signals["stn_off"]) ? error("$file has no 10 s of STN without a gap") : nothing
    has_cortex = !isempty(signals["ctx_on"]) && !isempty(signals["ctx_off"])
    state_of(name, pieces) = beta_of_state(startswith(name, "ctx") ? scaled(pieces) : pieces, fs)
    states = Dict(name => state_of(name, pieces) for (name, pieces) in signals if has_cortex || startswith(name, "stn"))
    # the first or second half of every piece
    half(name, k) = state_of(name, [piece[((k - 1) * (length(piece) ÷ 2) + 1):(k * (length(piece) ÷ 2))] for piece in signals[name]])
    stats(state) = [on_off_stats(state("stn_on"), state("stn_off")); has_cortex ? on_off_stats(state("ctx_on"), state("ctx_off")) : fill(NaN, 6)]
    seconds = [round(Int, sum(length, signals[name]) / fs) for name in ("stn_on", "stn_off")]
    (; name = first(splitext(basename(file))), target = stats(name -> states[name]),
       swapped = stats(name -> states[endswith(name, "_on") ? replace(name, "_on" => "_off") : replace(name, "_off" => "_on")]),
       halves = on_off_misfit(stats(name -> half(name, 1)), stats(name -> half(name, 2))), seconds)
end
fmt1(x) = lpad(round(x; digits = 1), 7)
println("Recorded, one threshold for ON and OFF (burst duration in ms, bursts per second, spread of beta in Hz):")
println(rpad("", 16), " s ON  OFF | STN ON  OFF | cortex ON  OFF")
for h in hemispheres
    println(rpad(h.name, 16), lpad(h.seconds[1], 5), lpad(h.seconds[2], 5), " | duration", fmt1(h.target[1]), fmt1(h.target[4]), " |", fmt1(h.target[7]), fmt1(h.target[10]),
            "   rate", join(string.(round.(h.target[[2, 5, 8, 11]]; digits = 2)), " "), "   spread ", join(string.(round.(h.target[[3, 6, 9, 12]]; digits = 1)), " "))
end

# --- the model on its grid ---
grid = [(; cB, kD, damping, drop) for drop in DROPS for damping in DAMPINGS for kD in LOSSES for cB in STRENGTHS]
println("\nSimulating $(length(grid)) nodes × $TRIALS trials of $TRIAL_S s"); flush(stdout)

"""The signals of a grid point: beta of cortex, and of STN with each background. `nothing` if it blew up."""
function simulate(point, usual_rates)
    p = MassModelParameters(NODE; point.cB, point.kD, ΔE = NODE.ΔE * point.damping, η_0E = NODE.η_0E - point.drop, η_0I = NODE.η_0I - point.drop)
    times = (WARM_UP_MS + 1000 / MODEL_FS):(1000 / MODEL_FS):(WARM_UP_MS + 1000TRIAL_S)
    cortex, stn = zeros(TRIALS, length(times)), zeros(TRIALS, length(times))
    for trial in 1:TRIALS
        rng = Xoshiro(hash(("basal ganglia", trial)))       # the same noise at every grid point
        cortex[trial, :] = run_mass_model(noisy_rest_state(p, rng), STEP_MS, times, p, (0.0, last(times)); rng,
                                          rate_STN = view(stn, trial, :), usual_rate_E = usual_rates[point.damping])
    end
    all(isfinite, cortex) && all(isfinite, stn) || return nothing
    rows(signals) = collect.(eachrow(signals))
    return (; cortex = beta_of_state(scaled(rows(filtered(cortex))), MODEL_FS),
              stn = [beta_of_state(rows(filtered(stn) .+ background .* BACKGROUND), MODEL_FS) for background in BACKGROUNDS])
end
const OUTPUT_FILTER = digitalfilter(Bandpass(OUTPUT_BAND[]...), Butterworth(3); fs = MODEL_FS)
filtered(signals) = reduce(vcat, [permutedims(filtfilt(OUTPUT_FILTER, row .- mean(row))) for row in eachrow(signals)])

"""Noise with a 1/f power spectrum, filtered like the signals, with SD 1: what electrodes in STN pick up besides its beta."""
function pink_noise(rng, n_rows, n)
    rows = map(1:n_rows) do _
        spectrum = DSP.rfft(randn(rng, n))
        spectrum ./= sqrt.(max.(0:(length(spectrum) - 1), 1))
        DSP.irfft(spectrum, n)
    end
    noise = filtered(permutedims(reduce(hcat, rows)))
    return noise ./ std(noise; dims = 2)
end
const BACKGROUND = pink_noise(Xoshiro(7), TRIALS, MODEL_FS * TRIAL_S)
usual_rates = Dict(damping => resting_rate_E(MassModelParameters(NODE; ΔE = NODE.ΔE * damping)) for damping in DAMPINGS)

simulated = Vector{Any}(undef, length(grid))
started, n_done = time(), Threads.Atomic{Int}(0)
Threads.@threads :dynamic for k in eachindex(grid)
    simulated[k] = simulate(grid[k], usual_rates)
    n = Threads.atomic_add!(n_done, 1) + 1
    n % 100 == 0 && (println("  $n of $(length(grid)), about $(ceil(Int, (time() - started) / n * (length(grid) - n) / 60)) min left"); flush(stdout))
end
model = Dict(zip(grid, simulated))

# --- every pair of an ON and an OFF node that an explanation allows ---
"""The OFF nodes that go with an ON node for each explanation."""
partners(on, explanation) =
    explanation == :no_change ? [on] :
    explanation == :dopamine  ? [(; on..., kD) for kD in LOSSES if kD > on.kD] :
    [(; on..., drop) for drop in DROPS if (explanation == :less_drive ? drop > 0 : drop < 0)]
const EXPLANATIONS = (:no_change, :dopamine, :less_drive, :more_drive)
const TITLES = ("no change", "dopamine", "less drive", "more drive")

pairs_of(explanation) = [(; on, off, background) for on in grid if on.drop == 0 for off in partners(on, explanation) for background in eachindex(BACKGROUNDS)
                         if model[on] !== nothing && model[off] !== nothing]
function stats_of(pair)
    on, off = model[pair.on], model[pair.off]
    return [on_off_stats(on.stn[pair.background], off.stn[pair.background]); on_off_stats(on.cortex, off.cortex)]
end
candidates = Dict(explanation => pairs_of(explanation) for explanation in EXPLANATIONS)
statistics = Dict(map(EXPLANATIONS) do explanation
    values = Vector{Vector{Float64}}(undef, length(candidates[explanation]))
    Threads.@threads for k in eachindex(values)
        values[k] = stats_of(candidates[explanation][k])
    end
    explanation => values
end)

"""The best pair for each target with one strength of the loop for all of them: (; strength, misfits, pairs, stats, by_strength)."""
function fit(explanation, targets)
    pairs, stats = candidates[explanation], statistics[explanation]
    per_strength = map(STRENGTHS) do strength
        usable = findall(pair -> pair.on.cB == strength, pairs)
        best = [usable[argmin([on_off_misfit(stats[k], target) for k in usable])] for target in targets]
        (; strength, misfits = [on_off_misfit(stats[k], target) for (k, target) in zip(best, targets)], pairs = pairs[best], stats = stats[best])
    end
    by_strength = [mean(result.misfits) for result in per_strength]
    return (; per_strength[argmin(by_strength)]..., by_strength)
end
targets = [h.target for h in hemispheres]
fits = Dict(explanation => fit(explanation, targets) for explanation in EXPLANATIONS)
swapped = fit(:dopamine, [h.swapped for h in hemispheres])

three(x) = lpad(round(x; digits = 3), 9)
println("\nMisfit (0.1 is about 10% off on average):")
println(rpad("", 16), join(lpad.([TITLES..., "swapped", "halves"], 11)), "   kD ON, OFF")
for (k, h) in enumerate(hemispheres)
    d = fits[:dopamine].pairs[k]
    println(rpad(h.name, 16), join("  " * three(value) for value in (map(explanation -> fits[explanation].misfits[k], EXPLANATIONS)..., swapped.misfits[k], h.halves)), "   $(d.on.kD), $(d.off.kD)")
end
means = (map(explanation -> mean(fits[explanation].misfits), EXPLANATIONS)..., mean(swapped.misfits), mean(filter(isfinite, [h.halves for h in hemispheres])))
println(rpad("mean", 16), join("  " * three(value) for value in means))
nearer(other) = count(fits[:dopamine].misfits .< other)
println("Of $(length(hemispheres)) hemispheres, dopamine is nearer than less drive in $(nearer(fits[:less_drive].misfits)), than more drive in ",
        "$(nearer(fits[:more_drive].misfits)), and than its own swapped fit in $(nearer(swapped.misfits))")
println("\nMean misfit by strength of the loop, cB (the first does not reach cortex):")
println(rpad("", 16), join(lpad.(STRENGTHS, 11)))
foreach((explanation, title) -> println(rpad(title, 16), join("  " * three(value) for value in fits[explanation].by_strength)), EXPLANATIONS, TITLES)

# --- files ---
open(joinpath(out_dir, "hemispheres.csv"), "w") do io
    titles = [string(site, "_", stat) for site in ("stn", "cortex") for stat in ON_OFF_STATS]
    println(io, "hemisphere,explanation,misfit,cB,kD_on,kD_off,drop_off,damping,background,", join(titles, ","))
    for (k, h) in enumerate(hemispheres)
        println(io, join([h.name; "recorded"; h.halves; fill("", 6); h.target], ","))
        for explanation in EXPLANATIONS
            result = fits[explanation]
            pair = result.pairs[k]
            println(io, join([h.name; explanation; result.misfits[k]; pair.on.cB; pair.on.kD; pair.off.kD; pair.off.drop; pair.on.damping; BACKGROUNDS[pair.background]; result.stats[k]], ","))
        end
    end
end

# --- figure: the change from ON to OFF of burst duration, recorded and in each fit ---
figure = Figure(size = (1200, 460), fontsize = 14)
columns = [("recorded", targets), ("dopamine", fits[:dopamine].stats), ("less drive", fits[:less_drive].stats), ("more drive", fits[:more_drive].stats)]
for (panel, (site, offset)) in enumerate((("STN", 0), ("motor cortex", 6)))
    axis = Axis(figure[1, panel]; title = site, titlealign = :left, titlefont = :regular, ylabel = panel == 1 ? "mean burst duration (ms)" : "",
                xticks = ([3c - 1.5 for c in 1:4], ["$title\nON     OFF" for (title, _) in columns]),
                topspinevisible = false, rightspinevisible = false, xgridvisible = false, ygridcolor = (:black, 0.06))
    for (c, (_, values)) in enumerate(columns)
        color = Makie.wong_colors()[c]
        for (value, target) in zip(values, targets)
            all(isfinite, target[offset .+ [1, 4]]) || continue
            lines!(axis, [3c - 2, 3c - 1], value[offset .+ [1, 4]]; color = (color, 0.45))
        end
        # only hemispheres recorded at this site, in every column
        shown = [k for k in eachindex(targets) if isfinite(targets[k][offset + 1]) && isfinite(targets[k][offset + 4])]
        isempty(shown) || scatterlines!(axis, [3c - 2, 3c - 1], [median([values[h][offset + k] for h in shown]) for k in (1, 4)]; color, linewidth = 4, markersize = 12)
    end
end
Label(figure[2, 1:2], "thin lines: hemispheres, thick: their median"; fontsize = 12, color = :gray40)
save(joinpath(out_dir, "basal_ganglia_fit.png"), figure; px_per_unit = 2)
println("\nSaved hemispheres.csv and basal_ganglia_fit.png in $out_dir")
