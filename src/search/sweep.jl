# Parameter sweep: many phenotypes sampled across the parameter bounds (or a
# box around one phenotype) with no selection, each simulated and run
# through the same burst detection as the GA. The output has the same
# layout as a GA generation (Phenotype<i>/phenotype<i>.json and
# pop_current_burst_*.txt), so scripts/runs/param_associations.py reads both.
#
#   bfit sweep [--sweep.key=value ...]

"""Ways of sampling the parameter space: Latin hypercube, uniform random, or the best of many random nodes (`screen_design`)."""
const SWEEP_DESIGNS = ("lhs", "random", "screened")

"""
    latin_hypercube(rng, n, d) -> Matrix (n × d)

A Latin hypercube sample in [0, 1]^d: each column has exactly one point in
each of the `n` equal-width bins.
"""
function latin_hypercube(rng::AbstractRNG, n::Integer, d::Integer)
    samples = Matrix{Float64}(undef, n, d)
    for j in 1:d
        # a random bin order, and a random position inside each bin
        samples[:, j] .= (randperm(rng, n) .- 1 .+ rand(rng, n)) ./ n
    end
    return samples
end

"""
    sweep_design(n, d; design = "lhs", seed = 1, center = nothing, width = 1.0,
                 vary = trues(d)) -> Matrix (n × d) of chromosomes in [0, 1]

Unit-cube samples (`"lhs"` Latin hypercube or `"random"` uniform). With a
`center` chromosome, each varied parameter is sampled in a window of
`width` (a fraction of its range) around the centre, moved to stay inside
the bounds; parameters with `vary[j] == false` are held at the centre.
"""
function sweep_design(n::Integer, d::Integer; design::AbstractString = "lhs", seed::Integer = 1,
                      center = nothing, width::Real = 1.0, vary::AbstractVector{Bool} = trues(d))
    rng = Xoshiro(hash((seed, "sweep design")))
    unit_samples = design == "lhs"    ? latin_hypercube(rng, n, d) :
                   design == "random" ? rand(rng, n, d) :
                   throw(ArgumentError("unknown sweep design \"$design\"; use one of $SWEEP_DESIGNS"))
    center === nothing && return unit_samples
    length(center) == d || throw(ArgumentError("centre has $(length(center)) values, expected $d"))
    chromosomes = similar(unit_samples)
    for j in 1:d
        if vary[j]
            window_start = clamp(center[j] - width / 2, 0.0, 1.0 - width)
            chromosomes[:, j] .= window_start .+ width .* unit_samples[:, j]
        else
            chromosomes[:, j] .= center[j]
        end
    end
    return chromosomes
end

"""The genes of the phenotype in the middle of a sweep: a phenotype file, or the best one of a run or `Gen<g>` folder."""
function sweep_center(path::AbstractString)
    params, file = load_phenotype_parameters(path)
    has_third_population(params) && length(param_order()) < length(ALL_PARAMS) &&
        throw(ArgumentError("$file has a third population: add --genotype.populations=3"))
    log_info("Sweep around $file")
    return chromosome_from_json(file, dirname(file))
end

"""
    sweep_settings_from_config(cfg; project_root) -> NamedTuple

Sweep settings from `[sweep]`. `num_trials` and `trial_duration_ms` of 0
fall back to `[ga] num_trials` and `[solver] trial_duration_ms`.
"""
function sweep_settings_from_config(cfg::AbstractDict; project_root::AbstractString)
    sweep = cfg["sweep"]
    num_trials = sweep["num_trials"] > 0 ? sweep["num_trials"] : cfg["ga"]["num_trials"]
    trial_duration = sweep["trial_duration_ms"] > 0 ? sweep["trial_duration_ms"] :
                     cfg["solver"]["trial_duration_ms"]
    # The GA's solver settings with the sweep's trial count and length.
    solver_cfg = deepcopy(cfg)
    solver_cfg["ga"]["num_trials"] = num_trials
    solver_cfg["solver"]["trial_duration_ms"] = trial_duration

    out_dir = path_in_project(project_root, sweep["out_dir"])
    center = isempty(sweep["center"]) ? nothing : sweep_center(path_in_project(project_root, sweep["center"]))
    not_fitted = setdiff(Symbol.(sweep["vary"]), fitted_params())
    isempty(not_fitted) || throw(ArgumentError("sweep.vary: $(join(not_fitted, ", ")) cannot vary in a node with " *
        "$(POPULATIONS[]) populations and genotype.gap_junctions = \"$(cfg["genotype"]["gap_junctions"])\"" *
        (POPULATIONS[] == 3 ? ", genotype.slow_inputs = \"$(cfg["genotype"]["slow_inputs"])\"" : "")))
    vary = isempty(sweep["vary"]) ? trues(length(fitted_params())) :
           [string(name) in sweep["vary"] for name in fitted_params()]
    any(vary) || throw(ArgumentError("sweep.vary names none of the parameters"))
    !all(vary) && center === nothing &&
        throw(ArgumentError("sweep.vary holds some parameters fixed: give sweep.center to fix them at"))
    return (
        n_samples = sweep["n_samples"], n_screen = sweep["n_screen"], design = sweep["design"], seed = sweep["seed"],
        common_noise = sweep["common_noise"], concurrent = sweep["concurrent"],
        center, width = sweep["width"], vary, out_dir,
        solver_parameters = solver_parameters_from_config(solver_cfg),
        sampling_rate = cfg["solver"]["sampling_rate"],
        meg_data_dir = meg_reference_dir(project_root, cfg),
        # the screen can tell burst amplitude from the spectrum if it is measured as AMPLITUDE_PER_ROOT_SHARE was
        screen_amplitude = cfg["bursts"]["method"] == "threshold" && cfg["solver"]["output_band"] == [1.0, 48.0],
    )
end

"""
    load_or_make_design(settings) -> Matrix

The sweep's design, saved as `design.csv` (chromosomes, one row per
phenotype) the first time and read back on later runs, so a stopped sweep
carries on with the same samples. A saved design made with different
settings is an error rather than silently mixed.
"""
function load_or_make_design(settings)
    path = joinpath(settings.out_dir, "design.csv")
    center_id = settings.center === nothing ? "none" : hash(settings.center)
    settings_line = "n_samples=$(settings.n_samples) design=$(settings.design) seed=$(settings.seed) " *
                    "width=$(settings.width) center=$center_id vary=$(hash(settings.vary))" *
                    (settings.design == "screened" ? " n_screen=$(settings.n_screen)" : "")
    if isfile(path)
        lines = readlines(path)
        saved_settings = replace(lines[1], "# " => "")
        saved_settings == settings_line || throw(ArgumentError(
            "$(settings.out_dir) holds a sweep with other settings ($saved_settings); " *
            "use a new --sweep.out_dir or delete that folder"))
        return readdlm(IOBuffer(join(lines[3:end], "\n")), ',', Float64)
    end
    screened = settings.design == "screened"
    design = sweep_design(screened ? settings.n_screen : settings.n_samples, length(fitted_params());
                          design = screened ? "random" : settings.design, seed = settings.seed, center = settings.center,
                          width = settings.width, vary = settings.vary)
    if screened
        # every node starts with the same gates, so that the sweep compares the nodes and not their luck with the gate
        gate_genes = findall(is_gate_param, fitted_params())
        design[:, gate_genes] .= [encode_param(name, start_value(name)) for name in fitted_params()[gate_genes]]'
        thalamus_genes = findall(is_thalamus_param, fitted_params())        # and with the same thalamic input
        design[:, thalamus_genes] .= [encode_param(name, start_strength(name)) for name in fitted_params()[thalamus_genes]]'
        design = screen_design(design, settings.n_samples; targets = shape_targets(settings.meg_data_dir; amplitude = settings.screen_amplitude))
    end
    mkpath(settings.out_dir)
    open(path, "w") do io
        println(io, "# ", settings_line)
        println(io, join(fitted_params(), ","))
        writedlm(io, design, ',')
    end
    return design
end

"""
    screen_design(chromosomes, n; options = fitness_options, targets = [], io = stdout) -> Matrix

The `n` rows of `chromosomes` (one node each) with the lowest sum of the fitness terms
that need no simulation: near-Hopf (`near_hopf_of`) and firing rates (`rates_penalty_of`),
each times its weight, and with `targets` (`shape_targets`) how broad the node's beta is and, if the targets have it, how large its bursts (`shape_penalty`). Best first; nodes that tie keep their (random) order.
"""
function screen_design(chromosomes::AbstractMatrix, n::Integer; options = fitness_options, targets = [], io::IO = stdout)
    near_hopf_weight, rates_weight = get(options, :near_hopf_weight, 0.0), get(options, :rates_weight, 0.0)
    near_hopf_weight > 0 || rates_weight > 0 || !isempty(targets) || throw(ArgumentError(
        "a screened sweep ranks nodes by the near-Hopf, firing-rate and beta-spread terms: set fitness.near_hopf_weight or " *
        "fitness.rates_weight above 0, or add beta_spread to fitness.stats"))
    asked = join([name for (name, on) in ("near-Hopf" => near_hopf_weight > 0, "beta-spread" => !isempty(targets),
                                           "burst-amplitude" => !isempty(targets) && haskey(first(targets), :amplitude),
                                           "firing-rate" => rates_weight > 0) if on], ", ", " and ")
    start_time = time()
    penalties = zeros(size(chromosomes, 1))
    n_done = Threads.Atomic{Int}(0)
    Threads.@threads :dynamic for i in axes(chromosomes, 1)
        phenotype = from_chromosome_phenotype(chromosomes[i, :], 0)
        penalties[i] = near_hopf_weight * near_hopf_of(phenotype; options) + rates_weight * rates_penalty_of(phenotype; options) +
                       shape_penalty(phenotype.params, targets; options)
        progress_step!()
        done = Threads.atomic_add!(n_done, 1) + 1
        print_progress_tenths(io, done - 1, done, length(penalties))
    end
    best = sortperm(penalties)[1:min(n, end)]
    println(io, "Screened $(length(penalties)) nodes without simulating in $(fmt_duration(time() - start_time)): ",
            "$(count(==(0), penalties)) meet the $asked targets exactly; ",
            "of the $(length(best)) kept, the worst penalty is $(fmt(penalties[best[end]]))")
    return chromosomes[best, :]
end

"""Noise seed of sweep phenotype `i`: shared by all (common random numbers) or its own."""
sweep_seed(settings, i) = settings.common_noise ? hash((settings.seed, "sweep noise")) :
                                                  hash((settings.seed, "sweep noise", i))

"""
What a sweep measures about a node's rhythm, next to its bursts:

- `peak_frequency`: where the spectrum of the output above 8 Hz is highest (Hz): 8 if it only
  falls from there, so a node without a rhythm;
- `beta_share`: `beta_rhythm_share`, near 1 when the main rhythm is beta, near 0 when it is faster;
- `decay_rate`: how fast its slowest oscillation dies away without noise (per second, `leading_mode`):
  near 0 is the onset of a rhythm of its own, below 0 past it.
"""
const RHYTHM_MEASURES = (:peak_frequency, :beta_share, :decay_rate)

"""
    rhythm_measures(params, signals, fs) -> NamedTuple of RHYTHM_MEASURES

`signals` is trials × time at `fs` Hz, before the output filter, so that rhythms above it count.
"""
function rhythm_measures(params, signals::AbstractMatrix, fs::Real)
    beta = get(fitness_options, :e_beta_band, (13.0, 30.0))
    window = min(size(signals, 2), round(Int, 2 * fs))
    spectra = [welch_pgram(trial .- mean(trial), window, window ÷ 2; fs) for trial in eachrow(signals)]
    frequencies = freq(first(spectra))
    spectrum = mean(power.(spectra))
    above_8 = findall(>=(8), frequencies)
    modes = filter(!isnothing, [leading_mode(params, point) for point in find_fixed_points(params)])
    return (peak_frequency = frequencies[above_8[argmax(spectrum[above_8])]],
            beta_share = mean(beta_rhythm_share(trial, fs, beta) for trial in eachrow(signals)),
            decay_rate = isempty(modes) ? NaN : minimum(mode.decay_rate for mode in modes))
end

"""NaN for each rhythm measure (for phenotypes that blew up)."""
no_rhythm() = NamedTuple{RHYTHM_MEASURES}((NaN, NaN, NaN))

"""A NaN for every burst statistic (for phenotypes that produced none)."""
no_burst_stats() = NamedTuple{keys(BURST_STAT_SUFFIXES)}(ntuple(_ -> NaN, length(BURST_STAT_SUFFIXES)))

"""
    sweep_phenotype(phenotype, phenotype_dir, settings; seed) -> NamedTuple

Simulate one phenotype and compute its burst statistics (written to
`phenotype_dir` as in the GA). Returns `status` ("ok", "blew_up", "no_bursts" or
"bursts_failed"), the mean of each statistic over trials, its `rhythm_measures`, the number of trials
with bursts, and the fitness against the MEG data when it can be computed.
"""
function sweep_phenotype(phenotype::Phenotype, phenotype_dir::AbstractString, settings; seed)
    solver = settings.solver_parameters
    mkpath(phenotype_dir)
    signals, e_beta = simulate_unfiltered_trials(phenotype, solver, 1:solver.num_trials; seed)
    write_e_beta(phenotype_dir, e_beta)
    write_near_hopf(phenotype_dir, near_hopf_of(phenotype))
    write_rates_penalty(phenotype_dir, rates_penalty_of(phenotype))
    n_blown_up = count(trial -> !all(isfinite, trial), eachrow(signals))
    n_blown_up > 0 && return (status = "blew_up", means = no_burst_stats(), rhythm = no_rhythm(), n_valid = 0, fitness = NaN,
                              msg = "$n_blown_up/$(solver.num_trials) trials blew up")
    rhythm = rhythm_measures(phenotype.params, signals, settings.sampling_rate)
    filter_output!(signals, settings.sampling_rate)
    stats = try
        save_phenotype_bursts(phenotype_dir, signals, settings.sampling_rate, burst_options)
    catch e
        log_info("$(phenotype_dir): burst detection FAILED: $(sprint(showerror, e))")
        return (status = "bursts_failed", means = no_burst_stats(), rhythm, n_valid = 0, fitness = NaN,
                msg = first(sprint(showerror, e), 120))
    end
    finite_mean(values) = (finite = filter(isfinite, values); isempty(finite) ? NaN : mean(finite))
    means = NamedTuple{keys(BURST_STAT_SUFFIXES)}(
        map(name -> finite_mean(getproperty(stats, name)), keys(BURST_STAT_SUFFIXES)))
    n_valid = count(isfinite, stats.duration)
    n_valid == 0 && return (status = "no_bursts", means, rhythm, n_valid, fitness = NaN, msg = "")
    fitness = try
        fitness_total(fitness_terms(settings.meg_data_dir, phenotype_dir; fitness_options...))
    catch
        NaN
    end
    return (status = "ok", means, rhythm, n_valid, fitness, msg = "")
end

"""Save a sweep phenotype as JSON, with its sweep index and outcome."""
function save_sweep_json(phenotype::Phenotype, path::AbstractString, result, i)
    data = phenotype_to_json(phenotype)
    data["sweep_index"] = i
    data["status"] = result.status
    data["n_valid_trials"] = result.n_valid
    data["message"] = result.msg
    for (name, value) in pairs(result.rhythm)
        data[string(name)] = isfinite(value) ? value : nothing     # JSON has no NaN
    end
    open(io -> JSON3.pretty(io, data), path, "w")
end

"""
    run_sweep!(settings; io = stdout) -> path of sweep_results.csv

Evaluate every phenotype of the design that has no `phenotype<i>.json` yet
(so a stopped sweep resumes where it left off). `settings.concurrent`
phenotypes run at once (0: about one per `num_trials` threads), each with
its trials on threads too. A row per phenotype goes to `sweep_results.csv`
and the terminal.
"""
function run_sweep!(settings; io::IO = stdout)
    design = load_or_make_design(settings)
    n = size(design, 1)
    solver = settings.solver_parameters
    out_dir = settings.out_dir
    todo = [i for i in 1:n if !isfile(joinpath(out_dir, "Phenotype$i", "phenotype$i.json"))]
    enter_stage!(SEARCH_PROGRESS[], 2; done = n - length(todo))        # in a search, the screen is done now
    n_concurrent = settings.concurrent > 0 ? settings.concurrent :
                   max(1, Threads.nthreads() ÷ solver.num_trials)
    around = settings.center === nothing ? "" : ", around a centre, width $(settings.width)"
    println(io, "Parameter sweep  ·  $n phenotypes ($(settings.design)$around)  ·  ",
            "$(solver.num_trials) trials × $(fmt(trial_seconds(solver))) s  ·  ",
            "$(n - length(todo)) done, $(length(todo)) to go")
    println(io, "$(Threads.nthreads()) threads, $n_concurrent phenotype$(n_concurrent == 1 ? "" : "s") ",
            "at a time  ·  output $out_dir")
    println(io, lpad("#", 7), "  ", rpad("status", 10), lpad("dur", 8), lpad("pow", 8),
            lpad("rate", 8), lpad("Hz", 7), lpad("valid", 7), lpad("fitness", 9), lpad("time", 8), lpad("ETA", 9))
    flush(io)

    csv = joinpath(out_dir, "sweep_results.csv")
    stat_names = keys(BURST_STAT_SUFFIXES)
    if !isfile(csv)
        header = ["index", "status", "n_valid", "fitness", string.(stat_names)..., string.(RHYTHM_MEASURES)..., string.(param_order())...]
        open(file -> println(file, join(header, ",")), csv, "w")
    end

    output_lock = ReentrantLock()   # one phenotype writes its results at a time
    n_done = Threads.Atomic{Int}(0)
    start_time = time()
    queue = Channel{Int}(length(todo))
    foreach(i -> put!(queue, i), todo)
    close(queue)
    workers = map(1:min(n_concurrent, max(length(todo), 1))) do _
        Threads.@spawn for i in queue
            phenotype_start = time()
            phenotype = from_chromosome_phenotype(design[i, :], 0)
            phenotype_dir = joinpath(out_dir, "Phenotype$i")
            result = try
                sweep_phenotype(phenotype, phenotype_dir, settings; seed = sweep_seed(settings, i))
            catch e
                log_info("Sweep phenotype $i FAILED: $(sprint(showerror, e))")
                (status = "error", means = no_burst_stats(), rhythm = no_rhythm(), n_valid = 0, fitness = NaN,
                 msg = first(sprint(showerror, e), 120))
            end
            isfinite(result.fitness) && push!(phenotype.fitness_history, result.fitness)
            done = Threads.atomic_add!(n_done, 1) + 1
            lock(output_lock) do
                save_sweep_json(phenotype, joinpath(phenotype_dir, "phenotype$i.json"), result, i)
                open(csv, "a") do file
                    println(file, join(Any[i, result.status, result.n_valid, result.fitness,
                                           values(result.means)..., values(result.rhythm)..., phenotype.param_vec...], ","))
                end
                elapsed = time() - start_time
                eta = fmt_duration(elapsed / done * (length(todo) - done))
                means = result.means
                println(io, lpad(i, 7), "  ", rpad(result.status, 10), lpad(fmt(means.duration), 8),
                        lpad(fmt(means.power), 8), lpad(fmt(means.num_bursts), 8),
                        lpad(fmt(result.rhythm.peak_frequency), 7),
                        lpad("$(result.n_valid)/$(solver.num_trials)", 7), lpad(fmt(result.fitness), 9),
                        lpad(fmt_duration(time() - phenotype_start), 8), lpad(eta, 9))
                flush(io)
                log_info("Sweep $done/$(length(todo)) Phenotype$i: $(result.status) $(result.msg)")
                progress_step!()
                print_progress_tenths(io, done - 1, done, length(todo))
            end
        end
    end
    foreach(wait, workers)
    println(io, "Sweep finished: $(n_done[]) phenotypes in $(fmt_duration(time() - start_time)). ",
            "Analyse with: bfit param_interactions $out_dir")
    return csv
end
