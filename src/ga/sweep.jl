# Parameter sweep: many phenotypes sampled across the parameter bounds (or a
# box around one phenotype) with no selection, each simulated and run
# through the same HMM burst pipeline as the GA. The output has the same
# layout as a GA generation (Phenotype<i>/phenotype<i>.json and
# pop_current_burst_*.txt), so scripts/param_associations.py reads both.
#
#   julia --project=. -t auto sweep.jl [--sweep.key=value ...]

"""Ways of sampling the parameter space: Latin hypercube or uniform random."""
const SWEEP_DESIGNS = ("lhs", "random")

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

    out_dir = isabspath(sweep["out_dir"]) ? sweep["out_dir"] : joinpath(project_root, sweep["out_dir"])
    center = isempty(sweep["center"]) ? nothing : sweep_center(sweep["center"], project_root)
    vary = isempty(sweep["vary"]) ? trues(length(GA_PARAM_ORDER)) :
           [string(name) in sweep["vary"] for name in GA_PARAM_ORDER]
    any(vary) || throw(ArgumentError("sweep.vary names none of the parameters"))
    !all(vary) && center === nothing &&
        throw(ArgumentError("sweep.vary holds some parameters fixed: give sweep.center to fix them at"))
    return (
        n_samples = sweep["n_samples"], design = sweep["design"], seed = sweep["seed"],
        common_noise = sweep["common_noise"], concurrent = sweep["concurrent"],
        center, width = sweep["width"], vary, out_dir,
        solver_parameters = solver_parameters_from_config(solver_cfg),
        sampling_rate = cfg["solver"]["sampling_rate"],
        meg_data_dir = joinpath(project_root, "meg_data"),
    )
end

"""Chromosome of the phenotype saved in a `phenotype<i>.json` file (path relative to the project)."""
function sweep_center(path::AbstractString, project_root::AbstractString)
    full_path = isabspath(path) ? path : joinpath(project_root, path)
    isfile(full_path) || throw(ArgumentError("sweep.center: no file $full_path"))
    return Float64.(JSON3.read(read(full_path, String)).chromosome)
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
                    "width=$(settings.width) center=$center_id vary=$(hash(settings.vary))"
    if isfile(path)
        lines = readlines(path)
        saved_settings = replace(lines[1], "# " => "")
        saved_settings == settings_line || throw(ArgumentError(
            "$(settings.out_dir) holds a sweep with other settings ($saved_settings); " *
            "use a new --sweep.out_dir or delete that folder"))
        return readdlm(IOBuffer(join(lines[3:end], "\n")), ',', Float64)
    end
    design = sweep_design(settings.n_samples, length(GA_PARAM_ORDER); design = settings.design,
                          seed = settings.seed, center = settings.center,
                          width = settings.width, vary = settings.vary)
    mkpath(settings.out_dir)
    open(path, "w") do io
        println(io, "# ", settings_line)
        println(io, join(GA_PARAM_ORDER, ","))
        writedlm(io, design, ',')
    end
    return design
end

"""Noise seed of sweep phenotype `i`: shared by all (common random numbers) or its own."""
sweep_seed(settings, i) = settings.common_noise ? hash((settings.seed, "sweep noise")) :
                                                  hash((settings.seed, "sweep noise", i))

"""A NaN for every burst statistic (for phenotypes that produced none)."""
no_burst_stats() = NamedTuple{keys(BURST_STAT_SUFFIXES)}(ntuple(_ -> NaN, length(BURST_STAT_SUFFIXES)))

"""
    sweep_phenotype(ph, ph_dir, settings; seed) -> NamedTuple

Simulate one phenotype and compute its burst statistics (written to
`ph_dir` as in the GA). Returns `status` ("ok", "blew_up", "no_bursts" or
"hmm_failed"), the mean of each statistic over trials, the number of trials
with bursts, and the fitness against the MEG data when it can be computed.
"""
function sweep_phenotype(ph::Phenotype, ph_dir::AbstractString, settings; seed)
    sp = settings.solver_parameters
    mkpath(ph_dir)
    signals = monte_carlo_loop(ph, sp.dt, sp.time_range, sp.time_span, sp.num_trials; seed)
    n_blown_up = count(trial -> !all(isfinite, trial), eachrow(signals))
    n_blown_up > 0 && return (status = "blew_up", means = no_burst_stats(), n_valid = 0, fitness = NaN,
                              msg = "$n_blown_up/$(sp.num_trials) trials blew up")
    stats = try
        run_hmm_on_phenotype(ph_dir, signals, settings.sampling_rate; hmm_options...)
    catch e
        log_info("$(ph_dir): HMM FAILED: $(sprint(showerror, e))")
        return (status = "hmm_failed", means = no_burst_stats(), n_valid = 0, fitness = NaN,
                msg = first(sprint(showerror, e), 120))
    end
    finite_mean(values) = (finite = filter(isfinite, values); isempty(finite) ? NaN : mean(finite))
    means = NamedTuple{keys(BURST_STAT_SUFFIXES)}(
        map(name -> finite_mean(getproperty(stats, name)), keys(BURST_STAT_SUFFIXES)))
    n_valid = count(isfinite, stats.duration)
    n_valid == 0 && return (status = "no_bursts", means, n_valid, fitness = NaN, msg = "")
    fitness = try
        sum(fitness_terms(settings.meg_data_dir, ph_dir; fitness_options...))
    catch
        NaN
    end
    return (status = "ok", means, n_valid, fitness, msg = "")
end

"""Save a sweep phenotype as JSON, with its sweep index and outcome."""
function save_sweep_json(ph::Phenotype, path::AbstractString, result, i)
    data = phenotype_to_json(ph)
    data["sweep_index"] = i
    data["status"] = result.status
    data["n_valid_trials"] = result.n_valid
    data["message"] = result.msg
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
    sp = settings.solver_parameters
    out_dir = settings.out_dir
    todo = [i for i in 1:n if !isfile(joinpath(out_dir, "Phenotype$i", "phenotype$i.json"))]
    n_concurrent = settings.concurrent > 0 ? settings.concurrent :
                   max(1, Threads.nthreads() ÷ sp.num_trials)
    around = settings.center === nothing ? "" : ", around a centre, width $(settings.width)"
    println(io, "Parameter sweep  ·  $n phenotypes ($(settings.design)$around)  ·  ",
            "$(sp.num_trials) trials × $(fmt(trial_seconds(sp))) s  ·  ",
            "$(n - length(todo)) done, $(length(todo)) to go")
    println(io, "$(Threads.nthreads()) threads, $n_concurrent phenotype$(n_concurrent == 1 ? "" : "s") ",
            "at a time  ·  output $out_dir")
    println(io, lpad("#", 7), "  ", rpad("status", 10), lpad("dur", 8), lpad("pow", 8),
            lpad("rate", 8), lpad("valid", 7), lpad("fitness", 9), lpad("time", 8), lpad("ETA", 9))
    flush(io)

    csv = joinpath(out_dir, "sweep_results.csv")
    stat_names = keys(BURST_STAT_SUFFIXES)
    if !isfile(csv)
        header = ["index", "status", "n_valid", "fitness", string.(stat_names)..., string.(GA_PARAM_ORDER)...]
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
            ph = from_chromosome_phenotype(design[i, :], 0)
            ph_dir = joinpath(out_dir, "Phenotype$i")
            result = try
                sweep_phenotype(ph, ph_dir, settings; seed = sweep_seed(settings, i))
            catch e
                log_info("Sweep phenotype $i FAILED: $(sprint(showerror, e))")
                (status = "error", means = no_burst_stats(), n_valid = 0, fitness = NaN,
                 msg = first(sprint(showerror, e), 120))
            end
            isfinite(result.fitness) && push!(ph.fitness_history, result.fitness)
            done = Threads.atomic_add!(n_done, 1) + 1
            lock(output_lock) do
                save_sweep_json(ph, joinpath(ph_dir, "phenotype$i.json"), result, i)
                open(csv, "a") do file
                    println(file, join(Any[i, result.status, result.n_valid, result.fitness,
                                           values(result.means)..., ph.param_vec...], ","))
                end
                elapsed = time() - start_time
                eta = fmt_duration(elapsed / done * (length(todo) - done))
                means = result.means
                println(io, lpad(i, 7), "  ", rpad(result.status, 10), lpad(fmt(means.duration), 8),
                        lpad(fmt(means.power), 8), lpad(fmt(means.num_bursts), 8),
                        lpad("$(result.n_valid)/$(sp.num_trials)", 7), lpad(fmt(result.fitness), 9),
                        lpad(fmt_duration(time() - phenotype_start), 8), lpad(eta, 9))
                flush(io)
                log_info("Sweep $done/$(length(todo)) Phenotype$i: $(result.status) $(result.msg)")
            end
        end
    end
    foreach(wait, workers)
    println(io, "Sweep finished: $(n_done[]) phenotypes in $(fmt_duration(time() - start_time)). ",
            "Analyse with: python scripts/param_associations.py $out_dir")
    return csv
end
