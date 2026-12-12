# Parameter sweep: many phenotypes sampled across the parameter bounds (or a
# box around one phenotype) with no selection, each simulated and run
# through the same HMM burst pipeline as the GA. The output has the same
# layout as a GA generation (Phenotype<i>/phenotype<i>.json and
# pop_current_burst_*.txt), so scripts/param_associations.py reads both.
#
#   julia --project=. -t auto sweep.jl [--sweep.key=value ...]

const SWEEP_DESIGNS = ("lhs", "random")

"""
    latin_hypercube(rng, n, d) -> Matrix (n × d)

A Latin hypercube sample in [0, 1]^d: each column has exactly one point in
each of the `n` equal-width bins.
"""
function latin_hypercube(rng::AbstractRNG, n::Integer, d::Integer)
    X = Matrix{Float64}(undef, n, d)
    for j in 1:d
        X[:, j] .= (randperm(rng, n) .- 1 .+ rand(rng, n)) ./ n
    end
    return X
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
    U = design == "lhs"    ? latin_hypercube(rng, n, d) :
        design == "random" ? rand(rng, n, d) :
        throw(ArgumentError("unknown sweep design \"$design\"; use one of $SWEEP_DESIGNS"))
    center === nothing && return U
    length(center) == d || throw(ArgumentError("centre has $(length(center)) values, expected $d"))
    X = similar(U)
    for j in 1:d
        if vary[j]
            lo = clamp(center[j] - width / 2, 0.0, 1.0 - width)
            X[:, j] .= lo .+ width .* U[:, j]
        else
            X[:, j] .= center[j]
        end
    end
    return X
end

"""
    sweep_settings_from_config(cfg; project_root) -> NamedTuple

Sweep settings from `[sweep]`. `num_trials` and `trial_duration_ms` of 0
fall back to `[ga] num_trials` and `[solver] trial_duration_ms`.
"""
function sweep_settings_from_config(cfg::AbstractDict; project_root::AbstractString)
    w = cfg["sweep"]
    ntr = w["num_trials"] > 0 ? w["num_trials"] : cfg["ga"]["num_trials"]
    dur = w["trial_duration_ms"] > 0 ? w["trial_duration_ms"] : cfg["solver"]["trial_duration_ms"]
    c = deepcopy(cfg)
    c["ga"]["num_trials"] = ntr
    c["solver"]["trial_duration_ms"] = dur
    out_dir = isabspath(w["out_dir"]) ? w["out_dir"] : joinpath(project_root, w["out_dir"])
    center = isempty(w["center"]) ? nothing : sweep_center(w["center"], project_root)
    vary = isempty(w["vary"]) ? trues(length(GA_PARAM_ORDER)) :
           [string(k) in w["vary"] for k in GA_PARAM_ORDER]
    any(vary) || throw(ArgumentError("sweep.vary names none of the parameters"))
    !all(vary) && center === nothing &&
        throw(ArgumentError("sweep.vary holds some parameters fixed: give sweep.center to fix them at"))
    return (
        n_samples = w["n_samples"], design = w["design"], seed = w["seed"],
        common_noise = w["common_noise"], concurrent = w["concurrent"],
        center, width = w["width"], vary, out_dir,
        solver_parameters = solver_parameters_from_config(c),
        sampling_rate = cfg["solver"]["sampling_rate"],
        meg_data_dir = joinpath(project_root, "meg_data"),
    )
end

"""Chromosome of the phenotype saved in a `phenotype<i>.json` file (path relative to the project)."""
function sweep_center(path::AbstractString, project_root::AbstractString)
    p = isabspath(path) ? path : joinpath(project_root, path)
    isfile(p) || throw(ArgumentError("sweep.center: no file $p"))
    return Float64.(JSON3.read(read(p, String)).chromosome)
end

"""
    load_or_make_design(s) -> Matrix

The sweep's design, saved as `design.csv` (chromosomes, one row per
phenotype) the first time and read back on later runs, so a stopped sweep
carries on with the same samples. A saved design made with different
settings is an error rather than silently mixed.
"""
function load_or_make_design(s)
    d = length(GA_PARAM_ORDER)
    path = joinpath(s.out_dir, "design.csv")
    key = "n_samples=$(s.n_samples) design=$(s.design) seed=$(s.seed) width=$(s.width) " *
          "center=$(s.center === nothing ? "none" : hash(s.center)) vary=$(hash(s.vary))"
    if isfile(path)
        lines = readlines(path)
        saved = replace(lines[1], "# " => "")
        saved == key || throw(ArgumentError(
            "$(s.out_dir) holds a sweep with other settings ($saved); " *
            "use a new --sweep.out_dir or delete that folder"))
        return readdlm(IOBuffer(join(lines[3:end], "\n")), ',', Float64)
    end
    X = sweep_design(s.n_samples, d; design = s.design, seed = s.seed, center = s.center,
                     width = s.width, vary = s.vary)
    mkpath(s.out_dir)
    open(path, "w") do io
        println(io, "# ", key)
        println(io, join(GA_PARAM_ORDER, ","))
        writedlm(io, X, ',')
    end
    return X
end

"""Noise seed of sweep phenotype `i`: shared by all (common random numbers) or its own."""
sweep_seed(s, i) = s.common_noise ? hash((s.seed, "sweep noise")) : hash((s.seed, "sweep noise", i))

"""
    sweep_phenotype(ph, ph_dir, s; seed) -> NamedTuple

Simulate one phenotype and compute its burst statistics (written to
`ph_dir` as in the GA). Returns `status` ("ok", "blew_up", "no_bursts" or
"hmm_failed"), the mean of each statistic over trials, the number of trials
with bursts, and the fitness against the MEG data when it can be computed.
"""
function sweep_phenotype(ph::Phenotype, ph_dir::AbstractString, s; seed)
    sp = s.solver_parameters
    mkpath(ph_dir)
    nan = NamedTuple{keys(BURST_STAT_SUFFIXES)}(ntuple(_ -> NaN, length(BURST_STAT_SUFFIXES)))
    X = monte_carlo_loop(ph, sp.dt, sp.time_range, sp.time_span, sp.num_trials; seed)
    nbad = count(r -> !all(isfinite, r), eachrow(X))
    nbad > 0 && return (status = "blew_up", means = nan, n_valid = 0, fitness = NaN,
                        msg = "$nbad/$(sp.num_trials) trials blew up")
    stats = try
        run_hmm_on_phenotype(ph_dir, X, s.sampling_rate; hmm_options...)
    catch e
        log_info("$(ph_dir): HMM FAILED: $(sprint(showerror, e))")
        return (status = "hmm_failed", means = nan, n_valid = 0, fitness = NaN,
                msg = first(sprint(showerror, e), 120))
    end
    means = map(k -> (v = filter(isfinite, getproperty(stats, k)); isempty(v) ? NaN : mean(v)),
                keys(BURST_STAT_SUFFIXES))
    means = NamedTuple{keys(BURST_STAT_SUFFIXES)}(means)
    n_valid = count(isfinite, stats.duration)
    n_valid == 0 && return (status = "no_bursts", means, n_valid, fitness = NaN, msg = "")
    fitness = try
        sum(fitness_terms(s.meg_data_dir, ph_dir; fitness_options...))
    catch
        NaN
    end
    return (status = "ok", means, n_valid, fitness, msg = "")
end

function save_sweep_json(ph::Phenotype, path::AbstractString, r, i)
    data = phenotype_to_json(ph)
    data["sweep_index"] = i
    data["status"] = r.status
    data["n_valid_trials"] = r.n_valid
    data["message"] = r.msg
    open(io -> JSON3.pretty(io, data), path, "w")
end

"""
    run_sweep!(s; io = stdout) -> path of sweep_results.csv

Evaluate every phenotype of the design that has no `phenotype<i>.json` yet
(so a stopped sweep resumes where it left off). `s.concurrent` phenotypes run
at once (0: about one per `num_trials` threads), each with its trials on
threads too. A row per phenotype goes to `sweep_results.csv` and the
terminal.
"""
function run_sweep!(s; io::IO = stdout)
    X = load_or_make_design(s)
    n = size(X, 1)
    sp = s.solver_parameters
    todo = [i for i in 1:n if !isfile(joinpath(s.out_dir, "Phenotype$i", "phenotype$i.json"))]
    nconc = s.concurrent > 0 ? s.concurrent : max(1, Threads.nthreads() ÷ sp.num_trials)
    dur = round(length(sp.time_range) * (sp.time_range[2] - sp.time_range[1]) / 1000; digits = 1)
    println(io, "Parameter sweep  ·  $n phenotypes ($(s.design)$(s.center === nothing ? "" : ", around a centre, width $(s.width)"))  ·  ",
            "$(sp.num_trials) trials × $(fmt(dur)) s  ·  $(n - length(todo)) done, $(length(todo)) to go")
    println(io, "$(Threads.nthreads()) threads, $nconc phenotype$(nconc == 1 ? "" : "s") at a time  ·  output $(s.out_dir)")
    println(io, lpad("#", 7), "  ", rpad("status", 10), lpad("dur", 8), lpad("pow", 8),
            lpad("rate", 8), lpad("valid", 7), lpad("fitness", 9), lpad("time", 8), lpad("ETA", 9))
    flush(io)
    csv = joinpath(s.out_dir, "sweep_results.csv")
    statnames = keys(BURST_STAT_SUFFIXES)
    isfile(csv) || open(io2 -> println(io2, join(["index", "status", "n_valid", "fitness",
                                                   string.(statnames)..., string.(GA_PARAM_ORDER)...], ",")),
                        csv, "w")
    lk = ReentrantLock()
    ndone = Threads.Atomic{Int}(0)
    t0 = time()
    queue = Channel{Int}(length(todo))
    foreach(i -> put!(queue, i), todo); close(queue)
    workers = map(1:min(nconc, max(length(todo), 1))) do _
        Threads.@spawn for i in queue
            t1 = time()
            ph = from_chromosome_phenotype(X[i, :], 0)
            ph_dir = joinpath(s.out_dir, "Phenotype$i")
            r = try
                sweep_phenotype(ph, ph_dir, s; seed = sweep_seed(s, i))
            catch e
                log_info("Sweep phenotype $i FAILED: $(sprint(showerror, e))")
                nan = NamedTuple{statnames}(ntuple(_ -> NaN, length(statnames)))
                (status = "error", means = nan, n_valid = 0, fitness = NaN, msg = first(sprint(showerror, e), 120))
            end
            isfinite(r.fitness) && push!(ph.fitness_history, r.fitness)
            k = Threads.atomic_add!(ndone, 1) + 1
            lock(lk) do
                save_sweep_json(ph, joinpath(ph_dir, "phenotype$i.json"), r, i)
                open(csv, "a") do f
                    println(f, join(Any[i, r.status, r.n_valid, r.fitness, values(r.means)..., ph.param_vec...], ","))
                end
                el = time() - t0
                eta = fmt_duration(el / k * (length(todo) - k))
                m = r.means
                println(io, lpad(i, 7), "  ", rpad(r.status, 10), lpad(fmt(m.duration), 8),
                        lpad(fmt(m.power), 8), lpad(fmt(m.num_bursts), 8),
                        lpad("$(r.n_valid)/$(sp.num_trials)", 7), lpad(fmt(r.fitness), 9),
                        lpad(fmt_duration(time() - t1), 8), lpad(eta, 9))
                flush(io)
                log_info("Sweep $k/$(length(todo)) Phenotype$i: $(r.status) $(r.msg)")
            end
        end
    end
    foreach(wait, workers)
    println(io, "Sweep finished: $(ndone[]) phenotypes in $(fmt_duration(time() - t0)). ",
            "Analyse with: python scripts/param_associations.py $(s.out_dir)")
    return csv
end
