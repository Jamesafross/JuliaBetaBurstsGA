# Fit the GA to each MEG recording separately, all at the same time, and/or to
# all recordings pooled.
#
#   bfit per_recording [THREADS_PER_RUN] [RUNS...] [--section.key=value ...]
#
# RUNS picks the runs: rec<k> for recording k, pooled for all recordings
# pooled together. With no RUNS, every recording gets its own run. Examples:
#
#   bfit per_recording                  # rec1, rec2, rec3
#   bfit per_recording pooled           # one pooled run, all threads
#   bfit per_recording 8 pooled rec2    # pooled and rec2, 8 threads each
#
# Recording k (row k of meg_data/real_data_files.txt) is fitted with
# --fitness.recording=k into GA_data_rec<k>/; the pooled run uses
# --fitness.recording=0 and GA_data_pooled/. Each folder also holds the run's
# log (ga_log.txt) and terminal output (console.txt). A run that already has a
# finished generation carries on from its latest one; otherwise it starts from
# a random population. --section.key=value options go to every run.
# For a fresh run next to the old ones, give another folder name with
# --output.out_dir: with --output.out_dir=GA_data_threshold the folders are
# GA_data_threshold_pooled/, GA_data_threshold_rec1/, ...
# THREADS_PER_RUN defaults to the machine's threads ÷ the number of runs.
#
# This one Julia process owns the runs: Ctrl-C, or `kill` of its PID (printed
# at the start and saved in logs/per_recording_pid.txt), stops all of them. Each
# run is its own Julia process under it, because the GA settings (fitness,
# log file) are global to a Julia session.
#
# Keep it going after logging out with tmux/screen, or:
#   bfit bg per_recording

const LOG_NAME = "per_recording_log.txt"
const SINGLE_THREAD_OK = true   # the runs get the threads, not this process
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

"""Recording number of the pooled run: 0 = every recording pooled ([fitness] recording)."""
const POOLED = 0

"""How often (seconds) the generation each run has reached is printed."""
const STATUS_EVERY = 600

"""
    recording_names(meg_data_dir) -> Vector{String}

The MEG recordings in the order of the reference rows (real_data_files.txt).
"""
function recording_names(meg_data_dir::AbstractString)
    path = joinpath(meg_data_dir, "real_data_files.txt")
    isfile(path) || error("$path not found: run scripts/meg/make_meg_reference.jl first")
    return filter(!isempty, strip.(readlines(path)))
end

"""
    recording_run_command(k, out_dir, threads, overrides) -> Cmd

The Julia command for the GA of recording `k`: restart.jl after the latest
finished generation in `out_dir`, or main.jl if there is none. It runs the
same Julia binary as this process (not a juliaup launcher), so stopping it
stops the GA itself.
"""
function recording_run_command(k::Integer, out_dir::AbstractString, threads::Integer, overrides)
    done = latest_generation(out_dir)
    programs = joinpath(project_root, "programs")
    script = done === nothing ? [joinpath(programs, "main.jl")] : [joinpath(programs, "restart.jl"), string(done + 1)]
    return `$(Base.julia_cmd()) -t $threads --project=$project_root $script
            --fitness.recording=$k --output.out_dir=$(relpath(out_dir, project_root)) $overrides`
end

"""
    run_name(k) -> String

Name of the run of recording `k`: "rec<k>", or "pooled" for `POOLED`. Its
output folder is GA_data_<name> (see `base_folder_name`).
"""
run_name(k::Integer) = k == POOLED ? "pooled" : "rec$k"

"""
    base_folder_name(args) -> String

What the run folders' names start with: the `--output.out_dir=...` in
`args`, or "GA_data" without one. It has to start with GA_data, so that
cloud/gcp.sh, clean_runs.py and .gitignore recognise the folders.
"""
function base_folder_name(args)
    given = filter(startswith("--output.out_dir="), args)
    isempty(given) && return "GA_data"
    name = replace(String(split(last(given), "="; limit = 2)[2]), r"^runs/" => "")
    occursin(r"^GA_data[\w-]*$", name) ||
        error("--output.out_dir=$name: give a folder name that starts with GA_data, e.g. GA_data_threshold")
    return name
end

"""
    runs_to_start(words, n_recordings) -> Vector{Int}

The recordings to fit, from the RUNS words ("pooled", "rec1", "rec2", ...);
every recording when there are none.
"""
function runs_to_start(words, n_recordings::Integer)
    isempty(words) && return collect(1:n_recordings)
    runs = map(words) do word
        word == "pooled" && return POOLED
        k = startswith(word, "rec") ? tryparse(Int, word[4:end]) : nothing
        (k !== nothing && 1 <= k <= n_recordings) ||
            error("unknown run \"$word\": use pooled or rec1 ... rec$n_recordings")
        return k
    end
    return unique(runs)
end

"""Print a line straight away (also when the output goes to a file, e.g. with nohup)."""
say(parts...) = (println(parts...); flush(stdout))

"""Latest finished generation of a run, as text for the status lines."""
latest_text(out_dir) = (done = latest_generation(out_dir); done === nothing ? "no generation" : "Gen$done")

"""How a run starts, for the start lines."""
start_text(out_dir) = (done = latest_generation(out_dir);
                       done === nothing ? "new run" : "carrying on after Gen$done")

"""
Stop every run that is still going. SIGKILL, because a GA busy in its
threads can hang on exit after SIGTERM; a restart carries on from the last
finished generation, so nothing is lost.
"""
stop_runs(processes) = foreach(p -> process_running(p) && kill(p, Base.SIGKILL), processes)

recordings = recording_names(meg_data_dir)
args = script_args()
has_threads = !isempty(args) && tryparse(Int, args[1]) !== nothing
runs = runs_to_start(has_threads ? args[2:end] : args, length(recordings))
n_runs = length(runs)
threads = has_threads ? parse(Int, args[1]) : max(1, Sys.CPU_THREADS ÷ n_runs)
base_folder = base_folder_name(ARGS)
overrides = filter(arg -> startswith(arg, "--") && !startswith(arg, "--output.out_dir="), ARGS)

cd(project_root)
write(joinpath(mkpath(LOGS_FOLDER), "per_recording_pid.txt"), string(getpid()))
say("Starting $n_runs run$(n_runs == 1 ? "" : "s") ($(join(run_name.(runs), ", "))), $threads threads each. ",
        "Stop all with Ctrl-C or: kill $(getpid())")

run_names = run_name.(runs)
folder_names = ["$(base_folder)_$name" for name in run_names]
out_dirs = path_in_project.(project_root, folder_names)
shown_dirs = relpath.(out_dirs, project_root)      # runs/GA_data_pooled, ... (cloud/status_on_vm.sh reads these lines)
processes = map(1:n_runs) do i
    k = runs[i]
    mkpath(out_dirs[i])
    how = start_text(out_dirs[i])
    command = recording_run_command(k, out_dirs[i], threads, overrides)
    console = open(joinpath(out_dirs[i], "console.txt"), "a")
    # GA_STOP_WITH_PARENT: the run stops by itself if this process is killed (see init.jl)
    process = run(pipeline(addenv(command, "GA_STOP_WITH_PARENT" => "1"); stdout = console, stderr = console);
                  wait = false)
    what = k == POOLED ? "all $(length(recordings)) recordings pooled" : "recording $k ($(recordings[k]))"
    say("  $what: $how -> $(shown_dirs[i])/  (watch: tail -f $(shown_dirs[i])/console.txt)")
    process
end

Base.exit_on_sigint(false)   # Ctrl-C reaches the code below instead of ending Julia at once
try
    seconds = 0
    while any(process_running, processes)
        sleep(5)
        seconds += 5
        if seconds % STATUS_EVERY == 0
            status = join(["$(run_names[i]) $(latest_text(out_dirs[i]))" for i in 1:n_runs], "  ·  ")
            say(Dates.format(now(), "HH:MM"), "  ", status)
        end
    end
catch e
    e isa InterruptException || rethrow()
    say("\nStopping all runs.")
finally
    stop_runs(processes)
end
for i in 1:n_runs
    process = processes[i]
    wait(process)
    outcome = success(process) ? "finished" : "stopped (see $(shown_dirs[i])/console.txt)"
    say("  $(run_names[i]): $outcome at $(latest_text(out_dirs[i]))")
end
