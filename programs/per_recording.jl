# Fit the GA to each MEG recording separately, all at the same time.
#
#   julia programs/per_recording.jl [THREADS_PER_RUN] [--section.key=value ...]
#
# Recording k (row k of meg_data/real_data_files.txt) is fitted with
# --fitness.recording=k into GA_data_rec<k>/, which also holds its log
# (ga_log.txt) and terminal output (console.txt). A run that already has a
# finished generation carries on from its latest one; otherwise it starts from
# a random population. --section.key=value options go to every run.
# THREADS_PER_RUN defaults to the machine's threads ÷ the number of recordings.
#
# This one Julia process owns the runs: Ctrl-C, or `kill` of its PID (printed
# at the start and saved in per_recording_pid.txt), stops all of them. Each
# run is its own Julia process under it, because the GA settings (fitness,
# log file) are global to a Julia session.
#
# Keep it going after logging out with tmux/screen, or:
#   nohup julia programs/per_recording.jl > per_recording.txt 2>&1 &

const LOG_NAME = "per_recording_log.txt"
const SINGLE_THREAD_OK = true   # the runs get the threads, not this process
include(joinpath(@__DIR__, "..", "src", "setup", "init.jl"))

"""How often (seconds) the generation each run has reached is printed."""
const STATUS_EVERY = 600

"""
    recording_names(meg_data_dir) -> Vector{String}

The MEG recordings in the order of the reference rows (real_data_files.txt).
"""
function recording_names(meg_data_dir::AbstractString)
    path = joinpath(meg_data_dir, "real_data_files.txt")
    isfile(path) || error("$path not found: run scripts/make_meg_reference.jl first")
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
    done = finished_generations(out_dir)
    programs = joinpath(project_root, "programs")
    script = isempty(done) ? [joinpath(programs, "main.jl")] : [joinpath(programs, "restart.jl"), string(last(done) + 1)]
    return `$(Base.julia_cmd()) -t $threads --project=$project_root $script
            --fitness.recording=$k --output.out_dir=$(relpath(out_dir, project_root)) $overrides`
end

"""Print a line straight away (also when the output goes to a file, e.g. with nohup)."""
say(parts...) = (println(parts...); flush(stdout))

"""Latest finished generation of a run, as text for the status lines."""
latest_text(out_dir) = (done = finished_generations(out_dir); isempty(done) ? "no generation" : "Gen$(last(done))")

"""How a run starts, for the start lines."""
start_text(out_dir) = (done = finished_generations(out_dir);
                       isempty(done) ? "new run" : "carrying on after Gen$(last(done))")

"""
Stop every run that is still going. SIGKILL, because a GA busy in its
threads can hang on exit after SIGTERM; a restart carries on from the last
finished generation, so nothing is lost.
"""
stop_runs(processes) = foreach(p -> process_running(p) && kill(p, Base.SIGKILL), processes)

recordings = recording_names(meg_data_dir)
n_recordings = length(recordings)
args = script_args()
threads = isempty(args) ? max(1, Sys.CPU_THREADS ÷ n_recordings) : parse(Int, args[1])
overrides = filter(startswith("--"), ARGS)

cd(project_root)
write("per_recording_pid.txt", string(getpid()))
say("Fitting $n_recordings recordings separately, $threads threads each. ",
        "Stop all with Ctrl-C or: kill $(getpid())")

out_dirs = [joinpath(project_root, "GA_data_rec$k") for k in 1:n_recordings]
processes = map(1:n_recordings) do k
    mkpath(out_dirs[k])
    how = start_text(out_dirs[k])
    command = recording_run_command(k, out_dirs[k], threads, overrides)
    console = open(joinpath(out_dirs[k], "console.txt"), "a")
    # GA_STOP_WITH_PARENT: the run stops by itself if this process is killed (see init.jl)
    process = run(pipeline(addenv(command, "GA_STOP_WITH_PARENT" => "1"); stdout = console, stderr = console);
                  wait = false)
    say("  recording $k ($(recordings[k])): $how -> ",
            "GA_data_rec$k/  (watch: tail -f GA_data_rec$k/console.txt)")
    process
end

Base.exit_on_sigint(false)   # Ctrl-C reaches the code below instead of ending Julia at once
try
    seconds = 0
    while any(process_running, processes)
        sleep(5)
        seconds += 5
        if seconds % STATUS_EVERY == 0
            status = join(["rec$k $(latest_text(out_dirs[k]))" for k in 1:n_recordings], "  ·  ")
            say(Dates.format(now(), "HH:MM"), "  ", status)
        end
    end
catch e
    e isa InterruptException || rethrow()
    say("\nStopping all runs.")
finally
    stop_runs(processes)
end
for k in 1:n_recordings
    process = processes[k]
    wait(process)
    outcome = success(process) ? "finished" : "stopped (see GA_data_rec$k/console.txt)"
    say("  recording $k: $outcome at $(latest_text(out_dirs[k]))")
end
