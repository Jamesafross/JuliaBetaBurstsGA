#!/usr/bin/env bash
# Run one GA per MEG recording, all at the same time, in the background.
#
#   scripts/run_per_recording.sh                    start, or carry on where each run stopped
#   scripts/run_per_recording.sh --ga.num_trials=20 extra --section.key=value options go to every run
#   THREADS=8 scripts/run_per_recording.sh          threads per run (default: cores ÷ recordings)
#
# Recording k (row k of meg_data/real_data_files.txt) is fitted with
# --fitness.recording=k into GA_data_rec<k>/, which also holds its ga_log.txt
# and the terminal output (console.txt). A run that already has a finished
# generation carries on from its latest one (restart.jl); otherwise it starts
# from a random population (main.jl). The runs keep going after you log out.
#
# Watch:  tail -f GA_data_rec1/console.txt
# Stop:   kill the PIDs printed at the start (also saved in GA_data_rec<k>/pid.txt)

set -euo pipefail

repo_dir="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$repo_dir"

files_list="meg_data/real_data_files.txt"
if [[ ! -f "$files_list" ]]; then
    echo "No $files_list: run scripts/make_meg_reference.jl first." >&2
    exit 1
fi
n_recordings=$(grep -c . "$files_list")
threads=${THREADS:-$(( $(nproc) / n_recordings ))}
(( threads >= 1 )) || threads=1

# The last finished generation in a GA output folder (a Gen<g> with gen_info.json), or nothing.
latest_generation() {
    local out_dir="$1" dir number latest=""
    for dir in "$out_dir"/Gen*/; do
        [[ -f "$dir/gen_info.json" ]] || continue
        number="${dir%/}"
        number="${number##*/Gen}"
        [[ "$number" =~ ^[0-9]+$ ]] || continue
        if [[ -z "$latest" || "$number" -gt "$latest" ]]; then
            latest="$number"
        fi
    done
    echo "$latest"
}

echo "$n_recordings recordings, $threads threads each:"
for (( k = 1; k <= n_recordings; k++ )); do
    out_dir="GA_data_rec$k"
    recording_name=$(grep . "$files_list" | sed -n "${k}p")
    mkdir -p "$out_dir"

    last_gen=$(latest_generation "$out_dir")
    if [[ -z "$last_gen" ]]; then
        script=(main.jl)
        what="new run"
    else
        script=(restart.jl $(( last_gen + 1 )))
        what="carrying on from Gen$last_gen"
    fi

    nohup julia -t "$threads" --project="$repo_dir" "${script[@]}" \
        --fitness.recording="$k" --output.out_dir="$out_dir" "$@" \
        >> "$out_dir/console.txt" 2>&1 &
    echo $! > "$out_dir/pid.txt"
    echo "  recording $k ($recording_name): $what -> $out_dir/  (PID $!)"
done
echo "Watch with: tail -f GA_data_rec1/console.txt"
