#!/usr/bin/env bash
# What a job service on the VM runs (installed by `cloud/gcp.sh network-fit`
# `cloud/gcp.sh sweep` or `param-sweep`): one Julia program next to the GA runs.
#
#   run_job_on_vm.sh NAME SCRIPT
#
# e.g. `run_job_on_vm.sh network_fit programs/network_fit.jl`. The program's
# arguments are read from ~/NAME_args (written by cloud/gcp.sh) and its output
# goes to NAME_console.txt in the repository. Without --model.phenotype, the
# best phenotype of the pooled GA's latest finished generation
# (GA_data_pooled) is used. It runs on JOB_THREADS threads (default: every
# core), at nice 10 so GA runs on the same VM keep priority.
#
# When the program ends by itself after more than half an hour and no other
# ga-* service (the GA runs, an FC fit, another job) is going, the VM is
# switched off, as run_on_vm.sh does; make the file ~/ga_keep_on to keep it on.

set -uo pipefail

name="$1"
script="$2"
repo_dir="$HOME/juliabetaburstsga"
cd "$repo_dir"
args=""
[ -f "$HOME/${name}_args" ] && args="$(cat "$HOME/${name}_args")"
threads="${JOB_THREADS:-auto}"
console="${name}_console.txt"

# (programs/sweep.jl has no network: it is told its phenotype by --sweep.center)
if [[ "$args" != *"--model.phenotype"* && "$script" != programs/sweep.jl ]]; then
    latest=""
    pooled=runs/GA_data_pooled
    [ -d "$pooled" ] || pooled=GA_data_pooled      # from before runs/
    for gen_dir in $(ls -d "$pooled"/generations/Gen* 2> /dev/null | sort -V); do
        [ -f "$gen_dir/gen_info.json" ] && latest="$gen_dir"
    done
    [ -n "$latest" ] && args="--model.phenotype=$latest $args"
fi

started=$(date +%s)
echo "== $(date '+%Y-%m-%d %H:%M') starting $script -t $threads $args" >> "$console"
# shellcheck disable=SC2086   # args holds several shell-quoted words
eval "nice -n 10 \"$JULIA_BIN\" -t $threads --project=. $script $args" >> "$console" 2>&1
status=$?
minutes=$(( ($(date +%s) - started) / 60 ))
echo "== $(date '+%Y-%m-%d %H:%M') $script ended (exit $status) after $minutes min" >> "$console"

# Other ga-* services still going keep the VM on (this one is ending).
others="$(systemctl list-units 'ga-*.service' --state=active --no-legend --plain 2> /dev/null |
          awk '{print $1}' | grep -vx "ga-${name//_/-}.service")"
if [ $status -eq 0 ] && [ $minutes -ge 30 ] && [ ! -f "$HOME/ga_keep_on" ] && [ -z "$others" ]; then
    echo "== $script has ended and nothing else is going: switching the VM off" >> "$console"
    sudo /usr/sbin/poweroff
fi
