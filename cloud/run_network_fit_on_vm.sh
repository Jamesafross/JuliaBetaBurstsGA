#!/usr/bin/env bash
# What the ga-network-fit service runs on the VM (installed by
# `cloud/gcp.sh network-fit`): programs/network_fit.jl, the 78-region network
# fitted to the MEG burst distributions.
#
# The arguments for network_fit.jl are read from ~/network_fit_args (written
# by cloud/gcp.sh network-fit). Without --model.phenotype, the best phenotype
# of the pooled GA's latest finished generation (GA_data_pooled) is the start.
# It runs on NETWORK_FIT_THREADS threads (default: every core), at nice 10 so
# GA runs on the same VM keep priority. A rerun (e.g. after a pre-emption)
# carries on from the last finished generation of its --fit.out_dir.
#
# When the fit ends by itself after more than half an hour and nothing else
# (the GA runs, an FC fit) is going, the VM is switched off (as run_on_vm.sh
# does); make the file ~/ga_keep_on to keep it on.

set -uo pipefail

repo_dir="$HOME/juliabetaburstsga"
cd "$repo_dir"
args=""
[ -f "$HOME/network_fit_args" ] && args="$(cat "$HOME/network_fit_args")"
threads="${NETWORK_FIT_THREADS:-auto}"
console="network_fit_console.txt"

if [[ "$args" != *"--model.phenotype"* ]]; then
    latest=""
    for gen_dir in $(ls -d GA_data_pooled/generations/Gen* 2> /dev/null | sort -V); do
        [ -f "$gen_dir/gen_info.json" ] && latest="$gen_dir"
    done
    [ -n "$latest" ] && args="--model.phenotype=$latest $args"
fi

started=$(date +%s)
echo "== $(date '+%Y-%m-%d %H:%M') starting network_fit.jl -t $threads $args" >> "$console"
# shellcheck disable=SC2086   # args holds several shell-quoted words
eval "nice -n 10 \"$JULIA_BIN\" -t $threads --project=. programs/network_fit.jl $args" >> "$console" 2>&1
status=$?
minutes=$(( ($(date +%s) - started) / 60 ))
echo "== $(date '+%Y-%m-%d %H:%M') network_fit.jl ended (exit $status) after $minutes min" >> "$console"

if [ $status -eq 0 ] && [ $minutes -ge 30 ] && [ ! -f "$HOME/ga_keep_on" ] &&
   ! systemctl is-active -q ga-runs.service && ! systemctl is-active -q ga-fc-fit.service; then
    echo "== the network fit has ended and nothing else is going: switching the VM off" >> "$console"
    sudo /usr/sbin/poweroff
fi
