#!/usr/bin/env bash
# What the ga-fc-fit service runs on the VM (installed by `cloud/gcp.sh fc-fit`):
# programs/fc_fit.jl, next to the GA runs of the ga-runs service.
#
# The arguments for fc_fit.jl are read from ~/fc_fit_args (written by
# cloud/gcp.sh fc-fit). Without --model.phenotype, the best phenotype of the
# pooled GA's latest finished generation (GA_data_pooled) is the start. The
# fit runs at low priority (nice 10) on FC_FIT_THREADS threads, so the GA
# keeps most of the machine. A rerun (e.g. after a pre-emption) carries on
# from the last finished generation.
#
# When the fit ends by itself after more than half an hour and the GA runs
# are not going either, the VM is switched off (as run_on_vm.sh does);
# make the file ~/ga_keep_on to keep it on.

set -uo pipefail

repo_dir="$HOME/juliabetaburstsga"
cd "$repo_dir"
args=""
[ -f "$HOME/fc_fit_args" ] && args="$(cat "$HOME/fc_fit_args")"
threads="${FC_FIT_THREADS:-8}"

if [[ "$args" != *"--model.phenotype"* ]]; then
    latest=""
    pooled=runs/GA_data_pooled
    [ -d "$pooled" ] || pooled=GA_data_pooled      # from before runs/
    for gen_dir in $(ls -d "$pooled"/generations/Gen* 2> /dev/null | sort -V); do
        [ -f "$gen_dir/gen_info.json" ] && latest="$gen_dir"
    done
    [ -n "$latest" ] && args="--model.phenotype=$latest $args"
fi

started=$(date +%s)
echo "== $(date '+%Y-%m-%d %H:%M') starting fc_fit.jl -t $threads $args" >> fc_fit_console.txt
# shellcheck disable=SC2086   # args holds several shell-quoted words
eval "nice -n 10 \"$JULIA_BIN\" -t $threads --project=. programs/fc_fit.jl $args" >> fc_fit_console.txt 2>&1
status=$?
minutes=$(( ($(date +%s) - started) / 60 ))
echo "== $(date '+%Y-%m-%d %H:%M') fc_fit.jl ended (exit $status) after $minutes min" >> fc_fit_console.txt

if [ $status -eq 0 ] && [ $minutes -ge 30 ] && [ ! -f "$HOME/ga_keep_on" ] &&
   [ -z "$(systemctl list-units 'ga-*.service' --state=active --no-legend --plain 2> /dev/null |
           awk '{print $1}' | grep -vx ga-fc-fit.service)" ]; then
    echo "== the FC fit and the GA runs have ended: switching the VM off" >> fc_fit_console.txt
    sudo /usr/sbin/poweroff
fi
