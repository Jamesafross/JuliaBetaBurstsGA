#!/usr/bin/env bash
# What the ga-runs service runs on the VM (see setup_vm.sh): the GA of every
# recording with programs/per_recording.jl. Each run carries on from its latest
# finished generation, so this is also how runs resume after a pre-emption.
#
# The arguments for per_recording.jl are read from ~/ga_run_args (written by
# cloud/gcp.sh run). When per_recording.jl ends by itself (every run finished)
# after more than half an hour, the VM is switched off so it stops costing
# money; only the disk is billed until you delete it. Make the file
# ~/ga_keep_on to keep it on instead.

set -uo pipefail

repo_dir="$HOME/juliabetaburstsga"
cd "$repo_dir"
args=""
[ -f "$HOME/ga_run_args" ] && args="$(cat "$HOME/ga_run_args")"

started=$(date +%s)
echo "== $(date '+%Y-%m-%d %H:%M') starting per_recording.jl $args" >> per_recording.txt
# shellcheck disable=SC2086   # args holds several shell-quoted words
eval "\"$JULIA_BIN\" --project=. programs/per_recording.jl $args" >> per_recording.txt 2>&1
status=$?
minutes=$(( ($(date +%s) - started) / 60 ))
echo "== $(date '+%Y-%m-%d %H:%M') per_recording.jl ended (exit $status) after $minutes min" >> per_recording.txt

# Exit 0 = it ended by itself (a stop from systemctl or a pre-emption kills it).
# The 30 minute floor stops a run that fails at once from switching the VM off at every boot.
# Another ga-* service still going (an FC fit, a network fit, a sweep) keeps the VM on;
# it switches the VM off when it ends.
if [ $status -eq 0 ] && [ $minutes -ge 30 ] && [ ! -f "$HOME/ga_keep_on" ] &&
   [ -z "$(systemctl list-units 'ga-*.service' --state=active --no-legend --plain 2> /dev/null |
           awk '{print $1}' | grep -vx ga-runs.service)" ]; then
    echo "== all runs ended: switching the VM off" >> per_recording.txt
    sudo /usr/sbin/poweroff
fi
