#!/usr/bin/env bash
# Run the per-recording GA (and the FC and network fits) on a Google Cloud VM (spot, or on demand with GCP_SPOT=false), from your own computer.
#
#   cloud/gcp.sh create        make the VM (spot unless GCP_SPOT=false; it starts at once); tries other zones and machine types if there is no room
#   cloud/gcp.sh setup         install Julia, clone the repo, install the packages (~20 min, once)
#   cloud/gcp.sh push          copy meg_data/, GA_data*_rec*/, GA_data*_pooled/ (in runs/) and config.local.toml up to the VM
#   cloud/gcp.sh run [ARGS]    (re)start programs/per_recording.jl on the VM with these ARGS, e.g.
#                              `run pooled --ga.num_trials=96` (runs already going stop and carry on later);
#                              --output.out_dir=GA_data_NAME makes a fresh run in GA_data_NAME_pooled/ (or _rec<K>/)
#   cloud/gcp.sh status [-v]   is the VM on, what is running, which generation each run is at, was it pre-empted;
#                              -v: also the settings each program was started with and the end of its output
#   cloud/gcp.sh log [K]       follow per_recording.txt, or GA_data_rec<K>/console.txt (K = pooled: GA_data_pooled;
#                              or a folder name, e.g. GA_data_threshold_pooled)
#   cloud/gcp.sh pull          copy GA_data*_rec*/, GA_data*_pooled/, FC_fit*/, Network_fit*/, Sweep_data*/ and the network
#                              sweeps (Network_data/sweep_*/) back into runs/ here (only what changed),
#                              and any MEG reference file (meg_data/real_data_*.txt) that is missing here
#   cloud/gcp.sh fc-fit [ARGS] (re)start programs/fc_fit.jl on the VM next to the GA, at low priority, with
#                              these ARGS (default: the MICA-MICs Schaefer 100 fit to the fMRI FC, from the
#                              pooled GA's best phenotype); copies data/connectome_mica_mics_*/ up first
#   cloud/gcp.sh fc-log        follow the FC fit's output
#   cloud/gcp.sh fc-halt       stop the FC fit (the GA runs carry on)
#   cloud/gcp.sh network-fit [ARGS]   (re)start programs/network_fit.jl on the VM (the 78-region network
#                              fitted to the MEG burst distributions) with these ARGS; without
#                              --model.phenotype it starts from the best phenotype of the VM's pooled GA; with
#                              --model.phenotype=GA_data_pooled, from this computer's (copied up); identical
#                              nodes (--fit.spread_parameters=[]) unless ARGS set spread_parameters.
#                              Copies data/connectome/ up first (or downloads it on the VM)
#   cloud/gcp.sh network-log   follow the network fit's output
#   cloud/gcp.sh network-halt  stop the network fit (anything else carries on)
#   cloud/gcp.sh sweep [ARGS]  (re)start scripts/network/network_sweep.jl on the VM: a grid over coupling and velocity
#                              with the FC, the burst statistics and their fitness against the MEG at every
#                              point (--sweep.bursts=true, 240 s runs unless ARGS say otherwise), e.g.
#                              `sweep --sweep.global_coupling=0...4:9 --sweep.conduction_velocity=2...20:7`
#                              (add "--sweep.homotopic_boost=[0,0.1,0.2]" to repeat it at several homotopic boosts)
#   cloud/gcp.sh sweep-log     follow the sweep's output
#   cloud/gcp.sh sweep-halt    stop the sweep (anything else carries on)
#   cloud/gcp.sh param-sweep [ARGS]   (re)start programs/sweep.jl on the VM: many single nodes with all the
#                              parameters changed at once, e.g. in a box around the best node of a GA run on the VM:
#                              `param-sweep --sweep.center=GA_data_three_pooled --sweep.width=0.1 --sweep.out_dir=Sweep_data_three`.
#                              Carries on if that folder exists. Then pull and run scripts/runs/param_interactions.py
#   cloud/gcp.sh param-sweep-log    follow its output
#   cloud/gcp.sh param-sweep-halt   stop it (anything else carries on)
#   cloud/gcp.sh clean [RUNS]  list the run folders on the VM (size, date), or delete the ones given by name,
#                              pattern in quotes or number, after asking (scripts/runs/clean_runs.py; run that
#                              itself for this computer's). Whatever is in use is refused
#   cloud/gcp.sh start         start the VM again (after a pre-emption, stop or budget stop): the runs carry on.
#                              No machines left in its zone: tries other machine types, then moves it (with its disk)
#   cloud/gcp.sh move          move the VM and its disk to another zone of the region
#   cloud/gcp.sh halt          stop the runs and keep the VM (still billed while it is on)
#   cloud/gcp.sh stop          switch the VM off (only the disk is billed, about $5 a month)
#   cloud/gcp.sh delete        delete the VM and its disk: nothing is billed any more. Pull first!
#   cloud/gcp.sh ssh           log in to the VM
#   cloud/gcp.sh budget-guard AMOUNT   stop every VM once this month's spend reaches AMOUNT
#                                      (in your billing currency, e.g. 100); run again to change it
#   cloud/gcp.sh budget-guard test     check the guard works (stops any VM that is running!)
#   cloud/gcp.sh auto-restart on|off|log   start the VM again by itself after a pre-emption
#
# Settings (zone, machine type, ...) are in cloud/gcp.env; see cloud/gcp.env.example.
# Needs the gcloud command (Google Cloud CLI), logged in with `gcloud init`.
# The whole procedure is in docs/src/cloud.md.

set -euo pipefail

cloud_dir="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
repo_dir="$(cd "$cloud_dir/.." && pwd)"

# Defaults, then the user's settings file if there is one.
GCP_PROJECT=""
GCP_ZONE="europe-west2-b"
GCP_VM="ga-spot"
GCP_MACHINE="c2d-highcpu-56"
GCP_DISK_GB=50
GCP_REPO_URL="https://github.com/jamesafross/juliabetaburstsga.git"
GCP_BRANCH="main"
GCP_SPOT=true              # false: an on-demand VM, about 3x the price but never pre-empted
GCP_FALLBACK_ZONES=""      # "" : the other zones of GCP_ZONE's region
GCP_FALLBACK_MACHINES="n2d-highcpu-32 c3d-highcpu-30 n2-highcpu-32"
[ -f "$cloud_dir/gcp.env" ] && source "$cloud_dir/gcp.env"
[ -n "$GCP_PROJECT" ] || GCP_PROJECT="$(gcloud config get-value project 2> /dev/null)"
[ -n "$GCP_PROJECT" ] || { echo "No Google Cloud project: run 'gcloud init' or set GCP_PROJECT in cloud/gcp.env"; exit 1; }

# The VM may have been made in, or moved to, another zone than GCP_ZONE when
# that zone had no machines (see create_vm, start_vm): use the zone it is in.
vm_zone="$(gcloud compute instances list --project="$GCP_PROJECT" \
    --filter="name=$GCP_VM" --format="value(zone.basename())" 2> /dev/null | head -n 1 || true)"
preferred_zone="$GCP_ZONE"
[ -n "$vm_zone" ] && GCP_ZONE="$vm_zone"

# Folder of the repository on the VM (in the home folder of your user there).
VM_REPO="juliabetaburstsga"
# The name `gcloud compute config-ssh` gives the VM, so plain ssh and rsync work.
SSH_HOST="$GCP_VM.$GCP_ZONE.$GCP_PROJECT"

gcloud_vm() { gcloud compute instances "$@" --project="$GCP_PROJECT" --zone="$GCP_ZONE"; }

# Run a command on the VM.
on_vm() { gcloud compute ssh "$GCP_VM" --project="$GCP_PROJECT" --zone="$GCP_ZONE" --command="$1"; }

# The VM gets a new IP address each time it starts, so refresh ~/.ssh/config before rsync.
refresh_ssh_config() { gcloud compute config-ssh --project="$GCP_PROJECT" --quiet > /dev/null; }

vm_state() { gcloud_vm describe "$GCP_VM" --format="value(status)" 2> /dev/null || echo "NONE"; }

# Stop with a clear message unless the VM exists and is running.
require_running_vm() {
    local state
    state="$(vm_state)"
    case "$state" in
        RUNNING) return 0 ;;
        NONE)
            echo "There is no VM called $GCP_VM in $GCP_ZONE (project $GCP_PROJECT)."
            echo "Make it first with: cloud/gcp.sh create"
            echo "(If create failed on a CPU quota, see docs/src/cloud.md step 1.6,"
            echo " or set GCP_MACHINE=\"c2d-highcpu-32\" in cloud/gcp.env to fit 32 CPUs.)" ;;
        TERMINATED|STOPPED|SUSPENDED)
            echo "The VM $GCP_VM is switched off ($state). Start it with: cloud/gcp.sh start" ;;
        *)
            echo "The VM $GCP_VM is $state, not running yet. Wait a minute and try again." ;;
    esac
    exit 1
}

# Machine types to try, the chosen one first, without repeats.
machine_types() {
    echo "$GCP_MACHINE $GCP_FALLBACK_MACHINES" | tr ' ' '\n' | awk 'NF && !seen[$0]++'
}

# Zones to try: the preferred one first, then the fallbacks (by default the
# other zones of the same region, where the budget guard and auto-restart are).
zones_to_try() {
    if [ -n "${only_zone:-}" ]; then echo "$only_zone"; return; fi
    local others="$GCP_FALLBACK_ZONES"
    [ -n "$others" ] || others="$(gcloud compute zones list --project="$GCP_PROJECT" \
        --filter="region:${preferred_zone%-*}" --format="value(name)" 2> /dev/null)"
    echo "$preferred_zone $others" | tr ' ' '\n' | awk 'NF && !seen[$0]++'
}

# True if a gcloud error means "try another zone or machine type": no
# machines left (stockout), the type not offered there, or no quota for it.
is_capacity_error() {
    grep -qiE "stockout|ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|not available in|does not exist in zone|was not found|QUOTA_EXCEEDED|Quota .* exceeded" <<< "$1"
}

# How the VM is provisioned, from GCP_SPOT. Spot: 60-90% cheaper, but Google
# can take it back at any time; on pre-emption it is stopped, not deleted, so
# the disk and the GA output stay. On demand: never taken back, and moved to
# other hardware during Google's maintenance instead of being stopped.
scheduling_flags() {
    if [ "$GCP_SPOT" = "false" ]; then
        echo "--provisioning-model=STANDARD --maintenance-policy=MIGRATE"
    else
        echo "--provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE"
    fi
}

# The provisioning model GCP_SPOT asks for, as Google names it.
wanted_model() { [ "$GCP_SPOT" = "false" ] && echo STANDARD || echo SPOT; }

# Boot disk options for a VM made from an image or a snapshot.
new_disk_flags="--boot-disk-size=${GCP_DISK_GB}GB --boot-disk-type=pd-balanced"

# Make the VM (spot or on demand, see GCP_SPOT) in ZONE with MACHINE; extra arguments choose the boot disk.
# Prints gcloud's output; fails like gcloud does.
create_vm_in() {
    local zone="$1" machine="$2"
    shift 2
    # shellcheck disable=SC2046   # scheduling_flags gives several words
    gcloud compute instances create "$GCP_VM" --project="$GCP_PROJECT" --zone="$zone" \
        --machine-type="$machine" $(scheduling_flags) \
        "$@" 2>&1
}

# Try every zone and machine type until one has room. Extra arguments choose
# the boot disk. Sets created_zone and created_machine.
create_somewhere() {
    local zone machine output last_output=""
    for zone in $(zones_to_try); do
        for machine in $(machine_types); do
            echo "== Trying $machine in $zone"
            if output="$(create_vm_in "$zone" "$machine" "$@")"; then
                created_zone="$zone"
                created_machine="$machine"
                return 0
            fi
            if ! is_capacity_error "$output"; then
                echo "$output"
                return 1
            fi
            last_output="$output"
            echo "   no room ($(grep -oiE "stockout|quota[^.]*|not available[^.]*|does not have enough resources" <<< "$output" | head -n 1))"
        done
    done
    echo "$last_output" | tail -n 5
    echo "No zone had room for any of: $(machine_types | tr '\n' ' ')"
    echo "Try again later, or add zones/machines with GCP_FALLBACK_ZONES / GCP_FALLBACK_MACHINES in cloud/gcp.env."
    return 1
}

create_vm() {
    if [ -n "$vm_zone" ]; then
        echo "$GCP_VM already exists (in $vm_zone). Delete it first if you want a new one."
        exit 1
    fi
    # A disk left over from recreate_vm (see below) holds the VM's data: use it.
    local kept_zone
    kept_zone="$(gcloud compute disks list --project="$GCP_PROJECT" --filter="name=$GCP_VM" \
        --format="value(zone.basename())" 2> /dev/null | head -n 1 || true)"
    if [ -n "$kept_zone" ]; then
        echo "Using the disk $GCP_VM kept in $kept_zone (it has Julia, the repository and the GA output)."
        create_on_disk "$GCP_VM" "$kept_zone" || exit 1
        echo "Made $GCP_VM again ($created_machine in $created_zone): the runs carry on by themselves in a minute or two."
        return 0
    fi
    # shellcheck disable=SC2086
    create_somewhere --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud $new_disk_flags || exit 1
    echo "Created $GCP_VM ($created_machine in $created_zone). Next: cloud/gcp.sh setup   (wait ~30 s for it to boot first)"
}

# Start the VM. If its zone has no machines of its type, try the other machine
# types there (the disk stays as it is), then move it to another zone: copy
# its disk to a snapshot, make the VM again from that snapshot elsewhere, and
# only once that one is running delete the old VM and the snapshot. Nothing
# is deleted if no zone has room.
start_vm() {
    local output machine model
    gcloud_vm remove-labels "$GCP_VM" --labels=ga-budget-stopped > /dev/null 2>&1 || true
    # Switch between spot and on demand if GCP_SPOT was changed (the VM must be off).
    model="$(gcloud_vm describe "$GCP_VM" --format="value(scheduling.provisioningModel)" || true)"
    if [ -n "$model" ] && [ "$model" != "$(wanted_model)" ] && [ "$(vm_state)" = "TERMINATED" ]; then
        echo "== Changing $GCP_VM from $model to $(wanted_model) (GCP_SPOT=$GCP_SPOT)"
        local changed=false
        if [ "$GCP_SPOT" = "false" ]; then
            gcloud_vm set-scheduling "$GCP_VM" --provisioning-model=STANDARD --no-preemptible \
                --clear-instance-termination-action --maintenance-policy=MIGRATE && changed=true
        else
            gcloud_vm set-scheduling "$GCP_VM" --provisioning-model=SPOT \
                --instance-termination-action=STOP --maintenance-policy=TERMINATE && changed=true
        fi
        if [ "$changed" = false ]; then
            echo "Google won't change it in place, so making the VM again on the same disk."
            recreate_vm
            return 0
        fi
    fi
    if output="$(gcloud_vm start "$GCP_VM" 2>&1)"; then
        echo "Started: the runs carry on by themselves in a minute or two."
        return 0
    fi
    is_capacity_error "$output" || { echo "$output"; exit 1; }
    local current
    current="$(gcloud_vm describe "$GCP_VM" --format="value(machineType.basename())")"
    echo "No room for $current in $GCP_ZONE; trying other machine types there."
    for machine in $(machine_types); do
        [ "$machine" = "$current" ] && continue
        echo "== Trying $machine in $GCP_ZONE"
        gcloud_vm set-machine-type "$GCP_VM" --machine-type="$machine" > /dev/null 2>&1 || continue
        if output="$(gcloud_vm start "$GCP_VM" 2>&1)"; then
            echo "Started as $machine: the runs carry on by themselves in a minute or two."
            return 0
        fi
        is_capacity_error "$output" || { echo "$output"; exit 1; }
    done
    gcloud_vm set-machine-type "$GCP_VM" --machine-type="$current" > /dev/null 2>&1 || true
    move_vm
}

# Make the VM on an existing DISK in ZONE (no VM attached to it). If that zone
# has no room, copy the disk to a snapshot and make the VM from it in another
# zone of the region; the old disk and the snapshot are deleted only once the
# new VM runs. If no zone has room, the disk is kept and nothing is lost.
create_on_disk() {
    local disk="$1" zone="$2" snapshot
    only_zone="$zone"
    if create_somewhere --disk="name=$disk,boot=yes,auto-delete=yes"; then
        only_zone=""
        return 0
    fi
    only_zone=""
    snapshot="$GCP_VM-move-$(date +%Y%m%d-%H%M%S)"
    echo "== No room in $zone: copying the disk to the snapshot $snapshot to try other zones"
    gcloud compute snapshots create "$snapshot" --project="$GCP_PROJECT" \
        --source-disk="$disk" --source-disk-zone="$zone"
    preferred_zone="$(zones_to_try | grep -vx "$zone" | head -n 1)"
    GCP_FALLBACK_ZONES="$(zones_to_try | grep -vx "$zone" | tr '\n' ' ')"
    # shellcheck disable=SC2086
    if create_somewhere --source-snapshot="$snapshot" $new_disk_flags; then
        gcloud compute disks delete "$disk" --project="$GCP_PROJECT" --zone="$zone" --quiet
        gcloud compute snapshots delete "$snapshot" --project="$GCP_PROJECT" --quiet
        return 0
    fi
    gcloud compute snapshots delete "$snapshot" --project="$GCP_PROJECT" --quiet
    echo "The disk $disk is kept in $zone with everything on it."
    echo "Run cloud/gcp.sh create later: it makes the VM again on that disk."
    return 1
}

# Make the VM again in its zone on its own disk, as GCP_SPOT asks: delete the
# VM but keep the disk, then make a new VM that boots from that disk. The disk
# (Julia, the repository, the GA output) is never deleted. If the zone has no
# room for any machine type, the disk is left as it is, and `cloud/gcp.sh
# create` uses it when there is room again.
recreate_vm() {
    local zone="$GCP_ZONE" disk
    disk="$(gcloud_vm describe "$GCP_VM" --format="value(disks[0].source.basename())")"
    [ "$(vm_state)" = "TERMINATED" ] || gcloud_vm stop "$GCP_VM"
    gcloud_vm set-disk-auto-delete "$GCP_VM" --disk="$disk" --no-auto-delete
    gcloud_vm delete "$GCP_VM" --keep-disks=boot --quiet
    create_on_disk "$disk" "$zone" || exit 1
    echo "Made $GCP_VM again as $(wanted_model) ($created_machine in $created_zone)."
    echo "The runs carry on by themselves in a minute or two."
}

# Move the (switched-off) VM to the first other zone with room, keeping its disk.
move_vm() {
    local old_zone="$GCP_ZONE" disk snapshot
    disk="$(gcloud_vm describe "$GCP_VM" --format="value(disks[0].source.basename())")"
    snapshot="$GCP_VM-move-$(date +%Y%m%d-%H%M%S)"
    if [ "$(vm_state)" != "TERMINATED" ]; then
        echo "== Switching $GCP_VM off to copy its disk"
        gcloud_vm stop "$GCP_VM"
    fi
    echo "== Copying the disk $disk to the snapshot $snapshot (a few minutes)"
    gcloud compute snapshots create "$snapshot" --project="$GCP_PROJECT" \
        --source-disk="$disk" --source-disk-zone="$old_zone"
    # Try every zone except the old one.
    preferred_zone="$(zones_to_try | grep -vx "$old_zone" | head -n 1)"
    local saved_fallbacks="$GCP_FALLBACK_ZONES"
    GCP_FALLBACK_ZONES="$(zones_to_try | grep -vx "$old_zone" | tr '\n' ' ')"
    # shellcheck disable=SC2086
    if ! create_somewhere --source-snapshot="$snapshot" $new_disk_flags; then
        GCP_FALLBACK_ZONES="$saved_fallbacks"
        gcloud compute snapshots delete "$snapshot" --project="$GCP_PROJECT" --quiet
        echo "Left $GCP_VM where it was ($old_zone), switched off, with its disk."
        exit 1
    fi
    echo "== $GCP_VM is running in $created_zone; deleting the old one in $old_zone and the snapshot"
    gcloud compute instances delete "$GCP_VM" --project="$GCP_PROJECT" --zone="$old_zone" --quiet
    gcloud compute snapshots delete "$snapshot" --project="$GCP_PROJECT" --quiet
    echo "Moved to $created_zone ($created_machine). The runs carry on by themselves in a minute or two."
}

setup_vm() {
    require_running_vm
    gcloud compute scp "$cloud_dir/setup_vm.sh" "$cloud_dir/run_on_vm.sh" "$GCP_VM:~/" \
        --project="$GCP_PROJECT" --zone="$GCP_ZONE"
    on_vm "bash ~/setup_vm.sh '$GCP_REPO_URL' '$GCP_BRANCH'"
}

push_data() {
    require_running_vm
    [ -d "$repo_dir/meg_data" ] || { echo "No meg_data/ here: make the MEG reference first"; exit 1; }
    refresh_ssh_config
    rsync -avz "$repo_dir/meg_data" "$SSH_HOST:$VM_REPO/"
    # Earlier runs, so the VM carries on from their latest generation.
    # A run that the VM still has at the top level, from before runs/, is carried on there.
    local run name at_top
    at_top=" $(on_vm "cd $VM_REPO && ls -d GA_data*/ 2> /dev/null" | tr -d '/' | tr '\n' ' ')"
    on_vm "mkdir -p $VM_REPO/runs"
    for run in "$repo_dir"/{runs/,}GA_data*_rec*/ "$repo_dir"/{runs/,}GA_data*_pooled/; do
        [ -d "$run" ] || continue
        name="$(basename "$run")"
        # (runs/ comes first here too)
        [ "$run" = "$repo_dir/$name/" ] && [ -d "$repo_dir/runs/$name" ] && continue
        if [[ "$at_top" == *" $name "* ]]; then
            rsync -avz "${run%/}" "$SSH_HOST:$VM_REPO/"
        else
            rsync -avz "${run%/}" "$SSH_HOST:$VM_REPO/runs/"
        fi
    done
    [ -f "$repo_dir/config.local.toml" ] && rsync -avz "$repo_dir/config.local.toml" "$SSH_HOST:$VM_REPO/"
    echo "Copied. Next: cloud/gcp.sh run"
}

start_runs() {
    require_running_vm
    # The arguments for per_recording.jl are saved on the VM, so a restart
    # after pre-emption uses the same ones. The service starts the runs again
    # whenever the VM boots, until `halt`. Runs already going are restarted
    # with the new arguments; they carry on from their latest finished
    # generation whenever they are asked for again.
    local quoted=""
    [ $# -gt 0 ] && quoted="$(printf '%q ' "$@")"
    # Bring the VM's code up to date first: new options (such as `pooled`)
    # only work once the VM has the per_recording.jl that knows them.
    on_vm "git -C $VM_REPO pull -q --ff-only origin $GCP_BRANCH || echo 'Could not update the code on the VM: run cloud/gcp.sh setup'"
    on_vm "echo $(printf '%q' "$quoted") > ~/ga_run_args && sudo systemctl enable ga-runs.service && sudo systemctl restart ga-runs.service"
    # Wait until per_recording.jl has said which runs it started (Julia takes
    # a minute to load), or the service has stopped, so a run that fails at
    # once shows its error here rather than going unnoticed.
    echo "Waiting for the runs to start (up to 3 minutes) ..."
    on_vm "for i in \$(seq 36); do \
               sleep 5; \
               tail -c 20000 $VM_REPO/per_recording.txt | tr -d '\\000' > /tmp/ga_run_tail; \
               sed -n '/^== .* starting per_recording.jl/h; /^== .* starting per_recording.jl/!H; \${x;p}' /tmp/ga_run_tail > /tmp/ga_run_latest; \
               grep -qE '^(Starting|Fitting) ' /tmp/ga_run_latest && break; \
               systemctl is-active -q ga-runs.service || break; \
           done; cat /tmp/ga_run_latest; \
           systemctl is-active -q ga-runs.service || echo 'The runs have STOPPED: see the error above.'"
    echo "Check with: cloud/gcp.sh status   (or cloud/gcp.sh log)"
}

# "9 days ago" for a time as gcloud writes it (2026-12-19T16:30:55.313-08:00).
time_ago() {
    local at seconds
    at="$(date -d "$1" +%s 2> /dev/null)" || { echo "$1"; return; }
    seconds=$(($(date +%s) - at))
    if   [ $seconds -lt 3600 ];   then echo "$((seconds / 60)) min ago"
    elif [ $seconds -lt 172800 ]; then echo "$((seconds / 3600)) h ago"
    else echo "$((seconds / 86400)) days ago"; fi
}

# show_status [-v]: the VM here, and what runs on it with cloud/status_on_vm.sh.
show_status() {
    local verbose=0 bold="" green="" red="" dim="" reset=""
    case "${1:-}" in
        "") ;;
        -v|--verbose) verbose=1 ;;
        *) echo "Usage: cloud/gcp.sh status [-v]"; exit 1 ;;
    esac
    if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
        bold=$'\e[1m' green=$'\e[32m' red=$'\e[31m' dim=$'\e[2m' reset=$'\e[0m'
    fi

    local state machine="" model="" kind="on demand"
    state="$(vm_state)"
    if [ "$state" = "NONE" ]; then
        echo "No VM called $GCP_VM found (project $GCP_PROJECT). Make it with: cloud/gcp.sh create"
        echo "(If you know it is there, gcloud may need a new login: gcloud auth login)"
        return
    fi
    read -r machine model <<< "$(gcloud_vm describe "$GCP_VM" \
        --format="value(machineType.basename(),scheduling.provisioningModel)")"
    [ "$model" = "SPOT" ] && kind="spot"
    local vm_line="$GCP_VM: $machine, $kind, $GCP_ZONE"

    if [ "$state" = "RUNNING" ]; then
        local settings
        settings="$(printf '%s=%q\n' VERBOSE "$verbose" VM_LINE "$vm_line" \
            BOLD "$bold" GREEN "$green" RED "$red" DIM "$dim" RESET "$reset")"
        # without gcloud's "Using private SSH key" line; its other messages stay
        on_vm "$settings"$'\n'"$(cat "$cloud_dir/status_on_vm.sh")" \
            2> >(grep -v '^Using private SSH key' >&2) | sed '/^Using private SSH key/d'
    elif [ "$state" = "TERMINATED" ]; then
        printf '%s%-13s%soff (only its disk is billed). Start it, and any runs you did not halt, with: cloud/gcp.sh start\n' "$bold" VM "$reset"
        echo "  $vm_line"
    else
        printf '%s%-13s%s%s: wait a minute and try again\n' "$bold" VM "$reset" "$state"
        echo "  $vm_line"
    fi

    # Only a spot VM can be pre-empted; an on-demand one may list some from when it was spot.
    [ "$kind" = "spot" ] || return 0
    local at times=""
    for at in $(gcloud compute operations list --project="$GCP_PROJECT" \
        --filter="operationType=compute.instances.preempted AND targetLink~/$GCP_VM\$" \
        --format="value(insertTime)" --sort-by=~insertTime --limit=3 2> /dev/null); do
        times+="${times:+, }$(time_ago "$at")"
    done
    [ -z "$times" ] || printf '\n%s%-13s%s%s\n' "$bold" "Pre-empted" "$reset" "$times"
}

follow_log() {
    require_running_vm
    if [ $# -gt 0 ]; then
        local folder="GA_data_rec$1"
        [ "$1" = "pooled" ] && folder="GA_data_pooled"
        [[ "$1" == GA_data* || "$1" == runs/GA_data* ]] && folder="${1#runs/}"
        on_vm "cd $VM_REPO; [ -d runs/$folder ] && cd runs; tail -n 40 -f $folder/console.txt"
    else
        on_vm "tail -n 40 -f $VM_REPO/per_recording.txt"
    fi
}

pull_results() {
    require_running_vm
    refresh_ssh_config
    # sweeps put in the new folder layout here (scripts/network/redraw_sweep.jl) are not
    # copied again: that would bring their old files back
    local tidied=() marker
    for marker in "$repo_dir"/{runs/,}Network_data/sweep_*/.tidied; do
        [ -f "$marker" ] && tidied+=("--exclude=/Network_data/$(basename "$(dirname "$marker")")/")
    done
    # The VM's top level first (runs from before runs/), then its runs/, which wins; all of it goes in runs/ here
    # (the VM may not have a runs/ yet)
    mkdir -p "$repo_dir/runs"
    on_vm "mkdir -p $VM_REPO/runs"
    local source
    for source in "$VM_REPO/" "$VM_REPO/runs/"; do
        rsync -avz ${tidied[@]+"${tidied[@]}"} --include="GA_data*_rec*/***" --include="GA_data*_pooled/***" --include="FC_fit*/***" \
            --include="Network_fit*/***" --include="Sweep_data*/***" \
            --include="Network_data/" --include="Network_data/sweep_*/" --include="Network_data/sweep_*/***" \
            --exclude="*" "$SSH_HOST:$source" "$repo_dir/runs/"
    done
    # The MEG reference the runs were scored against, which the plots need. Only
    # files missing here are copied: the ones already here are never replaced.
    mkdir -p "$repo_dir/meg_data"
    rsync -avz --ignore-existing --include="threshold/" --include="real_data_*.txt" \
        --include="threshold_settings.toml" --exclude="*" \
        "$SSH_HOST:$VM_REPO/meg_data/" "$repo_dir/meg_data/"
    rsync -avz "$SSH_HOST:$VM_REPO/per_recording.txt" "$repo_dir/per_recording_cloud.txt" || true
    echo "Copied into $repo_dir/runs/: GA_data*_rec*/, GA_data*_pooled/, FC_fit*/, Network_fit*/, Sweep_data*/ and Network_data/sweep_*/"
}

# List or delete run folders on the VM, with this computer's scripts/runs/clean_runs.py
# (the VM's code may be older). ssh -t, so that it can ask before deleting.
clean_vm() {
    require_running_vm
    refresh_ssh_config
    rsync -a "$repo_dir/scripts/runs/clean_runs.py" "$SSH_HOST:$VM_REPO/scripts/.clean_runs_from_here.py"
    ssh -t "$SSH_HOST" "python3 $VM_REPO/scripts/.clean_runs_from_here.py $([ $# -eq 0 ] || printf '%q ' "$@")"
}

# ---- FC fit next to the GA ---------------------------------------------------
# programs/fc_fit.jl as a second service (ga-fc-fit) on the same VM. It runs
# at nice 10 on FC_FIT_THREADS threads (default 8), so the GA runs keep
# priority and slow down only by the cores the fit takes. It restarts at boot
# like the GA (carrying on from its last generation) and switches the VM off
# when it ends and the GA runs have ended too.
FC_FIT_THREADS="${FC_FIT_THREADS:-8}"
DEFAULT_FC_FIT_ARGS=(--connectome.dir=data/connectome_mica_mics_schaefer100 --connectome.region_order=as_saved
                     --fc_fit.target=fmri --fc_fit.duration_ms=420000
                     '--fc_fit.local_parameters=["η_0E","η_0I","σE","σI"]' --fc_fit.population_size=60
                     --fc_fit.out_dir=FC_fit_mica_mics_local)

start_fc_fit() {
    require_running_vm
    refresh_ssh_config
    local connectomes=("$repo_dir"/data/connectome_mica_mics_*/)
    [ -d "${connectomes[0]}" ] || { echo "No data/connectome_mica_mics_*/ here: run bfit download_mica_mics first"; exit 1; }
    on_vm "mkdir -p $VM_REPO/data"
    for connectome in "${connectomes[@]}"; do rsync -az "${connectome%/}" "$SSH_HOST:$VM_REPO/data/"; done
    on_vm "git -C $VM_REPO pull -q --ff-only origin $GCP_BRANCH || echo 'Could not update the code on the VM: run cloud/gcp.sh setup'"
    [ $# -gt 0 ] || set -- "${DEFAULT_FC_FIT_ARGS[@]}"
    local quoted
    quoted="$(printf '%q ' "$@")"
    # the same Julia as the GA service
    on_vm "julia_bin=\$(systemctl show -p Environment ga-runs.service | grep -o 'JULIA_BIN=[^ ]*' | cut -d= -f2); \
           cp $VM_REPO/cloud/run_fc_fit_on_vm.sh ~/run_fc_fit_on_vm.sh && chmod +x ~/run_fc_fit_on_vm.sh; \
           printf '%s\n' '[Unit]' 'Description=JuliaBetaBurstsGA FC fit (programs/fc_fit.jl)' \
               'After=network-online.target' 'Wants=network-online.target' '' '[Service]' \
               \"User=\$(whoami)\" \"WorkingDirectory=\$HOME/$VM_REPO\" \"Environment=JULIA_BIN=\$julia_bin\" \
               'Environment=FC_FIT_THREADS=$FC_FIT_THREADS' \"ExecStart=\$HOME/run_fc_fit_on_vm.sh\" 'Restart=no' '' \
               '[Install]' 'WantedBy=multi-user.target' | sudo tee /etc/systemd/system/ga-fc-fit.service > /dev/null; \
           sudo systemctl daemon-reload; \
           echo $(printf '%q' "$quoted") > ~/fc_fit_args && sudo systemctl enable ga-fc-fit.service && \
           sudo systemctl restart ga-fc-fit.service"
    echo "Waiting for the FC fit to start (up to 3 minutes) ..."
    on_vm "for i in \$(seq 36); do sleep 5; \
               tail -n 30 $VM_REPO/fc_fit_console.txt | grep -q '^\(FC fit:\|Generation \)' && break; \
               systemctl is-active -q ga-fc-fit.service || break; \
           done; tail -n 12 $VM_REPO/fc_fit_console.txt; \
           systemctl is-active -q ga-fc-fit.service || echo 'The FC fit has STOPPED: see the error above.'"
    echo "Follow it with: cloud/gcp.sh fc-log    Results: cloud/gcp.sh pull (FC_fit_mica_mics_local/, a figure per generation)"
}

# ---- Jobs: the network fit and network sweeps --------------------------------
# A Julia program as its own service (ga-<name>) on the VM, next to the GA
# runs, run by cloud/run_job_on_vm.sh: at nice 10 on JOB_THREADS threads
# (default: every core), so GA runs on the same VM keep priority. Its
# arguments are saved on the VM, so it restarts at boot like the GA (the
# network fit carries on from its last generation; a sweep starts again). The
# VM switches itself off when it ends and nothing else is going.
JOB_THREADS="${JOB_THREADS:-auto}"

# Copy what the network programs need and the VM can't get from git: the
# connectome (or download it there) and network.local.toml. Update the code.
prepare_network_job() {
    require_running_vm
    refresh_ssh_config
    if compgen -G "$repo_dir/data/connectome/*.csv" > /dev/null; then
        on_vm "mkdir -p $VM_REPO/data"
        rsync -az "$repo_dir/data/connectome" "$SSH_HOST:$VM_REPO/data/"
    fi
    [ -f "$repo_dir/network.local.toml" ] && rsync -az "$repo_dir/network.local.toml" "$SSH_HOST:$VM_REPO/"
    on_vm "git -C $VM_REPO pull -q --ff-only origin $GCP_BRANCH || echo 'Could not update the code on the VM: run cloud/gcp.sh setup'"
    on_vm "ls $VM_REPO/data/connectome/*.csv > /dev/null 2>&1 || \
           (cd $VM_REPO && \$(systemctl show -p Environment ga-runs.service | grep -o 'JULIA_BIN=[^ ]*' | cut -d= -f2) \
                --project=. scripts/network/download_connectome.jl)"
}

# use_local_phenotype [ARGS...]: puts ARGS in the array job_args. If they have a
# --model.phenotype that is on this computer (a file, a Gen<g> folder or a run
# folder such as GA_data_pooled), the phenotype it means here is copied to
# Start_phenotype/ on the VM and used, so the VM's own copy of that run may be at another
# generation. Its run's config_latest.toml goes along: it has the output signal
# settings the phenotype was fitted with. A path that is only on the VM is left as it is.
use_local_phenotype() {
    job_args=()
    local arg path file folder staging
    for arg in "$@"; do
        path="${arg#--model.phenotype=}"
        if [ "$path" = "$arg" ] || { [ ! -e "$repo_dir/$path" ] && [ ! -e "$repo_dir/runs/$path" ] && [ ! -e "$repo_dir/archive/$path" ]; }; then
            [ "$path" = "$arg" ] || echo "$path is not on this computer: using the VM's"
            job_args+=("$arg")
            continue
        fi
        echo "Looking up the phenotype in $path ..."
        file="$("$repo_dir/run" best_phenotype "$arg" | tail -n 1)"
        [ -f "$repo_dir/$file" ] || { echo "Could not find the phenotype of $path"; exit 1; }
        staging="$(mktemp -d)"
        mkdir -p "$staging/$(dirname "$file")"
        cp "$repo_dir/$file" "$staging/$file"
        folder="$(dirname "$file")"
        while [ "$folder" != "." ] && [ ! -f "$repo_dir/$folder/config_latest.toml" ]; do folder="$(dirname "$folder")"; done
        [ "$folder" = "." ] || cp "$repo_dir/$folder/config_latest.toml" "$staging/$folder/"
        rsync -a "$staging/" "$SSH_HOST:$VM_REPO/Start_phenotype/"
        rm -r "$staging"
        echo "Starting from $file (copied to the VM)"
        job_args+=("--model.phenotype=Start_phenotype/$file")
    done
}

# start_job NAME SCRIPT [ARGS...]: (re)start SCRIPT as the service ga-NAME
# (NAME with - for _), output in NAME_console.txt, and show how it starts.
start_job() {
    local name="$1" script="$2"
    shift 2
    local service="ga-${name//_/-}" quoted
    quoted="$(printf '%q ' "$@")"
    # the same Julia as the GA service
    on_vm "julia_bin=\$(systemctl show -p Environment ga-runs.service | grep -o 'JULIA_BIN=[^ ]*' | cut -d= -f2); \
           cp $VM_REPO/cloud/run_job_on_vm.sh ~/run_job_on_vm.sh && chmod +x ~/run_job_on_vm.sh; \
           printf '%s\n' '[Unit]' 'Description=JuliaBetaBurstsGA $script' \
               'After=network-online.target' 'Wants=network-online.target' '' '[Service]' \
               \"User=\$(whoami)\" \"WorkingDirectory=\$HOME/$VM_REPO\" \"Environment=JULIA_BIN=\$julia_bin\" \
               'Environment=JOB_THREADS=$JOB_THREADS' \"ExecStart=\$HOME/run_job_on_vm.sh $name $script\" 'Restart=no' '' \
               '[Install]' 'WantedBy=multi-user.target' | sudo tee /etc/systemd/system/$service.service > /dev/null; \
           sudo systemctl daemon-reload; \
           echo $(printf '%q' "$quoted") > ~/${name}_args && sudo systemctl enable $service.service && \
           sudo systemctl restart $service.service"
    echo "Waiting for $script to start (up to 3 minutes) ..."
    on_vm "for i in \$(seq 36); do sleep 5; \
               tail -n 30 $VM_REPO/${name}_console.txt | grep -q '^\(Network fit\|Sweep of\|Parameter sweep\|Generation \)' && break; \
               systemctl is-active -q $service.service || break; \
           done; tail -n 12 $VM_REPO/${name}_console.txt; \
           systemctl is-active -q $service.service || echo '$script has STOPPED: see the error above.'"
}

# The network fit to the MEG burst distributions; identical nodes
# (no fitted regional spread) unless the arguments say otherwise.
start_network_fit() {
    prepare_network_job
    [[ " $* " == *"--fit.spread_parameters"* ]] || set -- '--fit.spread_parameters=[]' "$@"
    use_local_phenotype "$@"
    start_job network_fit programs/network_fit.jl "${job_args[@]}"
    echo "Follow it with: cloud/gcp.sh network-log    Results: cloud/gcp.sh pull (Network_fit*/)"
}

# A grid over coupling and velocity (scripts/network/network_sweep.jl) with the burst
# statistics on and 240 s runs like the MEG, unless the arguments say otherwise.
start_sweep() {
    prepare_network_job
    [[ " $* " == *"--sweep.bursts"* ]] || set -- --sweep.bursts=true "$@"
    [[ " $* " == *"--sweep.duration_ms"* ]] || set -- --sweep.duration_ms=240000 "$@"
    use_local_phenotype "$@"
    start_job network_sweep scripts/network/network_sweep.jl "${job_args[@]}"
    echo "Follow it with: cloud/gcp.sh sweep-log    Results: cloud/gcp.sh pull (Network_data/sweep_*/)"
}

# Single nodes with all parameters changed at once (programs/sweep.jl). The GA run it is centred on is on
# the VM already. A sweep that is started again with the same out_dir carries on.
start_param_sweep() {
    require_running_vm
    on_vm "git -C $VM_REPO pull -q --ff-only origin $GCP_BRANCH || echo 'Could not update the code on the VM: run cloud/gcp.sh setup'"
    start_job param_sweep programs/sweep.jl "$@"
    echo "Follow it with: cloud/gcp.sh param-sweep-log    Results: cloud/gcp.sh pull (Sweep_data*/)"
}

# ---- Budget guard: a budget that stops the VMs, not only emails -------------
# A budget publishes this month's spend to the Pub/Sub topic GUARD_TOPIC; the
# Cloud Function in cloud/budget_guard/ stops every running VM once the spend
# reaches the budget. Billing data lags by a few hours, so the spend can go
# a little over before the VMs stop.
GUARD_NAME="ga-budget-guard"
GUARD_TOPIC="ga-budget"

# The services, the Pub/Sub topic and the service account that the budget
# guard and the auto-restart functions share. Safe to run again.
make_function_basics() {
    local project_number
    project_number="$(gcloud projects describe "$GCP_PROJECT" --format='value(projectNumber)')"
    guard_account="$GUARD_NAME@$GCP_PROJECT.iam.gserviceaccount.com"

    echo "== Turning on the services the functions use (a minute or two)"
    gcloud services enable --project="$GCP_PROJECT" \
        billingbudgets.googleapis.com cloudbilling.googleapis.com pubsub.googleapis.com \
        cloudfunctions.googleapis.com run.googleapis.com cloudbuild.googleapis.com \
        eventarc.googleapis.com artifactregistry.googleapis.com cloudscheduler.googleapis.com

    echo "== Service account $guard_account (may start and stop VMs, nothing else)"
    gcloud iam service-accounts describe "$guard_account" --project="$GCP_PROJECT" > /dev/null 2>&1 ||
        gcloud iam service-accounts create "$GUARD_NAME" --project="$GCP_PROJECT" \
            --display-name="Starts and stops the GA VMs"
    for role in roles/compute.instanceAdmin.v1 roles/run.invoker; do
        gcloud projects add-iam-policy-binding "$GCP_PROJECT" --condition=None --quiet \
            --member="serviceAccount:$guard_account" --role="$role" > /dev/null
    done
    # New projects build functions as the default compute service account, which needs this role.
    gcloud projects add-iam-policy-binding "$GCP_PROJECT" --condition=None --quiet \
        --member="serviceAccount:$project_number-compute@developer.gserviceaccount.com" \
        --role="roles/cloudbuild.builds.builder" > /dev/null
}

# Make a Pub/Sub topic unless it exists.
make_topic() {
    gcloud pubsub topics describe "$1" --project="$GCP_PROJECT" > /dev/null 2>&1 ||
        gcloud pubsub topics create "$1" --project="$GCP_PROJECT"
}

# Deploy a Cloud Function from cloud/<folder>/main.py, run on messages to a topic.
deploy_function() {
    local name="$1" folder="$2" entry_point="$3" topic="$4"
    echo "== Cloud Function $name in ${GCP_ZONE%-*} (a few minutes the first time)"
    gcloud functions deploy "$name" --project="$GCP_PROJECT" --region="${GCP_ZONE%-*}" \
        --gen2 --runtime=python312 --source="$cloud_dir/$folder" \
        --entry-point="$entry_point" --trigger-topic="$topic" \
        --service-account="$guard_account" --trigger-service-account="$guard_account" \
        --set-env-vars="GCP_PROJECT_ID=$GCP_PROJECT,GA_MACHINE_TYPES=$(machine_types | tr '\n' ' ' | sed 's/ $//')" --memory=256Mi --max-instances=1 --quiet
}

install_budget_guard() {
    local amount="$1"
    local billing_account
    billing_account="$(gcloud billing projects describe "$GCP_PROJECT" --format='value(billingAccountName)')"
    billing_account="${billing_account#billingAccounts/}"
    [ -n "$billing_account" ] || { echo "Project $GCP_PROJECT has no billing account"; exit 1; }

    make_function_basics
    make_topic "$GUARD_TOPIC"
    deploy_function "$GUARD_NAME" budget_guard stop_vms_over_budget "$GUARD_TOPIC"

    echo "== Budget of $amount a month for project $GCP_PROJECT"
    # Spend before credits, so the free credit counts too: the guard caps what
    # you use, not only what reaches your card.
    local budget_flags=(--budget-amount="$amount" --calendar-period=month
        --credit-types-treatment=exclude-all-credits
        --filter-projects="projects/$GCP_PROJECT"
        --notifications-rule-pubsub-topic="projects/$GCP_PROJECT/topics/$GUARD_TOPIC")
    local existing
    existing="$(gcloud billing budgets list --billing-account="$billing_account" \
        --filter="displayName=$GUARD_NAME" --format='value(name)' | head -n 1)"
    if [ -n "$existing" ]; then
        # The thresholds were set when it was made (update has no --threshold-rule).
        gcloud billing budgets update "$existing" --billing-account="$billing_account" "${budget_flags[@]}"
    else
        gcloud billing budgets create --billing-account="$billing_account" \
            --display-name="$GUARD_NAME" "${budget_flags[@]}" \
            --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0
    fi
    echo
    echo "Done. Every running VM is stopped once this month's spend reaches $amount."
    echo "Billing data lags by a few hours, so it can go a little over first."
    echo "Check it works (stops any running VM): cloud/gcp.sh budget-guard test"
}

test_budget_guard() {
    local region="${GCP_ZONE%-*}"
    gcloud pubsub topics publish "$GUARD_TOPIC" --project="$GCP_PROJECT" \
        --message='{"budgetDisplayName":"test","costAmount":2,"budgetAmount":1,"currencyCode":"test"}'
    echo "Sent a pretend over-budget message. In a minute the guard's log should say so:"
    sleep 60
    gcloud functions logs read "$GUARD_NAME" --project="$GCP_PROJECT" --region="$region" --limit=10
}

# ---- Auto-restart after pre-emption -----------------------------------------
# Cloud Scheduler sends a message to RESTART_TOPIC every 10 minutes; the Cloud
# Function in cloud/auto_restart/ starts every VM whose last switch-off was a
# pre-emption (not a stop, not the runs finishing, not the budget guard).
RESTART_NAME="ga-auto-restart"
RESTART_TOPIC="ga-restart"

install_auto_restart() {
    make_function_basics
    make_topic "$RESTART_TOPIC"
    deploy_function "$RESTART_NAME" auto_restart restart_preempted_vms "$RESTART_TOPIC"

    echo "== Cloud Scheduler job $RESTART_NAME: every 10 minutes"
    local region="${GCP_ZONE%-*}"
    if gcloud scheduler jobs describe "$RESTART_NAME" --project="$GCP_PROJECT" --location="$region" > /dev/null 2>&1; then
        gcloud scheduler jobs resume "$RESTART_NAME" --project="$GCP_PROJECT" --location="$region"
    else
        gcloud scheduler jobs create pubsub "$RESTART_NAME" --project="$GCP_PROJECT" --location="$region" \
            --schedule="*/10 * * * *" --topic="$RESTART_TOPIC" --message-body="check"
    fi
    echo
    echo "Done. A pre-empted VM is started again within about 10 minutes, and the runs carry on."
    echo "A VM you stop, one whose runs finished, and one the budget guard stopped stay off."
    echo "See what it did: cloud/gcp.sh auto-restart log      Turn it off: cloud/gcp.sh auto-restart off"
}

auto_restart_command() {
    local region="${GCP_ZONE%-*}"
    case "${1:-}" in
        on)  install_auto_restart ;;
        off) gcloud scheduler jobs pause "$RESTART_NAME" --project="$GCP_PROJECT" --location="$region" &&
                 echo "Auto-restart paused. Turn it on again with: cloud/gcp.sh auto-restart on" ;;
        log) gcloud functions logs read "$RESTART_NAME" --project="$GCP_PROJECT" --region="$region" --limit=20 ;;
        *)   echo "Usage: cloud/gcp.sh auto-restart on|off|log"; exit 1 ;;
    esac
}

case "${1:-}" in
    create) create_vm ;;
    setup)  setup_vm ;;
    push)   push_data ;;
    run)    shift; start_runs "$@" ;;
    status) shift; show_status "$@" ;;
    log)    shift; follow_log "$@" ;;
    pull)   pull_results ;;
    fc-fit) shift; start_fc_fit "$@" ;;
    fc-log) require_running_vm; on_vm "tail -n 40 -f $VM_REPO/fc_fit_console.txt" ;;
    fc-halt) require_running_vm; on_vm "sudo systemctl disable --now ga-fc-fit.service" && echo "FC fit stopped; the GA runs carry on." ;;
    network-fit)  shift; start_network_fit "$@" ;;
    network-log)  require_running_vm; on_vm "tail -n 40 -f $VM_REPO/network_fit_console.txt" ;;
    clean) shift; clean_vm "$@" ;;
    network-halt) require_running_vm; on_vm "sudo systemctl disable --now ga-network-fit.service" && echo "Network fit stopped; anything else carries on." ;;
    sweep)        shift; start_sweep "$@" ;;
    param-sweep)  shift; start_param_sweep "$@" ;;
    param-sweep-log)  require_running_vm; on_vm "tail -n 40 -f $VM_REPO/param_sweep_console.txt" ;;
    param-sweep-halt) require_running_vm; on_vm "sudo systemctl disable --now ga-param-sweep.service" && echo "Parameter sweep stopped; anything else carries on." ;;
    sweep-log)    require_running_vm; on_vm "tail -n 40 -f $VM_REPO/network_sweep_console.txt" ;;
    sweep-halt)   require_running_vm; on_vm "sudo systemctl disable --now ga-network-sweep.service" && echo "Sweep stopped; anything else carries on." ;;
    start)  start_vm ;;
    move)   move_vm ;;
    halt)   require_running_vm; on_vm "sudo systemctl disable --now ga-runs.service" && echo "Runs stopped; the VM is still on (and billed)." ;;
    stop)   gcloud_vm stop "$GCP_VM" ;;
    delete) gcloud_vm delete "$GCP_VM" ;;
    auto-restart) shift; auto_restart_command "$@" ;;
    budget-guard)
            [ -n "${2:-}" ] || { echo "Usage: cloud/gcp.sh budget-guard AMOUNT   (or: budget-guard test)"; exit 1; }
            if [ "$2" = "test" ]; then test_budget_guard; else install_budget_guard "$2"; fi ;;
    ssh)    require_running_vm; gcloud compute ssh "$GCP_VM" --project="$GCP_PROJECT" --zone="$GCP_ZONE" ;;
    *)      sed -n '2,/^# Settings/p' "$0"; exit 1 ;;
esac
