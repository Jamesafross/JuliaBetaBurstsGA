#!/usr/bin/env bash
# Run the per-recording GA on a Google Cloud spot VM, from your own computer.
#
#   cloud/gcp.sh create        make the spot VM (it starts at once)
#   cloud/gcp.sh setup         install Julia, clone the repo, install the packages (~20 min, once)
#   cloud/gcp.sh push          copy meg_data/, GA_data_rec*/ and config.local.toml up to the VM
#   cloud/gcp.sh run [ARGS]    start programs/per_recording.jl on the VM (ARGS go to it, e.g. --ga.num_generations=200)
#   cloud/gcp.sh status        is the VM running, was it pre-empted, which generation each run is at
#   cloud/gcp.sh log [K]       follow per_recording.txt, or GA_data_rec<K>/console.txt
#   cloud/gcp.sh pull          copy GA_data_rec*/ back here (only what changed)
#   cloud/gcp.sh start         start the VM again after a pre-emption: the runs carry on by themselves
#   cloud/gcp.sh halt          stop the runs and keep the VM (still billed while it is on)
#   cloud/gcp.sh stop          switch the VM off (only the disk is billed, about $5 a month)
#   cloud/gcp.sh delete        delete the VM and its disk: nothing is billed any more. Pull first!
#   cloud/gcp.sh ssh           log in to the VM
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
[ -f "$cloud_dir/gcp.env" ] && source "$cloud_dir/gcp.env"
[ -n "$GCP_PROJECT" ] || GCP_PROJECT="$(gcloud config get-value project 2> /dev/null)"
[ -n "$GCP_PROJECT" ] || { echo "No Google Cloud project: run 'gcloud init' or set GCP_PROJECT in cloud/gcp.env"; exit 1; }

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

create_vm() {
    # Spot VM: 60-90% cheaper, but Google can take it back at any time. On
    # pre-emption it is stopped, not deleted (--instance-termination-action=STOP),
    # so the disk and the GA output stay; `start` brings it back.
    gcloud_vm create "$GCP_VM" \
        --machine-type="$GCP_MACHINE" \
        --provisioning-model=SPOT \
        --instance-termination-action=STOP \
        --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
        --boot-disk-size="${GCP_DISK_GB}GB" --boot-disk-type=pd-balanced
    echo "Created $GCP_VM. Next: cloud/gcp.sh setup   (wait ~30 s for it to boot first)"
}

setup_vm() {
    gcloud compute scp "$cloud_dir/setup_vm.sh" "$cloud_dir/run_on_vm.sh" "$GCP_VM:~/" \
        --project="$GCP_PROJECT" --zone="$GCP_ZONE"
    on_vm "bash ~/setup_vm.sh '$GCP_REPO_URL' '$GCP_BRANCH'"
}

push_data() {
    [ -d "$repo_dir/meg_data" ] || { echo "No meg_data/ here: make the MEG reference first"; exit 1; }
    refresh_ssh_config
    rsync -avz "$repo_dir/meg_data" "$SSH_HOST:$VM_REPO/"
    # Earlier runs, so the VM carries on from their latest generation.
    for run in "$repo_dir"/GA_data_rec*/; do
        [ -d "$run" ] && rsync -avz "${run%/}" "$SSH_HOST:$VM_REPO/"
    done
    [ -f "$repo_dir/config.local.toml" ] && rsync -avz "$repo_dir/config.local.toml" "$SSH_HOST:$VM_REPO/"
    echo "Copied. Next: cloud/gcp.sh run"
}

start_runs() {
    # The arguments for per_recording.jl are saved on the VM, so a restart
    # after pre-emption uses the same ones. The service starts the runs again
    # whenever the VM boots, until `halt`.
    local quoted=""
    [ $# -gt 0 ] && quoted="$(printf '%q ' "$@")"
    on_vm "echo $(printf '%q' "$quoted") > ~/ga_run_args && sudo systemctl enable --now ga-runs.service && sleep 5 && tail -n 20 $VM_REPO/per_recording.txt"
    echo "Running. Check with: cloud/gcp.sh status   (or cloud/gcp.sh log)"
}

show_status() {
    local state
    state="$(vm_state)"
    echo "VM $GCP_VM ($GCP_MACHINE, $GCP_ZONE): $state"
    gcloud compute operations list --project="$GCP_PROJECT" \
        --filter="operationType=compute.instances.preempted AND targetLink~/$GCP_VM\$" \
        --format="value(insertTime)" --sort-by=~insertTime --limit=3 2> /dev/null |
        sed 's/^/  pre-empted at /'
    if [ "$state" = "RUNNING" ]; then
        on_vm "systemctl is-active ga-runs.service | sed 's/^/  runs: /'; \
               for d in $VM_REPO/GA_data_rec*/; do \
                   [ -d \"\$d/generations\" ] || continue; \
                   echo \"  \$(basename \$d): \$(ls \$d/generations | sort -V | tail -n 1)\"; \
               done; uptime"
    elif [ "$state" = "TERMINATED" ]; then
        echo "  Switched off (pre-empted, finished, or stopped). cloud/gcp.sh start carries on the runs."
    fi
}

follow_log() {
    if [ $# -gt 0 ]; then
        on_vm "tail -n 40 -f $VM_REPO/GA_data_rec$1/console.txt"
    else
        on_vm "tail -n 40 -f $VM_REPO/per_recording.txt"
    fi
}

pull_results() {
    refresh_ssh_config
    rsync -avz --include="GA_data_rec*/***" --exclude="*" "$SSH_HOST:$VM_REPO/" "$repo_dir/"
    rsync -avz "$SSH_HOST:$VM_REPO/per_recording.txt" "$repo_dir/per_recording_cloud.txt" || true
    echo "Copied into $repo_dir/GA_data_rec*/"
}

case "${1:-}" in
    create) create_vm ;;
    setup)  setup_vm ;;
    push)   push_data ;;
    run)    shift; start_runs "$@" ;;
    status) show_status ;;
    log)    shift; follow_log "$@" ;;
    pull)   pull_results ;;
    start)  gcloud_vm start "$GCP_VM" && echo "Started: the runs carry on by themselves in a minute or two." ;;
    halt)   on_vm "sudo systemctl disable --now ga-runs.service" && echo "Runs stopped; the VM is still on (and billed)." ;;
    stop)   gcloud_vm stop "$GCP_VM" ;;
    delete) gcloud_vm delete "$GCP_VM" ;;
    ssh)    gcloud compute ssh "$GCP_VM" --project="$GCP_PROJECT" --zone="$GCP_ZONE" ;;
    *)      sed -n '2,20p' "$0"; exit 1 ;;
esac
