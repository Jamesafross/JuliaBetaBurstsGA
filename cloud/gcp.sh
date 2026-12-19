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
#   cloud/gcp.sh start         start the VM again (after a pre-emption, stop or budget stop): the runs carry on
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
    for run in "$repo_dir"/GA_data_rec*/; do
        [ -d "$run" ] && rsync -avz "${run%/}" "$SSH_HOST:$VM_REPO/"
    done
    [ -f "$repo_dir/config.local.toml" ] && rsync -avz "$repo_dir/config.local.toml" "$SSH_HOST:$VM_REPO/"
    echo "Copied. Next: cloud/gcp.sh run"
}

start_runs() {
    require_running_vm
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
    require_running_vm
    if [ $# -gt 0 ]; then
        on_vm "tail -n 40 -f $VM_REPO/GA_data_rec$1/console.txt"
    else
        on_vm "tail -n 40 -f $VM_REPO/per_recording.txt"
    fi
}

pull_results() {
    require_running_vm
    refresh_ssh_config
    rsync -avz --include="GA_data_rec*/***" --exclude="*" "$SSH_HOST:$VM_REPO/" "$repo_dir/"
    rsync -avz "$SSH_HOST:$VM_REPO/per_recording.txt" "$repo_dir/per_recording_cloud.txt" || true
    echo "Copied into $repo_dir/GA_data_rec*/"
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
        --set-env-vars="GCP_PROJECT_ID=$GCP_PROJECT" --memory=256Mi --max-instances=1 --quiet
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
    status) show_status ;;
    log)    shift; follow_log "$@" ;;
    pull)   pull_results ;;
    start)  gcloud_vm remove-labels "$GCP_VM" --labels=ga-budget-stopped > /dev/null 2>&1 || true
            gcloud_vm start "$GCP_VM" && echo "Started: the runs carry on by themselves in a minute or two." ;;
    halt)   require_running_vm; on_vm "sudo systemctl disable --now ga-runs.service" && echo "Runs stopped; the VM is still on (and billed)." ;;
    stop)   gcloud_vm stop "$GCP_VM" ;;
    delete) gcloud_vm delete "$GCP_VM" ;;
    auto-restart) shift; auto_restart_command "$@" ;;
    budget-guard)
            [ -n "${2:-}" ] || { echo "Usage: cloud/gcp.sh budget-guard AMOUNT   (or: budget-guard test)"; exit 1; }
            if [ "$2" = "test" ]; then test_budget_guard; else install_budget_guard "$2"; fi ;;
    ssh)    require_running_vm; gcloud compute ssh "$GCP_VM" --project="$GCP_PROJECT" --zone="$GCP_ZONE" ;;
    *)      sed -n '2,24p' "$0"; exit 1 ;;
esac
