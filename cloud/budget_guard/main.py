"""Budget guard: switch off every running VM in the project once the month's
spend reaches the budget.

A Google Cloud budget publishes its current spend to a Pub/Sub topic several
times a day; this Cloud Function gets each of those messages. When the cost so
far is at or above the budget amount it stops (not deletes) every running VM,
so only their disks are billed from then on, and labels every VM
ga-budget-stopped, so the auto-restart (cloud/auto_restart/) leaves them off
even if one was pre-empted first. `cloud/gcp.sh start` removes the label. A VM
started again while the spend is still over the budget is stopped at the next
message (within an hour or so). The budget resets at the start of each month.

Deployed by `cloud/gcp.sh budget-guard AMOUNT` (see docs/src/cloud.md).
"""

import base64
import json
import os

import functions_framework
from google.cloud import compute_v1

PROJECT_ID = os.environ["GCP_PROJECT_ID"]


BUDGET_LABEL = "ga-budget-stopped"


def all_vms(client):
    """(zone, vm) of every VM in the project, on or off."""
    for zone_path, zone_list in client.aggregated_list(project=PROJECT_ID):
        for vm in zone_list.instances:
            yield zone_path.split("/")[-1], vm


def mark_over_budget(client, zone, vm):
    """Label the VM so the auto-restart does not start it again."""
    if vm.labels.get(BUDGET_LABEL):
        return
    labels = dict(vm.labels)
    labels[BUDGET_LABEL] = "yes"
    client.set_labels(project=PROJECT_ID, zone=zone, instance=vm.name,
                      instances_set_labels_request_resource=compute_v1.InstancesSetLabelsRequest(
                          labels=labels, label_fingerprint=vm.label_fingerprint))


@functions_framework.cloud_event
def stop_vms_over_budget(cloud_event):
    """Read one budget message and stop the VMs if the spend is over budget."""
    message = json.loads(base64.b64decode(cloud_event.data["message"]["data"]))
    cost = float(message["costAmount"])
    budget = float(message["budgetAmount"])
    currency = message.get("currencyCode", "")
    print(f"Spend this month {cost:.2f} of budget {budget:.2f} {currency}")
    if cost < budget:
        return

    client = compute_v1.InstancesClient()
    stopped = 0
    is_test = message.get("budgetDisplayName") == "test"   # from `budget-guard test`: stop, but don't label
    for zone, vm in all_vms(client):
        if not is_test:
            mark_over_budget(client, zone, vm)
        if vm.status == "RUNNING":
            print(f"Over budget: stopping {vm.name} in {zone}")
            client.stop(project=PROJECT_ID, zone=zone, instance=vm.name)
            stopped += 1
    print(f"Stopped {stopped} VM(s)" if stopped else "Over budget, but no VM is running")
