"""Budget guard: switch off every running VM in the project once the month's
spend reaches the budget.

A Google Cloud budget publishes its current spend to a Pub/Sub topic several
times a day; this Cloud Function gets each of those messages. When the cost so
far is at or above the budget amount it stops (not deletes) every running VM,
so only their disks are billed from then on. A VM started again while the
spend is still over the budget is stopped at the next message (within an hour
or so). The budget resets at the start of each month.

Deployed by `cloud/gcp.sh budget-guard AMOUNT` (see docs/src/cloud.md).
"""

import base64
import json
import os

import functions_framework
from google.cloud import compute_v1

PROJECT_ID = os.environ["GCP_PROJECT_ID"]


def running_vms(client):
    """(zone, name) of every running VM in the project."""
    for zone_path, zone_list in client.aggregated_list(project=PROJECT_ID):
        for vm in zone_list.instances:
            if vm.status == "RUNNING":
                yield zone_path.split("/")[-1], vm.name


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
    for zone, name in running_vms(client):
        print(f"Over budget: stopping {name} in {zone}")
        client.stop(project=PROJECT_ID, zone=zone, instance=name)
        stopped += 1
    print(f"Stopped {stopped} VM(s)" if stopped else "Over budget, but no VM is running")
