"""Auto-restart: start a VM again after Google pre-empts it.

Cloud Scheduler sends a message every 10 minutes to the Pub/Sub topic this
Cloud Function listens on. Each time, every switched-off (TERMINATED) VM in
the project is checked, and started again only if the last thing that
switched it off was a pre-emption. A VM is left off when:

- it was stopped on purpose (`cloud/gcp.sh stop`, the console, or the budget
  guard): the last operation is a "stop";
- its runs finished and it switched itself off (cloud/run_on_vm.sh): the last
  operation is a "guestTerminate";
- the budget guard has marked it over budget (label ga-budget-stopped), even if
  it was pre-empted before the guard got to it.

Once the VM boots, the ga-runs service carries the runs on from their latest
generation. If Google has no spare machine of that type, the start fails and
is tried again 10 minutes later.

Deployed by `cloud/gcp.sh auto-restart on` (see docs/src/cloud.md).
"""

import os

import functions_framework
from google.cloud import compute_v1

PROJECT_ID = os.environ["GCP_PROJECT_ID"]

BUDGET_LABEL = "ga-budget-stopped"

# Operations that switch a VM on or off; the latest of these says why it is off.
ON_OFF_OPERATIONS = {
    "compute.instances.preempted",
    "compute.instances.guestTerminate",
    "stop",
    "suspend",
    "start",
    "resume",
    "insert",
}


def switched_off_vms(client):
    """(zone, vm) of every TERMINATED VM in the project."""
    for zone_path, zone_list in client.aggregated_list(project=PROJECT_ID):
        for vm in zone_list.instances:
            if vm.status == "TERMINATED":
                yield zone_path.split("/")[-1], vm


def last_on_off_operation(operations, zone, vm):
    """Type of the latest operation that switched the VM on or off ("" if none)."""
    request = compute_v1.ListZoneOperationsRequest(
        project=PROJECT_ID, zone=zone, filter=f"targetId = {vm.id}")
    found = [op for op in operations.list(request=request)
             if op.operation_type in ON_OFF_OPERATIONS]
    if not found:
        return ""
    return max(found, key=lambda op: op.insert_time).operation_type


@functions_framework.cloud_event
def restart_preempted_vms(cloud_event):
    """Start every VM whose last switch-off was a pre-emption."""
    instances = compute_v1.InstancesClient()
    operations = compute_v1.ZoneOperationsClient()
    for zone, vm in switched_off_vms(instances):
        if vm.labels.get(BUDGET_LABEL):
            print(f"{vm.name}: off, over budget: left off")
            continue
        last = last_on_off_operation(operations, zone, vm)
        if last != "compute.instances.preempted":
            print(f"{vm.name}: off, last operation '{last}': left off")
            continue
        print(f"{vm.name}: pre-empted, starting it again in {zone}")
        try:
            instances.start(project=PROJECT_ID, zone=zone, instance=vm.name).result(timeout=120)
            print(f"{vm.name}: started")
        except Exception as error:   # e.g. no spare capacity: try again next time
            print(f"{vm.name}: could not start ({error}); will try again")
