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
generation. If Google has no spare machine of that type in the VM's zone, the
other machine types in GA_MACHINE_TYPES are tried there (the disk stays as it
is); if none has room, it is tried again 10 minutes later. Moving the VM to
another zone is left to `cloud/gcp.sh start`, which you run yourself.

Deployed by `cloud/gcp.sh auto-restart on` (see docs/src/cloud.md).
"""

import os

import functions_framework
from google.cloud import compute_v1

PROJECT_ID = os.environ["GCP_PROJECT_ID"]

# Machine types to try in turn when the VM's own type has no room (from cloud/gcp.env).
MACHINE_TYPES = os.environ.get("GA_MACHINE_TYPES", "").split()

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
        start_with_fallback(instances, zone, vm)


def is_capacity_error(error):
    """True if the start failed for lack of machines or quota, not for another reason."""
    text = str(error).lower()
    return any(word in text for word in ("stockout", "resource_pool_exhausted",
                                         "does not have enough resources", "quota"))


def try_start(instances, zone, vm):
    """Start the VM; True if it started, False if there was no room."""
    try:
        instances.start(project=PROJECT_ID, zone=zone, instance=vm.name).result(timeout=120)
        return True
    except Exception as error:
        if not is_capacity_error(error):
            raise
        print(f"{vm.name}: no room ({error})")
        return False


def start_with_fallback(instances, zone, vm):
    """Start the VM, trying the other machine types in its zone if its own has no room."""
    current = vm.machine_type.split("/")[-1]
    try:
        if try_start(instances, zone, vm):
            print(f"{vm.name}: started as {current}")
            return
        for machine in MACHINE_TYPES:
            if machine == current:
                continue
            request = compute_v1.InstancesSetMachineTypeRequest(
                machine_type=f"zones/{zone}/machineTypes/{machine}")
            instances.set_machine_type(project=PROJECT_ID, zone=zone, instance=vm.name,
                                       instances_set_machine_type_request_resource=request).result(timeout=120)
            if try_start(instances, zone, vm):
                print(f"{vm.name}: started as {machine}")
                return
        print(f"{vm.name}: no room for any machine type in {zone}; will try again "
              f"(cloud/gcp.sh start moves it to another zone)")
    except Exception as error:
        print(f"{vm.name}: could not start ({error}); will try again")
