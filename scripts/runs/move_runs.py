#!/usr/bin/env python3
"""Move the runs at the top level of the project into runs/, and the old logs into logs/.

    bfit move_runs --dry-run     # only shows what would move
    bfit move_runs

Runs are written to runs/ since 31 Dec 2026. Older ones are still found at the top level, so this
is only for tidiness; every command finds them by the same name afterwards. Nothing is deleted or
replaced, and archive/ is left alone. A run that is in use, or that has the name of one in runs/ already, stays where it is.
"""

import argparse
import os
import subprocess

import clean_runs
from clean_runs import REPO_DIR, RUNS_FOLDER

# other output that was written to the top level
OTHER_OUTPUT = ["Network_data", "associations", "dynamics_output", "burst_method_comparison.csv", "compare_optimisers.png"]
# what the programs of a run save in its folder, so that runs with other names are recognised too
FILES_OF_A_RUN = ["config_latest.toml", "network.toml", "generations", "Sweep/config_latest.toml", "CMAES_1/config_latest.toml"]


def is_tracked(name):
    """True if git has files in this folder, so it is not a run."""
    return subprocess.run(["git", "-C", REPO_DIR, "ls-files", "--", name], capture_output=True, text=True).stdout != ""


def output_at_top_level():
    """The names at the top level that are runs or other output. Links are left out."""
    names = {name.split(os.sep)[0] for name in clean_runs.run_folder_names()} | set(OTHER_OUTPUT)
    for name in os.listdir(REPO_DIR):
        if any(os.path.exists(os.path.join(REPO_DIR, name, file)) for file in FILES_OF_A_RUN):
            names.add(name)
    names -= {RUNS_FOLDER, "data", "meg_data", "config", "logs", "archive"}
    return sorted(name for name in names if os.path.exists(os.path.join(REPO_DIR, name))
                  and not os.path.islink(os.path.join(REPO_DIR, name)) and not is_tracked(name))


def move(name, folder, dry_run):
    target = os.path.join(REPO_DIR, folder, name)
    if os.path.lexists(target):
        print(f"  {name} stays: there is a {folder}/{name} already")
        return
    print(f"  {name} -> {folder}/{name}")
    if not dry_run:
        os.makedirs(os.path.join(REPO_DIR, folder), exist_ok=True)
        os.rename(os.path.join(REPO_DIR, name), target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="only show what would move")
    args = parser.parse_args()

    names = output_at_top_level()
    in_use = {}
    if names:
        runs = [{"name": name, "changed": clean_runs.size_and_last_change(os.path.join(REPO_DIR, name))[1]} for name in names]
        in_use = clean_runs.folders_in_use(runs)
    for name in names:
        if name in in_use:
            print(f"  {name} stays: {in_use[name]}. Run this again when it has ended")
        else:
            move(name, RUNS_FOLDER, args.dry_run)
    # a running program would go on writing to the old place
    logs = [] if clean_runs.running_programs() else sorted(
        name for name in os.listdir(REPO_DIR) if name.endswith(("_log.txt", "_log.txt.old"))
        or name in ("gen_info.json", "per_recording_pid.txt"))
    for name in logs:
        move(name, "logs", args.dry_run)
    if not names and not logs:
        print("Nothing to move: there are no runs or logs at the top level.")
    elif args.dry_run:
        print("Nothing was moved (--dry-run).")


if __name__ == "__main__":
    main()
