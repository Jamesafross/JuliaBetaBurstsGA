#!/usr/bin/env python3
"""List the output folders of runs, and delete the ones you name.

    bfit clean_runs                          # only lists them, oldest first
    bfit clean_runs Network_fit_drives       # deletes this one, after asking
    bfit clean_runs 'sweep_20261222*' 3 5    # patterns, or numbers from the list
    cloud/gcp.sh clean [the same]                          # the same on the cloud VM

Nothing is deleted without showing what will go and a typed "yes". Only the folders in
runs/ (and in runs/Network_data/), and older runs that are still at the top level of the project
(`bfit move_runs` moves them), can be deleted, never code, MEG data or the connectome.
GA folders (GA_data*) have to be named in full: a pattern never matches them.

A folder that is in use is refused: one that a running Julia program of this project
names in its command or has written to since it started, and, on the VM, one that
a service would carry on with at the next start.
"""

import argparse
import datetime
import fnmatch
import glob
import os
import re
import shutil
import subprocess
import sys



def project_folder():
    """The project's folder: the first one above this file with a Project.toml (cloud/gcp.sh runs a copy of this file)."""
    folder = os.path.dirname(os.path.abspath(__file__))
    while not os.path.isfile(os.path.join(folder, "Project.toml")):
        parent = os.path.dirname(folder)
        if parent == folder:
            sys.exit("this script is not inside the project folder")
        folder = parent
    return folder


REPO_DIR = project_folder()
RUNS_FOLDER = "runs"
# the names of runs at the top level, where they were before runs/
RUN_FOLDERS = ["GA_data", "GA_data_*", "CMAES_*", "ABC_*", "Search_*", "Sweep_data*", "Rescore_data*", "Network_fit*",
               "Pipeline_network_fit*", "FC_fit*", "FC_sweep", "Network_data/*"]

# the VM's services (cloud/gcp.sh): the file with each one's arguments, the folders it uses when
# they name none, and the command that stops it
SERVICES = {
    "ga-runs": (None, ["GA_data*_rec*", "GA_data*_pooled"], "halt"),
    "ga-fc-fit": ("fc_fit_args", ["FC_fit"], "fc-halt"),
    "ga-network-fit": ("network_fit_args", ["Network_fit"], "network-halt"),
    "ga-param-sweep": ("param_sweep_args", ["Sweep_data"], "param-sweep-halt"),
}


# ---- What there is -----------------------------------------------------------

def run_folder_names():
    """Every run folder, as a path from the project folder. Links are left out."""
    names = set()
    for pattern in [*RUN_FOLDERS, f"{RUNS_FOLDER}/*", f"{RUNS_FOLDER}/Network_data/*"]:
        for path in glob.glob(os.path.join(REPO_DIR, pattern)):
            if os.path.isdir(path) and not os.path.islink(path):
                names.add(os.path.relpath(path, REPO_DIR))
    # its runs are listed one by one
    return names - {os.path.join(RUNS_FOLDER, "Network_data")}


def short_name(name):
    """A run folder's name as it is given to a program: without runs/."""
    return name[len(RUNS_FOLDER) + 1:] if name.startswith(RUNS_FOLDER + os.sep) else name


def size_and_last_change(folder):
    """Total size in bytes and the time of the newest file (of the folder itself if it is empty)."""
    size, newest = 0, 0.0
    for parent, _, files in os.walk(folder):
        for name in files:
            try:
                info = os.lstat(os.path.join(parent, name))
            except FileNotFoundError:       # a run may be replacing its files right now
                continue
            size += info.st_size
            newest = max(newest, info.st_mtime)
    return size, newest or os.path.getmtime(folder)


def contents(folder):
    """A few words on what a run folder holds: generations, or the grid and settings of a sweep."""
    generations = [int(match.group(1)) for parent in (folder, os.path.join(folder, "generations")) if os.path.isdir(parent)
                   for match in (re.fullmatch(r"Gen(\d+)", name) for name in os.listdir(parent)) if match]
    if generations:
        return f"up to generation {max(generations)}"
    if os.path.basename(folder).startswith("sweep_"):
        finished = os.path.isfile(os.path.join(folder, "sweep_results.csv"))
        normalisation = ""
        config = os.path.join(folder, "network.toml")
        if os.path.isfile(config):
            with open(config) as f:
                match = re.search(r'^weight_normalisation = "(\w+)"', f.read(), re.MULTILINE)
            normalisation = f", {match.group(1)}" if match else ""
        return ("finished" if finished else "not finished") + normalisation
    return ""


def describe_size(n_bytes):
    for unit in ("B", "KB", "MB"):
        if n_bytes < 1000:
            return f"{n_bytes:.0f} {unit}"
        n_bytes /= 1000
    return f"{n_bytes:.1f} GB"


def list_runs():
    """One dict per run folder, oldest first."""
    runs = []
    for name in run_folder_names():
        size, changed = size_and_last_change(os.path.join(REPO_DIR, name))
        runs.append({"name": name, "size": size, "changed": changed})
    return sorted(runs, key=lambda run: (run["changed"], run["name"]))


# ---- What is in use ----------------------------------------------------------

def running_programs():
    """(start time, command line) of every Julia program of this project that is running."""
    programs = []
    with open("/proc/stat") as f:
        boot_time = next(float(line.split()[1]) for line in f if line.startswith("btime"))
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                command = f.read().decode(errors="replace").replace("\0", " ")
            words = command.split()
            if not words or not os.path.basename(words[0]).startswith("julia") or ".jl" not in command:
                continue
            folder = os.readlink(f"/proc/{pid}/cwd")
            if REPO_DIR not in command and folder != REPO_DIR and not folder.startswith(REPO_DIR + os.sep):
                continue
            with open(f"/proc/{pid}/stat") as f:
                start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        except (FileNotFoundError, ProcessLookupError, PermissionError):    # ended meanwhile, or not ours
            continue
        programs.append((boot_time + start_ticks / os.sysconf("SC_CLK_TCK"), command))
    return programs


def names_folder(command, name):
    """True if a command line names this folder (and not only one that starts the same)."""
    return re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", command) is not None


def service_reasons(names):
    """{folder: reason} for the folders that a service of the VM would carry on with."""
    reasons = {}
    if shutil.which("systemctl") is None:
        return reasons
    for service, (args_file, default_folders, stop_command) in SERVICES.items():
        if subprocess.run(["systemctl", "is-enabled", "-q", f"{service}.service"], stderr=subprocess.DEVNULL).returncode != 0:
            continue
        args = ""
        if args_file and os.path.isfile(os.path.expanduser(f"~/{args_file}")):
            with open(os.path.expanduser(f"~/{args_file}")) as f:
                args = f.read()
        for name in names:
            is_default = ".out_dir=" not in args and any(fnmatch.fnmatch(short_name(name), folder) for folder in default_folders)
            if is_default or names_folder(args, short_name(name)):
                reasons[name] = f"{service} uses it at each start: cloud/gcp.sh {stop_command} first"
    return reasons


def folders_in_use(runs):
    """{folder: reason} for the folders that must not be deleted now."""
    reasons = service_reasons([run["name"] for run in runs])
    for start_time, command in running_programs():
        script = re.search(r"[\w-]+\.jl", command).group()
        for run in runs:
            # 5 s: the start time from /proc is a little rough
            if run["changed"] >= start_time - 5 or names_folder(command, short_name(run["name"])):
                reasons[run["name"]] = f"in use by {script}, which is running"
    return reasons


# ---- Choosing and deleting ---------------------------------------------------

def choose(runs, wanted):
    """The runs that `wanted` (names, patterns or numbers from the list) stand for; stops if one matches nothing."""
    chosen = []
    for text in wanted:
        text = text.rstrip("/")
        if text.isdigit():
            matches = [runs[int(text) - 1]] if 1 <= int(text) <= len(runs) else []
        else:
            matches = [run for run in runs if text in (run["name"], short_name(run["name"]), os.path.basename(run["name"]))]
            if not matches:
                matches = [run for run in runs if not short_name(run["name"]).startswith("GA_data") and
                           (fnmatch.fnmatch(short_name(run["name"]), text) or fnmatch.fnmatch(run["name"], text) or fnmatch.fnmatch(os.path.basename(run["name"]), text))]
        if not matches:
            hint = " (GA folders have to be named in full)" if text.startswith("GA") else ""
            sys.exit(f"No run folder matches {text}{hint}. Nothing was deleted.")
        chosen += [run for run in matches if run not in chosen]
    return chosen


def print_runs(runs, in_use, numbers):
    width = max(len(run["name"]) for run in runs)
    for number, run in zip(numbers, runs):
        date = datetime.datetime.fromtimestamp(run["changed"]).strftime("%Y-%m-%d %H:%M")
        notes = [contents(os.path.join(REPO_DIR, run["name"])), "IN USE" if run["name"] in in_use else ""]
        print(f"{number:>4}  {run['name']:<{width}}  {describe_size(run['size']):>8}  {date}  "
              + "  ".join(note for note in notes if note))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="folders to delete: names, patterns in quotes, or numbers from the list")
    args = parser.parse_args()

    runs = list_runs()
    if not runs:
        sys.exit(f"No run folders in {REPO_DIR}")
    in_use = folders_in_use(runs)
    if not args.runs:
        print(f"Run folders in {REPO_DIR}, oldest first:")
        print_runs(runs, in_use, range(1, len(runs) + 1))
        print(f"Total {describe_size(sum(run['size'] for run in runs))}. "
              "To delete some, give their names or numbers; it asks first.")
        for name, reason in in_use.items():
            print(f"  {name}: {reason}")
        return

    chosen = choose(runs, args.runs)
    for run in [run for run in chosen if run["name"] in in_use]:
        print(f"Keeping {run['name']}: {in_use[run['name']]}")
        chosen.remove(run)
    if not chosen:
        sys.exit("Nothing to delete.")
    print(f"These will be deleted from {REPO_DIR}, for good:")
    print_runs(chosen, in_use, [runs.index(run) + 1 for run in chosen])
    try:
        answer = input(f"Delete {len(chosen)} folder(s), {describe_size(sum(run['size'] for run in chosen))}? Type yes: ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().lower() != "yes":
        sys.exit("\nNothing was deleted.")
    for run in chosen:
        # look again: a run may have started while the question was open
        reason = folders_in_use([{**run, "changed": size_and_last_change(os.path.join(REPO_DIR, run["name"]))[1]}])
        if reason:
            print(f"Keeping {run['name']}: {reason[run['name']]}")
            continue
        shutil.rmtree(os.path.join(REPO_DIR, run["name"]))
        print(f"Deleted {run['name']}")


if __name__ == "__main__":
    main()
