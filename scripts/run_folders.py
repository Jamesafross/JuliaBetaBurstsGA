"""Where a run saves its generations, for the Python plot scripts.

A run folder (GA_data, GA_data_rec1, CMAES_from_ga, Network_fit, ...) keeps
its generations in a subfolder, run/generations/Gen<g>. Runs saved before
that keep them directly in the run folder (run/Gen<g>); both are read.
Same rules as src/io/generation_folders.jl. Also reads which MEG recording
a run was fitted to, and warns about missing MEG reference files.
"""

import os
import re

GENERATIONS_FOLDER = "generations"


def generation_dir(run_dir, gen):
    """Folder of generation `gen`: run/generations/Gen<gen>, or the old
    run/Gen<gen> if only that one exists."""
    new_layout = os.path.join(run_dir, GENERATIONS_FOLDER, f"Gen{gen}")
    old_layout = os.path.join(run_dir, f"Gen{gen}")
    return old_layout if os.path.isdir(old_layout) and not os.path.isdir(new_layout) else new_layout


def generation_folders(run_dir):
    """{generation number: folder} for every Gen<g> folder of a run, both layouts."""
    found = {}
    for parent in (run_dir, os.path.join(run_dir, GENERATIONS_FOLDER)):
        if not os.path.isdir(parent):
            continue
        for name in os.listdir(parent):
            match = re.fullmatch(r"Gen(\d+)", name)
            if match and os.path.isdir(os.path.join(parent, name)):
                found.setdefault(int(match.group(1)), os.path.join(parent, name))
    return found


def run_recording(run_dir):
    """The MEG recording a run was fitted to: [fitness] recording in the run's
    config_latest.toml (0, all recordings, if it isn't set or there is no file)."""
    path = os.path.join(run_dir, "config_latest.toml")
    if not os.path.isfile(path):
        return 0
    with open(path) as f:
        section = ""
        for line in f:
            line = line.strip()
            if line.startswith("["):
                section = line.strip("[]")
            elif section == "fitness" and re.match(r"recording\s*=", line):
                return int(line.split("=")[1].split("#")[0])
    return 0


def warn_missing_meg(meg_dir, missing):
    """Say which MEG reference files could not be read, and how to get them back."""
    print(f"WARNING: no values read from {', '.join(missing)} in {os.path.abspath(meg_dir)}, "
          "so the plot has no MEG values for them.")
    print("  meg_data/ is not in git. Get the files back with `cloud/gcp.sh pull` (from the cloud VM, "
          "while it is on)\n  or make them again with `./run scripts/make_meg_reference.jl`.")
