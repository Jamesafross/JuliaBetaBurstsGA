"""Where a run saves its generations, for the Python plot scripts.

A run folder (GA_data, GA_data_rec1, CMAES_from_ga, Network_fit, ...) keeps
its generations in a subfolder, run/generations/Gen<g>. Runs saved before
that keep them directly in the run folder (run/Gen<g>); both are read.
Same rules as src/io/generation_folders.jl.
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
