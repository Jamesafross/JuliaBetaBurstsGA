"""Where runs are and where they save their generations, for the Python scripts.

A run folder (GA_data, GA_data_rec1, CMAES_from_ga, Network_fit, ...) keeps
its generations in a subfolder, run/generations/Gen<g>. Runs saved before
that keep them directly in the run folder (run/Gen<g>); both are read.
Same rules as src/io/generation_folders.jl. Also reads which MEG recording
a run was fitted to, and warns about missing MEG reference files.
"""

import os
import re

GENERATIONS_FOLDER = "generations"
RUNS_FOLDER = "runs"
ARCHIVE_FOLDER = "archive"
NOT_RUNS = ("data", "meg_data", "config")


def run_path(path):
    """Where a run (or a file in one) is, from the project folder: `Search_three` is `runs/Search_three`,
    or `Search_three` itself if it is still at the top level, from before runs/, or else
    `archive/Search_three`. Same rule as find_run in src/settings/project_paths.jl."""
    first = os.path.normpath(path).split(os.sep)[0]
    if os.path.isabs(path) or first in (RUNS_FOLDER, ARCHIVE_FOLDER, ".", "..", *NOT_RUNS):
        return path
    for folder in (RUNS_FOLDER, "", ARCHIVE_FOLDER):
        if os.path.exists(os.path.join(folder, first)):
            return os.path.join(folder, path)
    return os.path.join(RUNS_FOLDER, path)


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


def run_setting(run_dir, wanted_section, key, default):
    """One setting of a run, as text, from its config_latest.toml (`default` if it
    isn't set or there is no file)."""
    path = os.path.join(run_dir, "config_latest.toml")
    if not os.path.isfile(path):
        return default
    with open(path) as f:
        section = ""
        for line in f:
            line = line.strip()
            if line.startswith("["):
                section = line.strip("[]")
            elif section == wanted_section and re.match(key + r"\s*=", line):
                return line.split("=")[1].split("#")[0].strip().strip('"')
    return default


def network_fit_settings(run_dir):
    """The [fit] settings of a network fit, as {name: text}, from the network.toml it
    saved ({} for a run without one, e.g. the GA)."""
    path = os.path.join(run_dir, "network.toml")
    settings, section = {}, ""
    if not os.path.isfile(path):
        return settings
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line.startswith("["):
                section = line.strip("[]")
            elif section == "fit" and "=" in line:
                name, value = line.split("=", 1)
                settings[name.strip()] = value.strip().strip('"')
    return settings


def run_recording(run_dir):
    """The MEG recording a run was fitted to ([fitness] recording; 0: all recordings)."""
    return int(run_setting(run_dir, "fitness", "recording", "0"))


def meg_reference_dir(run_dir):
    """Folder of the MEG reference a run was fitted to: each burst method
    ([bursts] method) has its own, meg_data for the HMM and meg_data/threshold,
    unless the run names another one ([fitness] reference).
    Same rule as src/bursts/meg_reference.jl."""
    reference = run_setting(run_dir, "fitness", "reference", "")
    if reference:
        return os.path.join("meg_data", reference)
    method = run_setting(run_dir, "bursts", "method", "hmm")
    return "meg_data" if method == "hmm" else os.path.join("meg_data", method)


def warn_missing_meg(meg_dir, missing):
    """Say which MEG reference files could not be read, and how to get them back."""
    print(f"WARNING: no values read from {', '.join(missing)} in {os.path.abspath(meg_dir)}, "
          "so the plot has no MEG values for them.")
    print("  meg_data/ is not in git. Get the files back with `cloud/gcp.sh pull` (from the cloud VM, "
          "while it is on)\n  or make them again with `bfit make_meg_reference`.")


# a generation folder has one of these once the generation is finished
FINISHED_FILES = ("gen_info.json", "cmaes_state.json", "fit_state.json")


def search_runs(run_dir):
    """The CMA-ES runs of a search folder (CMAES_1, CMAES_2, ...), or `run_dir` itself if it is not one."""
    if not os.path.isdir(run_dir) or generation_folders(run_dir):
        return [run_dir]
    numbers = sorted(int(name[6:]) for name in os.listdir(run_dir) if re.fullmatch(r"CMAES_\d+", name))
    if not numbers and os.path.isdir(os.path.join(run_dir, "Sweep")):
        raise SystemExit(f"{run_dir}: the search is still at its screen or sweep, there is no CMA-ES generation yet")
    return [os.path.join(run_dir, f"CMAES_{k}") for k in numbers] or [run_dir]


def is_finished(gen_dir):
    """Whether a generation folder has one of the files written at the end of a generation."""
    return any(os.path.isfile(os.path.join(gen_dir, name)) for name in FINISHED_FILES)


def last_finished_generation(run_dir):
    """Number of the last finished generation of a run (None if there is none)."""
    return max((gen for gen, folder in generation_folders(run_dir).items() if is_finished(folder)), default=None)


def recording_parts(run_dir):
    """[(MEG recording, first trial, step), ...]: which of a phenotype's trials are compared with which recording (0: all). One
    entry, except in a fit with a gate or thalamic input per recording ([gate] or [thalamus] mode), or scored against each
    recording one by one ([fitness] recordings), whose trials take turns."""
    n = int(run_setting(run_dir, "fitness", "recordings", "0"))
    for section in ("gate", "thalamus"):
        if run_setting(run_dir, section, "mode", "off") in ("per_recording", "loop"):
            n = int(run_setting(run_dir, section, "recordings", "3"))
    if n > 1:
        return [(k + 1, k, n) for k in range(n)]
    return [(run_recording(run_dir), 0, 1)]


def fitted_regions(run_dir):
    """0 if a run was fitted to all MEG regions, otherwise ([fitness] regions = "long") the burst duration in ms that
    a region's bursts have to exceed on average."""
    if run_setting(run_dir, "fitness", "regions", "all") != "long":
        return 0.0
    return float(run_setting(run_dir, "fitness", "long_burst_ms", "230"))
