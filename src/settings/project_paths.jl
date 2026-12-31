# Where the paths in the settings and on the command line are (out_dir = "GA_data",
# start = "Search_three", dir = "data/connectome", ...).

"""The folder of the project that every run writes its output folder in."""
const RUNS_FOLDER = "runs"

"""Where runs that are done with can be put. They can be read by name, but nothing new is written to one (see `find_run`)."""
const ARCHIVE_FOLDER = "archive"

"""The folder of the project with the log files."""
const LOGS_FOLDER = "logs"

"""Folders of the project that hold data or settings, never runs (also when they don't exist yet)."""
const NOT_RUNS = ("data", "meg_data", "config")

"""
    path_in_project(project_root, path) -> String

Where `path` is in the project folder `project_root`; an absolute path stays as it is.

Runs are in `runs/`, and are named without it: `Search_three/CMAES_1` is `runs/Search_three/CMAES_1`.
A run that is still at the top level, from before `runs/` (31 Dec 2026), is found there, and is
carried on there. A name that doesn't exist yet is a new run, so it goes in `runs/`. Everything
else that exists (`meg_data/...`, `config/nodes/...`) is in the project folder itself.
Same rule as `run_folder` in bin/bfit. To read a run, use `find_run`.
"""
function path_in_project(project_root::AbstractString, path::AbstractString)
    isabspath(path) && return String(path)
    at_top = joinpath(project_root, path)
    first_folder = first(splitpath(normpath(path)))
    first_folder in (RUNS_FOLDER, ARCHIVE_FOLDER, ".", "..", NOT_RUNS...) && return at_top
    ispath(joinpath(project_root, RUNS_FOLDER, first_folder)) && return joinpath(project_root, RUNS_FOLDER, path)
    return ispath(joinpath(project_root, first_folder)) ? at_top : joinpath(project_root, RUNS_FOLDER, path)
end

"""
    find_run(project_root, path) -> String

Where to read `path` from: as `path_in_project`, and a run that is in neither place is looked for in
`archive/`. Never for an `out_dir`: a new run with the name of an archived one is a new run.
Same rule as `run_path` in scripts/shared/run_folders.py.
"""
function find_run(project_root::AbstractString, path::AbstractString)
    found = path_in_project(project_root, path)
    isabspath(path) && return found
    first_folder = first(splitpath(normpath(path)))
    first_folder in (RUNS_FOLDER, ARCHIVE_FOLDER, ".", "..", NOT_RUNS...) && return found
    is_there(folder) = ispath(joinpath(project_root, folder, first_folder))
    return is_there(ARCHIVE_FOLDER) && !is_there(RUNS_FOLDER) && !is_there("") ? joinpath(project_root, ARCHIVE_FOLDER, path) : found
end
