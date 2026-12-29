# Paths in the settings (out_dir = "GA_data", start = "GA_data/generations/Gen70", ...)
# are relative to the project folder unless they are absolute.

"""
    path_in_project(project_root, path) -> String

`path` itself if it is absolute, otherwise `path` inside the project folder
`project_root`.
"""
path_in_project(project_root::AbstractString, path::AbstractString) =
    isabspath(path) ? path : joinpath(project_root, path)
