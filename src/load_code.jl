# Loads all the code (types and functions) without reading the settings or starting the log,
# so tests can use it on its own. src/setup/init.jl includes this.

include(joinpath(@__DIR__, "types.jl"))

# The folders of src/ in the order they are loaded: a constant or type must come before the files that need it.
const SOURCE_FOLDERS = ("io", "settings", "model", "bursts", "fitness", "ga", "search", "network")

for folder in SOURCE_FOLDERS
    for file in sort(readdir(joinpath(@__DIR__, folder)))
        endswith(file, ".jl") && include(joinpath(@__DIR__, folder, file))
    end
end
