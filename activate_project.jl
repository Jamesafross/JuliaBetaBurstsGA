# Lets every script run as plain `julia script.jl` from anywhere: it switches
# to this folder's Project.toml (the same as `julia --project=.`) and warns
# if Julia was started on one thread. Included first by init.jl,
# init_network.jl and the scripts that don't use them.

import Pkg

if Base.active_project() != joinpath(@__DIR__, "Project.toml")
    Pkg.activate(@__DIR__; io = devnull)
end

# The thread count is fixed when Julia starts, so it can't be set here.
if Threads.nthreads() == 1
    @warn "Julia is running on 1 thread, so trials run one at a time. Start it with " *
          "`julia -t auto ...`, or add `export JULIA_NUM_THREADS=auto` to ~/.bashrc " *
          "so plain `julia ...` uses every core."
end
