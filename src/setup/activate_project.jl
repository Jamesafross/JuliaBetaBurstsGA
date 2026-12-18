# Lets every script run as plain `julia script.jl` from anywhere: it switches
# to the repository's Project.toml (the same as `julia --project=.`) and warns
# if Julia was started on one thread. Included first by init.jl,
# init_network.jl and the scripts that don't use them.

import Pkg

let repository = normpath(joinpath(@__DIR__, "..", ".."))
    if Base.active_project() != joinpath(repository, "Project.toml")
        Pkg.activate(repository; io = devnull)
    end
end

# The thread count is fixed when Julia starts, so it can't be set here.
# (per_recording.jl needs no threads itself and sets SINGLE_THREAD_OK.)
if Threads.nthreads() == 1 && !@isdefined(SINGLE_THREAD_OK)
    @warn "Julia is running on 1 thread, so trials run one at a time. Start it with " *
          "`julia -t auto ...`, or add `export JULIA_NUM_THREADS=auto` to ~/.bashrc " *
          "so plain `julia ...` uses every core."
end
