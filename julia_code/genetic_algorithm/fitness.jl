"""
    read_burst_stat(path) -> Vector{Float64}

Read a burst statistics file (any shape) as a vector, dropping NaN/Inf
values (trials or regions with no bursts, or whose HMM collapsed to one
state). Throws if nothing finite is left.
"""
function read_burst_stat(path::AbstractString)
    v = filter(isfinite, vec(Float64.(readdlm(path))))
    isempty(v) && throw(ArgumentError("no finite values in $path"))
    return v
end

function calculate_fitness(meg_data_dir::AbstractString, model_data_dir::AbstractString)
    total = 0.0
    for suffix in (BURST_STAT_SUFFIXES.duration, BURST_STAT_SUFFIXES.power,
                   BURST_STAT_SUFFIXES.num_bursts)
        real  = read_burst_stat(joinpath(meg_data_dir, "real_data_$(suffix).txt"))
        model = read_burst_stat(joinpath(model_data_dir, "pop_current_$(suffix).txt"))
        total += EMD(real, model)
    end
    return total
end


function EMD(real_data::AbstractVector{<:Real}, model_data::AbstractVector{<:Real})
    return wasserstein1d(real_data, model_data; p = 1)
end
