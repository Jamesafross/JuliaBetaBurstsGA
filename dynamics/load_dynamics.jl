# Loads the GA code (without reading config.toml or starting the GA log)
# and the drive-plane analysis code in dynamics/src. Included by the
# dynamics scripts and tests; run them with --project=dynamics.

using LinearAlgebra, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3, TOML,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2, StaticArrays
using ForwardDiff
using Logging: with_logger, NullLogger
using Accessors: @optic
using HomotopyContinuation: @var, System
import HomotopyContinuation
using BifurcationKit
using HMMMAR: hmm_burst_detect_and_stats

const PENALTY_FITNESS = 1e9

include(joinpath(@__DIR__, "..", "src", "load_code.jl"))

for file in ("deterministic_model.jl", "steady_states.jl", "attractors.jl",
             "drive_plane.jl", "drive_scans.jl", "continuation.jl", "noisy_trajectories.jl",
             "plots.jl")
    include(joinpath(@__DIR__, "src", file))
end

"""
    load_phenotype_params(path) -> MassModelParameters

The model parameters saved in a phenotype JSON file (GA_data, CMAES_data or
Sweep_data `phenotype<i>.json`).
"""
function load_phenotype_params(path::AbstractString)
    saved = open(JSON3.read, path)
    return vector_to_params(Float64.(saved.param_vec))
end
