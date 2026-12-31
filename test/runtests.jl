# Tests for JuliaBetaBurstsGA.
#
#   bfit test                    everything (about five minutes)
#   bfit test search network     only test_search.jl and test_network.jl

include(joinpath(@__DIR__, "..", "src", "setup", "activate_project.jl"))
using Test
using TOML, LinearAlgebra, StaticArrays, Random, Parameters, Dates, MAT, DelimitedFiles, JSON3,
      ProgressMeter, Statistics, DSP, StatsBase, JLD2

const PENALTY_FITNESS = 1e9
const SAVE_TIMESERIES = false
const burst_options = (method = :hmm, hmm = (seed = 1,), threshold = NamedTuple())
const fitness_options = NamedTuple()

include(joinpath(@__DIR__, "..", "src", "load_code.jl"))

logger_init(mktempdir())

# The original in-place model equations (used with StochasticDiffEq before),
# kept as a reference for the hand-written Euler-Maruyama.
function reference_f!(du, u, p, t)
    @unpack σE, σI, τxE, τxI,
    κSEE, κSIE, κSEI, κSII,
    αEE, αIE, αEI, αII,
    κVEE, κVEI, κVII,
    VsynEE, VsynIE, VsynEI, VsynII, ΔE, ΔI, η_0E, η_0I, τE, τI = p

    κVIE = κVEI;

    rE = u[1]
    rI = u[2]
    vE = u[3]
    vI = u[4]
    pEE = u[5]
    gEE = u[6]
    pIE = u[7]
    gIE = u[8]
    pEI = u[9]
    gEI = u[10]
    pII = u[11]
    gII = u[12]
    #rE
    du[1] = (1.0 / τE) * (-gEE * rE - gEI * rE - κVEE * rE - κVEI * rE + 2.0 * rE * vE + (ΔE / (τE * π)))
    #rI
    du[2] = (1.0 / τI) * (-gII * rI - gIE * rI - κVIE * rI - κVII * rI + 2.0 * rI * vI + (ΔI / (τI * π)))
    #vE
    du[3] = (1.0 / τE) * (gEE * (VsynEE - vE) + gEI * (VsynEI - vE) + κVEI * (vI - vE) - (τE^2.0) * (π^2.0) * (rE^2) + vE^2.0 + η_0E + u[13])
    #vI
    du[4] = (1.0 / τI) * (gIE * (VsynIE - vI) + gII * (VsynII - vI) + κVIE * (vE - vI) - (τI^2.0) * (π^2.0) * (rI^2) + vI^2.0 + η_0I + u[14])
    #pEE
    du[5] = αEE * (-pEE + κSEE * rE)
    #gEE
    du[6] = αEE * (-gEE + pEE)
    #pIE
    du[7] = αIE * (-pIE + κSIE * rE)
    #gIE
    du[8] = αIE * (-gIE + pIE)
    #pEI
    du[9] = αEI * (-pEI + κSEI * rI)
    #gEI
    du[10] = αEI * (-gEI + pEI)
    #pII
    du[11] = αII * (-pII + κSII * rI)
    #gII
    du[12] = αII * (-gII + pII)

    du[13] = -u[13] / τxE

    du[14] = -u[14] / τxI


end



"""Signal with 20 Hz bursts of random length in pink-ish noise."""
function bursty_signal(n, fs; rng)
    x = cumsum(randn(rng, n)) .* 0.02
    x .-= range(x[1], x[end]; length = n)
    t = (0:n-1) ./ fs
    on = falses(n)
    i = 1
    while i < n
        i += round(Int, fs * (0.5 + 1.5 * rand(rng)))
        len = round(Int, fs * (0.1 + 0.3 * rand(rng)))
        on[i:min(i + len, n)] .= true
        i += len
    end
    return x .+ 0.3 .* randn(rng, n) .+ 2.0 .* on .* sin.(2π * 20 .* t)
end

const TEST_FILES = ("model", "settings", "bursts", "threshold", "fitness", "ga", "search", "gate", "basal_ganglia", "network", "hcp")
const chosen_tests = isempty(ARGS) ? TEST_FILES : Tuple(ARGS)
issubset(chosen_tests, TEST_FILES) || error("choose tests from: $(join(TEST_FILES, ", "))")

@testset "JuliaBetaBurstsGA" begin
    for name in chosen_tests
        include(name == "threshold" ? joinpath(@__DIR__, "..", "ThresholdBursts", "test", "runtests.jl") :
                                      joinpath(@__DIR__, "test_$name.jl"))
    end
end
