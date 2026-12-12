# The GA's data types and the table of model parameters: their order in a
# chromosome, their allowed ranges, and which are coded on a log scale.

"""
Parameters of the neural mass model (E = excitatory, I = inhibitory; XY =
from population Y onto X, e.g. κSEI is the synaptic coupling from I to E).

- `σE`, `σI`: noise amplitudes of the Ornstein-Uhlenbeck inputs
- `τxE`, `τxI`: time constants of those inputs (ms)
- `κSXY`: synaptic coupling strengths
- `αXY`: synaptic rate constants (1/ms)
- `κVEE`, `κVEI`, `κVII`: gap-junction (voltage) coupling strengths
- `VsynXY`: synaptic reversal potentials
- `ΔE`, `ΔI`: widths of the excitability distributions
- `η_0E`, `η_0I`: centres of the excitability distributions
- `τE`, `τI`: membrane time constants (ms)
"""
@with_kw struct MassModelParameters
    σE::Float64
    σI::Float64
    τxE::Float64
    τxI::Float64
    κSEE::Float64
    κSIE::Float64
    κSEI::Float64
    κSII::Float64
    αEE::Float64
    αIE::Float64
    αEI::Float64
    αII::Float64
    κVEE::Float64
    κVEI::Float64
    κVII::Float64
    VsynEE::Float64
    VsynIE::Float64
    VsynEI::Float64
    VsynII::Float64
    ΔE::Float64
    ΔI::Float64
    η_0E::Float64
    η_0I::Float64
    τE::Float64
    τI::Float64
end

"""The order of the parameters in a chromosome and in `param_vec`."""
const GA_PARAM_ORDER = (
    :σE, :σI, :τxE, :τxI,
    :κSEE, :κSIE, :κSEI, :κSII,
    :αEE, :αIE, :αEI, :αII,
    :κVEE, :κVEI, :κVII,
    :VsynEE, :VsynIE, :VsynEI, :VsynII,
    :ΔE, :ΔI, :η_0E, :η_0I, :τE, :τI,
)

"""(lowest, highest) allowed value of each parameter."""
const PARAM_BOUNDS = Dict{Symbol,Tuple{Float64,Float64}}(
    # noise inputs
    :σE     => (0.0001, 0.1),
    :σI     => (0.0001, 0.1),
    :τxE    => (10.0, 60.0),
    :τxI    => (10.0, 60.0),

    # synaptic coupling strengths
    :κSEE   => (0.0, 20.0),
    :κSIE   => (0.0, 20.0),
    :κSEI   => (0.0, 20.0),
    :κSII   => (0.0, 20.0),

    # synaptic rate constants
    :αEE    => (0.01, 1.0),
    :αIE    => (0.01, 1.0),
    :αEI    => (0.01, 1.0),
    :αII    => (0.01, 1.0),

    # gap-junction (voltage) coupling strengths
    :κVEE   => (0.0, 0.4),
    :κVEI   => (0.0, 0.4),
    :κVII   => (0.0, 0.8),

    # synaptic reversal potentials
    :VsynEE => (0.0, 20.0),
    :VsynIE => (0.0, 20.0),
    :VsynEI => (-20.0, 0.0),
    :VsynII => (-20.0, 0.0),

    # population excitability and membrane time constants
    :ΔE     => (0.02, 1.0),
    :ΔI     => (0.02, 1.0),
    :η_0E   => (-5.0, 10.0),
    :η_0I   => (-5.0, 10.0),
    :τE     => (5.0, 20.0),
    :τI     => (5.0, 20.0),
)

"""
Parameters coded as genes on a log10 scale by default (they span more than
a decade from a positive lower bound); see src/ga/genotype_coding.jl and
`[genotype] log_scale` in config.toml.
"""
const DEFAULT_LOG_SCALED = (:σE, :σI, :αEE, :αIE, :αEI, :αII, :ΔE, :ΔI)

"""
One candidate in the GA.

- `params`: the model parameters
- `param_vec`: the same values as a vector, in `GA_PARAM_ORDER`
- `chromosome`: the parameters coded as genes in [0, 1]
- `fitness_history`: its fitness in every generation it was evaluated
- `generations`: generation counter saved with the phenotype (not updated
  by the GA at present; kept so old JSON files still load)
- `birth_generation`: the generation it was created in
- `elite`: whether it was carried over unchanged as an elite
"""
mutable struct Phenotype
    params::MassModelParameters
    param_vec::Vector{Float64}
    chromosome::Vector{Float64}
    fitness_history::Vector{Float64}
    generations::Int
    birth_generation::Int
    elite::Bool
end

"""
Simulation settings: the Euler-Maruyama step `dt` (ms), the simulated
`time_span` (start, end), the times at which the output is kept
(`time_range`), and the number of trials per phenotype.
"""
struct SolverParameters
    dt::Float64
    time_span::Tuple{Float64, Float64}
    time_range::AbstractVector{Float64}
    num_trials::Int
end

"""
The best mean fitness seen so far, and for how many generations it has not
improved (drives the adaptive mutation).
"""
mutable struct ProgressState
    best_so_far::Float64
    stagnation::Int
end
