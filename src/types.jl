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

The rest describes an optional third population S, slow inhibition as from
somatostatin (SOM) cells, which E excites and which inhibits E and I (I then
stands for the fast, parvalbumin (PV) cells). It is absent while
`κSSE`, `κSES` and `κSIS` are 0, the default:

- `σS`, `τxS`: its noise input
- `κSSE`, `κSES`, `κSIS`: synaptic coupling from E to S, S to E and S to I
- `αSE`: rate constant of the synapses from E onto S; `αS`: of those from S onto E;
  `αIS`: of those from S onto I, which are faster. Left out, it is `αS`, as in nodes saved before it existed
- `VsynSE`: reversal potential of the synapses from E onto S. Those of S reverse
  where the ones of I do, at `VsynEI` on E and `VsynII` on I: both are GABA-A synapses
- `ΔS`, `η_0S`, `τS`: as for E and I
- `κSSI`: synaptic coupling from I to S. These synapses have the time course (`αII`) and reversal
  potential (`VsynII`) of those from I onto I: both are GABA-A synapses of PV cells on interneurons
- `κVSS`: gap-junction coupling between S cells
- `κAE`, `τAE`: spike-frequency adaptation of E, a slow potassium current that E's own firing builds up and that
  lowers its drive: its strength and time constant (ms), α and τ_A of Gast, Schmidt & Knösche (2020)

There are no synapses from S onto S and no gap junctions between I and S: neither is
found in cortex, or hardly (see `THREE_POPULATION_BOUNDS`).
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
    σS::Float64 = 0.0
    τxS::Float64 = 20.0
    κSSE::Float64 = 0.0
    κSES::Float64 = 0.0
    κSIS::Float64 = 0.0
    αSE::Float64 = 0.4
    αS::Float64 = 0.1
    VsynSE::Float64 = 10.0
    ΔS::Float64 = 1.0
    η_0S::Float64 = 0.0
    τS::Float64 = 20.0
    κSSI::Float64 = 0.0
    κVSS::Float64 = 0.0
    αIS::Float64 = αS
    κAE::Float64 = 0.0
    τAE::Float64 = 100.0
end

"""Whether the node has the third population S: whether S is connected to anything."""
has_third_population(params) = params.κSSE != 0 || params.κSES != 0 || params.κSIS != 0

"""
The parameters of the two-population model, in the order they have in `param_vec` and in a
chromosome (which leaves out any held fixed; see `fitted_params`). With three populations
the ones in `THIRD_POPULATION_PARAMS` follow (`param_order`).
"""
const GA_PARAM_ORDER = (
    :σE, :σI, :τxE, :τxI,
    :κSEE, :κSIE, :κSEI, :κSII,
    :αEE, :αIE, :αEI, :αII,
    :κVEE, :κVEI, :κVII,
    :VsynEE, :VsynIE, :VsynEI, :VsynII,
    :ΔE, :ΔI, :η_0E, :η_0I, :τE, :τI,
)

"""
What came on 29 Dec 2026: inhibition of S by I, gap junctions between S cells, and a time course of
its own for the synapses from S onto I. Runs from before do not have them (`set_slow_inputs!`): there the first
two are 0 and `αIS` is `αS`. They come after S's other parameters, so the saved values of those runs are still in the right places.
"""
const SLOW_INPUT_PARAMS = (:κSSI, :κVSS, :αIS)

"""
The spike-frequency adaptation of E, also from 29 Dec 2026. Nodes from before have none (κAE is 0), and
runs from before are carried on without it (`set_adaptation!`). Last of all, for the same reason.
"""
const ADAPTATION_PARAMS = (:κAE, :τAE)

"""The parameters only a node with three populations has, in order (see `GA_PARAM_ORDER`): those of S, then the adaptation of E."""
const THIRD_POPULATION_PARAMS = (:σS, :τxS, :κSSE, :κSES, :κSIS, :αSE, :αS, :VsynSE, :ΔS, :η_0S, :τS, SLOW_INPUT_PARAMS..., ADAPTATION_PARAMS...)

"""Every parameter of the model, those of the third population last."""
const ALL_PARAMS = (GA_PARAM_ORDER..., THIRD_POPULATION_PARAMS...)

"""
(lowest, highest) allowed value of each parameter, for the number of populations in use:
these are the two-population model's, and `set_populations!` puts in
`THREE_POPULATION_BOUNDS` when there are three.
"""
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
    :αIE    => (0.01, 2.0),     # upper 1 → 2 /ms (2026-12-13): GA pinned it at 1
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
    :ΔI     => (1.0, 2.0),      # upper 1 → 2 (2026-12-13): GA had it at 0.84. Lower 0.02 → 1
                                # (2026-12-21): with little spread the I population rings at its own
                                # firing rate (damping ∝ ΔI) and makes beta without E; see e_beta.jl
    :η_0E   => (-5.0, 10.0),
    :η_0I   => (-5.0, 10.0),
    :τE     => (5.0, 20.0),
    :τI     => (5.0, 20.0),
)

"""The two-population model's bounds, to go back to (`set_populations!`)."""
const TWO_POPULATION_BOUNDS = copy(PARAM_BOUNDS)

"""
The bounds that differ with three populations. With two, I stands for all inhibition and
its time constants may be anything from fast to slow. With three, each population must keep
its own time scale, or the GA can swap their roles (a slow I and a fast S). The ranges are
around measured values, and no overlap is allowed where the order matters: I has the fastest
membrane, and every synapse of I is faster than those of S onto E.

Membrane time constants (rat cortex, Karagiannis et al. 2009, J Neurosci 29:3642): pyramidal
35 ± 10 ms, fast-spiking PV 16 ± 6, Martinotti-like SOM 24 ± 9; basket cells 11 ± 2 elsewhere
(PMC4753277). They are shorter in vivo, where synaptic input makes the membrane leakier, so the
ranges reach below them.

Synapses are measured by their decay time constant, but here each follows
α² t exp(-αt), which falls from its peak to 1/e of it in 2.15 / α. So α = 2.15 / decay:

| synapse | measured decay | range here |
| --- | --- | --- |
| E to E | AMPA, about as onto SOM cells | 2.9-8.6 ms |
| E to I | 2.9 ms (basket cells, PMC4753277) | 1.4-5.4 ms |
| E to S | 5.1 ms (Martinotti cells, same) | 2.9-10.8 ms |
| I to E | 5.0-8.7 ms (PV, hippocampus, Schulz et al. 2018, Nat Commun 9:3576) | 4.8-11.9 ms |
| I to I | taken as no slower than I to E | 2.2-8.6 ms |
| S to E | 10-21 ms (SOM, same) | 12.6-30.7 ms |
| S to I | 2.8 ms (SOM to FS, Ma et al. 2012, J Neurosci 32:983) | 2.2-8.6 ms |
| I to S | 2.5 ms (FS to SOM, same) | as I to I |

Connections that certainly exist between the populations, and from I onto itself, have a strength of at least 2, a tenth
of the range, so that a fit cannot do without them. The 2 is a choice, not a measurement. Recurrent excitation (κSEE)
and I to S may be 0: within a region the first is sparse, and the second is disputed (below).

Synapses onto interneurons are fast whichever cell makes them (Ma et al. 2012: 2.3-2.8 ms). That S is slow
onto E is less certain. SOM decays more slowly than PV onto pyramidal cells in hippocampus (above) and in
visual cortex (27 against 18 ms at room temperature; Safari et al. 2017, Sci Rep 7:12764), but in
layer 4 of barrel cortex the two are alike (4.3 and 3.9 ms, Ma et al. 2012).

What reaches S from I and from itself:

- I to S (κSSI) has the range of the other synapses, which includes none at all, because studies disagree:
  61% of pairs connected with IPSPs as large as from SOM to FS cells (1.8 and 1.4 mV) in layer 4 of mouse barrel
  cortex (Ma et al. 2012), but only 3% of the PV-to-pyramidal inhibition in visual cortex (Pfeffer et al. 2013, Nat Neurosci 16:1068).
- S-S gap junctions (κVSS) have the range of the I-I ones: 93% of SOM pairs are coupled, with a median coupling
  coefficient of 6%, against 42% and 1.5% for FS pairs (Hu & Agmon 2015, J Neurophysiol 114:624). In
  conductance they are weaker, 0.23 against 0.38 nS (Campagnola et al. 2022, Science 375:eabj5861).
- Left out: S to S synapses (never seen by Ma et al. or Hu & Agmon, 2% of PV-to-pyramidal in
  Pfeffer et al.) and I-S gap junctions (17% of pairs, coefficient under 1%; Hu et al. 2011, J Neurosci 31:3351).

Spike-frequency adaptation of E (Gast, Schmidt & Knösche 2020, Neural Comput 32:1615; docs/src/adaptation.md):

- Its strength (κAE) covers what pyramidal cells show: their rate falls by 51% (deep layers) to 67% (superficial) during a
  step of current (cat visual cortex, Ahmed et al. 1998, Cereb Cortex 8:462). A QIF neuron needs κAE = (π τE)² f (1/(1 - F)² - 1)
  to fall by a fraction F to f: 200 for 51% and 500 for 67%, at 10 Hz and τE = 25 ms. The minimum, a tenth of
  the maximum as for the connections above, is there because pyramidal cells certainly adapt.
- Its time constant (τAE): AE falls to 1/e of its peak in 2.15 τAE, so 108-430 ms here. The medium afterhyperpolarisation, mostly
  M-current, lasts 50-200 ms (Gu et al. 2005, J Physiol 566:689), one through SK channels has a time constant of about 200 ms (Gill &
  Hansel 2020, eNeuro 7:ENEURO.0453-19.2020), and the data of Ahmed et al. imply about 40 ms in superficial and 100 ms in deep
  layers (Liu & Wang 2001, J Comput Neurosci 10:25). It does not go lower because the mean field needs τAE well above τE: at
  20 ms it overstates the rhythm that spiking neurons make. The slow afterhyperpolarisation, of seconds, is left out.
- Not in the model: adaptation of S. SOM cells adapt too, PV cells do not (Fanselow et al. 2008, J Neurophysiol 100:2640), but
  no strength was found to base it on.
"""
const THREE_POPULATION_BOUNDS = Dict{Symbol,Tuple{Float64,Float64}}(
    # membrane time constants (ms)
    :τE     => (15.0, 35.0),
    :τI     => (5.0, 15.0),
    :τS     => (15.0, 30.0),

    # synaptic rate constants (1/ms)
    :αEE    => (0.25, 0.75),
    :αIE    => (0.4, 1.5),
    :αSE    => (0.2, 0.75),
    :αEI    => (0.18, 0.45),
    :αII    => (0.25, 1.0),
    :αS     => (0.07, 0.17),

    # connections that certainly exist
    :κSIE   => (2.0, 20.0),
    :κSEI   => (2.0, 20.0),
    :κSII   => (2.0, 20.0),
    :κSSE   => (2.0, 20.0),
    :κSES   => (2.0, 20.0),
    :κSIS   => (2.0, 20.0),

    # the rest of S has the ranges of E and I
    :σS     => (0.0001, 0.1),
    :τxS    => (10.0, 60.0),
    :VsynSE => (0.0, 20.0),
    :ΔS     => (1.0, 2.0),      # as ΔI: with less spread S rings at its own firing rate, connected or not
    :η_0S   => (-5.0, 10.0),
    :κSSI   => (0.0, 20.0),
    :κVSS   => (0.0, 0.8),      # as κVII
    :αIS    => (0.25, 1.0),     # as αII

    # adaptation of E
    :κAE    => (50.0, 500.0),
    :τAE    => (50.0, 200.0),   # ms
)

"""
Parameters coded as genes on a log10 scale by default (they span more than
a decade from a positive lower bound); see src/ga/genotype_coding.jl and
`[genotype] log_scale` in config/ga/ga.toml. With three populations, S's
(`THIRD_POPULATION_LOG_SCALED`) are too, whenever E's are.
"""
const DEFAULT_LOG_SCALED = (:σE, :σI, :αEE, :αIE, :αEI, :αII, :ΔE, :ΔI)

"""S's parameters coded on a log10 scale, each with the E parameter whose choice it follows."""
const THIRD_POPULATION_LOG_SCALED = Dict(:σS => :σE, :αSE => :αEE, :αS => :αEI, :αIS => :αII, :ΔS => :ΔE)

"""
One candidate in the GA.

- `params`: the model parameters
- `param_vec`: the same values as a vector, in `param_order()`
- `chromosome`: the fitted parameters coded as genes in [0, 1]
- `fitness_history`: its fitness in every generation it was evaluated
- `generations`: generation counter saved with the phenotype (not updated
  by the GA at present; kept so old JSON files still load)
- `birth_generation`: the generation it was created in
- `elite`: whether it was carried over unchanged as an elite
- `objective_history`: the separate fitness terms (one per burst statistic,
  in `[fitness] stats` order) of every evaluation, so the multi-objective
  GA (`[ga] mode = "nsga2"`) can average each term over evaluations. A
  failed or early-stopped evaluation is stored as `PENALTY_FITNESS` for
  every term. Empty for phenotypes saved before this was recorded.
"""
mutable struct Phenotype
    params::MassModelParameters
    param_vec::Vector{Float64}
    chromosome::Vector{Float64}
    fitness_history::Vector{Float64}
    generations::Int
    birth_generation::Int
    elite::Bool
    objective_history::Vector{Vector{Float64}}
end

"""
    Phenotype(params, param_vec, chromosome, fitness_history, generations,
              birth_generation, elite)

A phenotype with no fitness terms recorded yet (empty `objective_history`).
"""
Phenotype(params, param_vec, chromosome, fitness_history, generations, birth_generation, elite) =
    Phenotype(params, param_vec, chromosome, fitness_history, generations, birth_generation, elite,
              Vector{Float64}[])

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
The mutation and selection settings used when `[mutation]` is not in the
config. These are the values the GA always used before they could be set.
"""
const DEFAULT_MUTATION_SETTINGS = (
    rate = 0.05,                     # chance each gene of a child is mutated
    strength = 0.05,                 # std of the change to a mutated gene (genes run 0-1)
    rate_max = 0.2,                  # rate reached after stagnation_hard stagnant generations
    strength_max = 0.08,             # strength reached after stagnation_hard stagnant generations
    stagnation_soft = 8,             # stagnant generations before mutation starts to rise
    stagnation_hard = 50,            # stagnant generations at which it reaches the maximum
    improvement_tol = 0.0,           # the best must improve by more than this to reset stagnation
    min_genes_mutated = 0,           # every child gets at least this many mutated genes
    crossover_probability = 0.9,     # chance two parents are blended rather than copied
    tournament_size = 3,             # phenotypes per tournament when picking parents
    elite_offspring_rate = 0.1,      # mutation rate of the children of the long-run elites
    elite_offspring_strength = 0.1,  # mutation strength of the children of the long-run elites
)

"""
The `[diversity]` settings used when it is not in the config. These change
nothing: elites may be close together and all random phenotypes are uniform.
"""
const DEFAULT_DIVERSITY_SETTINGS = (
    elite_min_distance = 0.0,     # elites must be at least this gene_distance apart (0: off)
    elite_fitness_ratio = 0.0,    # spaced elites must have fitness ≤ this × the best's (0: no limit)
    n_local_random = 0,           # random phenotypes drawn around the elites instead of uniformly
    local_random_spread = 0.1,    # gene std of those local random phenotypes
)

"""
The `[ranking]` settings used when it is not in the config. These change
nothing: phenotypes are ranked by their plain mean fitness.
"""
const DEFAULT_RANKING_SETTINGS = (
    n_sigmas = 0.0,     # rank by mean × (1 + n_sigmas × cv / √(number of scores)); 0: plain mean
    noise_cv = 0.03,    # fitness CV used until it can be measured from re-scored phenotypes
)

"""
The `[pipeline]` settings used for keys the config leaves out (see
`settings_from_section`). They only matter when pipeline.jl is run.
"""
const DEFAULT_PIPELINE_SETTINGS = (
    target_fitness = 0.0,                       # switch at this best elite mean fitness (0: off)
    max_generations = 0,                        # switch after this many GA generations (0: [ga] num_generations)
    plateau_generations = 15,                   # switch after this many generations without improvement (0: off)
    plateau_tolerance = 0.01,                   # relative drop that counts as an improvement
    min_evaluations = 3,                        # scores a phenotype needs before its mean counts
    network_out_dir = "Pipeline_network_fit",   # output folder of the network fit
    network_threads = 0,                        # Julia threads for the network fit (0: as the GA)
)

"""
The best mean fitness seen so far, and for how many generations it has not
improved (drives the adaptive mutation).
"""
mutable struct ProgressState
    best_so_far::Float64
    stagnation::Int
end
