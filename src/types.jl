# The GA's data types and the table of model parameters: their order in a
# chromosome, their allowed ranges, and which are coded on a log scale.

"""The timescale (ms) of the gate on the noise if none is given."""
const DEFAULT_GATE_TIMESCALE = 500.0

"""
Bounds of the gate's depth. By hand, 0.2-0.25 matched the long-burst regions of three recordings
and 0.1 the others. At 0.6 the noise is 6 times stronger at z = 1.5 than at z = -1.5.
"""
const GATE_DEPTH_BOUNDS = (0.0, 0.6)

"""
Bounds of the gate's timescale (ms), a gene on a log scale. By hand, 400-2000 ms matched three recordings. Below
200 ms the gate is as fast as a burst, and above 3 s a trial of a minute has too few ups and downs to tell.
"""
const GATE_TIMESCALE_BOUNDS = (200.0, 3000.0)

"""Bounds of the strength of the thalamic input. By hand, 0.4 gave a damped node bursts like the MEG's and 0.8 longer ones."""
const THALAMIC_STRENGTH_BOUNDS = (0.0, 1.5)

"""
The same with a strength per recording. These are genes on a log scale, as in a node with little noise of its own most of the
effect comes between 0 and 0.1. At 0.01 there is next to none.
"""
const RECORDING_STRENGTH_BOUNDS = (0.01, 1.5)

"""
Bounds of what a fit with the loop from E back to the thalamus adds.

The loop's strength `cL`, the ratio `rL` of what reaches the reticular and the relay cells, and its
round trip `dL` (ms): at strength 0 the thalamus only drives the node. By hand, 1.4-4 gave a damped node the burst durations of 55 people, and
at 8 it became a clock. A synapse on a reticular cell is about 2.5 times as strong as one on a relay cell (Golshani et al. 2001, PNAS 98:4172).
Published round trips are about 14 ms (macaque visual cortex, Briggs & Usrey 2007, J Neurosci 27:5431) to 80-85 ms (models of human alpha, Freyer et al. 2011).
One way from cat motor cortex to the thalamus takes 1.5-52 ms: 8.7 ms on average in the faster 60% of layer 6 cells and 32 ms in the slower 40%, most of which are
silent at rest (Sirota, Swadlow & Beloozerova 2005, J Neurosci 25(25)). In macaque visual cortex it is 1.4-35.5 ms (Briggs & Usrey 2009, Neuron 62:135).

Three time constants of the pair (ms), genes on a log scale:

| parameter | what | measured | range here |
| --- | --- | --- | --- |
| `τsT` | relay cells onto the node, two stages, so it falls to 1/e of its peak in 2.15 `τsT` | onto excitatory cells AMPA 1.8 ms, NMDA half gone in 17 ms, so about 24 ms to 1/e, 31-34 °C (Hull, Isaacson & Scanziani 2009, J Neurosci 29:9127) | 1-12 (2-26 ms to 1/e) |
| `τhT` | recovery of the T-type current in both populations | 340-353 ms at 25 °C in relay cells (Kuo & Yang 2001, J Neurosci 21:1884); 100-160 ms at 36 °C if it speeds up 2-3 times per 10 °C, which is an assumption | 80-350 |
| `τAT` | GABA-A from the reticular onto the relay cells | fast part 12, slow 39, weighted mean 20 ms at 22-24 °C (Schofield & Huguenard 2007, J Neurosci 27:7954), so 5, 16 and 8 ms at 36 °C with the Q10 of 2 used there | 4-16 |

Left as they are: GABA-B's (40-200 ms per stage made no difference) and the membranes' (the pair was picked with its
own, and falls silent or fires as a clock with others).
"""
const THALAMIC_LOOP_BOUNDS = (cL = (0.0, 8.0), rL = (0.0, 8.0), dL = (10.0, 90.0), τsT = (1.0, 12.0), τhT = (80.0, 350.0), τAT = (4.0, 16.0))

"""What a node has if it says nothing else: the pair's own time constants, as in every fit without a loop. The ratio and round trip matter only with one."""
const DEFAULT_THALAMIC_LOOP = (rL = 4.0, dL = 40.0, τsT = 5.0, τhT = 149.67, τAT = 5.0)

"""Where a fit with a loop starts. A slower synapse onto the node than the pair's own makes bursts less tall for their duration."""
const THALAMIC_LOOP_START = (rL = 4.0, dL = 40.0, τsT = 10.0, τhT = 150.0, τAT = 5.0)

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

The slow gate on the noise of every population (src/model/noise_gate.jl), absent while `dG` is 0, the default:

- `dG`, `τG`: its depth and its timescale (ms)
- `gates`: a (depth, timescale) for each MEG recording, if the node was fitted to several at once
  with a gate for each. `dG` and `τG` are then those of a typical recording

The input from a thalamic pair (src/model/thalamic_pair.jl), absent while `cT` is 0, the default:

- `cT`: its strength, what one SD of the relay cells' rate adds to the drive of E (I gets half)
- `cTs`: a strength for each MEG recording, if the node was fitted to several at once with a strength
  for each. `cT` is then their mean
- `cL`: the strength of the loop from E back to the pair, 0 (the default) for none: the current onto the relay cells when
  E fires at twice its usual rate
- `rL`: the current onto the reticular cells, as a multiple of that onto the relay cells
- `dL`: the conduction time round the loop (ms)
- `τsT`, `τhT`, `τAT`: time constants of the pair (ms; see `THALAMIC_LOOP_BOUNDS`)
- `cLs`: a loop strength for each MEG recording, as `cTs`

A loop through the basal ganglia (src/model/basal_ganglia.jl), absent while `cB` is 0, the default:

- `cB`: its strength, what 1 spike/s of STN above its healthy rate takes off the drive of E
- `kD`: how much dopamine is lost, from 0 (health) to 1 (the parkinsonian monkeys of Holgado et al. 2010)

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
    dG::Float64 = 0.0
    τG::Float64 = DEFAULT_GATE_TIMESCALE
    gates::Tuple = ()
    cT::Float64 = 0.0
    cTs::Tuple = ()
    cL::Float64 = 0.0
    rL::Float64 = DEFAULT_THALAMIC_LOOP.rL
    dL::Float64 = DEFAULT_THALAMIC_LOOP.dL
    τsT::Float64 = DEFAULT_THALAMIC_LOOP.τsT
    τhT::Float64 = DEFAULT_THALAMIC_LOOP.τhT
    τAT::Float64 = DEFAULT_THALAMIC_LOOP.τAT
    cLs::Tuple = ()
    cB::Float64 = 0.0
    kD::Float64 = 0.0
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

"""The parameters only a node with three populations has, in order (see `GA_PARAM_ORDER`)."""
const THIRD_POPULATION_PARAMS = (:σS, :τxS, :κSSE, :κSES, :κSIS, :αSE, :αS, :VsynSE, :ΔS, :η_0S, :τS, SLOW_INPUT_PARAMS...)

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
)

"""
Parameters coded as genes on a log10 scale by default (they span more than
a decade from a positive lower bound); see src/model/genotype_coding.jl and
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
  in `[fitness] stats` order) of every evaluation, saved with the phenotype. A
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
The best mean fitness seen so far, and for how many generations it has not
improved (drives the adaptive mutation).
"""
mutable struct ProgressState
    best_so_far::Float64
    stagnation::Int
end
