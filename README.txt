JuliaBetaBurstsGA
=================

A genetic algorithm that fits a stochastic neural mass model to beta-burst
statistics of MEG data. Burst statistics for both the model and the MEG data
come from the same time-delay embedded HMM pipeline in HMMMAR.jl
(https://github.com/jamesafross/julia_hmmmar). No MATLAB is needed.

Setup (Julia 1.11 or later; HMMMAR is a private repository, so git on this
machine needs access to it):

    julia --project=. -e 'using Pkg; Pkg.instantiate()'

Run:

    julia --project=. -t auto main.jl                # GA
    julia --project=. -t auto restart.jl GEN         # restart from GA_data/Gen<GEN-1>
    julia --project=. -t auto make_meg_reference.jl  # recompute meg_data/real_data_*.txt
    julia --project=. -t auto test/runtests.jl       # tests

Other scripts are in scripts/ (converting MEG .mat files to .jld2, the
fitness of one phenotype, threshold-based burst statistics).

Code layout: julia_code/load_code.jl loads everything; the GA loop is
julia_code/genetic_algorithm/run_ga.jl (run_ga!, next_generation) and
evaluate_generation.jl (simulation + HMM + fitness for one generation).

Settings are in config.toml: [ga] and [solver] for the GA and the model,
[hmm] for the burst pipeline, [meg] for the MEG sampling rate and variable
name, [output] save_timeseries to keep each phenotype's simulations.

Each generation writes GA_data/Gen<g>/Phenotype<i>/ with
pop_current_burst_{duration,power,num_bursts,interval}.txt (one value per
simulated trial) and phenotype<i>.json.

contact: jamesafross@hotmail.co.uk
