# Command examples

Install the `bfit` command once with `./install.sh` (or type `./run` instead of `bfit` in the project
folder). It works from any folder; paths are those in the project folder, and runs are
named without the `runs/` they are in. `bfit list` shows every
name, `bfit help NAME` how to use one. Put `bfit bg` in front of a long one to run it in the
background (`bfit bg search ...`, then `bfit jobs`, `bfit log`, `bfit progress`, `bfit stop search`).

Any setting in `config/` can be changed for one run by adding
`--section.key=value` (for the network scripts, settings in
`config/network`). The run saves the config it used next to its output.
A list of numbers can be given as a range, first...last:how many:
`--sweep.conduction_velocity=7.5...9:3` is 7.5, 8.25, 9 (the last number is how many
values, not a step). Or write it out, `"--sweep.conduction_velocity=[7.5,8.25,9.0]"`.
`7.5:9:3` and `"(7.5,9,3)"` also work. With brackets, keep the quotes, as the
shell trips over them otherwise.

## GA

```bash
# start from a random population
bfit main

# a smaller, quicker run: 60 phenotypes, 20 trials of 80 s
bfit main --ga.population_size=60 --ga.n_children=40 --ga.num_trials=20 --solver.trial_duration_ms=80000

# without early stopping
bfit main --early_stop.enabled=false

# carry on from the last finished generation, or from generation 24
bfit main latest
bfit main 24

# carry on with stronger mutation and more diversity to escape a plateau (see running.md)
bfit main 24 --mutation.rate=0.1 --mutation.strength=0.1 --mutation.rate_max=0.3 --mutation.strength_max=0.25 --mutation.stagnation_soft=3 --mutation.stagnation_hard=20 --mutation.improvement_tol=0.03 --mutation.min_genes_mutated=1 --mutation.tournament_size=2 --diversity.elite_min_distance=0.03 --diversity.n_local_random=10

# how spread out generation 24 is: gene spread of all and the top 10, distances to the best
bfit population_diversity 24

# where the best 20 of generation 70 sit within each parameter's bounds (flags genes pressed against a bound)
bfit gene_edges 70

# summary emails (see tracking.md): set the login once, test it, then run with emails every 5 generations
export GA_EMAIL_USER="you@gmail.com" GA_EMAIL_PASSWORD="app password" GA_EMAIL_TO="you@gmail.com"
bfit test email
bfit main --email.enabled=true --email.every_n_generations=5
```

## Fit the network's FC to the structural connectome

```bash
# CMA-ES on global coupling and conduction velocity: 1 - Pearson r of the model
# beta AEC with the connectome (settings in [fc_fit] in `config/network/fc_fit.toml`)
bfit fc_fit --model.phenotype=GA_data/generations/Gen70
bfit fc_fit

# rank correlation, or alignment with the structural eigenmodes (first 10 Laplacian modes)
bfit fc_fit --fc_fit.measure="spearman"
bfit fc_fit --fc_fit.measure="eigenmodes" --fc_fit.n_eigenmodes=10 --fc_fit.out_dir=FC_fit_modes

# fit to the MEG beta AEC instead
bfit fc_fit --fc_fit.target="meg" --fc_fit.out_dir=FC_fit_meg

# plot the best candidate of generation 10 against its target
bfit plot_fc 10 --fit-dir FC_fit
```

## Fit the network's FC to fMRI FC on the MICA-MICs connectome

```bash
# once: download MICA-MICs from OSF and make the group connectome + fMRI FC
bfit download_mica_mics                 # Schaefer 100 (recommended)
bfit download_mica_mics aparc           # or another parcellation
bfit download_mica_mics --list          # the parcellation names
bfit plot_connectome data/connectome_mica_mics_schaefer100
bfit check_region_order data/connectome_mica_mics_schaefer100   # rows vs atlas positions: catches misordered regions

# fit coupling and velocity so the beta AEC matches the fMRI FC
bfit fc_fit --model.phenotype=GA_data/generations/Gen70 \
    --connectome.dir=data/connectome_mica_mics_schaefer100 --connectome.region_order=as_saved \
    --fc_fit.target=fmri --fc_fit.duration_ms=420000 --fc_fit.out_dir=FC_fit_mica_mics_bold
bfit plot_connectome --fit FC_fit_mica_mics_bold --top 4   # the 4 best of the whole fit vs the fMRI FC
# (the fit also saves FC_fit_mica_mics_bold/generations/Gen<g>/fc_fit.png every generation)

# how the model FC changes with the coupling G (one run per G, the GA's best phenotype)
bfit fc_coupling_sweep 0,1,2,5,10,20,40 --model.phenotype=GA_data_pooled \
    --connectome.dir=data/connectome_mica_mics_schaefer100 --connectome.region_order=as_saved
# -> runs/FC_sweep/<time>/fc_sweep.png (matrices, r with the fMRI FC and mean FC against G) and fc_sweep.csv

# on the cloud VM, next to the GA runs (low priority, 8 threads)
cloud/gcp.sh fc-fit            # MICA-MICs Schaefer 100 vs fMRI FC, from the pooled GA's best phenotype
cloud/gcp.sh fc-log
cloud/gcp.sh pull              # brings FC_fit_mica_mics_bold/ back with the GA runs

# the burst fit on the same connectome (MEG burst stats, regions pooled)
bfit network_fit --connectome.dir=data/connectome_mica_mics_schaefer100 \
    --connectome.region_order=as_saved --fit.out_dir=Network_fit_mica_mics
```

## CMA-ES

```bash
# refine the GA's best phenotype (start = "ga_best", sigma0 = 0.04), or carry on from CMAES_from_ga/cmaes_state.json
bfit cmaes

# 60 candidates per generation (the value in config/ga/cmaes.toml); 0 gives the textbook 13
bfit cmaes --cmaes.population_size=60

# search the whole box from its centre instead, in its own folder
bfit cmaes --cmaes.start= --cmaes.sigma0=0.3 --cmaes.out_dir=CMAES_centre

# start from a chosen phenotype instead
bfit cmaes --cmaes.start=GA_data/generations/Gen40/Phenotype3/phenotype3.json --cmaes.sigma0=0.1

# from a run folder: its best phenotype, with that run's settings (trials, fitness, bursts, populations); any --flag still wins.
bfit cmaes --cmaes.start=CMAES_three_slow --cmaes.out_dir=CMAES_three_rates

# find a node without a GA: screen random nodes, sweep the best, CMA-ES from the best few (settings: [search])
bfit search --search.settings_from=GA_data_three_pooled --search.out_dir=Search_three
# or only the CMA-ES, from a given node (a run folder, a Gen<g> folder or a phenotype<i>.json)
bfit search --search.start=CMAES_three_slow --search.out_dir=Search_from_slow

# a second, separate run (fresh start, another folder and seed)
bfit cmaes --cmaes.out_dir=CMAES_run2 --cmaes.seed=2

# go back and rerun from generation 12 (uses the state saved after generation 11)
bfit programs/cmaes.jl 12

# fewer trials per phenotype than the GA uses
bfit cmaes --cmaes.num_trials=20
```

## Comparing runs

```bash
# GA vs CMA-ES progress against computing time
bfit compare_optimisers
bfit compare_optimisers --ga GA_data --cmaes CMAES_run2 --out compare_run2.png

# score each run's final pick again on the same fresh 80 trials
bfit rescore_phenotypes \
    GA_data/generations/Gen40/Phenotype3/phenotype3.json \
    CMAES_from_ga/generations/Gen100/Phenotype1/phenotype1.json --ga.num_trials=80
```

## How many trials a score needs

```bash
# score the 6 best phenotypes of a run 6 times each on 10-80 trials of 120 and
# 240 s: noise CV, rank agreement and cost per score (saved as trial_noise.csv)
bfit trial_noise GA_data_rec1 6 6 --fitness.recording=1

# what a fit has reached against what noise alone costs: a perfect node, and the MEG's own halves (no simulation)
bfit fitness_floor Search_gate
```

## Looking at a run

```bash
# print generation 12's report again and redraw its violins
bfit generation_report 12
bfit generation_report 12 8          # top 8

# fitness of phenotype 3 in generation 12
bfit fitness_of_phenotype 12 3

# what the local node's populations do (rates, potentials, gEE gEI gIE gII, noise)
bfit plot_local_node                                   # best of GA_data_pooled's latest generation, 5 s
bfit plot_local_node GA_data_pooled/generations/Gen40 2  # best of Gen40, 2 s
bfit plot_local_node GA_data_rec1/generations/Gen30/Phenotype3/phenotype3.json 10 7   # 10 s, noise seed 7

# violin plots in Python (seaborn look)
bfit plot_violins Search_gate        # a search or other run, also while it is running: its last finished generation
bfit plot_violins 12
bfit plot_violins 12 --top 8 --rank mean --out gen12.pdf
bfit plot_violins --gens 1 5 10 20            # best of each generation
bfit plot_violins --gens 10 20 --top 5        # top 5 of each generation
bfit plot_violins --meg-only                  # MEG data only
bfit plot_violins --meg-only --by-recording   # one violin per MEG recording

# each MEG recording scored against the others, next to the run's best phenotype (burst terms only)
bfit score_meg_recordings GA_data_three_pooled

# which regions have bursts longer than 230 ms in each recording, and a map of them
bfit burst_regions meg_data/threshold --longer-than 230

# are the long bursts there in every third of a recording?
bfit burst_stability

# do bursts and beta's timescale differ between people? (55 subjects of Vidaurre et al. 2018)
bfit subject_bursts ~/data/Vidaurre_NatComms2018_resting_state

# one node for all of them: fit it to three groups of people, then give each person a gate
bfit subject_groups
bfit bg search --search.start=Search_gate --fitness.reference=groups --gate.mode=per_recording --search.out_dir=Search_groups --cmaes.num_generations=30
bfit person_gates Search_groups
bfit thalamus_sweep Search_groups     # the same with thalamic input instead of the gate

# a node fitted with thalamic input and no gate, as large a search as Search_fresh; then each person's strength, next to their gate
bfit bg search --search.settings_from=Search_fresh --gate.mode=off --thalamus.mode=per_recording --search.out_dir=Search_thalamus
bfit thalamus_sweep Search_thalamus Search_fresh

# the same with a loop: cortex also acts back on the thalamus, more strongly in some people
bfit bg search --search.settings_from=Search_fresh --gate.mode=off --thalamus.mode=loop --search.out_dir=Search_loop
bfit thalamus_sweep Search_loop Search_fresh

# what does every mechanism add? 2 populations, 3, and each input, on the same people; it says which fits are still to do, with their commands
bfit subject_bursts ~/data/Vidaurre_NatComms2018_resting_state     # once more if it was run before 1 Jan 2027, for the halves of the recordings
bfit model_ladder

# burst amplitude off? which parameters change the share of beta in the node's 1-48 Hz power (seconds, no simulation)
bfit beta_share Search_groups

# is the model's beta peak as wide as the MEG's? (spectra of the node and of the regions)
bfit power_spectra CMAES_three_slow/generations/Gen40/Phenotype10/phenotype10.json

# do burst duration and rate say the same thing in the MEG?
bfit duration_vs_rate

# fitness by generation: best (bold), ranks 2-5 (thin), best so far, population
# median + IQR, and one small panel per fitness term
bfit plot_fitness                 # GA run, every generation so far
bfit plot_fitness GA 40           # GA run up to generation 40
bfit plot_fitness GA 40 --elite-means --noise-floor
bfit plot_fitness Search_three    # the CMA-ES runs of a search, running or finished
bfit plot_fitness Search_three --mean-only --linear   # only their distribution means, on a linear axis
bfit plot_fitness CMAES 25         # CMA-ES up to generation 25: its mean (bold) and best (thin)
bfit plot_fitness GA CMAES --x evals --out fitness.pdf   # GA vs CMA-ES, same budget
```

## Parameter sweep

```bash
# sweep across the bounds (rerun to carry on)
bfit sweep
bfit sweep --sweep.n_samples=500 --sweep.num_trials=5

# a box around one phenotype, in its own folder
bfit sweep --sweep.out_dir=Sweep_local \
    --sweep.center=GA_data/generations/Gen50/Phenotype3/phenotype3.json --sweep.width=0.2

# then the analysis
bfit param_associations Sweep_data
# which parameters act together, and what two of them can reach
bfit param_interactions Sweep_data
```

## MEG data

```bash
# recompute meg_data/threshold/real_data_*.txt from the .mat files in ./data
bfit make_meg_reference data
bfit make_meg_reference data --bursts.method=hmm         # reference for the HMM burst method
bfit main --bursts.method=hmm --output.out_dir=GA_data_hmm
bfit compare_burst_methods data                          # HMM and threshold side by side
bfit threshold_levels data                               # the threshold at the 75th to 95th percentile, against noise

# convert the .mat files in meg_data/raw_data to faster .jld2
bfit convert_meg_to_jld2
```

### One GA per individual

Fit each MEG recording on its own: `--fitness.recording=k` compares with
recording k only (row k of meg_data/real_data_*.txt, names in
meg_data/real_data_files.txt), and `--output.out_dir` gives each run its own
folder and log (`<out_dir>/ga_log.txt`).

```bash
# all recordings at once, from one Julia process (threads split between the runs);
# run it again after a stop and each run carries on from its latest generation
bfit per_recording
bfit per_recording 10 --ga.num_trials=20     # 10 threads per run, options for every run
# pick the runs: pooled = all recordings pooled (GA_data_pooled/), rec<k> = recording k
bfit per_recording pooled --ga.num_trials=96 --early_stop.first_trials=32
bfit per_recording 8 pooled rec2              # two runs, 8 threads each
tail -f runs/GA_data_rec1/console.txt
# stop all: Ctrl-C, or kill the PID it prints (also in logs/per_recording_pid.txt)
# keep it going after logging out: tmux/screen, or
bfit bg per_recording        # then bfit log, bfit stop per_recording

# or one at a time
cat meg_data/real_data_files.txt            # which recording is 1, 2, 3

bfit main --fitness.recording=1 --output.out_dir=GA_data_rec1
bfit main --fitness.recording=2 --output.out_dir=GA_data_rec2
bfit main --fitness.recording=3 --output.out_dir=GA_data_rec3

# carry on after a stop: the same two options
bfit restart 41 --fitness.recording=1 --output.out_dir=GA_data_rec1

bfit plot_fitness GA_data_rec1 --recording 1
```

Each run divides by its own recording's spread across regions, so its
fitness is not on the same scale as the pooled run's.

## Where a run's files go

Every run writes to a folder in `runs/`, and is named without it: `--search.out_dir=Search_three` writes to
`runs/Search_three`, and `bfit plot_fitness Search_three` reads it. The logs (`search_log.txt`, ...) are in
`logs/`. Runs from before 31 Dec 2026 are at the top level of the project. They are still found and carried
on there; to put them in `runs/` too:

```bash
bfit move_runs --dry-run    # only show what would move
bfit move_runs              # leaves out a run that is in use
```

Runs you are done with can go in `archive/` (`mv runs/Search_old archive/`). They are still found by name for plots and as
a starting node, after `runs/` and the top level. An `out_dir` never means an archived run: the same name starts a new one in `runs/`.

Each run folder (GA_data, GA_data_rec1, CMAES_from_ga, Network_fit, ...) keeps
its generations in a `generations/` subfolder, so the run's own files
(progress.csv, ga_log.txt, configs, plots) are easy to see:

```text
runs/GA_data/
  progress.csv  fitness.png  config_latest.toml  ...
  generations/Gen1/  generations/Gen2/  ...
```

Runs saved before this have `GA_data/Gen1` etc. directly: they are still read
(restart, plots, `--model.phenotype=GA_data/Gen70`), new generations go in
`generations/`. To tidy an old run: `cd runs && mkdir GA_data/generations && mv GA_data/Gen* GA_data/generations/`.

## Cleaning up old runs

```bash
bfit clean_runs                       # list every run folder with its size and date (deletes nothing)
bfit clean_runs Network_fit_drives    # delete one, after asking
bfit clean_runs 'sweep_20261222*' 3   # patterns, or numbers from the list
cloud/gcp.sh clean                                  # the same for the folders on the cloud VM
```

A folder that a run is using is refused. `cloud/gcp.sh pull` copies a folder
back from the VM if it is still there, so delete it there too.

## Network

```bash
bfit download_connectome                 # once
bfit network_single
bfit network_single --coupling.global_coupling=2.5
bfit network_sweep
# as much data per point as the MEG FC (3 recordings of about 240 s)
bfit network_sweep --sweep.duration_ms=240000 --sweep.num_trials=3
# score finished sweeps against each MEG recording, redraw them and tidy older ones into subfolders
bfit redraw_sweep all
# where the coupling starts to move the regions of a phenotype (silent_regions, rate_vs_input_weight)
bfit network_sweep --model.phenotype=GA_data --sweep.bursts=true --sweep.conduction_velocity=[10.0] --sweep.global_coupling=[0.0,1.0,2.0,4.0,8.0,12.0,16.0,20.0]
# one coupling and velocity, with regions that differ slightly in η_0E (or another --node_differences.parameter)
bfit node_differences --coupling.global_coupling=1.2 --coupling.conduction_velocity=7.5
bfit meg_functional_connectivity data

# fit one MEG recording (person) at a time: [fitness] recording = k compares with row k of
# meg_data/real_data_*.txt (names in real_data_files.txt); refine the pooled GA best with CMA-ES
bfit cmaes --fitness.recording=1 --cmaes.start=GA_data --cmaes.sigma0=0.05 --cmaes.out_dir=CMAES_rec1
bfit plot_fitness CMAES_rec1 --recording 1
# (network_fit.jl reads [fitness] from config/ga/fitness.toml: put recording = k in config.local.toml for a network fit)

# the fitness also fits the spread of each statistic: [fitness] width_weight (1 by default) adds
# |IQR(model) - IQR(MEG)| / IQR(MEG) per statistic (columns dur_w, pow_w, rate_w); 0 gives the old fitness.
# restart.jl keeps the value the run started with (0 for runs from before width terms)
bfit main --fitness.width_weight=0 --output.out_dir=GA_data_no_width
bfit plot_fitness GA_data_no_width

# the fitness asks the E population to take part in the beta rhythm: [fitness] e_beta_weight (1 by
# default) adds weight × mean over trials of max(0, 1 - ratio), ratio = beta fraction of the E rate's
# power / beta fraction of the output's power (column Ebeta; each trial's ratio is saved in
# Phenotype<i>/pop_current_e_beta.txt). 0 turns it off. restart.jl keeps the run's value (0 for older runs).
# With [fitness] beta_share_target (0.5) the output's main rhythm must be beta too, before the 1-48 Hz filter:
# otherwise a node that runs at 70 Hz can score well. Raise e_beta_weight to make the whole term count more.
# [fitness] near_hopf_weight (1) asks for a node near the onset of a beta oscillation (a Hopf bifurcation): with the
# noise off, its beta should die away at no more than near_hopf_decay_rate (3) per second (src/model/near_hopf.jl).
# [fitness] rates_weight (1) asks for plausible firing rates (column fire): I at least as fast as E, E at most max_rate_E
# (10 Hz), S at most max_rate_S (20 Hz) and every population at least min_rate (1 Hz), each counted in doublings
# (src/model/firing_rates.jl). E has a higher floor of its own, min_rate_E, and the same term asks that input from other
# regions can move E's rate: best_loop_gain (src/network/slow_loop.jl, the highest slow loop gain at couplings up to 10) of at least min_loop_gain adds nothing, no gain at all adds 1.
# Both are worked out from the equations, for every node the screen draws and every candidate of the fit. restart.jl keeps
# the run's value (0 for older runs), so start a new run folder to use it.
# ΔI now starts at 1 (was 0.02), so start a new run folder: old chromosomes decode to other ΔI values.
bfit main --output.out_dir=GA_data_e_beta
bfit main --fitness.e_beta_weight=0 --output.out_dir=GA_data_no_e_beta

# fit how much burstier the MEG is than noise with its own spectrum, not the raw statistics (columns
# durx, powx, ratx; threshold method only, see the threshold page). Make the MEG reference once first.
bfit make_meg_reference
bfit main --output.out_dir=GA_data_excess '--fitness.stats=["duration_excess", "power_excess", "num_bursts_excess"]'

# the default node, with a third population of slow, somatostatin-like inhibition, each population with bounds around its measured
# time constants (docs/src/running.md, "Three populations")
bfit main --output.out_dir=GA_data_three
# the defaults before 29 Dec 2026: E and I only, every gap junction, HMM bursts
bfit main --preset=old --output.out_dir=GA_data_two

# fit one node to the typical region: medians only, no width terms (then fit the differences between regions, below)
bfit main --fitness.match=typical --output.out_dir=GA_data_typical

# does the network lock into one rhythm? Synchrony at each coupling, and of the MEG recordings in data/
bfit synchrony_check data --model.phenotype=config/nodes/igaps_fc.json --connectome.weight_normalisation=region_input --coupling.conduction_velocity=7 --sweep.global_coupling=[0.0,1.0,1.4,1.6,1.8] --sweep.duration_ms=240000 --sweep.num_trials=3

# fit the network region by region, at a fixed coupling: first see which parameters leave the FC alone, then fit them
bfit regional_parameter_check --model.phenotype=GA_data_typical --coupling.global_coupling=1 --coupling.conduction_velocity=8 --sweep.duration_ms=120000 --sweep.num_trials=2
bfit network_fit --model.phenotype=GA_data_typical --fit.regional_parameters='["αII","ΔE"]' --fit.fixed_coupling=true --fit.start_global_coupling=1 --coupling.conduction_velocity=8 --fit.fc_weight=10 --fit.start_sigma=0.007 --fit.population_size=14 --fit.out_dir=Network_fit_regional

# the same without coupling: 78 separate nodes, each fitted to the bursts of its own MEG region
bfit network_fit --model.phenotype=GA_data_three --fit.regional_parameters='["ΔE","σE","η_0S"]' --fit.regional_stats='["duration","power","num_bursts"]' --fit.regional_weights='[0.5,1.0,0.5]' --fit.fixed_coupling=true --fit.start_global_coupling=0 --fit.save_fc=false --fit.difference_weight=0.002 --fit.beta_weight=2 --fit.population_size=31 --fit.num_trials=2 --fit.num_generations=12 --fit.out_dir=Network_fit_regional_G0

# fit the network to the MEG burst statistics (CMA-ES), starting from GA generation 70
bfit network_fit --model.phenotype=GA_data/generations/Gen70
bfit network_fit --model.phenotype=GA_data/generations/Gen70 --fit.out_dir=Network_fit_G2 --fit.start_global_coupling=2
bfit network_fit --fit.local_parameters=[] --fit.spread_parameters=[]   # only G and v
# fit the exponent of the connection weights (streamlines^γ) too
bfit network_fit --connectome.weight_transform=power --connectome.weight_exponent=0.16 --fit.fit_weight_exponent=true --fit.fc_weight=10 --fit.out_dir=Network_fit_gamma
bfit plot_violins 5 --ga-data Network_fit                              # violins of generation 5
bfit plot_fitness Network_fit                               # fitness per generation of a network fit
bfit plot_fc 5                                                          # beta FC of the best phenotype of generation 5
bfit plot_fc 5 1 --edges 0.05                                            # phenotype 1 (CMA-ES mean), 5% of connections drawn
bfit meg_fc_pattern                                                      # how alike the MEG recordings' FC is: overall, region strengths, and the pattern without them
bfit fc_by_band                                                          # is the MEG's beta AEC specific to beta? AEC in theta, alpha, beta and broadband compared with each other, the connectome and between recordings (no simulation)
bfit fc_by_band --model                                                  # the same, and also runs the network (igaps_fc node, G 1.6, 7 m/s) to see which of the MEG's bands its FC looks like
bfit indirect_paths                                                      # do paths through other regions predict the MEG's beta AEC better than the direct connections? (no simulation)
bfit amplitude_check Network_fit_pattern 12 1                             # why the burst amplitude is low: spectra alone and in the network, with and without the MEG's filter, and which parameters raise it
bfit amplitude_check Network_fit_pattern 12 1 quick                       # the same without the parameters; with the MEG recordings here, also the match with the MEG under the HMM and the threshold
bfit plot_fc_tradeoff Network_fit_drives                                  # burst fitness against FC match of every candidate (fits with fc_weight > 0)
bfit plot_fc_tradeoff Network_fit_drives --pick 10                        # only the phenotype file that is best at fc_weight 10, to start another fit from
bfit plot_fc_tradeoff Network_fit_drives --pick 10 --pick-pattern 10      # the same, counting the pattern r too (fc_pattern_weight 10)
bfit plot_fc_tradeoff Network_fit_drives --pick 10 --pick-ssim 10         # the same, counting the SSIM too (fc_ssim_weight 10)
```

## Tests and docs

```bash
bfit test                   # everything, about five minutes
bfit test model settings    # only these topics

julia --project=docs -e 'using Pkg; Pkg.instantiate()'   # docs, first time only
julia --project=docs docs/make.jl                        # then open docs/build/index.html
```
